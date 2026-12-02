"""LoRA fine-tuning for full-dialogue, 32-class emotion classification."""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_turns.data.loader import EMPATHETIC_DIALOGUES_LABELS, load_prepared


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
SYSTEM_PROMPT = (
    "You are an emotion classification assistant. Read the full conversation and "
    "identify the primary emotion expressed by Speaker A. Choose exactly one label "
    "from the allowed list. Output only the label."
)


def dialogue_text(sample: dict) -> str:
    role_names = {"scenario_speaker": "Speaker A", "listener": "Speaker B"}
    return "\n".join(
        f"{role_names[turn['role']]}: {turn['text']}"
        for turn in sample["source_reference_turns_review_only"]
    )


def make_training_messages(sample: dict) -> list[dict]:
    allowed = ", ".join(EMPATHETIC_DIALOGUES_LABELS)
    question = (
        f"Classify the primary emotion expressed by Speaker A. Choose one of these "
        f"{len(EMPATHETIC_DIALOGUES_LABELS)} labels: {allowed}.\n\n"
        f"Full conversation:\n{dialogue_text(sample)}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
        {"role": "assistant", "content": sample["final_classification"]["expected_label"]},
    ]


def encode_sample(tokenizer, sample: dict, max_seq_length: int) -> dict:
    messages = make_training_messages(sample)
    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True,
        enable_thinking=False,
    )["input_ids"]
    full = tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=False,
        enable_thinking=False,
    )["input_ids"]
    prefix = prefix.tolist() if isinstance(prefix, torch.Tensor) else prefix
    full = full.tolist() if isinstance(full, torch.Tensor) else full
    if full[:len(prefix)] != prefix:
        raise ValueError(f"{sample['sample_id']}: prompt tokenization is not a prefix of full text")
    if len(full) > max_seq_length:
        raise ValueError(
            f"{sample['sample_id']}: {len(full)} tokens exceeds --max-seq-length "
            f"({max_seq_length}); increase the limit to preserve the full conversation"
        )
    labels = [-100] * len(prefix) + full[len(prefix):]
    if all(token == -100 for token in labels):
        raise ValueError(f"{sample['sample_id']}: no assistant target tokens")
    return {"input_ids": full, "labels": labels, "sample_id": sample["sample_id"]}


class DialogueDataset(torch.utils.data.Dataset):
    def __init__(self, tokenizer, samples: list[dict], max_seq_length: int):
        self.items = [encode_sample(tokenizer, sample, max_seq_length) for sample in samples]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        return self.items[index]


class DialogueCollator:
    def __init__(self, pad_token_id: int):
        self.pad_token_id = pad_token_id

    def __call__(self, items: list[dict]) -> dict:
        length = max(len(item["input_ids"]) for item in items)
        input_ids, labels, attention_mask = [], [], []
        for item in items:
            padding = length - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [self.pad_token_id] * padding)
            labels.append(item["labels"] + [-100] * padding)
            attention_mask.append([1] * (length - padding) + [0] * padding)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


def evaluate_loss(model, dataset, collator, input_device, batch_size: int) -> float:
    model.eval()
    total_loss, total_target_tokens = 0.0, 0
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False, collate_fn=collator,
    )
    with torch.inference_mode():
        for batch in loader:
            target_tokens = int((batch["labels"] != -100).sum())
            output = model(
                input_ids=batch["input_ids"].to(input_device),
                attention_mask=batch["attention_mask"].to(input_device),
                labels=batch["labels"].to(input_device),
                use_cache=False,
            )
            total_loss += float(output.loss) * target_tokens
            total_target_tokens += target_tokens
    model.train()
    return total_loss / max(total_target_tokens, 1)


def save_checkpoint(model, tokenizer, optimizer, scaler, scheduler, out_dir: Path,
                    epoch: int, global_step: int, best_valid_loss: float,
                    seed: int, run_config: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    torch.save({
        "epoch": epoch,
        "global_step": global_step,
        "best_valid_loss": best_valid_loss,
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "scheduler": scheduler.state_dict(),
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "seed": seed,
        "run_config": run_config,
    }, out_dir / "training_state.pt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--valid-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "checkpoints/qwen3_4b_lora_full_dialogue")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--max-seq-length", type=int, default=768)
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--limit-valid-samples", type=int)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    args = parser.parse_args()

    if min(args.epochs, args.batch_size, args.gradient_accumulation_steps,
           args.max_seq_length, args.lora_rank) < 1:
        parser.error("epochs, batch size, accumulation, sequence length, and LoRA rank must be positive")
    for path in (args.train_data, args.valid_data):
        if not path.is_file():
            parser.error(f"dataset file does not exist: {path}")
    if not args.model.is_dir():
        parser.error(f"model directory does not exist: {args.model}")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PROJECT.resolve())
    except ValueError:
        parser.error(f"--output-dir must be inside the project directory: {PROJECT}")
    args.output_dir = output_dir
    if args.resume_from_checkpoint and not (args.resume_from_checkpoint / "training_state.pt").is_file():
        parser.error("resume checkpoint must contain training_state.pt")
    if args.limit_train_samples is not None and args.limit_train_samples < 1:
        parser.error("--limit-train-samples must be positive")
    if args.limit_valid_samples is not None and args.limit_valid_samples < 1:
        parser.error("--limit-valid-samples must be positive")
    if args.resume_from_checkpoint:
        if args.resume_from_checkpoint.resolve().parent != args.output_dir.resolve():
            parser.error("resume checkpoint must be inside --output-dir")
    elif args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(f"output directory is not empty: {args.output_dir}; resume or choose another directory")

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    train_samples = load_prepared(args.train_data)["samples"]
    valid_samples = load_prepared(args.valid_data)["samples"]
    if args.limit_train_samples:
        train_samples = train_samples[:args.limit_train_samples]
    if args.limit_valid_samples:
        valid_samples = valid_samples[:args.limit_valid_samples]

    run_config = {
        "model": str(args.model.resolve()),
        "train_data": str(args.train_data.resolve()),
        "valid_data": str(args.valid_data.resolve()),
        "train_samples": len(train_samples),
        "valid_samples": len(valid_samples),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "learning_rate": args.learning_rate,
        "warmup_ratio": args.warmup_ratio,
        "max_seq_length": args.max_seq_length,
        "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "seed": args.seed,
    }

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("Tokenizing full conversations...", flush=True)
    train_dataset = DialogueDataset(tokenizer, train_samples, args.max_seq_length)
    valid_dataset = DialogueDataset(tokenizer, valid_samples, args.max_seq_length)
    collator = DialogueCollator(tokenizer.pad_token_id)

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16,
        device_map="auto", low_cpu_mem_usage=True,
    )
    base_model.config.use_cache = False
    if args.resume_from_checkpoint:
        model = PeftModel.from_pretrained(
            base_model, args.resume_from_checkpoint, is_trainable=True,
        )
    else:
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=args.lora_rank,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"],
            bias="none",
        )
        model = get_peft_model(base_model, lora_config)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    model.train()
    model.print_trainable_parameters()

    input_device = model.get_input_embeddings().weight.device
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=args.learning_rate, weight_decay=0.01)
    batches_per_epoch = math.ceil(len(train_dataset) / args.batch_size)
    optimizer_steps_per_epoch = math.ceil(batches_per_epoch / args.gradient_accumulation_steps)
    total_steps = optimizer_steps_per_epoch * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_scale(step):
        if warmup_steps and step < warmup_steps:
            return (step + 1) / warmup_steps
        return max(0.0, (total_steps - step) / max(total_steps - warmup_steps, 1))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    scaler = torch.amp.GradScaler(
        "cuda", init_scale=1024, growth_interval=1000,
        enabled=torch.cuda.is_available(),
    )
    start_epoch, global_step, best_valid_loss = 0, 0, float("inf")
    if args.resume_from_checkpoint:
        state = torch.load(args.resume_from_checkpoint / "training_state.pt",
                           map_location="cpu", weights_only=False)
        saved_config = state.get("run_config")
        if saved_config != run_config:
            parser.error("resume settings differ from checkpoint training settings")
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        start_epoch = state["epoch"]
        global_step = state["global_step"]
        best_valid_loss = state["best_valid_loss"]
        random.setstate(state["python_rng"])
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(state["cuda_rng"])

    if torch.cuda.is_available():
        gpu_summary = ", ".join(
            f"GPU {index}: {torch.cuda.get_device_name(index)}"
            for index in range(torch.cuda.device_count())
        )
    else:
        gpu_summary = "CPU"
    print(f"Train={len(train_dataset)} valid={len(valid_dataset)}; {gpu_summary}", flush=True)
    print(f"Optimizer steps/epoch={optimizer_steps_per_epoch}; total={total_steps}", flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = args.output_dir / "training_metrics.jsonl"
    for epoch_index in range(start_epoch, args.epochs):
        epoch_start = time.monotonic()
        model.train()
        order = list(range(len(train_dataset)))
        random.shuffle(order)
        loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.batch_size,
            sampler=torch.utils.data.SubsetRandomSampler(order), collate_fn=collator,
        )
        optimizer.zero_grad(set_to_none=True)
        running_loss, running_count = 0.0, 0
        skipped_updates = 0
        batch_group_size = min(args.gradient_accumulation_steps, len(loader))
        for batch_index, batch in enumerate(loader):
            output = model(
                input_ids=batch["input_ids"].to(input_device),
                attention_mask=batch["attention_mask"].to(input_device),
                labels=batch["labels"].to(input_device),
                use_cache=False,
            )
            loss = output.loss
            scaler.scale(loss / batch_group_size).backward()
            running_loss += float(loss.detach())
            running_count += 1
            group_finished = ((batch_index + 1) % args.gradient_accumulation_steps == 0
                              or batch_index + 1 == len(loader))
            if group_finished:
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                update_succeeded = (not scaler.is_enabled()
                                     or scaler.get_scale() >= old_scale)
                optimizer.zero_grad(set_to_none=True)
                if update_succeeded:
                    scheduler.step()
                    global_step += 1
                else:
                    skipped_updates += 1
                remaining = len(loader) - (batch_index + 1)
                batch_group_size = min(args.gradient_accumulation_steps, remaining) if remaining else 0
                if update_succeeded and global_step % 100 == 0:
                    print(f"epoch={epoch_index + 1} step={global_step}/{total_steps} "
                          f"train_loss={running_loss / max(running_count, 1):.4f}", flush=True)
                    running_loss, running_count = 0.0, 0

        valid_loss = evaluate_loss(model, valid_dataset, collator, input_device, args.batch_size)
        improved = valid_loss < best_valid_loss
        if improved:
            best_valid_loss = valid_loss
            best_dir = args.output_dir / "best"
            if best_dir.exists():
                shutil.rmtree(best_dir)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
        checkpoint_dir = args.output_dir / f"checkpoint-epoch-{epoch_index + 1:02d}"
        save_checkpoint(model, tokenizer, optimizer, scaler, scheduler, checkpoint_dir,
                        epoch_index + 1, global_step, best_valid_loss, args.seed, run_config)
        record = {
            "epoch": epoch_index + 1,
            "global_step": global_step,
            "valid_loss": valid_loss,
            "best_valid_loss": best_valid_loss,
            "best_checkpoint_updated": improved,
            "skipped_updates": skipped_updates,
            "epoch_seconds": round(time.monotonic() - epoch_start, 2),
        }
        with metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)


if __name__ == "__main__":
    main()
