"""Train a shared Qwen3 HiddenEcho corrector on multi-turn train dialogues."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from ...data.loader import load_prepared
from ...conversation.prompts import answerer_messages
from ...privacy.dchi import UserMessageDP
from ...privacy.encoding import PromptTooLong
from .model import HiddenEcho, HiddenEchoSession, find_qwen3_layers


PACKAGE = Path(__file__).resolve().parents[2]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent
SYSTEM = (
    "You are an emotion classification assistant. Read the full conversation and "
    "identify Speaker A's primary emotion. Output only the exact category label."
)


def training_messages(sample: dict, *, continuation: bool = False,
                      noisy_second: bool = True) -> tuple[list[dict], dict[int, str]]:
    if continuation:
        source = sample["source_reference_turns_review_only"]
        if len(source) < 4 or [t["role"] for t in source[:4]] != [
                "scenario_speaker", "listener", "scenario_speaker", "listener"]:
            raise ValueError("two-turn continuation requires four alternating utterances")
        history = [{"role": "user", "content": source[0]["text"]},
                   {"role": "assistant", "content": source[1]["text"]}]
        messages = answerer_messages(history, source[2]["text"])
        messages.append({"role": "assistant", "content": source[3]["text"]})
        keys = {1: f"{sample['sample_id']}:user-utterance:0"}
        if noisy_second:
            keys[3] = f"{sample['sample_id']}:user-utterance:1"
        return messages, keys
    messages = [{"role": "system", "content": SYSTEM}]
    noise_keys = {}
    user_index = 0
    for turn in sample["source_reference_turns_review_only"]:
        role = "user" if turn["role"] == "scenario_speaker" else "assistant"
        message_index = len(messages)
        messages.append({"role": role, "content": turn["text"]})
        if role == "user":
            noise_keys[message_index] = f"{sample['sample_id']}:user-utterance:{user_index}"
            user_index += 1
    messages.extend((
        {"role": "user", "content": sample["final_classification"]["question"]},
        {"role": "assistant", "content": sample["final_classification"]["expected_label"]},
    ))
    return messages, noise_keys


def encode_training_sample(tokenizer, model, sample: dict, dp: UserMessageDP,
                           max_embedding_norm: float | None = 0.974,
                           max_input_tokens: int | None = None,
                           continuation: bool = False, noisy_second: bool = True):
    messages, noise_keys = training_messages(sample, continuation=continuation,
                                             noisy_second=noisy_second)
    rendered = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False,
    )
    encoded = tokenizer(rendered, add_special_tokens=False, return_offsets_mapping=True,
                        return_tensors="pt")
    token_count = encoded["input_ids"].shape[-1]
    if max_input_tokens is not None and token_count > max_input_tokens and not continuation:
        raise PromptTooLong(f"prompt has {token_count} tokens; limit is {max_input_tokens}")
    offsets = encoded.pop("offset_mapping")[0].tolist()
    input_ids = encoded["input_ids"].to(model.get_input_embeddings().weight.device)
    clean_embeddings = model.get_input_embeddings()(input_ids)
    noisy_embeddings = clean_embeddings.clone()
    cursor = 0
    for message_index, message in enumerate(messages):
        start = rendered.find(message["content"], cursor)
        if start < 0:
            raise ValueError(f"{sample['sample_id']}: cannot align message {message_index}")
        end = start + len(message["content"])
        cursor = end
        key = noise_keys.get(message_index)
        if key is None:
            continue
        positions = [i for i, (left, right) in enumerate(offsets)
                     if left < end and right > start]
        if not positions:
            raise ValueError(f"{sample['sample_id']}: message {message_index} has no tokens")
        position_tensor = torch.tensor(positions, device=input_ids.device)
        noisy_embeddings[0, position_tensor] += dp.noise(
            (len(positions), clean_embeddings.shape[-1]), device=input_ids.device,
            dtype=clean_embeddings.dtype, key=key,
        )
        if max_embedding_norm is not None:
            selected = noisy_embeddings[0, position_tensor]
            norms = selected.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)
            noisy_embeddings[0, position_tensor] = selected * (
                max_embedding_norm / norms
            ).clamp(max=1.0)

    prefix = tokenizer.apply_chat_template(
        messages[:-1], tokenize=True, add_generation_prompt=True, enable_thinking=False,
    )["input_ids"]
    prefix = prefix.tolist() if isinstance(prefix, torch.Tensor) else prefix
    full_ids = encoded["input_ids"][0].tolist()
    if full_ids[:len(prefix)] != prefix:
        raise ValueError(f"{sample['sample_id']}: assistant target is not a token suffix")
    labels = torch.full_like(input_ids, -100)
    labels[:, len(prefix):] = input_ids[:, len(prefix):]
    if continuation:
        if len(prefix) > max_input_tokens - 24:
            raise PromptTooLong("continuation prefix exceeds GPU training budget")
        target_end = min(len(prefix) + 24, input_ids.shape[1])
        if target_end <= len(prefix):
            raise ValueError("continuation target is empty")
        input_ids = input_ids[:, :target_end]
        clean_embeddings = clean_embeddings[:, :target_end]
        noisy_embeddings = noisy_embeddings[:, :target_end]
        labels = labels[:, :target_end]
    attention_mask = torch.ones_like(input_ids)
    return clean_embeddings, noisy_embeddings, labels, attention_mask


def place_corrector(corrector: HiddenEcho, model) -> None:
    _, layers = find_qwen3_layers(model)
    if len(layers) != corrector.num_hidden_layers:
        raise ValueError("Qwen3 and HiddenEcho layer counts differ")
    for block, layer in zip(corrector.layers, layers, strict=True):
        block.to(device=next(layer.parameters()).device)


def accumulation_group_size(step: int, total_steps: int, accumulation_steps: int) -> int:
    """Return the number of samples in this optimizer update, including a short tail."""
    group_start = ((step - 1) // accumulation_steps) * accumulation_steps
    return min(accumulation_steps, total_steps - group_start)


def capture_clean_states(model, clean_embeddings, attention_mask) -> list[torch.Tensor]:
    _, layers = find_qwen3_layers(model)
    states = []
    handles = []
    for layer in layers:
        def capture(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            states.append(hidden.detach())
        handles.append(layer.register_forward_hook(capture))
    try:
        with torch.no_grad():
            model(inputs_embeds=clean_embeddings, attention_mask=attention_mask,
                  use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    if len(states) != len(layers):
        raise RuntimeError("failed to capture every clean Qwen3 layer state")
    return states


def train(args) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    data = load_prepared(args.train_data)
    samples = data["samples"]
    if args.continuation:
        samples = [s for s in samples if s["simulation_rounds"] == 2
                   and len(s["source_reference_turns_review_only"]) >= 4]
    if args.limit_train_samples:
        samples = samples[:args.limit_train_samples]
    if not samples:
        raise ValueError("training split is empty")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to((PROJECT / "src/multi_turns/model/checkpoint").resolve())
    except ValueError as exc:
        raise ValueError("HiddenEcho output must be inside src/multi_turns/model/checkpoint") from exc
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16,
        device_map="auto", low_cpu_mem_usage=True,
    )
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    corrector = HiddenEcho(model.config.hidden_size, model.config.num_hidden_layers,
                           args.reduction_factor)
    place_corrector(corrector, model)
    optimizer = torch.optim.AdamW(corrector.parameters(), lr=args.learning_rate,
                                  weight_decay=args.weight_decay)
    dp = UserMessageDP(args.dp_eta)
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    skipped = 0
    optimizer.zero_grad(set_to_none=True)
    running_loss = 0.0
    update_count = 0

    if args.continuation and args.gradient_accumulation_steps != 1:
        raise ValueError("continuation mode requires accumulation_steps=1 for variable-length safety")
    for epoch in range(args.epochs):
        order = list(range(len(samples)))
        random.Random(args.seed + epoch).shuffle(order)
        running_loss = 0.0
        for step, sample_index in enumerate(order, 1):
            sample = samples[sample_index]
            try:
                clean, noisy, labels, attention_mask = encode_training_sample(
                    tokenizer, model, sample, dp, args.max_embedding_norm,
                    max_input_tokens=(args.max_continuation_tokens if args.continuation else None),
                    continuation=args.continuation, noisy_second=(step % 2 == 0),
                )
            except (PromptTooLong, ValueError) as exc:
                if not args.continuation:
                    raise
                skipped += 1
                continue
            clean_states = capture_clean_states(model, clean, attention_mask)
            session = HiddenEchoSession(corrector, model, clean)
            with session:
                output = model(
                    inputs_embeds=noisy,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=False,
                )
                corrected_states = session.corrected_states
                representation_losses = [
                    F.mse_loss(corrected.float(), target.to(corrected.device).float())
                    / target.to(corrected.device).float().square().mean().clamp_min(1e-6)
                    for corrected, target in zip(corrected_states, clean_states, strict=True)
                    if corrected is not None
                ]
                representation_loss = torch.stack(
                    [loss.to(clean.device) for loss in representation_losses]
                ).mean()
                task_loss = output.loss.to(clean.device)
                total_loss = task_loss + args.representation_loss_weight * representation_loss
                group_size = accumulation_group_size(
                    step, len(order), args.gradient_accumulation_steps,
                )
                (total_loss / group_size).backward()
            running_loss += float(total_loss.detach())
            if step % args.gradient_accumulation_steps == 0 or step == len(order):
                torch.nn.utils.clip_grad_norm_(corrector.parameters(), args.max_grad_norm)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                update_count += 1
            if step % args.log_every == 0 or step == len(order):
                record = {"epoch": epoch + 1, "step": step,
                          "samples": len(order), "loss": running_loss / step,
                          "task_loss": float(output.loss.detach()),
                          "representation_loss": float(representation_loss.detach()),
                       "updates": update_count, "skipped": skipped}
                history.append(record)
                print(json.dumps(record), flush=True)

        epoch_dir = output_dir / f"checkpoint-epoch-{epoch + 1:02d}"
        corrector.save(epoch_dir)
        with (epoch_dir / "training_config.json").open("w", encoding="utf-8") as stream:
            json.dump({"base_model": str(args.model.resolve()),
                       "lora_adapter": str(args.adapter.resolve()),
                       "train_data": str(args.train_data.resolve()),
                       "train_sample_count": len(samples), "epoch": epoch + 1,
                       "dp_mechanism": "d-chi embedding noise",
                       "dp_eta": args.dp_eta, "seed": args.seed,
                       "dp_max_embedding_norm": args.max_embedding_norm,
                       "reduction_factor": args.reduction_factor,
                       "representation_loss_weight": args.representation_loss_weight,
                       "trainable_parameters": sum(p.numel() for p in corrector.parameters()),
                       "objective": ("conversation_continuation" if args.continuation else
                                     "causal label cross entropy on noisy multi-turn source dialogues"),
                       "noise_policy": ("first turn always, second turn alternating" if args.continuation
                                        else "all source user turns"),
                       "max_continuation_tokens": args.max_continuation_tokens,
                       "skipped": skipped},
                      stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    with (output_dir / "training_metrics.jsonl").open("w", encoding="utf-8") as stream:
        for record in history:
            stream.write(json.dumps(record) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--output-dir", type=Path,
                        default=PACKAGE / "model/checkpoint/hidden_echo_multiturn")
    parser.add_argument("--dp-eta", type=float, default=5000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--reduction-factor", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--representation-loss-weight", type=float, default=0.1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--continuation", action="store_true",
                        help="train on ordinary second-turn assistant responses, without emotion labels")
    parser.add_argument("--max-continuation-tokens", type=int, default=256)
    args = parser.parse_args()
    for path in (args.train_data,):
        if not path.is_file():
            parser.error(f"file does not exist: {path}")
    for path in (args.model, args.adapter):
        if not path.is_dir():
            parser.error(f"directory does not exist: {path}")
    if min(args.dp_eta, args.reduction_factor, args.epochs,
           args.gradient_accumulation_steps, args.log_every) <= 0:
        parser.error("eta, reduction factor, epochs, accumulation and log interval must be positive")
    if args.limit_train_samples is not None and args.limit_train_samples < 1:
        parser.error("--limit-train-samples must be positive")
    if args.continuation and args.max_continuation_tokens < 48:
        parser.error("--max-continuation-tokens must be at least 48")
    if args.max_embedding_norm <= 0:
        parser.error("--max-embedding-norm must be positive")
    try:
        train(args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
