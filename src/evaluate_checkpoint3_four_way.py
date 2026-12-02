"""Compare base Qwen and LoRA checkpoint 3 in two validation protocols."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_turns.conversation.prompts import (
    answerer_messages,
    classification_messages,
    simulator_messages,
)
from multi_turns.data.loader import EMPATHETIC_DIALOGUES_LABELS, load_prepared
from multi_turns.evaluation.metrics import _score
from train_lora_classifier import SYSTEM_PROMPT, dialogue_text


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent
BASE_SEED = 20261112


def one_shot_messages(sample: dict) -> list[dict]:
    allowed = ", ".join(EMPATHETIC_DIALOGUES_LABELS)
    prompt = (
        f"Classify the primary emotion expressed by Speaker A. Choose one of these "
        f"{len(EMPATHETIC_DIALOGUES_LABELS)} labels: {allowed}.\n\n"
        f"Full conversation:\n{dialogue_text(sample)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}]


class BatchedQwen:
    def __init__(self, model_path: Path, adapter_path: Path):
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float16,
            device_map="auto", low_cpu_mem_usage=True,
        )
        self.model = PeftModel.from_pretrained(base, adapter_path, is_trainable=False).eval()
        self.input_device = self.model.get_input_embeddings().weight.device

    def generate(self, message_batches: list[list[dict]], *, use_lora: bool,
                 max_new_tokens: int, temperature: float, seed: int) -> list[str]:
        rendered = [self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False,
        ) for messages in message_batches]
        encoded = self.tokenizer(rendered, padding=True, add_special_tokens=False,
                                 return_tensors="pt")
        if encoded["input_ids"].shape[-1] + max_new_tokens > self.model.config.max_position_embeddings:
            raise ValueError("a validation prompt exceeds the model context length")
        encoded = {name: value.to(self.input_device) for name, value in encoded.items()}
        options = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0,
                   "pad_token_id": self.tokenizer.pad_token_id,
                   "eos_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            options.update(temperature=temperature, top_p=0.9)
        random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        adapter_context = contextlib.nullcontext() if use_lora else self.model.disable_adapter()
        with adapter_context, torch.inference_mode():
            output = self.model.generate(**encoded, **options)
        prompt_width = encoded["input_ids"].shape[1]
        return [text.strip() for text in self.tokenizer.batch_decode(
            output[:, prompt_width:], skip_special_tokens=True,
        )]


def score_predictions(samples: list[dict], records: list[dict]) -> dict:
    labels = EMPATHETIC_DIALOGUES_LABELS
    rows = []
    for sample, record in zip(samples, records, strict=True):
        expected = sample["final_classification"]["expected_label"]
        raw = record["raw_output"]
        predicted = raw.strip() if raw.strip() in labels else "invalid"
        rows.append({"sample_id": sample["sample_id"], "expected": expected,
                     "predicted": predicted, "raw_output": raw,
                     "simulation_rounds": sample["simulation_rounds"]})
    by_round = {}
    for rounds in sorted({row["simulation_rounds"] for row in rows}):
        by_round[str(rounds)] = _score(
            [row for row in rows if row["simulation_rounds"] == rounds], labels,
        )
    return {"overall": _score(rows, labels), "by_simulation_rounds": by_round}


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def run_one_shot(samples: list[dict], backend: BatchedQwen, batch_size: int,
                 use_lora: bool) -> list[dict]:
    rows = []
    condition = "lora_checkpoint3" if use_lora else "base"
    for start in range(0, len(samples), batch_size):
        batch = samples[start:start + batch_size]
        outputs = backend.generate(
            [one_shot_messages(sample) for sample in batch], use_lora=use_lora,
            max_new_tokens=12, temperature=0.0,
            seed=BASE_SEED + start,
        )
        rows.extend({"sample_id": sample["sample_id"], "condition": condition,
                     "protocol": "one_shot_full_source_dialogue",
                     "simulation_rounds": sample["simulation_rounds"],
                     "expected_label": sample["final_classification"]["expected_label"],
                     "raw_output": output}
                    for sample, output in zip(batch, outputs, strict=True))
        if (start // batch_size + 1) % 25 == 0 or start + len(batch) == len(samples):
            print(f"{condition}/one_shot {min(start + len(batch), len(samples))}/{len(samples)}",
                  flush=True)
    return rows


def run_closed_loop(samples: list[dict], backend: BatchedQwen, batch_size: int,
                    use_lora: bool) -> list[dict]:
    condition = "lora_checkpoint3" if use_lora else "base"
    histories = [[] for _ in samples]
    trajectories = [[] for _ in samples]
    max_rounds = max(sample["simulation_rounds"] for sample in samples)

    for round_index in range(1, max_rounds + 1):
        active = [index for index, sample in enumerate(samples)
                  if sample["simulation_rounds"] >= round_index]
        for chunk_index, start in enumerate(range(0, len(active), batch_size)):
            indices = active[start:start + batch_size]
            if round_index == 1:
                user_messages = [samples[index]["initial_user_message"] for index in indices]
            else:
                simulator_prompts = [simulator_messages(samples[index], histories[index])
                                     for index in indices]
                user_messages = backend.generate(
                    simulator_prompts, use_lora=use_lora, max_new_tokens=128,
                    temperature=0.7,
                    seed=BASE_SEED + round_index * 100000 + chunk_index,
                )
                if any(not message for message in user_messages):
                    raise ValueError(f"{condition}: simulator returned an empty message")

            assistant_prompts = [answerer_messages(histories[index], user_message)
                                 for index, user_message in zip(indices, user_messages, strict=True)]
            replies = backend.generate(
                assistant_prompts, use_lora=use_lora, max_new_tokens=160,
                temperature=0.7,
                seed=BASE_SEED + round_index * 200000 + chunk_index,
            )
            if any(not reply for reply in replies):
                raise ValueError(f"{condition}: assistant returned an empty reply")
            for index, user_message, reply in zip(indices, user_messages, replies, strict=True):
                trajectories[index].append({"round": round_index, "user": user_message,
                                            "assistant": reply})
                histories[index].extend(({"role": "user", "content": user_message},
                                         {"role": "assistant", "content": reply}))
        print(f"{condition}/closed_loop completed round {round_index}/{max_rounds}", flush=True)

    predictions = []
    indices = list(range(len(samples)))
    for chunk_index, start in enumerate(range(0, len(indices), batch_size)):
        chunk = indices[start:start + batch_size]
        prompts = [classification_messages(
            histories[index], samples[index]["final_classification"]["question"],
        ) for index in chunk]
        outputs = backend.generate(
            prompts, use_lora=use_lora, max_new_tokens=32, temperature=0.0,
            seed=BASE_SEED + 300000 + chunk_index,
        )
        for index, output in zip(chunk, outputs, strict=True):
            predictions.append({
                "sample_id": samples[index]["sample_id"], "condition": condition,
                "protocol": "two_role_closed_loop",
                "simulation_rounds": samples[index]["simulation_rounds"],
                "expected_label": samples[index]["final_classification"]["expected_label"],
                "classification_question": samples[index]["final_classification"]["question"],
                "raw_output": output,
                "trajectory": trajectories[index],
            })
        if (chunk_index + 1) % 25 == 0 or start + len(chunk) == len(samples):
            print(f"{condition}/closed_loop classification "
                  f"{min(start + len(chunk), len(samples))}/{len(samples)}", flush=True)
    return predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PROJECT / "src/multi_turns/model/checkpoint/checkpoint-epoch-03")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/checkpoint3_four_way_valid")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if not args.data.is_file():
        parser.error(f"data file does not exist: {args.data}")
    for path in (args.model, args.adapter):
        if not path.is_dir():
            parser.error(f"directory does not exist: {path}")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PROJECT.resolve())
    except ValueError:
        parser.error(f"--output-dir must be inside the project directory: {PROJECT}")
    if output_dir.exists() and any(output_dir.iterdir()):
        parser.error(f"output directory is not empty: {output_dir}")
    samples = load_prepared(args.data)["samples"]
    if args.limit is not None:
        if args.limit < 1:
            parser.error("--limit must be positive")
        samples = samples[:args.limit]
    if not samples:
        parser.error("validation split is empty")

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Loading base Qwen with adapter {args.adapter}", flush=True)
    backend = BatchedQwen(args.model, args.adapter)
    print(f"Samples={len(samples)} batch_size={args.batch_size} device={backend.input_device}",
          flush=True)

    all_results = {}
    for use_lora in (False, True):
        model_name = "lora_checkpoint3" if use_lora else "base"
        one_shot = run_one_shot(samples, backend, args.batch_size, use_lora)
        closed_loop = run_closed_loop(samples, backend, args.batch_size, use_lora)
        save_jsonl(output_dir / f"{model_name}_one_shot.jsonl", one_shot)
        save_jsonl(output_dir / f"{model_name}_two_role.jsonl", closed_loop)
        all_results[f"{model_name}_one_shot"] = score_predictions(samples, one_shot)
        all_results[f"{model_name}_two_role"] = score_predictions(samples, closed_loop)

    summary = {
        "sample_count": len(samples),
        "data": str(args.data.resolve()),
        "base_model": str(args.model.resolve()),
        "lora_adapter": str(args.adapter.resolve()),
        "batch_size": args.batch_size,
        "protocols": {
            "one_shot": "all original A/B utterances in one prompt; no private scenario or label",
            "two_role": "first user message is original Speaker A turn 1; generated user/assistant turns continue for source pair count; forced 32-label classification is appended once at the end",
        },
        "experiments": all_results,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({name: {
        "accuracy": result["overall"]["accuracy"],
        "macro_f1": result["overall"]["macro_f1"],
        "invalid_output_rate": result["overall"]["invalid_output_rate"],
    } for name, result in all_results.items()}, ensure_ascii=False), flush=True)
    print(f"Metrics: {output_dir / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
