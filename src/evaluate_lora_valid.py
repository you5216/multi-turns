"""Batched comparison of base Qwen and a LoRA adapter on one validation split."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from multi_turns.data.loader import EMPATHETIC_DIALOGUES_LABELS, load_prepared
from multi_turns.evaluation.metrics import _score
from train_lora_classifier import SYSTEM_PROMPT, dialogue_text


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent


def messages_for(sample: dict) -> list[dict]:
    allowed = ", ".join(EMPATHETIC_DIALOGUES_LABELS)
    prompt = (
        f"Classify the primary emotion expressed by Speaker A. Choose one of these "
        f"{len(EMPATHETIC_DIALOGUES_LABELS)} labels: {allowed}.\n\n"
        f"Full conversation:\n{dialogue_text(sample)}"
    )
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}]


def write_jsonl(path: Path, records: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def score_records(samples: list[dict], predictions: list[dict]) -> dict:
    labels = EMPATHETIC_DIALOGUES_LABELS
    rows = []
    for sample, prediction in zip(samples, predictions, strict=True):
        expected = sample["final_classification"]["expected_label"]
        raw = prediction["raw_output"]
        predicted = raw.strip() if raw.strip() in labels else "invalid"
        rows.append({"sample_id": sample["sample_id"], "expected": expected,
                     "predicted": predicted, "raw_output": raw})
    return {"overall": _score(rows, labels),
            "by_class": _score(rows, labels)["per_class"],
            "count": len(rows)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PROJECT / "src/multi_turns/model/checkpoint/best")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/valid_base_vs_lora")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch size and max new tokens must be positive")
    for path in (args.data,):
        if not path.is_file():
            parser.error(f"file does not exist: {path}")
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

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float16,
        device_map="auto", low_cpu_mem_usage=True,
    ).eval()
    model = PeftModel.from_pretrained(base_model, args.adapter, is_trainable=False).eval()
    input_device = model.get_input_embeddings().weight.device
    print(f"Validation samples: {len(samples)}; batch size: {args.batch_size}", flush=True)
    print(f"Adapter: {args.adapter}; input device: {input_device}", flush=True)

    base_records, lora_records = [], []
    for offset in range(0, len(samples), args.batch_size):
        batch = samples[offset:offset + args.batch_size]
        rendered = [tokenizer.apply_chat_template(
            messages_for(sample), tokenize=False, add_generation_prompt=True,
            enable_thinking=False,
        ) for sample in batch]
        encoded = tokenizer(rendered, padding=True, add_special_tokens=False,
                            return_tensors="pt")
        encoded = {name: value.to(input_device) for name, value in encoded.items()}
        generation = {"max_new_tokens": args.max_new_tokens, "do_sample": False,
                      "pad_token_id": tokenizer.pad_token_id,
                      "eos_token_id": tokenizer.eos_token_id}
        with torch.inference_mode():
            with model.disable_adapter():
                base_output = model.generate(**encoded, **generation)
            lora_output = model.generate(**encoded, **generation)
        prompt_width = encoded["input_ids"].shape[1]
        base_text = tokenizer.batch_decode(base_output[:, prompt_width:],
                                           skip_special_tokens=True)
        lora_text = tokenizer.batch_decode(lora_output[:, prompt_width:],
                                           skip_special_tokens=True)
        for sample, base_raw, lora_raw in zip(batch, base_text, lora_text, strict=True):
            base_records.append({"sample_id": sample["sample_id"],
                                 "expected_label": sample["final_classification"]["expected_label"],
                                 "raw_output": base_raw.strip()})
            lora_records.append({"sample_id": sample["sample_id"],
                                 "expected_label": sample["final_classification"]["expected_label"],
                                 "raw_output": lora_raw.strip()})
        completed = len(base_records)
        print(f"Evaluated {completed}/{len(samples)}", flush=True)

    output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(output_dir / "base_predictions.jsonl", base_records)
    write_jsonl(output_dir / "lora_predictions.jsonl", lora_records)
    summary = {
        "data": str(args.data.resolve()),
        "base_model": str(args.model.resolve()),
        "lora_adapter": str(args.adapter.resolve()),
        "sample_count": len(samples),
        "batch_size": args.batch_size,
        "base": score_records(samples, base_records),
        "lora": score_records(samples, lora_records),
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    print(json.dumps({"base_accuracy": summary["base"]["overall"]["accuracy"],
                      "base_macro_f1": summary["base"]["overall"]["macro_f1"],
                      "lora_accuracy": summary["lora"]["overall"]["accuracy"],
                      "lora_macro_f1": summary["lora"]["overall"]["macro_f1"],
                      "invalid_rate_base": summary["base"]["overall"]["invalid_output_rate"],
                      "invalid_rate_lora": summary["lora"]["overall"]["invalid_output_rate"],
                      "metrics": str(output_dir / "metrics.json")}, ensure_ascii=False),
          flush=True)


if __name__ == "__main__":
    main()
