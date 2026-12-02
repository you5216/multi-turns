"""Compare the latest role prompts with and without LoRA on the simulator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ..conversation.runner import CleanCondition, run_sample
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent
SEED = 20261123


def run(args) -> None:
    samples = load_prepared(args.data)["samples"]
    samples = samples[:args.limit] if args.limit else samples
    if not samples:
        raise ValueError("selected data split is empty")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PROJECT.resolve())
    except ValueError as exc:
        raise ValueError(f"output directory must be inside {PROJECT}") from exc
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    for path in (args.data, args.model, args.adapter):
        if not path.exists():
            raise ValueError(f"path does not exist: {path}")
    if not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("model and adapter paths must be directories")

    output_dir.mkdir(parents=True, exist_ok=True)
    backend = QwenBackend(args.model, adapter_path=args.adapter)
    print(f"Samples={len(samples)} devices={backend.device_summary()}", flush=True)
    conditions = [
        ("assistant_lora_only", False),
        ("simulator_and_assistant_lora", True),
    ]
    all_records = []
    for name, simulator_use_lora in conditions:
        records = []
        for index, sample in enumerate(samples, 1):
            record = run_sample(
                sample, backend, CleanCondition(), condition_name=name,
                base_seed=SEED, simulator_use_lora=simulator_use_lora,
            )
            record.update({
                "base_model": str(args.model.resolve()),
                "assistant_lora_adapter": str(args.adapter.resolve()),
                "simulator_lora_adapter": (
                    str(args.adapter.resolve()) if simulator_use_lora else None
                ),
            })
            records.append(record)
            if index % args.log_every == 0 or index == len(samples):
                print(f"{name} {index}/{len(samples)}", flush=True)
        with (output_dir / f"{name}.jsonl").open("w", encoding="utf-8") as stream:
            for record in records:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        all_records.extend(records)

    report = evaluate_records(samples, all_records)
    conditions_report = report["conditions"]
    summary = {
        "sample_count": len(samples),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "data": str(args.data.resolve()),
        "base_model": str(args.model.resolve()),
        "assistant_lora_adapter": str(args.adapter.resolve()),
        "simulator_lora_adapter": str(args.adapter.resolve()),
        "simulator_adapter_note": (
            "The existing assistant checkpoint-2 LoRA is reused for the simulator; "
            "this is not a separately user-fine-tuned adapter."
        ),
        "seed": SEED,
        "prompt_source": str((PACKAGE / "conversation/prompts.py").resolve()),
        "experiments": {
            name: conditions_report[name]["overall"]
            for name, _ in conditions
        },
    }
    with (output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with (output_dir / "errors.jsonl").open("w", encoding="utf-8") as stream:
        for error in report["errors"]:
            stream.write(json.dumps(error, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/role_lora_prompt_test_20261123")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1 or args.log_every < 1:
        parser.error("limit and log interval must be positive")
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
