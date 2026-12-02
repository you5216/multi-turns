"""Scan d-chi noise strengths on a fixed validation subset."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from ..conversation.runner import CleanCondition, DPCondition, run_sample
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def save_condition(samples: list[dict], records: list[dict], path: Path) -> dict:
    report = evaluate_records(samples, records)
    errors = report.pop("errors")
    with path.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    with path.with_suffix(".metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with path.with_suffix(".errors.jsonl").open("w", encoding="utf-8") as stream:
        for row in errors:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return report["conditions"][records[0]["condition"]]["overall"]


def run(args) -> None:
    prepared = load_prepared(args.data)
    samples = prepared["samples"][:args.limit] if args.limit else prepared["samples"]
    if not samples:
        raise ValueError("selected data split is empty")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PROJECT.resolve())
    except ValueError as exc:
        raise ValueError(f"output directory must be inside {PROJECT}") from exc
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    if not args.data.is_file() or not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("data, base model, and LoRA adapter paths must exist")
    if len(set(args.etas)) != len(args.etas):
        raise ValueError("eta values must be unique")

    output_dir.mkdir(parents=True, exist_ok=True)
    backend = QwenBackend(args.model, max_input_tokens=args.max_input_tokens,
                          adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    print(f"Samples={len(samples)} labels={len(prepared['metadata']['candidate_labels'])}",
          flush=True)
    print(f"Devices={backend.device_summary()} eta_values={args.etas} ",
          f"clip={args.max_embedding_norm}", flush=True)

    summaries = {}
    conditions = [("clean", CleanCondition())]
    conditions.extend((f"dp_eta_{eta:g}", DPCondition(eta)) for eta in args.etas)
    for name, condition in conditions:
        records = []
        path = output_dir / f"{name}.jsonl"
        for index, sample in enumerate(samples, 1):
            record = run_sample(sample, backend, condition, condition_name=name,
                                base_seed=args.seed)
            record.update({"base_model": str(args.model.resolve()),
                           "lora_adapter": str(args.adapter.resolve())})
            if isinstance(condition, DPCondition):
                record["dp"]["max_embedding_norm"] = args.max_embedding_norm
            records.append(record)
            if index % args.log_every == 0 or index == len(samples):
                print(f"{name} {index}/{len(samples)}", flush=True)
        summary = save_condition(samples, records, path)
        summaries[name] = {key: summary[key] for key in
                            ("count", "accuracy", "macro_f1", "invalid_output_rate")}
        print(f"{name} metrics={summaries[name]}", flush=True)

    config = {"sample_count": len(samples), "split": str(args.data.resolve()),
              "sample_ids": [sample["sample_id"] for sample in samples],
              "base_model": str(args.model.resolve()),
              "lora_adapter": str(args.adapter.resolve()), "seed": args.seed,
              "dp": {"mechanism": "d-chi embedding perturbation", "eta_values": args.etas,
                     "max_embedding_norm": args.max_embedding_norm,
                     "scope": "each answerer user utterance; final classification question excluded"},
              "experiments": summaries}
    with (output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/dp_eta_sweep")
    parser.add_argument("--etas", type=float, nargs="+",
                        default=[5000, 50000, 100000, 250000])
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261120)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--max-input-tokens", type=int, default=40960)
    args = parser.parse_args()
    if any(eta <= 0 for eta in args.etas):
        parser.error("all eta values must be positive")
    if args.max_embedding_norm <= 0 or args.log_every < 1 or args.max_input_tokens < 1:
        parser.error("clip norm, log interval, and max input tokens must be positive")
    if args.limit < 1:
        parser.error("limit must be positive")
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
