"""Run clean or d-chi protected multi-turn experiments on formatted EmpatheticDialogues."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from multi_turns.conversation.runner import CleanCondition, DPCondition, run_sample
from multi_turns.data.loader import load_prepared
from multi_turns.evaluation.metrics import evaluate_records
from multi_turns.model.qwen import QwenBackend


PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--condition", choices=("clean", "dp"), default="dp")
    parser.add_argument("--dp-eta", type=float, default=5000,
                        help="d-chi parameter; larger values produce lower-magnitude noise")
    parser.add_argument("--seed", type=int, default=20261111)
    parser.add_argument("--limit", type=int, help="limit samples for a smoke test")
    parser.add_argument("--max-input-tokens", type=int, default=40960)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.condition == "dp" and args.dp_eta <= 0:
        parser.error("--dp-eta must be positive")
    if not args.data.is_file():
        parser.error(f"data file does not exist: {args.data}")
    if not args.model.is_dir():
        parser.error(f"model directory does not exist: {args.model}")

    prepared = load_prepared(args.data)
    all_samples = prepared["samples"]
    samples = all_samples[:args.limit] if args.limit else all_samples
    output = args.output or PROJECT / "results" / f"{args.data.stem}_{args.condition}.jsonl"
    output = output.resolve()
    try:
        output.relative_to(PROJECT.resolve())
    except ValueError:
        parser.error(f"--output must be inside the project directory: {PROJECT}")
    if output.exists() and not args.resume:
        parser.error(f"output exists; use --resume or choose another path: {output}")
    records = read_jsonl(output)
    completed = set()
    for line_number, record in enumerate(records, 1):
        if record.get("condition") != args.condition:
            parser.error(f"{output}:{line_number}: condition mismatch")
        sample_id = record["sample_id"]
        if sample_id in completed:
            parser.error(f"{output}:{line_number}: duplicate sample {sample_id}")
        completed.add(sample_id)
    if not completed.issubset({sample["sample_id"] for sample in all_samples}):
        parser.error("existing output contains sample IDs not in the selected data split")
    pending = [sample for sample in samples if sample["sample_id"] not in completed]

    condition = DPCondition(args.dp_eta) if args.condition == "dp" else CleanCondition()
    backend = QwenBackend(args.model, max_input_tokens=args.max_input_tokens)
    print(f"Samples: {len(samples)}; labels: {len(prepared['metadata']['candidate_labels'])}")
    print(f"Device: {backend.device_summary()}; condition={args.condition}; eta={args.dp_eta}",
          flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("a" if args.resume else "w", encoding="utf-8") as stream:
        for index, sample in enumerate(pending, 1):
            result = run_sample(sample, backend, condition,
                                condition_name=args.condition, base_seed=args.seed)
            result["model_path"] = str(args.model.resolve())
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"{args.condition} {index}/{len(pending)} {sample['sample_id']}: "
                  f"{result['classification']['raw_output']}", flush=True)

    selected_ids = {sample["sample_id"] for sample in samples}
    evaluated = [record for record in read_jsonl(output) if record["sample_id"] in selected_ids]
    report = evaluate_records(samples, evaluated)
    errors = report.pop("errors")
    metrics_path = output.with_suffix(".metrics.json")
    metrics_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    with output.with_suffix(".errors.jsonl").open("w", encoding="utf-8") as stream:
        for error in errors:
            stream.write(json.dumps(error, ensure_ascii=False) + "\n")
    print(f"Metrics: {metrics_path}", flush=True)


if __name__ == "__main__":
    main()
