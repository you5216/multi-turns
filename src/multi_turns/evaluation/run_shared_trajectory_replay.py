"""Replay one saved user trajectory under DP and DP+HiddenEcho conditions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from ..conversation.runner import DPCondition, DPHiddenEchoCondition
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records
from .run_rollout_diagnostics import run_fixed_sample


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def read_reference(path: Path) -> dict[str, dict]:
    by_id = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("condition") != "clean":
                raise ValueError("reference trajectory file must contain clean records")
            sample_id = row["sample_id"]
            if sample_id in by_id:
                raise ValueError(f"duplicate reference trajectory: {sample_id}")
            by_id[sample_id] = row
    return by_id


def run(args) -> None:
    prepared = load_prepared(args.data)
    reference = read_reference(args.reference_trajectory)
    sample_by_id = {sample["sample_id"]: sample for sample in prepared["samples"]}
    unknown = set(reference) - set(sample_by_id)
    if unknown:
        raise ValueError(f"reference contains unknown sample IDs: {sorted(unknown)[:3]}")
    samples = [sample_by_id[sample_id] for sample_id in reference]
    if args.limit is not None:
        selected_ids = set(list(reference)[:args.limit])
        samples = [sample for sample in samples if sample["sample_id"] in selected_ids]
        reference = {sample_id: record for sample_id, record in reference.items()
                     if sample_id in selected_ids}
    if not samples:
        raise ValueError("selected split is empty")
    for sample in samples:
        trajectory = reference[sample["sample_id"]]["trajectory"]
        if (len(trajectory) != sample["simulation_rounds"]
                or any(turn.get("round") != index for index, turn in enumerate(trajectory, 1))
                or any(not turn.get("user") for turn in trajectory)):
            raise ValueError(f"{sample['sample_id']}: invalid saved trajectory")
    output_dir = args.output_dir.resolve()
    if not output_dir.is_relative_to(PROJECT.resolve()):
        raise ValueError(f"output must be inside {PROJECT}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    for path in (args.data, args.model, args.adapter, args.hidden_echo):
        if not path.exists():
            raise ValueError(f"required path does not exist: {path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          hidden_echo_path=args.hidden_echo,
                          dp_max_embedding_norm=args.max_embedding_norm)
    conditions = {"dp": DPCondition(args.dp_eta),
                  "dp_hidden_echo": DPHiddenEchoCondition(args.dp_eta)}
    summaries = {}
    for name, condition in conditions.items():
        records = []
        path = output_dir / f"shared_clean_simulator_trajectory_{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for index, sample in enumerate(samples, 1):
                user_messages = [turn["user"] for turn in reference[sample["sample_id"]]["trajectory"]]
                record = run_fixed_sample(
                    sample, backend, condition, condition_name=name,
                    base_seed=args.seed, simulator_use_lora=False,
                    user_messages_override=user_messages,
                )
                record.update({"dialogue_mode": "shared_clean_simulator_trajectory",
                               "base_model": str(args.model.resolve()),
                               "lora_adapter": str(args.adapter.resolve()),
                               "reference_trajectory": str(args.reference_trajectory.resolve())})
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
                if index % args.log_every == 0 or index == len(samples):
                    print(f"{name} {index}/{len(samples)}", flush=True)
        report = evaluate_records(samples, records)
        metric_path = output_dir / f"shared_clean_simulator_trajectory_{name}.metrics.json"
        metric_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        overall = report["conditions"][name]["overall"]
        summaries[name] = {key: overall[key] for key in
                           ("count", "accuracy", "macro_f1", "invalid_output_rate")}

    clean_records = list(reference.values())
    clean_by_id = {record["sample_id"]: record for record in clean_records}
    clean_ordered = [clean_by_id[sample["sample_id"]] for sample in samples]
    clean_metrics = evaluate_records(samples, clean_ordered)
    overall = clean_metrics["conditions"]["clean"]["overall"]
    summaries["clean"] = {key: overall[key] for key in
                           ("count", "accuracy", "macro_f1", "invalid_output_rate")}
    report = {
        "sample_count": len(samples),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "base_seed": args.seed,
        "reference_trajectory": str(args.reference_trajectory.resolve()),
        "base_model": str(args.model.resolve()),
        "lora_adapter": str(args.adapter.resolve()),
        "hidden_echo_checkpoint": str(args.hidden_echo.resolve()),
        "dp": {"mechanism": "d-chi embedding perturbation", "eta": args.dp_eta,
               "max_embedding_norm": args.max_embedding_norm,
               "scope": "each fixed user utterance; final classification instruction excluded"},
        "protocol": "all conditions replay exactly the user messages generated in the clean closed-loop trajectory; assistant responses remain condition-specific",
        "experiments": summaries,
    }
    (output_dir / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(json.dumps({"status": "complete", "output": str(output_dir),
                      "experiments": summaries}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--hidden-echo", type=Path,
                        default=PACKAGE / "model/checkpoint/hidden_echo_eta34000_20261123/checkpoint-epoch-01")
    parser.add_argument("--reference-trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--log-every", type=int, default=4)
    args = parser.parse_args()
    if min(args.dp_eta, args.max_embedding_norm, args.log_every) <= 0:
        parser.error("eta, clipping norm, and log interval must be positive")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    run(args)


if __name__ == "__main__":
    main()
