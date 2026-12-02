"""Classify each saved closed-loop user utterance in isolation under Clean and DP."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from ..conversation.runner import CleanCondition, DPCondition, call_seed
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def read_trajectories(path: Path) -> dict[str, dict]:
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row.get("condition") != "clean":
                raise ValueError("trajectory file must contain clean records")
            sample_id = row["sample_id"]
            if sample_id in rows:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            rows[sample_id] = row
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--trajectory", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if not output.is_relative_to(PROJECT.resolve()):
        parser.error(f"output must be inside {PROJECT}")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    if args.dp_eta <= 0 or args.max_embedding_norm <= 0:
        parser.error("eta and max embedding norm must be positive")

    prepared = load_prepared(args.data)
    sample_by_id = {sample["sample_id"]: sample for sample in prepared["samples"]}
    trajectories = read_trajectories(args.trajectory)
    if not set(trajectories) <= set(sample_by_id):
        raise ValueError("trajectory file contains sample IDs absent from data")
    ids = list(trajectories)
    if args.limit is not None:
        ids = ids[:args.limit]
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    print(f"Loaded model on {backend.device_summary()}; {len(ids)} samples", flush=True)
    conditions = {"clean": CleanCondition(), "dp": DPCondition(args.dp_eta)}
    result_path = output / "single_turn_reset.jsonl"
    count = 0
    with result_path.open("w", encoding="utf-8") as stream:
        for sample_id in ids:
            sample = sample_by_id[sample_id]
            trajectory = trajectories[sample_id]["trajectory"]
            if len(trajectory) != sample["simulation_rounds"]:
                raise ValueError(f"{sample_id}: trajectory length mismatch")
            for turn in trajectory:
                position = turn["round"]
                user_message = turn["user"]
                for condition_name, condition in conditions.items():
                    kwargs = ({"sample_id": f"{sample_id}:reset:{position}",
                               "user_message_index": 0}
                              if isinstance(condition, DPCondition) else {})
                    raw = condition.generate_answer(
                        backend, [{"role": "user", "content": user_message}],
                        sample["final_classification"]["question"], is_final=True,
                        max_new_tokens=32, temperature=0.0,
                        seed=call_seed(args.seed, sample_id, "reset", position), **kwargs,
                    ).strip()
                    record = {
                        "sample_id": sample_id,
                        "condition": condition_name,
                        "turn_position": position,
                        "simulation_rounds": sample["simulation_rounds"],
                        "expected_label": sample["final_classification"]["expected_label"],
                        "user_message": user_message,
                        "classification": {"raw_output": raw},
                    }
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                    stream.flush()
                    count += 1
            if len(ids) <= 10 or count and count % 20 == 0:
                print(f"completed {sample_id}; {count} isolated classifications", flush=True)

    labels = set(prepared["metadata"]["candidate_labels"])
    results = {name: [] for name in conditions}
    by_position = {name: {} for name in conditions}
    with result_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            raw = row["classification"]["raw_output"].strip()
            correct = raw in labels and raw == row["expected_label"]
            results[row["condition"]].append(correct)
            by_position[row["condition"]].setdefault(str(row["turn_position"]), []).append(correct)
    summary = {
        "sample_count": len(ids),
        "utterance_count": count // 2,
        "classification_count": count,
        "protocol": "classify each user utterance alone with no prior assistant or user turns; DP applies only to that utterance",
        "dp_eta": args.dp_eta,
        "accuracy": {name: sum(values) / len(values) for name, values in results.items()},
        "by_turn_position": {
            name: {position: {"count": len(values), "accuracy": sum(values) / len(values)}
                   for position, values in sorted(groups.items(), key=lambda pair: int(pair[0]))}
            for name, groups in by_position.items()
        },
        "results_file": str(result_path.resolve()),
    }
    (output / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
