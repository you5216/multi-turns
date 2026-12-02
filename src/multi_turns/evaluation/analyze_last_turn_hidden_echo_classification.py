"""Summarize exact-match accuracy for the paired final classification calls."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from ..data.loader import load_prepared

ARMS = ("A_first_dp", "B_first_dp_echo", "C_both_dp", "D_both_dp_echo")
PROJECT = Path(__file__).resolve().parents[3]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    a = p.parse_args()
    root = a.input.resolve()
    root.relative_to((PROJECT / "results").resolve())
    records = []
    errors = defaultdict(int)
    for path in sorted(root.glob("shard_*/classifications.jsonl")):
        with path.open(encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    for path in sorted(root.glob("shard_*/errors.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                error = json.loads(line)
                if error.get("arm"):
                    errors[error["arm"]] += 1
                else:
                    errors["sample"] += 1
    labels = load_prepared(a.data)["metadata"]["candidate_labels"]
    result = {"trajectory_samples_classified": len(records), "arms": {},
              "protocol": "strict exact-match; missing/error/non-label predictions count incorrect",
              "sample_errors": errors.get("sample", 0)}
    for arm in ARMS:
        gold_counts = defaultdict(int)
        predicted_counts = defaultdict(int)
        tp = defaultdict(int)
        correct = valid = 0
        for row in records:
            branch = row.get("arms", {}).get(arm, {})
            gold, pred = row["gold"], branch.get("prediction")
            gold_counts[gold] += 1
            if pred in labels:
                valid += 1
                predicted_counts[pred] += 1
                if pred == gold:
                    correct += 1
                    tp[gold] += 1
        f1s = []
        supported = [label for label in labels if gold_counts[label] > 0]
        for label in supported:
            denom = 2 * tp[label] + (predicted_counts[label] - tp[label]) + (gold_counts[label] - tp[label])
            f1s.append((2 * tp[label] / denom) if denom else 0.0)
        n = len(records)
        result["arms"][arm] = {
            "correct": correct, "n": n, "accuracy": correct / n if n else None,
            "valid_exact_label": valid, "invalid_or_failed": n - valid,
            "macro_f1_supported": sum(f1s) / len(supported) if supported else None,
            "generation_errors": errors.get(arm, 0),
        }
    (root / "accuracy_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
