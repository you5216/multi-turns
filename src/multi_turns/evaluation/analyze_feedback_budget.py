"""Paired analysis of fixed, static, feedback and shuffled eta schedules."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from ..data.loader import EMPATHETIC_DIALOGUES_LABELS
from .analyze_paired_transitions import compare


PROJECT = Path(__file__).resolve().parents[3]
VARIANTS = ("fixed", "static_front", "feedback", "shuffled")


def read_rows(path: Path) -> dict[str, dict]:
    rows = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        sample_id = row["sample_id"]
        if sample_id in rows:
            raise ValueError(f"duplicate sample ID: {sample_id}")
        rows[sample_id] = row
    return rows


def analyze(directory: Path, *, seed: int = 20261127) -> dict:
    report = json.loads((directory / "comparison.json").read_text(encoding="utf-8"))
    rows = {name: read_rows(directory / f"{name}.jsonl") for name in VARIANTS}
    ids = list(rows["fixed"])
    if not ids or any(set(group) != set(ids) for group in rows.values()):
        raise ValueError("variants must have identical nonempty sample IDs")
    if set(ids) != set(report["sample_ids"]):
        raise ValueError("comparison file and trajectories disagree")
    if set(ids) & set(report["calibration_sample_ids"]):
        raise ValueError("calibration and evaluation overlap")
    for sample_id in ids:
        records = [rows[name][sample_id] for name in VARIANTS]
        if len({record["expected"] for record in records}) != 1:
            raise ValueError(f"expected label mismatch: {sample_id}")
        if len({record["trajectory"][0]["assistant"] for record in records}) != 1:
            raise ValueError(f"first reply mismatch: {sample_id}")
        if len({tuple(turn["user"] for turn in record["trajectory"])
                for record in records}) != 1:
            raise ValueError(f"user trajectory mismatch: {sample_id}")
    correctness = {name: {sample_id: record["predicted"] == record["expected"]
                          for sample_id, record in group.items()}
                   for name, group in rows.items()}
    labels = set(EMPATHETIC_DIALOGUES_LABELS)
    contrasts = [
        compare(f"{a}_to_{b}", correctness[a], correctness[b],
                seed=seed + i, bootstrap_samples=10000)
        for i, (a, b) in enumerate((
            ("fixed", "static_front"), ("fixed", "feedback"),
            ("static_front", "feedback"), ("shuffled", "feedback")))
    ]
    threshold = report["signal_threshold"]
    high = [sample_id for sample_id in ids if report["signals"][sample_id] >= threshold]
    low = [sample_id for sample_id in ids if report["signals"][sample_id] < threshold]
    def group_score(group):
        return {name: sum(correctness[name][sample_id] for sample_id in group) / len(group)
                for name in VARIANTS} if group else None
    by_rounds = {}
    for rounds in sorted({rows["fixed"][sid]["simulation_rounds"] for sid in ids}):
        group = [sid for sid in ids if rows["fixed"][sid]["simulation_rounds"] == rounds]
        by_rounds[str(rounds)] = {"count": len(group), "accuracies": group_score(group)}
    return {
        "samples": len(ids),
        "calibration_samples": len(report["calibration_sample_ids"]),
        "by_rounds": dict(Counter(rows["fixed"][sid]["simulation_rounds"] for sid in ids)),
        "round_strata": by_rounds,
        "signal_threshold": threshold,
        "high_signal": {"count": len(high), "accuracies": group_score(high)},
        "low_signal": {"count": len(low), "accuracies": group_score(low)},
        "accuracy": group_score(ids),
        "invalid_output_count": {name: sum(
            record["predicted"] not in labels for record in group.values())
            for name, group in rows.items()},
        "feedback_vs_shuffled_schedule_changed": sum(
            rows["feedback"][sid]["etas"] != rows["shuffled"][sid]["etas"] for sid in ids),
        "feedback_vs_fixed_prediction_changed": sum(
            rows["feedback"][sid]["predicted"] != rows["fixed"][sid]["predicted"] for sid in ids),
        "paired_contrasts": contrasts,
        "interpretation_note": "Classification accuracy alone cannot establish privacy, and reply-correction magnitude is not validated as a predictive signal. Interpret paired intervals within this evaluation cohort.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    if not args.directory.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("analysis directory must be inside the project")
    result = analyze(args.directory)
    path = args.directory / "paired_analysis.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
