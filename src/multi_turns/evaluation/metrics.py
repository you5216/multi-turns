"""Evaluation with strict label parsing and invalid-output accounting."""

from __future__ import annotations

from collections import defaultdict

from ..data.loader import labels_for_samples


def _score(rows: list[dict], labels: tuple[str, ...]) -> dict:
    matrix = {actual: {pred: 0 for pred in (*labels, "invalid")} for actual in labels}
    for row in rows:
        matrix[row["expected"]][row["predicted"]] += 1
    supported = [label for label in labels if sum(matrix[label].values())]
    per_class = {}
    for label in labels:
        tp = matrix[label][label]
        support = sum(matrix[label].values())
        predicted = sum(matrix[actual][label] for actual in labels)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"support": support, "precision": precision, "recall": recall, "f1": f1}
    total = len(rows)
    return {"count": total,
            "accuracy": sum(row["expected"] == row["predicted"] for row in rows) / total if total else 0,
            "macro_f1": sum(per_class[label]["f1"] for label in supported) / len(supported) if supported else 0,
            "macro_f1_labels": supported,
            "invalid_output_rate": sum(row["predicted"] == "invalid" for row in rows) / total if total else 0,
            "per_class": per_class, "confusion_matrix": matrix}


def evaluate_records(samples: list[dict], records: list[dict]) -> dict:
    index = {sample["sample_id"]: sample for sample in samples}
    labels = labels_for_samples(samples)
    seen = set()
    grouped = defaultdict(list)
    errors = []
    for record in records:
        sample_id, condition = record["sample_id"], record["condition"]
        key = condition, sample_id
        if key in seen:
            raise ValueError(f"duplicate result: {condition}/{sample_id}")
        seen.add(key)
        if sample_id not in index:
            raise ValueError(f"unknown sample_id: {sample_id}")
        sample = index[sample_id]
        rounds = sample["simulation_rounds"]
        trajectory = record["trajectory"]
        if record["simulation_rounds"] != rounds or len(trajectory) != rounds:
            raise ValueError(f"{sample_id}: wrong simulation round count")
        if not trajectory or trajectory[0]["user"] != sample["initial_user_message"]:
            raise ValueError(f"{sample_id}: first user message changed")
        if any(turn["round"] != n or not turn["user"] or not turn["assistant"]
               for n, turn in enumerate(trajectory, 1)):
            raise ValueError(f"{sample_id}: malformed trajectory")
        if record["classification"]["question"] != sample["final_classification"]["question"]:
            raise ValueError(f"{sample_id}: classification question mismatch")
        expected = sample["final_classification"]["expected_label"]
        raw = record["classification"]["raw_output"]
        predicted = raw.strip() if raw.strip() in labels else "invalid"
        row = {"sample_id": sample_id, "expected": expected, "predicted": predicted,
               "raw_output": raw, "simulation_rounds": rounds}
        grouped[condition].append(row)
        if predicted != expected:
            errors.append({"condition": condition, **row})
    conditions = {}
    for condition, rows in sorted(grouped.items()):
        by_round = defaultdict(list)
        for row in rows:
            by_round[row["simulation_rounds"]].append(row)
        conditions[condition] = {
            "overall": _score(rows, labels),
            "by_simulation_rounds": {str(n): _score(group, labels)
                                     for n, group in sorted(by_round.items())},
        }
    return {"conditions": conditions, "errors": errors}
