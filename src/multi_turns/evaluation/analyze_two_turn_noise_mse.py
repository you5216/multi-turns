"""Summarize aligned two-turn MSE without pooling correlated tokens as samples."""
from __future__ import annotations
import argparse
import csv
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path


def analyze(directory: Path):
    trajectories = [json.loads(line) for line in (directory / "trajectories.jsonl").open(encoding="utf-8")]
    completed_ids = {row["sample_id"] for row in trajectories}
    grouped = defaultdict(list)
    per_sample = defaultdict(dict)
    for line in (directory / "mse.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["sample_id"] not in completed_ids:
            continue
        grouped[(r["round"], r["arm"], r["stage"], r["layer"])].append(r["mse"])
        per_sample[(r["round"], r["arm"], r["stage"], r["layer"])][r["sample_id"]] = r["mse"]
    report = []
    for (turn, arm, stage, layer), values in sorted(grouped.items()):
        report.append({"round": turn, "arm": arm, "stage": stage, "layer": layer,
                       "samples": len(values), "mean_mse": statistics.mean(values),
                       "median_mse": statistics.median(values)})
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    rng = random.Random(20261129)
    final_layer = max(key[3] for key in per_sample)
    bootstrap = []
    for stage in ("question_end", "thinking", "answer"):
        for arm, turn in (("C10", 1), ("C10", 2), ("C01", 2), ("C11", 2), ("interaction", 2)):
            values = list(per_sample.get((turn, arm, stage, final_layer), {}).values())
            if not values:
                continue
            draws = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(2000))
            bootstrap.append({"round": turn, "arm": arm, "stage": stage,
                "layer": final_layer, "samples": len(values), "mean_mse": statistics.mean(values),
                "ci95": [draws[49], draws[1949]]})
    divergent_second_questions = sum(
        row["branches"]["Clean"][1]["user"] != row["branches"]["DP"][1]["user"]
        for row in trajectories)
    divergent_first_answers = sum(
        row["branches"]["Clean"][0]["answer"] != row["branches"]["DP"][0]["answer"]
        for row in trajectories)
    truncated_answers = sum(
        not turn.get("terminated", True)
        for row in trajectories for branch in row["branches"].values() for turn in branch)
    output = {"run": summary, "complete_trajectories": len(completed_ids),
              "divergent_second_questions": divergent_second_questions,
              "divergent_first_answers": divergent_first_answers,
              "truncated_answers": truncated_answers,
              "final_layer_bootstrap": bootstrap,
              "mse_by_round_arm_stage_layer": report}
    (directory / "analysis.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    with (directory / "mse_by_layer.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("round", "arm", "stage", "layer",
            "samples", "mean_mse", "median_mse"))
        writer.writeheader()
        writer.writerows(report)
    draw_svg(directory, report)
    return output


def draw_svg(directory: Path, report: list[dict]):
    targets = ((1, "C10", "#1f77b4"), (2, "C10", "#ff7f0e"),
               (2, "C01", "#2ca02c"), (2, "C11", "#d62728"))
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1050" height="880">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<text x="45" y="32" font-size="22" font-family="sans-serif">Two-turn aligned hidden-state MSE by layer</text>']
    for panel, stage in enumerate(("question_end", "thinking", "answer")):
        top = 65 + panel * 265
        width, height = 750, 195
        subset = [r for r in report if r["stage"] == stage and
                  (r["round"], r["arm"]) in {(t, a) for t, a, _ in targets}]
        if not subset:
            continue
        max_layer = max(r["layer"] for r in subset)
        max_mse = max(r["mean_mse"] for r in subset) or 1.0
        parts.extend([f'<text x="45" y="{top+4}" font-size="17" font-family="sans-serif">{stage}</text>',
                      f'<path d="M70 {top+15} V{top+height+15} H{70+width}" fill="none" stroke="#555"/>',
                      f'<text x="5" y="{top+33}" font-size="12" font-family="sans-serif">{max_mse:.3g}</text>',
                      f'<text x="5" y="{top+height+18}" font-size="12" font-family="sans-serif">0</text>'])
        for index, (turn, arm, color) in enumerate(targets):
            series = sorted((r for r in subset if (r["round"], r["arm"]) == (turn, arm)),
                            key=lambda r: r["layer"])
            if not series:
                continue
            points = " ".join(f'{70+width*r["layer"]/max_layer:.1f},{top+15+height*(1-r["mean_mse"]/max_mse):.1f}'
                              for r in series)
            parts.append(f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2"/>')
            parts.append(f'<text x="840" y="{top+45+index*25}" fill="{color}" font-size="14" font-family="sans-serif">turn {turn} {arm}</text>')
        parts.append(f'<text x="380" y="{top+height+39}" font-size="12" font-family="sans-serif">layer (0–{max_layer})</text>')
    parts.append('</svg>')
    (directory / "mse_by_layer.svg").write_text(chr(10).join(parts), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    result = analyze(args.directory)
    print(json.dumps({"run": result["run"],
                      "complete_trajectories": result["complete_trajectories"],
                      "divergent_second_questions": result["divergent_second_questions"],
                      "divergent_first_answers": result["divergent_first_answers"],
                      "truncated_answers": result["truncated_answers"],
                      "layer_count": len({r["layer"] for r in result["mse_by_round_arm_stage_layer"]})}, indent=2))
    for r in result["mse_by_round_arm_stage_layer"]:
        if r["layer"] == max(x["layer"] for x in result["mse_by_round_arm_stage_layer"]):
            print(r["round"], r["arm"], r["stage"], r["samples"], round(r["mean_mse"], 6))

if __name__ == "__main__":
    main()
