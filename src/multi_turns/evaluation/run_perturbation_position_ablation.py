"""Perturb selected user-turn positions while replaying one fixed clean trajectory."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from ..conversation.prompts import answerer_messages, classification_messages
from ..conversation.runner import call_seed
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records
from .run_shared_trajectory_replay import read_reference


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def run_ablation(sample: dict, trajectory: list[dict], backend, *, scope: str,
                 selected_positions: set[int], eta: float, seed: int) -> dict:
    sample_id = sample["sample_id"]
    history = []
    output_trajectory = []
    rounds = len(trajectory)
    for turn in trajectory:
        position = turn["round"]
        current_user = turn["user"]
        messages = answerer_messages(history, current_user)
        keys = {}
        user_position = 0
        for message_index, message in enumerate(messages):
            if message["role"] == "user":
                user_position += 1
                if user_position in selected_positions:
                    keys[message_index] = f"{sample_id}:user-utterance:{user_position - 1}"
        reply = backend.generate(
            messages, max_new_tokens=160, temperature=0.7,
            seed=call_seed(seed, sample_id, "answerer", position),
            dp_user_message_keys=keys, dp_eta=eta,
        ).strip()
        if not reply:
            raise ValueError(f"{sample_id}: empty answer at turn {position}")
        output_trajectory.append({"round": position, "user": current_user,
                                  "assistant": reply})
        history.extend(({"role": "user", "content": current_user},
                        {"role": "assistant", "content": reply}))

    messages = classification_messages(history, sample["final_classification"]["question"])
    keys = {}
    user_position = 0
    for message_index, message in enumerate(messages):
        if message["role"] == "user" and message_index != len(messages) - 1:
            user_position += 1
            if user_position in selected_positions:
                keys[message_index] = f"{sample_id}:user-utterance:{user_position - 1}"
    classification = backend.generate(
        messages, max_new_tokens=32, temperature=0.0,
        seed=call_seed(seed, sample_id, "classification", rounds + 1),
        dp_user_message_keys=keys, dp_eta=eta,
    ).strip()
    return {
        "sample_id": sample_id,
        "condition": scope,
        "dialogue_mode": "fixed_clean_simulator_trajectory_position_ablation",
        "source_turn_count": sample["source"]["source_turn_count"],
        "simulation_rounds": rounds,
        "base_seed": seed,
        "trajectory": output_trajectory,
        "classification": {"question": sample["final_classification"]["question"],
                           "raw_output": classification},
        "dp": {"mechanism": "d-chi embedding perturbation", "eta": eta,
               "perturbed_user_turn_positions": sorted(selected_positions),
               "input_id_policy": "protected user token IDs replaced by EOS during generation"},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--reference-trajectory", type=Path, required=True)
    parser.add_argument("--all-dp-results", type=Path, required=True,
                        help="Previously completed DP replay on the same clean trajectory")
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
    if min(args.dp_eta, args.max_embedding_norm) <= 0:
        parser.error("eta and max embedding norm must be positive")

    samples = load_prepared(args.data)["samples"]
    sample_by_id = {sample["sample_id"]: sample for sample in samples}
    reference = read_reference(args.reference_trajectory)
    all_dp = {}
    with args.all_dp_results.open(encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("condition") != "dp":
                raise ValueError("all-DP input contains a non-DP record")
            if record["sample_id"] in all_dp:
                raise ValueError(f"duplicate all-DP record: {record['sample_id']}")
            all_dp[record["sample_id"]] = record
    if reference.keys() != all_dp.keys() or not reference.keys() <= sample_by_id.keys():
        raise ValueError("reference, all-DP results, and data sample IDs do not match")
    ids = list(reference)
    if args.limit is not None:
        ids = ids[:args.limit]
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)

    scenarios = {"first_only": lambda n: {1},
                 "last_only": lambda n: {n},
                 "middle_only": lambda n: ({(n + 1) // 2} if n >= 3 else None)}
    selected_by_scenario = {
        name: [sample_by_id[sample_id] for sample_id in ids
               if selector(sample_by_id[sample_id]["simulation_rounds"]) is not None]
        for name, selector in scenarios.items()
    }
    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          dp_max_embedding_norm=args.max_embedding_norm)
    print(f"Loaded model on {backend.device_summary()}", flush=True)
    summaries = {}
    for name, selected_samples in selected_by_scenario.items():
        records = []
        path = output / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for index, sample in enumerate(selected_samples, 1):
                sample_id = sample["sample_id"]
                turns = reference[sample_id]["trajectory"]
                selected_positions = scenarios[name](len(turns))
                record = run_ablation(
                    sample, turns, backend, scope=name,
                    selected_positions=selected_positions, eta=args.dp_eta, seed=args.seed,
                )
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
                if index % 10 == 0 or index == len(selected_samples):
                    print(f"{name} {index}/{len(selected_samples)}", flush=True)
        report = evaluate_records(selected_samples, records)
        metric_path = output / f"{name}.metrics.json"
        metric_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                               encoding="utf-8")
        summaries[name] = {
            "sample_count": len(selected_samples),
            "accuracy": report["conditions"][name]["overall"]["accuracy"],
            "macro_f1": report["conditions"][name]["overall"]["macro_f1"],
            "perturbed_positions": "first", "results": str(path.resolve()),
        }
        if name == "last_only":
            summaries[name]["perturbed_positions"] = "last"
        if name == "middle_only":
            summaries[name]["perturbed_positions"] = "middle; only 3- and 4-turn samples"

    all_dp_selected = [all_dp[sample_id] for sample_id in ids]
    all_dp_samples = [sample_by_id[sample_id] for sample_id in ids]
    all_dp_report = evaluate_records(all_dp_samples, all_dp_selected)
    overall = all_dp_report["conditions"]["dp"]["overall"]
    summaries["all_turns"] = {
        "sample_count": len(ids), "accuracy": overall["accuracy"],
        "macro_f1": overall["macro_f1"], "perturbed_positions": "all",
        "results_reused_from": str(args.all_dp_results.resolve()),
    }
    report = {
        "sample_count": len(ids),
        "reference_trajectory": str(args.reference_trajectory.resolve()),
        "dp_eta": args.dp_eta,
        "max_embedding_norm": args.max_embedding_norm,
        "protocol": "fixed clean closed-loop user messages; assistant history remains condition-specific; DP is applied only at selected user turn positions",
        "scenarios": summaries,
        "interpretation_limit": "The middle-only condition excludes two-turn dialogues because they have no distinct middle turn. This is a diagnostic subset, not a causal estimate of accumulated privacy loss.",
    }
    (output / "comparison.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
