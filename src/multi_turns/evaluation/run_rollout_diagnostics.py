"""Compare fixed user trajectories with closed-loop multi-turn rollouts."""

from __future__ import annotations

import argparse
import gc
import json
import random
from pathlib import Path

import torch

from ..conversation.runner import (CleanCondition, DPCondition, DPHiddenEchoCondition,
                                   call_seed, run_sample)
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def fixed_user_messages(sample: dict) -> list[str]:
    messages = [turn["text"] for turn in sample["source_reference_turns_review_only"]
                if turn["role"] == "scenario_speaker"]
    rounds = sample["simulation_rounds"]
    if len(messages) < rounds or messages[0] != sample["initial_user_message"]:
        raise ValueError(f"{sample['sample_id']}: reference user trajectory is incomplete")
    return messages[:rounds]


def run_fixed_sample(sample: dict, backend, condition, *, condition_name: str,
                     base_seed: int, simulator_use_lora: bool,
                     user_messages_override: list[str] | None = None) -> dict:
    sample_id = sample["sample_id"]
    rounds = sample["simulation_rounds"]
    public_history = []
    trajectory = []
    user_messages = user_messages_override or fixed_user_messages(sample)
    if (len(user_messages) != rounds
            or user_messages[0] != sample["initial_user_message"]):
        raise ValueError(f"{sample_id}: supplied user trajectory does not match the sample")
    for round_index, current_user in enumerate(user_messages, 1):
        kwargs = ({"sample_id": sample_id, "user_message_index": round_index - 1}
                  if isinstance(condition, DPCondition) else {})
        reply = condition.generate_answer(
            backend, public_history, current_user, is_final=False,
            max_new_tokens=160, temperature=0.7,
            seed=call_seed(base_seed, sample_id, "answerer", round_index), **kwargs,
        ).strip()
        if not reply:
            raise ValueError(f"{sample_id}: assistant produced an empty reply at round {round_index}")
        trajectory.append({"round": round_index, "user": current_user, "assistant": reply})
        public_history.extend(({"role": "user", "content": current_user},
                               {"role": "assistant", "content": reply}))

    kwargs = ({"sample_id": sample_id, "user_message_index": len(user_messages)}
              if isinstance(condition, DPCondition) else {})
    classification = condition.generate_answer(
        backend, public_history, sample["final_classification"]["question"],
        is_final=True, max_new_tokens=32, temperature=0.0,
        seed=call_seed(base_seed, sample_id, "classification", len(user_messages) + 1),
        **kwargs,
    ).strip()
    record = {
        "sample_id": sample_id,
        "condition": condition_name,
        "dialogue_mode": "fixed_user_trajectory",
        "source_turn_count": sample["source"]["source_turn_count"],
        "simulation_rounds": len(user_messages),
        "base_seed": base_seed,
        "trajectory": trajectory,
        "classification": {"question": sample["final_classification"]["question"],
                           "raw_output": classification},
        "user_trajectory_source": "source_reference_turns_review_only",
        "simulator_uses_lora": simulator_use_lora,
    }
    if isinstance(condition, DPCondition):
        record["dp"] = {"mechanism": "d-chi embedding perturbation", "eta": condition.eta,
                        "scope": "all user utterances; deterministic noise reused in rebuilt history",
                        "input_id_policy": "protected user token IDs replaced by EOS during generation"}
    if isinstance(condition, DPHiddenEchoCondition):
        record["hidden_echo"] = {
            "scope": "all answerer forward passes over DP-protected dialogue history",
            "module": "shared layer-wise Qwen3 corrector",
        }
    return record


def select_stratified(samples: list[dict], per_round: int, seed: int) -> list[dict]:
    grouped: dict[tuple[int, str], list[dict]] = {}
    for sample in samples:
        key = (sample["simulation_rounds"],
               sample["local_user_simulator_only"]["target_emotion"])
        grouped.setdefault(key, []).append(sample)
    rng = random.Random(seed)
    selected = []
    for rounds in sorted({key[0] for key in grouped}):
        class_groups = {label: group for (turn_count, label), group in grouped.items()
                        if turn_count == rounds}
        for group in class_groups.values():
            rng.shuffle(group)
        labels = sorted(class_groups)
        rng.shuffle(labels)
        while len([sample for sample in selected
                   if sample["simulation_rounds"] == rounds]) < per_round:
            added = False
            for label in labels:
                group = class_groups[label]
                already_selected = sum(
                    sample["simulation_rounds"] == rounds
                    and sample["local_user_simulator_only"]["target_emotion"] == label
                    for sample in selected
                )
                if already_selected < len(group):
                    selected.append(group[already_selected])
                    added = True
                    if sum(sample["simulation_rounds"] == rounds for sample in selected) >= per_round:
                        break
            if not added:
                break
    selected.sort(key=lambda sample: (sample["simulation_rounds"], sample["sample_id"]))
    return selected


def run(args) -> None:
    prepared = load_prepared(args.data)
    samples = select_stratified(prepared["samples"], args.per_round, args.seed)
    if not samples:
        raise ValueError("no samples selected")
    output_dir = args.output_dir.resolve()
    if not output_dir.is_relative_to(PROJECT.resolve()):
        raise ValueError(f"output directory must be inside {PROJECT}")
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    if not args.data.is_file() or not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("data, base model, or assistant LoRA checkpoint does not exist")
    if not args.hidden_echo.is_dir():
        raise ValueError(f"HiddenEcho checkpoint does not exist: {args.hidden_echo}")
    output_dir.mkdir(parents=True, exist_ok=True)

    backend = QwenBackend(args.model, adapter_path=args.adapter,
                          hidden_echo_path=args.hidden_echo,
                          dp_max_embedding_norm=args.max_embedding_norm)
    conditions = {
        "clean": CleanCondition(),
        "dp": DPCondition(args.dp_eta),
        "dp_hidden_echo": DPHiddenEchoCondition(args.dp_eta),
    }
    for condition_name, condition in conditions.items():
        fixed_path = output_dir / f"fixed_user_trajectory_{condition_name}.jsonl"
        closed_path = output_dir / f"closed_loop_{condition_name}.jsonl"
        with fixed_path.open("w", encoding="utf-8") as fixed_stream, \
                closed_path.open("w", encoding="utf-8") as closed_stream:
            for sample_index, sample in enumerate(samples, 1):
                fixed = run_fixed_sample(
                    sample, backend, condition, condition_name=condition_name,
                    base_seed=args.seed, simulator_use_lora=False,
                )
                fixed.update({"base_model": str(args.model.resolve()),
                              "lora_adapter": str(args.adapter.resolve())})
                fixed_stream.write(json.dumps(fixed, ensure_ascii=False) + "\n")
                fixed_stream.flush()

                closed = run_sample(
                    sample, backend, condition, condition_name=condition_name,
                    base_seed=args.seed, simulator_use_lora=False,
                )
                closed.update({"dialogue_mode": "closed_loop",
                               "base_model": str(args.model.resolve()),
                               "lora_adapter": str(args.adapter.resolve())})
                closed_stream.write(json.dumps(closed, ensure_ascii=False) + "\n")
                closed_stream.flush()
                if sample_index % args.log_every == 0 or sample_index == len(samples):
                    print(f"{condition_name} {sample_index}/{len(samples)} samples per mode",
                          flush=True)

    summaries = {}
    for mode in ("fixed_user_trajectory", "closed_loop"):
        for condition_name in conditions:
            path = output_dir / f"{mode}_{condition_name}.jsonl"
            with path.open(encoding="utf-8") as stream:
                selected = [json.loads(line) for line in stream]
            report = evaluate_records(samples, selected)
            metric_path = output_dir / f"{mode}_{condition_name}.metrics.json"
            metric_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n",
                                   encoding="utf-8")
            summaries[f"{mode}/{condition_name}"] = report["conditions"][condition_name]["overall"]
            summaries[f"{mode}/{condition_name}"] = {
                key: summaries[f"{mode}/{condition_name}"][key]
                for key in ("count", "accuracy", "macro_f1", "invalid_output_rate")
            }

    metadata = {
        "sample_count": len(samples),
        "sample_ids": [sample["sample_id"] for sample in samples],
        "round_distribution": {
            str(rounds): sum(sample["simulation_rounds"] == rounds for sample in samples)
            for rounds in sorted({sample["simulation_rounds"] for sample in samples})
        },
        "selection": "deterministic stratified sample by simulation_rounds",
        "base_seed": args.seed,
        "base_model": str(args.model.resolve()),
        "lora_adapter": str(args.adapter.resolve()),
        "simulator_uses_lora": False,
        "hidden_echo_checkpoint": str(args.hidden_echo.resolve()),
        "dp": {"mechanism": "d-chi embedding perturbation", "eta": args.dp_eta,
               "max_embedding_norm": args.max_embedding_norm,
               "scope": "every user utterance; final classification instruction excluded"},
        "fixed_mode": "source reference user messages; assistant responses remain generated and enter history",
        "closed_loop_mode": "user simulator generates each later message from current public history",
        "experiments": summaries,
    }
    (output_dir / "comparison.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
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
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/rollout_diagnostics_20261125")
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--per-round", type=int, default=4,
                        help="maximum samples selected for each available dialogue length")
    parser.add_argument("--log-every", type=int, default=4)
    args = parser.parse_args()
    if min(args.dp_eta, args.max_embedding_norm, args.per_round, args.log_every) <= 0:
        parser.error("numeric settings must be positive")
    run(args)


if __name__ == "__main__":
    main()
