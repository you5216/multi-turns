"""Small fixed-trajectory feedback allocation pilot; eta sums are not DP guarantees."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from ..conversation.prompts import answerer_messages, classification_messages
from ..conversation.runner import call_seed
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .run_shared_trajectory_replay import read_reference

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def generate(backend, sample, users, etas, *, seed, echo, threshold=None,
             borrowed_signal=None, first_reply=None, first_signal=None):
    history, trajectory = [], []
    etas = list(etas)
    for turn, user in enumerate(users, 1):
        messages = answerer_messages(history, user)
        keys = {i: f"{sample['sample_id']}:user-utterance:{j}" for j, i in
                enumerate(i for i, message in enumerate(messages) if message["role"] == "user")}
        per_message = {i: etas[j] for j, i in
                       enumerate(i for i, message in enumerate(messages) if message["role"] == "user")}
        if turn == 1 and first_reply is not None:
            reply = first_reply
            signal = first_signal
        else:
            reply = backend.generate(messages, max_new_tokens=160, temperature=0.7,
                                     seed=call_seed(seed, sample["sample_id"], "answerer", turn),
                                     dp_user_message_keys=keys, dp_user_message_etas=per_message,
                                     dp_eta=etas[0], use_hidden_echo=echo).strip()
            signal = backend.last_feedback_signal
        if not reply:
            raise ValueError(f"empty assistant response: {sample['sample_id']}, {turn}")
        trajectory.append({"round": turn, "user": user, "assistant": reply,
                           "reply_correction_signal": signal})
        if turn == 1 and threshold is not None:
            observed = signal if borrowed_signal is None else borrowed_signal
            if observed is None:
                raise ValueError("first reply has no correction signal")
            etas[1:3] = ([40000.0, 28000.0] if observed >= threshold
                         else [28000.0, 40000.0])
        history.extend(({"role": "user", "content": user},
                        {"role": "assistant", "content": reply}))
    messages = classification_messages(history, sample["final_classification"]["question"])
    positions = [i for i, message in enumerate(messages[:-1]) if message["role"] == "user"]
    keys = {i: f"{sample['sample_id']}:user-utterance:{j}" for j, i in enumerate(positions)}
    per_message = {i: etas[j] for j, i in enumerate(positions)}
    answer = backend.generate(messages, max_new_tokens=32, temperature=0.0,
                              seed=call_seed(seed, sample["sample_id"], "classification", len(users) + 1),
                              dp_user_message_keys=keys, dp_user_message_etas=per_message,
                              dp_eta=etas[0], use_hidden_echo=echo).strip()
    return trajectory, answer, etas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, nargs="+", default=[PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json"])
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path, default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--hidden-echo", type=Path, default=PACKAGE / "model/checkpoint/hidden_echo_eta34000_20261123/checkpoint-epoch-01")
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--calibration-size", type=int, default=8)
    parser.add_argument("--threshold", type=float,
                        help="Precalibrated reply-correction threshold; requires --calibration-size 0")
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    if (not output.is_relative_to(PROJECT.resolve())
            or (args.limit is not None and args.limit < 2)
            or (args.threshold is None and args.calibration_size < 2)
            or (args.threshold is not None and args.calibration_size != 0)):
        parser.error("output must be in project; set calibration size >=2 or a fixed threshold and calibration size 0")
    if output.exists() and any(output.iterdir()):
        parser.error(f"output directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    samples = {}
    for path in args.data:
        for sample in load_prepared(path)["samples"]:
            key = sample["sample_id"]
            if key not in samples or sample["simulation_rounds"] > samples[key]["simulation_rounds"]:
                samples[key] = sample
    reference = read_reference(args.reference)
    candidates = [sample_id for sample_id in reference
                  if samples[sample_id]["simulation_rounds"] >= 3]
    rng = random.Random(args.seed)
    rng.shuffle(candidates)
    evaluation_size = args.limit if args.limit is not None else len(candidates) - args.calibration_size
    if len(candidates) < args.calibration_size + evaluation_size:
        raise ValueError("not enough long-turn samples for disjoint calibration and evaluation")
    calibration_ids = candidates[:args.calibration_size]
    ids = candidates[args.calibration_size:args.calibration_size + evaluation_size]
    backend = QwenBackend(args.model, adapter_path=args.adapter, hidden_echo_path=args.hidden_echo)
    print(f"model loaded on {backend.device_summary()}; {len(ids)} samples", flush=True)
    base, low, high = 34000.0, 28000.0, 40000.0
    first = {}
    signal_ids = calibration_ids + ids
    for index, sample_id in enumerate(signal_ids, 1):
        sample = samples[sample_id]
        user = reference[sample_id]["trajectory"][0]["user"]
        messages = answerer_messages([], user)
        key = {1: f"{sample_id}:user-utterance:0"}
        reply = backend.generate(messages, max_new_tokens=160, temperature=0.7,
                                 seed=call_seed(args.seed, sample_id, "answerer", 1),
                                 dp_user_message_keys=key, dp_eta=base, use_hidden_echo=True).strip()
        signal = backend.last_feedback_signal
        if not reply or signal is None:
            raise ValueError(f"missing feedback signal: {sample_id}")
        first[sample_id] = {"echo": reply, "signal": signal}
        print(f"signal {index}/{len(signal_ids)}", flush=True)
    if args.threshold is not None:
        threshold = args.threshold
    else:
        ordered = sorted(first[sample_id]["signal"] for sample_id in calibration_ids)
        n_calibration = len(calibration_ids)
        threshold = (ordered[(n_calibration - 1) // 2]
                     + ordered[n_calibration // 2]) / 2
    shuffled = [first[sample_id]["signal"] for sample_id in ids]
    rng.shuffle(shuffled)
    borrowed = dict(zip(ids, shuffled))
    variants = {"fixed": [base, base, base],
                "static_front": [base, high, low],
                "feedback": [base, base, base],
                "shuffled": [base, base, base]}
    scores = {}
    for variant, schedule in variants.items():
        correct = 0
        path = output / f"{variant}.jsonl"
        with path.open("w", encoding="utf-8") as stream:
            for index, sample_id in enumerate(ids, 1):
                sample = samples[sample_id]
                users = [turn["user"] for turn in reference[sample_id]["trajectory"]]
                planned = [*schedule, *([base] * max(0, len(users) - len(schedule)))]
                trajectory, answer, etas = generate(
                    backend, sample, users, planned, seed=args.seed, echo=True,
                    threshold=threshold if variant in ("feedback", "shuffled") else None,
                    borrowed_signal=borrowed[sample_id] if variant == "shuffled" else None,
                    first_reply=first[sample_id]["echo"],
                    first_signal=first[sample_id]["signal"])
                expected = sample["final_classification"]["expected_label"]
                correct += answer == expected
                row = {"sample_id": sample_id, "variant": variant, "etas": etas,
                       "feedback_signal": first[sample_id]["signal"],
                       "borrowed_signal": borrowed[sample_id] if variant == "shuffled" else None,
                       "simulation_rounds": len(users), "trajectory": trajectory,
                       "predicted": answer, "expected": expected}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
                stream.flush()
                print(f"{variant} {index}/{len(ids)}", flush=True)
        scores[variant] = {"count": len(ids), "correct": correct, "accuracy": correct / len(ids)}
    report = {"samples": len(ids), "sample_ids": ids,
              "calibration_sample_ids": calibration_ids,
              "reference": str(args.reference.resolve()),
              "data": [str(path.resolve()) for path in args.data],
              "model": str(args.model.resolve()),
              "adapter": str(args.adapter.resolve()),
              "hidden_echo": str(args.hidden_echo.resolve()),
              "seed": args.seed,
              "signal_threshold": threshold,
              "signal_definition": "mean relative HiddenEcho hidden-state correction magnitude during first assistant reply generation",
              "signals": {sample_id: first[sample_id]["signal"] for sample_id in ids},
              "eta_schedules": {"fixed": [base, base, base], "high_then_low": [base, high, low],
                                  "low_then_high": [base, low, high]},
              "scores": scores, "protocol": "fixed clean user trajectory; assistant LoRA and HiddenEcho in all four variants; feedback schedules use the first reply's correction signal, with shared first reply and disjoint calibration samples; fourth user utterance remains at eta 34000",
              "privacy_warning": "Equal sums of eta are only a matched parameter schedule; the present embedding mechanism has no validated composed epsilon guarantee."}
    (output / "comparison.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False), flush=True)

if __name__ == "__main__":
    main()
