"""Paired two-turn DP experiment: only turn two may use HiddenEcho.

All four arms share the same noisy first turn, its actual reply, and the
simulator's next question.  The final emotion-classification call is omitted.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from .run_two_turn_noise_mse import Probe, PROJECT, PACKAGE, WORKSPACE, write_jsonl
from ..conversation.prompts import answerer_messages
from ..conversation.runner import call_seed
from ..data.loader import load_prepared


ARMS = (("A_first_dp", False, False),
        ("B_first_dp_echo", False, True),
        ("C_both_dp", True, False),
        ("D_both_dp_echo", True, True))


@torch.inference_mode()
def aligned_replay(probe, messages, keys, reference, max_tokens):
    """Same history and reference answer tokens for all arms; C00 is baseline."""
    ids, prompt, spans = probe.encode(messages)
    g = reference["ids"]
    if ids.shape[1] + len(g) > max_tokens:
        raise ValueError("invalid or overlong aligned replay reference")
    if probe.a.enable_thinking and probe.close_id not in g:
        raise ValueError("thinking reference lacks closing token")
    full = torch.cat((prompt, probe.emb(torch.tensor([g], device=probe.device))), dim=1)
    start = ids.shape[1]
    end = len(g) - int(reference["terminated"])
    if probe.a.enable_thinking:
        close = g.index(probe.close_id)
        think_start = 1 if g and g[0] == probe.tok.convert_tokens_to_ids("<think>") else 0
        stages = {"thinking": list(range(start + think_start, start + close)),
                  "answer": list(range(start + close + 1, start + end))}
    else:
        stages = {"answer": list(range(start, start + end))}
    user_indices = sorted(keys)
    variants = (("C00_clean_embedding", (), False),
                ("A_first_dp", (user_indices[0],), False),
                ("B_first_dp_echo", (user_indices[0],), True),
                ("C_both_dp", tuple(user_indices), False),
                ("D_both_dp_echo", tuple(user_indices), True))
    baseline = None
    rows = []
    for arm, chosen, use_echo in variants:
        embeddings = probe.perturb(full, spans, keys, chosen)
        session = probe.echo.install(probe.model, full) if use_echo else nullcontext()
        with session:
            outputs = probe.model(inputs_embeds=embeddings, output_hidden_states=True,
                                  use_cache=False, return_dict=True)
        if baseline is None:
            baseline = [h.detach().float().cpu() for h in outputs.hidden_states]
            del outputs
            continue
        for layer, hidden in enumerate(outputs.hidden_states):
            for stage, positions in stages.items():
                if not positions:
                    continue
                ref = baseline[layer][0, positions]
                mse = (hidden[0, positions].float().cpu() - ref).square().mean()
                rows.append({"arm": arm, "layer": layer, "stage": stage,
                             "tokens": len(positions), "mse": float(mse),
                             "nmse": float(mse / ref.square().mean().clamp_min(1e-8))})
        del outputs
    return rows


def run(args):
    checkpoint_config = json.loads((args.hidden_echo / "training_config.json").read_text(encoding="utf-8"))
    objective = checkpoint_config.get("objective", "")
    expected = ("thinking_conversation_continuation" if args.enable_thinking
                else "conversation_continuation")
    incompatible = objective != expected
    if incompatible:
        print(f"DIAGNOSTIC: checkpoint objective {objective!r} differs from {expected!r}; "
              "retain all invalid responses and do not interpret as a fair denoising efficacy test",
              flush=True)
    out = args.output.resolve()
    out.relative_to(PROJECT.resolve())
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing nonempty output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    samples = [s for s in load_prepared(args.data)["samples"]
               if s["simulation_rounds"] == 2]
    random.Random(args.seed).shuffle(samples)
    samples = samples[args.offset:args.offset + args.limit]
    probe = Probe(args)
    summary = {"selected": len(samples), "completed": 0, "failed": 0,
               "valid_by_arm": {arm: 0 for arm, _, _ in ARMS},
               "replay_completed": 0, "replay_failed": 0,
               "eta": args.eta, "clip_norm": args.clip_norm,
               "first_turn": "DP, no HiddenEcho; shared across all arms",
               "last_turn": "second ordinary answer; no final classification",
               "thinking_enabled": args.enable_thinking, "assistant_adapter": str(args.adapter),
               "user_simulator_adapter": False, "hidden_echo": str(args.hidden_echo),
               "hidden_echo_training_objective": objective,
               "checkpoint_objective_compatible": not incompatible,
               "aligned_reference": "A_first_dp generated tokens on shared turn-two history",
               "elapsed_seconds": 0.0}
    started = time.monotonic()
    with ((out / "trajectories.jsonl").open("w") as trajectories,
          (out / "mse.jsonl").open("w") as mse_file,
          (out / "errors.jsonl").open("w") as errors):
        for number, sample in enumerate(samples, 1):
            sid = sample["sample_id"]
            try:
                first_question = sample["initial_user_message"]
                first_messages = answerer_messages([], first_question)
                first_index = max(i for i, m in enumerate(first_messages) if m["role"] == "user")
                first_keys = {first_index: f"{sid}:user-utterance:0"}
                first = probe.answer(first_messages, first_keys, (first_index,),
                                     call_seed(args.seed, sid, "answerer", 1))
                if not first["valid"]:
                    raise ValueError("invalid first-turn thinking/answer")
                history = [{"role": "user", "content": first_question},
                           {"role": "assistant", "content": first["answer"]}]
                next_question = probe.next_user(sample, history,
                                  call_seed(args.seed, sid, "simulator", 2))
                if not next_question:
                    raise ValueError("empty second question")
                messages = answerer_messages(history, next_question)
                indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
                if len(indices) != 2:
                    raise AssertionError("expected exactly two public user turns")
                keys = {index: f"{sid}:user-utterance:{n}"
                        for n, index in enumerate(indices)}
                branches = {}
                reference = None
                for arm, noisy_second, echo in ARMS:
                    chosen = tuple(indices) if noisy_second else (indices[0],)
                    result = probe.answer(messages, keys, chosen,
                              call_seed(args.seed, sid, "answerer", 2), echo)
                    summary["valid_by_arm"][arm] += int(result["valid"])
                    branches[arm] = {"dp_user_turns": [1, 2] if noisy_second else [1],
                                     "hidden_echo_turns": [2] if echo else [],
                                     "thinking": result["thinking"],
                                     "answer": result["answer"], "raw": result["raw"],
                                     "valid": result["valid"],
                                     "terminated": result["terminated"],
                                     "echo_reply_correction": result["echo_reply_correction"]}
                    if arm == "A_first_dp":
                        reference = result
                write_jsonl(trajectories, {"sample_id": sid,
                            "first_turn": {"user": first_question,
                                           "dp_user_turns": [1], "hidden_echo_turns": [],
                                           "thinking": first["thinking"], "answer": first["answer"]},
                            "second_question": next_question, "branches": branches})
                summary["completed"] += 1
                if args.aligned_mse:
                    try:
                        if not reference["valid"]:
                            raise ValueError("reference A lacks a complete thinking/answer")
                        rows = aligned_replay(probe, messages, keys, reference,
                                              args.max_replay_tokens)
                        for row in rows:
                            write_jsonl(mse_file, {"sample_id": sid, **row})
                        summary["replay_completed"] += 1
                    except (ValueError, RuntimeError, torch.OutOfMemoryError) as error:
                        summary["replay_failed"] += 1
                        write_jsonl(errors, {"sample_id": sid, "phase": "replay",
                                             "error": str(error)})
            except (ValueError, RuntimeError, torch.OutOfMemoryError) as error:
                summary["failed"] += 1
                write_jsonl(errors, {"sample_id": sid, "phase": "generation",
                                     "error": str(error)})
            if number % args.log_every == 0 or number == len(samples):
                summary["elapsed_seconds"] = round(time.monotonic() - started, 2)
                (out / "summary.json").write_text(json.dumps(summary, indent=2),
                                                   encoding="utf-8")
                print(f"{number}/{len(samples)} complete={summary['completed']} "
                      f"failed={summary['failed']} replay={summary['replay_completed']}",
                      flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    p.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    p.add_argument("--adapter", type=Path, default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    p.add_argument("--hidden-echo", type=Path, default=PACKAGE / "model/checkpoint/hidden_echo_eta34000_20261123/checkpoint-epoch-01")
    p.add_argument("--output", type=Path, default=PROJECT / "results/last_turn_hidden_echo_20261130")
    p.add_argument("--eta", type=float, default=34000)
    p.add_argument("--clip-norm", type=float, default=0.974)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--answer-tokens", type=int, default=512)
    p.add_argument("--max-prompt-tokens", type=int, default=3072)
    p.add_argument("--max-replay-tokens", type=int, default=2200)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--aligned-mse", action="store_true")
    p.add_argument("--enable-thinking", action="store_true",
                   help="Run a separate Thinking-protocol diagnostic")
    a = p.parse_args()
    if a.eta <= 0 or a.clip_norm <= 0 or a.limit < 1 or a.offset < 0:
        p.error("eta, clip norm, limit must be positive; offset nonnegative")
    run(a)


if __name__ == "__main__":
    main()
