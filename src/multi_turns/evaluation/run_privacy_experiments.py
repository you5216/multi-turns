"""Evaluate clean, DP, HiddenEcho, SnD, and GAN-DP multi-turn conditions."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from ..conversation.runner import (CleanCondition, DPCondition, DPGanDPCondition,
                                   DPHiddenEchoCondition, DPSnDCondition, run_sample)
from ..data.loader import load_prepared
from ..model.qwen import QwenBackend
from .metrics import evaluate_records


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def write_report(samples: list[dict], records: list[dict], path: Path) -> None:
    report = evaluate_records(samples, records)
    errors = report.pop("errors")
    with path.with_suffix(".metrics.json").open("w", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    with path.with_suffix(".errors.jsonl").open("w", encoding="utf-8") as stream:
        for row in errors:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def run(args) -> None:
    prepared = load_prepared(args.data)
    samples = prepared["samples"][:args.limit] if args.limit else prepared["samples"]
    if not samples:
        raise ValueError("selected data split is empty")
    output_dir = args.output_dir.resolve()
    try:
        output_dir.relative_to(PROJECT.resolve())
    except ValueError as exc:
        raise ValueError(f"output directory must be inside {PROJECT}") from exc
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"output directory is not empty: {output_dir}")
    if not args.data.is_file() or not args.model.is_dir() or not args.adapter.is_dir():
        raise ValueError("data, base model, and LoRA adapter paths must exist")
    checkpoints = {"dp_hidden_echo": args.hidden_echo, "dp_snd": args.snd,
                   "dp_gan_dp": args.gan_dp}
    for name in args.conditions:
        if name in checkpoints and (checkpoints[name] is None or not checkpoints[name].is_dir()):
            raise ValueError(f"{name} checkpoint does not exist: {checkpoints[name]}")

    output_dir.mkdir(parents=True, exist_ok=True)
    backend = QwenBackend(args.model, max_input_tokens=args.max_input_tokens,
                          adapter_path=args.adapter,
                          hidden_echo_path=args.hidden_echo if "dp_hidden_echo" in args.conditions else None,
                          snd_path=args.snd if "dp_snd" in args.conditions else None,
                          gan_dp_path=args.gan_dp if "dp_gan_dp" in args.conditions else None,
                          dp_max_embedding_norm=args.max_embedding_norm)
    print(f"Samples={len(samples)} labels={len(prepared['metadata']['candidate_labels'])}",
          flush=True)
    print(f"Devices={backend.device_summary()} LoRA={args.adapter} baselines={checkpoints}",
          flush=True)
    available_conditions = {
        "clean": CleanCondition(),
        "dp": DPCondition(args.dp_eta),
        "dp_hidden_echo": DPHiddenEchoCondition(args.dp_eta),
        "dp_snd": DPSnDCondition(args.dp_eta),
        "dp_gan_dp": DPGanDPCondition(args.dp_eta),
    }
    conditions = [(name, available_conditions[name]) for name in args.conditions]
    summaries = {}
    for name, condition in conditions:
        path = output_dir / f"{name}.jsonl"
        records = []
        with path.open("w", encoding="utf-8") as stream:
            for index, sample in enumerate(samples, 1):
                record = run_sample(sample, backend, condition,
                                    condition_name=name, base_seed=args.seed,
                                    simulator_use_lora=not args.simulator_no_lora)
                record.update({"base_model": str(args.model.resolve()),
                               "lora_adapter": str(args.adapter.resolve())})
                if name == "dp_hidden_echo":
                    record["hidden_echo_checkpoint"] = str(args.hidden_echo.resolve())
                if name == "dp_snd":
                    record["snd_checkpoint"] = str(args.snd.resolve())
                if name == "dp_gan_dp":
                    record["gan_dp_checkpoint"] = str(args.gan_dp.resolve())
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                records.append(record)
                if index % args.log_every == 0 or index == len(samples):
                    print(f"{name} {index}/{len(samples)}", flush=True)
        write_report(samples, records, path)
        summary = evaluate_records(samples, records)["conditions"][name]["overall"]
        summaries[name] = {key: summary[key] for key in
                           ("count", "accuracy", "macro_f1", "invalid_output_rate")}
        print(f"{name} metrics={summaries[name]}", flush=True)
    with (output_dir / "comparison.json").open("w", encoding="utf-8") as stream:
        json.dump({"sample_count": len(samples), "split": str(args.data.resolve()),
                   "base_model": str(args.model.resolve()),
                   "lora_adapter": str(args.adapter.resolve()),
                   "simulator_uses_lora": not args.simulator_no_lora,
                   "baseline_checkpoints": {
                       name: str(path.resolve()) for name, path in checkpoints.items()
                       if name in args.conditions
                   },
                   "dp": {"mechanism": "d-chi embedding perturbation", "eta": args.dp_eta,
                          "max_embedding_norm": args.max_embedding_norm,
                          "scope": "each user utterance; final classification instruction excluded",
                          "input_id_policy": "protected user token IDs replaced by EOS during generation"},
                   "experiments": summaries}, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    del backend
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=PACKAGE / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--hidden-echo", type=Path,
                        default=PACKAGE / "model/checkpoint/hidden_echo_multiturn/checkpoint-epoch-01")
    parser.add_argument("--snd", type=Path, help="trained multi-turn SnD checkpoint")
    parser.add_argument("--gan-dp", type=Path, help="trained multi-turn GAN-DP checkpoint")
    parser.add_argument("--output-dir", type=Path,
                        default=PROJECT / "results/checkpoint2_dp_hidden_echo_valid")
    parser.add_argument("--dp-eta", type=float, default=5000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974,
                        help="L2 clip for perturbed user token embeddings; use 0 to disable")
    parser.add_argument("--seed", type=int, default=20261113)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--log-every", type=int, default=25)
    parser.add_argument("--max-input-tokens", type=int, default=40960)
    parser.add_argument("--conditions", nargs="+",
                        choices=("clean", "dp", "dp_hidden_echo", "dp_snd", "dp_gan_dp"),
                        default=("clean", "dp", "dp_hidden_echo"))
    parser.add_argument("--simulator-no-lora", action="store_true",
                        help="disable the assistant adapter for user simulator generations")
    args = parser.parse_args()
    if args.dp_eta <= 0 or args.log_every < 1 or args.max_input_tokens < 1:
        parser.error("eta, log interval, and max input tokens must be positive")
    if args.max_embedding_norm < 0:
        parser.error("--max-embedding-norm must be non-negative")
    if args.max_embedding_norm == 0:
        args.max_embedding_norm = None
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if len(set(args.conditions)) != len(args.conditions):
        parser.error("conditions must be unique")
    try:
        run(args)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
