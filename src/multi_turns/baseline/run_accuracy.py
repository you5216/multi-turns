"""Train SnD and GAN-DP, then measure multi-turn validation accuracy."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from .common import CHECKPOINT_ROOT, PROJECT
from ..data.loader import load_prepared


RESULTS_ROOT = PROJECT / "results"
DEFAULT_RUN_ID = "baselines_output_snd_eta34000_20261125"
CONDITIONS = ("dp_snd", "dp_gan_dp")


def project_path(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT.resolve()):
        raise ValueError(f"project artifact must be inside {PROJECT}: {path}")
    return resolved


def checkpoint_ready(path: Path, method: str, phase: str, eta: float) -> bool:
    config_path = path / "config.json"
    if not config_path.is_file() or not (path / "model.safetensors").is_file():
        return False
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (config.get("method") == method and float(config.get("dp_eta", -1)) == eta
            and config.get("phase") == phase)


def evaluation_ready(path: Path, count: int, condition: str) -> bool:
    comparison = path / "comparison.json"
    if not comparison.is_file():
        return False
    try:
        report = json.loads(comparison.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return (report.get("sample_count") == count
            and report.get("experiments", {}).get(condition, {}).get("count") == count
            and (path / f"{condition}.jsonl").is_file())


def prepare_output(path: Path, ready: bool) -> bool:
    if ready:
        return False
    if path.exists() and any(path.iterdir()):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        abandoned = path.with_name(f"{path.name}.interrupted-{stamp}")
        if abandoned.exists():
            raise ValueError(f"interrupted output already exists: {abandoned}")
        path.rename(abandoned)
        print(f"Preserved interrupted output: {abandoned}", flush=True)
    return True


def run_stage(name: str, command: list[str], output: Path, ready: bool,
              run_dir: Path, env: dict[str, str]) -> None:
    if not prepare_output(output, ready):
        print(f"SKIP {name}: complete output exists", flush=True)
        return
    log_path = run_dir / f"{name}.log"
    print(f"START {name} {datetime.now(timezone.utc).isoformat()}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    elapsed = time.monotonic() - started
    if result.returncode:
        raise RuntimeError(f"{name} failed (exit {result.returncode}); see {log_path}")
    print(f"DONE {name} elapsed={elapsed / 60:.1f} min log={log_path}", flush=True)


def run(args: argparse.Namespace) -> None:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.run_id):
        raise ValueError("run id may contain only letters, numbers, underscores and hyphens")
    model = args.model.resolve()
    adapter = project_path(args.adapter)
    train_data = project_path(args.train_data)
    valid_data = project_path(args.valid_data)
    hidden_echo = project_path(args.hidden_echo)
    for path in (model, adapter, hidden_echo):
        if not path.is_dir():
            raise ValueError(f"missing model or checkpoint directory: {path}")
    for path in (train_data, valid_data):
        if not path.is_file():
            raise ValueError(f"missing dataset: {path}")
    count = len(load_prepared(valid_data)["samples"])
    if args.limit_valid_samples:
        count = min(count, args.limit_valid_samples)

    run_dir = project_path(RESULTS_ROOT / args.run_id)
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {"run_id": args.run_id, "model": str(model), "adapter": str(adapter),
                "train_data": str(train_data), "valid_data": str(valid_data),
                "hidden_echo": str(hidden_echo), "eta": args.dp_eta,
                "clip": args.max_embedding_norm, "seed": args.seed,
                "train_limit": args.limit_train_samples,
                "valid_limit": args.limit_valid_samples,
                "conditions": list(args.conditions)}
    settings_path = run_dir / "settings.json"
    if settings_path.exists():
        if json.loads(settings_path.read_text(encoding="utf-8")) != settings:
            raise ValueError(f"settings differ from existing run: {settings_path}")
    else:
        settings_path.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    tmp_dir = project_path(PROJECT / "cache/tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(PYTHONPATH=str(PROJECT / "src"), TMPDIR=str(tmp_dir),
               HF_HOME=str(PROJECT / "cache/huggingface"),
               XDG_CACHE_HOME=str(PROJECT / "cache"), PYTHONUNBUFFERED="1")
    python = sys.executable
    shared = ["--model", str(model), "--adapter", str(adapter),
              "--dp-eta", str(args.dp_eta),
              "--max-embedding-norm", str(args.max_embedding_norm),
              "--seed", str(args.seed)]
    train_limit = (["--limit-train-samples", str(args.limit_train_samples)]
                   if args.limit_train_samples else [])
    valid_limit = (["--limit", str(args.limit_valid_samples)]
                   if args.limit_valid_samples else [])
    prefixes = {"snd": CHECKPOINT_ROOT / f"{args.run_id}_snd",
                "gan_dp": CHECKPOINT_ROOT / f"{args.run_id}_gan_dp"}
    pretrain = {"snd": prefixes["snd"] / "checkpoint-epoch-01",
                "gan_dp": prefixes["gan_dp"] / "checkpoint-epoch-02"}
    adapted = {name: CHECKPOINT_ROOT / f"{args.run_id}_{name}_task"
               for name in prefixes}
    task_ckpt = {name: adapted[name] / "checkpoint-epoch-01" for name in prefixes}

    for method in ("snd", "gan_dp"):
        if f"dp_{method}" not in args.conditions:
            continue
        module = f"multi_turns.baseline.{method}.train"
        command = [python, "-m", module, *shared, "--train-data", str(train_data),
                   "--output-dir", str(prefixes[method]), *train_limit,
                   "--log-every", str(args.log_every)]
        phase = "client_side_output_denoising" if method == "snd" else "gan"
        ready = checkpoint_ready(pretrain[method], method, phase, args.dp_eta)
        run_stage(f"{method}_pretrain", command, prefixes[method], ready, run_dir, env)
        if not checkpoint_ready(pretrain[method], method, phase, args.dp_eta):
            raise RuntimeError(f"{method} pretraining checkpoint is incomplete")

        if method == "snd":
            task_ckpt[method] = pretrain[method]
            continue

        command = [python, "-m", "multi_turns.baseline.train_task", *shared,
                   "--method", method, "--train-data", str(train_data),
                   "--input-checkpoint", str(pretrain[method]),
                   "--output-dir", str(adapted[method]), *train_limit,
                   "--log-every", str(args.log_every)]
        ready = checkpoint_ready(task_ckpt[method], method, "task_adapted", args.dp_eta)
        run_stage(f"{method}_task", command, adapted[method], ready, run_dir, env)
        if not checkpoint_ready(task_ckpt[method], method, "task_adapted", args.dp_eta):
            raise RuntimeError(f"{method} task checkpoint is incomplete")

    summaries = {}
    for condition in args.conditions:
        output = run_dir / condition
        command = [python, "-m", "multi_turns.evaluation.run_privacy_experiments",
                   *shared, "--data", str(valid_data), "--output-dir", str(output),
                   "--hidden-echo", str(hidden_echo),
                   "--conditions", condition, "--simulator-no-lora",
                   "--log-every", str(args.log_every), *valid_limit]
        if condition == "dp_snd":
            command += ["--snd", str(task_ckpt["snd"])]
        elif condition == "dp_gan_dp":
            command += ["--gan-dp", str(task_ckpt["gan_dp"])]
        run_stage(condition, command, output,
                  evaluation_ready(output, count, condition), run_dir, env)
        if not evaluation_ready(output, count, condition):
            raise RuntimeError(f"{condition} evaluation is incomplete")
        report = json.loads((output / "comparison.json").read_text(encoding="utf-8"))
        summaries[condition] = report["experiments"][condition]
        print(f"ACCURACY {condition}: {summaries[condition]['accuracy']:.4f}", flush=True)

    (run_dir / "accuracy.json").write_text(
        json.dumps({"sample_count": count, "conditions": summaries}, indent=2) + "\n",
        encoding="utf-8")
    print(f"COMPLETE {run_dir / 'accuracy.json'}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID)
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=CHECKPOINT_ROOT / "checkpoint-epoch-02")
    parser.add_argument("--hidden-echo", type=Path,
                        default=CHECKPOINT_ROOT / "hidden_echo_eta34000_20261123/checkpoint-epoch-01")
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--valid-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--limit-valid-samples", type=int)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--conditions", nargs="+",
                        choices=("clean", "dp", "dp_hidden_echo", *CONDITIONS),
                        default=CONDITIONS)
    args = parser.parse_args()
    if (min(args.dp_eta, args.max_embedding_norm, args.log_every) <= 0
            or any(value is not None and value < 1 for value in
                   (args.limit_train_samples, args.limit_valid_samples))
            or len(set(args.conditions)) != len(args.conditions)):
        parser.error("numeric settings must be positive and conditions unique")
    run(args)


if __name__ == "__main__":
    main()
