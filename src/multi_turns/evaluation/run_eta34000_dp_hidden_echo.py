"""Train HiddenEcho at eta=34000, then run paired 100-sample DP evaluations."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent
CHECKPOINT_ROOT = PACKAGE / "model/checkpoint"


def inside(path: Path, root: Path) -> Path:
    resolved = path.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"path must be inside {root}: {resolved}") from exc
    return resolved


def run(args) -> None:
    checkpoint_dir = inside(args.checkpoint_dir, CHECKPOINT_ROOT)
    results_dir = inside(args.results_dir, PROJECT / "results")
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise ValueError(f"checkpoint output directory is not empty: {checkpoint_dir}")
    if results_dir.exists() and any(results_dir.iterdir()):
        raise ValueError(f"results output directory is not empty: {results_dir}")
    for path in (args.train_data, args.valid_data):
        if not path.is_file():
            raise ValueError(f"data file does not exist: {path}")
    for path in (args.model, args.adapter):
        if not path.is_dir():
            raise ValueError(f"directory does not exist: {path}")

    env = os.environ.copy()
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(PROJECT / "src") + (
        os.pathsep + existing_pythonpath if existing_pythonpath else ""
    )
    common = [sys.executable]
    train_command = common + [
        "-m", "multi_turns.training.hidden_echo",
        "--train-data", str(args.train_data.resolve()),
        "--model", str(args.model.resolve()),
        "--adapter", str(args.adapter.resolve()),
        "--output-dir", str(checkpoint_dir),
        "--dp-eta", "34000",
        "--max-embedding-norm", "0.974",
        "--epochs", "1",
        "--seed", str(args.seed),
        "--log-every", "50",
    ]
    print("Training a fresh HiddenEcho corrector with eta=34000", flush=True)
    subprocess.run(train_command, cwd=WORKSPACE, env=env, check=True)

    evaluation_command = common + [
        "-m", "multi_turns.evaluation.run_privacy_experiments",
        "--data", str(args.valid_data.resolve()),
        "--model", str(args.model.resolve()),
        "--adapter", str(args.adapter.resolve()),
        "--hidden-echo", str((checkpoint_dir / "checkpoint-epoch-01").resolve()),
        "--output-dir", str(results_dir),
        "--dp-eta", "34000",
        "--max-embedding-norm", "0.974",
        "--seed", str(args.seed),
        "--limit", str(args.limit),
        "--log-every", str(args.log_every),
        "--conditions", "dp", "dp_hidden_echo",
        "--simulator-no-lora",
    ]
    print("Running paired DP and DP+HiddenEcho evaluations", flush=True)
    subprocess.run(evaluation_command, cwd=WORKSPACE, env=env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--valid-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--model", type=Path, default=WORKSPACE / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=CHECKPOINT_ROOT / "checkpoint-epoch-02")
    parser.add_argument("--checkpoint-dir", type=Path,
                        default=CHECKPOINT_ROOT / "hidden_echo_eta34000_20261123")
    parser.add_argument("--results-dir", type=Path,
                        default=PROJECT / "results/dp_eta34000_hidden_echo_20261123")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--log-every", type=int, default=10)
    args = parser.parse_args()
    if args.limit < 1 or args.log_every < 1:
        parser.error("limit and log interval must be positive")
    try:
        run(args)
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
