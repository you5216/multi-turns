"""Train output-side SnD and evaluate it on the full validation split."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

from .common import CHECKPOINT_ROOT, PROJECT


def ensure_inside_project(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(PROJECT.resolve()):
        raise ValueError(f"all run artifacts must stay inside {PROJECT}: {path}")
    return resolved


def run_stage(name: str, command: list[str], log_path: Path, env: dict[str, str]) -> None:
    print(f"START {name} {datetime.now().astimezone().isoformat()}", flush=True)
    started = time.monotonic()
    with log_path.open("w", encoding="utf-8") as log:
        log.write("COMMAND " + " ".join(command) + "\n")
        log.flush()
        result = subprocess.run(command, cwd=PROJECT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, check=False)
    elapsed = (time.monotonic() - started) / 60
    if result.returncode:
        raise RuntimeError(f"{name} failed with exit code {result.returncode}; see {log_path}")
    print(f"DONE {name} elapsed_minutes={elapsed:.1f} log={log_path}", flush=True)


def run(args: argparse.Namespace) -> None:
    run_dir = ensure_inside_project(PROJECT / "results" / args.run_id)
    checkpoint_dir = ensure_inside_project(CHECKPOINT_ROOT / args.run_id)
    model = args.model.resolve()
    adapter = ensure_inside_project(args.adapter)
    train_data = ensure_inside_project(args.train_data)
    valid_data = ensure_inside_project(args.valid_data)
    if not model.is_dir() or not adapter.is_dir():
        raise ValueError("base model or assistant LoRA checkpoint does not exist")
    if not train_data.is_file() or not valid_data.is_file():
        raise ValueError("train or validation dataset does not exist")
    if run_dir.exists():
        completed = run_dir / "summary.json"
        evaluation_output = run_dir / "valid"
        unexpected = [path.name for path in run_dir.iterdir()
                      if path.name not in {"training.log", "evaluation.log"}]
        if completed.exists() or evaluation_output.exists() or unexpected:
            raise ValueError(f"run directory contains completed or unknown outputs: {run_dir}")
    if checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise ValueError(f"checkpoint directory already contains files: {checkpoint_dir}")
    run_dir.mkdir(parents=True, exist_ok=True)

    cache_dir = ensure_inside_project(PROJECT / "cache")
    tmp_dir = ensure_inside_project(cache_dir / "tmp")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({
        "PYTHONPATH": str(PROJECT / "src"),
        "TMPDIR": str(tmp_dir),
        "HF_HOME": str(cache_dir / "huggingface"),
        "XDG_CACHE_HOME": str(cache_dir),
        "TORCH_HOME": str(cache_dir / "torch"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache_dir / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache_dir / "triton"),
        "CUDA_CACHE_PATH": str(cache_dir / "cuda"),
        "PYTHONUNBUFFERED": "1",
    })

    common = ["--model", str(model), "--adapter", str(adapter),
              "--dp-eta", str(args.dp_eta),
              "--max-embedding-norm", str(args.max_embedding_norm),
              "--seed", str(args.seed), "--log-every", str(args.log_every)]
    python = sys.executable
    train_command = [python, "-m", "multi_turns.baseline.snd.train", *common,
                     "--train-data", str(train_data),
                     "--output-dir", str(checkpoint_dir)]
    if args.limit_train_samples is not None:
        train_command += ["--limit-train-samples", str(args.limit_train_samples)]
    run_stage("snd_output_training", train_command, run_dir / "training.log", env)

    snd_checkpoint = checkpoint_dir / "checkpoint-epoch-01"
    config_path = snd_checkpoint / "config.json"
    if not config_path.is_file():
        raise RuntimeError(f"training did not produce expected checkpoint: {snd_checkpoint}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("phase") != "client_side_output_denoising":
        raise RuntimeError("trained checkpoint does not declare output-side SnD protocol")

    eval_command = [python, "-m", "multi_turns.evaluation.run_privacy_experiments",
                    *common, "--data", str(valid_data), "--snd", str(snd_checkpoint),
                    "--conditions", "dp_snd", "--simulator-no-lora",
                    "--output-dir", str(run_dir / "valid")]
    if args.limit_valid_samples is not None:
        eval_command += ["--limit", str(args.limit_valid_samples)]
    run_stage("snd_output_valid_evaluation", eval_command,
              run_dir / "evaluation.log", env)

    report = json.loads((run_dir / "valid/comparison.json").read_text(encoding="utf-8"))
    summary = report["experiments"]["dp_snd"]
    metadata = {
        "run_id": args.run_id,
        "protocol": "DP-noised user embeddings to assistant; shared client-side SnD corrects each assistant output hidden state",
        "dp_eta": args.dp_eta,
        "max_embedding_norm": args.max_embedding_norm,
        "assistant_lora": str(adapter),
        "simulator_uses_lora": False,
        "train_data": str(train_data),
        "valid_data": str(valid_data),
        "snd_checkpoint": str(snd_checkpoint),
        "metrics": summary,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "summary": str(run_dir / "summary.json"),
                      "metrics": summary}, ensure_ascii=False), flush=True)


def main() -> None:
    package = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="snd_output_eta34000_20261125")
    parser.add_argument("--model", type=Path, default=PROJECT.parent / "llms/Qwen3-4B")
    parser.add_argument("--adapter", type=Path,
                        default=package / "model/checkpoint/checkpoint-epoch-02")
    parser.add_argument("--train-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/train/emp_train.json")
    parser.add_argument("--valid-data", type=Path,
                        default=PROJECT / "dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    parser.add_argument("--dp-eta", type=float, default=34000)
    parser.add_argument("--max-embedding-norm", type=float, default=0.974)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--limit-train-samples", type=int)
    parser.add_argument("--limit-valid-samples", type=int)
    args = parser.parse_args()
    if (not args.run_id.replace("_", "").replace("-", "").isalnum()
            or min(args.dp_eta, args.max_embedding_norm, args.log_every) <= 0
            or any(value is not None and value < 1 for value in
                   (args.limit_train_samples, args.limit_valid_samples))):
        parser.error("invalid run id or non-positive numeric option")
    run(args)


if __name__ == "__main__":
    main()
