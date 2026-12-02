#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(dirname "${PROJECT_DIR}")"
TRAIN_PID="${1:?usage: evaluate_clipped_hidden_echo_after_training.sh TRAIN_PID}"
TRAIN_LOG="${PROJECT_DIR}/logs/hidden_echo_train_clip0974_20261119.log"
CHECKPOINT="${PROJECT_DIR}/src/multi_turns/model/checkpoint/hidden_echo_multiturn_clip0974/checkpoint-epoch-01"
OUTPUT_DIR="${PROJECT_DIR}/results/checkpoint2_dp_hidden_echo_valid_clip0974"

while kill -0 "${TRAIN_PID}" 2>/dev/null; do
  sleep 60
done

if ! grep -q '"step": 17731' "${TRAIN_LOG}" || \
   [[ ! -s "${CHECKPOINT}/hidden_echo.safetensors" ]]; then
  printf 'Training did not reach the final step or checkpoint is missing; evaluation skipped.\n' >&2
  exit 1
fi

if [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  printf 'Output directory is not empty: %s\n' "${OUTPUT_DIR}" >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PROJECT_DIR}/env/.venv/bin/python" -m multi_turns.evaluation.run_privacy_experiments \
  --data "${PROJECT_DIR}/dataset/EmpatheticDialogues_prepared/valid/emp_valid.json" \
  --model "${WORKSPACE_DIR}/llms/Qwen3-4B" \
  --adapter "${PROJECT_DIR}/src/multi_turns/model/checkpoint/checkpoint-epoch-02" \
  --hidden-echo "${CHECKPOINT}" \
  --output-dir "${OUTPUT_DIR}" \
  --dp-eta 5000 --max-embedding-norm 0.974 --seed 20261113
