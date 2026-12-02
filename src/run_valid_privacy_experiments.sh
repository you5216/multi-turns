#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKSPACE_DIR="$(dirname "${PROJECT_DIR}")"
PYTHON="${PROJECT_DIR}/env/.venv/bin/python"
OUTPUT_DIR="${PROJECT_DIR}/results/checkpoint2_dp_hidden_echo_valid"

for required_path in \
  "${PROJECT_DIR}/dataset/EmpatheticDialogues_prepared/valid/emp_valid.json" \
  "${WORKSPACE_DIR}/llms/Qwen3-4B" \
  "${PROJECT_DIR}/src/multi_turns/model/checkpoint/checkpoint-epoch-02" \
  "${PROJECT_DIR}/src/multi_turns/model/checkpoint/hidden_echo_multiturn/checkpoint-epoch-01"; do
  if [[ ! -e "${required_path}" ]]; then
    printf 'Required path does not exist: %s\n' "${required_path}" >&2
    exit 1
  fi
done

if [[ -d "${OUTPUT_DIR}" ]] && find "${OUTPUT_DIR}" -mindepth 1 -print -quit | grep -q .; then
  printf 'Output directory is not empty: %s\n' "${OUTPUT_DIR}" >&2
  exit 1
fi

export PYTHONPATH="${PROJECT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
exec "${PYTHON}" -m multi_turns.evaluation.run_privacy_experiments \
  --data "${PROJECT_DIR}/dataset/EmpatheticDialogues_prepared/valid/emp_valid.json" \
  --model "${WORKSPACE_DIR}/llms/Qwen3-4B" \
  --adapter "${PROJECT_DIR}/src/multi_turns/model/checkpoint/checkpoint-epoch-02" \
  --hidden-echo "${PROJECT_DIR}/src/multi_turns/model/checkpoint/hidden_echo_multiturn/checkpoint-epoch-01" \
  --output-dir "${OUTPUT_DIR}" \
  --dp-eta 5000 --max-embedding-norm 0.974 --seed 20261113
