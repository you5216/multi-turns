# EmpatheticDialogues Multi-Turn Experiments

## Structure

- `multi_turns/data/loader.py`: validates and reads formatted EmpatheticDialogues JSON arrays.
- `multi_turns/privacy/dchi.py`: deterministic per-utterance d-chi embedding noise.
- `multi_turns/model/qwen.py`: local Qwen3-4B backend with clean and noisy embedding inputs.
- `multi_turns/conversation/`: isolated role prompts and sequential conversation runner.
- `multi_turns/evaluation/metrics.py`: strict 32-class scoring and invalid output accounting.
- `run_emp_dialogues.py`: command-line experiment runner.
- `train_lora_classifier.py`: LoRA fine-tuning on complete source dialogues.
- `tests/`: unit tests for data, role boundaries, noise reuse, and metrics.

## Environment

From the workspace root:

```bash
PY=zhx_multi_turns/env/.venv/bin/python
PYTHONPATH=zhx_multi_turns/src $PY -m unittest discover -s zhx_multi_turns/src/tests -v
```

The runner defaults to `llms/Qwen3-4B` and loads one model instance. The formatted
dataset reader selects one JSON file at a time; the 2/3/4-turn test files overlap
and should not be concatenated as independent examples.

## Run

Smoke test the DP condition on two training examples:

```bash
PY=zhx_multi_turns/env/.venv/bin/python
$PY zhx_multi_turns/src/run_emp_dialogues.py --condition dp --dp-eta 5000 \
  --limit 2 --output zhx_multi_turns/results/emp_train_dp_smoke.jsonl
```

Run clean using a distinct output path:

```bash
$PY zhx_multi_turns/src/run_emp_dialogues.py --condition clean \
  --limit 2 --output zhx_multi_turns/results/emp_train_clean_smoke.jsonl
```

For validation or test data, pass `--data` with one file under
`dataset/EmpatheticDialogues_prepared/`. Add `--resume` after interruption. Each run writes
JSONL trajectories, a `.metrics.json` summary, and a `.errors.jsonl` file.

## LoRA Fine-Tuning

Install the added PEFT dependency in the project environment, then run three epochs:

```bash
zhx_multi_turns/env/.venv/bin/pip install 'peft>=0.17,<1'
PYTHONPATH=zhx_multi_turns/src zhx_multi_turns/env/.venv/bin/python \
  zhx_multi_turns/src/train_lora_classifier.py --epochs 3
```

The model input contains every source A/B utterance with speaker names. The scenario
and target label are excluded from the input; only the assistant's target label is
trained. Each epoch writes a resumable `checkpoint-epoch-NN/`, and the lowest-valid-loss
adapter is saved under `best/`. Resume with `--resume-from-checkpoint` pointing to an
epoch checkpoint. `--limit-train-samples 32 --limit-valid-samples 16 --epochs 1` runs
a small pipeline check. All generated files must stay inside `zhx_multi_turns/`; the
training and experiment runners reject output paths outside that directory.

## DP Protocol

The DP condition applies HiddenEcho's d-chi noise idea to embeddings for every
user utterance that reaches the answerer. A stable per-sample/per-utterance seed
reuses the same perturbation whenever history is rebuilt. System instructions,
assistant replies, and the final classification question are not perturbed. The
simulator retains its private scenario and target label, which are excluded from
the answerer's prompt.

`--dp-eta` controls noise magnitude: larger eta means lower noise. This prototype
does not claim a formally composed privacy guarantee; clipping and a multi-message
privacy accountant must be specified before making such a claim. The `clean`
condition uses the same dialogue runner without perturbation.
