# Multi-Turn DP and HiddenEcho

This package contains the role-isolated EmpatheticDialogues runner, d-chi
embedding perturbation, three Qwen3-compatible denoising baselines, and the
multi-condition evaluator. Baseline implementations and commands are described
in [baseline/README.md](baseline/README.md).

## Conditions

- `clean`: checkpoint-epoch-02 LoRA with no embedding noise or correction.
- `dp`: d-chi noise on each user utterance embedding. Stable sample/utterance
  keys reuse the same perturbation when the conversation history is rebuilt.
  Noisy user token embeddings are L2-clipped to 0.974 by default; set
  `--max-embedding-norm 0` to disable clipping.
- `dp_hidden_echo`: the same d-chi inputs, with the shared HiddenEcho module
  correcting Qwen3 hidden states between decoder layers on every answerer call.
- `dp_snd`: assistant generation uses the DP-noised user embeddings. A shared
  client-side SnD corrector adjusts each assistant next-token hidden state,
  using local clean-input and effective-noise summaries, on every response and
  classification call.
- `dp_gan_dp`: a shared GAN-DP generator applied at the same positions.

The user simulator runs in its own prompt context and may read the private
situation and emotion label. The answerer never receives those fields. The
fixed final classification instruction is excluded from DP; previous protected
user utterances remain noised in the rebuilt history.

## Train HiddenEcho

Run from the workspace root:

```bash
PYTHONPATH=zhx_multi_turns/src zhx_multi_turns/env/.venv/bin/python \
  -m multi_turns.baseline.hidden_echo.train \
  --adapter zhx_multi_turns/src/multi_turns/model/checkpoint/checkpoint-epoch-02 \
  --output-dir zhx_multi_turns/src/multi_turns/model/checkpoint/hidden_echo_multiturn \
  --dp-eta 5000 --max-embedding-norm 0.974 --epochs 1
```

The trainer uses only the train split, freezes the Qwen3 base and checkpoint-2
LoRA, and updates one shared, depth-specific bottleneck corrector. Its loss
combines the final label token's causal cross-entropy with normalized clean/noisy
hidden-state alignment. Source Speaker A utterances provide the per-turn
training inputs; generated simulator questions at evaluation time may have a
distribution shift and should be checked in the saved trajectories.

Use `--limit-train-samples 1 --gradient-accumulation-steps 1` for a code smoke
test. Smoke outputs must use a separate directory under the checkpoint folder.

## Evaluate

After training, compare all three conditions on valid:

```bash
PYTHONPATH=zhx_multi_turns/src zhx_multi_turns/env/.venv/bin/python \
  -m multi_turns.evaluation.run_privacy_experiments \
  --adapter zhx_multi_turns/src/multi_turns/model/checkpoint/checkpoint-epoch-02 \
  --hidden-echo zhx_multi_turns/src/multi_turns/model/checkpoint/hidden_echo_multiturn/checkpoint-epoch-01 \
  --output-dir zhx_multi_turns/results/checkpoint2_dp_hidden_echo_valid
```

Training and inference use the same d-chi noise and embedding clipping settings.
The current eta-based prototype does not provide a formal composed privacy guarantee;
the sensitivity/clipping definition and multi-message accountant remain separate
requirements for such a claim. All checkpoints, logs, and evaluation outputs
must stay inside `zhx_multi_turns/`.
