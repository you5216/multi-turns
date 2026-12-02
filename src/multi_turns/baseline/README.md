# Multi-turn Denoising Baselines

This package provides three baselines for DP-perturbed user messages:

- `hidden_echo/`: layer-wise correction during each assistant forward pass.
- `snd/`: client-side correction of assistant output hidden states.
- `gan_dp/`: correction of perturbed user embeddings before generation.

## SnD Protocol

For each answerer call, user utterances in the context are perturbed with the
configured d-chi mechanism. The assistant receives only the perturbed
embeddings; protected token IDs are masked with EOS placeholders. After each
assistant forward pass, the client-side SnD module receives the assistant's
next-token hidden state together with client-held summaries of the clean input
and effective perturbation. Its corrected state is passed through the model's
output projection to choose the next token. The same trained SnD module is
reused across all assistant turns and all generated tokens.

This is a generation-oriented adaptation of the representation-fusion idea in
SnD. The source SnD method targets classification, and Hidden Echo identifies
its limitations for text generation, so these results are not a reproduction
of the source classifier setup. The clean-input summary remains client-local
in a split deployment. This single-process implementation simulates that
boundary but does not itself enforce separate client/server memory or process
isolation. Therefore the method must not be described as preserving the same
privacy guarantee as sending only the DP representation to the model.

The trainer pairs clean-context and DP-context assistant next-token hidden
states on source dialogue prefixes from the **train** split. It does not expose
emotion labels to SnD training. One shared corrector is trained for the whole
dataset and reused at every assistant response; no per-turn checkpoint is
trained. The generated user simulator messages at evaluation time differ from
the source reference dialogue, which should be reported as a distribution
shift. The current multi-turn d-chi implementation has no formal composition
accountant.

## Train and Evaluate

Run commands from the workspace root. Keep all output directories inside
`zhx_multi_turns/` and use a new, empty checkpoint path:

```bash
PYTHONPATH=zhx_multi_turns/src zhx_multi_turns/env/.venv/bin/python \
  -m multi_turns.baseline.snd.train \
  --output-dir zhx_multi_turns/src/multi_turns/model/checkpoint/snd_eta34000_output_v1 \
  --dp-eta 34000 --max-embedding-norm 0.974
```

Evaluate the trained output-state corrector with:

```bash
PYTHONPATH=zhx_multi_turns/src zhx_multi_turns/env/.venv/bin/python \
  -m multi_turns.evaluation.run_privacy_experiments \
  --dp-eta 34000 --max-embedding-norm 0.974 \
  --snd zhx_multi_turns/src/multi_turns/model/checkpoint/snd_eta34000_output_v1/checkpoint-epoch-01 \
  --conditions dp_snd --output-dir zhx_multi_turns/results/snd_eta34000_output_v1
```

The evaluator rejects SnD checkpoints without the
`client_side_output_denoising` phase marker. This prevents old input-side SnD
checkpoints from being silently reused under the new generation protocol.
GAN-DP and Hidden Echo use their own training and evaluation commands.
