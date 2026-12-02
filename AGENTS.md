# Project File Location Rule

All code and generated artifacts for this project must be stored under
`zhx_multi_turns/`. Do not write checkpoints, logs, datasets, temporary outputs, or
other project files elsewhere unless the user explicitly authorizes it. When a tool
or script accepts an output path, keep it inside this directory and reject paths
that resolve outside it.
