"""Convert fixed-prefix interventions into paired judge trajectory inputs."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from .judge_next_question import CONDITIONS, PROJECT


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if not args.output_dir.resolve().is_relative_to(PROJECT.resolve()):
        parser.error("output must stay within project")
    rows = defaultdict(list)
    for line in args.input.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        rows[row["condition"]].append({
            "sample_id": row["sample_id"],
            "trajectory": [
                {"round": 1, "user": row["first_user"], "assistant": row["assistant_reply"]},
                {"round": 2, "user": row["next_user"], "assistant": ""},
            ],
        })
    if set(rows) != set(CONDITIONS) or len({len(rows[c]) for c in CONDITIONS}) != 1:
        raise ValueError("conditions do not align")
    ids = [{row["sample_id"] for row in rows[c]} for c in CONDITIONS]
    if len(set.intersection(*ids)) != len(ids[0]):
        raise ValueError("sample IDs do not align")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for condition in CONDITIONS:
        path = args.output_dir / f"{condition}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows[condition]), encoding="utf-8")
    print(f"prepared {len(ids[0])} paired samples")


if __name__ == "__main__":
    main()
