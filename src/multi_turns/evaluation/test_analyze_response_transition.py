"""Verify paired analysis keeps response, next message, and transition separate."""

import json
import tempfile
import unittest
from pathlib import Path

from .analyze_response_transition import analyze
from .judge_next_question import PROJECT


class TransitionAnalysisTests(unittest.TestCase):
    def test_paired_dimensions_do_not_inherit_reply_failure(self):
        with tempfile.TemporaryDirectory(dir=PROJECT / "results") as directory:
            path = Path(directory) / "ratings.jsonl"
            rows = [
                ("clean", 4, 4, 5, "C"),
                ("dp", 2, 4, 3, "R"),
                ("dp_hidden_echo", 1, 4, 2, "E"),
            ]
            path.write_text("".join(json.dumps({
                "sample_id": "sample", "turn": 1, "condition": condition,
                "ratings": {"assistant_quality": assistant, "next_user_quality": user,
                            "transition_quality": transition, "next_user_effect": effect},
                "audit_flags": [],
            }) + "\n" for condition, assistant, user, transition, effect in rows))
            result = analyze([path], draws=10)
        self.assertEqual(result["paired_transitions"], 1)
        delta = result["pairwise"]["dp_minus_clean"]
        self.assertEqual(delta["assistant_quality"]["mean_delta"], -2)
        self.assertEqual(delta["next_user_quality"]["mean_delta"], 0)
        self.assertEqual(delta["transition_quality"]["mean_delta"], -2)


if __name__ == "__main__":
    unittest.main()
