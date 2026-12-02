"""Checks for the compact joint response/transition judge contract."""

import unittest

from .judge_response_transition import parse_score, read_prompts


class TransitionJudgeTests(unittest.TestCase):
    def test_four_character_contract(self):
        self.assertEqual(parse_score("244R"), {"assistant_quality": 2,
                         "next_user_quality": 4, "transition_quality": 4,
                         "next_user_effect": "R"})
        for invalid in ("244", "244X", "644R", "244R because", "2 4 4 R"):
            self.assertIsNone(parse_score(invalid))

    def test_prompt_evaluates_both_sides(self):
        system, template = read_prompts()
        self.assertIn("assistant reply quality", system)
        self.assertIn("transition quality", system)
        self.assertIn("{candidate_assistant_reply}", template)
        self.assertIn("{candidate_next_user_message}", template)


if __name__ == "__main__":
    unittest.main()
