"""Test fast judge output contract and next-question scoring semantics."""

import unittest

from .analyze_next_question_judgments import score_of
from .judge_next_question_fast import parse_score, read_prompts


class FastJudgeTests(unittest.TestCase):
    def test_short_output_is_single_valid_digit(self):
        self.assertEqual(parse_score("4"), 4)
        self.assertIsNone(parse_score("4 because it is relevant"))
        self.assertIsNone(parse_score("6"))

    def test_failed_assistant_reply_does_not_cap_next_message_score(self):
        row = {"score": 5, "effective_score": 5,
               "audit_flags": ["ordinary_reply_is_emotion_label"]}
        self.assertEqual(score_of(row), 5)
        self.assertEqual(row["score"], 5)
        row["audit_flags"] = ["reply_claims_not_to_understand"]
        self.assertEqual(score_of(row), 5)
        row["audit_flags"] = []
        self.assertEqual(score_of(row), 5)

    def test_prompts_are_short_and_define_one_to_five(self):
        system, user = read_prompts()
        self.assertIn("1-5", system)
        self.assertIn("{candidate_next_user_message}", user)


if __name__ == "__main__":
    unittest.main()
