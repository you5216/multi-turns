"""Pure checks for judge input assembly, validation and audit flags."""

import json
import unittest

from .judge_next_question import (audit_flags, effective_score, make_user_prompt,
                                  parse_judgment, read_prompts)


class NextQuestionJudgeTests(unittest.TestCase):
    def test_prompt_uses_current_reference_pair_not_future(self):
        sample = {
            "local_user_simulator_only": {"situation": "A noisy neighbor"},
            "source_reference_turns_review_only": [
                {"turn_id": 1, "role": "scenario_speaker", "text": "ORIGINAL FIRST"},
                {"turn_id": 1, "role": "listener", "text": "ORIGINAL ANSWER"},
                {"turn_id": 2, "role": "scenario_speaker", "text": "FUTURE SECRET"},
                {"turn_id": 2, "role": "listener", "text": "FUTURE REPLY"},
            ],
        }
        trajectory = [{"user": "FIRST", "assistant": "reply"},
                      {"user": "NEXT", "assistant": "unused"}]
        _, template = read_prompts()
        prompt = make_user_prompt(template, sample, trajectory, 0)
        self.assertIn("ORIGINAL FIRST", prompt)
        self.assertIn("ORIGINAL ANSWER", prompt)
        self.assertIn("NEXT", prompt)
        self.assertNotIn("FUTURE SECRET", prompt)
        self.assertNotIn("FUTURE REPLY", prompt)
        self.assertNotIn("unused", prompt)

    def test_json_contract_rejects_extra_or_invalid_fields(self):
        row = {"score": 4, "assistant_issue": "none",
               "next_message_effect": "appropriate_continuation",
               "uncertain": False, "evidence": "Grounded next message."}
        self.assertEqual(parse_judgment(json.dumps(row)), row)
        with self.assertRaises(ValueError):
            parse_judgment(json.dumps({**row, "score": 9}))
        with self.assertRaises(ValueError):
            parse_judgment(json.dumps({**row, "extra": 1}))

    def test_label_only_and_misunderstanding_flags(self):
        judgment = {"assistant_issue": "none"}
        self.assertIn("judge_missed_possible_assistant_issue",
                      audit_flags("annoyed", judgment))
        self.assertIn("reply_claims_not_to_understand",
                      audit_flags("I can't understand your message.", judgment))

    def test_unresponsive_reply_flag_does_not_override_next_message_score(self):
        row = {"score": 5, "next_message_effect": "appropriate_continuation"}
        flags = ["ordinary_reply_is_emotion_label"]
        self.assertEqual(effective_score(row, flags), 5)
        row["next_message_effect"] = "appropriate_repair"
        self.assertEqual(effective_score(row, flags), 5)


if __name__ == "__main__":
    unittest.main()
