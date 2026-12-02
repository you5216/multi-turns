"""Checks for LoRA classification sample construction and loss masking."""

import unittest

from train_lora_classifier import DialogueCollator, make_training_messages


class LoraTrainingTests(unittest.TestCase):
    def test_prompt_contains_full_dialogue_but_not_private_metadata(self):
        sample = {
            "sample_id": "sample-1",
            "local_user_simulator_only": {
                "situation": "PRIVATE_SCENARIO", "target_emotion": "afraid",
            },
            "source_reference_turns_review_only": [
                {"role": "scenario_speaker", "text": "A says the first thing."},
                {"role": "listener", "text": "B replies."},
                {"role": "scenario_speaker", "text": "A adds another detail."},
            ],
            "final_classification": {"expected_label": "afraid"},
        }
        messages = make_training_messages(sample)
        prompt = "\n".join(message["content"] for message in messages[:-1])
        self.assertIn("Speaker A: A says the first thing.", prompt)
        self.assertIn("Speaker B: B replies.", prompt)
        self.assertIn("Speaker A: A adds another detail.", prompt)
        self.assertNotIn("PRIVATE_SCENARIO", prompt)
        self.assertNotIn("Private target emotion", prompt)
        self.assertEqual(messages[-1], {"role": "assistant", "content": "afraid"})

    def test_collator_masks_padding_and_preserves_target_labels(self):
        batch = DialogueCollator(pad_token_id=0)([
            {"input_ids": [1, 2, 3], "labels": [-100, -100, 3]},
            {"input_ids": [4, 5], "labels": [-100, 5]},
        ])
        self.assertEqual(batch["input_ids"].tolist(), [[1, 2, 3], [4, 5, 0]])
        self.assertEqual(batch["labels"].tolist(), [[-100, -100, 3], [-100, 5, -100]])
        self.assertEqual(batch["attention_mask"].tolist(), [[1, 1, 1], [1, 1, 0]])


if __name__ == "__main__":
    unittest.main()
