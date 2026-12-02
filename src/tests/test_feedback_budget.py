"""Check that reply feedback changes subsequent user-message perturbation only."""

import unittest

from multi_turns.evaluation.run_feedback_budget_pilot import generate


class FakeBackend:
    def __init__(self, signal):
        self.signal = signal
        self.last_feedback_signal = None
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append(kwargs)
        self.last_feedback_signal = self.signal
        return "afraid" if kwargs["temperature"] == 0 else "I hear you."


class FeedbackBudgetTests(unittest.TestCase):
    def test_first_reply_sets_later_etas_and_reuses_old_message_eta(self):
        sample = {"sample_id": "example", "final_classification": {
            "question": "Classify the emotion.", "expected_label": "afraid"}}
        users = ["First question", "Second question", "Third question"]
        for signal, expected in ((0.1, [34000.0, 28000.0, 40000.0]),
                                 (0.9, [34000.0, 40000.0, 28000.0])):
            backend = FakeBackend(signal)
            trajectory, answer, etas = generate(
                backend, sample, users, [34000.0] * 3,
                seed=11, echo=True, threshold=0.5)
            self.assertEqual(etas, expected)
            self.assertEqual(answer, "afraid")
            self.assertEqual(len(trajectory), 3)
            self.assertEqual(trajectory[0]["reply_correction_signal"], signal)
            self.assertEqual([call["dp_user_message_etas"] for call in backend.calls], [
                {1: expected[0]}, {1: expected[0], 3: expected[1]},
                {1: expected[0], 3: expected[1], 5: expected[2]},
                {1: expected[0], 3: expected[1], 5: expected[2]},
            ])
            self.assertNotIn(7, backend.calls[-1]["dp_user_message_etas"])


if __name__ == "__main__":
    unittest.main()
