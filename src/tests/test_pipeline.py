"""Tests for formatted-data loading, role isolation, DP scope, and scoring."""

import unittest

from multi_turns.conversation.prompts import ANSWERER_SYSTEM
from multi_turns.conversation.runner import CleanCondition, DPCondition, run_sample
from multi_turns.data.loader import (EMPATHETIC_DIALOGUES_LABELS, FINAL_QUESTION,
                                     prepare_emp_dialogues, prepare_samples,
                                     simulation_rounds)
from multi_turns.evaluation.metrics import evaluate_records
from multi_turns.privacy.dchi import UserMessageDP
from multi_turns.privacy.encoding import PromptTooLong, encode_messages


def sample(turn_count=4, sample_id="ED-test"):
    return {
        "sample_id": sample_id,
        "source": {"conversation_id": f"conv-{sample_id}", "source_turn_count": turn_count},
        "initial_user_message": "My daughter was hurt.",
        "local_user_simulator_only": {
            "target_emotion": "afraid", "situation": "PRIVATE_SCENARIO_8675309"
        },
    }


class FakeBackend:
    def __init__(self):
        self.calls = []
        self.generation_kwargs = []
        self.dp_calls = []

    def generate(self, messages, **kwargs):
        self.calls.append(messages)
        self.generation_kwargs.append(kwargs)
        if "dp_user_message_keys" in kwargs:
            self.dp_calls.append((messages, kwargs["dp_user_message_keys"], kwargs["dp_eta"]))
        if messages[0]["content"].startswith("You simulate"):
            return "I hope she recovers."
        if messages[-1]["content"] == FINAL_QUESTION or "32 categories" in messages[-1]["content"]:
            return "afraid"
        return "That sounds difficult. What happened next?"


class PipelineTests(unittest.TestCase):
    def test_round_counts(self):
        self.assertEqual([simulation_rounds(n) for n in (1, 2, 3, 4, 5)], [1, 1, 2, 2, 3])
        with self.assertRaises(ValueError):
            simulation_rounds(0)

    def test_formatted_dataset_reader_preserves_all_turns_and_32_labels(self):
        record = {
            "id": "hit:1_conv:2", "scenario": "Private situation.", "emotion_label": "trusting",
            "speaker_a_idx": "2", "speaker_b_idx": "3", "num_turns": 2,
            "turns": [
                {"turn_id": 1, "speaker_a": {"speaker_idx": "2", "text": "A one."},
                 "speaker_b": {"speaker_idx": "3", "text": "B one."}},
                {"turn_id": 2, "speaker_a": {"speaker_idx": "2", "text": "A two."},
                 "speaker_b": {"speaker_idx": "3", "text": "B two."}},
            ],
        }
        document = prepare_emp_dialogues([record], split="test")
        item = document["samples"][0]
        self.assertEqual(document["metadata"]["candidate_labels"], list(EMPATHETIC_DIALOGUES_LABELS))
        self.assertEqual(item["initial_user_message"], "A one.")
        self.assertEqual(item["simulation_rounds"], 2)
        self.assertEqual(item["final_classification"]["expected_label"], "trusting")
        self.assertEqual(len(item["source_reference_turns_review_only"]), 4)

    def test_clean_runner_keeps_private_context_out_of_answerer(self):
        item = prepare_samples([sample()])["samples"][0]
        backend = FakeBackend()
        result = run_sample(item, backend, CleanCondition())
        self.assertEqual(len(result["trajectory"]), 2)
        for messages in backend.calls:
            if not messages[0]["content"].startswith("You simulate"):
                self.assertNotIn("PRIVATE_SCENARIO_8675309", str(messages))

    def test_simulator_can_run_without_lora_while_answerer_uses_default_adapter(self):
        item = prepare_samples([sample()])['samples'][0]
        backend = FakeBackend()
        run_sample(item, backend, CleanCondition(), simulator_use_lora=False)
        simulator_calls = [kwargs for messages, kwargs in
                           zip(backend.calls, backend.generation_kwargs, strict=True)
                           if messages[0]["content"].startswith("You simulate")]
        self.assertTrue(simulator_calls)
        self.assertTrue(all(kwargs["use_lora"] is False for kwargs in simulator_calls))

    def test_dp_reuses_each_user_utterance_noise_and_skips_final_question(self):
        item = prepare_samples([sample()])["samples"][0]
        backend = FakeBackend()
        run_sample(item, backend, DPCondition(eta=5000), condition_name="dp")
        self.assertEqual(len(backend.dp_calls), 3)
        self.assertEqual(backend.dp_calls[0][1], {1: "ED-test:user-utterance:0"})
        self.assertEqual(backend.dp_calls[1][1], {
            1: "ED-test:user-utterance:0", 3: "ED-test:user-utterance:1"})
        self.assertEqual(backend.dp_calls[2][1], {
            1: "ED-test:user-utterance:0", 3: "ED-test:user-utterance:1"})
        self.assertIn("Do not label", ANSWERER_SYSTEM)

    def test_dchi_noise_is_deterministic_by_key(self):
        import torch

        dp = UserMessageDP(5000)
        first = dp.noise((3, 12), device="cpu", dtype=torch.float32, key="s:u:0")
        self.assertTrue(torch.equal(first, dp.noise((3, 12), device="cpu",
                                                   dtype=torch.float32, key="s:u:0")))
        self.assertFalse(torch.equal(first, dp.noise((3, 12), device="cpu",
                                                    dtype=torch.float32, key="s:u:1")))

    def test_dp_embedding_clipping_limits_perturbed_user_tokens(self):
        import torch

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "|".join(message["content"] for message in messages)

            def __call__(self, rendered, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]]),
                        "offset_mapping": torch.tensor([[[0, 1], [2, 3]]])}

        class Model:
            def __init__(self):
                self.embedding = torch.nn.Embedding(3, 4)
                torch.nn.init.constant_(self.embedding.weight, 0.01)

            def get_input_embeddings(self):
                return self.embedding

        _, clean, noisy = encode_messages(
            Tokenizer(), Model(),
            [{"role": "user", "content": "a"},
             {"role": "assistant", "content": "b"}],
            {0: "clip-test"}, UserMessageDP(1), max_embedding_norm=0.1,
        )
        self.assertLessEqual(float(noisy[0, 0].norm()), 0.100001)
        self.assertTrue(torch.equal(clean[0, 1], noisy[0, 1]))

    def test_dp_per_message_eta_changes_only_selected_user_noise(self):
        import torch

        class Tokenizer:
            eos_token_id = 9

            def apply_chat_template(self, messages, **kwargs):
                return "|".join(message["content"] for message in messages)

            def __call__(self, rendered, **kwargs):
                return {"input_ids": torch.tensor([[1, 2, 3]]),
                        "offset_mapping": torch.tensor([[[0, 1], [2, 3], [4, 5]]])}

        class Model:
            def __init__(self):
                self.embedding = torch.nn.Embedding(10, 8)
                torch.nn.init.constant_(self.embedding.weight, 0.01)

            def get_input_embeddings(self):
                return self.embedding

        messages = [{"role": "user", "content": "a"},
                    {"role": "assistant", "content": "b"},
                    {"role": "user", "content": "c"}]
        options = dict(noise_keys={0: "first", 2: "second"}, dp=UserMessageDP(5000),
                       max_embedding_norm=None, mask_input_ids=True)
        baseline, _, baseline_noisy = encode_messages(Tokenizer(), Model(), messages,
                                                       **options)
        changed, _, changed_noisy = encode_messages(
            Tokenizer(), Model(), messages, noise_etas={2: 10000}, **options)
        self.assertEqual(changed["input_ids"].tolist(), [[9, 2, 9]])
        self.assertTrue(torch.equal(baseline["input_ids"], changed["input_ids"]))
        self.assertTrue(torch.equal(baseline_noisy[0, 0], changed_noisy[0, 0]))
        self.assertTrue(torch.equal(baseline_noisy[0, 1], changed_noisy[0, 1]))
        self.assertFalse(torch.equal(baseline_noisy[0, 2], changed_noisy[0, 2]))
        with self.assertRaises(ValueError):
            encode_messages(Tokenizer(), Model(), messages,
                            noise_etas={2: 0}, **options)

    def test_dp_generation_ids_mask_protected_user_tokens(self):
        import torch

        class Tokenizer:
            eos_token_id = 9

            def apply_chat_template(self, messages, **kwargs):
                return "|".join(message["content"] for message in messages)

            def __call__(self, rendered, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]]),
                        "offset_mapping": torch.tensor([[[0, 1], [2, 3]]])}

        class Model:
            def __init__(self):
                self.embedding = torch.nn.Embedding(10, 4)

            def get_input_embeddings(self):
                return self.embedding

        ids, clean, noisy = encode_messages(
            Tokenizer(), Model(),
            [{"role": "user", "content": "a"},
             {"role": "assistant", "content": "b"}],
            {0: "private-user"}, UserMessageDP(5000), mask_input_ids=True,
        )
        self.assertEqual(ids["input_ids"].tolist(), [[9, 2]])
        self.assertFalse(torch.equal(clean[0, 0], noisy[0, 0]))
        self.assertTrue(torch.equal(clean[0, 1], noisy[0, 1]))

    def test_long_prompt_is_rejected_before_embedding_lookup(self):
        import torch

        class Tokenizer:
            def apply_chat_template(self, messages, **kwargs):
                return "abc"

            def __call__(self, rendered, **kwargs):
                return {"input_ids": torch.tensor([[1, 2]]),
                        "offset_mapping": torch.tensor([[[0, 1], [1, 2]]])}

        class Model:
            def get_input_embeddings(self):
                raise AssertionError("embedding lookup must not happen")

        with self.assertRaises(PromptTooLong):
            encode_messages(Tokenizer(), Model(), [{"role": "user", "content": "abc"}],
                            max_input_tokens=1)

    def test_metrics_accept_all_32_labels_even_for_partial_test_subset(self):
        item = prepare_emp_dialogues([{
            "id": "one", "scenario": "Situation", "emotion_label": "afraid",
            "speaker_a_idx": "1", "speaker_b_idx": "2", "num_turns": 1,
            "turns": [{"turn_id": 1,
                       "speaker_a": {"speaker_idx": "1", "text": "User text."},
                       "speaker_b": {"speaker_idx": "2", "text": "Reply."}}],
        }])["samples"][0]
        record = {"sample_id": "one", "condition": "dp", "simulation_rounds": 1,
                  "trajectory": [{"round": 1, "user": "User text.", "assistant": "Reply."}],
                  "classification": {"question": item["final_classification"]["question"],
                                     "raw_output": "trusting"}}
        report = evaluate_records([item], [record])
        self.assertEqual(report["conditions"]["dp"]["overall"]["confusion_matrix"]["afraid"]["trusting"], 1)

    def test_invalid_output_is_counted_wrong(self):
        item = prepare_samples([sample()])["samples"][0]
        backend = FakeBackend()
        result = run_sample(item, backend, CleanCondition())
        result["classification"]["raw_output"] = "The emotion is afraid."
        score = evaluate_records([item], [result])["conditions"]["clean"]["overall"]
        self.assertEqual(score["invalid_output_rate"], 1.0)
        self.assertEqual(score["accuracy"], 0.0)


if __name__ == "__main__":
    unittest.main()
