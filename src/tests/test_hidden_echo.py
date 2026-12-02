"""Tests for differentiable layer correction and DP+HiddenEcho routing."""

import unittest

import torch
from torch import nn

from multi_turns.conversation.runner import DPHiddenEchoCondition, run_sample
from multi_turns.data.loader import FINAL_QUESTION, prepare_samples
from multi_turns.model.hidden_echo import HiddenEcho, HiddenEchoSession
from multi_turns.training.hidden_echo import accumulation_group_size, training_messages


def make_sample():
    return prepare_samples([{
        "sample_id": "echo-test",
        "source": {"conversation_id": "echo-test-conversation", "source_turn_count": 4},
        "initial_user_message": "The storm made me nervous.",
        "local_user_simulator_only": {
            "target_emotion": "afraid", "situation": "A private storm situation.",
        },
        "source_reference_turns_review_only": [
            {"role": "scenario_speaker", "text": "The storm made me nervous."},
            {"role": "listener", "text": "What worried you about it?"},
            {"role": "scenario_speaker", "text": "I was afraid the power would go out."},
            {"role": "listener", "text": "That sounds difficult."},
        ],
    }])["samples"][0]


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if messages[0]["content"].startswith("You simulate"):
            return "I keep thinking the power might go out."
        if messages[-1]["content"] == FINAL_QUESTION:
            return "afraid"
        return "That sounds frightening. Are you somewhere safe?"


class HiddenEchoTests(unittest.TestCase):
    def test_gradient_accumulation_scales_partial_final_group_correctly(self):
        sizes = [accumulation_group_size(step, 10, 4) for step in range(1, 11)]
        self.assertEqual(sizes, [4, 4, 4, 4, 4, 4, 4, 4, 2, 2])
        self.assertEqual(accumulation_group_size(1, 1, 8), 1)

    def test_layer_corrector_is_identity_at_initialization_and_trainable(self):
        module = HiddenEcho(hidden_size=32, num_hidden_layers=3, reduction_factor=4)
        clean = torch.randn(2, 5, 32)
        hidden = torch.randn(2, 5, 32, requires_grad=True)
        previous = None
        corrected_values = []
        for block in module.layers:
            corrected, previous = block(clean, hidden, previous)
            corrected_values.append(corrected)
        self.assertTrue(torch.equal(corrected_values[0], hidden))
        (corrected_values[-1].square().mean()).backward()
        self.assertIsNotNone(module.layers[-1].up.weight.grad)
        self.assertGreater(float(module.layers[-1].up.weight.grad.abs().sum()), 0.0)

    def test_session_hooks_correct_between_qwen_layers_and_uninstall(self):
        layer_type = type(
            "Qwen3DecoderLayer", (nn.Module,),
            {"__init__": lambda self: (nn.Module.__init__(self),
                                        setattr(self, "weight", nn.Parameter(torch.ones(()))))[0],
             "forward": lambda self, value: value + self.weight},
        )
        decoder_type = type("Qwen3Model", (nn.Module,), {
            "__init__": lambda self, layers: (nn.Module.__init__(self),
                                               setattr(self, "layers", nn.ModuleList(layers)))[0],
        })

        class FakeModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed_tokens = nn.Embedding(20, 8)
                self.model = decoder_type([layer_type(), layer_type()])

            def get_input_embeddings(self):
                return self.embed_tokens

            def forward(self, hidden):
                for layer in self.model.layers:
                    hidden = layer(hidden)
                return hidden

        model = FakeModel()
        corrector = HiddenEcho(hidden_size=8, num_hidden_layers=2, reduction_factor=2)
        clean = torch.randn(1, 4, 8)
        noisy = torch.randn(1, 4, 8, requires_grad=True)
        with HiddenEchoSession(corrector, model, clean) as session:
            output = model(noisy)
            model(torch.randn(1, 1, 8))
            output.sum().backward()
        self.assertEqual(session.prompt_correction_count, 2)
        self.assertEqual(session.reply_correction_count, 2)
        self.assertIsNotNone(session.reply_correction_magnitude)
        self.assertTrue(all(not layer._forward_hooks for layer in model.model.layers))
        self.assertIsNotNone(corrector.layers[0].up.weight.grad)

    def test_dp_hidden_echo_marks_each_answerer_call_only(self):
        sample = make_sample()
        backend = FakeBackend()
        result = run_sample(sample, backend, DPHiddenEchoCondition(eta=5000),
                            condition_name="dp_hidden_echo")
        answerer_calls = [kwargs for messages, kwargs in backend.calls
                          if not messages[0]["content"].startswith("You simulate")]
        self.assertEqual(len(answerer_calls), 3)
        self.assertTrue(all(kwargs["use_hidden_echo"] for kwargs in answerer_calls))
        self.assertEqual(answerer_calls[-1]["dp_user_message_keys"], {
            1: "echo-test:user-utterance:0", 3: "echo-test:user-utterance:1",
        })
        self.assertIn("hidden_echo", result)

    def test_training_noise_targets_source_user_turns_and_skips_classifier(self):
        sample = make_sample()
        messages, keys = training_messages(sample)
        self.assertEqual(list(keys), [1, 3])
        self.assertEqual(messages[-2]["content"], FINAL_QUESTION)
        self.assertEqual(messages[-1]["content"], "afraid")
        self.assertEqual(messages[-2]["role"], "user")


if __name__ == "__main__":
    unittest.main()
