"""Focused CPU checks for multi-turn embedding baselines."""

import tempfile
import unittest
from pathlib import Path

import torch

from multi_turns.baseline.common import PROJECT, correct_embeddings, load_module, protected_spans, save_module
from multi_turns.baseline.gan_dp.model import Discriminator, Generator
from multi_turns.baseline.snd.model import SnDDenoiser
from multi_turns.baseline.training_data import load_train_samples, training_prompts
from multi_turns.conversation.runner import DPGanDPCondition, DPSnDCondition, run_sample
from multi_turns.data.loader import prepare_samples


def sample():
    return prepare_samples([{
        "sample_id": "baseline-test",
        "source": {"conversation_id": "baseline-test", "source_turn_count": 4},
        "initial_user_message": "I am worried about the storm.",
        "local_user_simulator_only": {"target_emotion": "afraid",
                                      "situation": "Private storm background."},
        "source_reference_turns_review_only": [
            {"role": "scenario_speaker", "text": "I am worried about the storm."},
            {"role": "listener", "text": "What worries you?"},
            {"role": "scenario_speaker", "text": "The power might go out."},
            {"role": "listener", "text": "That sounds difficult."},
        ],
    }])["samples"][0]


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, messages, **kwargs):
        self.calls.append((messages, kwargs))
        if messages[0]["content"].startswith("You simulate"):
            return "I hope the power stays on."
        if "Choose only one" in messages[-1]["content"]:
            return "afraid"
        return "That sounds stressful."


class BaselineTests(unittest.TestCase):
    def test_training_prompts_use_source_turns_without_private_fields(self):
        prompts = list(training_prompts(sample()))
        self.assertEqual(len(prompts), 3)
        self.assertEqual(prompts[0][1], {1: "baseline-test:user-utterance:0"})
        self.assertEqual(prompts[-1][1], {
            1: "baseline-test:user-utterance:0", 3: "baseline-test:user-utterance:1",
        })
        rendered = str(prompts)
        self.assertNotIn("Private storm background", rendered)
        self.assertNotIn("target_emotion", rendered)
        self.assertNotIn("expected_label", rendered)

    def test_valid_split_cannot_be_used_for_baseline_training(self):
        data_root = PROJECT / "dataset/EmpatheticDialogues_prepared"
        self.assertEqual(len(load_train_samples(data_root / "train/emp_train.json", 1)), 1)
        with self.assertRaisesRegex(ValueError, "train split"):
            load_train_samples(data_root / "valid/emp_valid.json", 1)

    def test_input_corrector_preserves_unprotected_tokens_and_trains(self):
        clean = torch.randn(1, 8, 16)
        noisy = clean.clone()
        noisy[:, 1:4] += 0.5
        noisy[:, 6:8] += 0.5
        self.assertEqual(protected_spans(clean, noisy, 2), [(1, 3), (3, 4), (6, 8)])
        model = Generator(16, 16, 1, 4)
        method = "gan_dp"
        output = correct_embeddings(model, clean, noisy, 2, method=method)
        self.assertEqual(output.shape, clean.shape)
        self.assertTrue(torch.equal(output[:, 0], noisy[:, 0]))
        self.assertTrue(torch.equal(output[:, 4:6], noisy[:, 4:6]))
        output.square().mean().backward()
        self.assertGreater(float(model.up.weight.grad.abs().sum()), 0.0)

        with self.assertRaisesRegex(ValueError, "output-side"):
            correct_embeddings(SnDDenoiser(16, 16, 1, 4), clean, noisy, 2, method="snd")

    def test_snd_corrects_output_states_using_client_context(self):
        model = SnDDenoiser(16, 16, 1, 4)
        output_state = torch.randn(2, 16, requires_grad=True)
        clean_context = torch.randn(2, 16)
        noise_context = torch.randn(2, 16)
        corrected = model(output_state, clean_context, noise_context)
        self.assertEqual(corrected.shape, output_state.shape)
        self.assertTrue(torch.equal(corrected, output_state.float()))
        corrected.square().mean().backward()
        self.assertGreater(float(model.denoise[-1].weight.grad.abs().sum()), 0.0)
        discriminator = Discriminator(16)
        self.assertEqual(discriminator(torch.randn(2, 3, 16)).shape, (2, 3, 1))

    def test_checkpoint_roundtrip(self):
        module = Generator(16, 16, 1, 4)
        with tempfile.TemporaryDirectory(dir=PROJECT) as temp:
            path = Path(temp) / "checkpoint"
            save_module(module, path, {"method": "gan_dp", "architecture": module.architecture(),
                                       "max_chunk_tokens": 128, "dp_eta": 34000,
                                       "max_embedding_norm": 0.974})
            loaded, config = load_module(path, "gan_dp", Generator)
            self.assertEqual(config["dp_eta"], 34000)
            self.assertTrue(torch.equal(module.up.weight, loaded.up.weight))
            with self.assertRaises(ValueError):
                load_module(path, "snd", SnDDenoiser)

    def test_baseline_conditions_route_every_answerer_call(self):
        for condition, flag, metadata in (
            (DPSnDCondition(34000), "use_snd", "snd"),
            (DPGanDPCondition(34000), "use_gan_dp", "gan_dp"),
        ):
            backend = FakeBackend()
            result = run_sample(sample(), backend, condition, condition_name=f"dp_{metadata}")
            answerer = [kwargs for messages, kwargs in backend.calls
                        if not messages[0]["content"].startswith("You simulate")]
            self.assertEqual(len(answerer), 3)
            self.assertTrue(all(call[flag] for call in answerer))
            self.assertEqual(answerer[-1]["dp_user_message_keys"], {
                1: "baseline-test:user-utterance:0", 3: "baseline-test:user-utterance:1",
            })
            self.assertIn(metadata, result)


if __name__ == "__main__":
    unittest.main()
