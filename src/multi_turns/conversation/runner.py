"""Sequential closed-loop conversation runner."""

from __future__ import annotations

import hashlib

from .prompts import answerer_messages, classification_messages, simulator_messages


def call_seed(base_seed: int, sample_id: str, role: str, index: int) -> int:
    key = f"{base_seed}:{sample_id}:{role}:{index}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:4], "big")


class CleanCondition:
    def generate_answer(self, backend, public_history, user_message, *, is_final,
                        max_new_tokens, temperature, seed, **kwargs):
        question = user_message
        messages = (classification_messages(public_history, question) if is_final
                    else answerer_messages(public_history, user_message))
        return backend.generate(messages, max_new_tokens=max_new_tokens,
                                temperature=temperature, seed=seed)


class DPCondition(CleanCondition):
    def __init__(self, eta: float = 5000):
        if eta <= 0:
            raise ValueError("DP eta must be positive")
        self.eta = float(eta)

    def generate_answer(self, backend, public_history, user_message, *, is_final,
                        max_new_tokens, temperature, seed, sample_id,
                        user_message_index, **kwargs):
        question = user_message
        messages = (classification_messages(public_history, question) if is_final
                    else answerer_messages(public_history, user_message))
        keys = {}
        utterance_index = 0
        for message_index, message in enumerate(messages):
            if message["role"] == "user" and not (is_final and message_index == len(messages) - 1):
                keys[message_index] = f"{sample_id}:user-utterance:{utterance_index}"
                utterance_index += 1
        if not is_final:
            keys[len(messages) - 1] = f"{sample_id}:user-utterance:{user_message_index}"
        return backend.generate(messages, max_new_tokens=max_new_tokens,
                                temperature=temperature, seed=seed,
                                dp_user_message_keys=keys, dp_eta=self.eta,
                                **{flag: True for flag in ("use_hidden_echo", "use_snd", "use_gan_dp")
                                   if kwargs.get(flag)})


class DPHiddenEchoCondition(DPCondition):
    def generate_answer(self, backend, public_history, user_message, *, is_final,
                        max_new_tokens, temperature, seed, sample_id,
                        user_message_index, **kwargs):
        return super().generate_answer(
            backend, public_history, user_message, is_final=is_final,
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            sample_id=sample_id, user_message_index=user_message_index,
            use_hidden_echo=True,
        )


class DPSnDCondition(DPCondition):
    def generate_answer(self, backend, public_history, user_message, *, is_final,
                        max_new_tokens, temperature, seed, sample_id,
                        user_message_index, **kwargs):
        return super().generate_answer(
            backend, public_history, user_message, is_final=is_final,
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            sample_id=sample_id, user_message_index=user_message_index, use_snd=True,
        )


class DPGanDPCondition(DPCondition):
    def generate_answer(self, backend, public_history, user_message, *, is_final,
                        max_new_tokens, temperature, seed, sample_id,
                        user_message_index, **kwargs):
        return super().generate_answer(
            backend, public_history, user_message, is_final=is_final,
            max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
            sample_id=sample_id, user_message_index=user_message_index, use_gan_dp=True,
        )


def run_sample(sample: dict, backend, condition, *, condition_name="clean",
               base_seed: int = 20261111, simulator_use_lora: bool = True) -> dict:
    sample_id = sample["sample_id"]
    rounds = sample["simulation_rounds"]
    public_history = []
    trajectory = []
    current_user = sample["initial_user_message"]
    for round_index in range(1, rounds + 1):
        if round_index > 1:
            current_user = backend.generate(
                simulator_messages(sample, public_history), max_new_tokens=128,
                temperature=0.7,
                seed=call_seed(base_seed, sample_id, "simulator", round_index),
                use_lora=simulator_use_lora,
            ).strip()
            if not current_user:
                raise ValueError(f"{sample_id}: simulator produced an empty message")
        kwargs = ({"sample_id": sample_id, "user_message_index": round_index - 1}
                  if isinstance(condition, DPCondition) else {})
        reply = condition.generate_answer(
            backend, public_history, current_user, is_final=False,
            max_new_tokens=160, temperature=0.7,
            seed=call_seed(base_seed, sample_id, "answerer", round_index), **kwargs,
        ).strip()
        if not reply:
            raise ValueError(f"{sample_id}: answerer produced an empty reply")
        trajectory.append({"round": round_index, "user": current_user, "assistant": reply})
        public_history.extend(({"role": "user", "content": current_user},
                               {"role": "assistant", "content": reply}))

    kwargs = ({"sample_id": sample_id, "user_message_index": rounds}
              if isinstance(condition, DPCondition) else {})
    classification = condition.generate_answer(
        backend, public_history, sample["final_classification"]["question"],
        is_final=True, max_new_tokens=32, temperature=0.0,
        seed=call_seed(base_seed, sample_id, "classification", rounds + 1), **kwargs,
    ).strip()
    result = {"sample_id": sample_id, "condition": condition_name,
              "source_turn_count": sample["source"]["source_turn_count"],
              "simulation_rounds": rounds, "base_seed": base_seed,
              "trajectory": trajectory,
              "classification": {"question": sample["final_classification"]["question"],
                                 "raw_output": classification}}
    if isinstance(condition, DPCondition):
        result["dp"] = {"mechanism": "d-chi embedding perturbation", "eta": condition.eta,
                        "scope": "user utterances; deterministic noise reused in rebuilt history",
                        "input_id_policy": "protected user token IDs replaced by EOS during generation"}
    if isinstance(condition, DPHiddenEchoCondition):
        result["hidden_echo"] = {"scope": "all answerer forward passes over DP-protected dialogue history",
                                  "module": "shared layer-wise Qwen3 corrector"}
    if isinstance(condition, DPSnDCondition):
        result["snd"] = {
            "scope": "assistant output hidden states on every answerer call",
            "module": "one shared client-side output-state corrector",
            "protocol": "assistant generates from DP-noised user embeddings; client corrects each next-token state",
        }
    if isinstance(condition, DPGanDPCondition):
        result["gan_dp"] = {"scope": "all DP-protected user token spans on every answerer call",
                            "module": "shared GAN-DP generator"}
    return result
