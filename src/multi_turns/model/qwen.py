"""Single local Qwen backend supporting clean and perturbed input embeddings."""

from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

from ..baseline.common import correct_embeddings, load_module
from ..baseline.gan_dp.model import Generator
from ..baseline.hidden_echo.model import HiddenEcho
from ..baseline.snd.model import SnDDenoiser
from ..privacy.dchi import UserMessageDP
from ..privacy.encoding import encode_messages


class QwenBackend:
    def __init__(self, model_path: Path, max_input_tokens: int = 40960,
                 adapter_path: Path | None = None,
                 hidden_echo_path: Path | None = None,
                 snd_path: Path | None = None,
                 gan_dp_path: Path | None = None,
                 dp_max_embedding_norm: float | None = 0.974):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, dtype=torch.float16,
            device_map="auto", low_cpu_mem_usage=True,
        )
        self.model = (PeftModel.from_pretrained(base, adapter_path, is_trainable=False)
                      if adapter_path is not None else base).eval()
        self.input_device = self.model.get_input_embeddings().weight.device
        self.max_input_tokens = max_input_tokens
        if dp_max_embedding_norm is not None and dp_max_embedding_norm <= 0:
            raise ValueError("dp_max_embedding_norm must be positive or None")
        self.dp_max_embedding_norm = dp_max_embedding_norm
        self.last_feedback_signal: float | None = None
        self._dp: UserMessageDP | None = None
        self.hidden_echo = (HiddenEcho.from_config(hidden_echo_path).eval()
                            if hidden_echo_path is not None else None)
        self.snd, self.snd_config = (load_module(snd_path, "snd", SnDDenoiser)
                                     if snd_path is not None else (None, None))
        if (self.snd_config is not None
                and self.snd_config.get("phase") != "client_side_output_denoising"):
            raise ValueError("SnD checkpoint is not trained for output-side correction")
        self.gan_dp, self.gan_dp_config = (load_module(gan_dp_path, "gan_dp", Generator)
                                           if gan_dp_path is not None else (None, None))
        for method, config in (("SnD", self.snd_config), ("GAN-DP", self.gan_dp_config)):
            if config is not None:
                if config["architecture"]["embedding_size"] != self.model.config.hidden_size:
                    raise ValueError(f"{method} embedding width does not match Qwen3")
                if Path(config["base_model"]).resolve() != model_path.resolve():
                    raise ValueError(f"{method} checkpoint base model does not match Qwen3")
                if adapter_path is None or Path(config["assistant_lora"]).resolve() != adapter_path.resolve():
                    raise ValueError(f"{method} checkpoint assistant LoRA does not match")

    def device_summary(self) -> str:
        if not self.torch.cuda.is_available():
            return str(self.input_device)
        device_ids = set()
        for value in self.model.hf_device_map.values():
            if isinstance(value, int):
                device_ids.add(value)
            elif str(value).startswith("cuda"):
                device_ids.add(int(str(value).split(":")[1]))
        if not device_ids and str(self.input_device).startswith("cuda"):
            device_ids.add(self.input_device.index or 0)
        return ", ".join(
            f"cuda:{device_id} ({self.torch.cuda.get_device_name(device_id)})"
            for device_id in sorted(device_ids)
        )

    def _encode_with_dp(self, messages: list[dict], keys: dict[int, str], eta: float,
                        max_input_tokens: int | None = None,
                        return_protected_context: bool = False,
                        noise_etas: dict[int, float] | None = None):
        if self._dp is None or self._dp.eta != float(eta):
            self._dp = UserMessageDP(eta)
        return encode_messages(
            self.tokenizer, self.model, messages, keys, self._dp,
            noise_etas=noise_etas,
            max_embedding_norm=self.dp_max_embedding_norm,
            mask_input_ids=True,
            max_input_tokens=max_input_tokens or self.max_input_tokens,
            return_protected_context=return_protected_context,
        )

    def _generate_snd(self, inputs, embeddings, client_clean, client_noise, *,
                      max_new_tokens: int, temperature: float, seed: int,
                      use_lora: bool = True) -> str:
        module = self.snd
        config = self.snd_config
        if module is None or config is None:
            raise ValueError("SnD was requested but no checkpoint was loaded")
        if float(config["dp_eta"]) <= 0:
            raise ValueError("SnD checkpoint has an invalid DP eta")
        module = module.to(self.input_device).eval()
        attention_mask = inputs["attention_mask"]
        generated = []
        output_layer = self.model.get_output_embeddings()
        generator = self.torch.Generator(device=output_layer.weight.device)
        generator.manual_seed(seed)
        adapter_context = (self.model.disable_adapter()
                           if not use_lora and hasattr(self.model, "disable_adapter")
                           else nullcontext())
        with adapter_context, self.torch.inference_mode():
            outputs = self.model(inputs_embeds=embeddings, attention_mask=attention_mask,
                                 use_cache=True, output_hidden_states=True,
                                 return_dict=True)
            past_key_values = outputs.past_key_values
            hidden = outputs.hidden_states[-1][:, -1, :]
            for _ in range(max_new_tokens):
                raw_output = hidden.to(self.input_device).float()
                corrected = module(raw_output, client_clean, client_noise)
                logits = output_layer(corrected.to(output_layer.weight.device)).float()
                logits = logits[0, -1] if logits.ndim == 3 else logits[0]
                if temperature > 0:
                    logits = logits / temperature
                    probabilities = self.torch.softmax(logits, dim=-1)
                    sorted_probs, sorted_ids = self.torch.sort(probabilities, descending=True)
                    remove = sorted_probs.cumsum(dim=-1) - sorted_probs > 0.9
                    sorted_probs[remove] = 0
                    sorted_probs /= sorted_probs.sum().clamp_min(1e-12)
                    token = sorted_ids[self.torch.multinomial(
                        sorted_probs, 1, generator=generator
                    )]
                else:
                    token = logits.argmax(dim=-1)
                token_id = int(token.item())
                if token_id == self.tokenizer.eos_token_id:
                    break
                generated.append(token_id)
                if len(generated) >= max_new_tokens:
                    break
                next_ids = token.reshape(1, 1).to(self.input_device)
                attention_mask = self.torch.cat(
                    (attention_mask, self.torch.ones_like(next_ids)), dim=-1
                )
                outputs = self.model(input_ids=next_ids, attention_mask=attention_mask,
                                     past_key_values=past_key_values, use_cache=True,
                                     output_hidden_states=True, return_dict=True)
                past_key_values = outputs.past_key_values
                hidden = outputs.hidden_states[-1][:, -1, :]
        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    def generate(self, messages: list[dict], *, max_new_tokens: int, temperature: float,
                 seed: int, dp_user_message_keys: dict[int, str] | None = None,
                 dp_eta: float | None = None, use_hidden_echo: bool = False,
                 dp_user_message_etas: dict[int, float] | None = None,
                 use_snd: bool = False, use_gan_dp: bool = False,
                 use_lora: bool = True) -> str:
        self.last_feedback_signal = None
        if sum((use_hidden_echo, use_snd, use_gan_dp)) > 1:
            raise ValueError("select at most one denoising baseline")
        if (use_snd or use_gan_dp) and not dp_user_message_keys:
            raise ValueError("SnD and GAN-DP require DP-protected user messages")
        clean_embeddings = None
        embeddings = None
        snd_context = None
        if dp_user_message_keys:
            if dp_eta is None:
                raise ValueError("dp_eta is required when DP is enabled")
            encoded = self._encode_with_dp(
                messages, dp_user_message_keys, dp_eta,
                return_protected_context=use_snd,
                noise_etas=dp_user_message_etas,
            )
            if use_snd:
                inputs, clean_embeddings, embeddings, *snd_context = encoded
            else:
                inputs, clean_embeddings, embeddings = encoded
        else:
            inputs = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True, enable_thinking=False,
                return_tensors="pt",
            )
            if hasattr(inputs, "items"):
                inputs = {name: value.to(self.input_device) for name, value in inputs.items()
                          if hasattr(value, "to")}
            else:
                inputs = {"input_ids": inputs.to(self.input_device)}
            inputs["attention_mask"] = self.torch.ones_like(inputs["input_ids"])
            if use_hidden_echo:
                with self.torch.no_grad():
                    clean_embeddings = self.model.get_input_embeddings()(inputs["input_ids"])
                embeddings = clean_embeddings
        token_count = inputs["input_ids"].shape[-1]
        if token_count > self.max_input_tokens:
            raise ValueError(f"prompt has {token_count} tokens; limit is {self.max_input_tokens}")
        if use_snd or use_gan_dp:
            method = "snd" if use_snd else "gan_dp"
            module = self.snd if use_snd else self.gan_dp
            config = self.snd_config if use_snd else self.gan_dp_config
            if module is None or config is None:
                raise ValueError(f"{method} was requested but no checkpoint was loaded")
            if float(config["dp_eta"]) != float(dp_eta):
                raise ValueError(f"{method} checkpoint eta does not match evaluation eta")
            if config["max_embedding_norm"] != self.dp_max_embedding_norm:
                raise ValueError(f"{method} checkpoint clip norm does not match evaluation")
            if use_snd:
                return self._generate_snd(
                    inputs, embeddings, *snd_context,
                    max_new_tokens=max_new_tokens, temperature=temperature, seed=seed,
                    use_lora=use_lora,
                )
            module.to(self.input_device)
            with self.torch.no_grad():
                embeddings = correct_embeddings(
                    module, clean_embeddings, embeddings, config["max_chunk_tokens"],
                    method=method,
                )
        self.torch.manual_seed(seed)
        if self.torch.cuda.is_available():
            self.torch.cuda.manual_seed_all(seed)
        options = {"max_new_tokens": max_new_tokens, "do_sample": temperature > 0,
                   "pad_token_id": self.tokenizer.pad_token_id or self.tokenizer.eos_token_id}
        if temperature > 0:
            options.update(temperature=temperature, top_p=0.9)
        echo_session = None
        if use_hidden_echo:
            if self.hidden_echo is None:
                raise ValueError("HiddenEcho was requested but no module checkpoint was loaded")
            echo_session = self.hidden_echo.install(self.model, clean_embeddings)
        adapter_context = (self.model.disable_adapter()
                           if not use_lora and hasattr(self.model, "disable_adapter")
                           else nullcontext())
        with adapter_context, (echo_session if echo_session is not None else nullcontext()), \
                self.torch.inference_mode():
            output = self.model.generate(**inputs, inputs_embeds=embeddings, **options)
        if echo_session is not None:
            self.last_feedback_signal = echo_session.reply_correction_magnitude
        return self.tokenizer.decode(output[0, token_count:], skip_special_tokens=True).strip()
