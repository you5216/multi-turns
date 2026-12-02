"""Two-turn Clean/DP rollouts and four-arm aligned hidden-state MSE."""
from __future__ import annotations
import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
from ..conversation.prompts import answerer_messages, simulator_messages
from ..conversation.runner import call_seed
from ..data.loader import load_prepared
from ..privacy.dchi import UserMessageDP
from ..baseline.hidden_echo.model import HiddenEcho

PACKAGE = Path(__file__).resolve().parents[1]
PROJECT = PACKAGE.parents[1]
WORKSPACE = PROJECT.parent


def write_jsonl(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    stream.flush()


class Probe:
    def __init__(self, args):
        self.a = args
        self.tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True,
                dtype=torch.float16, device_map="auto", low_cpu_mem_usage=True)
        self.model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False).eval()
        self.emb = self.model.get_input_embeddings()
        self.device = self.emb.weight.device
        self.dp = UserMessageDP(args.eta)
        echo_path = getattr(args, "hidden_echo", None)
        self.echo = HiddenEcho.from_config(echo_path).eval() if echo_path else None
        self.close_id = self.tok.convert_tokens_to_ids("</think>")
        if self.close_id == self.tok.unk_token_id:
            raise ValueError("tokenizer lacks </think> token")

    def encode(self, messages):
        rendered = self.tok.apply_chat_template(messages, tokenize=False,
                           add_generation_prompt=True,
                           enable_thinking=getattr(self.a, "enable_thinking", True))
        encoded = self.tok(rendered, add_special_tokens=False,
                           return_offsets_mapping=True, return_tensors="pt")
        ids = encoded["input_ids"].to(self.device)
        if ids.shape[1] > self.a.max_prompt_tokens:
            raise ValueError("prompt token limit exceeded")
        offsets = encoded["offset_mapping"][0].tolist()
        spans = {}
        cursor = 0
        for i, message in enumerate(messages):
            start = rendered.find(message["content"], cursor)
            if start < 0:
                raise ValueError("message alignment failed")
            end = start + len(message["content"])
            cursor = end
            if message["role"] == "user":
                spans[i] = [j for j, (lo, hi) in enumerate(offsets) if lo < end and hi > start]
                if not spans[i]:
                    raise ValueError("user message has no tokens")
        with torch.inference_mode():
            clean = self.emb(ids)
        return ids, clean, spans

    def perturb(self, clean, spans, keys, chosen):
        result = clean.clone()
        for i in chosen:
            positions = torch.tensor(spans[i], device=self.device)
            result[0, positions] += self.dp.noise(
                (len(positions), clean.shape[-1]), device=self.device,
                dtype=clean.dtype, key=keys[i])
            vec = result[0, positions]
            result[0, positions] = vec * (self.a.clip_norm / vec.norm(dim=-1,
                                            keepdim=True).clamp_min(1e-12)).clamp(max=1)
        return result

    @torch.inference_mode()
    def answer(self, messages, keys, chosen, seed, use_hidden_echo=False):
        ids, clean, spans = self.encode(messages)
        noisy = self.perturb(clean, spans, keys, chosen)
        masked = ids.clone()
        for i in chosen:
            masked[0, spans[i]] = self.tok.eos_token_id
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if use_hidden_echo and self.echo is None:
            raise ValueError("HiddenEcho checkpoint is required")
        session = self.echo.install(self.model, clean) if use_hidden_echo else nullcontext()
        with session:
            output = self.model.generate(input_ids=masked, inputs_embeds=noisy,
                attention_mask=torch.ones_like(ids), max_new_tokens=self.a.answer_tokens,
                do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        generated = output[0, ids.shape[1]:].tolist()
        raw = self.tok.decode(generated, skip_special_tokens=False)
        close = generated.index(self.close_id) if self.close_id in generated else -1
        think_start = 1 if generated and generated[0] == self.tok.convert_tokens_to_ids("<think>") else 0
        if getattr(self.a, "enable_thinking", True):
            thinking = self.tok.decode(generated[think_start:close], skip_special_tokens=True).strip() if close >= 0 else None
            final = self.tok.decode(generated[close + 1:], skip_special_tokens=True).strip() if close >= 0 else None
        else:
            thinking = None
            final = self.tok.decode(generated, skip_special_tokens=True).strip()
        terminated = bool(generated) and generated[-1] in {self.tok.eos_token_id,
            self.tok.convert_tokens_to_ids("<|im_end|>")}
        return {"ids": generated, "thinking": thinking, "answer": final, "raw": raw,
                "valid": bool((thinking or not getattr(self.a, "enable_thinking", True))
                              and final and terminated), "terminated": terminated,
                "echo_reply_correction": session.reply_correction_magnitude if use_hidden_echo else None}

    @torch.inference_mode()
    def next_user(self, sample, history, seed):
        encoded = self.tok.apply_chat_template(simulator_messages(sample, history),
            tokenize=True, add_generation_prompt=True, enable_thinking=False,
            return_tensors="pt")
        ids = (encoded["input_ids"] if hasattr(encoded, "keys") else encoded).to(self.device)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        with self.model.disable_adapter():
            output = self.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=128,
                do_sample=True, temperature=0.7, top_p=0.9,
                pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        return self.tok.decode(output[0, ids.shape[1]:], skip_special_tokens=True).strip()

    @torch.inference_mode()
    def replay(self, messages, keys, generated, round_number):
        ids, clean_prompt, spans = self.encode(messages)
        g = generated["ids"]
        if self.close_id not in g:
            raise ValueError("unclosed thinking")
        if ids.shape[1] + len(g) > self.a.max_replay_tokens:
            raise ValueError("replay token limit exceeded")
        clean = torch.cat((clean_prompt, self.emb(torch.tensor([g], device=self.device))), dim=1)
        close = g.index(self.close_id)
        think_start = 1 if g[0] == self.tok.convert_tokens_to_ids("<think>") else 0
        end = len(g) - 1 if generated["terminated"] else len(g)
        last_user = max(spans)
        stages = {"question_end": [spans[last_user][-1]],
                  "thinking": list(range(ids.shape[1]+think_start, ids.shape[1]+close)),
                  "answer": list(range(ids.shape[1]+close+1, ids.shape[1]+end))}
        indices = sorted(keys)
        arms = {"C00": (), "C10": (indices[0],)}
        if round_number == 2:
            arms.update(C01=(indices[1],), C11=tuple(indices))
        baseline = None
        singles = {}
        rows = []
        for arm, chosen in arms.items():
            embs = self.perturb(clean, spans, keys, chosen)
            if arm == "C00" and not torch.equal(embs, clean):
                raise AssertionError("C00 must have exactly zero embedding error")
            outputs = self.model(inputs_embeds=embs, output_hidden_states=True,
                                 use_cache=False, return_dict=True)
            if arm == "C00":
                baseline = [h.detach().float().cpu() for h in outputs.hidden_states]
                continue
            for layer, hidden in enumerate(outputs.hidden_states):
                for stage, positions in stages.items():
                    if not positions:
                        continue
                    ref = baseline[layer][0, positions]
                    diff = hidden[0, positions].float().cpu() - ref
                    if round_number == 2 and arm in ("C10", "C01"):
                        singles[(arm, layer, stage)] = diff
                    rows.append({"round": round_number, "arm": arm, "layer": layer,
                                 "stage": stage, "tokens": len(positions),
                                 "mse": float(diff.square().mean()),
                                 "nmse": float(diff.square().mean() / ref.square().mean().clamp_min(1e-8))})
                    if round_number == 2 and arm == "C11":
                        old = singles[("C10", layer, stage)]
                        new = singles[("C01", layer, stage)]
                        residual = diff - old - new
                        rows.append({"round": round_number, "arm": "interaction",
                                     "layer": layer, "stage": stage, "tokens": len(positions),
                                     "mse": float(residual.square().mean()),
                                     "nmse": float(residual.square().mean() / ref.square().mean().clamp_min(1e-8)),
                                     "old_new_inner_product": float((old * new).mean())})
        return rows


def run(a):
    out = a.output.resolve()
    out.relative_to(PROJECT.resolve())
    if any((out / filename).exists() for filename in
           ("summary.json", "trajectories.jsonl", "mse.jsonl", "errors.jsonl")):
        raise FileExistsError(f"refusing to overwrite existing run: {out}")
    out.mkdir(parents=True, exist_ok=True)
    samples = [s for s in load_prepared(a.data)["samples"] if s["simulation_rounds"] == 2]
    random.Random(a.seed).shuffle(samples)
    samples = samples[a.offset:a.offset + a.limit]
    probe = Probe(a)
    summary = {"selected": len(samples), "completed": 0, "failed": 0,
               "thinking_valid": 0, "thinking_total": 0, "mse_rows": 0,
               "eta": a.eta, "clip_norm": a.clip_norm, "model": str(a.model),
               "adapter": str(a.adapter), "answer_tokens": a.answer_tokens,
               "max_replay_tokens": a.max_replay_tokens,
               "thinking_enabled": True, "user_simulator_adapter": False,
               "dp_token_policy": "user message spans only; noisy embeddings and masked IDs",
               "mse_reference": "C00 on fixed Clean trajectory token sequence"}
    with (out/"trajectories.jsonl").open("w") as ftraj, \
         (out/"mse.jsonl").open("w") as fmse, \
         (out/"errors.jsonl").open("w") as ferr:
        for count, sample in enumerate(samples, 1):
            sid = sample["sample_id"]
            try:
                branches, sample_mse = {}, []
                for arm in ("Clean", "DP"):
                    history, turns = [], []
                    user = sample["initial_user_message"]
                    for t in (1, 2):
                        if t == 2:
                            user = probe.next_user(sample, history,
                                        call_seed(a.seed, sid, "simulator", t))
                        messages = answerer_messages(history, user)
                        indices = [i for i, m in enumerate(messages) if m["role"] == "user"]
                        keys = {i: f"{sid}:user-utterance:{n}" for n, i in enumerate(indices)}
                        selected = tuple(indices) if arm == "DP" else ()
                        answer = probe.answer(messages, keys, selected,
                                        call_seed(a.seed, sid, "answerer", t))
                        summary["thinking_total"] += 1
                        summary["thinking_valid"] += int(answer["valid"])
                        if arm == "Clean" and answer["valid"]:
                            sample_mse.extend(probe.replay(messages, keys, answer, t))
                        turns.append({"round": t, "user": user,
                                      "thinking": answer["thinking"],
                                      "answer": answer["answer"], "raw": answer["raw"],
                                      "terminated": answer["terminated"]})
                        if not answer["valid"]:
                            raise ValueError(f"{arm} turn {t}: invalid thinking/answer "
                                f"(closed={answer['thinking'] is not None}, "
                                f"answer={bool(answer['answer'])}, "
                                f"terminated={answer['terminated']}, "
                                f"generated_tokens={len(answer['ids'])})")
                        history += [{"role": "user", "content": user},
                                    {"role": "assistant", "content": answer["answer"]}]
                    branches[arm] = turns
                write_jsonl(ftraj, {"sample_id": sid, "branches": branches})
                for row in sample_mse:
                    write_jsonl(fmse, {"sample_id": sid, **row})
                summary["mse_rows"] += len(sample_mse)
                summary["completed"] += 1
            except (ValueError, RuntimeError) as error:
                summary["failed"] += 1
                write_jsonl(ferr, {"sample_id": sid, "error": str(error)})
            if count % a.log_every == 0 or count == len(samples):
                (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
                print(f"{count}/{len(samples)} completed={summary['completed']} failed={summary['failed']} mse={summary['mse_rows']}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=PROJECT/"dataset/EmpatheticDialogues_prepared/valid/emp_valid.json")
    p.add_argument("--model", type=Path, default=WORKSPACE/"llms/Qwen3-4B")
    p.add_argument("--adapter", type=Path, default=PACKAGE/"model/checkpoint/checkpoint-epoch-02")
    p.add_argument("--output", type=Path, default=PROJECT/"results/two_turn_noise_mse_20261129")
    p.add_argument("--eta", type=float, default=34000)
    p.add_argument("--clip-norm", type=float, default=0.974)
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--limit", type=int, default=3)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--answer-tokens", type=int, default=512)
    p.add_argument("--max-prompt-tokens", type=int, default=3072)
    p.add_argument("--max-replay-tokens", type=int, default=4096)
    p.add_argument("--log-every", type=int, default=1)
    a = p.parse_args()
    if a.eta <= 0 or a.clip_norm <= 0 or a.limit < 1 or a.offset < 0:
        p.error("eta, clip norm and limit must be positive, offset nonnegative")
    run(a)

if __name__ == "__main__":
    main()
