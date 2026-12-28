"""Two Qwen3 LoRAs and a frozen base. Only assistant completions carry policy loss."""

from __future__ import annotations

import json
from collections import Counter
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import GenerationConfig

from .dpo_gpt import preference_loss
from .grpo_gpt import compute_grpo_outcome_advantage, compute_policy_loss
from .revision_gpt import KEEP, Preference, Rubric
from .solver_gpt import Snapshot, load_qwen3

SOLVER = "default"
EDITOR = "editor"


@dataclass(frozen=True)
class Response:
    context: list[int]
    tokens: list[int]


@dataclass(frozen=True)
class Episode:
    responses: list[Response]
    turns: list[str]
    scores: dict[str, float]
    submitted: bool = True


class DualPolicy:
    def __init__(self, model, device, seed, solver_lr=1e-5, editor_lr=5e-6):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.model, self.seed = model, seed
        self.net, self.tokenizer = load_qwen3(model, self.device)
        self.net.add_adapter(EDITOR, deepcopy(self.net.peft_config[SOLVER]))
        self.net.eval()
        self.params, self.optim = {}, {}
        for role, lr in ((SOLVER, solver_lr), (EDITOR, editor_lr)):
            self.activate(role)
            params = {k: p for k, p in self.net.named_parameters() if p.requires_grad}
            if not params or not all(f".{role}." in k for k in params):
                raise RuntimeError("unexpected active LoRA parameters")
            self.params[role] = params
            self.optim[role] = torch.optim.AdamW(params.values(), lr=lr, weight_decay=0.0)
        self.cost = Counter()
        self.eos = 2 if self.tokenizer is None else self.tokenizer.eos_token_id

    def activate(self, role):
        if self.net.active_adapter != role:
            self.net.set_adapter(role)

    def snapshot(self, role):
        return Snapshot(
            {k: p.detach().clone() for k, p in self.params[role].items()},
            deepcopy(self.optim[role].state_dict()),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )

    @torch.no_grad()
    def restore(self, role, state):
        self.activate(role)
        for k, p in self.params[role].items():
            p.copy_(state.params[k])
        self.optim[role].load_state_dict(deepcopy(state.optimizer))
        self.optim[role].zero_grad(set_to_none=True)
        torch.set_rng_state(state.rng)
        if state.cuda_rng is not None:
            torch.cuda.set_rng_state(state.cuda_rng, self.device)

    def save_editor(self, folder: Path, updates: int):
        folder.mkdir(parents=True, exist_ok=False)
        save_file(
            {k: p.detach().cpu().contiguous() for k, p in self.params[EDITOR].items()},
            str(folder / "editor.safetensors"),
        )
        meta = dict(model=self.model, seed=self.seed, updates=updates, version=1)
        (folder / "editor.json").write_text(json.dumps(meta), encoding="utf8")

    @torch.no_grad()
    def load_editor(self, folder: Path):
        meta = json.loads((folder / "editor.json").read_text(encoding="utf8"))
        if meta["version"] != 1 or meta["model"] == "tiny" and self.seed != meta["seed"]:
            raise ValueError("incompatible editor checkpoint or random tiny backbone seed")
        tensors = load_file(str(folder / "editor.safetensors"))
        if tensors.keys() != self.params[EDITOR].keys() or any(
            tensors[k].shape != p.shape for k, p in self.params[EDITOR].items()
        ):
            raise ValueError("load the editor on its original base, not the target solver")
        for k, p in self.params[EDITOR].items():
            p.copy_(tensors[k])
        return meta["updates"]

    def context(self, messages):
        if self.tokenizer is None:
            text = "\n".join(m["role"] + ": " + m["content"] for m in messages)
            return [1] + [b + 3 for b in (text + "\nassistant: ").encode()]
        return list(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=False,
                return_dict=False,
            )
        )

    def completion(self, context, text):
        ids = (
            [b + 3 for b in text.encode()]
            if self.tokenizer is None
            else self.tokenizer.encode(text, add_special_tokens=False)
        )
        return Response(context, ids + [self.eos])

    def logp(self, response):
        ids = response.context + response.tokens
        n = len(response.tokens)
        if not response.context or not n or len(ids) > self.net.config.max_position_embeddings:
            raise ValueError("empty completion or context budget exceeded")
        self.cost["scored_tokens"] += len(ids)
        x = torch.tensor([ids], device=self.device)
        out = self.net(input_ids=x, use_cache=False, logits_to_keep=n + 1)
        return -F.cross_entropy(out.logits[0, :-1].float(), x[0, -n:], reduction="none")

    @torch.no_grad()
    def generate(self, context, limit, sample):
        if len(context) + limit > self.net.config.max_position_embeddings:
            raise ValueError("dialogue exceeds the configured model context")
        x = torch.tensor([context], device=self.device)
        # Unit-temperature, full-softmax sampling matches logp recomputation.
        cfg = GenerationConfig(
            max_new_tokens=limit,
            do_sample=sample,
            top_k=0 if sample else 50,
            top_p=1.0,
            temperature=1.0,
            repetition_penalty=1.0,
            num_beams=1,
            pad_token_id=0 if self.tokenizer is None else self.tokenizer.pad_token_id,
            eos_token_id=self.net.generation_config.eos_token_id or self.eos,
            use_cache=True,
        )
        tokens = self.net.generate(
            input_ids=x,
            attention_mask=torch.ones_like(x),
            generation_config=cfg,
        )[0, len(context) :].tolist()
        self.cost["prompt_tokens"] += len(context)
        self.cost["generated_tokens"] += len(tokens)
        if self.tokenizer is None:
            text = bytes(t - 3 for t in tokens if 3 <= t < 259).decode(errors="replace")
        else:
            text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        return Response(context, tokens), text.strip()

    @torch.no_grad()
    def rollout(self, tasks, group, seed, *, turns, limit, sample):
        self.activate(SOLVER)
        torch.manual_seed(seed)
        episodes = []
        for task in tasks:
            for _ in range(group):
                answers, responses = [], []
                messages = [{"role": "user", "content": task.prompt}]
                for _ in range(turns):
                    out, text = self.generate(self.context(messages), limit, sample)
                    observation, done = task.step(answers, text)
                    answers.append(text)
                    responses.append(out)
                    if done:
                        break
                    self.cost["environment_replies"] += 1
                    messages.extend(
                        [
                            {"role": "assistant", "content": text},
                            {"role": "user", "content": "Tool result: " + observation},
                        ]
                    )
                episodes.append(Episode(responses, answers, task.evaluate(answers), done))
                self.cost["timeouts"] += int(not done)
        self.cost["episodes"] += len(episodes)
        return episodes

    @torch.no_grad()
    def nominate(self, prompt, options, *, initial=False):
        """Constrained sequence ranking, no generated program or hidden labels."""
        self.activate(EDITOR)
        context = self.context([{"role": "user", "content": prompt}])
        with self.net.disable_adapter() if initial else nullcontext():
            scores = {
                name: self.logp(self.completion(context, name)).sum().item() for name in options
            }
        candidates = [k for k in options if k != KEEP]
        best = max(candidates, key=scores.get)
        return best, scores[best] >= scores[KEEP], scores

    def _step(self, role):
        norm = torch.nn.utils.clip_grad_norm_(
            list(self.params[role].values()), 1.0, error_if_nonfinite=True
        )
        self.optim[role].step()
        self.optim[role].zero_grad(set_to_none=True)
        self.cost[role + "_optimizer_steps"] += 1
        return float(norm)

    def fit_editor(self, pairs: list[Preference], *, beta=0.1):
        """One token-sequence DPO update per collection block, frozen base as reference."""
        if not pairs or beta <= 0:
            raise ValueError("need a nonempty preference batch and positive beta")
        self.activate(EDITOR)
        self.optim[EDITOR].zero_grad(set_to_none=True)
        total = 0.0
        for pair in pairs:
            context = self.context([{"role": "user", "content": pair.prompt}])
            outputs = [self.completion(context, text) for text in (pair.chosen, pair.rejected)]
            with torch.no_grad(), self.net.disable_adapter():
                reference = [self.logp(r).sum() for r in outputs]
            policy = [self.logp(r).sum() for r in outputs]
            loss = preference_loss(*policy, *reference, beta=beta)[0] / len(pairs)
            loss.backward()
            total += float(loss.detach())
        return {"loss": total, "gradient": self._step(EDITOR), "pairs": len(pairs)}

    def update_solver(
        self, episodes: list[Episode], rubric: Rubric, group, *, epochs, kl_coef, terminal=False
    ):
        self.activate(SOLVER)
        if not episodes or group < 2 or len(episodes) % group or epochs < 1 or kl_coef < 0:
            raise ValueError("invalid rollout batch")
        rewards = torch.tensor(
            [rubric.reward(ep.scores, terminal) for ep in episodes], device=self.device
        ).view(-1, 1)
        adv, _ = compute_grpo_outcome_advantage(
            rewards.clone(), torch.ones_like(rewards), [i // group for i in range(len(episodes))]
        )
        active = (adv.view(-1, group).abs().amax(1) > 0).sum().item()
        stats = {"reward": float(rewards.mean()), "active_groups": active, "epochs": []}
        # No Adam momentum step for a completely uninformative rollout batch.
        if active == 0:
            return stats
        steps = [(r, adv[i, 0]) for i, ep in enumerate(episodes) for r in ep.responses]
        n = sum(len(r.tokens) for r, _ in steps)
        with torch.no_grad():
            old = [self.logp(r) for r, _ in steps]
            if kl_coef:
                with self.net.disable_adapter():
                    ref = [self.logp(r) for r, _ in steps]
        for _ in range(epochs):
            self.optim[SOLVER].zero_grad(set_to_none=True)
            meters = Counter()
            for i, (r, advantage) in enumerate(steps):
                current = self.logp(r)
                weight = current.numel() / n
                pg, clip, _, _ = compute_policy_loss(
                    old[i],
                    current,
                    advantage.expand_as(current),
                    torch.ones_like(current),
                    cliprange=0.2,
                )
                kl = current.new_zeros(())
                if kl_coef:
                    diff = ref[i] - current
                    kl = (diff.exp() - diff - 1).mean()
                ((pg + kl_coef * kl) * weight).backward()
                for key, value in (("policy", pg), ("kl", kl), ("clip_fraction", clip)):
                    meters[key] += float(value.detach()) * weight
            stats["epochs"].append({**meters, "gradient": self._step(SOLVER)})
        return stats
