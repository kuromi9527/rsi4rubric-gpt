"""Constrained causal LM policy. No extra copy of the frozen backbone per branch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoTokenizer, Qwen3Config, Qwen3ForCausalLM

from .grpo_gpt import compute_grpo_outcome_advantage, compute_policy_loss
from .travel_gpt import Rollout, Trip, assess, chosen_logp


@dataclass(frozen=True)
class Inputs:
    ids: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor
    tool: torch.Tensor | None = None


@dataclass
class Snapshot:
    params: dict[str, torch.Tensor]
    optimizer: dict
    rng: torch.Tensor
    cuda_rng: torch.Tensor | None


def load_qwen3(model: str, device: str | torch.device, *, rank: int = 8):
    """Return a dense Qwen3 with trainable LoRA and its tokenizer (None for byte-level tiny).

    The caller seeds initialization. Tiny reserves 0/1/2 for PAD/BOS/EOS, byte IDs are b+3.
    Dropout is disabled throughout sampling and optimization, gradients remain available.
    """
    from peft import LoraConfig, get_peft_model

    device = torch.device(device)
    if rank < 1:
        raise ValueError("LoRA rank must be positive")
    if model == "tiny":
        tokenizer = None
        base = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=259,
                head_dim=8,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=4096,
                tie_word_embeddings=False,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            )
        )
    else:
        config = AutoConfig.from_pretrained(model, trust_remote_code=False)
        if config.model_type != "qwen3":
            raise ValueError("Expected a dense Qwen3 checkpoint")
        tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        base = Qwen3ForCausalLM.from_pretrained(
            model, config=config, dtype=dtype, use_safetensors=True
        )
    adapter = LoraConfig(
        r=rank,
        lora_alpha=rank * 2,
        target_modules=["q_proj", "v_proj"],
        task_type="CAUSAL_LM",
        lora_dropout=0.0,
    )
    return get_peft_model(base, adapter).to(device).eval(), tokenizer


class Solver:
    def __init__(
        self,
        model: str,
        device: str,
        lr: float,
        seed: int,
        microbatch: int = 16,
        *,
        epochs: int = 1,
        kl_coef: float = 0.0,
    ):
        torch.manual_seed(seed)
        if epochs < 1 or not 0 <= kl_coef < float("inf"):
            raise ValueError("epochs must be positive and kl_coef finite and nonnegative")
        self.epochs = epochs
        self.kl_coef = kl_coef
        self.device = torch.device(device)
        self.microbatch = microbatch
        self.net, self.tokenizer = load_qwen3(model, device)
        if self.tokenizer is None:
            choices = [ord(s) + 3 for s in "012"]
        else:
            choices = [self.tokenizer.encode(s, add_special_tokens=False) for s in "012"]
            if any(len(ids) != 1 for ids in choices) or len(set(chain.from_iterable(choices))) != 3:
                raise ValueError("need three distinct single-token actions 0/1/2")
            choices = list(chain.from_iterable(choices))
        self.params = {n: p for n, p in self.net.named_parameters() if p.requires_grad}
        self.optim = torch.optim.AdamW(self.params.values(), lr=lr, weight_decay=0.0)
        self.choices = torch.tensor(choices, device=self.device)
        self.rows = 0
        self.tokens = 0

    def inputs(self, trips: list[Trip]) -> Inputs:
        prompts = [p for t in trips for p in t.prompts()]
        if self.tokenizer is None:
            seq = [[b + 3 for b in p.encode()] for p in prompts]
        else:
            seq = self.tokenizer(prompts, add_special_tokens=True)["input_ids"]
        ids = pad_sequence([torch.tensor(s) for s in seq], batch_first=True, padding_side="left")
        lens = torch.tensor([len(s) for s in seq])
        mask = torch.arange(ids.shape[1])[None, :] >= ids.shape[1] - lens[:, None]
        valid = torch.tensor([t.feasible() for t in trips], device=self.device)
        tool = torch.tensor([t.tool for t in trips], device=self.device)
        return Inputs(ids.to(self.device), mask.long().to(self.device), valid, tool)

    def _logits(self, ids, mask):
        self.rows += ids.shape[0]
        self.tokens += ids.numel()
        out = self.net(
            input_ids=ids,
            attention_mask=mask,
            position_ids=(mask.cumsum(1) - 1).clamp_min(0),
            use_cache=False,
            logits_to_keep=1,
        )
        return out.logits[:, -1].index_select(-1, self.choices).float()

    def logp(self, x: Inputs):
        # Three observation states per task. Mask the unavailable third tool action.
        logits = torch.cat(
            [
                self._logits(a, b)
                for a, b in zip(x.ids.split(self.microbatch), x.mask.split(self.microbatch))
            ]
        )
        scores = logits.view(-1, 3, 3)
        # The first two *token* IDs vary by trip. The sampler uses semantic
        # action 0=wrong tool, 1=correct tool and their associated observation prompts.
        first = scores[:, 0, :2]
        if x.tool is not None:
            first = first.gather(1, torch.stack((1 - x.tool, x.tool), dim=1))
        first = nn.functional.pad(first, (0, 1), value=-torch.inf)
        return torch.log_softmax(torch.cat((first[:, None], scores[:, 1:]), dim=1), -1)

    @torch.no_grad()
    def evaluate(self, x: Inputs):
        return assess(self.logp(x), x.valid)

    def snapshot(self):
        return Snapshot(
            {n: p.detach().clone() for n, p in self.params.items()},
            deepcopy(self.optim.state_dict()),
            torch.get_rng_state(),
            torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )

    @torch.no_grad()
    def restore(self, state: Snapshot):
        for n, p in self.params.items():
            p.copy_(state.params[n])
        self.optim.load_state_dict(deepcopy(state.optimizer))
        self.optim.zero_grad(set_to_none=True)
        torch.set_rng_state(state.rng)
        if state.cuda_rng is not None:
            torch.cuda.set_rng_state(state.cuda_rng, self.device)

    def update(self, x: Inputs, batch: Rollout, rule: str, step_norm: float | None = None):
        reward = batch.reward(rule)
        n, g = reward.shape
        mask = torch.ones((n * g, 2), device=self.device)
        adv, _ = compute_grpo_outcome_advantage(
            reward.reshape(-1, 1), mask, [i for i in range(n) for _ in range(g)]
        )
        # A new sample is collected per update. Only later epochs can clip
        # against old_logp. Reference KL is exact on the six trajectories.
        old = {k: p.detach().clone() for k, p in self.params.items()}
        chunk = max(1, self.microbatch // 3)
        reference = None
        if self.kl_coef:
            with torch.no_grad(), self.net.disable_adapter():
                reference = self.logp(x)
        total = clipfrac = ref_kl = 0.0
        for _ in range(self.epochs):
            self.optim.zero_grad(set_to_none=True)
            for i in range(0, n, chunk):
                j = min(n, i + chunk)
                part = Inputs(
                    x.ids[3 * i : 3 * j],
                    x.mask[3 * i : 3 * j],
                    x.valid[i:j],
                    x.tool[i:j] if x.tool is not None else None,
                )
                policy = self.logp(part)
                current = chosen_logp(policy, batch.actions[i:j])
                loss, clipped, *_ = compute_policy_loss(
                    batch.old_logp[i:j].reshape(-1, 2),
                    current.reshape(-1, 2),
                    adv[i * g : j * g],
                    mask[i * g : j * g],
                    cliprange=0.2,
                )
                weight = (j - i) / n
                total += float(loss.detach()) * weight / self.epochs
                clipfrac += float(clipped.detach()) * weight / self.epochs
                if reference is not None:
                    kl = trajectory_kl(policy, reference[i:j]).mean()
                    ref_kl += float(kl.detach()) * weight / self.epochs
                    loss = loss + self.kl_coef * kl
                (loss * weight).backward()
            grad = nn.utils.clip_grad_norm_(
                list(self.params.values()), 1.0, error_if_nonfinite=True
            )
            self.optim.step()
        with torch.no_grad():
            norm = (
                sum((p - old[k]).float().square().sum() for k, p in self.params.items())
                .sqrt()
                .item()
            )
            if step_norm is not None:
                # Diagnostic only. Adam moments stay branch-specific.
                if norm == 0 and step_norm > 0:
                    raise ValueError("cannot rescale a zero update to a positive norm")
                for k, p in self.params.items():
                    p.copy_(old[k] + (p - old[k]) * (step_norm / norm if norm else 0.0))
        return {
            "surrogate": total,
            "clip_fraction": clipfrac,
            "reference_kl": ref_kl if reference is not None else None,
            "optimizer_steps": self.epochs,
            "gradient_norm": float(grad),
            "raw_update_norm": norm,
            "update_norm": step_norm if step_norm is not None else norm,
        }

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        if self.tokenizer is not None:
            self.net.save_pretrained(folder, safe_serialization=True)
        else:
            deepcopy(self.net).merge_and_unload().save_pretrained(folder)


def trajectory_kl(policy: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """KL(policy || frozen backbone) over the exact tool-and-ticket joint distribution."""

    def log_joint(lp):
        return lp[:, 0, :2, None] + lp[:, 1:, :]

    p, q = log_joint(policy), log_joint(reference)
    return (p.exp() * (p - q)).sum(dim=(1, 2))
