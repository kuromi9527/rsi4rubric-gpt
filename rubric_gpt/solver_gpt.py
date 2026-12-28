"""Constrained causal LM policy. No extra copy of the frozen backbone per branch."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from itertools import chain
from pathlib import Path

import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

from .grpo_gpt import compute_grpo_outcome_advantage, compute_policy_loss
from .travel_gpt import Rollout, Trip, assess, chosen_logp


@dataclass(frozen=True)
class Inputs:
    ids: torch.Tensor
    mask: torch.Tensor
    valid: torch.Tensor


@dataclass
class Snapshot:
    params: dict[str, torch.Tensor]
    optimizer: dict
    rng: torch.Tensor
    cuda_rng: torch.Tensor | None


class Solver:
    def __init__(self, model: str, device: str, lr: float, seed: int, microbatch: int = 16):
        torch.manual_seed(seed)
        self.device = torch.device(device)
        self.microbatch = microbatch
        self.tokenizer = None
        if model == "tiny":
            # Byte-level random Qwen3.5 with one full-attention layer for offline tests.
            cfg = Qwen3_5TextConfig(
                vocab_size=257,
                head_dim=8,
                layer_types=["full_attention"],
                rope_parameters={
                    "rope_type": "default",
                    "rope_theta": 10000.0,
                    "partial_rotary_factor": 1.0,
                    "mrope_section": [2, 1, 1],
                },
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=1,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=512,
                tie_word_embeddings=False,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
            )
            self.net = Qwen3_5ForCausalLM(cfg)
            choices = [ord(s) + 1 for s in "012"]
        else:
            from peft import LoraConfig, get_peft_model

            self.tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=False)
            choices = [self.tokenizer.encode(s, add_special_tokens=False) for s in "012"]
            if any(len(ids) != 1 for ids in choices) or len(set(chain.from_iterable(choices))) != 3:
                raise ValueError("need three distinct single-token actions 0/1/2")
            choices = list(chain.from_iterable(choices))
            dtype = (
                torch.float32
                if self.device.type == "cpu"
                else (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)
            )
            config = AutoConfig.from_pretrained(model, trust_remote_code=False)
            if config.model_type not in {"qwen3_5", "qwen3_5_text"}:
                raise ValueError("Expected a dense Qwen3.5 checkpoint")
            base = Qwen3_5ForCausalLM.from_pretrained(model, dtype=dtype, use_safetensors=True)
            # Adapt Gated DeltaNet blocks as well as the full-attention layers.
            targets = ["q_proj", "v_proj", "in_proj_qkv", "out_proj"]
            for suffix in targets:
                if not any(name.endswith("." + suffix) for name, _ in base.named_modules()):
                    raise RuntimeError(f"missing projection {suffix} in Qwen3.5 backbone")
            self.net = get_peft_model(
                base,
                LoraConfig(
                    r=8,
                    lora_alpha=16,
                    target_modules=targets,
                    task_type="CAUSAL_LM",
                    lora_dropout=0.0,
                ),
            )
        # eval disables dropout, NOT gradients. This also keeps A/B first actions identical.
        self.net.to(self.device).eval()
        self.params = {n: p for n, p in self.net.named_parameters() if p.requires_grad}
        self.optim = torch.optim.AdamW(self.params.values(), lr=lr, weight_decay=0.0)
        self.choices = torch.tensor(choices, device=self.device)
        self.rows = 0
        self.tokens = 0

    def inputs(self, trips: list[Trip]) -> Inputs:
        prompts = [p for t in trips for p in t.prompts()]
        if self.tokenizer is None:
            seq = [[b + 1 for b in p.encode()] for p in prompts]
        else:
            seq = self.tokenizer(prompts, add_special_tokens=True)["input_ids"]
        ids = pad_sequence([torch.tensor(s) for s in seq], batch_first=True, padding_side="left")
        lens = torch.tensor([len(s) for s in seq])
        mask = torch.arange(ids.shape[1])[None, :] >= ids.shape[1] - lens[:, None]
        valid = torch.tensor([t.feasible() for t in trips], device=self.device)
        return Inputs(ids.to(self.device), mask.long().to(self.device), valid)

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
        scores[:, 0, 2] = -torch.inf
        return torch.log_softmax(scores, -1)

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
        self.optim.zero_grad(set_to_none=True)
        # Subdivide complete prompts, preserving their group normalization.
        chunk = max(1, self.microbatch // 3)
        total = 0.0
        for i in range(0, n, chunk):
            j = min(n, i + chunk)
            part = Inputs(x.ids[3 * i : 3 * j], x.mask[3 * i : 3 * j], x.valid[i:j])
            current = chosen_logp(self.logp(part), batch.actions[i:j])
            loss, *_ = compute_policy_loss(
                batch.old_logp[i:j].reshape(-1, 2),
                current.reshape(-1, 2),
                adv[i * g : j * g],
                mask[i * g : j * g],
                cliprange=0.2,
            )
            weighted = loss * ((j - i) / n)
            weighted.backward()
            total += float(weighted.detach())
        grad = nn.utils.clip_grad_norm_(list(self.params.values()), 1.0, error_if_nonfinite=True)
        old = {k: p.detach().clone() for k, p in self.params.items()}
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
            "gradient_norm": float(grad),
            "raw_update_norm": norm,
            "update_norm": step_norm if step_norm is not None else norm,
        }

    def save(self, folder: Path):
        folder.mkdir(parents=True, exist_ok=True)
        if self.tokenizer is not None:
            self.net.save_pretrained(folder, safe_serialization=True)
        else:
            self.net.config.save_pretrained(folder)
            save_file(
                {k: p.detach().cpu().contiguous() for k, p in self.params.items()},
                str(folder / "model.safetensors"),
            )
