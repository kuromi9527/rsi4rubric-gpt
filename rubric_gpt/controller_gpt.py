"""A two-action DPO policy. Its features are available before any branch is run."""

import random
from dataclasses import dataclass

import torch
from safetensors.torch import load_file, save_file
from torch import nn

from .dpo_gpt import preference_loss

RULES = ("A", "B")
METRICS = ("lookup", "feasible", "success")
FEATURES = (
    *METRICS,
    "previous_A",
    "previous_B",
    "delta_lookup",
    "delta_feasible",
    "delta_success",
    "mean_gain_A",
    "mean_gain_B",
    "tried_A",
    "tried_B",
)


@dataclass(frozen=True)
class Change:
    rule: str
    before: dict[str, float]
    after: dict[str, float]

    def gain(self, key):
        return self.after[key] - self.before[key]


def features(now: dict, history: list[Change]) -> list[float]:
    recent = history[-1] if history else None
    past = {r: [step.gain("success") for step in history if step.rule == r] for r in RULES}
    return [
        *(now[k] for k in METRICS),
        *(float(recent is not None and recent.rule == r) for r in RULES),
        *(recent.gain(k) if recent else 0.0 for k in METRICS),
        *(sum(past[r]) / max(len(past[r]), 1) for r in RULES),
        *(float(bool(past[r])) for r in RULES),
    ]


class Selector:
    def __init__(self, seed: int, ablation: str = "history", beta: float = 0.2):
        self.ablation = ablation
        self.beta = beta
        self.rng = random.Random(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.Tanh(), nn.Linear(32, 2))
        # The immutable reference is exactly uniform, even for new models.
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.pairs = []
        self.frozen = False

    def _inputs(self, rows):
        x = torch.tensor(rows, dtype=torch.float32)
        if self.ablation == "current":
            x[:, len(METRICS) :] = 0.0
        return x

    @torch.no_grad()
    def choose(self, state, previous):
        p = self.model(self._inputs([state])).softmax(-1)[0]
        return (previous if p[0] == p[1] else RULES[int(p.argmax())]), float(p[0])

    def learn(self, state, winner, epochs=6):
        if self.frozen:
            raise RuntimeError("selector is frozen")
        if winner not in RULES:
            raise ValueError("DPO requires a non-tied winner")
        self.pairs.append((list(state), RULES.index(winner)))
        rows, y = zip(*self.pairs)
        x = self._inputs(rows)
        if self.ablation == "shuffle":
            order = list(range(len(rows)))
            self.rng.shuffle(order)
            x[:, len(METRICS) :] = x[order, len(METRICS) :]
        targets = torch.tensor(y)
        idx = torch.arange(len(targets))
        ref = torch.full((len(targets),), -0.6931471805599453)
        for _ in range(epochs):
            logp = self.model(x).log_softmax(-1)
            loss = preference_loss(
                logp[idx, targets], logp[idx, 1 - targets], ref, ref, beta=self.beta
            )[0].mean()
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            self.optim.step()
        return float(loss.detach())

    def save(self, path):
        save_file(self.model.state_dict(), str(path), metadata={"features": ",".join(FEATURES)})

    def freeze_from(self, path):
        self.model.load_state_dict(load_file(str(path)))
        self.model.requires_grad_(False).eval()
        self.frozen = True
