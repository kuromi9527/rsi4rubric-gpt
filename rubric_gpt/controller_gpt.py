"""Contextual binary preference classifier using only pre-decision observations."""

import math
import random
from dataclasses import dataclass

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.nn import functional as F

RULES = ("A", "B")
METRICS = ("lookup", "feasible", "success")
CURRENT = (
    *METRICS,
    "cooccurrence_3",
    "log_round",
    "previous_A",
    "previous_B",
)
FEATURES = (
    *CURRENT,
    "delta_lookup",
    "delta_feasible",
    "delta_success",
    "mean_gain_A",
    "mean_gain_B",
    "tried_A",
    "tried_B",
    "last_trial_gain_A",
    "last_trial_gain_B",
    "has_prior_trial",
)


@dataclass(frozen=True)
class Change:
    rule: str
    before: dict[str, float]
    after: dict[str, float]
    trial_gains: tuple[float, float] | None = None

    def gain(self, key):
        return self.after[key] - self.before[key]


def features(now: dict, history: list[Change]) -> list[float]:
    recent = history[-1] if history else None
    last_trial = next((h.trial_gains for h in reversed(history) if h.trial_gains is not None), None)
    past = {r: [step.gain("success") for step in history if step.rule == r] for r in RULES}
    return [
        *(now[k] for k in METRICS),
        now["cooccurrence_3"],
        math.log1p(len(history)),
        *(float(recent is not None and recent.rule == r) for r in RULES),
        *(recent.gain(k) if recent else 0.0 for k in METRICS),
        *(sum(past[r]) / max(len(past[r]), 1) for r in RULES),
        *(float(bool(past[r])) for r in RULES),
        *(last_trial if last_trial is not None else (0.0, 0.0)),
        float(last_trial is not None),
    ]


class Selector:
    def __init__(self, seed: int, ablation: str = "history", min_labels: int = 4):
        if min_labels < 2 or ablation not in ("history", "current", "shuffle"):
            raise ValueError("need a known ablation and min_labels >= 2")
        self.ablation = ablation
        self.min_labels = min_labels
        self.rng = random.Random(seed)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.model = nn.Sequential(nn.Linear(len(FEATURES), 32), nn.Tanh(), nn.Linear(32, 2))
        # A tie retains the current rule during cold start.
        nn.init.zeros_(self.model[-1].weight)
        nn.init.zeros_(self.model[-1].bias)
        self.optim = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.pairs = []
        self.updates = 0
        self.shuffle_changed_fraction = None
        self.frozen = False

    @property
    def ready(self) -> bool:
        return self.frozen or (
            len(self.pairs) >= self.min_labels and len({y for _, y in self.pairs}) == 2
        )

    def _inputs(self, rows):
        x = torch.tensor(rows, dtype=torch.float32)
        if self.ablation == "current":
            x[:, len(CURRENT) :] = 0.0
        return x

    @torch.no_grad()
    def choose(self, state, previous):
        p = self.model(self._inputs([state])).softmax(-1)[0]
        return (previous if p[0] == p[1] else RULES[int(p.argmax())]), float(p[0])

    def learn(self, state, winner, epochs=6):
        if self.frozen:
            raise RuntimeError("selector is frozen")
        if winner not in RULES or epochs < 1:
            raise ValueError("a non-tied winner and positive epoch count are required")
        self.pairs.append((list(state), RULES.index(winner)))
        if not self.ready:
            return None
        rows, y = zip(*self.pairs)
        x = self._inputs(rows)
        if self.ablation == "shuffle":
            # Sattolo's shuffle makes one random cycle, leaving no row in place.
            # Report how often the *values* changed too: histories can repeat.
            history = x[:, len(CURRENT) :]
            order = list(range(len(rows)))
            for i in range(len(order) - 1, 0, -1):
                j = self.rng.randrange(i)
                order[i], order[j] = order[j], order[i]
            permuted = history[order]
            self.shuffle_changed_fraction = (permuted != history).any(1).float().mean().item()
            history.copy_(permuted)
        targets = torch.tensor(y)
        for _ in range(epochs):
            loss = F.cross_entropy(self.model(x), targets)
            self.optim.zero_grad(set_to_none=True)
            loss.backward()
            self.optim.step()
        self.updates += 1
        return float(loss.detach())

    def save(self, path):
        save_file(self.model.state_dict(), str(path), metadata={"features": ",".join(FEATURES)})

    def freeze_from(self, path):
        self.model.load_state_dict(load_file(str(path)))
        self.model.requires_grad_(False).eval()
        self.frozen = True
