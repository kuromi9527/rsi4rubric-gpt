"""Deterministic two-decision travel tool with a finite, enumerable policy tree."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

RUBRICS = {"A": (2.0, 1.0), "B": (1.0, 2.0), "equal": (1.0, 1.0)}
SPLITS = ("train", "probe", "dev", "test", "target_train", "target_probe", "target_test")


@dataclass(frozen=True)
class Ticket:
    fare: int
    arrival: int
    departure: int


@dataclass(frozen=True)
class Trip:
    route: str
    budget: int
    buffer: int
    tickets: tuple[Ticket, ...]

    def lookup(self, called: bool) -> str:
        if not called:
            return "No observation."
        return " ".join(
            f"{i}={t.fare}/{t.arrival}/{t.departure}" for i, t in enumerate(self.tickets)
        )

    def feasible(self) -> tuple[bool, ...]:
        return tuple(
            t.fare <= self.budget and t.departure - t.arrival >= self.buffer for t in self.tickets
        )

    def prompts(self) -> list[str]:
        intro = (
            f"Route {self.route}. Budget {self.budget}. Minimum connection {self.buffer} min. "
            "Choose 0 to guess or 1 to call timetable. Action:"
        )
        return [intro] + [
            f"{intro}{a}. {self.lookup(bool(a))} Format index=fare/arrival_min/departure_min. "
            "Choose one feasible itinerary from 0,1,2. Answer:"
            for a in (0, 1)
        ]


def make_trips(split: str, size: int, data_seed: int = 101) -> list[Trip]:
    """Partition route IDs before sampling. Every snapshot has exactly one valid option."""
    if split not in SPLITS or size < 1:
        raise ValueError("invalid split or size")
    rng = random.Random(f"{data_seed}/{split}")
    target = split.startswith("target")
    result = []
    for i in range(size):
        budget = rng.randrange(50, 91) + 60 * target
        gap = rng.choice((25, 35, 45) if target else (10, 15, 20))
        arrival = rng.randrange(480, 960)
        tickets = []
        for kind in ("ok", "late", "over"):
            fare = budget + rng.randint(1, 20) * (1 if kind == "over" else -1)
            start = arrival + rng.randint(-30, 30)
            wait = gap + rng.randint(1, 9) * (-1 if kind == "late" else 1)
            tickets.append(Ticket(fare, start, start + wait))
        rng.shuffle(tickets)
        # A bijection hides the split ID and keeps route sets disjoint.
        route = (i * len(SPLITS) + SPLITS.index(split)) * 987731 % 2147483647
        result.append(Trip(f"{route:010d}", budget, gap, tuple(tickets)))
    return result


@dataclass(frozen=True)
class Rollout:
    actions: torch.Tensor  # batch, group, 2
    old_logp: torch.Tensor
    evidence: torch.Tensor
    constraints: torch.Tensor

    def reward(self, rule: str) -> torch.Tensor:
        if rule == "terminal":
            return self.evidence * self.constraints
        a, b = RUBRICS[rule]
        return (a * self.evidence + b * self.constraints) / (a + b)


def chosen_logp(logp: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """Gather both decisions from the exact same observation tree used for sampling."""
    rows = torch.arange(logp.shape[0], device=logp.device)[:, None]
    call, plan = actions.unbind(-1)
    return torch.stack((logp[rows, 0, call], logp[rows, 1 + call, plan]), dim=-1)


@torch.no_grad()
def sample(logp: torch.Tensor, valid: torch.Tensor, group: int, seed: int) -> Rollout:
    # Common random numbers couple A/B draws without replaying a stale policy.
    gen = torch.Generator(device=logp.device).manual_seed(seed)
    probs = logp.exp()
    n = probs.shape[0]
    draws = torch.rand((n, group, 2), generator=gen, device=logp.device)
    call = (draws[:, :, 0] >= probs[:, 0, 0, None]).long()
    rows = torch.arange(n, device=logp.device)[:, None]
    cdf = probs[rows, call + 1].cumsum(-1)
    plan = (draws[:, :, 1, None] >= cdf[:, :, :-1]).sum(-1)
    actions = torch.stack((call, plan), dim=-1)
    return Rollout(actions, chosen_logp(logp, actions), call.float(), valid[rows, plan].float())


@torch.no_grad()
def assess(logp: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """Independent success requires a real call AND a valid ticket. No judge or sampling noise."""
    probs = logp.exp()
    mass = probs[:, 0, :2, None] * probs[:, 1:, :]
    good = mass * valid[:, None, :]
    win = good[:, 1, :].sum(dim=-1)
    lookup = mass[:, 1, :].sum(dim=-1)
    feasible = good.sum(dim=(1, 2))
    return {
        "success": win.mean().item(),
        "lookup": lookup.mean().item(),
        "feasible": feasible.mean().item(),
        "lucky_guess": good[:, 0, :].sum(-1).mean().item(),
        "bad_transfer_or_budget": (lookup - win).mean().item(),
    }


def diagnostics(batch: Rollout) -> dict:
    a, b = batch.reward("A"), batch.reward("B")
    da, db = (x - x.mean(-1, keepdim=True) for x in (a, b))
    eligible = (da.abs() > 1e-6) & (db.abs() > 1e-6)
    # Compare only pairs with distinct, externally checked success.
    outcome = batch.reward("terminal")
    better = outcome[:, :, None] > outcome[:, None, :]

    def accuracy(score):
        diff = score[:, :, None] - score[:, None, :]
        return (
            ((diff[better] > 0).float() + 0.5 * (diff[better] == 0).float()).mean().item()
            if better.any()
            else None
        )

    return {
        "ranking_A": accuracy(a),
        "ranking_B": accuracy(b),
        "pairs": int(better.sum()),
        "eligible": int(eligible.sum()),
        "sign_flip": ((da * db)[eligible] < 0).float().mean().item() if eligible.any() else None,
        "constant_A": (a.std(-1) < 1e-6).float().mean().item(),
    }
