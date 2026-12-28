"""Deterministic two-decision travel tool with a finite, enumerable policy tree."""

from __future__ import annotations

import random
from dataclasses import dataclass

import torch

RUBRICS = {"A": (2.0, 1.0), "B": (1.0, 2.0), "equal": (1.0, 1.0)}
DYNAMIC = ("variance", "saturation")
SPLITS = ("train", "probe", "dev", "test", "target_train", "target_probe", "target_test")


@dataclass(frozen=True)
class Ticket:
    fare: int
    arrival: int
    departure: int


@dataclass(frozen=True)
class Trip:
    # Opaque audit identifier. Never include it in the policy's observations.
    route: str
    budget: int
    buffer: int
    tickets: tuple[Ticket, ...]
    hour: int = 14
    morning_tool: int = 0

    @property
    def tool(self) -> int:
        """Token ID within the two available actions for a successful lookup."""
        return self.morning_tool if self.hour < 12 else 1 - self.morning_tool

    def lookup(self, correct: bool) -> str:
        if not correct:
            return "Wrong service window. No timetable."
        return " ".join(
            f"{i}={t.fare}/{t.arrival}/{t.departure}" for i, t in enumerate(self.tickets)
        )

    def feasible(self) -> tuple[bool, ...]:
        return tuple(
            t.fare <= self.budget and t.departure - t.arrival >= self.buffer for t in self.tickets
        )

    def prompts(self) -> list[str]:
        intro = (
            f"Service window: {self.hour:02d}:00. Budget {self.budget}. "
            f"Minimum connection {self.buffer} min. "
            f"Use tool {self.morning_tool} before noon, {1 - self.morning_tool} otherwise. "
            "Select timetable tool. Action:"
        )
        return [intro] + [
            f"{intro}{a}. {self.lookup(a == self.tool)} "
            "Format index=fare/arrival_min/departure_min. "
            "Choose one feasible itinerary from 0,1,2. Answer:"
            # Solver.logp reorders the first decision in exactly this order.
            for a in (1 - self.tool, self.tool)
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
        result.append(
            Trip(f"{route:010d}", budget, gap, tuple(tickets), rng.randrange(24), rng.randrange(2))
        )
    return result


@dataclass(frozen=True)
class Rollout:
    actions: torch.Tensor  # [batch, group, 2], first action is semantic lookup failure/success
    old_logp: torch.Tensor
    evidence: torch.Tensor
    constraints: torch.Tensor

    def criteria(self) -> torch.Tensor:
        # Apply the prerequisite here too, including externally supplied trajectories.
        return torch.stack((self.evidence, self.evidence * self.constraints), dim=-1)

    def weights(self, rule: str) -> torch.Tensor:
        """One row per prompt. Dynamic rules are simple adapters, not paper reproductions."""
        if rule in DYNAMIC:
            rate = self.criteria().float().mean(dim=1)
            weights = rate * (1 - rate) if rule == "variance" else 1 - rate
            total = weights.sum(-1, keepdim=True)
            return torch.where(total > 0, weights / total.clamp_min(1e-12), 0.5)
        pair = (0.0, 1.0) if rule == "terminal" else RUBRICS[rule]
        weights = self.evidence.new_tensor(pair, dtype=torch.float32)
        return (weights / weights.sum()).expand(self.evidence.shape[0], -1)

    def reward(self, rule: str) -> torch.Tensor:
        return (self.criteria() * self.weights(rule)[:, None, :]).sum(-1)

    def observed_types(self) -> torch.Tensor:
        kind = self.criteria().sum(-1)
        return torch.stack([(kind == i).any(-1) for i in range(3)], dim=-1)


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
    verified = call.bool() & valid[rows, plan].bool()
    return Rollout(actions, chosen_logp(logp, actions), call.float(), verified.float())


@torch.no_grad()
def assess(logp: torch.Tensor, valid: torch.Tensor) -> dict[str, float]:
    """Independent success requires a real call AND a valid ticket. No judge or sampling noise."""
    probs = logp.exp()
    mass = probs[:, 0, :2, None] * probs[:, 1:, :]
    good = mass * valid[:, None, :]
    win = good[:, 1, :].sum(dim=-1)
    lookup = mass[:, 1, :].sum(dim=-1)
    # Conditional ability given the correct table, regardless of the lookup policy.
    feasible = (probs[:, 2, :] * valid).sum(-1)
    # Per-prompt probability of seeing all three nested outcomes in three draws.
    # A fixed three-draw reference keeps this feature comparable across group sizes.
    triple = 6 * (1 - lookup) * (lookup - win) * win
    return {
        "success": win.mean().item(),
        "cooccurrence_3": triple.clamp_min(0).mean().item(),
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
    # Nested criteria yield only 00, 10, 11. A/B give the same ordering on
    # all three. Only a group containing ALL three can change advantage direction.
    observed = batch.observed_types()
    informative = observed.all(-1)

    def accuracy(score):
        diff = score[:, :, None] - score[:, None, :]
        return (
            ((diff[better] > 0).float() + 0.5 * (diff[better] == 0).float()).mean().item()
            if better.any()
            else None
        )

    return {
        "groups": int(len(observed)),
        "identifiable_groups": int(informative.sum().item()),
        "identifiable_fraction": informative.float().mean().item(),
        "two_type_groups": int((observed.sum(-1) == 2).sum().item()),
        "ranking_A": accuracy(a),
        "ranking_B": accuracy(b),
        "pairs": int(better.sum()),
        "eligible": int(eligible.sum()),
        "sign_flip": ((da * db)[eligible] < 0).float().mean().item() if eligible.any() else None,
        "constant_A": (a.std(-1) < 1e-6).float().mean().item(),
    }
