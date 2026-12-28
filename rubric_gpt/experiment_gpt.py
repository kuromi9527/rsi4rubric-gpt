"""Paired short-horizon forks with rollback. The mainline never loads a winning child."""

from __future__ import annotations

import random
from dataclasses import dataclass
from statistics import fmean

import torch

from .controller_gpt import Change, Selector, features
from .solver_gpt import Inputs, Solver
from .travel_gpt import diagnostics, sample

LEARNED = ("history", "current", "shuffle")
METHODS = (
    *LEARNED,
    "greedy",
    "A",
    "B",
    "equal",
    "terminal",
    "random",
    "variance",
    "saturation",
    "replay",
)


@dataclass(frozen=True)
class Design:
    group: int = 8
    windows: tuple[int, ...] = (1, 4)
    repeats: int = 2
    margin: float = 0.00001
    matched: bool = False

    def __post_init__(self):
        if self.group < 2 or self.repeats < 1 or not 0 <= self.margin <= 1:
            raise ValueError("need group >= 2, repeats >= 1 and margin in [0,1]")
        if (
            not self.windows
            or min(self.windows) < 1
            or tuple(sorted(set(self.windows))) != self.windows
        ):
            raise ValueError("windows must be positive and strictly increasing")


def decide(diffs: list[float], aa: list[float], margin: float):
    """Conservative pilot heuristic. Not a confidence interval or a significance test."""
    threshold = max([margin, *map(abs, aa)])
    if min(diffs) > threshold:
        return "A", threshold
    if max(diffs) < -threshold:
        return "B", threshold
    return None, threshold


@torch.no_grad()
def rollout(solver, x, group, seed):
    return sample(solver.logp(x), x.valid, group, seed)


def segment(
    solver: Solver,
    batches: list[Inputs],
    rule: str,
    cfg: Design,
    seed: int,
    *,
    first=None,
    dev: Inputs | None = None,
    match: list[float] | None = None,
):
    updates = []
    evaluations = {}
    for h, x in enumerate(batches, 1):
        # Only the FIRST rollout can be shared after starting from the same checkpoint.
        batch = (
            first if h == 1 and first is not None else rollout(solver, x, cfg.group, seed + h - 1)
        )
        updates.append(solver.update(x, batch, rule, match[h - 1] if match is not None else None))
        if dev is not None and h in cfg.windows:
            evaluations[h] = solver.evaluate(dev)["success"]
    return {"updates": updates, "scores": evaluations}


def compare(solver: Solver, batches: list[Inputs], dev: Inputs, cfg: Design, seed: int):
    if len(batches) != cfg.windows[-1]:
        raise ValueError("supply one training batch per on-policy step")
    root = solver.snapshot()
    initial = solver.evaluate(dev)["success"]
    rows = []
    try:
        for rep in range(cfg.repeats):
            stream = seed + rep * 2 * (len(batches) + 1)
            solver.restore(root)
            shared = rollout(solver, batches[0], cfg.group, stream)
            row = {"seed": stream, "diagnostics": diagnostics(shared)}
            for r in ("A", "B", "AA"):
                solver.restore(root)
                # AA is the independent A replica under the same task order.
                same = r != "AA"
                row[r] = segment(
                    solver,
                    batches,
                    r if same else "A",
                    cfg,
                    stream if same else stream + len(batches) + 1,
                    first=shared if same else None,
                    dev=dev,
                )
            if cfg.matched:
                # Re-run both trajectories, matching each step to the smaller raw update.
                norms = [
                    min(a["raw_update_norm"], b["raw_update_norm"])
                    for a, b in zip(row["A"]["updates"], row["B"]["updates"])
                ]
                for r in ("A", "B", "AA"):
                    solver.restore(root)
                    same = r != "AA"
                    row[r + "_matched"] = segment(
                        solver,
                        batches,
                        r if same else "A",
                        cfg,
                        stream if same else stream + len(batches) + 1,
                        first=shared if same else None,
                        dev=dev,
                        match=norms,
                    )
            rows.append(row)
    finally:
        solver.restore(root)

    def summarize(h, suffix):
        def gains(r):
            return [row[r + suffix]["scores"][h] - initial for row in rows]

        a, b, aa = map(gains, ("A", "B", "AA"))
        diffs = [x - y for x, y in zip(a, b)]
        noise = [x - y for x, y in zip(a, aa)]
        label, threshold = decide(diffs, noise, cfg.margin)
        return {
            "gain_A": fmean(a),
            "gain_B": fmean(b),
            "difference": fmean(diffs),
            "paired_differences": diffs,
            "noise_AA": noise,
            "threshold": threshold,
            "winner": label,
        }

    raw = {h: summarize(h, "") for h in cfg.windows}
    result = {"before": initial, "raw": raw, "repetitions": rows}
    if cfg.matched:
        result["matched"] = {h: summarize(h, "_matched") for h in cfg.windows}
    label = raw[cfg.windows[-1]]["winner"]
    if cfg.matched and result["matched"][cfg.windows[-1]]["winner"] != label:
        label = None
    result["label"] = label
    return result


def baseline(method, now, previous, seed, schedule, round_id):
    if method == "random":
        return random.Random(seed).choice(("A", "B"))
    if method == "replay":
        return schedule[round_id]
    if method in ("variance", "saturation"):

        def priority(p):
            return p * (1 - p) if method == "variance" else 1 - p

        a, b = priority(now["lookup"]), priority(now["feasible"])
        return previous if a == b else ("A" if a > b else "B")
    return method


def run_round(
    solver: Solver,
    selector: Selector,
    history: list[Change],
    method: str,
    batches: list[Inputs],
    probe: Inputs,
    dev: Inputs | None,
    cfg: Design,
    seed: int,
    schedule: bool = False,
    replay: tuple = (),
):
    if method not in METHODS:
        raise ValueError("unknown selector")
    now = solver.evaluate(probe)
    state = features(now, history)
    previous = history[-1].rule if history else "A"
    event = {"round": len(history), "state": state, "before": now, "dev_trial": None}
    loss = None
    if schedule and method in (*LEARNED, "greedy"):
        if dev is None or selector.frozen:
            raise ValueError("trials require a development set and an unfrozen controller")
        trial = compare(solver, batches, dev, cfg, seed)
        event["dev_trial"] = trial
        if method in LEARNED and trial["label"] is not None:
            loss = selector.learn(state, trial["label"])
    if method in LEARNED:
        choice, event["prob_A"] = selector.choose(state, previous)
    elif method == "greedy":
        choice = (event["dev_trial"] or {}).get("label") or previous
    else:
        choice = baseline(method, now, previous, seed, replay, len(history))
    # Fresh mainline draws. No dev outcomes are part of the selector input.
    main = segment(solver, batches, choice, cfg, seed + 2 * cfg.repeats * (len(batches) + 1))
    after = solver.evaluate(probe)
    history.append(Change(choice, now, after))
    event.update(rule=choice, dpo_loss=loss, after=after, updates=main["updates"])
    return event
