"""Qwen3 / tool-use rubric RSI. Collect first, update per block, evaluate blind."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import torch

from .experiment_gpt import decide
from .grpo_gpt import compute_grpo_outcome_advantage
from .policy_gpt import EDITOR, SOLVER, DualPolicy
from .revision_gpt import KEEP, Preference, Rubric, editor_prompt, summary
from .tools_gpt import load_tasks


def evaluate(model, tasks, cfg):
    return model.rollout(tasks, 1, cfg.seed, turns=cfg.turns, limit=cfg.tokens, sample=False)


def sample(model, tasks, cfg, seed):
    return model.rollout(tasks, cfg.group, seed, turns=cfg.turns, limit=cfg.tokens, sample=True)


def segment(model, batches, rubric, cfg, seed, *, shared=None):
    rows = []
    for step, tasks in enumerate(batches):
        episodes = (
            shared if shared is not None and step == 0 else sample(model, tasks, cfg, seed + step)
        )
        rows.append(
            model.update_solver(
                episodes,
                rubric,
                cfg.group,
                epochs=cfg.epochs,
                kl_coef=cfg.kl_coef,
                terminal=cfg.mode == "terminal",
            )
        )
    return rows


def contrasting_groups(episodes, candidate, keep, group):
    """Count first-batch directions that differ beyond positive affine rescaling."""
    directions = []
    for rubric in (candidate, keep):
        rewards = torch.tensor(
            [rubric.reward(e.scores) for e in episodes], dtype=torch.float64
        ).view(-1, 1)
        direction, _ = compute_grpo_outcome_advantage(
            rewards,
            torch.ones_like(rewards),
            [i // group for i in range(len(episodes))],
            epsilon=0.0,
        )
        directions.append(direction.view(-1, group))
    return int(((directions[0] - directions[1]).abs().amax(dim=1) > 1e-7).sum())


def trial(model, batches, dev, candidate, keep, cfg, seed):
    """The same parent, optimizer, first rollout and task order. No winner inheritance."""
    root = model.snapshot(SOLVER)
    records = []
    try:
        for i in range(cfg.repeats):
            stream = seed + 2 * i * len(batches)
            model.restore(SOLVER, root)
            shared = sample(model, batches[0], cfg, stream)
            outcomes, diagnostics = {}, {}
            for role, rubric in (("edit", candidate), ("keep", keep), ("AA", keep)):
                model.restore(SOLVER, root)
                rows = segment(
                    model,
                    batches,
                    rubric,
                    cfg,
                    stream + (role == "AA") * len(batches),
                    shared=None if role == "AA" else shared,
                )
                diagnostics[role] = sum(row["active_groups"] for row in rows)
                outcomes[role] = [ep.scores["success"] for ep in evaluate(model, dev, cfg)]
            paired = list(zip(outcomes["edit"], outcomes["keep"], strict=True))
            records.append(
                {
                    "edit": fmean(outcomes["edit"]),
                    "keep": fmean(outcomes["keep"]),
                    "wins": fmean(a > b for a, b in paired),
                    "losses": fmean(a < b for a, b in paired),
                    "delta": fmean(a - b for a, b in paired),
                    "noise": fmean(outcomes["AA"]) - fmean(outcomes["keep"]),
                    "active_groups": diagnostics,
                    "contrasting_first_groups": contrasting_groups(
                        shared, candidate, keep, cfg.group
                    ),
                }
            )
    finally:
        model.restore(SOLVER, root)
    label, threshold = decide(
        [r["delta"] for r in records], [r["noise"] for r in records], cfg.margin
    )
    if len(batches) == 1 and any(not r["contrasting_first_groups"] for r in records):
        # Do not learn from tiny epsilon/roundoff effects alone. Further on-policy
        # samples in longer trials may still create contrast after the first step.
        label = None
    return {
        "repeats": records,
        "threshold": threshold,
        "winner": {"A": "edit", "B": "keep", None: None}[label],
    }


def collect(model, batches, dev, rubric, options, name, prompt, pairs, cfg, seed):
    outcome = trial(model, batches, dev, options[name], rubric, cfg, seed)
    if outcome["winner"] is not None:
        order = (name, KEEP) if outcome["winner"] == "edit" else (KEEP, name)
        pairs.append(Preference(prompt, *order))
    return {"nomination": name, **outcome}


def nominate_trial(name, options, seed):
    """Exploration affects the feedback we collect, never the committed mainline action."""
    rng = random.Random(seed)
    if rng.random() < 0.25:
        return rng.choice([k for k in options if k != KEEP])
    return name


def advance(editor, pairs, control, out, gen, cfg):
    """Train both successors from the SAME editor and optimizer. Keep only live in memory."""
    report = {"generation": gen, "pairs": len(pairs)}
    if cfg.control and gen > 0:
        report["control_pairs"] = len(control)
        n = min(len(pairs), len(control))
        if n >= cfg.min_pairs:
            # The same number of labels for both successors, even if one learner
            # proposed many more informative edits. Report raw yields separately.
            pairs = random.Random(cfg.seed + gen).sample(pairs, n)
            control = random.Random(cfg.seed + gen).sample(control, n)
            parent = editor.snapshot(EDITOR)
            try:
                report["control"] = editor.fit_editor(control)
                editor.save_editor(out / f"G{gen + 1}-{cfg.control}", gen + 1)
            finally:
                editor.restore(EDITOR, parent)
        else:
            report["control_skipped"] = "insufficient paired feedback"
    if len(pairs) >= cfg.min_pairs:
        report["update"] = editor.fit_editor(pairs)
        gen += 1
        editor.save_editor(out / f"G{gen}", gen)
    return gen, report


def split_data(cfg, trainable):
    prefix = "target_" if cfg.target else ""
    n = cfg.rounds * cfg.horizon * cfg.batch
    sizes = {"train": n, "probe": cfg.probe, "test": cfg.test}
    if trainable:
        sizes["dev"] = cfg.dev
    data = {
        split: load_tasks(cfg.source, prefix + split, count, cfg.data_seed)
        for split, count in sizes.items()
    }
    seen, prompts = set(), set()
    for split, tasks in data.items():
        if len(tasks) != sizes[split]:
            raise ValueError(f"insufficient {split} cases")
        for task in tasks:
            if task.id in seen or task.prompt in prompts:
                raise ValueError(f"duplicate task or prompt at {split}/{task.id}")
            seen.add(task.id)
            prompts.add(task.prompt)
    return data


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n", encoding="utf8")


def log(stream, **entry):
    print(json.dumps(entry, allow_nan=False, ensure_ascii=False), file=stream, flush=True)


def run(cfg):
    if cfg.audit_editors:
        from .audit_gpt import audit

        return audit(cfg)
    start = time.monotonic()
    learned = cfg.mode in ("history", "current", "shuffle")
    trainable = learned and cfg.frozen_editor is None
    if cfg.budget_from:
        other = json.loads((cfg.budget_from / "config.json").read_text(encoding="utf8"))
        budget = json.loads((cfg.budget_from / "summary.json").read_text(encoding="utf8"))
        for key in (
            "model",
            "seed",
            "data_seed",
            "source",
            "target",
            "batch",
            "group",
            "turns",
            "tokens",
            "epochs",
            "horizon",
            "lr",
            "kl_coef",
        ):
            if other[key] != getattr(cfg, key):
                raise ValueError("incompatible budget setting: " + key)
        cfg.rounds = other["rounds"] + 3 * other["repeats"] * budget["trials"]
    data = split_data(cfg, trainable)
    out = cfg.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", vars(cfg))
    write_json(out / "splits.json", {k: [t.id for t in v] for k, v in data.items()})
    if cfg.device == "cpu":
        torch.set_num_threads(1)
    else:
        torch.cuda.reset_peak_memory_stats()
    model = DualPolicy(cfg.model, cfg.device, cfg.seed, cfg.lr, cfg.editor_lr)
    editor = model
    gen = 0
    if cfg.frozen_editor is not None:
        meta = json.loads((cfg.frozen_editor / "editor.json").read_text(encoding="utf8"))
        editor_model = cfg.editor_model or meta["model"]
        if editor_model != cfg.model or (editor_model == "tiny" and cfg.seed != meta["seed"]):
            editor = DualPolicy(editor_model, cfg.device, meta["seed"])
        gen = editor.load_editor(cfg.frozen_editor)
        if gen < 1 and not cfg.allow_initial:
            raise ValueError("untrained editor. Use --allow-initial only for a G0 baseline.")
    if trainable:
        editor.save_editor(out / "G0", 0)
    active, previous = Rubric(), None
    history, pairs, control = [], [], []
    trials = labels = candidates_changed = comparisons = 0
    updates, probe = [], evaluate(model, data["probe"], cfg)
    initial_probe = summary(probe)
    per_segment = cfg.horizon * cfg.batch
    stride = cfg.horizon * (2 * cfg.repeats + 1)
    main_steps = fork_steps = 0
    used_gen = gen
    with (out / "events.jsonl").open("x", encoding="utf8") as stream:
        for i in range(cfg.rounds):
            used_gen = gen
            seed = cfg.seed + stride * (i + 1)
            batches = [
                data["train"][j : j + cfg.batch]
                for j in range(i * per_segment, (i + 1) * per_segment, cfg.batch)
            ]
            options = active.choices(previous, history)
            due = trainable and i % cfg.every == 0
            memory = history
            if cfg.mode == "current":
                memory = []
            elif cfg.mode == "shuffle" and len(history) > 1:
                # Previous observations only. Rotate the mappings, not future feedback.
                memory = [{**h, "effect": history[j - 1]["effect"]} for j, h in enumerate(history)]
            changed_history = sum(
                a["effect"] != b["effect"] for a, b in zip(memory[-3:], history[-3:])
            )
            prompt = editor_prompt(active, options, probe, memory)
            if learned:
                name, adopt, scores = editor.nominate(prompt, options)
            elif cfg.mode == "random":
                name = random.Random(seed).choice(list(options))
                adopt, scores = True, {}
            else:
                name, adopt, scores = KEEP, False, {}
            action = name if adopt else KEEP
            log(
                stream,
                stage="commit",
                round=i,
                generation=gen,
                before=dict(active.items),
                proposal=name,
                action=action,
                scores=scores,
                probe=summary(probe),
                history_rows=min(len(memory), 3),
                changed_history_rows=changed_history,
            )
            # Same feedback permissions for the live and frozen collectors.
            if due:
                live = nominate_trial(name, options, seed)
                proposals = [("live", live, pairs)]
                if cfg.control and gen > 0:
                    if cfg.control == "initial":
                        base, _, _ = editor.nominate(prompt, options, initial=True)
                        other = nominate_trial(base, options, seed)
                    else:
                        other = random.Random(seed).choice([k for k in options if k != KEEP])
                    comparisons += 1
                    candidates_changed += int(options[live] != options[other])
                    proposals.append((cfg.control, other, control))
                for channel, proposal, store in proposals:
                    before = model.cost[SOLVER + "_optimizer_steps"]
                    result = collect(
                        model,
                        batches,
                        data["dev"],
                        active,
                        options,
                        proposal,
                        prompt,
                        store,
                        cfg,
                        seed,
                    )
                    fork_steps += model.cost[SOLVER + "_optimizer_steps"] - before
                    trials += 1
                    labels += int(channel == "live" and result["winner"] is not None)
                    log(stream, stage="trial", round=i, collector=channel, **result)
            before = model.cost[SOLVER + "_optimizer_steps"]
            rows = segment(
                model, batches, options[action], cfg, seed + 2 * cfg.repeats * cfg.horizon
            )
            main_steps += model.cost[SOLVER + "_optimizer_steps"] - before
            next_probe = evaluate(model, data["probe"], cfg)
            current, after = summary(probe), summary(next_probe)
            effect = {k: round(after[k] - v, 5) for k, v in current.items()}
            history.append(
                {
                    "round": i,
                    "rule": dict(active.items),
                    "action": action,
                    "next_rule": dict(options[action].items),
                    "effect": effect,
                }
            )
            if action != KEEP:
                previous, active = active, options[action]
            probe = next_probe
            log(stream, stage="main", round=i, history=history[-1], probe=after, updates=rows)
            if trainable and ((i + 1) % cfg.block == 0 or i + 1 == cfg.rounds):
                for channel, batch in (("live", pairs), ("control", control)):
                    for pref in batch:
                        log(stream, stage="preference", round=i, collector=channel, **asdict(pref))
                gen, result = advance(editor, pairs, control, out, gen, cfg)
                updates.append(result)
                log(stream, stage="generation", round=i, **result)
                pairs.clear()
                control.clear()
    # Held-out scores are never fed back to any proposer or used for checkpoint selection.
    test = summary(evaluate(model, data["test"], cfg))
    model.activate(SOLVER)
    model.net.save_pretrained(
        out / "solver",
        selected_adapters=[SOLVER],
        save_embedding_layers=False,
        safe_serialization=True,
    )
    costs = model.cost if model is editor else model.cost + editor.cost
    report = dict(
        model=cfg.model,
        mode=cfg.mode,
        initial_probe=initial_probe,
        final_probe=summary(probe),
        test=test,
        source=cfg.source,
        frozen=cfg.frozen_editor is not None,
        generation=gen,
        last_deployed_generation=used_gen if learned else None,
        solver_batches=(cfg.rounds + trials * 3 * cfg.repeats) * cfg.horizon,
        feedback_warnings=[
            issue
            for flag, issue in [
                (main_steps == 0, "no informative mainline updates"),
                (trainable and gen == 0, "no editor update"),
                (bool(cfg.control) and not candidates_changed, "no collector contrast"),
                (
                    bool(cfg.control) and not any("control" in b for b in updates),
                    "no paired successors",
                ),
            ]
            if flag
        ],
        trials=trials,
        num_labels=labels,
        blocks=updates,
        main_steps=main_steps,
        fork_steps=fork_steps,
        control_comparisons=comparisons,
        changed_proposals=candidates_changed,
        final_rubric=dict(active.items),
        cost=dict(costs),
        seconds=time.monotonic() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if cfg.device == "cuda" else None,
    )
    write_json(out / "summary.json", report)
    return report


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, help="tiny or path to pinned dense Qwen3 checkpoint")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument(
        "--source",
        default="synthetic",
        help="synthetic, tau2-airline, tau2-retail or travelplanner[:file]",
    )
    p.add_argument(
        "--mode",
        choices=("history", "current", "shuffle", "random", "fixed", "terminal"),
        default="history",
    )
    p.add_argument(
        "--control",
        choices=("initial", "random"),
        help="also train a separate next-generation editor on matched collector states",
    )
    p.add_argument("--frozen-editor", type=Path)
    p.add_argument(
        "--audit-editors",
        type=Path,
        nargs="+",
        help="common-start evaluation of frozen G0/G1/... on a fixed anchor path",
    )
    p.add_argument("--editor-model", help="source backbone path if the frozen editor moved")
    p.add_argument("--allow-initial", action="store_true", help="accept G0 as a frozen control")
    p.add_argument("--target", action="store_true", help="use alternate data only")
    p.add_argument(
        "--budget-from",
        type=Path,
        help="match a source run's main + trial Solver batches with fixed rubric",
    )
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--data-seed", type=int, default=101)
    for opt, value in {
        "rounds": 8,
        "horizon": 1,
        "batch": 1,
        "group": 4,
        "epochs": 1,
        "repeats": 2,
        "every": 1,
        "block": 4,
        "min-pairs": 2,
        "turns": 5,
        "tokens": 128,
        "probe": 4,
        "dev": 12,
        "test": 16,
    }.items():
        p.add_argument("--" + opt, type=int, default=value)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--editor-lr", type=float, default=5e-6)
    p.add_argument("--kl-coef", type=float, default=0.01)
    p.add_argument("--margin", type=float, default=0.0)
    cfg = p.parse_args(argv)
    if cfg.budget_from and cfg.mode != "fixed":
        p.error("--budget-from requires --mode fixed")
    if cfg.control or cfg.frozen_editor:
        if cfg.mode not in ("history", "current", "shuffle"):
            p.error("editor flags require a learned mode")
    if cfg.control and cfg.frozen_editor:
        p.error("a frozen editor cannot collect training preferences")
    if cfg.audit_editors and (
        cfg.control
        or cfg.frozen_editor
        or cfg.mode not in ("history", "current")
        or len(set(cfg.audit_editors)) != len(cfg.audit_editors)
    ):
        p.error("audit requires distinct checkpoints, history/current, and no other editor mode")
    if (cfg.allow_initial or cfg.editor_model) and not (cfg.frozen_editor or cfg.audit_editors):
        p.error("--allow-initial and --editor-model require --frozen-editor")
    if (
        any(
            v < 1 for k, v in vars(cfg).items() if type(v) is int and k not in ("seed", "data_seed")
        )
        or cfg.group < 2
    ):
        p.error("need group >= 2 and positive counts")
    if (
        not 0 <= cfg.margin <= 1
        or not 0 <= cfg.kl_coef < math.inf
        or not all(0 < x < math.inf for x in (cfg.lr, cfg.editor_lr))
    ):
        p.error("invalid margin, KL coefficient or learning rate")
    if cfg.turns < 3:
        p.error("search, quote and final require at least three turns")
    if cfg.mode in ("history", "current", "shuffle") and not (
        cfg.frozen_editor or cfg.audit_editors
    ):
        if cfg.min_pairs > math.ceil(min(cfg.block, cfg.rounds) / cfg.every):
            p.error("min-pairs exceeds trial opportunities per block")
    return cfg


def main():
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    print(json.dumps(run(parse_args()), indent=2))


if __name__ == "__main__":
    main()
