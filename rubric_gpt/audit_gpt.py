"""Swap frozen rubric editors at common solver states. No validation or model selection."""

from __future__ import annotations

import json
import time
from statistics import fmean

import torch

from .policy_gpt import SOLVER, DualPolicy
from .revision_gpt import KEEP, Rubric, editor_prompt, summary


def audit(cfg):
    from .rsi_gpt import evaluate, log, segment, split_data, write_json

    start = time.monotonic()
    data = split_data(cfg, trainable=False)
    checkpoints = cfg.audit_editors
    meta = [json.loads((p / "editor.json").read_text(encoding="utf8")) for p in checkpoints]
    if len({(m["model"], m["seed"]) for m in meta}) != 1:
        raise ValueError("compare editors from one source backbone and initialization")
    if cfg.device == "cpu":
        torch.set_num_threads(1)
    model = DualPolicy(cfg.model, cfg.device, cfg.seed, cfg.lr, cfg.editor_lr)
    source = cfg.editor_model or meta[0]["model"]
    editor = model
    if source != cfg.model or (source == "tiny" and cfg.seed != meta[0]["seed"]):
        editor = DualPolicy(source, cfg.device, meta[0]["seed"])
    out = cfg.out
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", vars(cfg))
    write_json(out / "splits.json", {k: [t.id for t in v] for k, v in data.items()})
    rubric = Rubric()
    options = rubric.choices()
    history = []
    deltas = {str(p): [] for p in checkpoints}
    probe = evaluate(model, data["probe"], cfg)
    with (out / "events.jsonl").open("x", encoding="utf8") as stream:
        for i in range(cfg.rounds):
            offset = i * cfg.horizon * cfg.batch
            batches = [
                data["train"][j : j + cfg.batch]
                for j in range(offset, offset + cfg.horizon * cfg.batch, cfg.batch)
            ]
            prompt = editor_prompt(rubric, options, probe, history if cfg.mode == "history" else [])
            actions = {}
            for path in checkpoints:
                editor.load_editor(path)
                name, adopt, _ = editor.nominate(prompt, options)
                actions[str(path)] = name if adopt else KEEP
            log(stream, stage="audit_commit", round=i, actions=actions, probe=summary(probe))
            root = model.snapshot(SOLVER)
            seed = cfg.seed + i * cfg.horizon
            outcomes = {}
            try:
                # All proposals are already locked. Reuse identical interventions.
                for action in dict.fromkeys([KEEP, *actions.values()]):
                    model.restore(SOLVER, root)
                    segment(model, batches, options[action], cfg, seed)
                    outcomes[action] = [
                        ep.scores["success"] for ep in evaluate(model, data["test"], cfg)
                    ]
            finally:
                model.restore(SOLVER, root)
            for path, action in actions.items():
                d = [a - b for a, b in zip(outcomes[action], outcomes[KEEP], strict=True)]
                deltas[path].append(fmean(d))
                log(
                    stream,
                    stage="audit_score",
                    round=i,
                    editor=path,
                    action=action,
                    delta=fmean(d),
                    wins=fmean(x > 0 for x in d),
                    losses=fmean(x < 0 for x in d),
                    success=fmean(outcomes[action]),
                    keep=fmean(outcomes[KEEP]),
                )
            if i + 1 < cfg.rounds:
                # The common path always uses KEEP, independent of every audit score.
                segment(model, batches, rubric, cfg, seed)
                after = evaluate(model, data["probe"], cfg)
                a, b = summary(probe), summary(after)
                history.append(
                    {
                        "rule": dict(rubric.items),
                        "action": KEEP,
                        "effect": {k: round(b[k] - v, 5) for k, v in a.items()},
                    }
                )
                probe = after
    report = {
        "anchor_path": "fixed rubric",
        "anchors": cfg.rounds,
        "paired_lift_over_keep": {k: fmean(v) for k, v in deltas.items()},
        "per_anchor": deltas,
        "seconds": time.monotonic() - start,
        "cost": dict(model.cost if editor is model else model.cost + editor.cost),
    }
    write_json(out / "summary.json", report)
    return report
