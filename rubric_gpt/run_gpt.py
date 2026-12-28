"""CLI for paired experiments, frozen transfer and fixed-sequence controls."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch

from .controller_gpt import FEATURES, Selector
from .experiment_gpt import LEARNED, METHODS, Design, run_round
from .solver_gpt import Solver
from .travel_gpt import make_trips


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True, help="new run directory")
    p.add_argument("--method", choices=(*METHODS, "equal_budget"), default="history")
    p.add_argument("--model", default="tiny", help="tiny (offline) or Qwen3-4B/8B (HF ID or path)")
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--seed", type=int, default=7, help="solver initialization and rollout streams")
    p.add_argument("--data-seed", type=int, default=101, help="identical tasks across policy seeds")
    p.add_argument("--rounds", type=int, default=4)
    p.add_argument("--windows", type=int, nargs="+", default=[1, 4])
    p.add_argument("--every", type=int, default=2, help="collect fork labels every N rounds")
    p.add_argument("--batch", type=int, default=4, help="prompts per update")
    p.add_argument(
        "--microbatch", type=int, default=12, help="max observation sequences per forward"
    )
    p.add_argument("--group", type=int, default=8)
    p.add_argument("--eval-size", type=int, default=16)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--margin", type=float, default=1e-5)
    p.add_argument(
        "--matched", action="store_true", help="match parameter norms only, not Adam states or KL"
    )
    p.add_argument(
        "--target", action="store_true", help="unseen routes, budgets and transfer buffers"
    )
    p.add_argument("--source", type=Path, help="freeze or replay a source, independent of --target")
    p.add_argument("--min-labels", type=int, default=4)
    p.add_argument("--epochs", type=int, default=1, help="optimizer steps per sampled batch")
    p.add_argument("--kl-coef", type=float, default=0.0, help="exact joint KL to frozen backbone")
    p.add_argument("--snapshot-every", type=int, default=0, help="export weights every K rounds")
    return p


def dump(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, allow_nan=False)


def prior(args, selector):
    if args.method == "replay":
        if args.source is None:
            raise ValueError("replay requires --source")
        summary = json.loads((args.source / "summary.json").read_text(encoding="utf8"))
        schedule = summary["schedule"]
        if len(schedule) < args.rounds or not set(schedule) <= {"A", "B", "equal", "terminal"}:
            raise ValueError("source schedule lacks valid rules for the requested rounds")
        return tuple(schedule)
    if args.method in LEARNED and (args.target or args.source):
        if args.source is None:
            raise ValueError("frozen transfer requires --source")
        summary = json.loads((args.source / "summary.json").read_text(encoding="utf8"))
        if (
            summary["target"]
            or summary["method"] != args.method
            or summary.get("selector_updates", 0) < 1
        ):
            raise ValueError(
                "need a trained source selector of the same type with a fitted preference model"
            )
        if summary["features"] != list(FEATURES):
            raise ValueError("selector feature schema mismatch")
        selector.freeze_from(args.source / "selector.safetensors")
    elif args.source is not None:
        raise ValueError("--source is only for replay or frozen transfer")
    if args.target and args.method == "greedy":
        raise ValueError("greedy needs dev trials and is forbidden during transfer")
    return ()


def budget_rounds(args):
    """Count mainline segments for a fixed policy matching the online fork allocation.

    This controls optimizer calls, not FLOPs, rollout draws, evaluation cost or wall time.
    Frozen transfers have no forks, so the normal equal baseline already matches them.
    """
    if args.method != "equal_budget":
        return args.rounds
    if args.target:
        raise ValueError("equal_budget matches online trials only. Use equal for frozen transfer")
    trials = (args.rounds + args.every - 1) // args.every
    return args.rounds + trials * 3 * args.repeats * (1 + int(args.matched))


def run(args):
    design = Design(args.group, tuple(args.windows), args.repeats, args.margin, args.matched)
    if (
        min(args.every, args.rounds, args.eval_size, args.batch, args.microbatch) < 1
        or args.snapshot_every < 0
        or not 0 < args.lr <= 1
    ):
        raise ValueError("sizes and intervals must be positive and lr in (0,1]")
    if args.seed < 0:
        raise ValueError("use a non-negative seed")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Install a suitable PyTorch build or pass --device cpu."
        )
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    start = perf_counter()
    rounds = budget_rounds(args)
    selector = Selector(
        args.seed, args.method if args.method in LEARNED else "history", min_labels=args.min_labels
    )
    replay = prior(args, selector)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    conf = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    conf["torch_version"] = str(torch.__version__)
    (out / "config.json").write_text(dump(conf), encoding="utf8")
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    solver = Solver(
        args.model,
        args.device,
        args.lr,
        args.seed,
        args.microbatch,
        epochs=args.epochs,
        kl_coef=args.kl_coef,
    )
    prefix = "target_" if args.target else ""

    def data(split, n):
        return make_trips(prefix + split, n, args.data_seed)

    # Each ID occurs in exactly one mainline minibatch. Generating a longer stream
    # preserves its prefix for equal_budget. Tokenize just the current window.
    requested = args.batch * rounds * args.windows[-1]
    train = data("train", max(2000, requested))
    stream = iter(train)
    probe = solver.inputs(data("probe", args.eval_size))
    trial_mode = not selector.frozen and args.method in (*LEARNED, "greedy")
    dev = solver.inputs(data("dev", args.eval_size)) if trial_mode else None
    history = []
    labels = []
    forks = 0
    horizon = args.windows[-1]
    stride = (2 * args.repeats + 2) * (horizon + 1)
    with (out / "events.jsonl").open("w", encoding="utf8") as log:
        for i in range(rounds):
            tasks = [[next(stream) for _ in range(args.batch)] for _ in range(horizon)]
            batches = [solver.inputs(batch) for batch in tasks]
            seed = args.seed * 10000000 + i * stride
            event = run_round(
                solver,
                selector,
                history,
                "equal" if args.method == "equal_budget" else args.method,
                batches,
                probe,
                dev,
                design,
                seed,
                schedule=trial_mode and i % args.every == 0,
                replay=replay,
            )
            event["route_ids"] = [[t.route for t in batch] for batch in tasks]
            event["stream_seed"] = seed
            if event["dev_trial"] is not None:
                label = event["dev_trial"]["label"]
                forks += 3 * args.repeats * (1 + int(args.matched))
                if label:
                    labels.append(label)
            log.write(dump(event) + chr(10))
            log.flush()
            if args.snapshot_every and (i + 1) % args.snapshot_every == 0:
                folder = out / "snapshots" / f"round-{i + 1:05d}"
                solver.save(folder / "solver")
                if args.method in LEARNED:
                    selector.save(folder / "selector.safetensors")
    # The blind split is touched once, after all optimization and decisions.
    test = solver.evaluate(solver.inputs(data("test", args.eval_size)))
    if args.method in LEARNED and not selector.frozen:
        selector.save(out / "selector.safetensors")
    solver.save(out / "solver")
    main_steps = rounds * horizon
    fork_steps = forks * horizon
    # Four A/B trials share one initial draw in matched mode. AA is resampled.
    reused = (forks // 6) * 3 if args.matched else forks // 3
    summary = {
        "method": args.method,
        "model": args.model,
        "solver_trainable_parameters": sum(p.numel() for p in solver.params.values()),
        "solver_dtype": str(next(solver.net.parameters()).dtype),
        "model_revision": (Path(args.model) / ".rubric_revision").read_text().strip()
        if (Path(args.model) / ".rubric_revision").is_file()
        else None,
        "seed": args.seed,
        "target": args.target,
        "features": list(FEATURES),
        "schedule": [h.rule for h in history],
        "num_labels": len(labels),
        "label_counts": {r: labels.count(r) for r in ("A", "B")},
        "selector_updates": selector.updates,
        "rule_switches": sum(a.rule != b.rule for a, b in zip(history, history[1:])),
        "training_pool": len(train),
        "mainline_tasks": requested,
        "norm_control": "parameters_only" if args.matched and forks else None,
        "frozen": selector.frozen,
        "test": test,
        "main_steps": main_steps * args.epochs,
        "fork_steps": fork_steps * args.epochs,
        "optimizer_steps": (main_steps + fork_steps) * args.epochs,
        "trajectory_uses": (main_steps + fork_steps) * args.batch * args.group * args.epochs,
        "sampled_trajectories": (main_steps + fork_steps - reused) * args.batch * args.group,
        "forward_sequence_rows": solver.rows,
        "padded_forward_tokens": solver.tokens,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if args.device == "cuda"
        else None,
        "seconds": perf_counter() - start,
        "design": asdict(design),
    }
    (out / "summary.json").write_text(dump(summary) + chr(10), encoding="utf8")
    print(dump(summary))
    return summary


def main():
    run(parser().parse_args())


if __name__ == "__main__":
    main()
