"""One process per visible GPU. Launch paired-size experiments without sharding a model."""

import argparse
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from download_gpt import ASSETS, verify

METHODS = (
    "history",
    "current",
    "shuffle",
    "equal",
    "equal_budget",
    "terminal",
    "variance",
    "saturation",
    "greedy",
    "random",
    "A",
    "B",
    "replay",
)
PROFILES = {
    "smoke": [
        "--rounds",
        "2",
        "--windows",
        "1",
        "2",
        "--every",
        "1",
        "--repeats",
        "1",
        "--batch",
        "2",
        "--eval-size",
        "8",
        "--group",
        "8",
    ],
    "pilot": [
        "--rounds",
        "8",
        "--windows",
        "1",
        "8",
        "--every",
        "2",
        "--repeats",
        "2",
        "--batch",
        "4",
        "--eval-size",
        "32",
        "--group",
        "8",
        "--matched",
    ],
    "horizon": [
        "--rounds",
        "8",
        "--windows",
        "1",
        "8",
        "32",
        "--every",
        "2",
        "--repeats",
        "3",
        "--batch",
        "8",
        "--eval-size",
        "64",
        "--group",
        "8",
        "--matched",
    ],
}


def commands(args):
    if len(set(args.gpus)) != len(args.gpus):
        raise ValueError("GPU ids must be unique")
    if args.source and len(args.methods) != 1:
        raise ValueError("provide exactly one method for a source run")
    profile = PROFILES[args.profile].copy()
    for flag, value in [("--rounds", args.rounds), ("--every", args.every)]:
        if value is not None:
            if value < 1:
                raise ValueError(f"{flag} must be positive")
            profile[profile.index(flag) + 1] = str(value)
    seen = set()
    for seed in args.seeds:
        for method in args.methods:
            if method in {"greedy", "equal_budget"} and args.target:
                raise ValueError(f"{method} is for online fork experiments")
            need_prior = method == "replay" or (
                (args.target or args.source is not None)
                and method in ("history", "current", "shuffle")
            )
            if need_prior != bool(args.source):
                raise ValueError("only replay or a frozen selector needs --source")
            for size in args.sizes:
                path = args.out / f"{size}-{method}-s{seed}"
                if path in seen or path.exists():
                    raise FileExistsError(path)
                seen.add(path)
                cmd = [
                    sys.executable,
                    "-m",
                    "rubric_gpt.run_gpt",
                    "--model",
                    str(args.assets / size),
                    "--device",
                    "cuda",
                    "--microbatch",
                    str(args.microbatch),
                    "--lr",
                    str(args.lr),
                    "--epochs",
                    str(args.epochs),
                    "--kl-coef",
                    str(args.kl_coef),
                    "--min-labels",
                    str(args.min_labels),
                    "--data-seed",
                    str(args.data_seed),
                    "--snapshot-every",
                    str(args.snapshot_every),
                    "--out",
                    str(path),
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    *profile,
                ]
                if args.target:
                    cmd.append("--target")
                if args.source:
                    cmd.extend(["--source", str(args.source)])
                yield path, cmd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=Path("artifacts"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sizes", nargs="+", choices=["4b", "8b"], default=["4b"])
    p.add_argument("--profile", choices=PROFILES, default="smoke")
    p.add_argument("--rounds", type=int, help="override the profile decision count")
    p.add_argument("--every", type=int, help="override the profile trial interval")
    p.add_argument("--gpus", nargs="+", default=["0"], help="IDs from CUDA_VISIBLE_DEVICES if set")
    p.add_argument("--seeds", nargs="+", type=int, default=[7])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=["history"])
    p.add_argument("--target", action="store_true", help="use shifted tasks")
    p.add_argument("--source", type=Path, help="freeze a selector or replay a schedule")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--min-labels", type=int, default=4)
    p.add_argument("--data-seed", type=int, default=101)
    p.add_argument("--snapshot-every", type=int, default=0)
    p.add_argument("--microbatch", type=int, default=6)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    jobs = list(commands(args))
    if not args.dry_run:
        for size in args.sizes:
            verify(size, args.assets / size, ASSETS[size])
        if os.environ.get("CUDA_VISIBLE_DEVICES"):
            visible = set(os.environ["CUDA_VISIBLE_DEVICES"].split(","))
            if not set(args.gpus) <= visible:
                p.error("select allocated IDs from CUDA_VISIBLE_DEVICES")
        args.out.mkdir(parents=True, exist_ok=True)

    def worker(worker_id):
        gpu = args.gpus[worker_id]
        for run, cmd in jobs[worker_id :: len(args.gpus)]:
            print("GPU", gpu, shlex.join(cmd), flush=True)
            if args.dry_run:
                continue
            env = {
                **os.environ,
                "CUDA_VISIBLE_DEVICES": gpu,
                "HF_HUB_OFFLINE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "PYTHONUNBUFFERED": "1",
            }
            log_path = run.with_suffix(".log")
            with log_path.open("x", encoding="utf8") as output:
                proc = subprocess.run(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
            if proc.returncode:
                raise RuntimeError(f"worker failed, see {log_path}")
            print("completed", run, flush=True)

    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        list(pool.map(worker, range(len(args.gpus))))


if __name__ == "__main__":
    main()
