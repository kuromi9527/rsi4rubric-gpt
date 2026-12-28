"""Fetch explicitly selected, versioned assets without executing third-party scripts."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path

ASSETS = json.loads(Path(__file__).with_name("assets_gpt.json").read_text(encoding="utf8"))
GROUPS = {
    "benchmarks": ["bfcl-v4", "tau2", "simple-evals", "healthbench"],
    "baselines": [
        "cm2",
        "harnessrl",
        "metarubric",
        "rri",
        "derl",
        "llm-also",
        "arise",
        "evorubrics",
        "gdpo",
        "tac",
        "cherrl",
        "prorubric",
    ],
    "training": ["cm2-data", "travelplanner", "travel-data"],
    "upstream": ["dpo", "verl", "trl", "derl"],
}
CHECKS = {
    "bfcl-v4": [
        "berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_multi_turn_base.json",
        "berkeley-function-call-leaderboard/bfcl_eval/data/BFCL_v4_simple_python.json",
    ],
    "tau2": [
        "data/tau2/domains/airline/tasks.json",
        "data/tau2/domains/airline/db.json",
        "data/tau2/domains/retail/tasks.json",
        "data/tau2/domains/retail/db.json",
    ],
    "cm2": ["pipeline/run.sh", "config_env.sh"],
    "simple-evals": ["healthbench_eval.py"],
    "harnessrl": ["HarnessRL/README.md"],
    "derl": ["grpo_coordinator_population.py"],
    "cm2-data": [
        "rl/checklist_annotated_rl_selected_by_stats_forverl_train.parquet",
        "rl/checklist_annotated_rl_selected_by_stats_forverl_val.parquet",
    ],
}


def git(path, *args, capture=False):
    result = subprocess.run(
        ["git", "-C", str(path), *args], check=True, capture_output=capture, text=True
    )
    return result.stdout.strip() if capture else None


def fetch(repo, folder):
    kind = repo["kind"]
    if kind == "git":
        git(folder, "init", "-q")
        git(folder, "remote", "add", "origin", "https://github.com/" + repo["repo"] + ".git")
        git(folder, "fetch", "--depth=1", "--no-tags", "origin", repo["revision"])
        git(folder, "checkout", "-q", "--detach", "FETCH_HEAD")
    elif kind == "dataset" and "filename" in repo:
        from huggingface_hub import hf_hub_download

        hf_hub_download(
            repo_id=repo["repo"],
            filename=repo["filename"],
            revision=repo["revision"],
            repo_type="dataset",
            local_dir=folder,
        )
    elif kind in {"dataset", "model"}:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo["repo"],
            repo_type=kind,
            revision=repo["revision"],
            local_dir=folder,
            max_workers=4,
            ignore_patterns=["*.py", "*.bin", "*.pt"] if kind == "model" else None,
        )
    else:
        with (
            urllib.request.urlopen(repo["url"], timeout=120) as source,
            (folder / "healthbench.jsonl").open("xb") as f,
        ):
            shutil.copyfileobj(source, f)


def verify(name, folder, repo):
    kind = repo["kind"]
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    if kind == "git":
        if (
            not (folder / ".git").is_dir()
            or git(folder, "rev-parse", "HEAD", capture=True) != repo["revision"]
        ):
            raise ValueError(f"{name} has a different HEAD. Choose a separate --root.")
    if kind == "jsonl":
        f = folder / "healthbench.jsonl"
        if f.stat().st_size != repo["size"]:
            raise ValueError("unexpected HealthBench download size")
        with f.open(encoding="utf8") as stream:
            if not all(isinstance(json.loads(line), dict) for line in stream):
                raise ValueError("invalid HealthBench JSONL")
    if kind == "model":
        config = folder / "config.json"
        if not config.is_file() or not (folder / "tokenizer.json").is_file():
            raise ValueError(f"incomplete tokenizer or config in {folder}")
        if (
            name in ("4b", "8b")
            and json.loads(config.read_text(encoding="utf8")).get("model_type") != "qwen3"
        ):
            raise ValueError(f"{name} requires a dense Qwen3 checkpoint. Use a fresh --root.")
        index = folder / "model.safetensors.index.json"
        files = (
            set(json.loads(index.read_text())["weight_map"].values())
            if index.exists()
            else {"model.safetensors"}
        )
        if not files or not all(
            (folder / f).is_file() and (folder / f).stat().st_size > 1024 for f in files
        ):
            raise ValueError(f"incomplete model in {folder}")
    if kind in {"model", "dataset"}:
        if (folder / ".rubric_revision").read_text().strip() != repo["revision"]:
            raise ValueError(f"unexpected version in {folder}")
    if kind == "dataset" and "filename" in repo:
        file = folder / repo["filename"]
        if not file.is_file() or file.stat().st_size != repo["size"]:
            raise ValueError(f"missing or incorrect file size for {file}")
        digest = hashlib.sha256()
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != repo["sha256"]:
            raise ValueError(f"SHA-256 mismatch for {file}")
    for entry in CHECKS.get(name, []):
        item = folder / entry
        if not item.is_file() or item.stat().st_size == 0:
            raise ValueError(f"missing or empty {item}")
    if (
        name == "travel-data"
        and not any(folder.rglob("*.parquet"))
        and not any(folder.rglob("*.json*"))
        and not any(folder.rglob("*.csv"))
    ):
        raise ValueError("missing TravelPlanner files")


def select(items):
    return list(dict.fromkeys(key for item in items for key in GROUPS.get(item, [item])))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("items", nargs="+", choices=[*ASSETS, *GROUPS])
    p.add_argument("--root", type=Path, default=Path("artifacts"))
    action = p.add_mutually_exclusive_group()
    action.add_argument("--dry-run", action="store_true")
    action.add_argument("--check", action="store_true")
    args = p.parse_args()
    failed = []
    for name in select(args.items):
        repo = ASSETS[name]
        folder = args.root / name
        print(
            name,
            repo.get("repo", repo.get("url")),
            repo.get("revision", ""),
            "->",
            folder,
            flush=True,
        )
        if args.dry_run:
            continue
        try:
            if not folder.exists() and not args.check:
                args.root.mkdir(parents=True, exist_ok=True)
                if repo["kind"] == "git":
                    with tempfile.TemporaryDirectory(dir=args.root, prefix="incoming-") as tmp:
                        checkout = Path(tmp) / name
                        checkout.mkdir()
                        fetch(repo, checkout)
                        verify(name, checkout, repo)
                        checkout.rename(folder)
                else:
                    # Keep partial HF snapshots for resumable downloads.
                    incoming = args.root / (name + ".partial")
                    incoming.mkdir(exist_ok=True)
                    if repo["kind"] == "jsonl":
                        with tempfile.TemporaryDirectory(dir=args.root) as tmp:
                            fetch(repo, Path(tmp))
                            verify(name, Path(tmp), repo)
                            (Path(tmp) / "healthbench.jsonl").replace(
                                incoming / "healthbench.jsonl"
                            )
                    else:
                        fetch(repo, incoming)
                        (incoming / ".rubric_revision").write_text(repo["revision"])
                    verify(name, incoming, repo)
                    incoming.rename(folder)
            verify(name, folder, repo)
            print("OK", name)
        except (OSError, ValueError, subprocess.CalledProcessError, RuntimeError, KeyError) as e:
            print(f"{name} failed: {e}")
            failed.append(name)
    if failed:
        raise SystemExit("Failed assets: " + ", ".join(failed))


if __name__ == "__main__":
    main()
