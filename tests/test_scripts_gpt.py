import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ASSETS = json.loads((ROOT / "scripts/assets_gpt.json").read_text(encoding="utf8"))


def script(name, *args, success=True):
    p = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / name), *map(str, args)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert (p.returncode == 0) == success, p.stdout + p.stderr
    return p.stdout + p.stderr


def test_pins_and_download_groups(tmp_path):
    for name, entry in ASSETS.items():
        if entry["kind"] != "jsonl":
            assert re.fullmatch("[0-9a-f]{40}", entry["revision"]), name
    plan = script(
        "download_gpt.py",
        "--root",
        tmp_path,
        "--dry-run",
        "benchmarks",
        "baselines",
        "training",
        "4b",
        "8b",
        "cm2",
    )
    assert plan.count("CM2-RLCR-Tool-Agent") == 1
    for ref in [
        "Qwen/Qwen3-4B",
        "Qwen/Qwen3-8B",
        "sierra-research/tau2-bench",
        "ShishirPatil/gorilla",
        "healthbench",
        "namezz/Checklist",
    ]:
        assert ref in plan
    assert not list(tmp_path.iterdir())


def test_missing_shard_is_rejected(tmp_path):
    root = tmp_path / "4b"
    root.mkdir()
    (root / ".rubric_revision").write_text(ASSETS["4b"]["revision"])
    for file in ["tokenizer.json", "config.json"]:
        (root / file).write_text("{}")
    (root / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"lm_head": "m1", "embeddings": "m2"}})
    )
    (root / "m1").write_bytes(b"x" * 2048)
    script("download_gpt.py", "--root", tmp_path, "--check", "4b", success=False)
    (root / "m2").write_bytes(b"x" * 2048)
    script("download_gpt.py", "--root", tmp_path, "--check", "4b")


def test_h200_plan(tmp_path):
    result = script("h200_gpt.py", "--out", tmp_path, "--dry-run")
    assert "4b-history-s7" in result and "8b" not in result
    result = script(
        "h200_gpt.py",
        "--out",
        tmp_path,
        "--sizes",
        "4b",
        "8b",
        "--profile",
        "pilot",
        "--methods",
        "history",
        "equal",
        "--seeds",
        "7",
        "17",
        "--gpus",
        *range(8),
        "--dry-run",
    )
    assert len(result.splitlines()) == 8 and result.count("--matched") == 8
    for gpu in range(8):
        assert f"GPU {gpu} " in result
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "options",
    [
        ["--target"],
        ["--target", "--methods", "greedy"],
        ["--gpus", "0", "0"],
        ["--methods", "replay"],
        ["--every", "0"],
    ],
)
def test_invalid_launcher_options(tmp_path, options):
    script("h200_gpt.py", "--out", tmp_path, "--dry-run", *options, success=False)


def test_transfer_flags_and_budget(tmp_path):
    for flags in [[], ["--target"]]:
        cmd = script(
            "h200_gpt.py",
            "--out",
            tmp_path,
            "--dry-run",
            "--sizes",
            "8b",
            "--source",
            "runs/source",
            "--snapshot-every",
            2,
            *flags,
        )
        assert "--source" in cmd and "--snapshot-every 2" in cmd
        assert ("--target" in cmd) == bool(flags)
    plan = script(
        "h200_gpt.py",
        "--out",
        tmp_path,
        "--dry-run",
        "--methods",
        "history",
        "equal_budget",
        "--epochs",
        2,
        "--kl-coef",
        0.01,
    )
    custom = script(
        "h200_gpt.py",
        "--out",
        tmp_path,
        "--dry-run",
        "--profile",
        "pilot",
        "--rounds",
        "16",
        "--every",
        "1",
    )
    assert "--rounds 16" in custom and "--every 1" in custom
    assert custom.count("--rounds") == custom.count("--every") == 1
    assert "4b-equal_budget-s7" in plan and plan.count("--epochs 2") == 2
