"""Summarize multiple seeds and paired short-vs-long comparisons without pooling questions."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


def report(paths):
    groups = defaultdict(list)
    for path in paths:
        conf = json.loads((path / "config.json").read_text(encoding="utf8"))
        summary = json.loads((path / "summary.json").read_text(encoding="utf8"))
        key = (
            summary["method"],
            summary["model"],
            summary["target"],
            conf["data_seed"],
            conf["rounds"],
            tuple(conf["windows"]),
            conf["every"],
            conf["group"],
            conf["lr"],
            conf["batch"],
            conf["repeats"],
            conf["margin"],
            conf["matched"],
            conf["eval_size"],
            conf.get("source"),
            conf.get("epochs", 1),
            conf.get("kl_coef", 0.0),
            conf.get("min_labels"),
            summary.get("model_revision"),
            summary.get("frozen", False),
        )
        if any(item["seed"] == summary["seed"] for item in groups[key]):
            raise ValueError("duplicate seed in a comparison group")
        profile = []
        for line in (path / "events.jsonl").read_text(encoding="utf8").splitlines():
            event = json.loads(line)
            trial = event["dev_trial"]
            if trial is None:
                continue
            windows = trial["raw"]
            first, last = (windows[str(h)] for h in (conf["windows"][0], conf["windows"][-1]))
            agree = None
            if len(windows) > 1 and first["winner"] and last["winner"]:
                agree = first["winner"] == last["winner"]
            profile.append(
                {
                    "delta_short": first["difference"],
                    "delta_long": last["difference"],
                    "label": trial["label"],
                    "agree": agree,
                    "ready_before": event.get("ready_before"),
                    "correct": event.get("correct"),
                    "dev_regret": event.get("dev_regret"),
                }
            )
        groups[key].append(
            {
                "seed": summary["seed"],
                "success": summary["test"]["success"],
                "steps": summary["main_steps"] + summary["fork_steps"],
                "rule_switches": summary.get("rule_switches"),
                "label_counts": summary.get("label_counts"),
                "selector_updates": summary.get("selector_updates"),
                "sampled_trajectories": summary.get("sampled_trajectories"),
                "padded_forward_tokens": summary.get("padded_forward_tokens"),
                "seconds": summary.get("seconds"),
                "trials": profile,
            }
        )
    results = []
    for key, runs in groups.items():
        wins = [r["success"] for r in runs]
        trials = [t for r in runs for t in r["trials"]]
        agreed = [t["agree"] for t in trials if t["agree"] is not None]
        ready = [t for t in trials if t["ready_before"]]
        correct = [t["correct"] for t in ready if t["correct"] is not None]
        regret = [t["dev_regret"] for t in ready if t["dev_regret"] is not None]
        results.append(
            {
                "method": key[0],
                "model": key[1],
                "target": key[2],
                "settings": dict(
                    zip(
                        (
                            "data_seed",
                            "rounds",
                            "windows",
                            "every",
                            "group",
                            "lr",
                            "batch",
                            "repeats",
                            "margin",
                            "matched",
                            "eval_size",
                            "source",
                            "epochs",
                            "kl_coef",
                            "min_labels",
                            "model_revision",
                            "frozen",
                        ),
                        key[3:],
                        strict=True,
                    )
                ),
                "mean_success": mean(wins),
                "seed_sd": stdev(wins) if len(wins) > 1 else None,
                "trials": len(trials),
                "usable": sum(t["label"] is not None for t in trials),
                "comparable_windows": len(agreed),
                "agreement": mean(agreed) if agreed else None,
                "ready_labeled_trials": len(correct),
                "ready_accuracy": mean(correct) if correct else None,
                "ready_mean_dev_regret": mean(regret) if regret else None,
                "runs": runs,
            }
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    print(json.dumps(report(parser.parse_args().paths), indent=2, allow_nan=False))
