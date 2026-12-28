"""Exercise actual CPU policy updates, rollback, frozen transfer and reporting."""

import json

import pytest
import torch

from rubric_gpt import experiment_gpt as loop
from rubric_gpt import run_gpt as cli
from rubric_gpt.controller_gpt import FEATURES, Selector, features
from rubric_gpt.report_gpt import report
from rubric_gpt.solver_gpt import Solver
from rubric_gpt.travel_gpt import make_trips


@pytest.fixture(autouse=True, scope="module")
def cpu_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def initialized():
    solver = Solver("tiny", "cpu", 0.0005, seed=13, microbatch=4)
    train = make_trips("train", 6)
    batches = [solver.inputs(train[:3]), solver.inputs(train[3:])]
    dev = solver.inputs(make_trips("dev", 4))
    # Warm up so that restoring only model weights would produce a test failure.
    solver.update(batches[0], loop.rollout(solver, batches[0], 8, 19), "A")
    assert solver.optim.state
    return solver, batches, dev


def assert_restored(solver, before):
    after = solver.snapshot()
    torch.testing.assert_close(after.params, before.params, rtol=0, atol=0)
    torch.testing.assert_close(after.optimizer, before.optimizer, rtol=0, atol=0)
    assert torch.equal(after.rng, before.rng)
    assert all(p.grad is None for p in solver.params.values())


def test_forks_share_only_first_rollout_and_rollback(initialized, monkeypatch):
    solver, batches, dev = initialized
    cfg = loop.Design(windows=(1, 2), repeats=1, matched=True)
    root = solver.snapshot()
    seen = []
    original = solver.update

    def track(x, batch, rule, step_norm=None):
        params = [p.detach().clone() for p in solver.params.values()]
        record = original(x, batch, rule, step_norm)
        delta = (
            sum(
                (p.detach() - old).square().sum()
                for p, old in zip(solver.params.values(), params, strict=True)
            )
            .sqrt()
            .item()
        )
        assert delta == pytest.approx(record["update_norm"], rel=2e-5, abs=1e-7)
        seen.append((rule, batch))
        return record

    monkeypatch.setattr(solver, "update", track)
    result = loop.compare(solver, batches, dev, cfg, seed=103)
    assert_restored(solver, root)
    assert [r for r, _ in seen[:6]] == ["A", "A", "B", "B", "A", "A"]
    assert seen[0][1] is seen[2][1]
    assert seen[1][1] is not seen[3][1]
    assert not torch.equal(seen[1][1].old_logp, seen[3][1].old_logp)
    assert not torch.equal(seen[4][1].actions, seen[0][1].actions)

    row = result["repetitions"][0]
    for h in cfg.windows:
        score = result["raw"][h]
        assert score["difference"] == pytest.approx(row["A"]["scores"][h] - row["B"]["scores"][h])
        assert score["noise_AA"][0] == pytest.approx(row["A"]["scores"][h] - row["AA"]["scores"][h])
        a = row["A_matched"]["updates"][h - 1]
        b = row["B_matched"]["updates"][h - 1]
        assert a["update_norm"] == b["update_norm"]
    assert result["label"] is None or (
        result["label"] == result["matched"][2]["winner"] == result["raw"][2]["winner"]
    )


def test_failed_fork_also_restores_optimizer_and_rng(initialized, monkeypatch):
    solver, batches, dev = initialized
    root = solver.snapshot()
    original = solver.update

    def fail(*args):
        original(*args)
        torch.rand(3)
        raise RuntimeError("injected failure")

    monkeypatch.setattr(solver, "update", fail)
    with pytest.raises(RuntimeError, match="injected failure"):
        loop.compare(solver, batches, dev, loop.Design(windows=(2,), repeats=1), seed=22)
    assert_restored(solver, root)


def test_tied_trial_cannot_modify_mainline_or_train_selector(initialized):
    solver, batches, dev = initialized
    probe = solver.inputs(make_trips("probe", 3))
    cfg = loop.Design(windows=(2,), repeats=1, margin=1.0)
    root = solver.snapshot()
    selector = Selector(9)
    event = loop.run_round(solver, selector, [], "history", batches, probe, dev, cfg, 31, True)
    assert event["dev_trial"]["label"] is None
    assert not selector.pairs and event["preference_loss"] is None
    with_trials = solver.snapshot()
    solver.restore(root)
    control = loop.run_round(solver, selector, [], "history", batches, probe, None, cfg, 31)
    assert control["rule"] == event["rule"]
    torch.testing.assert_close(solver.snapshot().params, with_trials.params, rtol=0, atol=0)
    torch.testing.assert_close(solver.snapshot().optimizer, with_trials.optimizer, rtol=0, atol=0)


def test_current_trial_cannot_influence_its_own_prediction(initialized, monkeypatch):
    solver, batches, dev = initialized
    probe = solver.inputs(make_trips("probe", 3))
    cfg = loop.Design(windows=(2,), repeats=1)
    selector = Selector(5, min_labels=2)
    selector.learn([0.0] * len(FEATURES), "A")
    order, history = [], []

    def choose(state, previous):
        order.append("choose")
        return "A", 0.9

    def compare(*args):
        order.append("compare")
        return {"raw": {2: {"gain_A": 0.0, "gain_B": 0.2}}, "label": "B"}

    fit = selector.learn

    def learn(state, label):
        order.append("learn")
        return fit(state, label)

    monkeypatch.setattr(selector, "choose", choose)
    monkeypatch.setattr(loop, "compare", compare)
    monkeypatch.setattr(selector, "learn", learn)
    event = loop.run_round(solver, selector, history, "history", batches, probe, dev, cfg, 31, True)
    assert order == ["choose", "compare", "learn"]
    assert event["rule"] == event["prediction"] == "A" and not event["correct"]
    assert event["dev_regret"] == 0.2 and event["preference_loss"] > 0
    assert not event["ready_before"] and selector.ready
    assert history[0].trial_gains == (0.0, 0.2)
    idx = FEATURES.index("has_prior_trial")
    assert event["state"][idx] == 0
    assert features(event["after"], history)[idx] == 1


@pytest.mark.parametrize("method", ["variance", "saturation"])
def test_each_dynamic_update_logs_one_weight_pair_per_group(initialized, method):
    solver, batches, _ = initialized
    probe = solver.inputs(make_trips("probe", 3))
    event = loop.run_round(
        solver,
        Selector(5),
        [],
        method,
        batches,
        probe,
        None,
        loop.Design(windows=(2,), repeats=1),
        31,
    )
    assert event["rule"] == method
    for update in event["updates"]:
        weights = torch.tensor(update["group_weights"])
        assert weights.shape == (3, 2)
        torch.testing.assert_close(weights.sum(1), torch.ones(3))
        assert 0 <= update["identifiable_fraction"] <= 1


def args(out, *extra):
    return cli.parser().parse_args(
        [
            "--out",
            str(out),
            "--windows",
            "1",
            "2",
            "--batch",
            "2",
            "--eval-size",
            "3",
            "--rounds",
            "2",
            "--every",
            "2",
            "--repeats",
            "1",
            *extra,
        ]
    )


def test_frozen_transfer_never_calls_dev_or_fork(tmp_path, monkeypatch):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    learned = Selector(45)
    for label in ("A", "B", "A", "B"):
        learned.learn([float(label == "B")] * len(FEATURES), label)
    assert learned.updates == 1
    learned.save(source / "selector.safetensors")
    summary = {
        "target": False,
        "method": "history",
        "num_labels": 4,
        "features": FEATURES,
        "selector_updates": learned.updates,
    }
    (source / "summary.json").write_text(json.dumps(summary), encoding="utf8")
    transfer_args = args(target, "--target", "--source", str(source))
    frozen = Selector(1)
    cli.prior(transfer_args, frozen)
    assert all(not p.requires_grad for p in frozen.model.parameters())
    with pytest.raises(RuntimeError, match="frozen"):
        frozen.learn([0.0] * len(FEATURES), "A")

    calls = []

    def trace(split, *params):
        calls.append(split)
        return make_trips(split, *params)

    def forbidden(*args, **kwargs):
        pytest.fail("unexpected fork or controller update in transfer")

    monkeypatch.setattr(cli, "make_trips", trace)
    monkeypatch.setattr(loop, "compare", forbidden)
    monkeypatch.setattr(Selector, "learn", forbidden)
    result = cli.run(transfer_args)
    assert calls == ["target_train", "target_probe", "target_test"]
    assert result["frozen"] and result["selector_updates"] == result["fork_steps"] == 0
    assert result["main_steps"] == 4
    assert (target / "solver" / "model.safetensors").exists()


def test_cli_cost_accounting_no_label_guard_and_report(tmp_path):
    paths = [tmp_path / "first", tmp_path / "second"]
    results = [
        cli.run(args(folder, "--seed", str(i), "--margin", "1", "--matched"))
        for i, folder in enumerate(paths)
    ]
    for result in results:
        assert result["main_steps"] == 4 and result["fork_steps"] == 12
        assert result["trajectory_uses"] == 16 * 2 * 8
        assert result["sampled_trajectories"] == (16 - 3) * 2 * 8
        assert result["num_labels"] == 0
    with pytest.raises(ValueError):
        cli.run(args(tmp_path / "target", "--target", "--source", str(paths[0])))
    with pytest.raises(FileExistsError):
        cli.run(args(paths[0]))
    rows = report(paths)
    assert len(rows) == 1
    summary = rows[0]
    a, b = (r["test"]["success"] for r in results)
    assert summary["mean_success"] == pytest.approx((a + b) / 2)
    assert summary["seed_sd"] == pytest.approx(abs(a - b) / 2**0.5)
    assert summary["trials"] == 2 and summary["usable"] == 0
    assert summary["agreement"] is None and summary["comparable_windows"] == 0
    with pytest.raises(ValueError, match="duplicate seed"):
        report([paths[0], paths[0]])
