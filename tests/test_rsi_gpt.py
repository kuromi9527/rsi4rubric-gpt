"""Model tests use a random Qwen3, never pretrained weights or network access."""

import json
from types import SimpleNamespace

import pytest
import torch

from rubric_gpt import rsi_gpt as loop
from rubric_gpt.policy_gpt import EDITOR, SOLVER, DualPolicy, Episode, Response
from rubric_gpt.revision_gpt import KEEP, Preference, Rubric, editor_prompt
from rubric_gpt.tools_gpt import load_tasks


@pytest.fixture
def policy():
    torch.set_num_threads(1)
    return DualPolicy("tiny", "cpu", 7, solver_lr=0.01, editor_lr=0.01)


def cfg(tmp_path, *args):
    return loop.parse_args(
        [
            "--model",
            "tiny",
            "--device",
            "cpu",
            "--out",
            str(tmp_path / "run"),
            "--tokens",
            "2",
            "--turns",
            "3",
            "--rounds",
            "2",
            "--block",
            "2",
            "--group",
            "2",
            "--repeats",
            "1",
            "--dev",
            "1",
            "--probe",
            "1",
            "--test",
            "1",
            *args,
        ]
    )


def different(model, role, snap):
    return any(not torch.equal(p, snap.params[k]) for k, p in model.params[role].items())


def test_guarded_executable_edits():
    r = Rubric()
    edits = r.choices()
    assert len(set(edits.values())) == len(edits) > 5
    assert any("&" in name for name in edits)
    task = load_tasks("synthetic", "train", 1, 7)[0]
    trace = task.example_turns()
    for candidate in edits.values():
        assert candidate.reward(task.evaluate(trace)) == 1.0
        assert candidate.reward(task.evaluate(trace[2:])) == 0
        if candidate != r:
            assert r in candidate.choices(previous=r).values()
    with pytest.raises(ValueError):
        Rubric((("success", 2),))
    with pytest.raises(ValueError):
        Rubric((("evidence", -2),))


def test_revert_does_not_erase_later_unrelated_changes():
    base = Rubric()
    first = Rubric((*base.items, ("format", 1)))
    second = Rubric((*first.items, ("efficiency", 1)))
    history = [{"round": 0, "rule": dict(base.items), "next_rule": dict(first.items)}]
    command = "Reverse only the edit from round 0."
    assert second.choices(first, history)[command] == Rubric((*base.items, ("efficiency", 1)))
    overwritten = Rubric((*base.items, ("format", 2)))
    assert command not in overwritten.choices(first, history)


def test_real_multiturn_assistant_loss_and_roles(policy, monkeypatch):
    task = load_tasks("synthetic", "train", 1, 0)[0]
    oracle = task.example_turns()
    # Script the sampling fixture only. The actual teacher-forced token gradients
    # cover three assistant turns and a failed turn with different context lengths.
    texts = iter([*oracle, oracle[-1]])

    def scripted(context, limit, sample):
        answer = next(texts)
        return policy.completion(context, answer), answer

    monkeypatch.setattr(policy, "generate", scripted)
    episodes = policy.rollout([task], 2, 1, turns=3, limit=32, sample=True)
    assert [ep.scores["success"] for ep in episodes] == [1, 0]
    second = episodes[0].responses[1]
    assert b"Tool result:" in bytes(i - 3 for i in second.context[1:])
    assert len(policy.logp(second)) == len(second.tokens)
    e0, s0 = policy.snapshot(EDITOR), policy.snapshot(SOLVER)
    stats = policy.update_solver(episodes, Rubric(), 2, epochs=2, kl_coef=0.01)
    assert stats["epochs"][0]["gradient"] > 0 and stats["epochs"][1]["kl"] > 0
    assert different(policy, SOLVER, s0) and not different(policy, EDITOR, e0)
    assert (
        policy.update_solver(episodes[:1] * 2, Rubric(), 2, epochs=1, kl_coef=0.01)["epochs"] == []
    )
    policy.restore(SOLVER, s0)
    assert not different(policy, SOLVER, s0)


def test_editor_sequence_reference_and_reload(policy, tmp_path):
    prompt = "The current solver repeatedly searches instead of submitting evidence."
    options = Rubric().choices()
    name, _, base = policy.nominate(prompt, options)
    pair = Preference(prompt, name, KEEP)
    solver = policy.snapshot(SOLVER)
    editor = policy.snapshot(EDITOR)
    metrics = policy.fit_editor([pair])
    assert metrics["gradient"] > 0 and metrics["loss"] == pytest.approx(0.693147, abs=1e-5)
    assert different(policy, EDITOR, editor) and not different(policy, SOLVER, solver)
    assert policy.nominate(prompt, options, initial=True)[2] == base
    trained = policy.nominate(prompt, options)[2]
    assert trained != base
    assert trained[name] - trained[KEEP] > base[name] - base[KEEP]
    policy.save_editor(tmp_path / "G1", 1)
    policy.restore(EDITOR, editor)
    assert policy.load_editor(tmp_path / "G1") == 1
    assert policy.nominate(prompt, options)[2] == trained


def test_shared_parent_for_collector_comparison(policy, tmp_path):
    args = cfg(tmp_path, "--control", "initial")
    a = Preference("prompt", "Add a condition", KEEP)
    b = Preference("prompt", KEEP, "Add a condition")
    policy.fit_editor([a])
    root = policy.snapshot(EDITOR)
    assert loop.advance(policy, [], [b, b], tmp_path, 1, args)[0] == 1
    assert not (tmp_path / "G2-initial").exists()
    gen, log = loop.advance(policy, [a, a, a], [b, b], tmp_path, 1, args)
    assert log["control"]["pairs"] == log["update"]["pairs"] == 2
    assert gen == 2 and (tmp_path / "G2-initial").is_dir()
    live = policy.snapshot(EDITOR)
    policy.restore(EDITOR, root)
    policy.fit_editor([a, a])
    assert not different(policy, EDITOR, live)


def test_trial_restores_even_on_exception(policy, tmp_path, monkeypatch):
    before = policy.snapshot(SOLVER)

    def crash(*args, **kwargs):
        next(iter(policy.params[SOLVER].values())).data.fill_(42)
        torch.manual_seed(556)
        raise RuntimeError("interrupted")

    monkeypatch.setattr(loop, "sample", crash)
    with pytest.raises(RuntimeError, match="interrupted"):
        loop.trial(policy, [[]], [], Rubric(), Rubric(), cfg(tmp_path), 1)
    assert not different(policy, SOLVER, before)
    assert torch.equal(torch.get_rng_state(), before.rng)


def test_commit_precedes_label_and_frozen_transfer(tmp_path, monkeypatch):
    args = cfg(tmp_path)
    candidate = next(iter(list(Rubric().choices())[1:]))

    def propose(self, prompt, options, **kwargs):
        return candidate, False, {}

    def observed(*args, **kwargs):
        events = [json.loads(s) for s in (tmp_path / "run/events.jsonl").read_text().splitlines()]
        assert events[-1]["stage"] == "commit" and events[-1]["action"] == KEEP
        return {"winner": "edit"}

    # Force preferences only for this orchestration test. Never count these as results.
    monkeypatch.setattr(DualPolicy, "nominate", propose)
    monkeypatch.setattr(loop, "trial", observed)
    report = loop.run(args)
    assert report["num_labels"] == 2 and report["generation"] == 1
    assert report["last_deployed_generation"] == 0 and report["solver_batches"] == 8
    assert report["final_rubric"] == dict(Rubric().items)
    baseline = cfg(tmp_path, "--mode", "fixed", "--budget-from", str(args.out))
    baseline.out = tmp_path / "baseline"
    assert loop.run(baseline)["solver_batches"] == report["solver_batches"]
    baseline.group += 1
    with pytest.raises(ValueError, match="incompatible budget setting"):
        loop.run(baseline)
    frozen = cfg(tmp_path, "--frozen-editor", str(args.out / "G1"), "--target")
    frozen.out = tmp_path / "transfer"
    monkeypatch.setattr(loop, "trial", lambda *args: pytest.fail("dev trial in transfer"))
    report = loop.run(frozen)
    assert report["trials"] == report["fork_steps"] == 0
    assert "dev" not in json.loads((frozen.out / "splits.json").read_text())
    assert "editor_optimizer_steps" not in report["cost"]


def test_identical_state_history_is_not_future_feedback():
    r = Rubric()
    ep = Episode(
        [Response([1], [2])],
        ["malformed"],
        dict.fromkeys(("success", "evidence", "constraints", "efficiency", "format"), 0),
    )
    assert "recent_changes" in editor_prompt(r, r.choices(), [ep], [])
    assert "future_dev" not in editor_prompt(r, r.choices(), [ep], [])


def test_reject_impossible_protocol(tmp_path):
    for flags in (
        ["--min-pairs", "9"],
        ["--group", "1"],
        ["--control", "initial", "--frozen-editor", "G2"],
    ):
        with pytest.raises(SystemExit):
            cfg(tmp_path, *flags)


def test_trial_exact_success_delta_and_aa(tmp_path, monkeypatch):
    model = SimpleNamespace(snapshot=lambda k: 0, restore=lambda *a: None)
    answers = iter([[1, 1, 0], [0, 1, 0], [0, 1, 0]])
    monkeypatch.setattr(
        loop, "evaluate", lambda *a: [SimpleNamespace(scores={"success": i}) for i in next(answers)]
    )
    task = load_tasks("synthetic", "train", 1, 0)[0]
    oracle = task.example_turns()
    shared = [
        SimpleNamespace(scores=task.evaluate(oracle[:1])),
        SimpleNamespace(scores=task.evaluate(oracle[:2])),
    ]
    monkeypatch.setattr(loop, "sample", lambda *a: shared)
    calls = []
    monkeypatch.setattr(loop, "segment", lambda *a, **kw: calls.append(kw["shared"]) or [])
    edit = Rubric((("constraints", 1),))
    assert loop.contrasting_groups(shared, Rubric(), Rubric(), 2) == 0
    out = loop.trial(model, [[]], [], edit, Rubric(), cfg(tmp_path), 1)
    assert calls == [shared, shared, None]
    assert out["winner"] == "edit"
    assert out["repeats"][0]["delta"] == pytest.approx(1 / 3)


def test_same_anchor_panel_and_frozen_training_isolation(policy, tmp_path, monkeypatch):
    policy.save_editor(tmp_path / "G0", 0)
    policy.fit_editor([Preference("test", "Add a second requirement.", KEEP)])
    policy.save_editor(tmp_path / "G1", 1)
    args = cfg(tmp_path, "--target", "--audit-editors", str(tmp_path / "G0"), str(tmp_path / "G1"))
    monkeypatch.setattr(DualPolicy, "fit_editor", lambda *a: pytest.fail("training during audit"))
    results = loop.run(args)
    assert len(results["paired_lift_over_keep"]) == 2
    assert len({len(items) for items in results["per_anchor"].values()}) == 1
    assert "dev" not in json.loads((args.out / "splits.json").read_text())
    events = [json.loads(row) for row in (args.out / "events.jsonl").read_text().splitlines()]
    assert [e["stage"] for e in events] == ["audit_commit", "audit_score", "audit_score"] * 2


def test_sampling_is_not_distorted_by_checkpoint_defaults(policy, monkeypatch):
    policy.net.generation_config.temperature = 0.6
    policy.net.generation_config.top_p = 0.95
    policy.net.generation_config.repetition_penalty = 1.1
    original = policy.net.generate

    def inspect(**kwargs):
        g = kwargs["generation_config"]
        assert g.top_k == 0 and g.top_p == g.temperature == g.repetition_penalty == 1.0
        return original(**kwargs)

    monkeypatch.setattr(policy.net, "generate", inspect)
    policy.generate([1, 12, 13], 2, True)
