"""Numerical and task invariants, independent of pretrained weights."""

import pytest
import torch

from rubric_gpt.controller_gpt import CURRENT, FEATURES, Change, Selector, features
from rubric_gpt.experiment_gpt import Design, baseline, decide
from rubric_gpt.grpo_gpt import compute_grpo_outcome_advantage, compute_policy_loss
from rubric_gpt.travel_gpt import (
    SPLITS,
    Rollout,
    Ticket,
    Trip,
    assess,
    diagnostics,
    make_trips,
    sample,
)


def test_group_normalization_and_constant_group():
    # Interleave prompts to catch an implementation that assumes contiguous group IDs.
    rewards = torch.tensor([[1.0], [25.0], [3.0], [25.0], [5.0]])
    mask = torch.tensor([[1, 0], [1, 1], [1, 1], [1, 1], [1, 1]])
    adv, returns = compute_grpo_outcome_advantage(rewards, mask, [4, 2, 4, 2, 4])
    expected = torch.tensor([[-1.0, 0], [0, 0], [0, 0], [0, 0], [1, 1]])
    torch.testing.assert_close(adv, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(adv, returns)
    with pytest.raises(ValueError):
        compute_grpo_outcome_advantage(rewards, mask, [0, 0, 1, 1, 2])


def test_dual_clip_and_response_mask():
    ratios = torch.tensor([[1.5, 0.5, 5.0, 2.0]])
    old = torch.full_like(ratios, -3.0)
    new = (old + ratios.log()).requires_grad_()
    adv = torch.tensor([[1.0, -1.0, -1.0, -100.0]])
    mask = torch.tensor([[1, 1, 1, 0]])
    loss, clipped, _, lower = compute_policy_loss(old, new, adv, mask, cliprange=0.2)
    assert loss.item() == pytest.approx((-1.2 + 0.8 + 3.0) / 3)
    assert clipped.item() == pytest.approx(2 / 3)
    assert lower.item() == pytest.approx(1 / 3)
    loss.backward()
    assert new.grad[0, -1] == 0


@pytest.mark.parametrize("epsilon", [0, 1e-6])
def test_constant_fractional_reward_has_exact_zero_advantage(epsilon):
    r = torch.full((17, 1), 1 / 3)
    adv, _ = compute_grpo_outcome_advantage(r, torch.ones(17, 2), [0] * 17, epsilon=epsilon)
    assert torch.equal(adv, torch.zeros_like(adv))


def test_splits_are_disjoint_reproducible_and_feasible():
    seen = set()
    for split in SPLITS:
        trips = make_trips(split, 32)
        assert trips == make_trips(split, 32)
        assert all(sum(t.feasible()) == 1 for t in trips)
        route_ids = {t.route for t in trips}
        assert len(route_ids) == 32 and seen.isdisjoint(route_ids)
        seen.update(route_ids)
    train = make_trips("train", 32)
    target = make_trips("target_train", 32)
    assert max(t.buffer for t in train) < min(t.buffer for t in target)
    assert max(t.budget for t in train) < min(t.budget for t in target)
    assert {t.tool for t in train} == {0, 1}
    for t in train:
        intro, wrong, right = t.prompts()
        assert all(t.route not in s for s in (intro, wrong, right))
        assert wrong.startswith(f"{intro}{1 - t.tool}. Wrong")
        assert right.startswith(f"{intro}{t.tool}. 0=")
        assert t.tool == (t.morning_tool if t.hour < 12 else 1 - t.morning_tool)


def test_large_training_stream_extends_without_reusing_a_task():
    stream = make_trips("train", 15000)
    assert stream[:2000] == make_trips("train", 2000)
    assert len({t.route for t in stream}) == len(stream)
    assert len({t.prompts()[2] for t in stream}) == len(stream)
    assert abs(sum(t.tool for t in stream) / len(stream) - 0.5) < 0.02


def test_exact_evaluation_separates_lucky_guesses_and_real_lookups():
    trip = Trip("example", 50, 10, (Ticket(50, 10, 20), Ticket(51, 10, 20), Ticket(45, 10, 19)))
    assert trip.feasible() == (True, False, False)
    _, skip, lookup = trip.prompts()
    assert "50/10/20" in lookup and "50/10/20" not in skip
    probs = torch.tensor([[[0.25, 0.75, 0], [0.8, 0.1, 0.1], [0.4, 0.3, 0.3]]])
    valid = torch.tensor([trip.feasible()])
    metrics = assess(probs.log(), valid)
    assert metrics == pytest.approx(
        {
            "lookup": 0.75,
            "feasible": 0.4,
            "success": 0.30,
            "cooccurrence_3": 6 * 0.25 * 0.45 * 0.30,
            "lucky_guess": 0.20,
            "bad_transfer_or_budget": 0.45,
        }
    )
    first = sample(probs.log(), valid, 64, 27)
    second = sample(probs.log(), valid, 64, 27)
    assert torch.equal(first.actions, second.actions)
    calls, plans = first.actions[0].unbind(-1)
    assert set(calls.tolist()) == {0, 1}
    torch.testing.assert_close(first.old_logp[0, :, 0], probs[0, 0, calls].log())
    torch.testing.assert_close(first.old_logp[0, :, 1], probs[0, 1 + calls, plans].log())
    assert torch.equal(first.reward("terminal")[0].bool(), (calls == 1) & (plans == 0))
    assert ((calls == 0) & (plans == 0)).any()
    assert first.constraints[0, calls == 0].count_nonzero() == 0
    for rule in ("A", "B", "equal", "variance", "saturation", "terminal"):
        assert first.reward(rule)[0, calls == 0].count_nonzero() == 0


def test_continuous_weights_are_prompt_specific_and_ties_safe():
    # Even a raw 01 trajectory supplied externally is treated as 00.
    trace = Rollout(
        torch.zeros(3, 4, 2),
        torch.zeros(3, 4, 2),
        torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]]),
        torch.tensor([[1.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 0.0], [1.0, 1.0, 1.0, 1.0]]),
    )
    assert trace.reward("B")[0, 0] == 0
    torch.testing.assert_close(
        trace.weights("variance"), torch.tensor([[4 / 7, 3 / 7], [3 / 7, 4 / 7], [0.5, 0.5]])
    )
    torch.testing.assert_close(
        trace.weights("saturation"), torch.tensor([[2 / 5, 3 / 5], [1 / 3, 2 / 3], [0.5, 0.5]])
    )
    diag = diagnostics(trace)
    assert diag["identifiable_groups"] == 2 and diag["groups"] == 3
    assert diag["identifiable_fraction"] == pytest.approx(2 / 3)
    assert diag["two_type_groups"] == 0


def test_only_three_types_change_normalized_advantages_with_nested_rewards():
    trace = Rollout(
        torch.zeros(4, 3, 2),
        torch.zeros(4, 3, 2),
        torch.tensor([[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, 0.0, 1.0]]),
    )

    def advantage(rule):
        a, _ = compute_grpo_outcome_advantage(
            trace.reward(rule).reshape(-1, 1),
            torch.ones(12, 1),
            [i // 3 for i in range(12)],
            epsilon=0,
        )
        return a.view(4, 3)

    a, b = advantage("A"), advantage("B")
    torch.testing.assert_close(a[:3], b[:3])
    assert not torch.allclose(a[-1], b[-1])
    assert diagnostics(trace)["identifiable_groups"] == 1
    assert diagnostics(trace)["two_type_groups"] == 3


def test_plan_example_same_ranking_different_training_signal():
    # No evidence, evidence only, both requirements satisfied.
    trace = Rollout(
        torch.zeros(1, 3, 2),
        torch.zeros(1, 3, 2),
        torch.tensor([[0.0, 1.0, 1.0]]),
        torch.tensor([[0.0, 0.0, 1.0]]),
    )
    a, b = trace.reward("A"), trace.reward("B")
    assert torch.equal(a.argsort(), b.argsort())
    torch.testing.assert_close(a.std(), b.std())
    assert a[0, 1] > a.mean() and b[0, 1] < b.mean()
    diag = diagnostics(trace)
    assert diag["sign_flip"] == pytest.approx(1 / 3)
    assert diag["eligible"] == 3 and diag["pairs"] == 2


@pytest.mark.parametrize(
    "options",
    [{"windows": ()}, {"windows": (2, 2)}, {"group": 1}, {"repeats": 0}, {"margin": -0.2}],
)
def test_invalid_design(options):
    with pytest.raises(ValueError):
        Design(**options)


def test_preference_gate_requires_consistency_above_noise_and_margin():
    assert decide([0.2, 0.3], [0.04, -0.1], 0.05) == ("A", 0.1)
    assert decide([-0.21, -0.3], [0.01, 0.02], 0.2) == ("B", 0.2)
    assert decide([0.1, 0.8], [0.01, -0.1], 0.05)[0] is None
    assert decide([0.2, -0.4], [0.0, 0.0], 0.01)[0] is None


@pytest.mark.parametrize(
    "diffs,aa", [([], [0]), ([0], []), ([float("nan")], [0]), ([0], [float("inf")])]
)
def test_preference_gate_rejects_incomplete_or_nonfinite_trials(diffs, aa):
    with pytest.raises(ValueError):
        decide(diffs, aa, 0)


def test_history_uses_observed_changes_and_current_ablation_masks_them():
    start = {"lookup": 0.35, "feasible": 0.45, "success": 0.1}
    mid = {"lookup": 0.45, "feasible": 0.4, "success": 0.2}
    now = {"lookup": 0.5, "feasible": 0.35, "success": 0.15, "cooccurrence_3": 0.14}
    history = [Change("A", start, mid, (0.03, -0.04)), Change("B", mid, now)]
    warm = features(now, history)
    values = dict(zip(FEATURES, warm, strict=True))
    assert values["mean_gain_A"] == pytest.approx(0.1)
    assert values["mean_gain_B"] == pytest.approx(-0.05)
    assert values["previous_B"] == 1 and values["previous_A"] == 0
    assert values["delta_success"] == pytest.approx(-0.05)
    assert values["last_trial_gain_B"] == -0.04 and values["has_prior_trial"] == 1
    selector = Selector(18, "current")
    masked = selector._inputs([warm])[0]
    torch.testing.assert_close(masked[: len(CURRENT)], torch.tensor(warm[: len(CURRENT)]))
    assert masked[len(CURRENT) :].count_nonzero() == 0


def test_selector_requires_diverse_labels_and_reports_ineffective_shuffle():
    x = [0.0] * len(FEATURES)
    selector = Selector(5, "shuffle")
    for _ in range(4):
        assert selector.learn(x, "B") is None
    assert not selector.ready and selector.updates == 0
    assert selector.learn(x, "A") is not None
    assert selector.ready and selector.updates == 1
    assert selector.shuffle_changed_fraction == 0
    selector.learn(x[:-1] + [1.0], "B")
    assert selector.shuffle_changed_fraction == pytest.approx(2 / 6)


def test_selector_fit_uses_binary_cross_entropy():
    selector = Selector(5, min_labels=2)
    x = [0.0] * len(FEATURES)
    y = [1.0] * len(FEATURES)
    assert selector.learn(x, "A") is None
    loss = selector.learn(y, "B", epochs=1)
    assert loss == pytest.approx(torch.log(torch.tensor(2.0)).item())
    assert selector.updates == 1


def test_baseline_rules_use_only_available_information():
    now = {"lookup": 0.1, "feasible": 0.5}
    assert baseline("variance", now, "A", 1, (), 0) == "variance"
    assert baseline("saturation", now, "A", 1, (), 0) == "saturation"
    assert baseline("replay", now, "A", 1, ("A", "B"), 1) == "B"
