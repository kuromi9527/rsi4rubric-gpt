"""Numerical and task invariants, independent of pretrained weights."""

import math

import pytest
import torch

from rubric_gpt.controller_gpt import FEATURES, Change, Selector, features
from rubric_gpt.dpo_gpt import preference_loss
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


def test_dpo_cancels_reference_and_increases_chosen_odds():
    chosen = torch.tensor([-0.2], requires_grad=True)
    rejected = torch.tensor([-1.7], requires_grad=True)
    loss, positive, negative = preference_loss(
        chosen, rejected, chosen.detach(), rejected.detach(), beta=0.2
    )
    assert loss.item() == pytest.approx(math.log(2))
    assert positive.item() == negative.item() == 0
    loss.backward()
    assert chosen.grad.item() == pytest.approx(-0.1)
    assert rejected.grad.item() == pytest.approx(0.1)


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
            "feasible": 0.5,
            "success": 0.30,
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


def test_history_uses_observed_changes_and_current_ablation_masks_them():
    start = {"lookup": 0.35, "feasible": 0.45, "success": 0.1}
    mid = {"lookup": 0.45, "feasible": 0.4, "success": 0.2}
    now = {"lookup": 0.5, "feasible": 0.35, "success": 0.15}
    history = [Change("A", start, mid), Change("B", mid, now)]
    cold, warm = features(now, []), features(now, history)
    values = dict(zip(FEATURES, warm, strict=True))
    assert values["mean_gain_A"] == pytest.approx(0.1)
    assert values["mean_gain_B"] == pytest.approx(-0.05)
    assert values["previous_B"] == 1 and values["previous_A"] == 0
    assert values["delta_success"] == pytest.approx(-0.05)
    selector = Selector(18, "current")
    selector.learn(warm, "B")
    assert selector.choose(cold, "A") == selector.choose(warm, "A")
    assert selector.choose(warm, "A")[0] == "B"


def test_baseline_rules_use_only_available_information():
    now = {"lookup": 0.1, "feasible": 0.5}
    assert baseline("variance", now, "A", 1, (), 0) == "B"
    assert baseline("saturation", now, "A", 1, (), 0) == "A"
    assert baseline("replay", now, "A", 1, ("A", "B"), 1) == "B"
