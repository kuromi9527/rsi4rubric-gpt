"""Exercise dense Qwen3 text loading and PEFT locally, with no network."""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

from rubric_gpt.controller_gpt import FEATURES, Selector
from rubric_gpt.run_gpt import parser, run
from rubric_gpt.solver_gpt import Solver, trajectory_kl
from rubric_gpt.travel_gpt import make_trips, sample


def checkpoint(folder: Path, tied: bool):
    torch.manual_seed(8)
    config = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        head_dim=8,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        intermediate_size=64,
        max_position_embeddings=1024,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
        tie_word_embeddings=tied,
    )
    net = Qwen3ForCausalLM(config)
    net.save_pretrained(folder)
    tok = Tokenizer(WordLevel({"[UNK]": 3, "0": 4, "1": 5, "2": 6, "Budget": 7}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(folder)
    return net.model.embed_tokens.weight.detach().clone()


@pytest.mark.parametrize("tied", [False, True])
def test_qwen_dense_lora(tmp_path, tied):
    torch.set_num_threads(2)
    base = tmp_path / "checkpoint"
    weights = checkpoint(base, tied)
    solver = Solver(str(base), "cpu", 0.0002, 33, 6)
    assert torch.equal(weights, solver.net.get_input_embeddings().weight)
    assert all("lora_" in name for name in solver.params)
    assert any(".v_proj." in name for name in solver.params)
    assert any(".q_proj." in name for name in solver.params)
    x = solver.inputs(make_trips("train", 4))
    state = solver.snapshot()
    with torch.no_grad():
        lp = solver.logp(x)
        assert torch.allclose(lp.exp().sum(-1), torch.ones(4, 3))
        batch = sample(lp, x.valid, 16, 45)
    metrics = solver.update(x, batch, "B")
    assert metrics["gradient_norm"] > 0
    assert metrics["raw_update_norm"] > 0
    assert torch.equal(weights, solver.net.get_input_embeddings().weight)
    solver.restore(state)
    with torch.no_grad():
        torch.testing.assert_close(solver.logp(x), lp)
    solver.save(tmp_path / "out")
    assert (tmp_path / "out" / "adapter_model.safetensors").is_file()


def test_tool_reordering_and_joint_reference_kl(monkeypatch):
    solver = Solver("tiny", "cpu", 0.01, 99, 6)
    x = solver.inputs(make_trips("train", 12))
    assert set(x.tool.tolist()) == {0, 1}
    logits = torch.tensor([0.0, 1.5, 0.1])
    monkeypatch.setattr(solver, "_logits", lambda ids, mask: logits.expand(len(ids), -1))
    lp = solver.logp(x)
    expected = logits[:2].softmax(-1)[x.tool]
    torch.testing.assert_close(lp[:, 0, 1].exp(), expected)
    torch.testing.assert_close(trajectory_kl(lp, lp), torch.zeros(len(x.tool)))
    ref = lp.clone()
    ref[:, 1:] = -torch.log(torch.tensor(3.0))
    assert torch.all(trajectory_kl(lp, ref) > 0)


def test_two_epochs_and_peft_reference():
    torch.set_num_threads(2)
    solver = Solver("tiny", "cpu", 0.05, 33, 6, epochs=2, kl_coef=0.02)
    x = solver.inputs(make_trips("train", 4))
    with torch.no_grad():
        lp = solver.logp(x)
        batch = sample(lp, x.valid, 16, 45)
    metrics = solver.update(x, batch, "B")
    assert metrics["reference_kl"] > 0
    assert metrics["optimizer_steps"] == 2
    assert all(v["step"] == 2 for v in solver.optim.state.values())
    with torch.no_grad(), solver.net.disable_adapter():
        torch.testing.assert_close(solver.logp(x), lp)


def test_equal_budget_counts_optimizer_steps_and_fresh_questions(tmp_path):
    def run_case(method):
        folder = tmp_path / method
        args = parser().parse_args(
            [
                "--out",
                str(folder),
                "--method",
                method,
                "--windows",
                "1",
                "--every",
                "2",
                "--rounds",
                "3",
                "--repeats",
                "1",
                "--batch",
                "3",
                "--eval-size",
                "4",
                "--epochs",
                "2",
                "--kl-coef",
                "0.01",
                "--matched",
                "--snapshot-every",
                "3",
            ]
        )
        summary = run(args)
        ids = [
            route
            for row in (folder / "events.jsonl").read_text().splitlines()
            for batch in json.loads(row)["route_ids"]
            for route in batch
        ]
        assert summary["training_pool"] >= 2000
        assert len(ids) == len(set(ids)) == summary["mainline_tasks"]
        assert (folder / "snapshots/round-00003/solver/model.safetensors").exists()
        return summary, ids

    history, ids = run_case("history")
    equal, other = run_case("equal_budget")
    assert history["norm_control"] == "parameters_only"
    assert ids == other[: len(ids)]
    assert history["optimizer_steps"] == equal["main_steps"] == (3 + 2 * 6) * 2
    assert history["trajectory_uses"] == equal["trajectory_uses"] == 30 * 3 * 8
    assert equal["sampled_trajectories"] == 15 * 3 * 8
    assert equal["fork_steps"] == 0 and set(equal["schedule"]) == {"equal"}


def test_frozen_selector_on_unshifted_tasks(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    selector = Selector(7, min_labels=2)
    for i, rule in enumerate(("A", "B")):
        selector.learn([float(i)] * len(FEATURES), rule)
    selector.save(source / "selector.safetensors")
    metadata = dict(
        target=False, method="history", features=FEATURES, selector_updates=selector.updates
    )
    (source / "summary.json").write_text(json.dumps(metadata))
    args = parser().parse_args(
        [
            "--source",
            str(source),
            "--out",
            str(tmp_path / "transfer"),
            "--rounds",
            "1",
            "--windows",
            "1",
            "--eval-size",
            "2",
        ]
    )
    result = run(args)
    assert not result["target"] and result["frozen"]
    assert result["fork_steps"] == result["selector_updates"] == 0
