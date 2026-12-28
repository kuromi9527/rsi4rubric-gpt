"""Exercise Qwen3.5's multimodal -> text loading and PEFT locally, with no network."""

from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast, Qwen3_5Config, Qwen3_5ForConditionalGeneration

from rubric_gpt.solver_gpt import Solver
from rubric_gpt.travel_gpt import make_trips, sample


def checkpoint(folder: Path, tied: bool):
    torch.manual_seed(8)
    config = Qwen3_5Config(
        text_config=dict(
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
            layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            tie_word_embeddings=tied,
            rope_parameters={
                "rope_type": "default",
                "rope_theta": 10000.0,
                "partial_rotary_factor": 1.0,
                "mrope_section": [2, 1, 1],
            },
        ),
        vision_config=dict(
            hidden_size=32,
            out_hidden_size=32,
            num_heads=4,
            intermediate_size=64,
            depth=1,
            num_position_embeddings=16,
        ),
        tie_word_embeddings=tied,
    )
    net = Qwen3_5ForConditionalGeneration(config)
    net.save_pretrained(folder)
    tok = Tokenizer(WordLevel({"[UNK]": 3, "0": 4, "1": 5, "2": 6, "Budget": 7}, unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]").save_pretrained(folder)
    return net.model.language_model.embed_tokens.weight.detach().clone()


@pytest.mark.parametrize("tied", [False, True])
def test_qwen_hybrid_lora(tmp_path, tied):
    torch.set_num_threads(2)
    base = tmp_path / "checkpoint"
    weights = checkpoint(base, tied)
    solver = Solver(str(base), "cpu", 0.0002, 33, 6)
    assert torch.equal(weights, solver.net.get_input_embeddings().weight)
    assert all("lora_" in name for name in solver.params)
    assert any(".in_proj_qkv." in name for name in solver.params)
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
