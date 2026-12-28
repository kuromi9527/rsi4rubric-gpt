# Reused code and upstream references

This project includes small, modified source excerpts. The upstream Apache License 2.0 text accompanies them in [LICENSES/Apache-2.0.txt](LICENSES/Apache-2.0.txt). These notices cover the identified upstream portions. No third-party model weights or benchmark data are redistributed.

## Copied and adapted

| Local file | Upstream at the revision read | Changes |
|---|---|---|
| [grpo_gpt.py](rubric_gpt/grpo_gpt.py) | [sitaocheng/DERL, verl/trainer/ppo/core_algos.py](https://github.com/sitaocheng/DERL/blob/a9cc7e6d78e779a879fca6acf49095f42b906389/verl/trainer/ppo/core_algos.py) · [license](https://github.com/sitaocheng/DERL/blob/a9cc7e6d78e779a879fca6acf49095f42b906389/LICENSE) | Adapted `compute_grpo_outcome_advantage` and `compute_policy_loss`. Preserved copyright headers. Removed distributed registrations, added validation for group size, replaced CPU list conversion with device-safe stacking, and specialized reduction to masked token mean. |
| [dpo_gpt.py](rubric_gpt/dpo_gpt.py) | [eric-mitchell/direct-preference-optimization, trainers.py](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/trainers.py) · [license](https://github.com/eric-mitchell/direct-preference-optimization/blob/f8b8c0f49dc92a430bae41585f9d467d3618fe2f/LICENSE) | Extracted the authors’ `preference_loss` and updated type hints and formatting. The editor uses log probabilities of complete edit strings and the adapter-disabled base as a frozen reference. The diagnostic selector uses binary cross-entropy. |

## Algorithm and engineering references

- [DERL §3](https://arxiv.org/html/2512.13399v4#S3) and its [population coordinator](https://github.com/sitaocheng/DERL/blob/a9cc7e6d78e779a879fca6acf49095f42b906389/grpo_coordinator_population.py) motivate common-start policy trials and post-update validation. This implementation restores the parent and trains it afresh. It never promotes a child.
- [LLM-ALSO](https://arxiv.org/abs/2605.29293) and [stage-conditioned branching](https://github.com/xcGH-stu/adaptive-marl-signals/blob/f84987a11eb3a6b8315eab0a33d91fac72685288/src/workflows/stage_conditioned_branching.py) motivate intermittent trials. The language model compares a proposed rubric edit with keeping the current version. Only the diagnostic pipeline uses A/B.
- [AMARIS](https://arxiv.org/abs/2605.18592) motivates controlling for memory. Here the selector receives numeric summaries of previous changes on a separate probe split. It uses no retrieval model.
- [DPO](https://arxiv.org/abs/2305.18290), [DeepSeekMath](https://arxiv.org/abs/2402.03300), [verl](https://github.com/verl-project/verl) and [PEFT](https://github.com/huggingface/peft) inform the optimization and LoRA setup. [Qwen3](https://huggingface.co/docs/transformers/en/model_doc/qwen3) uses dense `Qwen3ForCausalLM` and separate query/value LoRA adapters.
- [TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner/blob/98f73a461676cec96ee24eaf28476e6a0e5bf91e/evaluation/hard_constraint.py) motivates programmatic checks. The diagnostic timetables are synthetic. The multi-turn environment optionally uses [flight rows](https://huggingface.co/datasets/xxwu/Agent-STAR-TravelDatabase/tree/985c8c7ba3e6beb986b3b0a55a2b064d18f2e68e) or [τ² catalogue data](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains). Tasks, actions and rewards are local adaptations. No official benchmark scores are produced.
- [Versioned resource manifest](scripts/assets_gpt.json) and [benchmark guide](docs/benchmarks_gpt.md) list additional optional sources. Each retains its own terms. The downloader checks out upstream code without executing any external training scripts.
