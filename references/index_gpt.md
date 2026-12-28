# 论文、技术报告与代码索引

按研究问题整理的 43 个仓库、70 个文件入口和 33 条补充资料。记录日期为 2026-12-28 UTC。文献中包含预印本、项目文档和仅有线索的工作。标有“作者标注”的会议状态沿用作者说明，未单独核实。仓库分支和项目发布状态可能变化。

[推荐阅读及本地 PDF](README.md) · [仓库地址清单](github_repos.txt) · [题名和文件哈希](references.json) · [实际下载版本](../scripts/assets_gpt.json) · [基线与评测](../docs/benchmarks_gpt.md)

编号 A–F 列出代码和配置入口。G–I 收录其他论文和项目线索。文件链接指向上游分支，具体实验请记录使用的提交。仓库可访问不能证明已复现论文结果。

## A　挑选奖励与真实更新后的收益

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **A01**　[DERL](https://arxiv.org/abs/2512.13399v4)<br>预印本 · v4 | [sitaocheng/DERL](https://github.com/sitaocheng/DERL)<br>[grpo_coordinator_population.py](https://github.com/sitaocheng/DERL/blob/main/grpo_coordinator_population.py) · [ray_trainer.py](https://github.com/sitaocheng/DERL/blob/main/verl/trainer/ppo/ray_trainer.py) · [meta_reward_grpo.py](https://github.com/sitaocheng/DERL/blob/main/verl/utils/reward_score/meta_reward_grpo.py) · [eval_vllm.py](https://github.com/sitaocheng/DERL/blob/main/eval_vllm.py) · [run_qwen2_5_3b_llm_math_meta_llm_rl_population.sh](https://github.com/sitaocheng/DERL/blob/main/examples/grpo_trainer/run_qwen2_5_3b_llm_math_meta_llm_rl_population.sh)<br>[arXiv PDF](https://arxiv.org/pdf/2512.13399v4) | 先读多分支调度、内层奖励组合及外层更新。对照逐轮继承赢家和重新训练时复用奖励序列。示例脚本是数学任务，旅行工具需适配。 |
| **A02**　[LLM-ALSO](https://arxiv.org/abs/2605.29293)<br>预印本 | [xcGH-stu/adaptive-marl-signals](https://github.com/xcGH-stu/adaptive-marl-signals)<br>[stage_conditioned_branching.py](https://github.com/xcGH-stu/adaptive-marl-signals/blob/main/src/workflows/stage_conditioned_branching.py) · [branch_critic_patch.py](https://github.com/xcGH-stu/adaptive-marl-signals/blob/main/src/workflows/branch_critic_patch.py)<br>[arXiv PDF](https://arxiv.org/pdf/2605.29293) | 借鉴按阶段从快照分叉、验证候选后再修改信号的流程。实验对象是协作多智能体，不能直接套用语言模型的开销结论。 |
| **A03**　[ORSO](https://arxiv.org/abs/2410.13837)<br>预印本入口 | [Improbable-AI/orso](https://github.com/Improbable-AI/orso)<br>[train_orso_budget.py](https://github.com/Improbable-AI/orso/blob/main/src/train_orso_budget.py) · [schedulers.py](https://github.com/Improbable-AI/orso/blob/main/src/utils/schedulers.py)<br>[arXiv PDF](https://arxiv.org/pdf/2410.13837) | 实现有试训预算的在线选择基线。按候选消耗的训练步和评估次数记账。 |
| **A04**　[Eureka](https://arxiv.org/abs/2310.12931)<br>ICLR 2024 · 作者标注 | [eureka-research/Eureka](https://github.com/eureka-research/Eureka)<br>[eureka.py](https://github.com/eureka-research/Eureka/blob/main/eureka/eureka.py)<br>[arXiv PDF](https://arxiv.org/pdf/2310.12931) | 读候选奖励代码生成、训练反馈和迭代筛选。借鉴搜索基线，忽略机器人专用依赖。 |
| **A05**　[TAC](https://arxiv.org/abs/2606.25178)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/153605) | [YangYongJin/transfer-aware-curriculum](https://github.com/YangYongJin/transfer-aware-curriculum)<br>[transfer_metrics.py](https://github.com/YangYongJin/transfer-aware-curriculum/blob/master/verl/utils/auto_curriculum/transfer_metrics.py) · [priority.py](https://github.com/YangYongJin/transfer-aware-curriculum/blob/master/verl/utils/auto_curriculum/priority.py)<br>[arXiv PDF](https://arxiv.org/pdf/2606.25178) | 用梯度对齐近似迁移收益。原实现选训练域，改为给候选权重排序需单独验证。 |
| **A06**　[OptimSyn](https://arxiv.org/abs/2604.00536)<br>ICLR 2026 · 作者标注 | [FanZT6/OptimSyn](https://github.com/FanZT6/OptimSyn)<br>[collect_grad_reps.py](https://github.com/FanZT6/OptimSyn/blob/main/training/influence/collect_grad_reps.py) · [optimizer_batch_med.py](https://github.com/FanZT6/OptimSyn/blob/main/training/influence/optimizer_batch_med.py)<br>[arXiv PDF](https://arxiv.org/pdf/2604.00536) | 对照基于影响估计的低成本方案。原问题是合成数据的生成与筛选。 |
| **A07**　[When Errors Can Be Beneficial](https://arxiv.org/abs/2604.25872)<br>ICLR 2027 · 作者标注 | [princeton-pli/imperfect-rewards](https://github.com/princeton-pli/imperfect-rewards)<br>[accuracy.py](https://github.com/princeton-pli/imperfect-rewards/blob/main/imperfect_rewards/src/imperfect_rewards/metrics/accuracy.py)<br>[arXiv PDF](https://arxiv.org/pdf/2604.25872) | 研究得分准确性与策略改进为何可能分离。借用准确率度量，另算分叉后的泛化差。 |

## B　评分项生成、修订与防刷分

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **B01**　[MetaRubric](https://arxiv.org/abs/2610.02824)<br>预印本 | [metarubric/metarubric](https://github.com/metarubric/metarubric)<br>[run_segment.sh](https://github.com/metarubric/metarubric/blob/main/scripts/run_segment.sh) · [outer_boundary.py](https://github.com/metarubric/metarubric/blob/main/scripts/outer_boundary.py) · [weights.py](https://github.com/metarubric/metarubric/blob/main/src/metarubrics/weights.py) · [revisions.py](https://github.com/metarubric/metarubric/blob/main/src/metarubrics/revisions.py)<br>[OpenReview](https://openreview.net/forum?id=teQ0g1nExw)<br>[arXiv PDF](https://arxiv.org/pdf/2610.02824) | 读分段训练、权重更新与文本修订。优先借用版本记录，先关掉文本和裁判变化。 |
| **B02**　[RRI](https://arxiv.org/abs/2610.21040)<br>预印本 | [DDVD233/RRI](https://github.com/DDVD233/RRI)<br>[rri_pipeline.sh](https://github.com/DDVD233/RRI/blob/main/scripts/self_evolving/train/rri_pipeline.sh) · [run_rri.sh](https://github.com/DDVD233/RRI/blob/main/scripts/self_evolving/train/run_rri.sh) · [reward_evolution.py](https://github.com/DDVD233/RRI/blob/main/verl/utils/reward_score/reward_evolution.py) · [preprocess_healthbench_professional.py](https://github.com/DDVD233/RRI/blob/main/scripts/self_evolving/eval/preprocess_healthbench_professional.py)<br>[arXiv PDF](https://arxiv.org/pdf/2610.21040) | 读攻击、修订到元提示词更新的串联。比较修补漏洞和真实训练后收益这两种反馈。区分 HealthBench Professional 与普通版。 |
| **B03**　[ARISE-RL](https://arxiv.org/abs/2609.01058)<br>ICLR 2027 · 作者标注 | [Alibaba-NLP/qqr](https://github.com/Alibaba-NLP/qqr)<br>[run-qwen3.5-9B.sh](https://github.com/Alibaba-NLP/qqr/blob/main/scripts/arise_rl_generator/travel/run-qwen3.5-9B.sh) · [run-qwen3.5-9B.sh](https://github.com/Alibaba-NLP/qqr/blob/main/scripts/arise_rl_solver/travel/run-qwen3.5-9B.sh)<br>[OpenReview](https://openreview.net/forum?id=NGw5SOukHy)<br>[arXiv PDF](https://arxiv.org/pdf/2609.01058) | 旅行场景的两套启动配置，观察工具反馈如何进入生成器和解题器。依赖 slime、数据与服务，先固定题目。 |
| **B04**　[EvoRubrics（复数）](https://arxiv.org/abs/2606.23038)<br>[Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.2273/) | [huangbaixiang100/EvoRubrics](https://github.com/huangbaixiang100/EvoRubrics)<br>[run_unified_self_supervise.sh](https://github.com/huangbaixiang100/EvoRubrics/blob/main/scripts/run_unified_self_supervise.sh) · [llm_evaluator.py](https://github.com/huangbaixiang100/EvoRubrics/blob/main/evorubric-main/llm_evaluator.py)<br>[arXiv PDF](https://arxiv.org/pdf/2606.23038) | 读联合训练脚本和评审调用。复现时与单数 EvoRubric 分开命名。 |
| **B05**　[ProRubric](https://arxiv.org/abs/2609.38847)<br>ICLR 2027 · 作者标注 | [Estrellajer/ProRubric](https://github.com/Estrellajer/ProRubric)<br>[rubric_judge.py](https://github.com/Estrellajer/ProRubric/blob/main/reward/rubric_judge.py) · [generate_dimensions.py](https://github.com/Estrellajer/ProRubric/blob/main/generate/generate_dimensions.py) · [smoke.py](https://github.com/Estrellajer/ProRubric/blob/main/smoke.py)<br>[arXiv PDF](https://arxiv.org/pdf/2609.38847) | 对照逐项相加与协议级聚合，检查堆满容易项能否掩盖关键失败。 |
| **B06**　[CHERRL](https://arxiv.org/abs/2606.04923)<br>预印本 | [THUAIS-Lab/CHERRL](https://github.com/THUAIS-Lab/CHERRL)<br>[judge_ensemble.py](https://github.com/THUAIS-Lab/CHERRL/blob/main/verl/utils/reward_score/judge_ensemble.py) · [README.md](https://github.com/THUAIS-Lab/CHERRL/blob/main/detection/README.md)<br>[arXiv PDF](https://arxiv.org/pdf/2606.04923) | 用多裁判分歧检查训练打分的漏洞。第二个入口为检测说明。 |
| **B07**　[ARCO](https://arxiv.org/abs/2606.21262)<br>预印本 | [zihangtian/ARCO](https://github.com/zihangtian/ARCO)<br>[rl_train.py](https://github.com/zihangtian/ARCO/blob/main/scripts/rl_train.py) · [dual_head_mu.py](https://github.com/zihangtian/ARCO/blob/main/src/training/dual_head_mu.py)<br>[arXiv PDF](https://arxiv.org/pdf/2606.21262) | 多步智能体的自适应评分。可用来研究中间动作与整条轨迹的信用分配。 |
| **B08**　[Skill Self-Play](https://arxiv.org/abs/2607.22529)<br>预印本 | [Qwen-Applications/skill-self-play](https://github.com/Qwen-Applications/skill-self-play)<br>[train-tool-call-skill-qwen3-4b.sh](https://github.com/Qwen-Applications/skill-self-play/blob/main/train-tool-call-skill-qwen3-4b.sh)<br>[arXiv PDF](https://arxiv.org/pdf/2607.22529) | 工具调用技能与评分的共同演化。该仓库对应 Skill Self-Play，另见 H06 的 DecoEvo。 |

## C　多轮工具、奖励聚合与自我改进

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **C01**　[CM2](https://arxiv.org/abs/2602.12268)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/152001) | [namezhenzhang/CM2-RLCR-Tool-Agent](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent)<br>[run.sh](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent/blob/main/pipeline/run.sh)<br>[arXiv PDF](https://arxiv.org/pdf/2602.12268) | 借用多轮工具调用 checklist 和训练入口。评测脚本发布状态需另外核对，不能据此宣称已跑通全套。 |
| **C02**　[ToolRL](https://arxiv.org/abs/2504.13958)<br>[NeurIPS 2025](https://papers.neurips.cc/paper_files/paper/2025/hash/97c5b2707228e7e3fb67e4ecc2e0e607-Abstract-Conference.html) | [qiancheng0/ToolRL](https://github.com/qiancheng0/ToolRL)<br>[train_grpo.sh](https://github.com/qiancheng0/ToolRL/blob/main/train_grpo.sh)<br>[arXiv PDF](https://arxiv.org/pdf/2504.13958) | 构建固定工具调用奖励的 GRPO 对照，单独检查格式、参数和执行结果。 |
| **C03**　[GDPO](https://arxiv.org/abs/2601.05242)<br>[ICML 2026 · NVIDIA 技术报告](https://proceedings.mlr.press/v306/liu26aa.html) | [NVlabs/GDPO](https://github.com/NVlabs/GDPO)<br>[ray_trainer.py](https://github.com/NVlabs/GDPO/blob/main/verl-GDPO/verl/trainer/ppo/ray_trainer.py) · [grpo_trainer.py](https://github.com/NVlabs/GDPO/blob/main/trl-GDPO/trl-0.18.0-gdpo/trl/trainer/grpo_trainer.py)<br>[arXiv PDF](https://arxiv.org/pdf/2601.05242) | 对比先分项标准化再聚合与先聚合再标准化，排除奖励尺度造成的假收益。 |
| **C04**　[CorrGRPO](https://arxiv.org/abs/2609.36820)<br>预印本 | [HKUST-KnowComp/CorrGRPO](https://github.com/HKUST-KnowComp/CorrGRPO)<br>[core_algos.py](https://github.com/HKUST-KnowComp/CorrGRPO/blob/main/verl/trainer/ppo/core_algos.py)<br>[arXiv PDF](https://arxiv.org/pdf/2609.36820) | 记录评分项相关性，检查重复的奖励项是否被隐式加权。 |
| **C05**　[PRIME](https://arxiv.org/abs/2502.01456)<br>技术报告 | [PRIME-RL/PRIME](https://github.com/PRIME-RL/PRIME)<br>[core_algos.py](https://github.com/PRIME-RL/PRIME/blob/main/training/verl/trainer/ppo/core_algos.py)<br>[arXiv PDF](https://arxiv.org/pdf/2502.01456) | 对照隐式过程奖励与显式评分项，检查过程信号怎样进入策略优势。 |
| **C06**　[SPPO](https://arxiv.org/abs/2604.08865)<br>ACL 2026 · 作者标注 | [sustech-nlp/SPPO](https://github.com/sustech-nlp/SPPO)<br>[run_R1-7B_DAPO_SEQUENCE.sh](https://github.com/sustech-nlp/SPPO/blob/main/run_scripts/run_R1-7B_DAPO_SEQUENCE.sh)<br>[arXiv PDF](https://arxiv.org/pdf/2604.08865) | 长推理的序列级更新配置。适合在轨迹长度差异很大时做额外控制。 |
| **C07**　[Hyperagents](https://arxiv.org/abs/2603.19461)<br>技术报告 | [facebookresearch/HyperAgents](https://github.com/facebookresearch/HyperAgents)<br>[meta_agent.py](https://github.com/facebookresearch/HyperAgents/blob/main/meta_agent.py) · [generate_loop.py](https://github.com/facebookresearch/HyperAgents/blob/main/generate_loop.py)<br>[arXiv PDF](https://arxiv.org/pdf/2603.19461) | 拆开执行任务和修改改进过程这两层。为 RSI 设计同起点、替换改进器的测试。 |
| **C08**　[GEPA](https://arxiv.org/abs/2507.19457)<br>ICLR 2026 Oral · 作者标注 | [gepa-ai/gepa](https://github.com/gepa-ai/gepa)<br>[engine.py](https://github.com/gepa-ai/gepa/blob/main/src/gepa/core/engine.py)<br>[arXiv PDF](https://arxiv.org/pdf/2507.19457) | 给文本改写阶段提供无需训练生成器参数的搜索基线，按实际调用数对齐预算。 |

## D　任务环境与独立评测

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **D01**　[TravelPlanner](https://arxiv.org/abs/2402.01622)<br>[ICML 2024](https://proceedings.mlr.press/v235/xie24j.html) | [OSU-NLP-Group/TravelPlanner](https://github.com/OSU-NLP-Group/TravelPlanner)<br>[hard_constraint.py](https://github.com/OSU-NLP-Group/TravelPlanner/blob/main/evaluation/hard_constraint.py) · [eval.py](https://github.com/OSU-NLP-Group/TravelPlanner/blob/main/evaluation/eval.py)<br>[arXiv PDF](https://arxiv.org/pdf/2402.01622) | 先借鉴硬约束和评测字段。固定工具快照，另造训练题，公开测试题不用于选奖励。 |
| **D02**　[BFCL / Gorilla](https://proceedings.mlr.press/v267/patil25a.html)<br>ICML 2025 | [ShishirPatil/gorilla](https://github.com/ShishirPatil/gorilla)<br>[eval_runner.py](https://github.com/ShishirPatil/gorilla/blob/main/berkeley-function-call-leaderboard/bfcl_eval/eval_checker/eval_runner.py) | 读函数调用和多轮评测调度。论文对应 BFCL 系列，V4 需另对照榜单与包版本。 |
| **D03**　[τ²-bench](https://arxiv.org/abs/2506.07982)<br>论文 | [sierra-research/tau2-bench](https://github.com/sierra-research/tau2-bench)<br>[run.py](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/run.py) · [evaluator.py](https://github.com/sierra-research/tau2-bench/blob/main/src/tau2/evaluator/evaluator.py)<br>[arXiv PDF](https://arxiv.org/pdf/2506.07982) | 从多轮交互后的环境状态核对成败。记录模拟用户、随机种子及数据版本。 |
| **D04**　[HealthBench](https://openai.com/index/healthbench/)<br>OpenAI 技术报告 | [openai/simple-evals](https://github.com/openai/simple-evals)<br>[healthbench_eval.py](https://github.com/openai/simple-evals/blob/main/healthbench_eval.py) | 官方历史评测入口。仓库已停止常规更新，保留这一实现。用独立裁判复核开放题。 |

## E　代码生成、修复与测试数据

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **E01**　[Code-A1](https://arxiv.org/abs/2603.15611)<br>预印本 | [ZJU-REAL/Code-A1](https://github.com/ZJU-REAL/Code-A1)<br>[reward.py](https://github.com/ZJU-REAL/Code-A1/blob/main/Code-A1/code/rl/reward.py)<br>[arXiv PDF](https://arxiv.org/pdf/2603.15611) | 读解题模型与生成测试模型的奖励。把可见测试、生成测试和最终隐藏测试分开。 |
| **E02**　[SWE-smith](https://arxiv.org/abs/2504.21798)<br>NeurIPS 2025 D&B · 作者标注 | [SWE-bench/SWE-smith](https://github.com/SWE-bench/SWE-smith)<br>[eval.py](https://github.com/SWE-bench/SWE-smith/blob/main/swesmith/harness/eval.py)<br>[arXiv PDF](https://arxiv.org/pdf/2504.21798) | 参考合成仓库级修复任务和执行判分。按仓库划分数据，排除同源补丁泄漏。 |
| **E03**　[SWE-bench](https://arxiv.org/abs/2310.06770)<br>ICLR 2024 · 作者标注 | [SWE-bench/SWE-bench](https://github.com/SWE-bench/SWE-bench)<br>[run_evaluation.py](https://github.com/SWE-bench/SWE-bench/blob/main/swebench/harness/run_evaluation.py)<br>[arXiv PDF](https://arxiv.org/pdf/2310.06770) | 用隔离环境运行修复评估，分开统计原有用例回归和新失败用例修复。 |
| **E04**　[SWE-Gym](https://arxiv.org/abs/2412.21139)<br>[ICML 2025](https://proceedings.mlr.press/v267/pan25g.html) | [SWE-Gym/SWE-Gym](https://github.com/SWE-Gym/SWE-Gym)<br>[train_unsloth_qwen25coder_32b_verifier.py](https://github.com/SWE-Gym/SWE-Gym/blob/main/scripts/training/openhands/train_unsloth_qwen25coder_32b_verifier.py)<br>[arXiv PDF](https://arxiv.org/pdf/2412.21139) | 训练独立验证器的入口。可对照“验证器选得准”和“奖励教得好”。 |
| **E05**　[SWE-agent](https://arxiv.org/abs/2405.15793)<br>[NeurIPS 2024](https://proceedings.neurips.cc/paper_files/paper/2024/hash/5a7c947568c1b1328ccc5230172e1e7c-Abstract-Conference.html) | [SWE-agent/SWE-agent](https://github.com/SWE-agent/SWE-agent)<br>[agents.py](https://github.com/SWE-agent/SWE-agent/blob/main/sweagent/agent/agents.py)<br>[arXiv PDF](https://arxiv.org/pdf/2405.15793) | 记录动作、工具观察和停止条件，分析长程执行中的分步失败。 |
| **E06**　[EvalPlus](https://arxiv.org/abs/2305.01210)<br>NeurIPS 2023 · 作者标注 | [evalplus/evalplus](https://github.com/evalplus/evalplus)<br>[evaluate.py](https://github.com/evalplus/evalplus/blob/master/evalplus/evaluate.py)<br>[arXiv PDF](https://arxiv.org/pdf/2305.01210) | 用扩展用例揭示只过弱测试的行为。适合仓库级实验前做轻量验证。 |

## F　训练框架、断点和双适配器

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **F01**　[verl / HybridFlow](https://arxiv.org/abs/2409.19256)<br>EuroSys · 作者标注 | [verl-project/verl](https://github.com/verl-project/verl)<br>[core_algos.py](https://github.com/verl-project/verl/blob/main/verl/trainer/ppo/core_algos.py) · [checkpoint_manager.py](https://github.com/verl-project/verl/blob/main/verl/workers/engine/checkpoint_manager.py)<br>[arXiv PDF](https://arxiv.org/pdf/2409.19256) | 优先读组内优势和状态快照。恢复后要实测优化器、调度器和采样状态是否齐全。旧地址为 volcengine/verl。 |
| **F02**　[DAPO](https://arxiv.org/abs/2503.14476)<br>[NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4277440d50f1f15d2cb4c14f7e0c0d2-Abstract-Conference.html) | [verl-project/verl-recipe](https://github.com/verl-project/verl-recipe)<br>[dapo_ray_trainer.py](https://github.com/verl-project/verl-recipe/blob/main/dapo/dapo_ray_trainer.py)<br>[arXiv PDF](https://arxiv.org/pdf/2503.14476) | 查看动态采样和训练循环。首次配对保持样本集合一致，避免因过滤不同引入混杂。 |
| **F03**　[OpenRLHF](https://aclanthology.org/2025.emnlp-demos.48/)<br>EMNLP 2025 系统演示 | [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF)<br>[train_reinforce_k_ray_agent_async.sh](https://github.com/OpenRLHF/OpenRLHF/blob/main/examples/scripts/train_reinforce_k_ray_agent_async.sh) | 参考异步 Agent 训练的服务和资源分配。首个实验可保持同步。 |
| **F04**　slime<br>工程文档 | [THUDM/slime](https://github.com/THUDM/slime)<br>[train.py](https://github.com/THUDM/slime/blob/main/train.py) · [sglang_rollout.py](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py) | ARISE-RL 的训练依赖。检查任务调度、采样与模型权重同步。 |
| **F05**　[Tülu 3 / Open Instruct](https://arxiv.org/abs/2411.15124)<br>技术报告 | [allenai/open-instruct](https://github.com/allenai/open-instruct)<br>[grpo.py](https://github.com/allenai/open-instruct/blob/main/open_instruct/grpo.py)<br>[arXiv PDF](https://arxiv.org/pdf/2411.15124) | 读开源后训练工程中的 GRPO 实现。当前脚本独立演进，复刻原报告需锁定历史版本。 |
| **F06**　[Agent Lightning](https://arxiv.org/abs/2508.03680)<br>论文与技术报告 | [microsoft/agent-lightning](https://github.com/microsoft/agent-lightning)<br>[trainer.py](https://github.com/microsoft/agent-lightning/blob/main/agentlightning/verl/trainer.py)<br>[arXiv PDF](https://arxiv.org/pdf/2508.03680) | 参考 Agent 执行与 RL 训练的接口，让旅行和代码两种任务复用轨迹格式。 |
| **F07**　[LoRA](https://arxiv.org/abs/2106.09685)<br>[ICLR 2022](https://openreview.net/pdf?id=nZeVKeeFYf9) | [microsoft/LoRA](https://github.com/microsoft/LoRA)<br>[layers.py](https://github.com/microsoft/LoRA/blob/main/loralib/layers.py)<br>[arXiv PDF](https://arxiv.org/pdf/2106.09685) | 追踪哪些参数真正被更新，检查合并权重后分支是否还独立。 |
| **F08**　PEFT<br>工程文档 | [huggingface/peft](https://github.com/huggingface/peft)<br>[peft_model.py](https://github.com/huggingface/peft/blob/main/src/peft/peft_model.py) | 管理 Solver 与 Generator 两套适配器。每次切换后断言可训练参数和优化器分组。 |
| **F09**　TRL<br>工程文档 | [huggingface/trl](https://github.com/huggingface/trl)<br>[grpo_trainer.py](https://github.com/huggingface/trl/blob/main/trl/trainer/grpo_trainer.py) · [dpo_trainer.py](https://github.com/huggingface/trl/blob/main/trl/trainer/dpo_trainer.py) | 小模型原型可读两条训练接口。配对试训、偏好去噪和主线恢复要自行实现。 |
| **F10**　[NeMo RL](https://docs.nvidia.com/nemo/rl/latest/index.html)<br>NVIDIA 工程文档 | [NVIDIA-NeMo/RL](https://github.com/NVIDIA-NeMo/RL)<br>[grpo.py](https://github.com/NVIDIA-NeMo/RL/blob/main/nemo_rl/algorithms/grpo.py) | 作为另一份 GRPO 实现交叉检查归一化、批次切分与日志定义。 |

## G　有项目线索，代码发布或访问受限

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **G01**　[HarnessRL](https://arxiv.org/abs/2610.26426)<br>ICLR 2027 · 作者标注 | [项目线索](https://github.com/Tongyi-ConvAI/Qwen-Character/blob/main/HarnessRL/README.md)<br>[OpenReview](https://openreview.net/forum?id=8d1C6Gf5cl)<br>[arXiv PDF](https://arxiv.org/pdf/2610.26426) | README 写明训练及评测脚本在准备中。可按论文实现冻结策略重打分的对照，并标为适配版。 |
| **G02**　[RubricArmor](https://arxiv.org/abs/2610.05308)<br>预印本 | [项目线索](https://github.com/yhc-666/RubricArmor/blob/master/README.md)<br>[arXiv PDF](https://arxiv.org/pdf/2610.05308) | README 标明代码待发布。比较训练前攻击与修补，避免把仓库存在当作可训练的证据。 |
| **G03**　[Focal Reward](https://arxiv.org/abs/2605.26579)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150481) | [项目线索](https://github.com/Ethan-HUANG-31/Focal-Reward/blob/main/README.md)<br>[arXiv PDF](https://arxiv.org/pdf/2605.26579) | 现有论文和海报，代码栏写明待发布。按维度饱和度调权是首轮应有的适配基线。 |
| **G04**　[RLCER](https://arxiv.org/abs/2602.10885)<br>预印本 | [项目线索](https://github.com/AlphaLab-USTC/rlcer-alphalab)<br>[arXiv PDF](https://arxiv.org/pdf/2602.10885) | 仅定位到项目展示，未核实可用的训练脚本。关注推理过程中的自演化评分。 |
| **G05**　[DRACO](https://arxiv.org/abs/2609.04094)<br>预印本 | [原链接（核查时 404）](https://github.com/IBM/draco)<br>[arXiv PDF](https://arxiv.org/pdf/2609.04094) | 论文给出的链接本次返回 404。关注长程轨迹的动态评分项和信用分配。 |
| **G06**　[ErrorBook-RSI](https://arxiv.org/abs/2612.16674)<br>预印本 | [原链接（核查时 404）](https://github.com/zampttt/rsi-recursion-audit)<br>[arXiv PDF](https://arxiv.org/pdf/2612.16674) | 论文给出的链接本次返回 404。建议借鉴同起点比较，分别报告新解出和退步题目。 |
| **G07**　Awesome Rubric Rewards<br>文献导航 | [项目线索](https://github.com/chrisliu298/awesome-rubric-rewards) | 供后续跟踪，不能充当论文的训练实现。 |

## H　评分、蒸馏与泛化对照

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **H01**　[EvoRubric（单数）](https://arxiv.org/abs/2605.29847)<br>预印本 | [OpenReview](https://openreview.net/forum?id=JfJZDKKw1o)<br>[arXiv PDF](https://arxiv.org/pdf/2605.29847) | 比较评分项生成器的训练信号。EvoRubric 与 B04 的 EvoRubrics 是两项独立工作。 |
| **H02**　[POW3R](https://arxiv.org/abs/2605.20164)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/155810) | [arXiv PDF](https://arxiv.org/pdf/2605.20164) | 以当前回答的区分度调整训练权重。检验训练后的收益是否提供额外信息。 |
| **H03**　[Learning to Surpass](https://arxiv.org/abs/2612.36912)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/150337) | [arXiv PDF](https://arxiv.org/pdf/2612.36912) | 旅行任务的可行性检查与锚定反馈。独立评测设计参考。 |
| **H04**　[Reward Hacking in Rubric-Based RL](https://arxiv.org/abs/2605.12474)<br>[NeurIPS 2026](https://neurips.cc/virtual/2026/poster/154025) | [arXiv PDF](https://arxiv.org/pdf/2605.12474) | 区分裁判误判和规则遗漏。对容易得分但任务失败的样本做归因。 |
| **H05**　[Reward-Aligned Distillation](https://arxiv.org/abs/2610.14572)<br>预印本 | [OpenReview](https://openreview.net/forum?id=Mqex8gpRNi)<br>[arXiv PDF](https://arxiv.org/pdf/2610.14572) | 用更新后的效果评估蒸馏信号。比较被选择的对象和评估成本。 |
| **H06**　[DecoEvo](https://arxiv.org/abs/2607.25675)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2607.25675) | 关注解耦评分与文本演化，另见 B08。 |
| **H07**　[Meta-Rubrics](https://openreview.net/forum?id=g5tssaW2qj)<br>OpenReview 条目待核实 | 见题名链接 | 与 B01 的 MetaRubric 分列。论文内容和发表状态待核实。 |
| **H08**　[Better at Improving?](https://openreview.net/forum?id=ZMmJDeDTXk)<br>OpenReview 条目待核实 | 见题名链接 | 仅保留论坛入口。论文内容和发表状态待核实。 |

## I　补充文献与方法边界

| 工作与版本 | 原始资料及代码入口 | 阅读重点 |
|---|---|---|
| **I01**　[Rethinking Reward Model Evaluation](https://arxiv.org/abs/2410.05584)<br>ICLR 2025 Spotlight · 作者标注 | [arXiv PDF](https://arxiv.org/pdf/2410.05584) | 对照打分准确率接近的奖励模型，检查下游训练收益是否一致。 |
| **I02**　[LIRPG](https://arxiv.org/abs/1804.06459)<br>论文 | [arXiv PDF](https://arxiv.org/pdf/1804.06459) | 学习有利于外部目标的内在奖励。对照如何通过策略更新来优化训练信号。 |
| **I03**　[EvoRS](https://arxiv.org/abs/2609.12459)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2609.12459) | 第 4.3 节用同一批历史轨迹对比候选奖励系统。Solver 在整个 RL 过程中仍会更新。 |
| **I04**　[GERS](https://arxiv.org/abs/2606.16236)<br>PPSN 2026 · 作者标注 | [arXiv PDF](https://arxiv.org/pdf/2606.16236) | 双层优化用验证环境标量反馈调整训练奖励，说明泛化导向的奖励设计已有先例。 |
| **I05**　[Fast Reward Evaluation](https://arxiv.org/abs/2612.29901)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2612.29901) | 候选奖励筛选中的预算分配。可比较等额短训与提前停止。 |
| **I06**　[BOOST](https://arxiv.org/abs/2605.24743)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2605.24743) | 以真实验证任务来学习合成多轮轨迹的权重，提供数据选择的相邻方案。 |
| **I07**　[SOAR](https://arxiv.org/abs/2601.18778)<br>ICML 2026 · 作者标注 | [arXiv PDF](https://arxiv.org/pdf/2601.18778) | 用学生的进步给教学者反馈。需说明优化奖励和优化教学任务的不同。 |
| **I08**　[HMED](https://arxiv.org/abs/2610.07979)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2610.07979) | 追踪修改前后的后果，避免把起点强弱算成改进能力。 |
| **I09**　[RACE](https://arxiv.org/abs/2610.40096)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2610.40096) | 区分组内信号不足、回答坍缩及评分失效，比较何时更新评分项。 |
| **I10**　[RAR²](https://arxiv.org/abs/2611.39795)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2611.39795) | 在当前区分度以外再控制重复打分的一致性。 |
| **I11**　[Rubric Dropout](https://arxiv.org/abs/2608.11669)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2608.11669) | 低成本的防刷分对照，追踪训练裁判与外部裁判逐步分歧。 |
| **I12**　[Verifier–Truth Gap](https://arxiv.org/abs/2612.20932)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2612.20932) | 记录训练验证器通过且独立目标不通过的样本。 |
| **I13**　[What Makes a Good Rubric Reward?](https://arxiv.org/abs/2612.16829)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2612.16829) | 若切换到代码任务，优先读补丁级和轨迹级奖励在未见任务上的比较。 |
| **I14**　[A Cheap Verifier is Good Enough](https://arxiv.org/abs/2609.33467)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2609.33467) | 比较不同验证错误对策略学习的影响。 |
| **I15**　[ECHO](https://arxiv.org/abs/2601.06794)<br>[ACL 2026](https://aclanthology.org/2026.acl-long.576/) | [arXiv PDF](https://arxiv.org/pdf/2601.06794) | 对照训练中反馈过时和评审共同演化，区分裁判变化与策略变化。 |
| **I16**　[Rubrics as Rewards](https://arxiv.org/abs/2507.17746)<br>预印本 | [arXiv PDF](https://arxiv.org/pdf/2507.17746) | 开放域评分项聚合的基础阅读，适合定义固定奖励版本。 |
| **I17**　[DeepSeekMath](https://arxiv.org/abs/2402.03300)<br>技术报告 | [arXiv PDF](https://arxiv.org/pdf/2402.03300) | 回到 GRPO 的定义核对组内标准化，训练实现可参考索引中的 verl 和 TRL。 |
| **I18**　[RHyVE](https://arxiv.org/abs/2604.28056)<br>已撤稿 | [arXiv PDF](https://arxiv.org/pdf/2604.28056) | 仅作检索记录，不用来支持方法有效性、比较数字或首创性。 |
