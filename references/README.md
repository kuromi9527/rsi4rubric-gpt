# 论文与技术报告阅读指南

[完整索引](index_gpt.md) · [GitHub 地址](github_repos.txt) · [结构化资料](references.json) · [PDF 来源及许可](papers/README.md) · [BibTeX](papers_gpt.bib) · [回到实验](../README.md)

## 先读哪几篇

**先读 DERL，再读 AMARIS。** 两篇分别回答如何评价奖励修改、如何利用过去的经验。读完后，可以用本项目的配对试训和历史消融检验一个更具体的问题——在同一个训练起点，过去修改奖励后的实际收益，能否帮助选择下一轮的评分权重？

| 问题 | 推荐材料 | 对照本仓库 |
|---|---|---|
| 如何衡量改奖励是否有用？ | [DERL §3](https://arxiv.org/html/2512.13399v4#S3) · [多分支实现](https://github.com/sitaocheng/DERL/blob/a9cc7e6d78e779a879fca6acf49095f42b906389/grpo_coordinator_population.py) | [experiment_gpt.py](../rubric_gpt/experiment_gpt.py) 从同一状态试训，再恢复主线。已有工作也会用真实更新后的效果评价奖励，因此这一点本身不能作为首创依据。 |
| 历史信息有没有增益？ | [AMARIS](papers/AMARIS.pdf) · [EvoRS §4.3](https://arxiv.org/abs/2609.12459) | [controller_gpt.py](../rubric_gpt/controller_gpt.py) 对比 history、current、shuffle。区分重放轨迹评分和记录试训后的效果。 |
| 怎样定义和更新评分项？ | [Rubrics as Rewards](papers/Rubrics-as-Rewards.pdf) · [MetaRubric](papers/MetaRubric.pdf) · [EvoRubric](https://arxiv.org/abs/2605.29847) | [travel_gpt.py](../rubric_gpt/travel_gpt.py) 固定判定条件，只改变权重。开放文本修订需要单独实验。 |
| 如何排除奖励尺度的干扰？ | [DeepSeekMath 技术报告](https://arxiv.org/abs/2402.03300) · [GDPO](papers/GDPO.pdf) | [grpo_gpt.py](../rubric_gpt/grpo_gpt.py) 核对组内归一化，结合步长匹配检查效果变化。GDPO 的分项归一化可作为扩展对照。 |
| 如何学习二选一偏好？ | [DPO](papers/DPO.pdf) · [作者实现](https://github.com/eric-mitchell/direct-preference-optimization) | [dpo_gpt.py](../rubric_gpt/dpo_gpt.py) 与选择器一起使用。动作是两套规则，参考分布固定为均匀分布。 |
| 如何走向真实工具任务？ | [CM2](papers/CM2.pdf) · [TravelPlanner](https://arxiv.org/abs/2402.01622) · [HarnessRL](https://arxiv.org/abs/2610.26426) | [基线和数据集手册](../docs/benchmarks_gpt.md) 列出各自的训练入口和评测限制。当前双决策任务只用于验证机制。 |

## 后训练技术报告

阅读 [Tülu 3](papers/Tulu3.pdf) 时，可以结合 [Open Instruct](https://github.com/allenai/open-instruct) 追踪数据筛选、偏好优化和可验证奖励训练。实验记录应分开列出样本来源、选择奖励使用的开发集和最终测试集，方便判断收益来自数据还是更新规则。

## 在另一台机器上阅读

普通 `git clone` 会取回 [papers](papers/) 中的原文。文件保持原样，作者、版本和各自的开放许可列在[来源说明](papers/README.md)。在 Linux 下可从仓库根目录校验。

```bash
(cd references/papers && sha256sum -c SHA256SUMS)
```

另有几篇直接从 arXiv 取阅，以下命令仅下载到本地忽略目录。也可以直接打开完整索引中的 PDF 链接。

```bash
mkdir -p artifacts/reading
curl -fL --retry 3 https://arxiv.org/pdf/2512.13399v4 -o artifacts/reading/DERL-v4.pdf
curl -fL --retry 3 https://arxiv.org/pdf/2609.12459 -o artifacts/reading/EvoRS.pdf
curl -fL --retry 3 https://arxiv.org/pdf/2402.03300 -o artifacts/reading/DeepSeekMath.pdf
curl -fL --retry 3 https://arxiv.org/pdf/2605.29847 -o artifacts/reading/EvoRubric.pdf
curl -fL --retry 3 https://arxiv.org/pdf/2610.26426 -o artifacts/reading/HarnessRL.pdf
```

## 如何使用索引

- [完整索引](index_gpt.md) 涵盖 43 个仓库的 70 个源码或配置文件入口，以及 33 条补充资料。部分工作只有项目主页，未确认可复现。G–I 组另列检索时未发布、待核实或已撤稿的条目。
- [references.json](references.json) 便于按标题、论文号或文件路径检索。文件哈希对应核查时的内容。[实际运行清单](../scripts/assets_gpt.json) 单独固定下载器采用的仓库提交与模型版本。
- [代码来源与改动](../THIRD_PARTY.md) 列明直接改编的函数。阅读清单的范围更广，包含相关工作、后续对照和工程参考。
