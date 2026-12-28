# RSI for Rubric RL

[论文与技术报告](references/README.md) · [43 个上游仓库与补充资料](references/index_gpt.md) · [基线和数据集](docs/benchmarks_gpt.md) · [代码来源](THIRD_PARTY.md)

**在相同训练起点，哪套评分权重会让模型在新任务上学得更好？** 先用 Qwen3.5-4B 在一张 H200 上验证分叉、更新与还原，再用 Qwen3.5-9B 做同条件对照。两者都用 BF16 底座、LoRA 和相同的动作空间。

这是可执行的机制实验。任务为程序生成的双决策旅行规划，改进器只选 A/B 两套权重。当前范围不含开放文本生成评分项、真实旅行 API 或完整榜单训练。外部基线、数据和各自的评估说明见 [基线与数据集手册](docs/benchmarks_gpt.md)。

## 1　准备环境

在新机器上拉取代码和随附文献。模型与数据单独下载。

```bash
git clone https://github.com/kuromi9527/rsi4rubric-gpt.git
cd rsi4rubric-gpt
```

以下命令从仓库根目录执行。建议 Linux、Python 3.12、Git 和 uv。先检查 H200 驱动与 PyTorch 能否配套。下面使用 PyTorch 2.8.0 的 CUDA 12.8 轮子。若服务器已指定容器，可沿用已验证的 PyTorch，再装其余依赖。

```bash
nvidia-smi
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e '.[dev]'
python -c 'import torch; print(torch.__version__, torch.cuda.get_device_name(0)); assert torch.cuda.is_bf16_supported()'
python -m pytest -q
export ASSETS="$PWD/artifacts"
```

只有 CPU 时，用对应的 CPU PyTorch 包，跳过 GPU 自检。下面的离线样例使用随机初始化的极小 Qwen3.5 文本模型，进行真实参数更新，供检查代码。它没有加载 4B 或 9B 权重。

```bash
python -m rubric_gpt.run_gpt --model tiny --out runs/offline \
  --windows 1 2 --rounds 4 --every 1 --repeats 2 --matched
```

## 2　单卡 H200 首测

先只下载 [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)。下载器按 [清单](scripts/assets_gpt.json) 中的指定版本取模型。支持断点续传，已有完整目录会先校验。加 `--dry-run` 可离线查看计划，`--check` 仅检查本地文件。训练子进程使用离线模式。

```bash
python scripts/download_gpt.py --root "$ASSETS" 4b
python scripts/download_gpt.py --root "$ASSETS" --check 4b
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/smoke
cat runs/smoke/4b-history-s7/summary.json
```

默认 GPU 为 0。集群已设置 `CUDA_VISIBLE_DEVICES` 时通过 `--gpus` 传入已分配的编号。每个任务独占一张卡，在同一份底座上顺序处理分支。脚本只需要 PyTorch 和 Transformers 原生算子，未安装专用线性注意力加速库时可能较慢。显存不足先把 `--microbatch 6` 调为 `--microbatch 3`。不要重复使用已有运行目录。

| 档位 | 决策轮数 | 每轮更新及观察点 | 试训间隔 | 每次重复 | 用途 |
|---|---:|---|---:|---:|---|
| smoke | 2 | 1、2 步 | 1 轮 | 1 | 检查载入、梯度、回滚与输出 |
| pilot | 8 | 1、8 步 | 2 轮 | 2 | 加入步长匹配，对比信号和噪声 |
| horizon | 8 | 1、8、32 步 | 2 轮 | 3 | 检查短期与较长窗口胜负一致率 |

## 3　4B 和 9B 的公平对照

下载 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 后，下面的命令在一张卡上串行运行两个尺寸。两个尺寸使用相同的任务、种子、采样组大小、更新次数和初始学习率。主指标是独立测试集的成功概率。相同步数下两个模型的 GPU 时间会不同。

```bash
python scripts/download_gpt.py --root "$ASSETS" 9b
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/paired \
  --sizes 4b 9b --profile pilot --methods history current equal --seeds 7
python -m rubric_gpt.report_gpt runs/paired/*-s7
```

单种子用于排错。检查 `num_labels`、`schedule` 和 `events.jsonl` 中的噪声与窗口差异。如果标签为空或只出现一种偏好，先核对任务区分度、训练窗口和对照，不据此声称改进器已学会切换。所有训练档位都是起始配置，尚未以完整权重测量 H200 峰值或吞吐。

## 4　冻结 4B 上的改进器，迁移到 9B

只在源运行取得至少一条可信偏好后执行。目标模型从原始 9B 权重重新开始，不加载 4B 的 Solver 参数。目标域使用未见路线、更高预算及更长换乘间隔。比较冻结改进器、照搬源日程和固定等权。三者均无开发试训，目标域的模型参数照常更新。

```bash
SRC=runs/paired/4b-history-s7
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/transfer --sizes 9b \
  --profile pilot --target --source "$SRC" --methods history --seeds 17
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/transfer --sizes 9b \
  --profile pilot --target --source "$SRC" --methods replay --seeds 17
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/transfer --sizes 9b \
  --profile pilot --target --methods equal --seeds 17
python -m rubric_gpt.report_gpt runs/transfer/*-s17
```

上述实验同时改变模型和任务分布。区分因素时，可在 `--target` 下先改用 4B 检查同模型迁移，再比较 9B 和对应对照。单独报告选择器训练的分叉成本和每次迁移的节省。

## 5　八张 H200 做并行实验

每张卡一个独立进程，无分布式通信。按下列命令可同时比较两种模型、两种方法和两个种子。去掉 `--dry-run` 才会执行。

```bash
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/grid --profile pilot \
  --sizes 4b 9b --methods history current --seeds 7 17 \
  --gpus 0 1 2 3 4 5 6 7 --dry-run
```

## 6　基线与验证数据下载

单卡首测无需先下载外部基准。分组下载命令如下。CM2 的训练数据在 `training` 组。BFCL-V4 从指定 Gorilla 版本取，τ²-bench 自带任务，HealthBench 使用官方普通版 JSONL。具体路径、独立环境和上游发布情况见 [基线与数据集手册](docs/benchmarks_gpt.md)。

```bash
python scripts/download_gpt.py --root "$ASSETS" benchmarks
python scripts/download_gpt.py --root "$ASSETS" baselines training
python scripts/download_gpt.py --root "$ASSETS" --check benchmarks baselines training
# 可选，下载 DERL、原始 DPO、verl、TRL 供源码对照
python scripts/download_gpt.py --root "$ASSETS" upstream
```

## 7　实验逻辑与可检验的结论

1. **任务**　模型先选是否查时刻表，再从三条候选路线选一条。查询后可见价格、到达和出发时间。A 给证据与约束 2∶1，B 给 1∶2。独立成功要求有工具证据、预算合格且换乘可行。评测枚举两种查询动作与三种选择的联合概率，避免生成采样噪声。
2. **如何分叉**　保存可训练权重、AdamW 状态和随机状态。A、B 共享首批轨迹，之后各自重新做 on-policy 采样。AA 使用独立的采样流重复 A。每次试训结束恢复原模型和优化器。主线根据选择结果独立更新，没有直接继承分支权重。
3. **如何收集偏好**　最长窗口的各次 A/B 差异必须同向，并都大于最小门槛与最大 A/AA 绝对差。匹配模式还要等步长复测方向相同。门槛是试验性的噪声过滤规则，不能替代统计检验。
4. **如何学会切换**　两层选择器用真实偏好和固定均匀参考分布做 DPO。输入是当前探针集的表现、前一次规则、表现变化和两套规则历史平均收益。开发集只收集偏好，测试集在全部更新后才评一次。
5. **解释边界**　当前两项奖励均将完全成功的回答排第一。因此有可比较样本时，终局二分类排序命中率恒为 1。它适合作为同排序控制。要检验更一般的评分准确率与训练效用关系，需另加独立细粒度判定。当前任务也无法证明开放文本奖励作弊已得到解决。

| 方法 | 对照含义 |
|---|---|
| history / current / shuffle | 完整历史、屏蔽历史、在训练偏好中打乱历史 |
| A / B / equal / terminal / random | 固定权重、等权、仅看最终成败、随机选择 |
| variance / saturation | 按单项通过率的方差或未满足率选权重，属于简化对照 |
| greedy / replay | 有开发试训时直接采用可信赢家规则，或复用源训练日程 |

## 8　产物与复用

- 每次运行写入 `config.json`、`events.jsonl`、`summary.json` 和 `solver/`。学习型源运行另存 `selector.safetensors`。在真实模型上 `solver/` 保存 LoRA 适配器。保留原始基座版本配套加载。
- 汇总包含主线及试训步数、去重后的采样轨迹数、前向序列数、含填充的 token 数、墙钟时间和 GPU 峰值分配。比较结论前同时看成功率与算力，分支多的方法会花费更多。
- [上游来源与改动](THIRD_PARTY.md) 记录 DERL 中的 verl GRPO 实现、DPO 作者代码、固定提交与许可证。仓库不附权重、数据、缓存、聊天记录或上游工程副本。
