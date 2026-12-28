# RSI for Rubric RL · Qwen3

[论文与技术报告](references/README.md) · [上游代码索引](references/index_gpt.md) · [基线与数据集](docs/benchmarks_gpt.md) · [复用代码及许可证](THIRD_PARTY.md)

**模型能否从历次评分规则的修改效果中，学会更好地修订自己的训练反馈？** 主要看两项差异。固定一个陌生的 Solver 后，不同代改进器各自能多教会它多少？如果让初始改进器代替新一代采集训练经验，后继改进器的表现还一样吗？

| 入口 | 适用范围 |
|---|---|
| [rsi_gpt](rubric_gpt/rsi_gpt.py) | 主实验。Qwen3 自回归生成多轮工具动作，两个独立 LoRA 分别训练 Solver 和评分规则改进器 |
| [audit_gpt](rubric_gpt/audit_gpt.py) | 固定相同训练起点、历史与预算，交换不同代改进器，测采用其决策相对保留原规则的增益 |
| [run_gpt](rubric_gpt/run_gpt.py) | 受控诊断。两次受限选择、A/B 权重和轻量偏好分类器，用于测噪声、等价性和算力对照 |

使用 [Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) 做单卡起步，[Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) 做模型规模对照。模型版本固定在[下载清单](scripts/assets_gpt.json)。请为本版建立独立资源目录。旧模型缓存、旧选择器和本版的特征、参数不兼容。

## 1　安装和离线自测

以下命令在 Linux 仓库根目录执行。先按驱动安装匹配的 PyTorch。示例使用 CUDA 12.8 轮子。只有 CPU 时使用 PyTorch CPU 索引。

```bash
git clone https://github.com/kuromi9527/rsi4rubric-gpt.git
cd rsi4rubric-gpt
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install -e '.[dev]'
python -m pytest -q
export ASSETS="$PWD/artifacts/qwen3"
```

每次运行用一个新的输出目录。下面的随机微型 Qwen3 只检查流程。若所有轨迹均失败且无奖励差异，程序会跳过优化器更新，不会虚构偏好。

```bash
python -m rubric_gpt.rsi_gpt --device cpu --model tiny --out runs/offline \
  --rounds 2 --block 2 --min-pairs 1 --repeats 1 --group 2 \
  --turns 3 --tokens 4 --probe 1 --dev 1 --test 1
```

## 2　单卡 H200 从 4B 开始

```bash
export ASSETS="$PWD/artifacts/qwen3"
python scripts/download_gpt.py --root "$ASSETS" 4b tau2
python scripts/download_gpt.py --root "$ASSETS" --check 4b tau2
export HF_HUB_OFFLINE=1
CUDA_VISIBLE_DEVICES=0 python -m rubric_gpt.rsi_gpt \
  --model "$ASSETS/4b" --source tau2-airline --out runs/flight-smoke \
  --rounds 2 --block 2 --min-pairs 1 --group 4 --repeats 1 \
  --probe 2 --dev 4 --test 4 --tokens 96 --turns 5
```

这里只检查吞吐、显存、协议合规率、是否出现有效组和开发集差异。单次重复和一条偏好无法支持科研结论。先读 `summary.json` 的 `feedback_warnings`、`main_steps`、`num_labels`、`test.timeout` 与 `test.invalid_submission`，再看 `events.jsonl` 中的 `active_groups`、首批信号存在实质差异的组数 `contrasting_first_groups`、成对差值和同规则重复噪声。如果成功率接近零或一，先确认模型是否理解工具接口、评测是否有分辨能力。不要预设早晚阶段一定反转。

确认预算后可试以下配置。开发集较小可能产生大量平局。实际耗时取决于生成长度和分支数，当前实现按轮依次生成与反传。

```bash
python -m rubric_gpt.rsi_gpt --model "$ASSETS/4b" --source tau2-airline \
  --out runs/air --control initial --rounds 16 --block 8 --min-pairs 2 \
  --horizon 2 --batch 1 --group 4 --repeats 2 --every 1 \
  --probe 4 --dev 16 --test 32 --seed 7
```

每个任务允许解释文字，最后一行提交结构化动作。环境按搜索、报价和提交回执的顺序核验。无有效证据的猜测得零分。训练过程使用的目录均是公开数据库派生的局部任务，**不代表完整的 τ²-bench 或 TravelPlanner 官方得分**。程序不调用外部 API，不执行模型生成的代码。

| `--source` | 数据准备 | 任务 |
|---|---|---|
| `synthetic` | 无 | 合成航班 |
| `tau2-airline`、`tau2-retail` | `python scripts/download_gpt.py --root "$ASSETS" tau2` | 航班时间与预算、库存与属性 |
| `travelplanner` | `HF_HUB_OFFLINE=0 python scripts/download_gpt.py --root "$ASSETS" travel-flights` | 读取固定[航班数据镜像](https://huggingface.co/datasets/xxwu/Agent-STAR-TravelDatabase/tree/985c8c7ba3e6beb986b3b0a55a2b064d18f2e68e)前十万条记录 |

可显式传入 `--source travelplanner:/path/to/clean_Flights_2022.csv`。同一实验使用相同数据文件。航线按无向城市对、零售按商品划分，训练、诊断探针、开发和最终评估分离。`--target` 单独切换到另一组数据。已开启离线模式的终端需先 `unset HF_HUB_OFFLINE` 才能继续下载。

## 3　改进器具体学什么

1. [规则编译器](rubric_gpt/revision_gpt.py)保留硬性证据要求和外部成败定义。初始过程项是证据与约束。改进器对合法的多 token 修订语句计算完整条件对数概率之和，表达保留、增删、调权、组合核验或撤销。过去三轮中未被覆盖的修改可以逐条撤销，同时保留其他条款。它在受限语法内选修订，暂不支持任意文本生成新的裁判程序。序列长度可能影响排序，可在日志中查看各提案得分。
2. [训练实现](rubric_gpt/policy_gpt.py)共享冻结 Qwen3 底座，Solver 和编辑器各自持有 LoRA 与 AdamW。Solver 只对自己生成的 token 计算损失，工具返回与提示词不参与。固定任务成功占一半，另外一半来自可编辑的过程分。仅终局奖励对照使用独立成败。奖励恒定的训练批次跳过更新。默认一次 on-policy 更新，可用 `--epochs 2 --kl-coef 0.01` 复用旧策略概率做第二次更新并使用相对底座的采样 KL 惩罚。
3. 本轮先把主线动作写入日志，再从同一快照试训候选和保留原版。两支共享首批样本，之后各自重新采样。独立重复原版估计噪声。采集时有 25% 概率随机探索合法编辑，主线沿用事前决策。试训结束还原 Solver、优化器和随机状态。
4. 开发集上的净增必须在每个重复中同向，且大于 `--margin` 和最大同规则差值，才可能得到编辑或保留的偏好。单步试训还要求各次重复都存在至少一组归一化训练方向不同的轨迹，避免只学习正仿射变换造成的数值差异。每 `--block` 轮汇总一次，达到 `--min-pairs` 后用完整语句做一次 DPO 更新，冻结参考由禁用 LoRA 的底座提供。平局不进入训练，不足的块保留日志并跳过。门槛是启发式规则。
5. `--control initial` 在首代更新后让 G₀ 和当前 G 各提名一次。两组从相同学生状态采集反馈，从相同改进器及优化器状态训练两份后继。双方标签都充足时等数抽样，另存 `G2-initial` 等对照。若某一侧不足，跳过这一组配对。可改为 `--control random` 测随机探索。对照控制标签数量，两个采集器有效标签所属的状态仍可能不同。

## 4　检验递归和冻结迁移

先确认实际保存了哪些代。若只有 G₀，说明没有完成编辑器更新。若 `changed_proposals=0`，两位采集器没有产生可区分的干预，不能据此推断递归有效。下列对照仅在相应目录存在时运行。

```bash
python -m rubric_gpt.rsi_gpt --model "$ASSETS/4b" --source tau2-airline \
  --audit-editors runs/air/G0 runs/air/G1 runs/air/G2 runs/air/G2-initial \
  --target --seed 17 --rounds 4 --horizon 2 --test 32 --out runs/audit
```

评估端按固定规则生成公共学生路径。同一轮所有改进器在测试成绩可见前锁定动作。评估端从完全相同的学生和优化器快照重训并计分，记录相对保留的净增、新解出与退步。测试成绩不回流。用多条独立训练路径和种子重复。同一路径的多个检查点不等于独立重复。

接下来让冻结的 4B 改进器连续指导新 Solver。目标侧不采集开发偏好，Solver 正常训练。先保持数据分布相同，只改 Solver 尺寸。若只想检验跨任务迁移，保持 4B，改用零售任务或 `--target`。

```bash
HF_HUB_OFFLINE=0 python scripts/download_gpt.py --root "$ASSETS" 8b
for size in 4b 8b; do
  python -m rubric_gpt.rsi_gpt --model "$ASSETS/$size" --editor-model "$ASSETS/4b" \
    --frozen-editor runs/air/G2 --source tau2-airline --seed 17 --data-seed 202 \
    --rounds 4 --out "runs/frozen-$size"
done
```

4B 的编辑器适配器仍在 4B 底座上运行，8B 单独运行 Solver。跨尺寸需要同时容纳两份底座。若明确评估未训练 G₀ 对照，传入 `--allow-initial`。

**记录解释**　`generation` 是已经保存的代数，`last_deployed_generation` 是实际指导最后一轮的代数。在线 `test.success` 衡量整条 Solver 路径，不能代替 G₂ 的独立评估。`main_steps` 和 `fork_steps` 只统计实际参数更新。`solver_batches` 包括因零方差跳过的批次。另计生成、评分 token、耗时、工具返回和峰值显存。

## 5　对照组与八卡实验

主线支持 `--mode history`、`current`、`shuffle`、`random`、`fixed` 和 `terminal`。current 隐去历史效果日志，仍共享当前规则和可撤销动作。shuffle 错配过去的操作与效果，用 `changed_history_rows` 检查实际变动。fixed 沿用初始等权规则。下例把源实验的全部 Solver 训练批次分给 fixed。该对照控制训练机会，不能保证 token、有效更新次数或墙钟时间相同。

```bash
python -m rubric_gpt.rsi_gpt --model "$ASSETS/4b" --source tau2-airline \
  --mode fixed --budget-from runs/air --horizon 2 --batch 1 --group 4 \
  --probe 4 --test 32 --seed 7 --out runs/air-fixed-budget
```

八张卡可分别跑两组种子和四种主线条件。以下各进程独占一张可用卡，使用同一份只读资源。

```bash
gpu=0
for seed in 7 17; do
  for mode in history current shuffle fixed; do
    CUDA_VISIBLE_DEVICES=$gpu python -m rubric_gpt.rsi_gpt \
      --model "$ASSETS/4b" --source tau2-airline --seed "$seed" --mode "$mode" \
      --rounds 16 --block 8 --horizon 2 --out "runs/grid-$mode-$seed" &
    gpu=$((gpu+1))
  done
done
wait
```

## 6　受控旅行诊断

```bash
python scripts/h200_gpt.py --assets "$ASSETS" --out runs/probe --sizes 4b \
  --profile pilot --rounds 16 --every 1 --methods history current shuffle equal_budget \
  variance saturation --seeds 7 --gpus 0 --dry-run
```

去掉 `--dry-run` 才会训练。单卡先用 `--profile smoke` 检查环境。可传 `--sizes 4b 8b` 和多张卡。此脚本只启动受控实验。CPU 入口为 `python -m rubric_gpt.run_gpt --out runs/probe-tiny`。

- 训练流至少生成 2,000 题，主线无放回地按需编码。模型按时间选择服务窗口，再选可行车票。内部 ID 不进入提示词，猜对票号没有约束奖励。
- A/B 使用 2∶1 和 1∶2。只有一个采样组同时观察到无证据、有证据但不可行、有证据且可行，才有机会区分两套归一化训练信号。检查 `identifiable_fraction`，不能把标签稀少直接归结为某个方法失败。
- 轻量网络以二分类交叉熵学习。默认至少四个有效标签且两类均出现才开始拟合。只有历史已积累到可用状态才统计预测能力。先决定，再收集偏好。greedy 作为显式即时试训选优对照。
- variance 和 saturation 按采样组连续加权，属于简化对照。equal_budget 对齐在线试验的优化器调用次数。`--matched` 只对齐参数位移范数，Adam 动量仍随各分支变化。旧选择器的冻结使用 `--source`，数据分布切换独立使用 `--target`。
- 输出 `config.json`、`events.jsonl`、`summary.json`、Solver 权重和适用的选择器参数。主实验另存 `splits.json` 和每代编辑器参数。保留原始基座、资源版本和配置以复核结果。

## 7　其他基线与资源

```bash
unset HF_HUB_OFFLINE
python scripts/download_gpt.py --root "$ASSETS" --dry-run benchmarks baselines training
python scripts/download_gpt.py --root "$ASSETS" benchmarks baselines training
python scripts/download_gpt.py --root "$ASSETS" --check benchmarks baselines training
```

见[数据集手册](docs/benchmarks_gpt.md)与[上游说明](THIRD_PARTY.md)。下载外部仓库不执行其训练脚本。仓库不包含模型权重、私有记录、训练日志或上游数据库。
