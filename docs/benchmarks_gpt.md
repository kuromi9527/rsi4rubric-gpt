# 基线和验证集的下载与检查

本仓库的[多轮工具环境](../rubric_gpt/tools_gpt.py)已接入 τ² 的 airline 和 retail 数据库，以及 TravelPlanner 航班表。可按[主实验指南](../README.md)运行本地派生任务。以下命令另行准备官方数据、代码和评估器。**本仓库的 `test.success` 不能当作 BFCL、τ²、HealthBench 或 TravelPlanner 官方成绩。**

## 在服务器上准备资源

以下命令从本仓库根目录执行，使用 Linux Bash、Git、uv 和已安装本项目依赖的 Python。每个代码块假定已设置同一变量 `ASSETS`。可将其改为共享盘绝对路径，让多张 GPU 只下载一次。

```bash
export ASSETS="$PWD/artifacts"

# 只列计划和来源，不联网下载
python scripts/download_gpt.py --root "$ASSETS" --dry-run benchmarks baselines training

# 原计划中的三个验证集及评测器
python scripts/download_gpt.py --root "$ASSETS" benchmarks
python scripts/download_gpt.py --root "$ASSETS" --check benchmarks

# CM2、HarnessRL 等作者仓库和 CM2 / TravelPlanner 数据
python scripts/download_gpt.py --root "$ASSETS" baselines training
python scripts/download_gpt.py --root "$ASSETS" --check baselines training
```

可按需只取部分资源，例如 `python scripts/download_gpt.py --root "$ASSETS" bfcl-v4 tau2 cm2 cm2-data`。多个别名按输入顺序去重。版本和路径见 [资源清单](../scripts/assets_gpt.json) 与 [下载脚本](../scripts/download_gpt.py)。

| 别名 | 落盘位置，相对 `$ASSETS` | 检查内容 |
|---|---|---|
| `bfcl-v4` | `bfcl-v4/berkeley-function-call-leaderboard/bfcl_eval/data/` | V4 的 simple_python 和 multi_turn_base 题目 |
| `tau2` | `tau2/data/tau2/domains/` | airline 与 retail 的 tasks.json 和 db.json |
| `travel-flights` | `travel-flights/clean_Flights_2022.csv` | 可选单文件镜像，校验版本、字节数与 SHA-256 |
| `healthbench` 和 `simple-evals` | `healthbench/healthbench.jsonl` 和 `simple-evals/` | 普通版 JSONL 大小与逐行解析、评测脚本 |
| `cm2` 和 `cm2-data` | `cm2/` 和 `cm2-data/rl/` | 环境及流水线脚本、训练和验证 Parquet |
| `travelplanner` 和 `travel-data` | `travelplanner/` 和 `travel-data/` | 代码与请求数据，另需工具数据库 |

`--check` 在本地核对 Git HEAD、Hugging Face 下载标记和指定文件。它不验证所有文件内容或依赖兼容性。已有 Git 目录版本冲突时，换一个 `--root` 重新下载。下载器不会执行外部仓库的脚本。下文的官方命令已与固定版本源码核对，未做完整榜单复现。涉及远端模型的命令会向供应商发出请求，按服务计费。不要把密钥写入仓库。

## 1　BFCL-V4 多轮函数调用

从固定版 Gorilla 仓库直接读取带 `BFCL_v4_` 前缀的题目。先用它已注册的自托管 Qwen3-8B 测试一类任务。该命令会另外加载上游模型权重，不能直接读取我们保存的 LoRA 目录。[安装说明](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/README.md)、[模型注册表](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/bfcl_eval/constants/model_config.py)、[类别表](https://github.com/ShishirPatil/gorilla/blob/6ea57973c7a6097fd7c5915698c54c17c5b1b6c8/berkeley-function-call-leaderboard/TEST_CATEGORIES.md)

```bash
(
  set -e
  cd "$ASSETS/bfcl-v4/berkeley-function-call-leaderboard"
  uv venv --python 3.10 .venv
  source .venv/bin/activate
  uv pip install -e '.[oss_eval_vllm]'
  export BFCL_PROJECT_ROOT="$PWD"
  bfcl generate --help
  model=Qwen/Qwen3-8B-FC
  CUDA_VISIBLE_DEVICES=0 bfcl generate --model "$model" --test-category multi_turn_base \
      --backend vllm --num-gpus 1 --gpu-memory-utilization 0.8
  bfcl evaluate --model "$model" --test-category multi_turn_base
)
```

固定版本的 vLLM 扩展使用 `vllm==0.8.5`。若选用其他模型，先检查注册名、对应 handler 和推理后端。结果在 `result/` 与 `score/` 下。这里仅评估一个子集，不能宣称是全榜得分。

## 2　τ²-bench 多轮交互

固定版本包含多种评测协议。原计划关注工具交互，先跑 airline 领域的 5 条自定义任务。为 Agent 和模拟用户分别配置 LiteLLM 支持的模型。下例默认用官方示例模型，需在运行环境提供匹配的 API 凭据。结果保存在 `data/simulations/`。[官方安装与自定义运行](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/README.md)

```bash
(
  set -e
  cd "$ASSETS/tau2"
  uv sync --python 3.12
  uv run tau2 run --help
  uv run tau2 run --domain airline \
      --agent-llm "${AGENT_LLM:-gpt-4.1}" --user-llm "${USER_LLM:-gpt-4.1}" \
      --num-trials 1 --num-tasks 5
)
```

若测试自托管模型，先部署与 LiteLLM 兼容的服务，再配置 `AGENT_LLM` 及相应连接参数。比较策略时固定模拟用户、任务编号、语言、重试次数和工具实现。

## 3　HealthBench 开放回答

下载的是 [普通版试题](https://openaipublic.blob.core.windows.net/simple-evals/healthbench/2025-05-07-06-14-12_oss_eval.jsonl)。以下离线命令只检查文件，不会调用裁判。Hard、Consensus 和 Professional 使用其他数据或评分设置。若复现 RRI 的 Professional 实验，单独按 [RRI 数据说明](https://github.com/DDVD233/RRI/blob/a35376a29fd987fb65d204924ff4d1495326c49a/README.md) 准备。

```bash
python scripts/download_gpt.py --root "$ASSETS" --check healthbench simple-evals
wc -l "$ASSETS/healthbench/healthbench.jsonl"
```

可选的官方参考流程会为回答和逐项打分调用 API。先在环境中设置 `OPENAI_API_KEY` 并确认所选模型和裁判可用。上游入口导入多个评测器，故需要额外安装 HumanEval 和 Anthropic SDK。示例使用本地缓存、只抽 2 条题目，多条评分项会触发多次调用。[参考实现说明](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/README.md)、[CLI 参数](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/simple_evals.py)、[原始数据地址与评分逻辑](https://github.com/openai/simple-evals/blob/652c89d0ca9df547706735883097e9537d40dc47/healthbench_eval.py)

```bash
(
  set -e
  cd "$ASSETS"
  uv venv --python 3.12 .venv-healthbench
  source .venv-healthbench/bin/activate
  uv pip install openai anthropic blobfile pandas numpy scipy requests jinja2 tqdm \
      'git+https://github.com/openai/human-eval.git'
  python -m simple-evals.simple_evals --eval=healthbench --model=gpt-4.1 \
      --healthbench-input-path "$ASSETS/healthbench/healthbench.jsonl" \
      --examples 2 --n-threads 1
)
```

## 4　TravelPlanner 旅行规划

[请求数据](https://huggingface.co/datasets/osunlp/TravelPlanner/tree/c0edcef5486863c597a7a070c0fa1860430c6343) 与 [工具数据库](https://drive.google.com/file/d/1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE/view?usp=drive_link) 分开发放。使用下面的数据库命令前，确认目标目录没有已有数据库。评分阶段的轻量环境仅安装约束评测所需模块。生成行程、调用代理和后处理需按 [官方 README](https://github.com/OSU-NLP-Group/TravelPlanner/blob/98f73a461676cec96ee24eaf28476e6a0e5bf91e/README.md) 另配环境。

```bash
(
  set -e
  cd "$ASSETS/travelplanner"
  uv venv --python 3.11 .venv-eval
  source .venv-eval/bin/activate
  uv pip install gdown 'datasets>=4.0.0' 'gradio>=6.0.0' 'pandas>=2.1,<3' numpy requests tqdm
  gdown 'https://drive.google.com/uc?id=1pF1Sw6pBmq2sFkJvm-LzJOqrmfWoQgxE' -O database.zip
  unzip -n database.zip
  test -s database/flights/clean_Flights_2022.csv
  cd evaluation
  python eval.py --set_type validation --evaluation_file_path "${PLANS_JSONL:?请设置验证集行程 JSONL 的绝对路径}"
)
```

有 Drive 配额限制时可通过上面的官方链接单独下载并解压。验证集输入按原顺序提供 180 行，测试集 1,000 行。每行包括从 1 开始的 `idx`、`query` 和 `plan`，缺失计划填空列表。格式可对照 [示例 JSONL](https://github.com/OSU-NLP-Group/TravelPlanner/blob/98f73a461676cec96ee24eaf28476e6a0e5bf91e/postprocess/example_evaluation.jsonl)。固定版 [eval.py](https://github.com/OSU-NLP-Group/TravelPlanner/blob/98f73a461676cec96ee24eaf28476e6a0e5bf91e/evaluation/eval.py) 会强制从 Hugging Face 重取题目，即使已有 `travel-data` 也需要网络。公开测试题只用于最终评估。

## 5　原计划基线与可复现范围

| 工作 | 下载别名 | 当前可用内容 |
|---|---|---|
| [EvoRubric，单数](https://arxiv.org/abs/2605.29847) | 暂无 | 未确认匹配的作者实现。自行实现时标记为适配版 |
| [EvoRubrics，复数](https://github.com/huangbaixiang100/EvoRubrics/blob/ccd607e45f1a14965d66b1d0635be879a74cca77/README.md) | `evorubrics` | [另一篇论文](https://arxiv.org/abs/2606.23038)，有自监督脚本，不能替代上一行 |
| [HarnessRL](https://github.com/Tongyi-ConvAI/Qwen-Character/blob/70adcbbe8ee9cd659299b54d4d9b48f4c28709cc/HarnessRL/README.md) | `harnessrl` | 固定版只核到方法介绍和图表，README 写明训练与评测脚本仍在准备 |
| [CM2](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent/blob/f2917cae610f02ea5bc3df2a89c8ba48e0036b15/README.md) | `cm2 cm2-data` | 有 [训练流水线](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent/blob/f2917cae610f02ea5bc3df2a89c8ba48e0036b15/pipeline/run.sh) 和 [数据](https://huggingface.co/datasets/namezz/Checklist/tree/690834622987d96cd7ab1e8761ae21795a90fb8e)，README 仍将官方评测脚本列为待发布 |
| [DERL](https://github.com/sitaocheng/DERL/blob/a9cc7e6d78e779a879fca6acf49095f42b906389/README.md)、[LLM-ALSO](https://github.com/xcGH-stu/adaptive-marl-signals/blob/f84987a11eb3a6b8315eab0a33d91fac72685288/README.md) | `derl llm-also` | 分支调度与奖励选择参照，原始任务及启动环境不同 |
| [MetaRubric](https://github.com/metarubric/metarubric/blob/95c45ee800c61da3cbd74b6ebe63b2807ad19937/README.md)、[RRI](https://github.com/DDVD233/RRI/blob/a35376a29fd987fb65d204924ff4d1495326c49a/README.md) | `metarubric rri` | 评分项修订与历史反馈参照，另需模型服务、判分器与对应数据 |

### CM2 的训练准备

先核对路径并检查 Shell 语法。两个 `bash -n` 命令不启动训练。

```bash
(
  set -e
  cd "$ASSETS/cm2"
  bash -n pipeline/run.sh
  bash -n pipeline/5_rl_training/traj_n48.sh
  ls -lh "$ASSETS"/cm2-data/rl/*forverl_{train,val}.parquet
  grep -nE 'PROJECT_DIR|DATA_PATH|REFERENCE_MODEL_PATH|NUM_GPUS_PER_NODE|TENSOR_MODEL_PARALLEL_SIZE' \
      pipeline/5_rl_training/traj_n48.sh
)
```

[作者环境笔记](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent/blob/f2917cae610f02ea5bc3df2a89c8ba48e0036b15/config_env.sh) 包含不同安装路线。单独准备 Python 3.11 和 CM2 对应的 verl 0.6.1 环境，按 [训练脚本](https://github.com/namezhenzhang/CM2-RLCR-Tool-Agent/blob/f2917cae610f02ea5bc3df2a89c8ba48e0036b15/pipeline/5_rl_training/traj_n48.sh) 设置项目、模型及数据路径。仓库脚本默认读取 `rl_data_selected_checklist_annotated_fo_verl_*.parquet`，下载数据名为 `checklist_annotated_rl_selected_by_stats_forverl_*.parquet`，需明确映射训练与验证文件。上游默认 4 卡训练和 4 路张量并行，另需冷启动权重、裁判和工具模拟服务。以下入口仅供在准备好的 CM2 单独环境中执行。

```bash
(
  cd "$ASSETS/cm2/pipeline" || exit 1
  bash 5_rl_training/traj_n48.sh
)
```

单卡 H200 上先用本项目受限任务验证分叉机制。不要直接执行 CM2 的整份配置笔记，也不要将其默认配置视为单卡配方。
