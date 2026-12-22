# Shell 使用说明（ADFNet）

本目录是 FatigueGuard 统一实验套件在 ADFNet 项目里的入口。**所有可调配置都集中在
[`config.sh`](config.sh)**；`run_main.sh` / `run_supple.sh` / `run_all.sh` 只是固定流水线，
不需要修改，也不接受命令行参数（不要传 `--device`）。

实验协议、指标、输出字段与统计口径见 [`../docs/BENCHMARK.md`](../docs/BENCHMARK.md)；
顶层项目说明见 [`../README.md`](../README.md)。

## 1. 文件一览

| 文件 | 作用 |
|---|---|
| `config.sh` | 唯一配置入口：数据根候选、Python、GPU、种子、模型、特征族、超参、外部合并、`SYNTH_*`，并导出全部 `BENCH_*` 环境变量 |
| `run_main.sh` | 主实验：`features → train-state → probe → aggregate` |
| `run_supple.sh` | 补充实验：`supple → aggregate-supple`（先检查 `outputs/main/run_manifest.json`） |
| `run_all.sh` | 依次执行 `run_main.sh`、`run_supple.sh` |
| `README.md` | 本文件 |

要求 **bash**（数组、`BASH_SOURCE`、`set -euo pipefail`）；不支持 `sh`/`dash`。
三个 run 脚本自身带 `set -euo pipefail`；`config.sh` 是被 `source` 的配置文件，故意不写 `set -e*`。

## 2. 快速开始

```bash
cd ADFNet
bash shell/run_main.sh     # 主实验（features → train-state → probe → aggregate）
bash shell/run_supple.sh   # 补充实验（须先完成主实验）
# 或一次跑完：
bash shell/run_all.sh
```

远程长任务建议放在 `tmux` / `screen` 或 `nohup` 里：

```bash
nohup bash shell/run_all.sh > run_all.out 2>&1 &
```

运行前可先自检 Python 环境（需要 torch、numpy、pandas、scipy、scikit-learn）：

```bash
PYTHON=python bash -c 'source shell/config.sh; "$PYTHON" -c "import torch, numpy, pandas, scipy, sklearn; print(torch.__version__, torch.cuda.is_available())"'
```

## 3. 主实验 / 补充实验两阶段

### 3.1 `run_main.sh`（主实验）

依次执行四个阶段，**任一步失败立即停止**，每步 stdout/stderr 同时 `tee` 到日志：

| 顺序 | 阶段 | 命令 | 阶段日志 |
|---|---|---|---|
| 1 | 特征缓存 | `"$PYTHON" -m bench.cli features` | `outputs/logs/main/01_features.log` |
| 2 | 状态识别训练 | `"$PYTHON" -m bench.cli train-state` | `outputs/logs/main/02_train_state.log` |
| 3 | 身份探针 | `"$PYTHON" -m bench.cli probe` | `outputs/logs/main/03_probe.log` |
| 4 | 汇总 + 显著性 | `"$PYTHON" -m bench.cli aggregate` | `outputs/logs/main/04_aggregate.log` |

- 每个训练/探针 job 的详细日志由 Python CLI 额外写到 `outputs/logs/main/state__<model>__<family>__seed<seed>[__easy|__hard].log`、
  `outputs/logs/main/identity__<model>__<family>__seed<seed>.log`。
- 第 2 步训练所有 `MODELS × FAMILIES × SEEDS × TASK_MODES`（完整 `adfnet` 只在 `ADFNET_FULL_FAMILIES` 上训练；
  `TASK_MODES=(all easy hard)` 表示 all/easy/hard 三个独立状态模型），
  多卡并行由 Python CLI 按 `BENCH_GPU_IDS` 调度（见 §4）。
- 第 3 步冻结 **all-task** 状态模型编码器，对 16 个身份探针协议逐 fold 评估（`PROBE_MODELS × FAMILIES × SEEDS`；
  `logreg`/`svm` 不做探针）。
- 第 4 步汇总 `outputs/main/` 下的 CSV、显著性表、`run_manifest.json` 与 `summary.md`；
  若配置了外部项目目录还会合并外部 `state` / `identity` 结果（见 §7）。

**断点续跑**：每个 job 有完成标记（`outputs/cache/markers/`），默认跳过已完成 job；每个 fold 也有缓存
（`best.pt` / `fold_metrics.json` 或 `history.csv`），未完成的 job 重跑时只补未完成 fold。
`FORCE=1`（改 `shell/config.sh` 或 `FORCE=1 bash shell/run_main.sh`）会忽略全部标记与缓存重算；
`aggregate` 永远可以安全重跑。

### 3.2 `run_supple.sh`（补充实验）

**前置条件：主实验已完成**。脚本先检查 `outputs/main/run_manifest.json` 是否存在；不存在会打印提示并以非零码退出。
（`aggregate` 写这个文件，因此它存在代表主实验四个阶段都已跑完。）

| 顺序 | 阶段 | 命令 | 阶段日志 |
|---|---|---|---|
| 1 | 补充实验 | `"$PYTHON" -m bench.cli supple` | `outputs/logs/Supple/01_supple.log` |
| 2 | 补充汇总 | `"$PYTHON" -m bench.cli aggregate-supple` | `outputs/logs/Supple/02_aggregate_supple.log` |

- **同录像对照**：按 `SUPPLE_MODELS × SUPPLE_FAMILIES × SUPPLE_SEEDS` 逐外层 fold 运行，
  窗口级日志为 `outputs/logs/Supple/same_recording__<model>__<family>__seed<seed>.log`；
  它读取主实验训练好的状态模型 checkpoint 与特征缓存，所以必须在主实验之后。
- **合成验证**：只依赖 `SYNTH_*` 配置与 16 个探针协议，不依赖真实模型；结果在
  `outputs/Supple/synthetic/`。
- 若只改补充实验参数（如 `SUPPLE_SEEDS`、`SYNTH_*`），无需重跑主实验；改 `FORCE=1` 可强制重算补充结果。

## 4. GPU、多卡并行与 CPU

`GPU_IDS` 写成“物理 GPU 编号列表”，直接作为每个子 job 的 `CUDA_VISIBLE_DEVICES` 值：

```bash
GPU_IDS=(0 1)      # 默认：两张卡并行，每个 GPU 一个 worker 队列
GPU_IDS=(0 2)      # 指定物理卡 0、2
GPU_IDS=(cpu)      # 串行 CPU
GPU_IDS=()         # 空数组同样表示串行 CPU
```

- 机制：`run_*.sh` **不传 `--device`**；Python CLI 读取 `BENCH_GPU_IDS`，把 `train-state` / `probe` /
  `supple` 的 job 放进队列，为每个子 job 设置 `CUDA_VISIBLE_DEVICES=<gpu>` 后以独立子进程运行
  `python -m bench.cli train-one|probe-one|same-recording-one ...`。子进程内 `DEVICE="auto"` 自动取
  `cuda:0`（对子进程而言即被分配的那张卡），无 CUDA 则取 `cpu`。
- 每个 GPU 一个 worker；job 数少于卡数时只占用实际需要的卡；job 之间互不共享 GPU。
- `GPU_IDS` 中出现 `cpu` 或为空 → 串行 CPU（CLI 会强制 `CUDA_VISIBLE_DEVICES=""`、`BENCH_DEVICE=cpu`）。
- `features` 与 `aggregate` 是单进程步骤，不参与多卡调度；多卡只加速训练/探针/同录像对照。
- 若要用“单卡多进程”，目前不支持；请按 GPU 数量设置 `GPU_IDS`。`DEVICE` 保持 `"auto"` 即可，
  不要改成具体 `cuda:N`（以免叠加 `CUDA_VISIBLE_DEVICES` 后指向错误卡）。

## 5. CPU 测试 / 本地 smoke

本地没有 `mamba_ssm` 时，ADFNet **不能**用默认 `ADFNET_ENCODER="mamba"`，请改成
`ADFNET_ENCODER="transformer"`（或 `"lstm"`）并把作业缩小到最小配置。**smoke 结果不是论文结果**。

建议把 `shell/config.sh` 临时改成（或复制一份配置后改）：

```bash
GPU_IDS=(cpu)
SEEDS=(25)
SUPPLE_SEEDS=(25)
FAMILIES=(gaze_target_deviation_adf)       # 只测参考族，最快
MODELS=(adfnet_t)                          # 只测时序主干；完整 adfnet 需 MODELS=(adfnet)
PROBE_MODELS=(adfnet_t)
SUPPLE_MODELS=(adfnet_t)
ADFNET_ENCODER="transformer"               # 本地无 mamba_ssm 时必须
MAX_EPOCHS=1
PATIENCE=1
MAX_FOLDS=1                                # 只跑 1 个外层 fold
FORCE=0
```

然后：

```bash
OUTPUT_ROOT="$PWD/outputs_smoke" bash shell/run_main.sh
OUTPUT_ROOT="$PWD/outputs_smoke" bash shell/run_supple.sh
```

- **强烈建议 smoke 使用独立的 `OUTPUT_ROOT`**（如 `outputs_smoke/`），不要写进正式 `outputs/`。
  原因：`MAX_FOLDS=1` 的 job 也会被标记为 complete；若写进正式 `outputs/`，之后全量运行会跳过该 job，
  导致 fold 不全。若已经在正式 `outputs/` 上做过受限 smoke，正式运行前请 `FORCE=1`（或删除
  `outputs/cache/markers/` 与对应 `outputs/main/` 后重跑）。
- 完整 `adfnet` 的 CPU smoke：把 `MODELS`、`PROBE_MODELS`、`SUPPLE_MODELS` 均设为 `(adfnet)`，
  并保留 `ADFNET_FULL_FAMILIES=(gaze_target_deviation_adf)`、`ADFNET_ENCODER="transformer"`；
  CPU 上会明显慢于 `adfnet_t`。
- `FORCE=0` 时已完成 job 会跳过；重复 smoke 想重算用 `FORCE=1`。

## 6. 换 Python 解释器

`shell/config.sh` 默认 `PYTHON="${PYTHON:-python}"`。两种覆盖方式：

```bash
# 方式 A：临时环境变量（推荐，不改文件）
PYTHON=/opt/conda/envs/fatigue/bin/python bash shell/run_main.sh

# 方式 B：直接编辑 shell/config.sh 的 PYTHON=...（写绝对路径）
```

验证解释器可用：

```bash
PYTHON=/opt/conda/envs/fatigue/bin/python bash -c 'source shell/config.sh; "$PYTHON" -c "import torch, numpy, pandas, scipy, sklearn; print(torch.__version__)"'
```

说明：`PYTHON` 只影响运行脚本调用；`BENCH_*` 环境变量由 `config.sh` 导出，两个项目互不依赖。

## 7. 数据路径候选与外部合并

### 7.1 数据根自动候选

`shell/config.sh` 按以下顺序解析 `JSONL_ROOT` 与 `EYE_ROOT`（先命中先得）：

1. 外部环境变量 `JSONL_ROOT` / `EYE_ROOT`（显式指定时直接使用，不再探测）；
2. `$PROJECT_ROOT/../Data/<目录名>`（本机 / 新服务器布局）；
3. `/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/<目录名>`（旧服务器路径）；
4. `/bigdisk/shenxy/4080_2/2027ICML/Data/<目录名>`（旧服务器路径）。

其中 jsonl 目录名为 `20260826_after_tf_calibrate`，eye 目录名为 `20261219_hongmo_eye_metrics_results`。
若候选都不存在，回落到首选候选 `$PROJECT_ROOT/../Data/...`，由 `bench.features` 报错并指出查找路径。

```bash
# 显式覆盖数据根（也支持 OUTPUT_ROOT）
JSONL_ROOT=/data/jsonl EYE_ROOT=/data/eye OUTPUT_ROOT=/data/outputs bash shell/run_main.sh
```

`OUTPUT_ROOT` 默认为 `$PROJECT_ROOT/outputs`；若覆盖，建议写绝对路径（脚本与 Python 都使用它）。
`JSONL_ROOT` / `EYE_ROOT` 只影响数据读取；`OUTPUT_ROOT` 同时决定 `main/`、`Supple/`、`cache/`、`logs/` 的位置。

### 7.2 跨项目外部合并

- ADFNet 项目 `EXTERNAL_MAIN_DIRS` 默认指向 `$PROJECT_ROOT/../Fatigue-Contrast-exp/outputs/main`。
- `aggregate` 读取外部目录下 `state/loso_metrics_all.csv` 与 `identity/identity_metrics.csv`，
  与本地结果按 `(model, family, seed, fold, ...)` 去重（**本地行优先**）；外部行不预先按模型过滤，
  因此外部 `adfnet` 与 `adfnet_t` 都会进入特征对比表。
- 外部合并用于 **feature 对比（含特征显著性、身份特征对比）与 model 对比（含身份模型对比）**：
  ADFNet 侧 `feature_comparison.csv` 会同时包含本地 `adfnet_t`（8 族）与外部 FC 的 7 个状态模型（8 族）的汇总行；
  状态模型对比表只取参考族 `gaze_target_deviation_adf`；身份模型对比表同样只取参考族且排除 `logreg`/`svm`。
  因此先跑 ADFNet 再跑 FC，FC 的 `aggregate` 会自动得到完整 8 模型状态对比表与 6 模型身份对比表；
  两侧的 `feature_comparison*` 都会包含外部 `adfnet_t` 的全部族（模型对比表仍按
  `MODEL_COMPARISON_MODELS` 过滤，排除 `adfnet_t`）。
- 外部目录不存在时**不会报错**：Python 自动忽略并写进 `run_manifest.json` 的 `warnings`。
- 需要多个外部目录时用 `;` 分隔（可用环境变量 `EXTERNAL_MAIN_DIRS` 覆盖默认值）；
  设为空串可禁用外部合并：`EXTERNAL_MAIN_DIRS="" bash shell/run_main.sh`。
- 外部目录内容变化（例如后来才跑完 FC）不会自动刷新已有汇总，**需要重跑 `aggregate`**，无需重训：

```bash
cd ADFNet
source shell/config.sh
"$PYTHON" -m bench.cli aggregate
```

推荐运行顺序：**先跑 ADFNet 的 `run_main.sh`，再跑 Fatigue-Contrast-exp 的 `run_main.sh`**。
FC 跑完后 FC 侧对比表已完整；ADFNet 侧若要完整表，再执行上面的 `aggregate` 命令即可。
如果先跑 FC 后跑 ADFNet，则 ADFNet 侧自动完整，FC 侧在 ADFNet 完成后重跑 `aggregate` 即可。

## 8. 输出目录

```
outputs/
  main/
    run_manifest.json          # 汇总清单：本地/外部行数、外部合并 warning、输出列表、ref_family
    summary.md                 # 主实验+统计报告（p/效应量/CI、模型/特征对比、notes）
    state/
      loso/{model}/{family}/seed{seed}/loso_metrics_{all,easy,hard}.csv
      loso/{model}/{family}/seed{seed}/{easy,hard}/loso_metrics_{easy,hard}.csv
      loso_metrics_{all,easy,hard}.csv
      state_summary.csv, state_vs_chance.csv
      feature_comparison.csv, feature_comparison_significance.csv
      model_comparison.csv, model_comparison_significance.csv
    identity/
      loso/{model}/{family}/seed{seed}/identity_metrics.csv
      identity_metrics.csv, identity_protocols.csv, identity_groups.csv
      identity_vs_chance.csv, identity_protocol_vs_chance.csv
      identity_model_comparison.csv, identity_model_comparison_significance.csv
      identity_feature_comparison.csv, identity_feature_comparison_significance.csv
  Supple/
    run_manifest.json, summary.md
    same_recording/
      loso/{model}/{family}/seed{seed}/same_recording_metrics.csv
      same_recording_metrics.csv, same_recording_summary.csv, same_recording_vs_chance.csv,
      run_manifest.json
    synthetic/
      synthetic_results.csv, synthetic_summary.csv, synthetic_zero_fp.csv, run_manifest.json
  cache/
    features/manifest.json      # bench.features 缓存：单层 features/
    features/{family}/{subject}_{task}_{state}.npz
    checkpoints/state/{model}/{family}/seed{seed}/
      loso_metrics_{all,easy,hard}.csv
      all: fold_{subject}/{best.pt,history.csv,fold_metrics.json}
      easy/fold_{subject}/, hard/fold_{subject}/
    markers/...                 # 完成标记、fold 级缓存（可安全删除；删除后会重算）
  logs/
    main/{01_features,02_train_state,03_probe,04_aggregate}.log
    main/{state,identity}__{model}__{family}__seed{seed}[__easy|__hard].log
    Supple/{01_supple,02_aggregate_supple}.log
    Supple/same_recording__{model}__{family}__seed{seed}.log
```

说明：

- 逐 epoch 图片、逐窗口缓存矩阵等不落盘；`history.csv` 与 `best.pt` 等缓存放在 `outputs/cache/`，
  主/补结果严格分目录。
- 状态 `loso_metrics_{all,easy,hard}.csv`：分别对应三个独立训练的状态模型（train_task_mode = all/easy/hard）；
  all 模型评 4 条 held-out 录像，easy/hard 模型各评 2 条同任务录像。每个 CSV 最后两行为 `fold=mean` / `fold=std` 汇总行。
  身份探针只对 all-task 编码器运行，16 协议在 `outputs/main/identity/` 下。
- `outputs/cache/` 与 `outputs/logs/` 是可再生/可清理的；删掉 `cache/` 会重算，删掉 `logs/` 不影响结果，
  但 **`outputs/main/` 与 `outputs/Supple/` 是结果目录，不要随意删除**。
- 具体字段与显著性口径见 [`../docs/BENCHMARK.md`](../docs/BENCHMARK.md)；查看顺序见 `../README.md`。

## 9. 常见问题

| 现象 | 处理 |
|---|---|
| `找不到 outputs/main/run_manifest.json`（run_supple） | 先跑 `bash shell/run_main.sh`；或检查 `OUTPUT_ROOT` 是否与主实验一致 |
| `mamba_ssm` / `ModuleNotFoundError: mamba_ssm` | 远程安装 `mamba-ssm`（CUDA）；本地 smoke 在 `config.sh` 设 `ADFNET_ENCODER="transformer"` |
| 数据目录找不到 | 看 `outputs/logs/main/01_features.log` 报错路径；设 `JSONL_ROOT` / `EYE_ROOT` 为实际数据目录 |
| 改了模型/种子但结果没变 | 已有完成标记；改 `FORCE=1` 重跑（或换 `OUTPUT_ROOT`） |
| 只想重算汇总/合并外部结果 | `source shell/config.sh && "$PYTHON" -m bench.cli aggregate`（或 `aggregate-supple`） |
| 多卡没并行 | 检查 `GPU_IDS` 是否多元素、`BENCH_GPU_IDS` 是否生效（`source shell/config.sh; echo "$BENCH_GPU_IDS"`）；CPU 模式会串行 |
| 想禁用外部合并 | `EXTERNAL_MAIN_DIRS="" bash shell/run_main.sh`（随后重新 aggregate） |
| Windows 本地 | 脚本面向 Linux/远程 bash 4+；Windows 建议 WSL。Git Bash 可用于 `bash -n` 与 `source config.sh` 检查；本地模型/数据测试请用项目 `.testenv` 的 Python + pytest |
