# ADFNet：面向任务目标偏差的跨被试疲劳/警觉状态识别与身份探针基准

FatigueGuard 统一实验套件（ICML 2027）的 ADFNet 项目。项目同时承载：

1. **ADFNet 完整模型**（`adfnet`）：以“注视点–任务目标偏差”及其差分/局部均值为输入，
   用 **Gamma 分布对齐分支 + Mamba-MLA 时序编码器** 做跨被试疲劳/警觉状态识别；
2. **ADFNet-T 时序主干**（`adfnet_t`）：去掉 Gamma 分支的同一时序编码器，用于 8 个特征族上的
   特征对比与特征身份探针；
3. **统一基准流程**：8 个逐帧特征族 × 嵌套 LOSO 状态识别（ADFNet 与 7 个对比模型）、
   16 个身份探针协议、同录像对照与合成验证。所有配置集中在 [`shell/config.sh`](shell/config.sh)，
   所有输出由 `bench/` 代码生成，可一键复现。

完整实验协议、指标与字段见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md)；shell 用法见
[`shell/README.md`](shell/README.md)；设计规范见 [`docs/EXPERIMENT_SUITE_SPEC.md`](docs/EXPERIMENT_SUITE_SPEC.md)。

> 旧的 `scripts/`、`configs/` 与旧版文档是历史参考，不在新主流程中；新流程只依赖 `bench/` + `shell/`。
> 旧输出不被读取或复用。

## 快速开始

```bash
cd ADFNet

# 1) 主实验：features → train-state → probe → aggregate
nohup bash shell/run_main.sh > result_20261220_ADFNet.out &

# 2) 补充实验：supple → aggregate-supple（须先完成主实验）
bash shell/run_supple.sh

# 或一次跑完：
bash shell/run_all.sh
```

- 运行前自检：`python -c "import torch, numpy, pandas, scipy, sklearn"`。
- 远程多卡：编辑 [`shell/config.sh`](shell/config.sh) 的 `GPU_IDS=(0 1)`（或 `(0 2)` 等）；
  Python CLI 按 `BENCH_GPU_IDS` 为每个 job 分配 GPU 并行。**不要在运行脚本里传 `--device`**。
- 本地 CPU smoke（无 `mamba_ssm`）：把 `GPU_IDS=(cpu)`、`ADFNET_ENCODER="transformer"`、
  `MAX_FOLDS=1`、`MAX_EPOCHS=1`、`PATIENCE=1`，并用独立 `OUTPUT_ROOT=outputs_smoke`；
  详细样例见 [`shell/README.md`](shell/README.md) §5。**smoke 结果不是论文结果**。
- 换 Python：`PYTHON=/path/to/python bash shell/run_main.sh`（或改 `shell/config.sh` 的 `PYTHON`）。

## 配置入口

只改 [`shell/config.sh`](shell/config.sh)（唯一配置入口；`run_*.sh` 是固定流水线，不接受命令行参数）：

| 配置 | 默认 | 说明 |
|---|---|---|
| `GPU_IDS` | `(0 1)` | 多卡并行；`(0 2)` 指定卡；`(cpu)` 或 `()` 串行 CPU |
| `SEEDS` / `SUPPLE_SEEDS` | `(25 152 8565)` | 决定 inner-val 2 人与训练随机性；外层测试被试固定 |
| `FAMILIES` | 8 族 | `gaze_target_deviation gaze_target_deviation_adf eye_position eye_motion gaze_angular ear mar face_landmarks` |
| `MODELS` / `PROBE_MODELS` / `SUPPLE_MODELS` | `(adfnet adfnet_t)` | 完整 ADFNet 只在参考族上训练；`adfnet_t` 覆盖 8 族 |
| `TASK_MODES` | `(all easy hard)` | 三种状态训练模式：all 用四类录像；easy/hard 只用对应任务的 alert+sleepy 两类 |
| `ADFNET_ENCODER` | `"mamba"` | 远程默认；本地无 `mamba_ssm` 时改 `"transformer"`（或 `"lstm"`） |
| `ADFNET_FULL_FAMILIES` | `(gaze_target_deviation_adf)` | 完整 ADFNet 的输入族 |
| `MAX_EPOCHS` / `PATIENCE` / `BATCH_SIZE` / `LEARNING_RATE` / `WEIGHT_DECAY` / `GRAD_CLIP` | 200 / 50 / 64 / 0.001 / 0.0005 / 5.0 | 所有深度模型统一 |
| `INNER_VAL` / `MONITOR` / `WINDOW_SIZE` / `STRIDE` | 2 / `val_auc` / 256 / 128 | 嵌套 LOSO / 早停 / 窗口 |
| `EYE_OFFSET` / `MAX_FOLDS` / `FORCE` / `DEVICE` | `"auto"` / 0 / 0 / `"auto"` | eye 对齐 / fold 限制 / 强制重算 / 设备 |
| `EXTERNAL_MAIN_DIRS` | `../Fatigue-Contrast-exp/outputs/main` | 外部合并（见下） |
| `SYNTH_*` | 见文件 | 合成验证 |

数据根自动探测：`$PROJECT_ROOT/../Data/...` → 旧服务器 `/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/...`
→ `/bigdisk/shenxy/4080_2/2027ICML/Data/...`；`JSONL_ROOT` / `EYE_ROOT` / `OUTPUT_ROOT` 可用环境变量覆盖。
目录不存在时外部合并自动忽略（Python 写 warning）；数据目录缺失时由 `features` 报清晰错误。
所有配置通过 `BENCH_*` 环境变量传给 `bench/`（`bench/config.py` 是唯一读取处）。

## 目录结构

```
ADFNet/
├── bench/                    # 统一实验套件（本项目独立一份）
│   ├── config.py             # 读取 BENCH_*；项目/模型/特征族默认值
│   ├── features.py           # 8 个特征族提取、eye 对齐、缓存与校验
│   ├── models.py             # adfnet / adfnet_t 统一适配器（64 维表示）
│   ├── training.py           # 嵌套 LOSO、状态训练、早停、评估、checkpoint
│   ├── probes.py             # 16 个身份探针协议
│   ├── supple.py             # 同录像对照 + 合成验证
│   ├── aggregate.py          # 汇总表、显著性、外部合并、run_manifest
│   ├── stats.py              # Wilcoxon / Holm / 配对单位
│   ├── data.py, cli.py       # 数据/窗口与 CLI
├── src/models/adfnet.py      # ADFNet 网络（Gamma 分支 + 时序编码器 + 64 维表示）
├── shell/
│   ├── config.sh             # ★ 唯一配置入口
│   ├── run_main.sh           # 主实验
│   ├── run_supple.sh         # 补充实验
│   ├── run_all.sh            # main + supple
│   └── README.md             # 脚本/GPU/数据路径/输出说明
├── docs/BENCHMARK.md         # 完整实验协议、指标、输出与统计口径
├── tests/                    # 单元测试（pytest）
├── outputs/                  # 运行后生成（main/、Supple/、cache/、logs/）
├── scripts/, configs/        # 旧实验代码与配置（历史参考，不在新主流程中）
└── requirements.txt
```

`scripts/`、`configs/` 等旧目录不会被新流程读取；新流程的模型源只涉及 `src/models/adfnet.py` 与
`bench/models.py`。

## 输出

运行后在 `outputs/` 下生成（完整结构见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md) §9）：

```
outputs/
  main/
    run_manifest.json, summary.md
    state/   loso/..., loso_metrics_{all,easy,hard}.csv, state_summary.csv,
             feature_comparison*.csv, model_comparison*.csv
    identity/ loso/..., identity_metrics.csv, identity_protocols.csv, identity_groups.csv,
             identity_vs_chance.csv, identity_model_comparison*.csv,
             identity_feature_comparison*.csv
  Supple/
    summary.md, run_manifest.json
    same_recording/ ...    # 同录像对照
    synthetic/ ...         # 合成验证
  cache/                  # 特征缓存、checkpoint/history、完成标记（可再生）
                          # 每个 seed 目录还含 loso_metrics_{all,easy,hard}.csv
  logs/main/, logs/Supple/ # 阶段日志 + 逐 job 日志
```

- 主指标：**窗口级 AUROC**（与旧 ADFNet `loso_metrics_all.csv` 一致；`window_*` 为同值别名）；
  `recording_*` 为录像级辅助指标（4 条 held-out 录像先平均窗口概率，粒粗且易饱和，不用于选轮）。
  早停/选轮用 inner-val 的**窗口级** `val_auc`；显著性以“每个外层 fold 的多种子平均值”为配对单位
  （n=20）做 Wilcoxon + Holm。
- **状态训练任务模式**：`TASK_MODES=(all easy hard)`。每个模型独立训练三个状态模型：`all` 用
  easy/hard × alert/sleepy 四类录像；`easy` 只用 easy-alert/easy-sleepy；`hard` 只用 hard-alert/hard-sleepy。
  评估时 `all` 模型在 4 条 held-out 录像上，`easy` 模型在 2 条 easy held-out 上，`hard` 模型在
  2 条 hard held-out 上（各训各评）；每行 `train_task_mode` 与 `eval_task` 对应。
- `history.csv` 每个 epoch 训练结束即写入：含 train/val 的 loss、窗口级 AUC/Acc/F1/Precision/Recall/
  Balanced Acc/混淆矩阵、录像级辅助指标，以及选轮与早停状态列；每个 seed 目录
  `cache/checkpoints/state/{model}/{family}/seed{seed}/` 下还有 `loso_metrics_{all,easy,hard}.csv`
  可直接查看，分别对应 all/easy/hard 三个独立训练模型；`all` 的 fold 目录在 seed 根目录，
  easy/hard 的 fold 目录在 `seed{seed}/easy/`、`seed{seed}/hard/`。文件最后两行固定为
  `fold=mean` 与 `fold=std`；身份探针只对 all-task 编码器运行，16 协议在 `main/identity/` 输出。
- **统计展示**：`state_summary.csv`、`identity_groups.csv`、`identity_protocols.csv` 等含 95% CI；
  `state_vs_chance.csv`、`identity_vs_chance.csv`、`identity_protocol_vs_chance.csv` 给出一侧
  Wilcoxon vs chance、rank-biserial 效应量与 bootstrap CI；两两比较显著性表含 p_raw/p_holm、
  均值差 CI、效应量及其 CI。`main/summary.md` 会集中展示这些结果。
- 身份探针：冻结编码器，对 19 名训练侧被试的录像 64 维平均表示做 19 类逻辑回归；
  4 个池化协议（38/38）+ 12 个单元对协议（19/19），chance = 1/19。
- 补充实验：同录像前后半段对照（同录像上界）；合成验证（identity 注入强度扫描与零注入假阳性）。

## 远程环境

- 依赖：Python（建议 3.10+）、**PyTorch**、`numpy`、`pandas`、`scipy`、`scikit-learn`；
  主流程**不依赖 PyYAML / tqdm / timm / torchvision**（`bench/` 不读 YAML、不用 tqdm）。
- ADFNet 默认 `ADFNET_ENCODER="mamba"`：远程需安装 `mamba-ssm`（及对应 CUDA/PyTorch，按官方说明安装）。
  本地无 `mamba_ssm` 时设 `ADFNET_ENCODER="transformer"`（或 `"lstm"`）跑 CPU smoke。
- 远程建议 `tmux` / `screen` / `nohup` 运行；日志在 `outputs/logs/`。多卡用 `GPU_IDS`，不要传 `--device`。
- 本地（Windows）模型/数据测试用项目 `.testenv` 的 Python + `pytest`；shell 面向 Linux/远程 bash 4+。

## 实验结果查看顺序

1. `outputs/main/summary.md`（先看概览与 warnings）。
2. 状态模型对比（按 train_task_mode=all/easy/hard）：`outputs/main/state/model_comparison.csv`
   → `model_comparison_significance.csv`；单模型/家族 vs chance 看 `state_vs_chance.csv`。
3. 特征族对比：`outputs/main/state/feature_comparison.csv` → `feature_comparison_significance.csv`。
4. 身份探针：
   - 模型对比：`outputs/main/identity/identity_model_comparison.csv` → 显著性表；
   - 特征对比：`outputs/main/identity/identity_feature_comparison.csv` → 显著性表；
   - 明细：`identity_protocols.csv`、`identity_groups.csv`、`identity_vs_chance.csv`、
     `identity_protocol_vs_chance.csv`、`loso/.../identity_metrics.csv`。
5. 补充实验：`outputs/Supple/summary.md`；
   `same_recording/same_recording_summary.csv` + `same_recording_vs_chance.csv`；
   `synthetic/synthetic_summary.csv` + `synthetic_zero_fp.csv`。
6. 需要核对口径时看 `docs/BENCHMARK.md` 与 `outputs/main/run_manifest.json`
   （时间、外部合并行数、warnings、ref_family）。

## 与 Fatigue-Contrast-exp 项目的关系

- 两个项目是同一实验套件的两个独立实现：**共享**相同的数据、8 特征族、嵌套 LOSO、16 身份探针协议、
  训练超参、统计口径；各自维护一份等价的 `bench/` 与 shell，不跨项目 import 代码。
- **分工**：
  - 本项目（ADFNet）提供：完整 `adfnet`、时序主干 `adfnet_t`、ADFNet 的特征/身份/补充实验；
  - [`Fatigue-Contrast-exp`](../Fatigue-Contrast-exp/README.md) 提供：5 个深度对比模型
    （`transformer`、`lstm`、`timesnet`、`stafnet`、`resnet1d`）与 2 个传统基线（`logreg`、`svm`）。
- **外部合并**：本项目 `aggregate` 默认读取 `../Fatigue-Contrast-exp/outputs/main` 下的
  `state/loso_metrics_all.csv` 与 `identity/identity_metrics.csv`，与本地结果去重合并（本地行优先；
  目录不存在时自动忽略并写 warning）。合并后的**全部行**用于 `feature_comparison*` 与
  `identity_feature_comparison*`；`model_comparison*` / `identity_model_comparison*` 再按模型列表与
  参考族 `gaze_target_deviation_adf` 限定。
- **推荐顺序**：先跑 ADFNet，再跑 Fatigue-Contrast-exp；FC 的 `aggregate` 会自动得到完整
  **8 个状态模型**与 **6 个深度身份模型**的对比表。ADFNet 侧若也要完整表，在 FC 完成后重跑
  `aggregate` 即可（无需重训）：

  ```bash
  cd ADFNet
  source shell/config.sh
  "$PYTHON" -m bench.cli aggregate
  ```

- `adfnet_t` 只用于特征对比与特征身份探针，不进入模型对比表；`logreg`/`svm` 只做状态识别，
  不进入任何身份表。细节见 [`docs/BENCHMARK.md`](docs/BENCHMARK.md) §11。
