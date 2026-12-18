# ADFNet：任务锚定行为表征与跨对象身份审计（ICML 2027）

本仓库包含两部分工作：

1. **ADFNet 模型**：以“注视点—任务目标距离”（Attention Deviation Flow, ADF）为输入，用 Gamma 分布对齐 + Mamba-MLA 时序编码做跨被试疲劳/警觉状态识别；
2. **跨条件身份审计**：用冻结表征上的后置身份探针，检验行为表征中身份信息的可解码性沿条件轴（任务难度、疲劳/警觉状态）的差异与边界。

实验设计与判定分支见仓库上一级的 `ICML-2027-改投计划-v2.md`；结果记录模板与主张讨论见 [`docs/ANALYSIS.md`](docs/ANALYSIS.md)。整套流程只依赖本次运行按 `shell/config.sh` 中的新随机种子产生的结果，不依赖任何旧输出。

---

## 1. 数据与特征

### 1.1 数据集

FatigueGuard（私有）：20 名被试 × {easy, hard} × {alert, sleepy}，共 80 条录像。每条录像的 jsonl 逐帧记录包括：

- `deviation_px_before_calibrate` / `deviation_px_after_calibrate`：校准前后的注视-目标偏差；
- `gaze_screen_tf_calibrate_xy_px`、`target_xy_px`、`target_centers_xy_px`：校准后注视点与目标坐标；
- `facial_landmark_35`、`RetinaFace_landmarks`、`face_detection_bbox`、`pitch_yaw_rad`：人脸几何；
- `confidence`、`gaze_xyz`、`frame_idx` 等。

数据根目录在 `configs/default.yaml` 的 `data.root`（服务器路径
`/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate`）。
另有 GAIPAT 公开数据集的读取代码，用于旧版跨数据集实验；当前核心主张实验**不使用** GAIPAT。

### 1.2 统一特征表

`scripts/build_feature_tables.py` 把每条录像变成逐帧数组 `[n_frames, C]` 并记录原始帧号 `frame_idx`。五个特征族对齐到同一条帧轴（jsonl 行序），窗口统一为 256 帧、步长 128：

| 族 | 通道数 | 内容 | 来源 |
|---|---|---|---|
| `adf` | 3 | 注视-目标偏差、差分、16 帧滑动均值；与主模型输入逐位一致 | jsonl |
| `gaze` | 5 | 校准后注视点的 vx、vy、速度大小、加速度、方向余弦；不含任务目标信息 | jsonl |
| `face` | 73 | 按人脸框归一化的 35 点关键点（70 维）+ pitch、yaw + 缺失指示 | jsonl |
| `ear` | 8 | EAR 的 db4 三层小波包能量，`log10(1+x)` | `Data/Datapreprocess_mdfg_*` |
| `blink` | 5（整批原始事件为 7） | 眨眼事件按 0.5 s 分箱：起始数、闭眼占比、平均时长、平均闭眼 EAR、距上次眨眼秒数 | `Early-Drowsiness-Detection/artifacts/blink_events` |

说明：原仓库里的 blink 事件文件已被 per-individual z-score 原地覆盖；整批事件文件都是原始值时才启用第 6/7 通道（幅度、速度），否则全部用 5 通道。同一族内通道数不一致时 `validate_feature_tables.py` 会失败。

---

## 2. 模型与审计对象

- **ADFNet**（`src/models/`）：时序分支（Mamba-MLA，2 层，d=128）+ 分布分支（Gamma 参考分布特征：平均似然、Wasserstein 距离）+ `VigilanceHead`，融合维度 192。清洗版不含 GRL 与 Soft-DTW。
- **审计对象**：冻结的 ADFNet 融合表征 `fusion_feature`（以及时序分支 `temp_feature`、分布分支 `dist_feature`、分布分支输入 `dist_stats`）。
- **同一分类器**：做“同一分类器 × 多特征族”对比时，使用 ADFNet 时序分支 + `VigilanceHead`（`--ablation enable_gamma=false`），只改输入通道数；输入在训练折内做逐通道 z-score。
- **字段约定**：标签 0=alert、1=sleepy；任务 easy/hard；录像键 `<被试>_<任务>_<状态>`（如 `01_easy_alert`）。

---

## 3. 实验清单（验证核心主张）

核心问题：行为表征中的跨对象身份可解码性是否分维度、有边界；它是信息缺失、条件位移遮蔽、探针能力不足，还是监督轴效应。

| 编号 | 要回答的问题 | 脚本 | 主要输入 | 主要输出 | 判定要点 |
|---|---|---|---|---|---|
| T1.1 同条件上界 | 同录像内身份可分性、探针检出能力 | `scripts/audit/t1_same_condition.py` | `probe_cache` | `probe_audit/same_condition/` | 四单元都 ≥3× 机会 → 警觉轴零结果是迁移失败而非信息缺失 |
| T1.2 位移预算与对齐 | 轴间差异是否由条件位移造成 | `scripts/audit/t1_shift_budget.py` | `probe_cache` | `probe_audit/shift_budget/` | 中心化/CORAL 后警觉轴 ≥2× 机会且 ≥ 任务轴对齐后的一半 → 位移遮蔽；所有对齐下 <1.5× 机会 → 信息缺失 |
| T1.3 单元对矩阵 | 轴效应是否只是“两侧各混两种条件”的假象 | `scripts/audit/t1_cell_matrix.py` | `probe_cache` | `probe_audit/cell_matrix/` | 单轴任务 ≫ 单轴状态仍成立 |
| T1.4 探针能力扫描 | 警觉轴接近机会是否因为探针能力不足 | `scripts/audit/t1_capacity_ladder.py` | `probe_cache` | `probe_audit/capacity/` | 任一口径抬到 ≥2× 机会 → 限定为“线性、录像级、2-shot 口径” |
| T1.5 同一分类器 × 特征族 | 模式是否 ADF 特有 | `scripts/run_loso.py`、`scripts/dump_probe_features.py`、`scripts/audit/t1_feature_family.py` | `feature_tables`、`probe_cache_family` | `probe_audit/feature_family/main_table.csv` | 人脸两轴都高且只有 ADF 在警觉轴接近机会 → ADF 特有；各族同向 → 普遍现象 |
| T1.5c 无训练参照 | 模式是否在输入几何里就已存在 | `scripts/audit/t1_raw_feature_probe.py`、`scripts/audit/t1_random_encoder_probe.py` | `feature_tables` | `probe_audit/raw_feature_probe/`、`random_encoder/` | 原始统计量或未训练编码器已呈轴间差异 → 模式来自输入 |
| T1.5d 分支归因 | 身份信息在 ADFNet 哪个分支 | `scripts/audit/t1_branch_attribution.py` | `probe_cache` | `probe_audit/branch/` | fusion / temp / dist / dist_stats 对比 |
| T1.6 统计口径 | 轴间差是否受试者级显著、是否由退化预测器造成 | `scripts/audit/t1_stats.py` | `probe_cache` | `probe_audit/stats/` | 受试者级 Wilcoxon + 随机化检验 + Holm |
| T1.7 混杂审计 | 状态/身份能否只靠非行为量预测 | `scripts/audit/t1_nuisance_audit.py` | jsonl | `probe_audit/nuisance/` | 仅非行为量 LOSO 窗口 AUC ≥0.9 → 基准被混杂；任务轴身份残留若可由非行为量解码 → 伪影 |
| T1.8 简单基线 | 简单分类器是否已接近主模型 | `scripts/audit/t1_threshold_baseline.py`、`scripts/baseline_logreg.py` | `feature_tables` | `probe_audit/threshold/`、`outputs/baselines/` | 基线接近 → 不做方法/SOTA 主张 |
| T2.1 监督轴互换 | 身份残留是否跟随监督轴 | `scripts/audit/t2_supervision_swap.py` | `probe_cache_swap`、`probe_cache` | `probe_audit/supervision_swap/` | swap 镜像（任务轴≈机会、警觉轴≫机会）→ 命题升级为“身份残留跟随监督轴” |
| T2.2 模型变体 | 轴间差异是否依赖模型结构/分布族/自校准 | `scripts/audit/t2_model_variants.py` | `probe_cache_variants` | `probe_audit/model_variants/` | 各变体同向 → 结论稳定 |
| T2.3 记忆化对照 | 泄漏是否被训练记忆抬高 | `scripts/audit/t2_memorization.py` | `probe_cache_mem` | `probe_audit/memorization/` | trained/touched ≫ untouched → 以未见过被试为准 |
| T2.4 载体分析 | 身份信息在静态水平还是动态变化 | `scripts/audit/t2_carrier_analysis.py` | `feature_tables` | `probe_audit/carrier/` | 静态主导 → 校准/几何伪影；动态主导 → 个体策略 |
| T3.1 合成验证 | 协议能否恢复注入残留并区分机制 | `scripts/audit/t3_synthetic.py` | `probe_cache`（取位移比） | `synth_audit/` | 检出限、假阳性率、masking / capacity 反例 |
| T3.2 聚合指标对比 | MMD 与身份探针何时背离 | `scripts/audit/t3_mmd_vs_probe.py` | 合成数据 | `synth_audit/mmd_vs_probe/` | 仅作引言动机 |
| T4.1 跨任务迁移 | 跨任务状态识别性能基准 | `scripts/audit/t4_cross_task_transfer.py`（模型由 `tier4_consequence.sh` 现场训练） | `cross_task_models/{easy,hard}_seed<S>` | `probe_audit/cross_task/` | within / cross 迁移差 |
| T4.2 泄漏-迁移关系 | 审计是否有预测价值 | `scripts/audit/t4_leakage_vs_transfer.py` | `probe_cache`、跨任务结果、少被试/短窗口结果 | `probe_audit/leakage_vs_transfer/` | 泄漏与迁移的相关 |
| T4.3 按轴缓解 | 去掉身份子空间是否降泄漏且保状态精度 | `scripts/audit/t4_mitigation.py` | `probe_cache` | `probe_audit/mitigation/` | 任务轴身份准确率降幅 ≥50%，状态不降 |

统一口径：闭集身份探针、外层留一被试（探针只用训练侧 19 名被试，机会 1/19）；录像级为主、窗口级为辅；四种混合协议 `alert→sleepy`、`sleepy→alert`、`easy→hard`、`hard→easy`，另加同录像前后半作为上界。T1.5 特征族对比使用 3 个种子，主模型使用 5 个种子。

---

## 4. 代码结构与数据流

```
jsonl / MDFG npy / blink 事件 CSV
        │  scripts/build_feature_tables.py
        ▼
outputs/feature_tables/{adf,gaze,face,ear,blink}/*.npz + index.json
        │  scripts/run_loso.py（主模型 / 特征族 / 变体 / 监督轴互换 / 记忆化 / 少被试 / 短窗口）
        ▼
outputs/<run>/loso_XX_<task>/{best.pt, final_metrics.csv} + loso_metrics_<task>.csv
        │  scripts/dump_probe_features.py（冻结编码器，前向 80 条录像）
        ▼
outputs/probe_cache*/[model_tag/]seed<S>/loso_<XX>.npz
        │  scripts/audit/t*.py（只读缓存，CPU）
        ▼
outputs/probe_audit/<实验>/runs.csv, predictions.csv, per_identity.csv, *summary*.csv, report.md
```

### 4.1 目录

```
ADFNet/
├── configs/default.yaml          # 训练配置（数据路径、模型、训练、消融开关）
├── shell/
│   ├── config.sh                 # 统一配置：随机种子、路径、GPU、等待时间
│   ├── _lib.sh                   # run_stage / run_bg / wait_all 等公共函数
│   ├── tier0_prepare.sh          # 特征表 + 校验 + 主模型训练 + 缓存
│   ├── tier1_audit.sh            # T1.1–T1.8 + 特征族训练/缓存/审计
│   ├── tier2_generalization.sh   # T2.1–T2.4
│   ├── tier3_synthetic.sh        # T3.1–T3.2
│   ├── tier4_consequence.sh      # T4.1–T4.3
│   └── run_all_tiers.sh          # 顺序运行多个 tier
├── scripts/
│   ├── build_feature_tables.py   # 五个特征族建表
│   ├── validate_feature_tables.py# 帧轴 / 窗口数 / 通道一致性校验
│   ├── run_loso.py               # LOSO 训练（特征族、标签互换、嵌套选轮、少被试、窗口覆盖）
│   ├── dump_probe_features.py    # 窗口级特征缓存
│   ├── baseline_logreg.py        # T1.8 逻辑回归基线
│   ├── identity_probe.py         # 旧版录像级身份探针（保留，不在新流程中使用）
│   ├── train.py / evaluate.py / run_group_kfold.py  # 通用训练/评估工具（不在新流程中使用）
│   ├── audit/                    # 每个实验一个脚本（t1_*.py, t2_*.py, t3_*.py, t4_*.py, _common.py）
│   └── 其它旧脚本                # 早期消融/MMD/统计/可视化脚本，保留但不在新流程中使用
├── src/
│   ├── audit/                    # 模型无关审计包（protocols/probes/alignment/stats/cache/synthetic/pipeline/report）
│   ├── data/                     # dataset、feature_dataset、feature_families、factory、split、io、features
│   ├── models/                   # ADFNet、DistributionBranch、Mamba/LSTM/Transformer、VigilanceHead
│   ├── training/                 # trainer、losses、metrics、probe、seed
│   └── utils/                    # config、logging、optimizer/scheduler
├── docs/ANALYSIS.md              # 结果记录与主张讨论（新结果产出后填写）
└── tests/                        # 单元测试
```

关键实现：

- `src/audit/protocols.py`：条件单元、四种混合协议、12 个单元对、同录像前后半；
- `src/audit/probes.py`：录像级 / 窗口级、线性 / SVM / MLP / GBDT、k-shot、C / PCA 扫描；
- `src/audit/alignment.py`：位移预算、条件中心化、CORAL、LDA 残差化、身份子空间主角度；
- `src/audit/stats.py`：精确 Wilcoxon、rank-biserial、Hodges–Lehmann、Holm、随机化检验；
- `src/audit/synthetic.py`：合成数据生成（共享/轴特异身份码、条件位移）与协议评估；
- `src/audit/cache.py`：读取窗口级特征缓存；
- `src/data/feature_families/`：`adf`、`gaze`、`face`（jsonl），`ear`（MDFG npy），`blink`（事件 CSV）。

### 4.2 特征缓存内容

`outputs/probe_cache*/[model_tag/]seed<S>/loso_<XX>.npz` 每个折一个，`N` 为 80 条录像的窗口数：

- 元数据：`recording_id`、`subject_id`、`task_type`、`label`、`window_idx`、`window_start_frame`；
- 表征：`fusion[N,192]`、`temp[N,128]`、`dist[N,64]`、`dist_stats[N,2]`、`logit[N]`；
- 输入统计量：`raw_stats[N,K]`、`raw_stats_names[K]`；
- `meta_json`：种子、折、模型标签、特征族、训练目标、`heldout_subjects`、窗口参数、每条录像的帧数/窗口数/跳帧数、checkpoint 路径。

审计脚本的通用输出：`runs.csv`（每次探针一行）、`predictions.csv`、`per_identity.csv`、`report.md`（部分脚本另有 `summary.json`）。

---

## 5. 运行方式

### 5.1 配置

所有运行参数统一在 `shell/config.sh` 中修改，tier 脚本自动 `source` 它：

- **随机种子**（非连续随机数，固定以保证可复现）：
  - `MAIN_SEEDS=(25 156 8565 421 565)`：主模型 5 个种子 / Tier 1 身份审计；
  - `FAMILY_SEEDS=(55 76 562)`：特征族 3 个种子；
  - `SWAP_SEEDS=(446 235 96)`：监督轴互换 3 个种子；
  - `VARIANT_SEED=364819`、`MEM_SEED=729405`、`FEW_SEED=506317`、`SHORT_SEED=846209`；
  - `EASY_SEEDS=(584201 913764 267530)`、`HARD_SEEDS=(718406 352918 841057)`：T4.1 的
    easy-only / hard-only 状态模型（每个任务 3 个种子，由 `tier4_consequence.sh` 现场训练）；
  - 种子通过 `run_loso.py --seed` 传入，输出目录按 `seed<S>` 命名，审计脚本用同一组 `--seeds` 读取缓存。
- 数据与路径：`CONFIG`、`JSONL_ROOT`、`MDFG_DIRS`、`BLINK_EVENTS_DIR`；
- 输出目录：`TABLES`、`CACHE`、`CACHE_FAM`、`CACHE_SWAP`、`CACHE_VARIANTS`、`CACHE_MEM`、`CROSS_TASK_MODEL_OUT`、`AUDIT`、`SYNTH_OUT` 等；
- 运行设置：`GPU0`、`GPU1`、`FORCE`、`SLEEP_AFTER_STAGE`。

GPU 指定方式：训练任务通过 `CUDA_VISIBLE_DEVICES=<物理卡号>` 启动，进程内统一使用
`cuda:0`（即 `configs/default.yaml` 的默认设备），因此所有命令**不传 `--device`**；
不要在 `CUDA_VISIBLE_DEVICES=1` 时再写 `--device cuda:1`。

### 5.2 命令

在服务器上从 `ADFNet/` 目录执行：

```bash
nohup bash shell/tier0_prepare.sh        > result_tier0.out &  # 特征表 → 校验 → 主模型 5 种子训练 → 主模型缓存
nohup bash shell/tier1_audit.sh          > result_tier1.out &  # T1.1–T1.8 + 特征族训练/缓存/审计
nohup bash shell/tier2_generalization.sh > result_tier2.out &  # T2.1–T2.4
nohup bash shell/tier3_synthetic.sh      > result_tier3.out &  # T3.1–T3.2
nohup bash shell/tier4_consequence.sh    > result_tier4.out &  # T4.1–T4.3
nohup bash shell/run_all_tiers.sh        > result_tier_all.out &  # 全部按顺序运行
nohup bash shell/run_all_tiers.sh 0 1    > result_tier_all_0_1.out &  # 只跑 Tier 0、Tier 1


bash shell/run_all_tiers.sh


```

Tier 4 的跨任务迁移（T4.1）会先由 `tier4_consequence.sh` 现场训练 easy-only / hard-only 的
LOSO 状态模型（`outputs/cross_task_models/{easy,hard}_seed<S>/loso_XX_<task>/best.pt`，共 6 个
训练，每次约 1 小时，2 张卡约 3 小时），再用 `t4_cross_task_transfer.py` 在同一留出被试的
两种任务录像上评估 within / cross；不依赖任何既有 checkpoint，也不需要手工设置
`EASY_RUN_DIR` / `HARD_RUN_DIR`。只重跑已有结果时，已完成的训练会被哨兵跳过。

### 5.3 脚本行为

- 每个阶段用 `nohup python ... > outputs/logs/tier<N>/<阶段>.out 2>&1 &` 启动并等待；
- 训练阶段每次同时提交 2 个任务（各占一张 GPU），两个都结束后再提交下一对；
- 每个阶段结束后等待 `SLEEP_AFTER_STAGE` 秒（默认 10）；
- 断点续跑：已存在的哨兵文件（如 `loso_metrics_all.csv`、`runs.csv`）会跳过对应阶段；`FORCE=1` 忽略哨兵重跑；
- 任一阶段失败立即停止并打印日志路径；
- 特征表与校验每次都会运行，保证特征表与代码一致。

依赖：numpy、pandas、scikit-learn；训练与 `dump_probe_features.py` 需要 torch，Mamba 编码器另需 `mamba-ssm`；T4.1 也需 torch。`pytest` 用于测试。

### 5.4 常用参数摘要

`scripts/run_loso.py`：
- `--feature-family adf|gaze|face|ear|blink`：使用统一特征表；缺省用原生 ADF；
- `--target state|task`：训练标签是状态还是任务难度（T2.1）；
- `--inner-val-subjects N`：从训练被试中抽 N 人做内层验证用于选轮，留出被试只评估一次；
- `--train-subjects-n N --train-subjects-rep R`：少被试训练（T2.3、T4）；
- `--data-override key=value`：覆盖窗口/步长等（T4 短窗口）；
- `--ablation ...`：`enable_gamma=false`、`temporal_encoder=transformer`、`reference_distribution=gaussian`、`enable_group_prior=false` 等。

其它脚本的参数、输入输出与判定见各脚本的 `--help` 与上方实验表；`scripts/audit/t1_*.py` 的公共参数为 `--cache`、`--seeds`、`--folds`、`--model-tag`、`--feature`、`--out`。

### 5.5 特征表手动命令

```bash
python scripts/build_feature_tables.py --family adf   --jsonl-root "$JSONL_ROOT" --out outputs/feature_tables
python scripts/build_feature_tables.py --family gaze  --jsonl-root "$JSONL_ROOT" --out outputs/feature_tables
python scripts/build_feature_tables.py --family face  --jsonl-root "$JSONL_ROOT" --out outputs/feature_tables
python scripts/build_feature_tables.py --family ear   --mdfg-dir "$MDFG_DIRS" --out outputs/feature_tables
python scripts/build_feature_tables.py --family blink --blink-events-dir "$BLINK_EVENTS_DIR" --out outputs/feature_tables
python scripts/validate_feature_tables.py --tables outputs/feature_tables --jsonl-root "$JSONL_ROOT" --check-dataset
```

先建 `adf` 以写出 `_frame_index.npz`，其余族会读取它对齐；`gaze`、`face` 也读 jsonl 帧轴。

---

## 6. 输出与检查

| 阶段 | 产物 |
|---|---|
| 特征表 | `outputs/feature_tables/<族>/*.npz`、`index.json`、`_frame_index.npz`、`validation_report.json` |
| 主模型 | `outputs/main_nested/seed<S>/loso_XX_all/{best.pt,history.csv,final_metrics.csv}`、`loso_metrics_all.csv`、`hparams.json` |
| 特征族 | `outputs/family/<族>_mamba_seed<S>/...` |
| 其它训练 | `outputs/swap_task/`、`outputs/variants/`、`outputs/mem/`、`outputs/few/`、`outputs/short/` |
| 缓存 | `outputs/probe_cache*/...`（每个模型/折一个 npz） |
| 审计 | `outputs/probe_audit/<实验>/`（`runs.csv`、`predictions.csv`、`per_identity.csv`、汇总 CSV、`report.md`、部分 `summary.json`） |
| 合成验证 | `outputs/synth_audit/` |
| 日志 | `outputs/logs/tier<N>/<阶段>.out` |

检查建议：

- 特征表：`validate_feature_tables.py` 输出 `OK` 且 `failures` 为空；`blink` 的通道数一致；
- 主模型：`loso_metrics_all.csv` 的 `selection` 列应为 `nested`（嵌套选轮）；
- 审计：各实验 `report.md` 中 `chance` 为 1/19，退化预测器比例（`degenerate_rate`）应接近 0；
- 统计：T1.6 的 `protocol_tests.csv`、`summary.json` 给出受试者级与随机化 p 值。

---

## 7. 测试

```bash
pytest tests/test_identity_probe.py tests/test_probe_audit.py tests/test_feature_tables.py tests/test_synthetic.py -q
```

- 与审计和特征表相关的测试只需要 numpy / pandas / scikit-learn；
- `tests/test_dataset.py`、`test_model_forward.py`、`tests/test_ablation.py` 等需要 torch；Mamba 相关部分在无 CUDA 环境自动跳过。

---

## 8. 旧版脚本说明

为保留历史实现，以下脚本仍在仓库中，但**新流程不使用**，也不依赖它们的输出：

- `scripts/identity_probe.py`、`src/training/probe.py`：最早期的录像级身份探针实现；新流程改用 `dump_probe_features.py` + `scripts/audit/`；
- `scripts/audit/t0_regression.py`：旧版回归对照（对比旧探针产物），新流程不需要；
- 早期消融/MMD/统计/可视化脚本（`run_ablation.py`、`*_MMD.py`、`significance_test*.py`、`compute_ci.py`、`check_session_confound.py`、`visualize_*.py` 等）保留作历史参考，不作为当前实验证据。

新流程从 `shell/tier0_prepare.sh` 开始，按全新随机种子与全新输出目录生成所有结果；**不使用**旧的 42–46 输出或旧 identity_probe 结果。

---

## 9. 结果分析与主张

结果记录模板、实验判据与主张表述讨论见 [`docs/ANALYSIS.md`](docs/ANALYSIS.md)。该文件在新结果产出后按当前实验顺序填写；当前版本不引用任何旧结果。
