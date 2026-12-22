#!/usr/bin/env bash
# =============================================================================
# shell/config.sh — FatigueGuard 统一实验套件（ADFNet 项目）唯一配置入口
# =============================================================================
#
# 用法（在项目根目录或任意目录均可）：
#   bash shell/run_main.sh      # 主实验：features → train-state → probe → aggregate
#   bash shell/run_supple.sh    # 补实验：supple → aggregate-supple（须先完成主实验）
#   bash shell/run_all.sh       # 依次执行主实验与补实验
#
# 本文件被 run_*.sh 通过 `source` 加载，所有可调参数都在这里修改；
# 不要在本文件写 `set -euo pipefail`（由运行脚本负责），也不要直接执行本文件。
#
# 常用改法：
#   * 换 GPU / 用 CPU：改 GPU_IDS
#   * 换随机种子：改 SEEDS / SUPPLE_SEEDS
#   * 本地无 mamba_ssm 的 smoke：ADFNET_ENCODER="transformer"
#   * 只跑少量 fold / epoch：MAX_FOLDS / MAX_EPOCHS / PATIENCE
#   * 数据或输出路径：JSONL_ROOT / EYE_ROOT / OUTPUT_ROOT（也可用同名环境变量覆盖）
#
# 实验协议与输出结构见 docs/BENCHMARK.md；脚本用法见 shell/README.md。
# 要求 bash（数组与 BASH_SOURCE），不支持 sh/dash。

# ==================== 1. 项目根、Python 与输出根 ====================
# PROJECT_ROOT = 本文件所在 shell/ 的上一级目录（绝对路径）。
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Python 解释器：默认用 PATH 里的 python；也可
#   PYTHON=/opt/conda/envs/fatigue/bin/python bash shell/run_main.sh
# 或直接在此处写死绝对路径。
PYTHON="${PYTHON:-python}"

# 输出根目录：默认 <项目>/outputs；可用环境变量 OUTPUT_ROOT 覆盖（建议绝对路径）。
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs}"

# ==================== 2. 数据根（自动候选 + 外部覆盖） ====================
# 解析顺序（先命中先得）：
#   1) 外部环境变量 JSONL_ROOT / EYE_ROOT（显式指定时直接使用，不再探测）
#   2) $PROJECT_ROOT/../Data/<目录名>                       （本机 / 新服务器布局）
#   3) /bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/<目录名>  （旧服务器路径）
#   4) /bigdisk/shenxy/4080_2/2027ICML/Data/<目录名>               （旧服务器路径）
# 候选都不存在时回落到首选候选（$PROJECT_ROOT/../Data/...），由 Python 报清晰错误。
# jsonl 目录名：20260826_after_tf_calibrate；eye 目录名：20261219_hongmo_eye_metrics_results。
JSONL_DIR_NAME="20260826_after_tf_calibrate"
EYE_DIR_NAME="20261219_hongmo_eye_metrics_results"

_pick_data_root() {
  # 参数：$1 = 显式覆盖值（可为空），其余 = 按优先级排列的自动候选。
  local override="$1"
  shift
  if [ -n "$override" ]; then
    printf '%s\n' "$override"
    return 0
  fi
  local candidate
  for candidate in "$@"; do
    if [ -d "$candidate" ]; then
      printf '%s\n' "$candidate"
      return 0
    fi
  done
  # 全部不存在：返回首选候选，让 bench.features 的错误信息指出实际查找路径。
  printf '%s\n' "$1"
}

JSONL_ROOT="$(_pick_data_root "${JSONL_ROOT:-}" \
  "$PROJECT_ROOT/../Data/$JSONL_DIR_NAME" \
  "/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/$JSONL_DIR_NAME" \
  "/bigdisk/shenxy/4080_2/2027ICML/Data/$JSONL_DIR_NAME")"

EYE_ROOT="$(_pick_data_root "${EYE_ROOT:-}" \
  "$PROJECT_ROOT/../Data/$EYE_DIR_NAME" \
  "/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/$EYE_DIR_NAME" \
  "/bigdisk/shenxy/4080_2/2027ICML/Data/$EYE_DIR_NAME")"
unset -f _pick_data_root

# ==================== 3. 作业范围与调度 ====================
# 物理 GPU 列表（直接作为 CUDA_VISIBLE_DEVICES 的值）：
#   GPU_IDS=(0 1)     两卡并行：每个 GPU 一个 worker 队列，由 bench.cli 调度
#   GPU_IDS=(0 2)     指定物理卡 0 和 2
#   GPU_IDS=(cpu)     串行 CPU（写成空数组 GPU_IDS=() 也是串行 CPU）
# bench.cli 会为每个子 job 设置 CUDA_VISIBLE_DEVICES=<gpu>；运行脚本不传 --device，
# DEVICE 保持 auto 即可（子进程内自动取 cuda:0 / cpu）。
GPU_IDS=(0 1)

# 主实验随机种子：决定每个外层 fold 的 inner-val 2 名人选与训练随机性；
# 外层测试被试始终是固定的 20 人留一。每个种子独立训练/评估一遍。
SEEDS=(25 152 8565)

# 补充实验随机种子（同录像对照按 model×family×seed 运行）。
SUPPLE_SEEDS=(25 152 8565)

# 8 个特征族（顺序即 family 列表顺序；名称必须与 bench/features.py 一致，不要改名）。
FAMILIES=(gaze_target_deviation gaze_target_deviation_adf eye_position eye_motion gaze_angular ear mar face_landmarks)

# 状态识别模型：
#   adfnet   = 完整 ADFNet（Gamma 分布分支 + 时序编码器），只在 ADFNET_FULL_FAMILIES 上训练
#   adfnet_t = ADFNet 时序主干（enable_gamma=false），在全部 8 个特征族上训练
MODELS=(adfnet adfnet_t)
# 状态训练任务模式：all = 四类录像一起训练；easy/hard = 只训练对应任务的 alert+sleepy 两类录像。
# 三种模式各自独立训练一个状态模型，并各自在 held-out 的 all / easy / hard 录像上评估。
TASK_MODES=(all easy hard)
# 身份探针模型：只允许深度模型（logreg/svm 无 64 维表示、不做探针）。
PROBE_MODELS=(adfnet adfnet_t)
# 补充实验（同录像对照）使用的模型。
SUPPLE_MODELS=(adfnet adfnet_t)
# 补充实验使用的特征族：默认与主实验一致。
SUPPLE_FAMILIES=("${FAMILIES[@]}")

# 完整 ADFNet 的训练 / 探针特征族（Gamma 分支依赖任务偏差特征，只在此族上训练）。
ADFNET_FULL_FAMILIES=(gaze_target_deviation_adf)

# ADFNet 时序编码器：远程默认 "mamba"（需要 mamba_ssm 与 CUDA）；
# 本地无 mamba_ssm 时改成 "transformer"（或 "lstm"）做 CPU smoke。
# 仅 ADFNet 项目使用；FC 项目忽略此项。
ADFNET_ENCODER="mamba"

# ==================== 4. 训练与评估超参数（所有模型统一） ====================
MAX_EPOCHS=200           # 最大 epoch（BENCH_EPOCHS）
PATIENCE=50              # early stopping 耐心：连续 50 个 epoch 无提升即停
BATCH_SIZE=64
LEARNING_RATE=0.001      # AdamW lr（OneCycleLR 的 max_lr）
WEIGHT_DECAY=0.0005
GRAD_CLIP=5.0
INNER_VAL=2              # 每个外层 fold 从 19 名训练侧被试中选 2 人做 inner-val
MONITOR="val_auc"        # 早停/选轮指标：inner-val 的窗口级 AUROC（不是 8 条录像的录像级 AUC）
WINDOW_SIZE=256          # 窗口帧数
STRIDE=128               # 窗口步长
EYE_OFFSET="auto"        # auto：n_eye==n_jsonl 用 0；n_eye==n_jsonl+1 删 eye 第 0 帧；否则报错
MAX_FOLDS=0              # 0 = 全部 20 个外层 fold；>0 = 只跑前 N 个（仅 smoke/调试）
FORCE="${FORCE:-0}"      # 0 = 断点续跑（跳过已完成 job）；1 = 忽略完成标记/缓存全部重算
                         # 可改这里，或临时用 FORCE=1 bash shell/run_main.sh 覆盖
DEVICE="auto"            # auto = 有 CUDA 用 cuda:0，否则 cpu；不要传 --device

# ==================== 5. 对比表与跨项目外部合并 ====================
# 模型对比的参考特征族（所有模型都在这个族上比较）。
REF_FAMILY="gaze_target_deviation_adf"
# 状态模型对比表中的模型（ADFNet 项目本地只有 adfnet 在参考族上；其余来自外部合并）。
MODEL_COMPARISON_MODELS=(adfnet transformer lstm timesnet stafnet resnet1d logreg svm)
# 身份探针模型对比表中的模型（不含 logreg/svm）。
IDENTITY_MODEL_COMPARISON_MODELS=(adfnet transformer lstm timesnet stafnet resnet1d)

# 外部项目 outputs/main 目录（多个用 `;` 分隔）；目录不存在时由 Python 自动忽略并写 warning。
# ADFNet 项目默认读取 Fatigue-Contrast-exp 的主结果，用于把 7 个对比模型并入 feature/model
# 对比表（本地行优先去重）。推荐先跑 ADFNet 再跑 FC；ADFNet 侧若要完整 8 模型对比表，
# 在 FC 完成后重新执行 aggregate 即可（无需重训）：
#   source shell/config.sh && "$PYTHON" -m bench.cli aggregate
# 设为空串可禁用外部合并：EXTERNAL_MAIN_DIRS="" bash shell/run_main.sh
EXTERNAL_MAIN_DIRS="${EXTERNAL_MAIN_DIRS-$PROJECT_ROOT/../Fatigue-Contrast-exp/outputs/main}"

# ==================== 6. 补充实验 ====================
# 合成验证：identity injection 强度扫描 × 重复次数；每个模拟录像 34 个 64 维窗口。
SYNTH_STRENGTHS=(0.0 0.05 0.1 0.25 0.5 1.0)
SYNTH_REPEATS=10
SYNTH_WINDOWS=34
SYNTH_NOISE=1.0
SYNTH_SHIFT=1.0

# ==================== 7. 导出 BENCH_* 环境变量 ====================
# bench/config.py 只读 BENCH_*。bash 数组不能直接 export，统一用 "${ARR[*]}" 以空格
# 拼接成字符串；空数组也安全（导出空串，Python 端解析为 []）。
export BENCH_GPU_IDS="${GPU_IDS[*]:-}"
export BENCH_PROJECT="adfnet"
export BENCH_SEEDS="${SEEDS[*]:-}"
export BENCH_FAMILIES="${FAMILIES[*]:-}"
export BENCH_MODELS="${MODELS[*]:-}"
export BENCH_TASK_MODES="${TASK_MODES[*]:-}"
export BENCH_PROBE_MODELS="${PROBE_MODELS[*]:-}"
export BENCH_SUPPLE_MODELS="${SUPPLE_MODELS[*]:-}"
export BENCH_SUPPLE_FAMILIES="${SUPPLE_FAMILIES[*]:-}"
export BENCH_SUPPLE_SEEDS="${SUPPLE_SEEDS[*]:-}"
export BENCH_ADFNET_ENCODER="$ADFNET_ENCODER"
export BENCH_ADFNET_FULL_FAMILIES="${ADFNET_FULL_FAMILIES[*]:-}"
export BENCH_EPOCHS="$MAX_EPOCHS"
export BENCH_PATIENCE="$PATIENCE"
export BENCH_BATCH_SIZE="$BATCH_SIZE"
export BENCH_LR="$LEARNING_RATE"
export BENCH_WEIGHT_DECAY="$WEIGHT_DECAY"
export BENCH_GRAD_CLIP="$GRAD_CLIP"
export BENCH_INNER_VAL="$INNER_VAL"
export BENCH_MONITOR="$MONITOR"
export BENCH_WINDOW_SIZE="$WINDOW_SIZE"
export BENCH_STRIDE="$STRIDE"
export BENCH_EYE_OFFSET="$EYE_OFFSET"
export BENCH_MAX_FOLDS="$MAX_FOLDS"
export BENCH_FORCE="$FORCE"
export BENCH_DEVICE="$DEVICE"
export BENCH_REF_FAMILY="$REF_FAMILY"
export BENCH_MODEL_COMPARISON_MODELS="${MODEL_COMPARISON_MODELS[*]:-}"
export BENCH_IDENTITY_MODEL_COMPARISON_MODELS="${IDENTITY_MODEL_COMPARISON_MODELS[*]:-}"
export BENCH_SYNTH_STRENGTHS="${SYNTH_STRENGTHS[*]:-}"
export BENCH_SYNTH_REPEATS="$SYNTH_REPEATS"
export BENCH_SYNTH_WINDOWS="$SYNTH_WINDOWS"
export BENCH_SYNTH_NOISE="$SYNTH_NOISE"
export BENCH_SYNTH_SHIFT="$SYNTH_SHIFT"
export BENCH_EXTERNAL_MAIN_DIRS="$EXTERNAL_MAIN_DIRS"
export BENCH_JSONL_ROOT="$JSONL_ROOT"
export BENCH_EYE_ROOT="$EYE_ROOT"
export BENCH_OUTPUT_ROOT="$OUTPUT_ROOT"
