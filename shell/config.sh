#!/usr/bin/env bash
# ADFNet 身份审计：所有 tier 脚本共用的配置。
#
# 修改本文件即可调整随机种子、数据路径、输出目录、GPU、等待时间等。
# 随机种子不要使用连续的 42–46；下面是非连续的随机种子，固定下来以保证可复现。
# 整套流程只依赖本次按这些种子新产生的输出，不依赖任何旧结果。

# ==================== 随机种子 ====================
# 主模型（Tier 0 的 main_nested 与 Tier 1 的身份审计）：5 个非连续种子
MAIN_SEEDS=(25 156 8565 421 565)
# 同一分类器 × 特征族（T1.5）：3 个非连续种子
FAMILY_SEEDS=(55 76 562)
# 监督轴互换（T2.1）：3 个非连续种子
SWAP_SEEDS=(446 235 96)
# 单种子实验：模型变体（T2.2）、记忆化（T2.3）、少被试（T4）、短窗口（T4）
VARIANT_SEED=364819
MEM_SEED=729405
FEW_SEED=506317
SHORT_SEED=846209
# T4.1 跨任务迁移：easy-only / hard-only 状态模型（每个任务 3 个种子）
EASY_SEEDS=(584201 913764 267530)
HARD_SEEDS=(718406 352918 841057)

# ==================== 数据与配置 ====================
CONFIG="configs/default.yaml"
JSONL_ROOT="/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate"
MDFG_DIRS="/bigdisk/shenxy/4080_2/2027ICML/Data/Datapreprocess_mdfg_easy,/bigdisk/shenxy/4080_2/2027ICML/Data/Datapreprocess_mdfg_hard"
BLINK_EVENTS_DIR="/bigdisk/shenxy/4080_2/2027ICML/Early-Drowsiness-Detection/artifacts/blink_events"

# ==================== 输出目录 ====================
TABLES="outputs/feature_tables"
CACHE="outputs/probe_cache"
CACHE_FAM="outputs/probe_cache_family"
CACHE_SWAP="outputs/probe_cache_swap"
CACHE_VARIANTS="outputs/probe_cache_variants"
CACHE_MEM="outputs/probe_cache_mem"
AUDIT="outputs/probe_audit"
SYNTH_OUT="outputs/synth_audit"
MAIN_OUT="outputs/main_nested"
FAMILY_OUT="outputs/family"
SWAP_OUT="outputs/swap_task"
VARIANT_OUT="outputs/variants"
MEM_OUT="outputs/mem"
FEW_OUT="outputs/few"
SHORT_OUT="outputs/short"
CROSS_TASK_MODEL_OUT="outputs/cross_task_models"
LOG_ROOT="outputs/logs"

# 少被试 / 短窗口 / 特征族列表
FAMILIES=(adf gaze face ear blink)
FEW_NS=(3 5 8 10)
FEW_REPS=(0 1 2)
SHORT_WINDOWS=(64 128)
MEM_REPS=(0 1 2 3 4)

# T2.2 模型变体名称（对应 run_loso 的 --ablation）
VARIANT_NAMES=(adf_tf gauss selfcal)

# T3 合成验证
SYNTH_ALPHAS=(0 0.5 1 2)
SYNTH_SHIFT_MODES=(matched equal reversed)
SYNTH_COUNTEREXAMPLES=(masking capacity)
SYNTH_REPEATS=3

# T4.3 缓解
MITIGATION_K=5

# ==================== 运行设置 ====================
GPU0=0
GPU1=1
FORCE="${FORCE:-0}"                 # 1 = 忽略哨兵，全部重跑
SLEEP_AFTER_STAGE="${SLEEP_AFTER_STAGE:-10}"   # 每个阶段结束后等待秒数
