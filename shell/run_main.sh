#!/usr/bin/env bash
# =============================================================================
# shell/run_main.sh — 主实验：features → train-state → probe → aggregate
# =============================================================================
#
# 用法（任意目录）：
#   bash shell/run_main.sh
#   FORCE=1 bash shell/run_main.sh      # 忽略完成标记与缓存，全部重算
#
# 所有配置都在 shell/config.sh；本脚本只负责按固定顺序执行四个阶段：
#   1) features    构建 / 校验 8 个特征族缓存（outputs/cache/features）
#   2) train-state 训练所有 model × family × seed（多卡由 bench.cli 按 BENCH_GPU_IDS 调度）
#   3) probe       从训练好的状态模型提取 64 维表示，跑 16 个身份探针协议
#   4) aggregate   汇总主表、显著性检验，写 outputs/main/run_manifest.json 与 summary.md
#
# 不传 --device；设备由 shell/config.sh 的 GPU_IDS / DEVICE 与 Python 端自动解析。
# 每个阶段的标准输出/错误同时写入 outputs/logs/main/<阶段>.log（tee）。
# 任一步失败（非零退出）立即停止。已完成 job 默认跳过（断点续跑），FORCE=1 重算。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shell/config.sh
source "$SCRIPT_DIR/config.sh"

cd "$PROJECT_ROOT"

LOG_DIR="$OUTPUT_ROOT/logs/main"
mkdir -p "$LOG_DIR"

run_stage() {
  local name="$1"
  shift
  local log_file="$LOG_DIR/${name}.log"
  echo "[$(date '+%F %T')] ===== ${name}: $* ====="
  if "$@" 2>&1 | tee "$log_file"; then
    echo "[$(date '+%F %T')] ===== ${name} done ====="
  else
    echo "[$(date '+%F %T')] ===== ${name} FAILED — see ${log_file} =====" >&2
    exit 1
  fi
}

run_stage "01_features"    "$PYTHON" -m bench.cli features
run_stage "02_train_state" "$PYTHON" -m bench.cli train-state
run_stage "03_probe"       "$PYTHON" -m bench.cli probe
run_stage "04_aggregate"   "$PYTHON" -m bench.cli aggregate

echo "[$(date '+%F %T')] main experiment finished: $OUTPUT_ROOT/main"
