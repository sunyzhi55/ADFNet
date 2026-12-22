#!/usr/bin/env bash
# =============================================================================
# shell/run_supple.sh — 补充实验：supple → aggregate-supple
# =============================================================================
#
# 用法（任意目录）：
#   bash shell/run_supple.sh
#   FORCE=1 bash shell/run_supple.sh    # 忽略缓存，重跑同录像对照与合成验证
#
# 前置条件：必须先完成主实验（bash shell/run_main.sh）。
#   本脚本检查 outputs/main/run_manifest.json 是否存在；不存在则清晰退出。
#   同录像对照要读取主实验训练出的状态模型 checkpoint
#   （outputs/cache/checkpoints/state/...）与特征缓存；合成验证只依赖配置中的
#   SYNTH_* 参数与 16 个探针协议，不依赖真实模型。
#
# 两个阶段：
#   1) supple           同录像对照（same-recording half-split probe）+ 合成验证（synthetic）
#   2) aggregate-supple 汇总到 outputs/Supple/summary.md、run_manifest.json 与各 CSV
#
# 配置全部在 shell/config.sh；不传 --device。日志写入 outputs/logs/Supple/。
# 任一步失败立即停止。

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=shell/config.sh
source "$SCRIPT_DIR/config.sh"

cd "$PROJECT_ROOT"

MAIN_MANIFEST="$OUTPUT_ROOT/main/run_manifest.json"
if [ ! -f "$MAIN_MANIFEST" ]; then
  cat >&2 <<EOF
[error] 主实验尚未完成：找不到 $MAIN_MANIFEST
        补充实验依赖主实验训练出的状态模型与主汇总（outputs/main/）。
        请先运行主实验，再运行补充实验：
            bash shell/run_main.sh
            bash shell/run_supple.sh
        或一次跑完：
            bash shell/run_all.sh
EOF
  exit 1
fi

LOG_DIR="$OUTPUT_ROOT/logs/Supple"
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

run_stage "01_supple"          "$PYTHON" -m bench.cli supple
run_stage "02_aggregate_supple" "$PYTHON" -m bench.cli aggregate-supple

echo "[$(date '+%F %T')] supplementary experiments finished: $OUTPUT_ROOT/Supple"
