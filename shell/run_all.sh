#!/usr/bin/env bash
# =============================================================================
# shell/run_all.sh — 依次运行主实验与补充实验
# =============================================================================
#
# 用法（任意目录）：
#   bash shell/run_all.sh
#   FORCE=1 bash shell/run_all.sh       # 全部重算
#
# 等价于依次执行：
#   bash shell/run_main.sh
#   bash shell/run_supple.sh
#
# 所有配置在 shell/config.sh。任一步失败立即停止（set -e），不会进入后续阶段。
# 远程长时间运行时建议放在 tmux / screen 或 nohup 中，例如：
#   nohup bash shell/run_all.sh > run_all.out 2>&1 &

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "[$(date '+%F %T')] ===== main: run_main.sh ====="
bash "$SCRIPT_DIR/run_main.sh"

echo "[$(date '+%F %T')] ===== supple: run_supple.sh ====="
bash "$SCRIPT_DIR/run_supple.sh"

echo "[$(date '+%F %T')] all experiments finished"
