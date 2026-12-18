#!/usr/bin/env bash
# 按顺序运行 Tier 0 → Tier 1 → Tier 2 → Tier 3 → Tier 4。
#
# 用法：
#   bash shell/run_all_tiers.sh              # 全部
#   bash shell/run_all_tiers.sh 0 1          # 只跑 Tier 0 和 Tier 1
#   FORCE=1 bash shell/run_all_tiers.sh      # 忽略哨兵重跑当前已选 tier
#
# 每个 tier 脚本内部会按顺序执行各阶段，训练阶段用 2 张 GPU 并行并 wait，
# 每个阶段结束后等待 SLEEP_AFTER_STAGE 秒（默认 10）。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

SLEEP_BETWEEN_TIERS="${SLEEP_BETWEEN_TIERS:-10}"

if [ "$#" -eq 0 ]; then
  TIERS=(0 1 2 3 4)
else
  TIERS=("$@")
fi

for tier in "${TIERS[@]}"; do
  case "$tier" in
    0) script="shell/tier0_prepare.sh" ;;
    1) script="shell/tier1_audit.sh" ;;
    2) script="shell/tier2_generalization.sh" ;;
    3) script="shell/tier3_synthetic.sh" ;;
    4) script="shell/tier4_consequence.sh" ;;
    *) echo "unknown tier: $tier (expected 0-4)"; exit 2 ;;
  esac
  echo "[$(date '+%F %T')] ===== Tier $tier: $script ====="
  bash "$script" || { echo "[$(date '+%F %T')] Tier $tier failed — stop"; exit 1; }
  sleep "$SLEEP_BETWEEN_TIERS"
done

echo "[$(date '+%F %T')] all requested tiers finished"
