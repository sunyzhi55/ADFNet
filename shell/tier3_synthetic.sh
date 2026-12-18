#!/usr/bin/env bash
# Tier 3：合成验证（T3.1 协议恢复/反例、T3.2 MMD vs 身份探针）
#
# 纯 CPU，依赖 Tier 0 的 outputs/probe_cache（只用来取真实位移比；缺失时用默认值）。
# 配置在 shell/config.sh（随机种子、路径、等待时间都在那里修改）。
# 用法：
#   bash shell/tier3_synthetic.sh
#
# 输出写到 outputs/logs/tier3/<step>.out 与 outputs/synth_audit/。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

source shell/config.sh
LOG_DIR="${LOG_ROOT}/tier3"

source shell/_lib.sh

_log "== Tier 3: synthetic validation =="
run_stage synthetic "$SYNTH_OUT/recovery_summary.csv" \
  python scripts/audit/t3_synthetic.py --match-cache "$CACHE" \
    --alphas "${SYNTH_ALPHAS[@]}" --shift-modes "${SYNTH_SHIFT_MODES[@]}" \
    --counterexamples "${SYNTH_COUNTEREXAMPLES[@]}" --repeats "$SYNTH_REPEATS" \
    --out "$SYNTH_OUT" || exit 1

run_stage mmd_vs_probe "$SYNTH_OUT/mmd_vs_probe/mmd_vs_probe.csv" \
  python scripts/audit/t3_mmd_vs_probe.py --out "$SYNTH_OUT/mmd_vs_probe" || exit 1

_log "== Tier 3 finished =="
