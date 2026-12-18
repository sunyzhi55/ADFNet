#!/usr/bin/env bash
# Tier 0：特征表 → 校验 → 主模型（嵌套选轮）训练 → 主模型缓存
#
# 配置在 shell/config.sh（随机种子、路径、GPU、等待时间都在那里修改）。
# 用法：
#   bash shell/tier0_prepare.sh
# 常用覆盖：
#   FORCE=1 bash shell/tier0_prepare.sh
#   SLEEP_AFTER_STAGE=30 bash shell/tier0_prepare.sh
#
# 所有命令的输出写到 outputs/logs/tier0/<step>.out。

set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

source shell/config.sh
LOG_DIR="${LOG_ROOT}/tier0"

source shell/_lib.sh

_log "== Tier 0: feature tables =="
# 特征表总是重建（几秒到一两分钟），避免沿用旧的混合通道表。
run_stage build_adf  "" python scripts/build_feature_tables.py --family adf  --jsonl-root "$JSONL_ROOT" --out "$TABLES" || exit 1
run_stage build_gaze "" python scripts/build_feature_tables.py --family gaze --jsonl-root "$JSONL_ROOT" --out "$TABLES" || exit 1
run_stage build_face "" python scripts/build_feature_tables.py --family face --jsonl-root "$JSONL_ROOT" --out "$TABLES" || exit 1
run_stage build_ear  "" python scripts/build_feature_tables.py --family ear  --mdfg-dir "$MDFG_DIRS" --out "$TABLES" || exit 1
run_stage build_blink "" python scripts/build_feature_tables.py --family blink --blink-events-dir "$BLINK_EVENTS_DIR" --out "$TABLES" || exit 1

# 校验总是运行；失败则停止。
run_stage validate "" python scripts/validate_feature_tables.py --tables "$TABLES" --jsonl-root "$JSONL_ROOT" --check-dataset || {
  _log "ERROR: feature table validation failed — fix tables before continuing"
  exit 1
}

_log "== Tier 0: main nested-selection training (2 GPUs) =="
idx=0
for SEED in "${MAIN_SEEDS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "main_nested_seed${SEED}" "$MAIN_OUT/seed${SEED}/loso_metrics_all.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$SEED" \
      --inner-val-subjects 2 --exp-name main_nested \
      --output-dir "$MAIN_OUT/seed${SEED}"
  idx=$((idx + 1))
  if [ "${#PIDS[@]}" -ge 2 ]; then
    wait_all || exit 1
  fi
done
wait_all || exit 1

_log "== Tier 0: dump main probe cache =="
LAST_MAIN_SEED="${MAIN_SEEDS[$((${#MAIN_SEEDS[@]} - 1))]}"
run_stage dump_main_cache "$CACHE/seed${LAST_MAIN_SEED}/loso_20.npz" \
  python scripts/dump_probe_features.py --config "$CONFIG" \
    --run-dir-template "${MAIN_OUT}/seed{seed}" \
    --seeds "${MAIN_SEEDS[@]}" --checkpoint-task-mode all \
    --output-dir "$CACHE" || exit 1

_log "== Tier 0 finished =="
