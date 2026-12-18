#!/usr/bin/env bash
# Tier 1：身份审计主实验（T1.1–T1.8）+ 同一分类器 × 多特征族（T1.5）
#
# 依赖 Tier 0 的 outputs/probe_cache 与 outputs/feature_tables。
# 配置在 shell/config.sh（随机种子、路径、GPU、等待时间都在那里修改）。
# 用法：
#   bash shell/tier1_audit.sh
# 常用覆盖：
#   FORCE=1 bash shell/tier1_audit.sh
#   SLEEP_AFTER_STAGE=30 bash shell/tier1_audit.sh
#
# 所有命令的输出写到 outputs/logs/tier1/<step>.out。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

source shell/config.sh
LOG_DIR="${LOG_ROOT}/tier1"

source shell/_lib.sh

_log "== Tier 1: identity audits on the state model =="

run_stage same_condition "$AUDIT/same_condition/runs.csv" \
  python scripts/audit/t1_same_condition.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --out "$AUDIT/same_condition" || exit 1

run_stage shift_budget "$AUDIT/shift_budget/runs.csv" \
  python scripts/audit/t1_shift_budget.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --alignments none center coral lda \
    --out "$AUDIT/shift_budget" || exit 1

run_stage cell_matrix "$AUDIT/cell_matrix/runs.csv" \
  python scripts/audit/t1_cell_matrix.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --out "$AUDIT/cell_matrix" || exit 1

run_stage capacity_ladder "$AUDIT/capacity/runs.csv" \
  python scripts/audit/t1_capacity_ladder.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" \
    --levels recording_linear window_linear window_svm window_mlp window_gbdt \
    --kshot 1 2 4 8 16 all --c-grid 0.01 0.1 1 10 --pca-grid 10 20 50 \
    --heavy-seeds "${MAIN_SEEDS[0]}" --heavy-max-folds 5 \
    --out "$AUDIT/capacity" || exit 1

_log "== Tier 1: same classifier x feature families (training, 2 GPUs) =="
idx=0
for SEED in "${FAMILY_SEEDS[@]}"; do
  for FAMILY in "${FAMILIES[@]}"; do
    if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
    run_bg "fam_${FAMILY}_mamba_seed${SEED}" \
      "$FAMILY_OUT/${FAMILY}_mamba_seed${SEED}/loso_metrics_all.csv" "$GPU" \
      python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$SEED" \
        --inner-val-subjects 2 --feature-family "$FAMILY" \
        --ablation enable_gamma=false --exp-name "fam_${FAMILY}_mamba" \
        --output-dir "$FAMILY_OUT/${FAMILY}_mamba_seed${SEED}"
    idx=$((idx + 1))
    if [ "${#PIDS[@]}" -ge 2 ]; then
      wait_all || exit 1
    fi
  done
done
wait_all || exit 1

# 第二编码器（LSTM），只跑 adf、第一个特征族种子
FIRST_FAMILY_SEED="${FAMILY_SEEDS[0]}"
run_bg "fam_adf_lstm_seed${FIRST_FAMILY_SEED}" \
  "$FAMILY_OUT/adf_lstm_seed${FIRST_FAMILY_SEED}/loso_metrics_all.csv" "$GPU0" \
  python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$FIRST_FAMILY_SEED" \
    --inner-val-subjects 2 --feature-family adf \
    --ablation enable_gamma=false temporal_encoder=lstm \
    --exp-name fam_adf_lstm --output-dir "$FAMILY_OUT/adf_lstm_seed${FIRST_FAMILY_SEED}" 
wait_all || exit 1

_log "== Tier 1: family caches and audit =="
LAST_FAMILY="${FAMILIES[$((${#FAMILIES[@]} - 1))]}"
LAST_FAMILY_SEED="${FAMILY_SEEDS[$((${#FAMILY_SEEDS[@]} - 1))]}"
run_stage dump_family_cache "$CACHE_FAM/${LAST_FAMILY}_mamba/seed${LAST_FAMILY_SEED}/loso_20.npz" \
  python scripts/dump_probe_features.py --config "$CONFIG" \
    --run-dir-template "${FAMILY_OUT}/{family}_mamba_seed{seed}" \
    --families "${FAMILIES[@]}" --model-tag "{family}_mamba" \
    --seeds "${FAMILY_SEEDS[@]}" --checkpoint-task-mode all \
    --output-dir "$CACHE_FAM" || exit 1

run_stage feature_family "$AUDIT/feature_family/main_table.csv" \
  python scripts/audit/t1_feature_family.py --cache-root "$CACHE_FAM" \
    --reference-cache "$CACHE" --families "${FAMILIES[@]}" \
    --encoders mamba --seeds "${FAMILY_SEEDS[@]}" \
    --reference-seeds "${MAIN_SEEDS[@]}" \
    --out "$AUDIT/feature_family" || exit 1

_log "== Tier 1: no-training references and branch attribution =="

run_stage raw_feature_probe "$AUDIT/raw_feature_probe/runs.csv" \
  python scripts/audit/t1_raw_feature_probe.py --tables "$TABLES" \
    --families "${FAMILIES[@]}" --out "$AUDIT/raw_feature_probe" || exit 1

run_stage random_encoder_probe "$AUDIT/random_encoder/runs.csv" \
  python scripts/audit/t1_random_encoder_probe.py --tables "$TABLES" \
    --families "${FAMILIES[@]}" --encoder lstm --inits 3 \
    --out "$AUDIT/random_encoder" || exit 1

run_stage branch_attribution "$AUDIT/branch/runs.csv" \
  python scripts/audit/t1_branch_attribution.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --features fusion temp dist dist_stats \
    --out "$AUDIT/branch" || exit 1

_log "== Tier 1: subject-level inference and randomization =="
run_stage stats "$AUDIT/stats/protocol_tests.csv" \
  python scripts/audit/t1_stats.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --permutations 2000 --n-jobs 8 \
    --out "$AUDIT/stats" || exit 1

_log "== Tier 1: confound audit and simple baselines =="
run_stage nuisance "$AUDIT/nuisance/summary.json" \
  python scripts/audit/t1_nuisance_audit.py --out "$AUDIT/nuisance" || exit 1

run_stage threshold_baseline "$AUDIT/threshold/baseline_summary.csv" \
  python scripts/audit/t1_threshold_baseline.py --tables "$TABLES" --family adf \
    --task-modes all easy hard --out "$AUDIT/threshold" || exit 1

if [ "$FORCE" != "1" ] && has_glob "outputs/baselines/*_logreg_rich"; then
  _log "SKIP  baseline_logreg  (found outputs/baselines/*_logreg_rich)"
else
  run_stage baseline_logreg "" \
    python scripts/baseline_logreg.py --cv loso --task-mode easy hard --features rich || exit 1
fi

_log "== Tier 1 finished =="
