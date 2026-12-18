#!/usr/bin/env bash
# Tier 2：一般性与机制（T2.1 监督轴互换、T2.2 模型变体、T2.3 记忆化、T2.4 载体分析）
#
# 依赖 Tier 0 的 outputs/probe_cache、outputs/feature_tables。
# 配置在 shell/config.sh（随机种子、路径、GPU、等待时间都在那里修改）。
# 用法：
#   bash shell/tier2_generalization.sh
# 常用覆盖：
#   FORCE=1 bash shell/tier2_generalization.sh
#   SLEEP_AFTER_STAGE=30 bash shell/tier2_generalization.sh
#
# 所有命令的输出写到 outputs/logs/tier2/<step>.out。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

source shell/config.sh
LOG_DIR="${LOG_ROOT}/tier2"

source shell/_lib.sh

_log "== T2.1 supervision-axis swap (train with --target task, 2 GPUs) =="
idx=0
for SEED in "${SWAP_SEEDS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "swap_task_seed${SEED}" "$SWAP_OUT/seed${SEED}/loso_metrics_all.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$SEED" \
      --target task --inner-val-subjects 2 --exp-name swap_task \
      --output-dir "$SWAP_OUT/seed${SEED}"
  idx=$((idx + 1))
  if [ "${#PIDS[@]}" -ge 2 ]; then wait_all || exit 1; fi
done
wait_all || exit 1

LAST_SWAP_SEED="${SWAP_SEEDS[$((${#SWAP_SEEDS[@]} - 1))]}"
run_stage dump_swap_cache "$CACHE_SWAP/seed${LAST_SWAP_SEED}/loso_20.npz" \
  python scripts/dump_probe_features.py --config "$CONFIG" \
    --run-dir-template "${SWAP_OUT}/seed{seed}" --seeds "${SWAP_SEEDS[@]}" \
    --checkpoint-task-mode all --output-dir "$CACHE_SWAP" || exit 1

run_stage supervision_swap "$AUDIT/supervision_swap/runs.csv" \
  python scripts/audit/t2_supervision_swap.py --cache "$CACHE_SWAP" \
    --reference-cache "$CACHE" --seeds "${SWAP_SEEDS[@]}" \
    --reference-seeds "${MAIN_SEEDS[@]}" \
    --out "$AUDIT/supervision_swap" || exit 1

_log "== T2.2 ADFNet variants (single seed ${VARIANT_SEED}) =="
# Transformer 时序分支
run_bg "variant_adf_tf" "$VARIANT_OUT/adf_tf/loso_metrics_all.csv" "$GPU0" \
  python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$VARIANT_SEED" \
    --inner-val-subjects 2 --ablation enable_gamma=false temporal_encoder=transformer \
    --exp-name var_adf_tf --output-dir "$VARIANT_OUT/adf_tf"
# 高斯参考分布
run_bg "variant_gauss" "$VARIANT_OUT/gauss/loso_metrics_all.csv" "$GPU1" \
  python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$VARIANT_SEED" \
    --inner-val-subjects 2 --ablation reference_distribution=gaussian \
    --exp-name var_gauss --output-dir "$VARIANT_OUT/gauss"
wait_all || exit 1
# 自校准参考分布
run_bg "variant_selfcal" "$VARIANT_OUT/selfcal/loso_metrics_all.csv" "$GPU0" \
  python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$VARIANT_SEED" \
    --inner-val-subjects 2 --ablation enable_group_prior=false \
    --exp-name var_selfcal --output-dir "$VARIANT_OUT/selfcal"
wait_all || exit 1

run_stage dump_variant_cache "$CACHE_VARIANTS/selfcal/seed${VARIANT_SEED}/loso_20.npz" \
  python scripts/dump_probe_features.py --config "$CONFIG" \
    --run-dir-template "$VARIANT_OUT/{family}" \
    --families "${VARIANT_NAMES[@]}" \
    --model-tag "{family}" --seeds "$VARIANT_SEED" --checkpoint-task-mode all \
    --output-dir "$CACHE_VARIANTS" || exit 1

run_stage model_variants "$AUDIT/model_variants/runs.csv" \
  python scripts/audit/t2_model_variants.py --cache-root "$CACHE_VARIANTS" \
    --variants "${VARIANT_NAMES[@]}" \
    --reference-cache "$CACHE" --seeds "$VARIANT_SEED" \
    --reference-seeds "${MAIN_SEEDS[@]}" \
    --out "$AUDIT/model_variants" || exit 1

_log "== T2.3 memorisation control (10-subject training, 5 reps, seed ${MEM_SEED}) =="
idx=0
for REP in "${MEM_REPS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "mem_n10_r${REP}" "$MEM_OUT/n10_r${REP}/loso_metrics_all.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$MEM_SEED" \
      --train-subjects-n 10 --train-subjects-rep "$REP" --inner-val-subjects 1 \
      --exp-name "mem_n10_r${REP}" --output-dir "$MEM_OUT/n10_r${REP}"
  idx=$((idx + 1))
  if [ "${#PIDS[@]}" -ge 2 ]; then wait_all || exit 1; fi
done
wait_all || exit 1

for REP in "${MEM_REPS[@]}"; do
  run_stage "dump_mem_r${REP}" "$CACHE_MEM/n10_r${REP}/seed${MEM_SEED}/loso_20.npz" \
    python scripts/dump_probe_features.py --config "$CONFIG" \
      --run-dir-template "$MEM_OUT/n10_r${REP}" --seeds "$MEM_SEED" \
      --checkpoint-task-mode all --output-dir "$CACHE_MEM/n10_r${REP}" || exit 1
done

run_stage memorization "$AUDIT/memorization/runs.csv" \
  python scripts/audit/t2_memorization.py --cache-root "$CACHE_MEM" \
    --seeds "$MEM_SEED" --same-condition-folds 3 --out "$AUDIT/memorization" || exit 1

_log "== T2.4 carrier analysis (static vs dynamic) =="
run_stage carrier "$AUDIT/carrier/runs.csv" \
  python scripts/audit/t2_carrier_analysis.py --tables "$TABLES" \
    --families "${FAMILIES[@]}" --groups static dynamic \
    --out "$AUDIT/carrier" || exit 1

_log "== Tier 2 finished =="
