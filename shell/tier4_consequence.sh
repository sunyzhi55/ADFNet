#!/usr/bin/env bash
# Tier 4：后果与修复（T4.1 跨任务迁移、T4.2 泄漏-迁移关系、T4.3 身份子空间投影缓解）
#
# 需要：
# - outputs/probe_cache（Tier 0/1 主模型缓存的更新版本，用于折级身份泄漏）；
# - T4.1 会先训练 easy-only / hard-only 的 LOSO 状态模型（不依赖任何既有结果）。
# 配置在 shell/config.sh（随机种子、路径、GPU、等待时间都在那里修改）。
# 用法：
#   bash shell/tier4_consequence.sh
#   FORCE=1 bash shell/tier4_consequence.sh
#
# 输出写到 outputs/logs/tier4/<step>.out 与 outputs/probe_audit/。
set -uo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

source shell/config.sh
LOG_DIR="${LOG_ROOT}/tier4"

source shell/_lib.sh

_log "== T4.1 cross-task state transfer: train easy-only / hard-only models =="
# 每个任务 3 个种子，每个训练目录形如
#   outputs/cross_task_models/{easy,hard}_seed<S>/loso_XX_<task>/best.pt
idx=0
for SEED in "${EASY_SEEDS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "cross_task_easy_seed${SEED}" \
    "$CROSS_TASK_MODEL_OUT/easy_seed${SEED}/loso_metrics_easy.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode easy --seed "$SEED" \
      --inner-val-subjects 2 --exp-name "xtask_easy" \
      --output-dir "$CROSS_TASK_MODEL_OUT/easy_seed${SEED}"
  idx=$((idx + 1))
  if [ "${#PIDS[@]}" -ge 2 ]; then wait_all || exit 1; fi
done
wait_all || exit 1

for SEED in "${HARD_SEEDS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "cross_task_hard_seed${SEED}" \
    "$CROSS_TASK_MODEL_OUT/hard_seed${SEED}/loso_metrics_hard.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode hard --seed "$SEED" \
      --inner-val-subjects 2 --exp-name "xtask_hard" \
      --output-dir "$CROSS_TASK_MODEL_OUT/hard_seed${SEED}"
  idx=$((idx + 1))
  if [ "${#PIDS[@]}" -ge 2 ]; then wait_all || exit 1; fi
done
wait_all || exit 1

_log "== T4.1 evaluate cross-task state transfer =="
_model_args=()
for SEED in "${EASY_SEEDS[@]}"; do
  _model_args+=(--model-run-dir "easy:${CROSS_TASK_MODEL_OUT}/easy_seed${SEED}")
done
for SEED in "${HARD_SEEDS[@]}"; do
  _model_args+=(--model-run-dir "hard:${CROSS_TASK_MODEL_OUT}/hard_seed${SEED}")
done
run_stage cross_task_transfer "$AUDIT/cross_task/cross_task_runs.csv" \
  python scripts/audit/t4_cross_task_transfer.py --config "$CONFIG" \
    "${_model_args[@]}" --out "$AUDIT/cross_task" || exit 1

_log "== T4: few-subject training (seed ${FEW_SEED}, 2 GPUs) =="
idx=0
for N in "${FEW_NS[@]}"; do
  for REP in "${FEW_REPS[@]}"; do
    if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
    run_bg "few_n${N}_r${REP}" "$FEW_OUT/n${N}_r${REP}/loso_metrics_all.csv" "$GPU" \
      python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$FEW_SEED" \
        --train-subjects-n "$N" --train-subjects-rep "$REP" --inner-val-subjects 1 \
        --exp-name "few_n${N}_r${REP}" --output-dir "$FEW_OUT/n${N}_r${REP}"
    idx=$((idx + 1))
    if [ "${#PIDS[@]}" -ge 2 ]; then wait_all || exit 1; fi
  done
done
wait_all || exit 1

_log "== T4: short-window training (seed ${SHORT_SEED}) =="
idx=0
for W in "${SHORT_WINDOWS[@]}"; do
  if [ $((idx % 2)) -eq 0 ]; then GPU=$GPU0; else GPU=$GPU1; fi
  run_bg "short_w${W}_seed${SHORT_SEED}" \
    "$SHORT_OUT/w${W}_seed${SHORT_SEED}/loso_metrics_all.csv" "$GPU" \
    python scripts/run_loso.py --config "$CONFIG" --task-mode all --seed "$SHORT_SEED" \
      --data-override "window_size=${W}" "stride=$((W / 2))" \
      --inner-val-subjects 2 --exp-name "short_w${W}" \
      --output-dir "$SHORT_OUT/w${W}_seed${SHORT_SEED}"
  idx=$((idx + 1))
done
wait_all || exit 1

_log "== T4.2 leakage vs transfer =="
run_stage leakage_vs_transfer "$AUDIT/leakage_vs_transfer/summary.json" \
  python scripts/audit/t4_leakage_vs_transfer.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --transfer "$AUDIT/cross_task" \
    --few-dirs "$FEW_OUT" --short-dirs "$SHORT_OUT" \
    --out "$AUDIT/leakage_vs_transfer" || exit 1

_log "== T4.3 mitigation (subspace projection; use only if T4.2 shows a link) =="
run_stage mitigation "$AUDIT/mitigation/mitigation_summary.csv" \
  python scripts/audit/t4_mitigation.py --cache "$CACHE" \
    --seeds "${MAIN_SEEDS[@]}" --method subspace_projection \
    --k "$MITIGATION_K" --out "$AUDIT/mitigation" || exit 1

_log "== Tier 4 finished =="
