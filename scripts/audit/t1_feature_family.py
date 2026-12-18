"""T1.5 同一分类器 × 多特征族主表。

作用
----
汇总每个 (特征族, 编码器) 的状态识别指标、四种混合协议、同条件身份准确率与两条轴
的位移比。完整 ADFNet（含分布分支）作为参照行。

输入
----
- ``--cache-root``：各族的缓存，模型标签为 ``<族>_<编码器>``。
- ``--reference-cache``：完整 ADFNet 的缓存。
- ``--families``、``--encoders``、``--seeds``、``--folds``、``--feature``。

输出（``--out``）
----------------
- 通用输出；``runs.csv`` 的 ``family``、``encoder`` 列区分模型。
- ``main_table.csv``：每行一个 (族, 编码器)，列为 ``task_axis``、``state_axis``、
  ``same_condition``、``chance``、三个 ``_x_chance`` 倍数、``R_task``、``R_state``、
  ``state_acc``、``state_f1``、``state_auc``。
- ``state_metrics_by_seed.csv``、``state_metrics.csv``：从各训练目录的
  ``loso_metrics_all.csv`` 读取。
- ``pooled_summary.csv``、``same_condition_summary.csv``、``shift_budget.csv``。

判据
----
- 人脸在两条轴上都明显高于机会（探针具备检出能力），且只有 ADF 在警觉轴接近机会：
  轴间差异是 ADF 特有的。
- 所有族都是任务轴高于警觉轴：轴间差异在各特征族上都出现。
- 人脸在警觉轴也接近机会：状态位移对所有特征都遮蔽身份，回到 T1.2 的结论。

运行::

    python scripts/audit/t1_feature_family.py --cache-root outputs/probe_cache_family \
        --reference-cache outputs/probe_cache --families adf gaze face ear blink \
        --encoders mamba --seeds 42 43 44 --out outputs/probe_audit/feature_family"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import runs_frame, save_outputs, summarize  # noqa: E402

from audit.alignment import shift_budget  # noqa: E402
from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.pipeline import (  # noqa: E402
    run_pooled,
    run_same_condition,
    training_side,
    with_run_info,
)
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import recording_table_from_windows  # noqa: E402

TASK_PROTOCOLS: tuple[str, ...] = ("easy_to_hard", "hard_to_easy")
STATE_PROTOCOLS: tuple[str, ...] = ("alert_to_sleepy", "sleepy_to_alert")


def state_metrics(checkpoint_path: Path) -> dict:
    """从训练目录的 ``loso_metrics_<task-mode>.csv`` 读取留出被试指标。"""
    fold_dir = checkpoint_path.parent
    task_mode = fold_dir.name.split("_")[-1]
    csv_path = fold_dir.parent / f"loso_metrics_{task_mode}.csv"
    result = {
        "state_acc": float("nan"),
        "state_f1": float("nan"),
        "state_auc": float("nan"),
        "metrics_csv": str(csv_path),
    }
    if not csv_path.exists():
        return result
    frame = pd.read_csv(csv_path)
    mean_row = frame[frame["fold"].astype(str) == "mean"]
    if mean_row.empty:
        return result
    row = mean_row.iloc[0]
    for key, column in (("state_acc", "acc"), ("state_f1", "f1"), ("state_auc", "auc")):
        if column in frame.columns:
            result[key] = float(row[column])
    return result


def audit_cache(
    cache_root: str,
    *,
    family: str,
    encoder: str,
    seeds,
    folds,
    model_tag: str | None,
    feature: str,
    results: list[dict],
    budget_rows: list[dict],
    state_rows: list[dict],
) -> int:
    """审计一个缓存目录；返回处理的折数。"""
    entries = discover(cache_root, seeds=seeds, folds=folds, model_tag=model_tag)
    seen_seeds: set[int] = set()
    for entry in entries:
        fold = load_fold(entry, features=(feature,))
        windows = training_side(fold, window_table(fold, feature))
        recording_df = recording_table_from_windows(windows)
        for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
            results.append(with_run_info(result, entry, family=family, encoder=encoder))
        for result in run_same_condition(windows, ProbeSpec(level="window"), seed=entry.seed):
            results.append(with_run_info(result, entry, family=family, encoder=encoder))
        for axis in ("state", "task"):
            budget_rows.append(
                {
                    "family": family,
                    "encoder": encoder,
                    "seed": entry.seed,
                    "fold": entry.fold,
                    **shift_budget(recording_df, axis),
                }
            )
        if entry.seed not in seen_seeds:
            seen_seeds.add(entry.seed)
            checkpoint = fold.meta.get("checkpoint")
            if checkpoint:
                state_rows.append(
                    {
                        "family": family,
                        "encoder": encoder,
                        "seed": entry.seed,
                        **state_metrics(Path(checkpoint)),
                    }
                )
    return len(entries)


def main() -> None:
    parser = argparse.ArgumentParser(description="Same-classifier feature-family audit table")
    parser.add_argument("--cache-root", default="outputs/probe_cache_family")
    parser.add_argument("--reference-cache", default="outputs/probe_cache")
    parser.add_argument("--families", nargs="+", default=["adf", "gaze", "face", "ear", "blink"])
    parser.add_argument("--encoders", nargs="+", default=["mamba"])
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--reference-seeds", nargs="+", type=int, default=None,
                        help="seeds of the reference (full ADFNet) cache; "
                             "default: use all seeds found in --reference-cache")
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--feature", default="fusion")
    parser.add_argument("--out", default="outputs/probe_audit/feature_family")
    args = parser.parse_args()

    results: list[dict] = []
    budget_rows: list[dict] = []
    state_rows: list[dict] = []
    skipped: list[str] = []

    for family in args.families:
        for encoder in args.encoders:
            tag = f"{family}_{encoder}"
            try:
                count = audit_cache(
                    args.cache_root, family=family, encoder=encoder, seeds=args.seeds,
                    folds=args.folds, model_tag=tag, feature=args.feature,
                    results=results, budget_rows=budget_rows, state_rows=state_rows,
                )
            except FileNotFoundError as exc:
                skipped.append(f"{tag}: {exc}")
                continue
            print(f"[{tag}] folds={count}")

    if args.reference_cache and Path(args.reference_cache).exists():
        reference_seeds = args.reference_seeds
        count = audit_cache(
            args.reference_cache, family="adfnet_full", encoder="mamba+dist",
            seeds=reference_seeds, folds=args.folds, model_tag=None, feature=args.feature,
            results=results, budget_rows=budget_rows, state_rows=state_rows,
        )
        print(f"[adfnet_full] folds={count}")

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        tables["pooled_summary"] = summarize(runs[runs["axis"] != "same_condition"], ["family", "encoder", "protocol", "axis"])
        tables["same_condition_summary"] = summarize(runs[runs["axis"] == "same_condition"], ["family", "encoder", "cell"])
    if budget_rows:
        budget = pd.DataFrame(budget_rows)
        tables["shift_budget"] = (
            budget.groupby(["family", "encoder", "axis"], sort=True)[
                ["shift_mahalanobis", "identity_spread", "shift_ratio"]
            ]
            .mean()
            .reset_index()
        )
    if state_rows:
        state = pd.DataFrame(state_rows)
        tables["state_metrics_by_seed"] = state
        tables["state_metrics"] = (
            state.groupby(["family", "encoder"], sort=True)[["state_acc", "state_f1", "state_auc"]]
            .agg(["mean", "std"])
            .reset_index()
        )
        tables["state_metrics"].columns = [
            "_".join(part for part in column if part) if isinstance(column, tuple) else column
            for column in tables["state_metrics"].columns
        ]

    # ── 主表：每行一个 (特征族, 编码器) ──
    main_rows: list[dict] = []
    if not runs.empty:
        for (family, encoder), group in runs.groupby(["family", "encoder"], sort=True):
            pooled = group[group["axis"] != "same_condition"]
            same = group[group["axis"] == "same_condition"]
            row = {
                "family": family,
                "encoder": encoder,
                "n_runs": int(len(group)),
                "task_axis": float(pooled[pooled["protocol"].isin(TASK_PROTOCOLS)]["accuracy"].mean()),
                "state_axis": float(pooled[pooled["protocol"].isin(STATE_PROTOCOLS)]["accuracy"].mean()),
                "same_condition": float(same["accuracy"].mean()) if not same.empty else float("nan"),
                "chance": float(pooled["chance"].mean()) if not pooled.empty else float("nan"),
            }
            if budget_rows:
                budget = pd.DataFrame(budget_rows)
                sub = budget[(budget["family"] == family) & (budget["encoder"] == encoder)]
                for axis in ("task", "state"):
                    values = sub[sub["axis"] == axis]["shift_ratio"]
                    row[f"R_{axis}"] = float(values.mean()) if len(values) else float("nan")
            if state_rows:
                state = pd.DataFrame(state_rows)
                sub = state[(state["family"] == family) & (state["encoder"] == encoder)]
                for key in ("state_acc", "state_f1", "state_auc"):
                    row[key] = float(sub[key].mean()) if len(sub) else float("nan")
            main_rows.append(row)
    if main_rows:
        main_table = pd.DataFrame(main_rows)
        for column in ("task_axis", "state_axis", "same_condition"):
            main_table[f"{column}_x_chance"] = main_table[column] / main_table["chance"]
        tables["main_table"] = main_table

    notes = [
        "同一分类器 = ADFNet 时序分支 + VigilanceHead（enable_gamma=false），只改输入通道；adfnet_full 行含分布分支。",
        "task_axis / state_axis 是两种混合协议的平均准确率；same_condition 是四个单元前后半的平均。",
        "R_task / R_state 是位移比 Δ / S_id。",
    ]
    if skipped:
        notes.append("未找到缓存的组合：" + "; ".join(skipped))
    save_outputs(
        args.out, results, tables=tables, title="T1.5 Same classifier x feature family",
        notes=notes,
    )
    if main_rows:
        with pd.option_context("display.width", 240):
            print(tables["main_table"].to_string(index=False))


if __name__ == "__main__":
    main()
