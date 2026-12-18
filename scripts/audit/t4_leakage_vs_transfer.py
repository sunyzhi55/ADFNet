"""T4.2 泄漏与迁移的关系：泄漏更多的折 / 被试，状态迁移是否掉得更多。

作用
----
把身份泄漏与下游性能放到同一张表上，检验审计是否有预测价值。
- 折级：每折（外层留出被试）的任务轴 / 警觉轴身份准确率（来自缓存，按被试内
  4 种协议两级平均）与该折的跨任务状态迁移准确率（来自 T4.1 的结果）合并，
  计算相关与置换 p 值；
- 被试级：每个被试在跨条件身份探针中的召回与其作为留出被试时的状态准确率
  合并（探索性，n=20）；
- 少被试与短窗口：读取训练目录的 ``loso_metrics_all.csv``，汇总准确率 / AUC。

输入
----
- ``--cache``、``--seeds``、``--feature``。
- ``--transfer``：T4.1 的输出目录（含 ``cross_task_runs.csv``）。
- ``--few-dirs``、``--short-dirs``：少被试 / 短窗口训练目录的父目录（可缺省）。

输出（``--out``，默认 ``outputs/probe_audit/leakage_vs_transfer``）
-------------------------------------------------------------------
- ``fold_leakage.csv``、``fold_transfer.csv``、``fold_join.csv``。
- ``subject_leakage.csv``、``subject_transfer.csv``、``subject_join.csv``。
- ``correlations.csv``、``few_subject_summary.csv``、``short_window_summary.csv``。
- ``summary.json``、``report.md``。

运行::

    python scripts/audit/t4_leakage_vs_transfer.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --transfer outputs/probe_audit/cross_task \
        --few-dirs outputs/few --short-dirs outputs/short \
        --out outputs/probe_audit/leakage_vs_transfer
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

from audit.pipeline import iter_fold_tables, run_pooled, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402

TASK_PROTOCOLS = ("easy_to_hard", "hard_to_easy")
STATE_PROTOCOLS = ("alert_to_sleepy", "sleepy_to_alert")


def normalize_fold(value) -> str:
    text = str(value)
    if text.startswith("loso_"):
        text = text[len("loso_"):]
    if text.isdigit():
        return f"{int(text):02d}"
    return text


def pearson(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = int(len(x))
    if n < 3:
        return float("nan"), n
    sx, sy = x.std(), y.std()
    if sx == 0 or sy == 0:
        return float("nan"), n
    return float(np.corrcoef(x, y)[0, 1]), n


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    result = np.empty(len(values), dtype=np.float64)
    result[order] = np.arange(len(values), dtype=np.float64)
    return result


def spearman(x: np.ndarray, y: np.ndarray) -> tuple[float, int]:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    return pearson(ranks(x[mask]), ranks(y[mask]))


def permutation_pvalue(x, y, observed: float, n_perm: int = 2000, seed: int = 0) -> float:
    if not np.isfinite(observed):
        return float("nan")
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    if len(x) < 3:
        return float("nan")
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(int(n_perm)):
        r, _ = pearson(x, rng.permutation(y))
        if np.isfinite(r) and abs(r) >= abs(observed):
            count += 1
    return float((1 + count) / (1 + n_perm))


def summarize_few_short(directory: Path, pattern: str, label_name: str) -> pd.DataFrame:
    """从训练目录的 loso_metrics_all.csv 汇总少被试 / 短窗口结果。"""
    rows: list[dict] = []
    if not directory.exists():
        return pd.DataFrame()
    for metrics_path in sorted(directory.rglob("loso_metrics_all.csv")):
        run_dir = metrics_path.parent
        text = run_dir.name
        match = re.search(pattern, text)
        if match is None:
            match = re.search(pattern, run_dir.parent.name)
        label = match.group(1) if match else None
        try:
            frame = pd.read_csv(metrics_path)
        except Exception:
            continue
        mean_rows = frame[frame["fold"].astype(str) == "mean"]
        if mean_rows.empty:
            continue
        row = mean_rows.iloc[0]
        rows.append(
            {
                "run_dir": str(run_dir),
                label_name: label,
                "acc": float(row.get("acc", float("nan"))),
                "auc": float(row.get("auc", float("nan"))),
                "f1": float(row.get("f1", float("nan"))),
            }
        )
    if not rows:
        return pd.DataFrame()
    frame = pd.DataFrame(rows)
    frame = frame.dropna(subset=[label_name])
    if frame.empty:
        return frame
    summary = (
        frame.groupby(label_name, sort=True)[["acc", "auc", "f1"]]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    return summary


def main() -> None:
    parser = base_parser("Leakage vs transfer analysis")
    parser.add_argument("--transfer", default="outputs/probe_audit/cross_task")
    parser.add_argument("--few-dirs", default="outputs/few")
    parser.add_argument("--short-dirs", default="outputs/short")
    parser.add_argument("--out", default="outputs/probe_audit/leakage_vs_transfer")
    args = parser.parse_args()

    out = ensure_dir(args.out)

    # ---- 1. 折级身份泄漏 ----
    leak_rows: list[dict] = []
    subject_rows: list[dict] = []
    results: list[dict] = []
    for entry, _fold, _windows, recording_df in iter_fold_tables(
        args.cache, seeds=args.seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        per_protocol = {}
        for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
            per_protocol[result["protocol"]] = result
            results.append(with_run_info(result, entry))
            predictions = result.get("predictions")
            if predictions is not None and len(predictions):
                for subject_id, group in predictions.groupby("subject_id", sort=True):
                    subject_rows.append(
                        {
                            "seed": int(entry.seed),
                            "fold": normalize_fold(entry.fold),
                            "protocol": result["protocol"],
                            "axis": result["axis"],
                            "subject_id": str(subject_id),
                            "correct": float(group["correct"].mean()),
                        }
                    )
        task_acc = float(np.mean([per_protocol[name]["accuracy"] for name in TASK_PROTOCOLS if name in per_protocol]))
        state_acc = float(np.mean([per_protocol[name]["accuracy"] for name in STATE_PROTOCOLS if name in per_protocol]))
        leak_rows.append(
            {
                "seed": int(entry.seed),
                "fold": normalize_fold(entry.fold),
                "task_axis": task_acc,
                "state_axis": state_acc,
                "gap": task_acc - state_acc,
                "chance": 1.0 / 19.0,
            }
        )
    leak = pd.DataFrame(leak_rows)
    write_csv(out / "fold_leakage.csv", leak)
    leak_fold = (
        leak.groupby("fold", sort=True)[["task_axis", "state_axis", "gap"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    leak_fold.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in leak_fold.columns
    ]

    # ---- 2. 折级跨任务迁移 ----
    transfer_path = Path(args.transfer) / "cross_task_runs.csv"
    correlations: list[dict] = []
    join = pd.DataFrame()
    if transfer_path.exists():
        transfer = pd.read_csv(transfer_path)
        transfer["fold"] = transfer["fold"].map(normalize_fold)
        cross = transfer[transfer["relation"] == "cross"].copy()
        fold_transfer = (
            cross.groupby("fold", sort=True)[["window_acc", "window_auc", "recording_acc", "recording_auc"]]
            .mean()
            .reset_index()
        )
        write_csv(out / "fold_transfer.csv", fold_transfer)
        join = leak_fold.merge(fold_transfer, on="fold", how="inner")
        write_csv(out / "fold_join.csv", join)
        for leakage_col in ("task_axis_mean", "state_axis_mean", "gap_mean"):
            for perf_col in ("window_acc", "window_auc", "recording_acc", "recording_auc"):
                if leakage_col not in join.columns or perf_col not in join.columns:
                    continue
                r, n = pearson(join[leakage_col].to_numpy(), join[perf_col].to_numpy())
                rho, _ = spearman(join[leakage_col].to_numpy(), join[perf_col].to_numpy())
                correlations.append(
                    {
                        "level": "fold",
                        "leakage": leakage_col,
                        "performance": perf_col,
                        "n": n,
                        "pearson_r": r,
                        "spearman_rho": rho,
                        "permutation_p": permutation_pvalue(
                            join[leakage_col].to_numpy(), join[perf_col].to_numpy(), r
                        ),
                    }
                )
        # 被试级：身份探针的每被试召回 vs 状态的每被试准确率（T4.1 的 window_acc 按折）
        subject_transfer = (
            transfer.groupby(["val_subject", "model_task", "eval_task", "relation"], sort=True)[
                ["window_acc", "recording_acc"]
            ]
            .mean()
            .reset_index()
        )
        subject_transfer["subject_id"] = subject_transfer["val_subject"].astype(str).str.split(",").str[0]
        write_csv(out / "subject_transfer.csv", subject_transfer)
        if subject_rows:
            subject_leak = (
                pd.DataFrame(subject_rows)
                .groupby(["subject_id", "axis", "protocol"], sort=True)["correct"]
                .mean()
                .reset_index()
            )
            write_csv(out / "subject_leakage.csv", subject_leak)
            cross_subject = (
                subject_transfer[subject_transfer["relation"] == "cross"]
                .groupby("subject_id", sort=True)[["window_acc", "recording_acc"]]
                .mean()
                .reset_index()
            )
            subject_join = (
                subject_leak[subject_leak["axis"] == "task"]
                .groupby("subject_id", sort=True)["correct"].mean().reset_index()
                .merge(cross_subject, on="subject_id", how="inner")
            )
            write_csv(out / "subject_join.csv", subject_join)
            if len(subject_join) >= 3:
                r, n = pearson(subject_join["correct"].to_numpy(), subject_join["window_acc"].to_numpy())
                correlations.append(
                    {
                        "level": "subject",
                        "leakage": "task_axis_recall",
                        "performance": "window_acc",
                        "n": n,
                        "pearson_r": r,
                        "spearman_rho": spearman(
                            subject_join["correct"].to_numpy(), subject_join["window_acc"].to_numpy()
                        )[0],
                        "permutation_p": permutation_pvalue(
                            subject_join["correct"].to_numpy(), subject_join["window_acc"].to_numpy(), r
                        ),
                    }
                )
    else:
        print(f"[warn] missing {transfer_path}; skip transfer correlations")

    corr_frame = pd.DataFrame(correlations)
    write_csv(out / "correlations.csv", corr_frame)

    # ---- 3. 少被试 / 短窗口 ----
    few_summary = summarize_few_short(Path(args.few_dirs), r"n(\d+)", "n_train_subjects")
    if not few_summary.empty:
        write_csv(out / "few_subject_summary.csv", few_summary)
    short_summary = summarize_few_short(Path(args.short_dirs), r"w(\d+)", "window_size")
    if not short_summary.empty:
        write_csv(out / "short_window_summary.csv", short_summary)

    # 少被试 / 跨任务迁移的关系（按 n 的均值）
    few_corr = pd.DataFrame()
    if not few_summary.empty:
        acc_col = "acc_mean"
        n_values = few_summary["n_train_subjects"].astype(float).to_numpy()
        if acc_col in few_summary.columns:
            r, n = pearson(n_values, few_summary[acc_col].to_numpy())
            few_corr = pd.DataFrame(
                [{"level": "few_subject", "x": "n_train_subjects", "y": "acc",
                  "n": n, "pearson_r": r, "spearman_rho": spearman(n_values, few_summary[acc_col].to_numpy())[0],
                  "permutation_p": permutation_pvalue(n_values, few_summary[acc_col].to_numpy(), r)}]
            )
            write_csv(out / "few_subject_correlation.csv", few_corr)

    write_json(
        out / "summary.json",
        {
            "n_folds": int(leak["fold"].nunique()) if not leak.empty else 0,
            "n_seeds": int(leak["seed"].nunique()) if not leak.empty else 0,
            "correlations": corr_frame.to_dict(orient="records") if not corr_frame.empty else [],
        },
    )

    lines = [
        "# T4.2 Leakage vs transfer",
        "",
        "## 折级相关（身份泄漏 vs 跨任务迁移）",
        "",
        markdown_table(corr_frame) if not corr_frame.empty else "_(no transfer data)_",
        "",
        "## 少被试",
        "",
        markdown_table(few_summary) if not few_summary.empty else "_(none)_",
        "",
        "## 短窗口",
        "",
        markdown_table(short_summary) if not short_summary.empty else "_(none)_",
        "",
        "注：折级泄漏来自 task_mode=all 的主模型缓存，跨任务迁移来自 easy-only / hard-only "
        "checkpoint（T4.1）；两者是不同的训练设置，相关性只作探索性证据。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] {out}")
    if not corr_frame.empty:
        print(corr_frame.to_string(index=False))


if __name__ == "__main__":
    main()
