"""T1.8 简单基线（留一被试）。

作用
----
两个只用 ADF 漂移通道窗口统计量的基线，协议与主模型一致（同一批窗口、留一被试、
训练折上选阈值与标准化器）：

- ``threshold``：窗口平均漂移的单阈值分类器，阈值与方向在训练折上按平衡准确率选取；
- ``logreg``：窗口均值与标准差的逻辑回归。

输入
----
- ``--tables``、``--family``（默认 adf）、``--window-size``、``--stride``。
- ``--task-modes all easy hard``、``--seed``。

输出（``--out``）
----------------
- ``baseline_runs.csv``：逐折一行，含 ``window_*`` 与 ``recording_*`` 的
  acc / auc / f1 / precision / recall 与混淆矩阵。
- ``baseline_summary.csv``：按任务口径与模型汇总的均值与标准差。

判据
----
基线接近 ADFNet 时，论文不做方法或 SOTA 主张。

运行::

    python scripts/audit/t1_threshold_baseline.py --tables outputs/feature_tables \
        --family adf --task-modes all easy hard --out outputs/probe_audit/threshold"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, write_csv  # noqa: E402

from data.feature_families.common import load_table, read_index, window_starts  # noqa: E402


def load_window_stats(tables_root: Path, family: str, window_size: int, stride: int) -> pd.DataFrame:
    """每个窗口的 (均值, 标准差) 与元数据。"""
    root = tables_root / family
    index = read_index(root / "index.json")
    rows: list[dict] = []
    for row in index.get("recordings", []):
        key = str(row["recording_id"])
        table = load_table(root / f"{key}.npz")
        drift = table.X[:, 0].astype(np.float64)
        for window_idx, start in enumerate(window_starts(table.n_frames, window_size, stride)):
            segment = drift[int(start) : int(start) + window_size]
            rows.append(
                {
                    "recording_id": key,
                    "subject_id": str(row["subject_id"]),
                    "task_type": str(row["task_type"]).lower(),
                    "label": int(row["label"]),
                    "window_idx": int(window_idx),
                    "mean": float(segment.mean()),
                    "std": float(segment.std()),
                }
            )
    if not rows:
        raise SystemExit(f"{root}: no windows")
    return pd.DataFrame(rows)


def best_threshold(values: np.ndarray, labels: np.ndarray) -> tuple[float, bool]:
    """在训练折上选单阈值与方向，最大化平衡准确率。"""
    candidates = np.unique(np.quantile(values, np.linspace(0.02, 0.98, 97)))
    best = (0.0, True, -1.0)
    for direction in (True, False):
        for threshold in candidates:
            pred = (values >= threshold) if direction else (values <= threshold)
            pos = labels == 1
            tpr = float(np.mean(pred[pos])) if pos.any() else 0.0
            tnr = float(np.mean(~pred[~pos])) if (~pos).any() else 0.0
            balanced = 0.5 * (tpr + tnr)
            if balanced > best[2]:
                best = (float(threshold), direction, balanced)
    return best[0], best[1]


def metrics(y_true: np.ndarray, proba: np.ndarray) -> dict:
    from sklearn.metrics import roc_auc_score

    pred = (proba >= 0.5).astype(int)
    tp = int(np.sum((pred == 1) & (y_true == 1)))
    tn = int(np.sum((pred == 0) & (y_true == 0)))
    fp = int(np.sum((pred == 1) & (y_true == 0)))
    fn = int(np.sum((pred == 0) & (y_true == 1)))
    return {
        "acc": float(np.mean(pred == y_true)),
        "auc": float(roc_auc_score(y_true, proba)) if len(np.unique(y_true)) > 1 else float("nan"),
        "f1": float(2 * tp / max(2 * tp + fp + fn, 1)),
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / max(tp + fn, 1)),
        "cm_tn": tn, "cm_fp": fp, "cm_fn": fn, "cm_tp": tp,
    }


def recording_level(frame: pd.DataFrame, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """把窗口级概率按录像平均，返回 (录像真值, 录像概率)。"""
    grouped = (
        pd.DataFrame({"recording_id": frame["recording_id"].to_numpy(), "y": frame["label"].to_numpy(), "p": proba})
        .groupby("recording_id", sort=False)
        .mean()
    )
    return grouped["y"].to_numpy().astype(int), grouped["p"].to_numpy()


def main() -> None:
    parser = argparse.ArgumentParser(description="Threshold and logistic-regression baselines (LOSO)")
    parser.add_argument("--tables", default="outputs/feature_tables")
    parser.add_argument("--family", default="adf")
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--task-modes", nargs="+", default=["all", "easy", "hard"], choices=["all", "easy", "hard"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/probe_audit/threshold")
    args = parser.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    windows = load_window_stats(Path(args.tables), args.family, args.window_size, args.stride)
    rows: list[dict] = []
    for task_mode in args.task_modes:
        frame = windows if task_mode == "all" else windows[windows["task_type"] == task_mode]
        frame = frame.reset_index(drop=True)
        subjects = sorted(frame["subject_id"].astype(str).unique())
        for heldout in subjects:
            train = frame[frame["subject_id"].astype(str) != heldout]
            test = frame[frame["subject_id"].astype(str) == heldout]
            y_train = train["label"].to_numpy().astype(int)
            y_test = test["label"].to_numpy().astype(int)

            # (a) 单阈值
            threshold, direction = best_threshold(train["mean"].to_numpy(), y_train)
            values = test["mean"].to_numpy()
            score = (values - threshold) if direction else (threshold - values)
            proba = 1.0 / (1.0 + np.exp(-score / max(np.std(train["mean"].to_numpy()), 1e-6)))
            row = {"task_mode": task_mode, "model": "threshold", "heldout_subject": heldout,
                   "threshold": threshold, "direction": "ge" if direction else "le",
                   "n_test_windows": int(len(test))}
            row.update({f"window_{k}": v for k, v in metrics(y_test, proba).items()})
            rec_y, rec_p = recording_level(test, proba)
            row.update({f"recording_{k}": v for k, v in metrics(rec_y, rec_p).items()})
            rows.append(row)

            # (b) 逻辑回归
            scaler = StandardScaler()
            x_train = scaler.fit_transform(train[["mean", "std"]].to_numpy())
            x_test = scaler.transform(test[["mean", "std"]].to_numpy())
            clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=args.seed)
            clf.fit(x_train, y_train)
            proba_lr = clf.predict_proba(x_test)[:, 1]
            row_lr = {"task_mode": task_mode, "model": "logreg", "heldout_subject": heldout,
                      "threshold": float("nan"), "direction": "",
                      "n_test_windows": int(len(test))}
            row_lr.update({f"window_{k}": v for k, v in metrics(y_test, proba_lr).items()})
            rec_y, rec_p = recording_level(test, proba_lr)
            row_lr.update({f"recording_{k}": v for k, v in metrics(rec_y, rec_p).items()})
            rows.append(row_lr)
        print(f"[{task_mode}] folds={len(subjects)}")

    runs = pd.DataFrame(rows)
    out_dir = ensure_dir(args.out)
    write_csv(out_dir / "baseline_runs.csv", runs)
    metric_columns = [
        f"{level}_{metric}"
        for level in ("window", "recording")
        for metric in ("acc", "auc", "f1", "precision", "recall")
    ]
    summary = (
        runs.groupby(["task_mode", "model"], sort=True)[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    write_csv(out_dir / "baseline_summary.csv", summary)
    with pd.option_context("display.width", 240):
        print(summary.to_string(index=False))
    print(f"-> {out_dir}")


if __name__ == "__main__":
    main()
