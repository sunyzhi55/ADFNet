"""T2.4 身份载体分析：身份信息在“静态水平”还是“动态变化”里。

作用
----
把每个特征族的窗口统计量分成两组，分别做跨条件身份探针：

- ``static``（静态水平）：各通道均值与第 0 通道的分位数（10/25/50/75/90%）
  ——对应校准残差、屏幕几何、眼型等不随任务变化的个体属性；
- ``dynamic``（动态）：各通道的标准差，第 0 通道的四分位距、偏度、峰度、
  lag-1 自相关、近中位数比例——对应眼动策略的变异性。

若任务轴的身份残留主要在静态水平，解释为“校准 / 几何伪影”；若在动态，
解释为“任务绑定的个体策略”。

输入
----
- ``--tables``：特征表根目录；``--families``、``--window-size``、``--stride``。
- ``--groups``：默认 ``static dynamic``。

输出（``--out``，默认 ``outputs/probe_audit/carrier``）
-------------------------------------------------------
- 通用输出（``runs.csv`` 的 ``family``、``group`` 列）。
- ``pooled_summary.csv``：按特征族 × 分组 × 协议 × 轴汇总。
- ``group_comparison.csv``：每个特征族两条轴上的 static vs dynamic 平均准确率与差。
- ``carrier_columns.csv``：每个特征族的统计量名称与所属组。

运行::

    python scripts/audit/t2_carrier_analysis.py --tables outputs/feature_tables \
        --families adf gaze face ear blink --groups static dynamic \
        --out outputs/probe_audit/carrier
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, save_outputs, summarize, write_csv  # noqa: E402

from audit.pipeline import run_pooled  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import WINDOW_COLUMNS, recording_table_from_windows  # noqa: E402
from audit.windowstats import window_statistics  # noqa: E402
from data.feature_families.common import load_table, read_index, window_starts  # noqa: E402

STATIC_SUFFIXES: tuple[str, ...] = ("_mean", "_q10", "_q25", "_median", "_q75", "_q90")
DYNAMIC_SUFFIXES: tuple[str, ...] = (
    "_std", "_iqr", "_skew", "_kurtosis", "_lag1_autocorr", "_near_median_frac",
)


def classify_stat(name: str) -> str | None:
    for suffix in STATIC_SUFFIXES:
        if name.endswith(suffix):
            return "static"
    for suffix in DYNAMIC_SUFFIXES:
        if name.endswith(suffix):
            return "dynamic"
    return None


def build_stat_windows(tables_root: str | Path, family: str, window_size: int, stride: int):
    """把一个特征族的逐帧表变成窗口统计量窗口表。"""
    root = Path(tables_root) / family
    index = read_index(root / "index.json")
    rows: list[dict] = []
    names: list[str] | None = None
    for row in index.get("recordings", []):
        key = str(row["recording_id"])
        table = load_table(root / f"{key}.npz")
        starts = window_starts(table.n_frames, window_size, stride)
        if len(starts) == 0:
            continue
        for position in range(0, len(starts), 64):
            chunk = starts[position : position + 64]
            windows = np.stack([table.X[int(s) : int(s) + window_size] for s in chunk], axis=0)
            stats, names = window_statistics(windows)
            for offset in range(len(chunk)):
                rows.append(
                    {
                        "recording_id": key,
                        "subject_id": str(row["subject_id"]),
                        "task_type": str(row["task_type"]).lower(),
                        "label": int(row["label"]),
                        "window_idx": int(position + offset),
                        "feature": stats[offset].astype(np.float32),
                    }
                )
    if not rows or names is None:
        raise SystemExit(f"family '{family}': no windows under {root}")
    return pd.DataFrame(rows, columns=list(WINDOW_COLUMNS)), names


def select_columns(windows: pd.DataFrame, column_indices: list[int]) -> pd.DataFrame:
    """保留所选统计量列，返回新的窗口表。"""
    out = windows.copy()
    out["feature"] = [np.asarray(v, dtype=np.float32)[column_indices] for v in windows["feature"]]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Static vs dynamic carrier analysis")
    parser.add_argument("--tables", default="outputs/feature_tables")
    parser.add_argument("--families", nargs="+", default=["adf", "gaze", "face", "ear", "blink"])
    parser.add_argument("--groups", nargs="+", default=["static", "dynamic"],
                        choices=["static", "dynamic"])
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--out", default="outputs/probe_audit/carrier")
    args = parser.parse_args()

    results: list[dict] = []
    column_rows: list[dict] = []
    for family in args.families:
        if not (Path(args.tables) / family / "index.json").exists():
            print(f"[skip] {family}: no feature tables")
            continue
        windows, names = build_stat_windows(args.tables, family, args.window_size, args.stride)
        groups = {"static": [], "dynamic": []}
        for index, name in enumerate(names):
            group = classify_stat(name)
            if group is not None:
                groups[group].append(index)
            column_rows.append({"family": family, "column": name, "group": group or "other"})
        subjects = sorted(windows["subject_id"].astype(str).unique())
        for group_name in args.groups:
            columns = groups.get(group_name, [])
            if not columns:
                continue
            subset = select_columns(windows, columns)
            recording_df = recording_table_from_windows(subset)
            for heldout in subjects:
                fold = recording_df[recording_df["subject_id"].astype(str) != heldout].reset_index(drop=True)
                for result in run_pooled(fold, ProbeSpec(), seed=0):
                    result.update(
                        {
                            "family": family,
                            "group": group_name,
                            "seed": 0,
                            "fold": heldout,
                            "model_tag": "raw_stats",
                            "alignment": "none",
                        }
                    )
                    results.append(result)
            print(f"[{family}/{group_name}] columns={len(columns)} folds={len(subjects)}")

    if not results:
        raise SystemExit("no carrier analysis results")

    runs_df = pd.DataFrame(
        [
            {key: value for key, value in result.items() if key not in ("predictions", "per_identity")}
            for result in results
        ]
    )
    tables: dict[str, pd.DataFrame] = {
        "carrier_columns": pd.DataFrame(column_rows),
        "pooled_summary": summarize(runs_df, ["family", "group", "protocol", "axis"]),
    }
    comparison_rows: list[dict] = []
    for (family, axis), group in runs_df.groupby(["family", "axis"], sort=True):
        means = group.groupby("group")["accuracy"].mean()
        row = {"family": family, "axis": axis,
               "static": float(means.get("static", float("nan"))),
               "dynamic": float(means.get("dynamic", float("nan"))),
               "chance": float(group["chance"].mean())}
        row["static_minus_dynamic"] = row["static"] - row["dynamic"]
        comparison_rows.append(row)
    tables["group_comparison"] = pd.DataFrame(comparison_rows)

    out = ensure_dir(args.out)
    write_csv(out / "carrier_columns.csv", tables["carrier_columns"])
    save_outputs(
        args.out, results, tables=tables, title="T2.4 Carrier analysis",
        notes=[
            "static = 各通道均值 + 第 0 通道分位数；dynamic = 各通道标准差 + 第 0 通道 IQR/偏度/峰度/自相关/近中位数比例。",
            "每个特征族分别做留一被试（19 类）的四种混合协议身份探针。",
        ],
    )
    with pd.option_context("display.width", 220):
        print(tables["group_comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
