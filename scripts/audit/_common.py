"""审计脚本的公共部分：路径、参数、产物落盘。

每个实验一个脚本（``scripts/audit/t*.py``），这里只放所有脚本共享的样板，
不包含任何实验逻辑。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from audit.report import ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

_DROP = ("predictions", "per_identity")


def load_family_windows(
    tables_root: str | Path,
    family: str,
    *,
    window_size: int = 256,
    stride: int = 128,
):
    """把一个特征族读成 (录像表, 窗口表, 原始逐帧表)。

    窗口表与缓存里的窗口表同构（``recording_id, subject_id, task_type,
    label, window_idx, feature``），``feature`` 是该窗口的输入统计量
    （``audit.windowstats.window_statistics``）。录像表的 ``feature`` 是
    窗口统计量按录像的平均。
    """
    import numpy as np

    from audit.protocols import RECORDING_COLUMNS, WINDOW_COLUMNS, recording_table_from_windows
    from audit.windowstats import window_statistics
    from data.feature_families.common import load_table, read_index, window_starts

    root = Path(tables_root) / family
    index = read_index(root / "index.json")
    window_rows: list[dict] = []
    tables: dict[str, np.ndarray] = {}
    for row in index.get("recordings", []):
        key = str(row["recording_id"])
        table = load_table(root / f"{key}.npz")
        tables[key] = table.X
        starts = window_starts(table.n_frames, window_size, stride)
        if len(starts) == 0:
            continue
        for start in range(0, len(starts), 64):
            chunk = starts[start : start + 64]
            windows = np.stack([table.X[int(s) : int(s) + window_size] for s in chunk], axis=0)
            stats, _names = window_statistics(windows)
            for offset, position in enumerate(chunk):
                window_rows.append(
                    {
                        "recording_id": key,
                        "subject_id": str(row["subject_id"]),
                        "task_type": str(row["task_type"]).lower(),
                        "label": int(row["label"]),
                        "window_idx": int(start + offset),
                        "feature": stats[offset],
                    }
                )
    if not window_rows:
        raise SystemExit(f"family '{family}': no windows (check {root})")
    windows = pd.DataFrame(window_rows, columns=list(WINDOW_COLUMNS))
    recording_df = recording_table_from_windows(windows)
    return recording_df[list(RECORDING_COLUMNS)], windows, tables


def base_parser(description: str) -> argparse.ArgumentParser:
    """审计脚本共用的参数。

    不含 ``--out``：每个脚本自己定义 ``--out`` 并给出各自的默认目录，
    避免重复注册同一个选项。
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--cache", default="outputs/probe_cache", help="probe cache root")
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--folds", nargs="+", default=None)
    parser.add_argument("--model-tag", default=None, help="cache subdirectory of the model")
    parser.add_argument("--feature", default="fusion", help="cached feature to probe")
    return parser


def runs_frame(results: list[dict]) -> pd.DataFrame:
    """探针结果 -> 一行一条的指标表。"""
    rows = [{key: value for key, value in result.items() if key not in _DROP} for result in results]
    return pd.DataFrame(rows)


RUN_KEYS: tuple[str, ...] = (
    "seed", "fold", "model_tag", "family", "encoder", "branch", "variant",
    "alignment", "cell", "direction", "cache", "probe_condition", "group",
)


def predictions_frame(results: list[dict], keys: tuple[str, ...] = RUN_KEYS) -> pd.DataFrame:
    """探针结果 -> 逐样本预测长表。"""
    frames = []
    for result in results:
        predictions = result.get("predictions")
        if predictions is None or len(predictions) == 0:
            continue
        frame = predictions.copy()
        for key in ("protocol", "axis", "probe"):
            frame.insert(0, key, result.get(key, ""))
        for key in keys:
            if key in result:
                frame[key] = result[key]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["protocol", "axis", "probe", "recording_id", "subject_id", "prediction", "correct"]
        )
    return pd.concat(frames, ignore_index=True)


def per_identity_frame(results: list[dict], keys: tuple[str, ...] = RUN_KEYS) -> pd.DataFrame:
    """探针结果 -> 每身份召回长表。"""
    frames = []
    for result in results:
        per_identity = result.get("per_identity")
        if per_identity is None or len(per_identity) == 0:
            continue
        frame = per_identity.copy()
        for key in ("protocol", "axis", "probe"):
            frame.insert(0, key, result.get(key, ""))
        for key in keys:
            if key in result:
                frame[key] = result[key]
        frames.append(frame)
    if not frames:
        return pd.DataFrame(columns=["protocol", "axis", "probe", "subject_id", "recall", "n"])
    return pd.concat(frames, ignore_index=True)


def summarize(
    runs: pd.DataFrame,
    group_keys: list[str],
    *,
    value: str = "accuracy",
) -> pd.DataFrame:
    """按分组键汇总准确率：均值、标准差、次数、相对机会倍数、退化比例。"""
    if runs.empty:
        return pd.DataFrame()
    grouped = runs.groupby(group_keys, dropna=False, sort=True)
    summary = grouped[value].agg(["mean", "std", "count"]).reset_index()
    summary = summary.rename(columns={"mean": "mean_accuracy", "std": "std_accuracy", "count": "n_runs"})
    if "chance" in runs.columns:
        chance = grouped["chance"].mean().reset_index()["chance"]
        summary["chance"] = chance.to_numpy()
        summary["chance_ratio"] = summary["mean_accuracy"] / summary["chance"]
    if "degenerate" in runs.columns:
        summary["degenerate_rate"] = grouped["degenerate"].mean().to_numpy()
    if "n_predicted_classes" in runs.columns:
        summary["mean_predicted_classes"] = grouped["n_predicted_classes"].mean().to_numpy()
    return summary


def save_outputs(
    out_dir: str | Path,
    results: list[dict],
    *,
    tables: dict[str, pd.DataFrame] | None = None,
    notes: list[str] | None = None,
    title: str = "Audit report",
    extra_json: dict | None = None,
) -> Path:
    """写出一组标准产物：runs / predictions / per_identity / 汇总表 / report.md。"""
    directory = ensure_dir(out_dir)
    runs = runs_frame(results)
    write_csv(directory / "runs.csv", runs)
    write_csv(directory / "predictions.csv", predictions_frame(results))
    write_csv(directory / "per_identity.csv", per_identity_frame(results))
    written: dict[str, pd.DataFrame] = {}
    for name, frame in (tables or {}).items():
        write_csv(directory / f"{name}.csv", frame)
        written[name] = frame
    if extra_json is not None:
        write_json(directory / "summary.json", extra_json)

    lines = [f"# {title}", ""]
    if notes:
        lines.append("## 说明")
        lines.append("")
        for note in notes:
            lines.append(f"- {note}")
        lines.append("")
    lines.append(f"- runs: {len(runs)}")
    if not runs.empty and {"protocol", "axis", "probe"} <= set(runs.columns):
        lines.append("")
        lines.append("## 协议 × 口径")
        lines.append("")
        lines.append(markdown_table(summarize(runs, ["protocol", "axis", "probe"])))
    for name, frame in written.items():
        lines.append("")
        lines.append(f"## {name}")
        lines.append("")
        lines.append(markdown_table(frame))
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return directory


def print_summary(runs: pd.DataFrame, group_keys: list[str]) -> None:
    if runs.empty:
        print("(no results)")
        return
    summary = summarize(runs, group_keys)
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summary.to_string(index=False))


def bootstrap_ci_mean(values, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    from audit.stats import bootstrap_ci

    return bootstrap_ci(np.asarray(values, dtype=float), np.mean, n_boot=n_boot, seed=seed)
