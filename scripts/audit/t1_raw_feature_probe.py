"""T1.5c 无训练参照（一）：原始特征统计量上的身份探针。

作用
----
不训练，直接在原始特征的窗口统计量上跑同一套探针，给出"输入本身携带多少身份
信息"的参照。窗口统计量按录像平均；每折留一被试（19 类，机会 1/19）。

输入
----
- ``--tables``：特征表根目录。
- ``--families``、``--window-size``、``--stride``。
- ``--same-condition-folds``：跑同条件探针的折数。

输出（``--out``）
----------------
- 通用输出；``runs.csv`` 的 ``family`` 列区分特征族。
- ``pooled_summary.csv``、``same_condition_summary.csv``。

判据
----
原始特征已呈"任务轴高、警觉轴低"时，模式来自输入几何，训练没有改变它。

运行::

    python scripts/audit/t1_raw_feature_probe.py --tables outputs/feature_tables \
        --families adf gaze face ear blink --out outputs/probe_audit/raw_feature_probe"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import load_family_windows, runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import run_pooled, run_same_condition  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Identity probes on raw feature statistics")
    parser.add_argument("--tables", default="outputs/feature_tables")
    parser.add_argument("--families", nargs="+", default=["adf", "gaze", "face", "ear", "blink"])
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--same-condition-folds", type=int, default=20,
                        help="how many leave-one-subject-out folds also run the same-condition probe")
    parser.add_argument("--out", default="outputs/probe_audit/raw_feature_probe")
    args = parser.parse_args()

    results: list[dict] = []
    for family in args.families:
        if not (Path(args.tables) / family / "index.json").exists():
            print(f"[skip] {family}: no feature tables")
            continue
        recording_df, windows, _tables = load_family_windows(
            args.tables, family, window_size=args.window_size, stride=args.stride,
        )
        subjects = sorted(recording_df["subject_id"].astype(str).unique())
        for fold_index, heldout in enumerate(subjects):
            rec = recording_df[recording_df["subject_id"].astype(str) != heldout].reset_index(drop=True)
            for result in run_pooled(rec, ProbeSpec(), seed=0):
                result.update({"family": family, "seed": 0, "fold": heldout, "model_tag": "raw"})
                results.append(result)
            if fold_index < args.same_condition_folds:
                win = windows[windows["subject_id"].astype(str) != heldout].reset_index(drop=True)
                for result in run_same_condition(win, ProbeSpec(level="window"), seed=0):
                    result.update({"family": family, "seed": 0, "fold": heldout, "model_tag": "raw"})
                    results.append(result)
        print(f"[{family}] recordings={len(recording_df)} windows={len(windows)}")

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        tables["pooled_summary"] = summarize(
            runs[runs["axis"] != "same_condition"], ["family", "protocol", "axis"]
        )
        tables["same_condition_summary"] = summarize(
            runs[runs["axis"] == "same_condition"], ["family", "cell"]
        )
    save_outputs(
        args.out, results, tables=tables, title="T1.5c Raw feature statistics (no training)",
        notes=[
            "特征 = 窗口统计量按录像平均；无任何训练。",
            "每折留一被试（19 类，机会 1/19），与训练后表征的探针口径一致。",
        ],
    )
    if not runs.empty:
        with pd.option_context("display.width", 220, "display.max_rows", 200):
            print(tables["pooled_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
