"""T1.3 单元对矩阵。

作用
----
把 2×2 设计的四个单元（easy/hard × alert/sleepy）两两作为训练与测试，共 12 个
有序对，每侧每人 1 条录像。单轴任务位移、单轴状态位移与双轴位移分开汇总。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``、``--feature``。

输出（``--out``）
----------------
- 通用输出。
- ``summary_by_shift.csv``：按 ``task`` / ``state`` / ``both`` 汇总。
- ``summary_by_pair.csv``：按训练单元 × 测试单元汇总。
- ``matrix_mean_accuracy.csv``：训练单元 × 测试单元的平均准确率。

判据
----
单轴任务位移的平均准确率明显高于单轴状态位移，说明轴间差异不是由"两侧各混两种
条件"造成的。

运行::

    python scripts/audit/t1_cell_matrix.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --out outputs/probe_audit/cell_matrix"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import iter_fold_tables, run_cells, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402


def main() -> None:
    parser = base_parser("Cell-to-cell identity probe matrix")
    parser.add_argument("--out", default="outputs/probe_audit/cell_matrix")
    args = parser.parse_args()

    results: list[dict] = []
    for entry, _fold, _windows, recording_df in iter_fold_tables(
        args.cache, seeds=args.seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        for result in run_cells(recording_df, ProbeSpec(), seed=entry.seed):
            train_cell, _, test_cell = str(result["protocol"]).partition("__to__")
            results.append(
                with_run_info(
                    result, entry,
                    train_cell=train_cell, test_cell=test_cell, shift=result["axis"],
                )
            )

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        tables["summary_by_shift"] = summarize(runs, ["shift"])
        tables["summary_by_pair"] = summarize(runs, ["train_cell", "test_cell", "shift"])
        tables["matrix_mean_accuracy"] = (
            runs.pivot_table(
                index="train_cell", columns="test_cell", values="accuracy", aggfunc="mean",
            )
            .round(4)
            .reset_index()
        )
    save_outputs(
        args.out, results, tables=tables, title="T1.3 Cell-to-cell identity matrix",
        notes=[
            "每侧每人 1 条录像（1-shot），机会水平 1/19 ≈ 5.26%。",
            "EA/ES/HA/HS = easy/hard × alert/sleepy。",
        ],
    )
    if not runs.empty:
        print(tables["summary_by_shift"].to_string(index=False))
        print()
        print(tables["matrix_mean_accuracy"].to_string(index=False))


if __name__ == "__main__":
    main()
