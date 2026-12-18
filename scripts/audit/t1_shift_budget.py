"""T1.2 位移预算与对齐。

作用
----
区分两种解释：表征里没有身份信息；身份信息存在，但条件位移远大于身份散布，
探针退化为常数预测。本脚本给出可比的量，并逐步去除位移后重跑探针。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``、``--feature``。
- ``--alignments``：``none``、``center``（条件均值中心化）、``coral``（协方差对齐）、
  ``lda``（去掉判别方向）。三者只用条件标签，不用身份标签。
- ``--shrinkage``：协方差收缩系数，默认 0.1。
- ``--subspace-k``：身份子空间维数，默认 5 与 10。

处理
----
- 位移预算：位移 Δ（两个条件均值间的 Mahalanobis 距离）、身份散布 S_id（条件内
  被试质心间的平均欧氏距离）、位移比 R = Δ / S_id。
- 身份子空间：条件内 19 个被试质心张成的子空间在两个条件之间的主角度；对照是
  同一条录像前后半之间的主角度。

输出（``--out``）
----------------
- 通用输出。
- ``shift_budget_runs.csv``、``shift_budget_summary.csv``：按轴汇总 Δ、S_id、R。
- ``alignment_summary.csv``：协议 × 对齐的平均准确率。
- ``subspace_angles_runs.csv``、``subspace_angles_summary.csv``、
  ``subspace_null_runs.csv``、``subspace_null_summary.csv``。
- ``report.md`` 末尾给出判定文字。

判据
----
- 中心化或 CORAL 后警觉轴 ≥ 2× 机会，且 ≥ 任务轴对齐后准确率的 1/2：位移遮蔽。
- 所有对齐下警觉轴仍 < 1.5× 机会：信息缺失；用 T1.5c 判断是输入本来没有，还是
  训练去掉的。

运行::

    python scripts/audit/t1_shift_budget.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --alignments none center coral lda \
        --out outputs/probe_audit/shift_budget"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.alignment import (  # noqa: E402
    ALIGNMENTS,
    identity_subspace,
    principal_angle_cosines,
    shift_budget,
    subspace_angles,
)
from audit.pipeline import (  # noqa: E402
    iter_fold_tables,
    recording_features,
    run_aligned_protocol,
    with_run_info,
)
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import (  # noqa: E402
    CELLS,
    POOLED_PROTOCOLS,
    cell_mask,
    half_split_masks,
    recording_table_from_windows,
)

AXES: tuple[str, ...] = ("state", "task")


def half_null_angles(windows: pd.DataFrame, k: int) -> list[dict]:
    """零分布：同一条录像前后半的身份子空间主角度（每个单元一条）。"""
    first, second = half_split_masks(windows)
    table_a = recording_table_from_windows(windows.loc[first].reset_index(drop=True))
    table_b = recording_table_from_windows(windows.loc[second].reset_index(drop=True))
    rows: list[dict] = []
    for cell in CELLS:
        mask_a = cell_mask(table_a, cell)
        mask_b = cell_mask(table_b, cell)
        if int(mask_a.sum()) < 3 or int(mask_b.sum()) < 3:
            continue
        basis_a = identity_subspace(
            recording_features(table_a.loc[mask_a]),
            table_a.loc[mask_a, "subject_id"].astype(str).to_numpy(), k,
        )
        basis_b = identity_subspace(
            recording_features(table_b.loc[mask_b]),
            table_b.loc[mask_b, "subject_id"].astype(str).to_numpy(), k,
        )
        cosines = principal_angle_cosines(basis_a, basis_b)
        rows.append(
            {
                "cell": cell.name,
                "k": int(basis_a.shape[1]),
                "mean_cosine": float(cosines.mean()),
                "min_cosine": float(cosines.min()),
                "max_cosine": float(cosines.max()),
                "cosines": json.dumps([round(float(c), 6) for c in cosines]),
            }
        )
    return rows


def _verdict_notes(summary: pd.DataFrame) -> list[str]:
    notes: list[str] = []
    if summary.empty:
        return notes
    chance = float(summary["chance"].iloc[0]) if "chance" in summary.columns else float("nan")
    aligned: dict[str, float] = {}
    for axis in AXES:
        sub = summary[summary["axis"] == axis]
        if sub.empty:
            continue
        by_alignment = sub.groupby("alignment")["mean_accuracy"].mean()
        naive = float(by_alignment.get("none", float("nan")))
        others = by_alignment.drop(labels=["none"], errors="ignore")
        best = float(others.max()) if not others.empty else naive
        aligned[axis] = best
        notes.append(
            f"{axis}: naive={naive:.4f} ({naive / chance:.2f}x chance), "
            f"best-aligned={best:.4f} ({best / chance:.2f}x chance)"
        )
    if {"state", "task"} <= set(aligned):
        state, task = aligned["state"], aligned["task"]
        if state >= 2.0 * chance and state >= 0.5 * task:
            notes.append("判定：警觉轴更像【位移遮蔽】（对齐后身份可解码）。")
        elif state < 1.5 * chance:
            notes.append("判定：警觉轴在所有对齐下都接近机会（【擦除 / 继承】候选）。")
        else:
            notes.append("判定：介于两者之间，需要结合 T1.5 的多特征族结果判断。")
    return notes


def main() -> None:
    parser = base_parser("Shift budget, alignment ladder and identity-subspace angles")
    parser.add_argument("--alignments", nargs="+", default=list(ALIGNMENTS), choices=list(ALIGNMENTS))
    parser.add_argument("--shrinkage", type=float, default=0.1)
    parser.add_argument("--subspace-k", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--out", default="outputs/probe_audit/shift_budget")
    args = parser.parse_args()

    results: list[dict] = []
    budget_rows: list[dict] = []
    angle_rows: list[dict] = []
    null_rows: list[dict] = []
    spec = ProbeSpec()

    for entry, _fold, windows, recording_df in iter_fold_tables(
        args.cache, seeds=args.seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        for axis in AXES:
            budget = shift_budget(recording_df, axis, shrinkage=args.shrinkage)
            budget_rows.append({"seed": entry.seed, "fold": entry.fold, **budget})
            for k in args.subspace_k:
                angles = subspace_angles(recording_df, axis, k=k)
                angle_rows.append(
                    {
                        "seed": entry.seed,
                        "fold": entry.fold,
                        "axis": axis,
                        "k": angles["k"],
                        "mean_cosine": angles["mean_cosine"],
                        "min_cosine": angles["min_cosine"],
                        "max_cosine": angles["max_cosine"],
                        "cosines": json.dumps([round(float(c), 6) for c in angles["cosines"]]),
                    }
                )
        for k in args.subspace_k:
            for row in half_null_angles(windows, k):
                null_rows.append({"seed": entry.seed, "fold": entry.fold, **row})
        for protocol in POOLED_PROTOCOLS:
            for alignment in args.alignments:
                result = run_aligned_protocol(
                    recording_df, protocol, spec, alignment,
                    seed=entry.seed, lda_axis=protocol.axis, shrinkage=args.shrinkage,
                )
                results.append(with_run_info(result, entry))

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if budget_rows:
        budget = pd.DataFrame(budget_rows)
        tables["shift_budget_runs"] = budget
        tables["shift_budget_summary"] = (
            budget.groupby("axis", sort=True)[
                ["shift_mahalanobis", "shift_euclidean", "identity_spread", "shift_ratio"]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        tables["shift_budget_summary"].columns = [
            "_".join(part for part in column if part) if isinstance(column, tuple) else column
            for column in tables["shift_budget_summary"].columns
        ]
    if angle_rows:
        angles = pd.DataFrame(angle_rows)
        tables["subspace_angles_runs"] = angles
        tables["subspace_angles_summary"] = (
            angles.groupby(["axis", "k"], sort=True)[["mean_cosine", "min_cosine", "max_cosine"]]
            .mean()
            .reset_index()
        )
    if null_rows:
        null = pd.DataFrame(null_rows)
        tables["subspace_null_runs"] = null
        tables["subspace_null_summary"] = (
            null.groupby(["cell", "k"], sort=True)[["mean_cosine", "min_cosine", "max_cosine"]]
            .mean()
            .reset_index()
        )
    alignment_summary = summarize(runs, ["protocol", "axis", "alignment"]) if not runs.empty else pd.DataFrame()
    tables["alignment_summary"] = alignment_summary

    notes = _verdict_notes(alignment_summary)
    notes.append(
        "center / coral 是直推式但无标签的变换（只用条件标签，不使用身份标签）；"
        "lda 的判别方向在训练侧被试的两种条件录像上拟合。"
    )
    notes.append(
        "身份子空间主角度的零分布是同录像前后半之间的角度（subspace_null_summary）。"
    )
    save_outputs(
        args.out, results, tables=tables, title="T1.2 Shift budget and alignment", notes=notes,
    )
    if not alignment_summary.empty:
        print(alignment_summary.to_string(index=False))
    for note in notes:
        print(note)


if __name__ == "__main__":
    main()
