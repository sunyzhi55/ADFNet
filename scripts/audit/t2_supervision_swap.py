"""T2.1 监督轴互换：把训练标签从状态换成任务难度，检查身份残留是否跟随监督轴。

作用
----
旧的察觉：身份残留沿“未被监督的轴”保留、沿“被监督的轴”消失。如果这是
监督学习的普遍现象，那么把状态模型改成预测任务难度后应该出现镜像：
任务轴≈机会、警觉轴明显高于机会。

输入
----
- ``--cache``：用 ``--target task`` 训练出来的缓存（如 ``outputs/probe_cache_swap``）。
- ``--reference-cache``：原状态模型的缓存（``outputs/probe_cache``）。
- ``--seeds``、``--folds``、``--feature``、``--out``（默认 ``outputs/probe_audit/supervision_swap``）。

每个缓存都跑：四种混合协议（对齐 none）、同条件上界、条件均值中心化后的协议。
``--no-same-condition`` 可跳过同条件部分以节省时间。

输出（``--out``）
----------------
- 通用输出（``runs.csv`` 等，``cache`` 列区分 reference / swap）。
- ``pooled_summary.csv``：按缓存 × 轴 × 对齐汇总。
- ``same_condition_summary.csv``：同条件上界。
- ``summary.json``：两个缓存的轴平均准确率、差值、是否镜像。
- ``report.md``。

判据
----
- reference：任务轴 ≫ 机会、警觉轴接近机会；
- swap：任务轴接近机会、警觉轴 ≫ 机会 → 镜像成立，命题改为“身份残留跟随监督轴”；
- 不镜像 → 轴间差异来自数据或表征本身，不是监督轴效应。

运行::

    python scripts/audit/t2_supervision_swap.py --cache outputs/probe_cache_swap \
        --reference-cache outputs/probe_cache --seeds 42 43 44 \
        --out outputs/probe_audit/supervision_swap
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import (  # noqa: E402
    iter_fold_tables,
    run_aligned_protocol,
    run_pooled,
    run_same_condition,
    with_run_info,
)
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import POOLED_PROTOCOLS  # noqa: E402


def audit_cache(
    cache_root: str,
    label: str,
    args,
    results: list[dict],
    seeds=None,
) -> int:
    """对一个缓存跑主协议、同条件上界与中心化对齐。"""
    if seeds is None:
        seeds = args.seeds
    count = 0
    for entry, _fold, windows, recording_df in iter_fold_tables(
        cache_root,
        seeds=seeds,
        folds=args.folds,
        feature=args.feature,
        model_tag=args.model_tag,
    ):
        count += 1
        for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
            result["alignment"] = "none"
            results.append(with_run_info(result, entry, cache=label))
        if not args.no_same_condition:
            for result in run_same_condition(
                windows, ProbeSpec(level="window"), seed=entry.seed
            ):
                results.append(with_run_info(result, entry, cache=label))
        for protocol in POOLED_PROTOCOLS:
            result = run_aligned_protocol(
                recording_df, protocol, ProbeSpec(), "center",
                seed=entry.seed, lda_axis=protocol.axis,
            )
            results.append(with_run_info(result, entry, cache=label))
    return count


def build_verdict(runs: pd.DataFrame, reference_label: str, swap_label: str) -> dict:
    """根据汇总表判断是否镜像。"""
    pooled = runs[runs["axis"].isin(["state", "task"])].copy()
    if pooled.empty or "cache" not in pooled.columns:
        return {}
    naive = pooled[pooled["alignment"] == "none"]
    means = (
        naive.groupby(["cache", "axis"])["accuracy"].mean().unstack("axis")
    )
    payload: dict = {}
    for label in (reference_label, swap_label):
        if label in means.index:
            task = float(means.loc[label, "task"])
            state = float(means.loc[label, "state"])
            payload[label] = {
                "task_axis": task,
                "state_axis": state,
                "gap_task_minus_state": task - state,
                "chance": float(naive.loc[naive["cache"] == label, "chance"].mean()),
            }
    if reference_label in payload and swap_label in payload:
        ref = payload[reference_label]
        swap = payload[swap_label]
        payload["mirrored"] = bool(
            ref["gap_task_minus_state"] > 0.05
            and swap["gap_task_minus_state"] < -0.05
        )
        payload["mirror_strength"] = float(
            ref["gap_task_minus_state"] - swap["gap_task_minus_state"]
        )
    return payload


def main() -> None:
    parser = base_parser("Supervision-axis swap audit")
    parser.add_argument("--reference-cache", default="outputs/probe_cache")
    parser.add_argument("--reference-seeds", nargs="+", type=int, default=None,
                        help="seeds of the reference cache; "
                             "default: use all seeds found in --reference-cache")
    parser.add_argument("--out", default="outputs/probe_audit/supervision_swap")
    parser.add_argument("--no-same-condition", action="store_true")
    args = parser.parse_args()

    results: list[dict] = []
    reference_label = "reference"
    swap_label = "swap"
    count_ref = audit_cache(
        args.reference_cache, reference_label, args, results,
        seeds=args.reference_seeds,
    )
    print(f"[reference] folds={count_ref}")
    count_swap = audit_cache(args.cache, swap_label, args, results, seeds=args.seeds)
    print(f"[swap] folds={count_swap}")

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        pooled = runs[runs["axis"].isin(["state", "task"])]
        tables["pooled_summary"] = summarize(pooled, ["cache", "axis", "alignment"])
        same = runs[runs["axis"] == "same_condition"]
        if not same.empty:
            tables["same_condition_summary"] = summarize(same, ["cache", "cell"])
    verdict = build_verdict(runs, reference_label, swap_label)
    notes = [
        "reference = 状态模型（标签为 alert/sleepy）；swap = 任务模型（--target task，标签为 easy/hard）。",
        "alignment=none 为原始探针；alignment=center 为两个条件各自减去条件均值。",
        "镜像判据：reference 的任务轴 - 警觉轴 > 0.05 且 swap 的差值 < -0.05。",
    ]
    save_outputs(
        args.out, results, tables=tables, title="T2.1 Supervision-axis swap",
        notes=notes, extra_json=verdict,
    )
    if not runs.empty:
        print(tables["pooled_summary"].to_string(index=False))
    print(verdict)
    if verdict.get("mirrored"):
        print("verdict: MIRRORED — identity residual follows the supervised axis")
    elif verdict:
        print("verdict: NOT mirrored")


if __name__ == "__main__":
    main()
