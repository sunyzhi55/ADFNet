"""T2.2 模型变体：换编码器 / 分布族 / 自校准，检查“分轴差异”是否依赖具体模型。

作用
----
同一套审计，比较完整 ADFNet 与它的几个变体（Transformer 时序分支、高斯参考
分布、自校准参考分布）的跨条件身份准确率与位移预算，判断轴间差异是否随
模型结构 / 训练方式变化。

输入
----
- ``--cache-root``：各变体的缓存，子目录名为变体标签（``<out>/<variant>/seed<S>/loso_XX.npz``）。
- ``--variants``：要审计的变体标签；不给时取缓存根目录下的全部子目录。
- ``--reference-cache``：完整模型的缓存（可选，作为参照行）。
- ``--seeds``、``--folds``、``--feature``、``--out``（默认 ``outputs/probe_audit/model_variants``）。

输出
----
- 通用输出（``runs.csv`` 等，``variant`` 列区分模型）。
- ``pooled_summary.csv``、``same_condition_summary.csv``、``shift_budget.csv``。
- ``main_table.csv``：每个变体一行（任务轴 / 警觉轴 / 同条件 / R_task / R_state）。

运行::

    python scripts/audit/t2_model_variants.py --cache-root outputs/probe_cache_variants \
        --variants adf_tf_seed42 gauss_seed42 selfcal_seed42 \
        --reference-cache outputs/probe_cache --seeds 42 \
        --out outputs/probe_audit/model_variants
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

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


def audit_variant(
    cache_root: str,
    variant: str,
    seeds,
    folds,
    feature: str,
    results: list[dict],
    budget_rows: list[dict],
) -> int:
    entries = discover(cache_root, seeds=seeds, folds=folds, model_tag=variant)
    for entry in entries:
        fold = load_fold(entry, features=(feature,))
        windows = training_side(fold, window_table(fold, feature))
        recording_df = recording_table_from_windows(windows)
        for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
            result["alignment"] = "none"
            results.append(with_run_info(result, entry, variant=variant))
        for result in run_same_condition(windows, ProbeSpec(level="window"), seed=entry.seed):
            results.append(with_run_info(result, entry, variant=variant))
        for axis in ("state", "task"):
            budget_rows.append(
                {
                    "variant": variant,
                    "seed": entry.seed,
                    "fold": entry.fold,
                    **shift_budget(recording_df, axis),
                }
            )
    return len(entries)


def main() -> None:
    parser = base_parser("Audit of ADFNet model variants")
    parser.add_argument("--cache-root", default="outputs/probe_cache_variants")
    parser.add_argument("--variants", nargs="+", default=None)
    parser.add_argument("--reference-cache", default="outputs/probe_cache")
    parser.add_argument("--reference-seeds", nargs="+", type=int, default=None,
                        help="seeds of the reference cache; "
                             "default: use all seeds found in --reference-cache")
    parser.add_argument("--out", default="outputs/probe_audit/model_variants")
    args = parser.parse_args()

    if args.variants:
        variants = list(args.variants)
    else:
        entries = discover(args.cache_root, seeds=args.seeds, folds=args.folds)
        variants = sorted({entry.model_tag for entry in entries if entry.model_tag})
        if not variants:
            raise SystemExit(f"no variant cache directories under {args.cache_root}")

    results: list[dict] = []
    budget_rows: list[dict] = []
    for variant in variants:
        count = audit_variant(
            args.cache_root, variant, args.seeds, args.folds, args.feature,
            results, budget_rows,
        )
        print(f"[{variant}] folds={count}")

    if args.reference_cache and Path(args.reference_cache).exists():
        try:
            count = audit_variant(
                args.reference_cache, "adfnet_full", args.reference_seeds, args.folds,
                args.feature, results, budget_rows,
            )
            variants.append("adfnet_full")
            print(f"[adfnet_full] folds={count}")
        except FileNotFoundError as exc:
            print(f"[skip reference] {exc}")

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        pooled = runs[runs["axis"].isin(["state", "task"])]
        tables["pooled_summary"] = summarize(pooled, ["variant", "axis"])
        same = runs[runs["axis"] == "same_condition"]
        if not same.empty:
            tables["same_condition_summary"] = summarize(same, ["variant", "cell"])
    if budget_rows:
        budget = pd.DataFrame(budget_rows)
        tables["shift_budget"] = (
            budget.groupby(["variant", "axis"], sort=True)[
                ["shift_mahalanobis", "identity_spread", "shift_ratio"]
            ]
            .mean()
            .reset_index()
        )

    main_rows: list[dict] = []
    if not runs.empty:
        for variant, group in runs.groupby("variant", sort=True):
            alignment = (
                group["alignment"] if "alignment" in group.columns
                else pd.Series("none", index=group.index)
            )
            pooled = group[group["axis"].isin(["state", "task"]) & (alignment == "none")]
            same = group[group["axis"] == "same_condition"]
            row = {
                "variant": variant,
                "task_axis": float(pooled[pooled["axis"] == "task"]["accuracy"].mean())
                if (pooled["axis"] == "task").any() else float("nan"),
                "state_axis": float(pooled[pooled["axis"] == "state"]["accuracy"].mean())
                if (pooled["axis"] == "state").any() else float("nan"),
                "same_condition": float(same["accuracy"].mean()) if not same.empty else float("nan"),
                "chance": float(pooled["chance"].mean()) if not pooled.empty else float("nan"),
            }
            if budget_rows:
                budget = pd.DataFrame(budget_rows)
                sub = budget[budget["variant"] == variant]
                for axis in ("task", "state"):
                    values = sub[sub["axis"] == axis]["shift_ratio"]
                    row[f"R_{axis}"] = float(values.mean()) if len(values) else float("nan")
            main_rows.append(row)
    if main_rows:
        main_table = pd.DataFrame(main_rows)
        tables["main_table"] = main_table

    save_outputs(
        args.out, results, tables=tables, title="T2.2 ADFNet model variants",
        notes=[
            "每个变体与完整 ADFNet 在同一缓存口径下做身份审计。",
            "task_axis / state_axis 为两种混合协议的平均准确率；same_condition 为同录像前后半。",
        ],
    )
    if main_rows:
        print(tables["main_table"].to_string(index=False))


if __name__ == "__main__":
    main()
