"""T0.3 回归校验：用缓存重算四种混合协议，与既有探针产物逐行比对。

作用
----
既有产物来自 ``scripts/identity_probe.py``（种子 444 / 45 / 46，每种子 20 折）。
本脚本只使用各折训练侧被试的录像（与旧脚本一致），用审计库重算四种混合协议，
应得到完全相同的准确率。任何差异都说明缓存或审计库有误。

输入
----
- ``--cache``：旧三个种子的缓存（``outputs/probe_cache_legacy``）。
- ``--reference``：``outputs/identity_probe/identity_probe_fold_metrics.csv``。
- ``--seeds``、``--tol``（默认 1e-12）。

输出
----
- ``<out>/regression.csv``：列为 ``seed, fold, protocol, reference_accuracy,
  recomputed_accuracy, abs_diff, status``。

判据
----
输出 ``regression check OK``（240 行全部 ``status=ok``）。不一致时退出码为 1。

运行::

    python scripts/audit/t0_regression.py --cache outputs/probe_cache_legacy \
        --reference outputs/identity_probe/identity_probe_fold_metrics.csv \
        --seeds 444 45 46 --out outputs/probe_audit/regression"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, ensure_dir, write_csv  # noqa: E402

from audit.pipeline import iter_fold_tables, run_pooled  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402


def main() -> None:
    parser = base_parser("Recompute the four pooled protocols from a cache and compare")
    parser.add_argument("--reference", required=True, help="identity_probe_fold_metrics.csv")
    parser.add_argument("--tol", type=float, default=1e-12)
    parser.add_argument("--out", default="outputs/probe_audit/regression")
    args = parser.parse_args()
    seeds = args.seeds or [444, 45, 46]

    reference = pd.read_csv(args.reference)
    reference["fold_id"] = reference["fold"].astype(str).str.replace("loso_", "", regex=False)

    rows: list[dict] = []
    for entry, _fold, _windows, recording_df in iter_fold_tables(
        args.cache, seeds=seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
            match = reference[
                (reference["seed"] == entry.seed)
                & (reference["fold_id"] == entry.fold)
                & (reference["protocol"] == result["protocol"])
            ]
            if match.empty:
                rows.append(
                    {
                        "seed": entry.seed, "fold": entry.fold, "protocol": result["protocol"],
                        "reference_accuracy": float("nan"), "recomputed_accuracy": result["accuracy"],
                        "abs_diff": float("nan"), "status": "missing_reference",
                    }
                )
                continue
            expected = float(match["accuracy"].iloc[0])
            difference = abs(expected - float(result["accuracy"]))
            rows.append(
                {
                    "seed": entry.seed, "fold": entry.fold, "protocol": result["protocol"],
                    "reference_accuracy": expected, "recomputed_accuracy": float(result["accuracy"]),
                    "abs_diff": difference,
                    "status": "ok" if difference <= args.tol else "mismatch",
                }
            )

    frame = pd.DataFrame(rows)
    out_dir = ensure_dir(args.out)
    write_csv(out_dir / "regression.csv", frame)
    if frame.empty:
        raise SystemExit("no comparisons were made (check --cache / --seeds / --reference)")

    counts = frame["status"].value_counts().to_dict()
    print(f"comparisons={len(frame)} status={counts}")
    bad = frame[frame["status"] != "ok"]
    if not bad.empty:
        with pd.option_context("display.width", 200):
            print(bad.head(20).to_string(index=False))
        raise SystemExit(f"regression check FAILED ({len(bad)} rows); see {out_dir / 'regression.csv'}")
    print(f"regression check OK -> {out_dir / 'regression.csv'}")


if __name__ == "__main__":
    main()
