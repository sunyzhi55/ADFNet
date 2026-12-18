"""T1.5d 分支归因（仅 ADFNet）。

作用
----
对 ADFNet 的四个特征分别跑四种混合协议：融合表征 ``fusion``、时序分支 ``temp``、
分布分支 ``dist``、分布分支的 2 维输入 ``dist_stats``（平均对数似然与 Wasserstein
距离）。用于判断身份信息在哪一个分支里。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``。
- ``--features``：缺省 ``fusion temp dist dist_stats``。

输出（``--out``）
----------------
- 通用输出；``runs.csv`` 的 ``branch`` 列是特征名，``width`` 是维度。
- ``summary_by_branch.csv``。

运行::

    python scripts/audit/t1_branch_attribution.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --features fusion temp dist dist_stats \
        --out outputs/probe_audit/branch"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.pipeline import run_pooled, training_side, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import recording_table_from_windows  # noqa: E402


def main() -> None:
    parser = base_parser("Branch attribution of identity information (ADFNet)")
    parser.add_argument("--features", nargs="+", default=["fusion", "temp", "dist", "dist_stats"])
    parser.add_argument("--out", default="outputs/probe_audit/branch")
    args = parser.parse_args()

    entries = discover(args.cache, seeds=args.seeds, folds=args.folds, model_tag=args.model_tag)
    results: list[dict] = []
    missing: set[str] = set()
    for feature in args.features:
        for entry in entries:
            fold = load_fold(entry, features=(feature,))
            if not fold.has(feature):
                missing.add(feature)
                continue
            windows = training_side(fold, window_table(fold, feature))
            recording_df = recording_table_from_windows(windows)
            for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
                results.append(with_run_info(result, entry, branch=feature, width=fold.feature_width(feature)))

    runs = runs_frame(results)
    tables = {}
    if not runs.empty:
        tables["summary_by_branch"] = summarize(runs, ["branch", "protocol", "axis"])
    notes = ["dist_stats 是分布分支的 2 维输入（平均对数似然、Wasserstein 距离）。"]
    if missing:
        notes.append(f"缓存中缺少的特征（已跳过）：{sorted(missing)}")
    save_outputs(args.out, results, tables=tables, title="T1.5d Branch attribution", notes=notes)
    if not runs.empty:
        print(tables["summary_by_branch"].to_string(index=False))


if __name__ == "__main__":
    main()
