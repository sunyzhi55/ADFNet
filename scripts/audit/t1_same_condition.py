"""T1.1 同条件身份准确率。

作用
----
每个条件单元内，把每条录像的窗口按时间切成前半与后半；用前半窗口训练 19 类
身份探针，在后半窗口上测试并按录像聚合，反方向再跑一次。训练与测试来自同一条
录像，因此它给出跨条件身份准确率的上限，也说明探针在该条件下是否具备检出能力。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``、``--feature``。
- ``--k-shot``：每条训练录像取的窗口数，缺省全部。

输出（``--out``）
----------------
- 通用输出：``runs.csv``、``predictions.csv``、``per_identity.csv``、``report.md``。
- ``summary_by_cell_direction.csv``、``summary_by_cell.csv``：按单元与方向汇总。

判据
----
- 四个单元都 ≥ 3× 机会：身份信息在各条件下都存在，警觉轴的零结果是跨状态迁移
  失败，不是信息缺失。
- 警觉单元也接近机会：表征在该状态下没有可解码的身份信息。

运行::

    python scripts/audit/t1_same_condition.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --out outputs/probe_audit/same_condition"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import iter_fold_tables, run_same_condition, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402


def main() -> None:
    parser = base_parser("Same-condition identity ceiling (recording halves)")
    parser.add_argument("--out", default="outputs/probe_audit/same_condition")
    parser.add_argument("--k-shot", type=int, default=None,
                        help="windows per training recording (default: all)")
    args = parser.parse_args()

    spec = ProbeSpec(level="window", k_shot=args.k_shot)
    results: list[dict] = []
    for entry, _fold, windows, _recording_df in iter_fold_tables(
        args.cache, seeds=args.seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        for result in run_same_condition(windows, spec, seed=entry.seed):
            results.append(with_run_info(result, entry))

    runs = runs_frame(results)
    tables = {}
    if not runs.empty:
        tables["summary_by_cell_direction"] = summarize(runs, ["cell", "direction"])
        tables["summary_by_cell"] = summarize(runs, ["cell"])
    save_outputs(
        args.out, results, tables=tables,
        title="T1.1 Same-condition identity ceiling",
        notes=[
            "训练 / 测试来自同一条录像的前后半（按窗口时间顺序），窗口级训练、录像级聚合。",
            "同条件准确率包含会话特异成分，是跨条件身份准确率的上界。",
            f"probe={spec.name}",
        ],
    )
    if not runs.empty:
        print(summarize(runs, ["cell", "direction"]).to_string(index=False))


if __name__ == "__main__":
    main()
