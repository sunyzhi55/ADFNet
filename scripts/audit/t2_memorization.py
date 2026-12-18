"""T2.3 记忆化对照：用 10 名被试训练，分别在训练过的与未见的被试上做身份探针。

作用
----
身份探针是闭集探针，测试侧被试都在模型训练时出现过。如果泄漏部分来自
训练集记忆，那么“训练过的被试”上的身份可解码性应高于“未见过的被试”。
本脚本用 ``--train-subjects-n 10`` 训练出的模型，对每条缓存的每一折：

- ``touched``：该折实际参与训练 / 内层验证的 10 名被试；
- ``trained``：其中真正用于梯度更新的 9 名（不含内层验证被试）；
- ``untouched``：其余 10 名从未参与该折训练或选轮的被试。

分别在这三组上做闭集身份探针（四种混合协议 + 同条件上界）。

输入
----
- ``--cache-root``：记忆化实验的缓存，结构为 ``<cache-root>/<rep>/seed<S>/loso_XX.npz``。
  每个 rep 目录名即模型标签（如 ``n10_r0``）。
- ``--seeds``、``--folds``、``--feature``。
- ``--same-condition-folds``：每个 rep 只在前 N 折上跑同条件上界（默认 3，0 表示跳过）。

输出（``--out``，默认 ``outputs/probe_audit/memorization``）
------------------------------------------------------------
- 通用输出（``runs.csv`` 的 ``group`` 列区分 trained / touched / untouched）。
- ``pooled_summary.csv``、``same_condition_summary.csv``、``group_comparison.csv``。
- ``report.md``。

判据
----
- 训练过 ≫ 未见（同一轴、同一协议）：泄漏被训练记忆抬高，正文以未见被试为准；
- 两者接近：记忆化不是主要原因。

运行::

    python scripts/audit/t2_memorization.py --cache-root outputs/probe_cache_mem \
        --seeds 42 --same-condition-folds 3 --out outputs/probe_audit/memorization
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ROOT, base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.pipeline import run_pooled, run_same_condition, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import recording_table_from_windows  # noqa: E402


def _fold_key(value: str) -> str:
    return str(value).replace("loso_", "").lstrip("0") or "0"


def find_fold_plan(fold, entry, cache_root: str) -> dict | None:
    """从 checkpoint 路径（或缓存目录）找到 hparams.json 里的 fold_plan 条目。"""
    checkpoint = fold.meta.get("checkpoint")
    candidates: list[Path] = []
    if checkpoint:
        checkpoint_path = Path(checkpoint)
        if not checkpoint_path.is_absolute():
            candidates.append(ROOT / checkpoint_path)
        candidates.append(checkpoint_path)
        for path in list(candidates):
            candidates.append(path.parent.parent / "hparams.json")
    candidates.append(Path(cache_root) / entry.model_tag / "hparams.json")
    for path in candidates:
        if path.suffix == ".json" and path.exists():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            for item in payload.get("fold_plan", []):
                if _fold_key(item.get("fold", "")) == _fold_key(entry.fold):
                    return item
    return None


def build_groups(plan: dict, subjects: set[str]) -> dict[str, set[str]]:
    """touched = 训练 + 内层验证；trained = 只含实际训练；untouched = 其余。"""
    touched = {str(subject) for subject in plan.get("train_subjects", [])}
    inner = {str(subject) for subject in plan.get("inner_val_subjects", [])}
    trained = touched - inner
    untouched = set(subjects) - touched
    return {"trained": trained, "touched": touched, "untouched": untouched}


def main() -> None:
    parser = base_parser("Memorisation control for closed-set identity probes")
    parser.add_argument("--cache-root", default="outputs/probe_cache_mem")
    parser.add_argument("--same-condition-folds", type=int, default=3)
    parser.add_argument("--out", default="outputs/probe_audit/memorization")
    args = parser.parse_args()

    entries = discover(args.cache_root, seeds=args.seeds, folds=args.folds)
    results: list[dict] = []
    skipped: list[str] = []
    seen_folds: dict[tuple[str, int], int] = defaultdict(int)
    subject_pool = None

    for entry in entries:
        fold = load_fold(entry, features=(args.feature,))
        windows = window_table(fold, args.feature)
        if subject_pool is None:
            subject_pool = {str(s) for s in windows["subject_id"].unique()}
        plan = find_fold_plan(fold, entry, args.cache_root)
        if plan is None:
            skipped.append(f"{entry.model_tag}/seed{entry.seed}/{entry.fold}")
            continue
        groups = build_groups(plan, subject_pool)
        seen_folds[(entry.model_tag, entry.seed)] += 1
        run_same = (
            args.same_condition_folds > 0
            and seen_folds[(entry.model_tag, entry.seed)] <= args.same_condition_folds
        )
        for group_name, subjects in groups.items():
            if len(subjects) < 2:
                continue
            subset = windows[windows["subject_id"].astype(str).isin(subjects)].reset_index(drop=True)
            recording_df = recording_table_from_windows(subset)
            for result in run_pooled(recording_df, ProbeSpec(), seed=entry.seed):
                result["alignment"] = "none"
                results.append(with_run_info(result, entry, group=group_name))
            if run_same:
                for result in run_same_condition(
                    subset, ProbeSpec(level="window"), seed=entry.seed
                ):
                    results.append(with_run_info(result, entry, group=group_name))
            del recording_df

    if skipped:
        print(f"[warn] {len(skipped)} folds skipped (no fold_plan found): {skipped[:3]}")
    if not results:
        raise SystemExit(
            "no probe results: make sure each rep has hparams.json with fold_plan "
            f"(checked under {args.cache_root})"
        )

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {}
    pooled = runs[runs["axis"].isin(["state", "task"])]
    tables["pooled_summary"] = summarize(pooled, ["model_tag", "group", "axis"])
    same = runs[runs["axis"] == "same_condition"]
    if not same.empty:
        tables["same_condition_summary"] = summarize(same, ["model_tag", "group", "cell"])

    # 组间比较：touched vs untouched、trained vs untouched（按轴）
    comparison_rows: list[dict] = []
    for (model_tag, seed, axis, protocol), group in pooled.groupby(
        ["model_tag", "seed", "axis", "protocol"], sort=True
    ):
        means = group.groupby("group")["accuracy"].mean()
        chance = float(group["chance"].mean())
        row = {"model_tag": model_tag, "seed": seed, "axis": axis, "protocol": protocol,
               "chance": chance}
        for name in ("trained", "touched", "untouched"):
            row[name] = float(means.get(name, float("nan")))
        comparison_rows.append(row)
    comparison = pd.DataFrame(comparison_rows)
    if not comparison.empty:
        tables["group_comparison"] = comparison
        overall = (
            comparison.groupby(["axis", "protocol"], sort=True)[
                ["trained", "touched", "untouched", "chance"]
            ]
            .mean()
            .reset_index()
        )
        overall["touched_minus_untouched"] = overall["touched"] - overall["untouched"]
        overall["trained_minus_untouched"] = overall["trained"] - overall["untouched"]
        tables["group_comparison_mean"] = overall

    save_outputs(
        args.out, results, tables=tables, title="T2.3 Memorisation control",
        notes=[
            "touched = 参与训练或内层选轮的 10 名被试；trained = 其中实际参与梯度更新的 9 名；untouched = 其余 10 名。",
            "闭集身份探针在同一组内进行（机会水平 1/组内被试数），比较 trained/touched 与 untouched。",
            f"skipped folds: {len(skipped)}",
        ],
    )
    if not comparison.empty:
        with pd.option_context("display.width", 220):
            print(tables["group_comparison_mean"].to_string(index=False))


if __name__ == "__main__":
    main()
