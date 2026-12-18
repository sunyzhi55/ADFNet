"""T1.4 探针能力扫描。

作用
----
检查警觉轴的零结果是否由探针能力不足造成：扫描训练样本量（录像级 / 窗口级）、
分类器族（线性 / RBF-SVM / MLP / GBDT）、每条训练录像的窗口数、正则强度与 PCA
维数，并运行身份标签置换的对照。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``、``--feature``。
- ``--levels``：``recording_linear``、``window_linear``、``window_svm``、
  ``window_mlp``、``window_gbdt``。
- ``--kshot``：窗口级训练时每条录像取的窗口数，例如 ``1 2 4 8 16 all``。
- ``--c-grid``、``--pca-grid``：线性口径的正则强度与 PCA 维数。
- ``--control-repeats``、``--no-control``：置换对照的重复次数与开关。
- ``--heavy-seeds``、``--heavy-max-folds``：非线性口径只在这些种子的前若干折上
  运行（默认第一个种子的前 5 折）。

输出（``--out``）
----------------
- 通用输出；``runs.csv`` 的 ``variant`` 列区分口径（``base``、``C*``、``pca*``、
  ``k*``、``control_shuffled``）。
- ``summary_by_variant.csv``、``runs_by_variant.csv``。

判据
----
- 任一口径把警觉轴抬到 ≥ 2× 机会：主张限定在线性、录像级、2-shot 口径。
- ``control_shuffled`` 应回到机会水平；否则探针实现有误。

运行::

    python scripts/audit/t1_capacity_ladder.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --levels recording_linear window_linear window_svm \
        window_mlp window_gbdt --kshot 1 2 4 8 16 all --c-grid 0.01 0.1 1 10 \
        --pca-grid 10 20 50 --heavy-seeds 42 --heavy-max-folds 5 \
        --out outputs/probe_audit/capacity"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, runs_frame, save_outputs, summarize  # noqa: E402

from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.controls import shuffle_identity  # noqa: E402
from audit.pipeline import run_pooled, training_side, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import recording_table_from_windows  # noqa: E402

LEVEL_KINDS: dict[str, tuple[str, str]] = {
    "recording_linear": ("recording", "logreg"),
    "window_linear": ("window", "logreg"),
    "window_svm": ("window", "svm_rbf"),
    "window_mlp": ("window", "mlp"),
    "window_gbdt": ("window", "gbdt"),
}
HEAVY_KINDS: frozenset[str] = frozenset({"svm_rbf", "mlp", "gbdt"})


def build_specs(args) -> list[tuple[str, ProbeSpec]]:
    specs: list[tuple[str, ProbeSpec]] = []
    for level in args.levels:
        probe_level, kind = LEVEL_KINDS[level]
        base = ProbeSpec(kind=kind, level=probe_level)
        specs.append(("base", base))
        if kind == "logreg":
            for value in args.c_grid:
                specs.append((f"C{float(value):g}", replace(base, C=float(value))))
            for value in args.pca_grid:
                specs.append((f"pca{int(value)}", replace(base, pca_dim=int(value))))
            if probe_level == "window":
                for value in args.kshot:
                    k_shot = None if str(value) == "all" else int(value)
                    specs.append((f"k{value}", replace(base, k_shot=k_shot)))
    return specs


def main() -> None:
    parser = base_parser("Probe capacity ladder")
    parser.add_argument("--levels", nargs="+", default=list(LEVEL_KINDS), choices=list(LEVEL_KINDS))
    parser.add_argument("--kshot", nargs="+", default=["1", "2", "4", "8", "16", "all"])
    parser.add_argument("--c-grid", nargs="+", type=float, default=[0.01, 0.1, 1.0, 10.0])
    parser.add_argument("--pca-grid", nargs="+", type=int, default=[10, 20, 50])
    parser.add_argument("--control-repeats", type=int, default=1)
    parser.add_argument("--no-control", action="store_true")
    parser.add_argument("--heavy-seeds", nargs="+", type=int, default=None)
    parser.add_argument("--heavy-max-folds", type=int, default=5)
    parser.add_argument("--out", default="outputs/probe_audit/capacity")
    args = parser.parse_args()

    specs = build_specs(args)
    entries = discover(args.cache, seeds=args.seeds, folds=args.folds, model_tag=args.model_tag)
    seeds_sorted = sorted({entry.seed for entry in entries})
    heavy_seeds = set(args.heavy_seeds or ([seeds_sorted[0]] if seeds_sorted else []))
    fold_rank: dict[tuple[int, str], int] = {}
    for entry in entries:
        fold_rank.setdefault((entry.seed, entry.fold), 0)
        fold_rank[(entry.seed, entry.fold)] = sum(
            1 for other in entries if other.seed == entry.seed and other.fold < entry.fold
        )

    results: list[dict] = []
    for entry in entries:
        fold = load_fold(entry, features=(args.feature,))
        windows = training_side(fold, window_table(fold, args.feature))
        recording_df = recording_table_from_windows(windows)
        for tag, spec in specs:
            if spec.kind in HEAVY_KINDS:
                if entry.seed not in heavy_seeds or fold_rank[(entry.seed, entry.fold)] >= args.heavy_max_folds:
                    continue
            for result in run_pooled(recording_df, spec, seed=entry.seed, window_df=windows):
                results.append(with_run_info(result, entry, variant=tag))
        if not args.no_control:
            fold_number = int(entry.fold) if str(entry.fold).isdigit() else 0
            for repeat in range(args.control_repeats):
                rng = np.random.default_rng([entry.seed, fold_number, repeat])
                shuffled = shuffle_identity(recording_df, rng)
                for result in run_pooled(shuffled, ProbeSpec(), seed=entry.seed):
                    results.append(with_run_info(result, entry, variant="control_shuffled"))

    runs = runs_frame(results)
    tables = {}
    if not runs.empty:
        tables["summary_by_variant"] = summarize(runs, ["protocol", "axis", "variant"])
        tables["runs_by_variant"] = (
            runs.groupby(["variant", "probe"], dropna=False).size().reset_index(name="n_runs")
        )
    save_outputs(
        args.out, results, tables=tables, title="T1.4 Probe capacity ladder",
        notes=[
            "variant=base 是各口径的默认配置；C* / pca* / k* 是线性口径的扫描。",
            "control_shuffled：身份标签在每个单元内置换，应回到机会水平。",
            f"非线性口径仅在 seeds={sorted(heavy_seeds)} 的前 {args.heavy_max_folds} 折上运行。",
        ],
    )
    if not runs.empty:
        with pd.option_context("display.width", 220, "display.max_rows", 200):
            print(tables["summary_by_variant"].to_string(index=False))


if __name__ == "__main__":
    main()
