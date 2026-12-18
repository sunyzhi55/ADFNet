"""T1.6 统计口径与可审计性。

作用
----
把统计口径改为受试者级，并落盘逐样本预测。

处理
----
1. 受试者级配对检验：每个被试在任务轴与警觉轴上的平均召回之差（n = 20），给出
   精确 Wilcoxon 符号秩 p 值、rank-biserial、Hodges–Lehmann 估计与 95% CI、最小
   可检出效应。
2. 各协议对机会水平：受试者级单样本 Wilcoxon（召回 − 机会，单侧）。
3. 随机化检验：在每个单元内置换身份标签后重拟合探针，重算各协议准确率与轴间差；
   p = (1 + #{|置换值| ≥ |观测值|}) / (1 + 置换次数)；对四个协议做 Holm 校正。
4. 退化预测器：预测类别数 ≤ 1 的运行比例。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--model-tag``、``--feature``。
- ``--permutations``（默认 2000）、``--n-jobs``、``--perm-seed``。

输出（``--out``）
----------------
- 通用输出。
- ``protocol_tests.csv``：各协议的受试者级检验与随机化 p 值。
- ``subject_scores.csv``：每个被试在各协议下的召回。
- ``randomization.csv``：每次置换的任务轴、警觉轴、差值与各协议准确率。
- ``degenerate_summary.csv``、``summary.json``。

判据
----
轴间差必须同时通过受试者级检验与随机化检验。"接近机会"写成"与机会不可区分，
95% CI 上界 X%"，并给出退化预测器比例。

运行::

    python scripts/audit/t1_stats.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --permutations 2000 --n-jobs 8 \
        --out outputs/probe_audit/stats"""

from __future__ import annotations

import os

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, save_outputs  # noqa: E402

from audit.cache import CacheEntry, discover, load_fold, window_table  # noqa: E402
from audit.controls import shuffle_identity  # noqa: E402
from audit.pipeline import run_pooled, training_side, with_run_info  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import POOLED_PROTOCOLS, recording_table_from_windows  # noqa: E402
from audit.stats import (  # noqa: E402
    chance_test,
    degenerate_summary,
    hodges_lehmann,
    holm,
    min_detectable_effect,
    paired_axis_test,
    per_subject_scores,
    wilcoxon_signed_rank,
)

PROTOCOL_NAMES: tuple[str, ...] = tuple(protocol.name for protocol in POOLED_PROTOCOLS)
TASK_PROTOCOLS: tuple[str, ...] = ("easy_to_hard", "hard_to_easy")
STATE_PROTOCOLS: tuple[str, ...] = ("alert_to_sleepy", "sleepy_to_alert")


def _accuracies(results: list[dict]) -> np.ndarray:
    by_name = {result["protocol"]: float(result["accuracy"]) for result in results}
    missing = [name for name in PROTOCOL_NAMES if name not in by_name]
    if missing:
        raise RuntimeError(f"protocols missing from probe results: {missing}")
    return np.asarray([by_name[name] for name in PROTOCOL_NAMES], dtype=np.float64)


def _fold_worker(task: tuple) -> dict:
    """一个折的观测结果 + 置换零分布。"""
    path, seed, fold_id, feature, model_tag, n_permutations, perm_seed = task
    entry = CacheEntry(seed=int(seed), fold=str(fold_id), path=Path(path), model_tag=model_tag)
    fold = load_fold(entry, features=(feature,))
    windows = training_side(fold, window_table(fold, feature))
    recording_df = recording_table_from_windows(windows)
    spec = ProbeSpec()
    observed = run_pooled(recording_df, spec, seed=int(seed))
    observed_acc = _accuracies(observed)

    rng = np.random.default_rng(
        [int(perm_seed), int(seed), int(fold_id) if str(fold_id).isdigit() else 0]
    )
    null = np.empty((int(n_permutations), len(PROTOCOL_NAMES)), dtype=np.float64)
    for index in range(int(n_permutations)):
        shuffled = shuffle_identity(recording_df, rng)
        null[index] = _accuracies(run_pooled(shuffled, spec, seed=int(seed)))
    return {
        "seed": int(seed),
        "fold": str(fold_id),
        "model_tag": model_tag,
        "observed": observed_acc,
        "null": null,
        "results": [with_run_info(result, entry) for result in observed],
    }


def _axis_means(accuracies: np.ndarray) -> tuple[float, float]:
    task = float(np.mean([accuracies[PROTOCOL_NAMES.index(p)] for p in TASK_PROTOCOLS]))
    state = float(np.mean([accuracies[PROTOCOL_NAMES.index(p)] for p in STATE_PROTOCOLS]))
    return task, state


def main() -> None:
    parser = base_parser("Subject-level inference and randomization tests")
    parser.add_argument("--permutations", type=int, default=2000)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument("--perm-seed", type=int, default=20261214)
    parser.add_argument("--out", default="outputs/probe_audit/stats")
    args = parser.parse_args()

    entries = discover(args.cache, seeds=args.seeds, folds=args.folds, model_tag=args.model_tag)
    tasks = [
        (
            str(entry.path), entry.seed, entry.fold, args.feature, entry.model_tag,
            args.permutations, args.perm_seed,
        )
        for entry in entries
    ]
    if args.n_jobs > 1:
        with ProcessPoolExecutor(max_workers=args.n_jobs) as pool:
            outputs = list(pool.map(_fold_worker, tasks))
    else:
        outputs = [_fold_worker(task) for task in tasks]

    results: list[dict] = []
    observed_rows: list[np.ndarray] = []
    null_stack: list[np.ndarray] = []
    for output in outputs:
        results.extend(output["results"])
        observed_rows.append(output["observed"])
        null_stack.append(output["null"])
    observed = np.stack(observed_rows, axis=0)  # [n_folds, n_protocols]
    null = np.stack(null_stack, axis=0)  # [n_folds, B, n_protocols]

    # ── 随机化检验 ──
    observed_mean = observed.mean(axis=0)
    null_mean = null.mean(axis=0)  # [B, n_protocols]
    task_obs, state_obs = _axis_means(observed_mean)
    gap_obs = task_obs - state_obs
    task_null = np.mean(
        [null_mean[:, PROTOCOL_NAMES.index(p)] for p in TASK_PROTOCOLS], axis=0
    )
    state_null = np.mean(
        [null_mean[:, PROTOCOL_NAMES.index(p)] for p in STATE_PROTOCOLS], axis=0
    )
    gap_null = task_null - state_null
    n_permutations = null.shape[1]
    p_axis = float((1 + np.sum(np.abs(gap_null) >= abs(gap_obs))) / (1 + n_permutations))
    p_protocols = np.asarray(
        [
            (1 + np.sum(null_mean[:, index] >= observed_mean[index])) / (1 + n_permutations)
            for index in range(len(PROTOCOL_NAMES))
        ]
    )
    p_protocols_holm = holm(p_protocols)

    # ── 受试者级检验 ──
    subject_scores = per_subject_scores(results)
    axis_test = paired_axis_test(subject_scores, axis_a="task", axis_b="state")
    protocol_tests: list[dict] = []
    for protocol in PROTOCOL_NAMES:
        sub = subject_scores[subject_scores["protocol"] == protocol]
        per_subject = sub.groupby("subject_id")["recall"].mean()
        chance = float(np.mean([r["chance"] for r in results if r["protocol"] == protocol]))
        differences = per_subject.to_numpy() - chance
        wil = wilcoxon_signed_rank(differences, alternative="greater")
        hl = hodges_lehmann(differences)
        protocol_tests.append(
            {
                "protocol": protocol,
                "axis": "task" if protocol in TASK_PROTOCOLS else "state",
                "n_subjects": int(len(per_subject)),
                "mean_recall": float(per_subject.mean()),
                "chance": chance,
                "chance_ratio": float(per_subject.mean() / chance),
                "wilcoxon_p_greater": wil["p_value"],
                "wilcoxon_method": wil["method"],
                "hl_estimate": hl["estimate"],
                "hl_ci_low": hl["ci_low"],
                "hl_ci_high": hl["ci_high"],
                "randomization_p": float(p_protocols[PROTOCOL_NAMES.index(protocol)]),
                "randomization_p_holm": float(p_protocols_holm[PROTOCOL_NAMES.index(protocol)]),
                "n_subjects_above_chance": int(np.sum(differences > 0)),
                "mde": min_detectable_effect(differences),
            }
        )
    protocol_frame = pd.DataFrame(protocol_tests)

    # ── 合并预测的精确二项检验（仅作参考：折之间不独立）──
    pooled_chance: list[dict] = []
    for protocol in PROTOCOL_NAMES:
        frames = [
            result["predictions"]
            for result in results
            if result["protocol"] == protocol
        ]
        if not frames:
            continue
        merged = pd.concat(frames, ignore_index=True)
        n_classes = int(
            next(r["n_classes"] for r in results if r["protocol"] == protocol)
        )
        test = chance_test(int(merged["correct"].sum()), len(merged), n_classes)
        pooled_chance.append({"protocol": protocol, **test})

    degenerate = degenerate_summary(results, keys=("protocol", "axis", "probe"))

    randomization = pd.DataFrame(
        {
            "permutation": np.arange(n_permutations),
            "task_axis": task_null,
            "state_axis": state_null,
            "gap": gap_null,
            **{f"null_{name}": null_mean[:, index] for index, name in enumerate(PROTOCOL_NAMES)},
        }
    )

    stats = {
        "n_folds": int(observed.shape[0]),
        "n_permutations": int(n_permutations),
        "protocols": list(PROTOCOL_NAMES),
        "observed_mean_accuracy": {
            name: float(observed_mean[index]) for index, name in enumerate(PROTOCOL_NAMES)
        },
        "null_mean_accuracy": {
            name: float(null_mean[:, index].mean()) for index, name in enumerate(PROTOCOL_NAMES)
        },
        "axis": {
            "task_mean": task_obs,
            "state_mean": state_obs,
            "gap": gap_obs,
            "null_gap_mean": float(gap_null.mean()),
            "null_gap_sd": float(gap_null.std(ddof=1)),
            "randomization_p_two_sided": p_axis,
        },
        "subject_level_axis_test": axis_test,
        "protocol_tests": protocol_tests,
        "pooled_chance_tests_reference_only": pooled_chance,
    }

    tables = {
        "protocol_tests": protocol_frame,
        "degenerate_summary": degenerate,
        "subject_scores": subject_scores,
        "randomization": randomization,
    }
    save_outputs(
        args.out, results, tables=tables, title="T1.6 Subject-level inference",
        notes=[
            "配对单元是被试（n=20）：每个被试在两条轴上的平均召回之差。",
            "随机化检验：每个单元内置换身份标签后重拟合探针；p = (1 + #{|null| ≥ |obs|}) / (1 + B)。",
            "pooled_chance_tests_reference_only 把全部折-种子的预测合并做二项检验，折之间不独立，仅作参考。",
        ],
        extra_json=stats,
    )

    print(protocol_frame.to_string(index=False))
    print()
    print(
        f"axis gap (task - state) = {gap_obs:.4f}; "
        f"subject-level Wilcoxon p = {axis_test['p_value']:.3e}, "
        f"rank-biserial = {axis_test['rank_biserial']:.3f}, "
        f"HL = {axis_test['hl_estimate']:.4f} "
        f"[{axis_test['hl_ci_low']:.4f}, {axis_test['hl_ci_high']:.4f}], "
        f"randomization p = {p_axis:.4f}"
    )


if __name__ == "__main__":
    main()
