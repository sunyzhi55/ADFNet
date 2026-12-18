"""T4.3 按轴缓解（仅当 T4.2 的“泄漏与迁移有关”成立时采用）。

作用
----
尝试在特征层去除身份子空间，并检查代价：

- ``subspace_projection``：用训练侧被试的身份标签估计身份子空间（被试质心的
  前 k 个主方向），把所有录像特征投影到其正交补，再重跑身份探针；
- ``center``：条件均值中心化（T1.2 中的对齐变换）。

同时检查状态可解码性：在一个简单的留一被试状态探针上比较投影前后的准确率。
若任务轴身份准确率下降 ≥ 50% 而状态准确率不降，则该缓解可用；否则如实报告。

输入
----
- ``--cache``、``--seeds``、``--folds``、``--feature``。
- ``--method``：``subspace_projection`` / ``center`` / 两者都给。
- ``--k``：身份子空间维数（默认 5）。
- ``--out``（默认 ``outputs/probe_audit/mitigation``）。

输出（``--out``）
----------------
- ``mitigation_runs.csv``：每折基线 / 缓解后的任务轴、警觉轴身份准确率与状态探针准确率。
- ``mitigation_summary.csv``：按方法的均值、标准差与降幅。
- ``summary.json``：判据是否满足。
- ``report.md``。

运行::

    python scripts/audit/t4_mitigation.py --cache outputs/probe_cache \
        --seeds 42 43 44 45 46 --method subspace_projection \
        --k 5 --out outputs/probe_audit/mitigation
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import base_parser, ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

from audit.alignment import identity_subspace  # noqa: E402
from audit.pipeline import (  # noqa: E402
    iter_fold_tables,
    recording_features,
    replace_features,
    run_aligned_protocol,
    run_pooled,
)
from audit.probes import ProbeSpec, fit_predict  # noqa: E402
from audit.protocols import POOLED_PROTOCOLS  # noqa: E402

TASK_PROTOCOLS = ("easy_to_hard", "hard_to_easy")
STATE_PROTOCOLS = ("alert_to_sleepy", "sleepy_to_alert")


def axis_values(results: list[dict]) -> dict[str, float]:
    by_name = {result["protocol"]: float(result["accuracy"]) for result in results}
    task = np.mean([by_name[name] for name in TASK_PROTOCOLS if name in by_name])
    state = np.mean([by_name[name] for name in STATE_PROTOCOLS if name in by_name])
    return {"task": float(task), "state": float(state)}


def state_probe_accuracy(recording_df: pd.DataFrame, seed: int = 0) -> float:
    """留一被试的状态探针（录像级逻辑回归）准确率。"""
    subjects = sorted(recording_df["subject_id"].astype(str).unique())
    correct: list[float] = []
    for heldout in subjects:
        train = recording_df[recording_df["subject_id"].astype(str) != heldout]
        test = recording_df[recording_df["subject_id"].astype(str) == heldout]
        if test.empty or train.empty:
            continue
        x_train = recording_features(train)
        y_train = train["label"].astype(int).astype(str).to_numpy()
        x_test = recording_features(test)
        y_test = test["label"].astype(int).astype(str).to_numpy()
        prediction = fit_predict(
            x_train, y_train, x_test, ProbeSpec(seed=seed), seed=seed
        )["prediction"]
        correct.append(float(np.mean(prediction == y_test)))
    return float(np.mean(correct)) if correct else float("nan")


def main() -> None:
    parser = base_parser("Axis-specific mitigation by identity-subspace projection")
    parser.add_argument("--method", nargs="+", default=["subspace_projection"],
                        choices=["subspace_projection", "center"])
    parser.add_argument("--k", type=int, default=5, help="identity subspace dimension")
    parser.add_argument("--out", default="outputs/probe_audit/mitigation")
    args = parser.parse_args()

    rows: list[dict] = []
    for entry, _fold, _windows, recording_df in iter_fold_tables(
        args.cache, seeds=args.seeds, folds=args.folds, feature=args.feature, model_tag=args.model_tag,
    ):
        baseline = axis_values(run_pooled(recording_df, ProbeSpec(), seed=entry.seed))
        baseline_state = state_probe_accuracy(recording_df, seed=entry.seed)
        features = recording_features(recording_df)
        subjects = recording_df["subject_id"].astype(str).to_numpy()
        n_subjects = len(set(subjects.tolist()))
        k = int(min(max(args.k, 1), max(n_subjects - 1, 1)))
        basis = identity_subspace(features, subjects, k=k)
        projected = features - (features @ basis) @ basis.T
        projected_df = replace_features(recording_df, projected.astype(np.float32))
        projected_state = state_probe_accuracy(projected_df, seed=entry.seed)

        for method in args.method:
            row = {
                "seed": int(entry.seed),
                "fold": entry.fold,
                "method": method,
                "k": k if method == "subspace_projection" else 0,
                "baseline_task": baseline["task"],
                "baseline_state": baseline["state"],
                "baseline_state_probe": baseline_state,
            }
            if method == "subspace_projection":
                mitigated = axis_values(run_pooled(projected_df, ProbeSpec(), seed=entry.seed))
                row.update(
                    {
                        "mitigated_task": mitigated["task"],
                        "mitigated_state": mitigated["state"],
                        "mitigated_state_probe": projected_state,
                    }
                )
            elif method == "center":
                results = [
                    run_aligned_protocol(
                        recording_df, protocol, ProbeSpec(), "center",
                        seed=entry.seed, lda_axis=protocol.axis,
                    )
                    for protocol in POOLED_PROTOCOLS
                ]
                mitigated = axis_values(results)
                row.update(
                    {
                        "mitigated_task": mitigated["task"],
                        "mitigated_state": mitigated["state"],
                        "mitigated_state_probe": float("nan"),
                    }
                )
            rows.append(row)
        del _windows, _fold

    if not rows:
        raise SystemExit("no mitigation results")

    frame = pd.DataFrame(rows)
    out = ensure_dir(args.out)
    write_csv(out / "mitigation_runs.csv", frame)

    summary_rows: list[dict] = []
    for method, group in frame.groupby("method", sort=True):
        row = {
            "method": method,
            "n_runs": int(len(group)),
            "k": int(group["k"].iloc[0]),
            "baseline_task": float(group["baseline_task"].mean()),
            "mitigated_task": float(group["mitigated_task"].mean()),
            "baseline_state": float(group["baseline_state"].mean()),
            "mitigated_state": float(group["mitigated_state"].mean()),
            "baseline_state_probe": float(group["baseline_state_probe"].mean()),
            "mitigated_state_probe": float(group["mitigated_state_probe"].mean())
            if group["mitigated_state_probe"].notna().any() else float("nan"),
        }
        row["task_reduction"] = (
            1.0 - row["mitigated_task"] / row["baseline_task"]
            if row["baseline_task"] > 0 else float("nan")
        )
        row["state_change"] = row["mitigated_state"] - row["baseline_state"]
        row["state_probe_change"] = row["mitigated_state_probe"] - row["baseline_state_probe"]
        row["meets_criterion"] = bool(
            row["task_reduction"] >= 0.5
            and row["state_change"] >= -0.02
            and (
                not np.isfinite(row["state_probe_change"])
                or row["state_probe_change"] >= -0.02
            )
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    write_csv(out / "mitigation_summary.csv", summary)
    write_json(
        out / "summary.json",
        {"rows": summary.to_dict(orient="records")},
    )
    lines = [
        "# T4.3 Mitigation by identity-subspace projection",
        "",
        markdown_table(summary),
        "",
        "判据：任务轴身份准确率降幅 ≥ 50%，且状态探针准确率变化不低于 -0.02。",
        "子空间由训练侧被试的身份标签估计（被试质心前 k 个主方向）；该缓解使用训练侧身份标签。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
