"""T3 合成验证：注入已知身份残留，检查协议能否恢复并区分机制。

输入
----
- ``--match-cache``：真实缓存（可选），用于取两条轴的实际位移比 R；
  不给时用默认值（state 2.66、task 0.77）。
- ``--alphas``：注入的轴特异身份强度（两条轴同时注入）。
- ``--shift-modes``：``matched``（真实 R）、``equal``（两轴相同）、
  ``reversed``（互换）。
- ``--counterexamples``：``masking``（大位移遮蔽身份）、``capacity``
  （录像级线性探针样本/维度不足，窗口级可检出）。
- ``--repeats``：每个设置重复的随机种子数。

输出（``--out``，默认 ``outputs/synth_audit``）
---------------------------------------------
- ``recovery_curves.csv``：每个 (位移模式, alpha, 重复, 轴, 对齐) 的准确率与二项 p。
- ``recovery_summary.csv``：按 (位移模式, alpha, 轴, 对齐) 汇总的均值与标准差。
- ``detection_limits.csv``：每个 (位移模式, 轴, 对齐) 的最小可检出 alpha 与 alpha=0 假阳性率。
- ``counterexamples.csv`` / ``counterexample_verdicts.csv``：两个反例的结果与判定。
- ``shift_null_summary.csv``：等身份注入下，朴素探针与对齐后探针的轴间差。
- ``summary.json`` / ``report.md``。

判据（汇总在 ``report.md``）
----------------------------
- 协议有效性：注入强度越大准确率越高；alpha=0 的假阳性率接近 0.05；
- 位移遮蔽：朴素探针警觉轴≈机会，中心化 / CORAL 后恢复；
- 能力不足：录像级线性≈机会而窗口级线性明显高于机会。

运行::

    python scripts/audit/t3_synthetic.py --match-cache outputs/probe_cache \
        --alphas 0 0.5 1 2 --shift-modes matched equal reversed \
        --counterexamples masking capacity --repeats 3 \
        --out outputs/synth_audit
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

from audit.alignment import shift_budget  # noqa: E402
from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.pipeline import training_side  # noqa: E402
from audit.protocols import recording_table_from_windows  # noqa: E402  (used by real_shift_ratios)
from audit.stats import binomial_tail  # noqa: E402
from audit.synthetic import (  # noqa: E402
    SyntheticSpec,
    detection_threshold,
    evaluate_axis,
    evaluate_axis_window,
    generate,
)

N_SUBJECTS = 20
N_TEST_PER_AXIS = 76  # 每条轴两个混合协议，每个协议 38 条测试录像


def real_shift_ratios(cache: str | None, max_folds: int = 5) -> tuple[float, float]:
    """从真实缓存取两条轴的位移比均值；读不到时返回默认值。"""
    default = (2.66, 0.77)
    if not cache or not Path(cache).exists():
        return default
    try:
        entries = discover(cache)[:max_folds]
    except FileNotFoundError:
        return default
    values: dict[str, list[float]] = {"state": [], "task": []}
    for entry in entries:
        fold = load_fold(entry, features=("fusion",))
        windows = training_side(fold, window_table(fold, "fusion"))
        table = recording_table_from_windows(windows)
        for axis in ("state", "task"):
            values[axis].append(float(shift_budget(table, axis)["shift_ratio"]))
    if not values["state"] or not values["task"]:
        return default
    return (
        float(np.nanmean(values["state"])),
        float(np.nanmean(values["task"])),
    )


def p_from_accuracy(accuracy: float) -> float:
    chance = 1.0 / N_SUBJECTS
    correct = int(round(float(accuracy) * N_TEST_PER_AXIS))
    return float(binomial_tail(correct, N_TEST_PER_AXIS, chance, "greater"))


def run_recovery(args, ratios: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回 (逐次结果, 汇总, 检出限)。"""
    rows: list[dict] = []
    for mode in args.shift_modes:
        if mode == "matched":
            state_ratio, task_ratio = ratios["matched"]
        elif mode == "equal":
            mean_ratio = 0.5 * (ratios["matched"][0] + ratios["matched"][1])
            state_ratio = task_ratio = mean_ratio
        elif mode == "reversed":
            state_ratio, task_ratio = ratios["matched"][1], ratios["matched"][0]
        else:
            raise SystemExit(f"unknown shift mode: {mode}")
        for alpha in args.alphas:
            for repeat in range(args.repeats):
                spec = SyntheticSpec(
                    n_subjects=N_SUBJECTS,
                    dim=args.dim,
                    n_windows=args.n_windows,
                    shared_identity=0.0,
                    task_axis_identity=float(alpha),
                    state_axis_identity=float(alpha),
                    state_shift_ratio=float(state_ratio),
                    task_shift_ratio=float(task_ratio),
                    noise=1.0,
                    seed=10_000 + 100 * repeat + int(round(float(alpha) * 10)),
                )
                _windows, recording, meta = generate(spec)
                for alignment in ("none", "center", "coral"):
                    accuracy = evaluate_axis(recording, alignment=alignment, seed=0)
                    for axis in ("task", "state"):
                        value = float(accuracy[axis])
                        rows.append(
                            {
                                "experiment": "recovery",
                                "shift_mode": mode,
                                "alpha": float(alpha),
                                "repeat": repeat,
                                "axis": axis,
                                "alignment": alignment,
                                "accuracy": value,
                                "chance": 1.0 / N_SUBJECTS,
                                "p_value": p_from_accuracy(value),
                            }
                        )
                del _windows, meta
    frame = pd.DataFrame(rows)
    threshold = detection_threshold(N_TEST_PER_AXIS, N_SUBJECTS, 0.05)
    summary = (
        frame.groupby(["shift_mode", "alpha", "axis", "alignment"], sort=True)["accuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_accuracy", "std": "std_accuracy", "count": "n_runs"})
    )

    limits: list[dict] = []
    for (mode, axis, alignment), group in frame.groupby(["shift_mode", "axis", "alignment"], sort=True):
        summary_group = summary[
            (summary["shift_mode"] == mode)
            & (summary["axis"] == axis)
            & (summary["alignment"] == alignment)
        ]
        detected = summary_group[
            (summary_group["alpha"] > 0) & (summary_group["mean_accuracy"] > threshold)
        ]
        limit = float(detected["alpha"].min()) if not detected.empty else float("nan")
        zero = summary_group[summary_group["alpha"] == 0]
        fpr = float((zero["mean_accuracy"] > threshold).mean()) if not zero.empty else float("nan")
        limits.append(
            {
                "shift_mode": mode,
                "axis": axis,
                "alignment": alignment,
                "threshold_accuracy": threshold,
                "min_detectable_alpha": limit,
                "false_positive_rate_alpha0": fpr,
            }
        )
    limits_frame = pd.DataFrame(limits)
    return frame, summary, limits_frame


def run_shift_null(args, ratios: dict[str, float]) -> pd.DataFrame:
    """等身份注入下，朴素探针能制造多大的轴间差，对齐后是否消失。"""
    rows: list[dict] = []
    for repeat in range(args.repeats):
        spec = SyntheticSpec(
            n_subjects=N_SUBJECTS,
            dim=args.dim,
            n_windows=args.n_windows,
            shared_identity=0.0,
            task_axis_identity=1.0,
            state_axis_identity=1.0,
            state_shift_ratio=float(ratios["matched"][0]),
            task_shift_ratio=float(ratios["matched"][1]),
            noise=1.0,
            seed=20_000 + repeat,
        )
        _windows, recording, _meta = generate(spec)
        del _windows, _meta
        for alignment in ("none", "center", "coral"):
            accuracy = evaluate_axis(recording, alignment=alignment, seed=0)
            rows.append(
                {
                    "repeat": repeat,
                    "alignment": alignment,
                    "task_accuracy": float(accuracy["task"]),
                    "state_accuracy": float(accuracy["state"]),
                    "gap": float(accuracy["task"] - accuracy["state"]),
                }
            )
    return pd.DataFrame(rows)


def run_masking(args, ratios: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    verdicts: list[dict] = []
    for repeat in range(args.repeats):
        spec = SyntheticSpec(
            n_subjects=N_SUBJECTS,
            dim=args.dim,
            n_windows=args.n_windows,
            shared_identity=1.0,
            task_axis_identity=0.0,
            state_axis_identity=0.0,
            state_shift_ratio=float(max(ratios["matched"][0], 2.0)),
            task_shift_ratio=float(min(ratios["matched"][1], 1.0)),
            noise=1.0,
            seed=30_000 + repeat,
        )
        _windows, recording, meta = generate(spec)
        del _windows
        accuracy = {
            alignment: evaluate_axis(recording, alignment=alignment, seed=0)
            for alignment in ("none", "center", "coral")
        }
        for alignment, values in accuracy.items():
            for axis in ("task", "state"):
                rows.append(
                    {
                        "experiment": "counterexample_masking",
                        "repeat": repeat,
                        "alignment": alignment,
                        "axis": axis,
                        "accuracy": float(values[axis]),
                        "chance": 1.0 / N_SUBJECTS,
                    }
                )
        threshold = detection_threshold(N_TEST_PER_AXIS, N_SUBJECTS, 0.05)
        naive_state = float(accuracy["none"]["state"])
        centered_state = float(accuracy["center"]["state"])
        coral_state = float(accuracy["coral"]["state"])
        naive_task = float(accuracy["none"]["task"])
        masked = (
            naive_state <= threshold
            and max(centered_state, coral_state) > threshold
            and naive_task > threshold
        )
        verdicts.append(
            {
                "experiment": "counterexample_masking",
                "repeat": repeat,
                "threshold_accuracy": threshold,
                "naive_state": naive_state,
                "center_state": centered_state,
                "coral_state": coral_state,
                "naive_task": naive_task,
                "verdict": "masking" if masked else "not_masking",
                "identity_spread": meta["identity_spread"],
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(verdicts)


def run_capacity(args, ratios: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    verdicts: list[dict] = []
    other_dim = max(int(args.dim) * 4, 64)
    for repeat in range(args.repeats):
        spec = SyntheticSpec(
            n_subjects=N_SUBJECTS,
            dim=other_dim,
            n_windows=args.n_windows,
            shared_identity=0.5,
            task_axis_identity=0.0,
            state_axis_identity=0.0,
            state_shift_ratio=float(ratios["matched"][0]),
            task_shift_ratio=float(ratios["matched"][1]),
            noise=1.0,
            seed=40_000 + repeat,
        )
        windows, recording, _meta = generate(spec)
        del _meta
        recording_accuracy = evaluate_axis(recording, alignment="none", seed=0)
        window_accuracy = evaluate_axis_window(recording, windows, seed=0)
        for probe, values in (("recording_linear", recording_accuracy), ("window_linear", window_accuracy)):
            for axis in ("task", "state"):
                rows.append(
                    {
                        "experiment": "counterexample_capacity",
                        "repeat": repeat,
                        "probe": probe,
                        "axis": axis,
                        "accuracy": float(values[axis]),
                        "chance": 1.0 / N_SUBJECTS,
                    }
                )
        threshold = detection_threshold(N_TEST_PER_AXIS, N_SUBJECTS, 0.05)
        limited = (
            max(recording_accuracy["task"], recording_accuracy["state"]) <= threshold
            and max(window_accuracy["task"], window_accuracy["state"]) > threshold
        )
        verdicts.append(
            {
                "experiment": "counterexample_capacity",
                "repeat": repeat,
                "threshold_accuracy": threshold,
                "recording_task": float(recording_accuracy["task"]),
                "recording_state": float(recording_accuracy["state"]),
                "window_task": float(window_accuracy["task"]),
                "window_state": float(window_accuracy["state"]),
                "dim": other_dim,
                "verdict": "capacity_limited" if limited else "not_capacity_limited",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(verdicts)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Synthetic validation of the audit protocol")
    parser.add_argument("--match-cache", default="outputs/probe_cache")
    parser.add_argument("--alphas", nargs="+", type=float, default=[0.0, 0.5, 1.0, 2.0])
    parser.add_argument("--shift-modes", nargs="+", default=["matched", "equal", "reversed"],
                        choices=["matched", "equal", "reversed"])
    parser.add_argument("--counterexamples", nargs="+", default=["masking", "capacity"],
                        choices=["masking", "capacity"])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--n-windows", type=int, default=69)
    parser.add_argument("--out", default="outputs/synth_audit")
    args = parser.parse_args()

    out = ensure_dir(args.out)
    state_ratio, task_ratio = real_shift_ratios(args.match_cache)
    ratios = {"matched": (state_ratio, task_ratio)}
    print(f"[shift ratios] state={state_ratio:.3f} task={task_ratio:.3f}")

    recovery_runs, summary, limits = run_recovery(args, ratios)
    write_csv(out / "recovery_curves.csv", recovery_runs)
    write_csv(out / "recovery_summary.csv", summary)
    write_csv(out / "detection_limits.csv", limits)
    threshold = detection_threshold(N_TEST_PER_AXIS, N_SUBJECTS, 0.05)
    shift_null = run_shift_null(args, ratios)
    write_csv(out / "shift_null_runs.csv", shift_null)
    shift_null_summary = (
        shift_null.groupby("alignment", sort=True)[["task_accuracy", "state_accuracy", "gap"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    shift_null_summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in shift_null_summary.columns
    ]
    write_csv(out / "shift_null_summary.csv", shift_null_summary)

    counter_frames: list[pd.DataFrame] = []
    verdict_frames: list[pd.DataFrame] = []
    if "masking" in args.counterexamples:
        masking_rows, masking_verdicts = run_masking(args, ratios)
        counter_frames.append(masking_rows)
        verdict_frames.append(masking_verdicts)
    if "capacity" in args.counterexamples:
        capacity_rows, capacity_verdicts = run_capacity(args, ratios)
        counter_frames.append(capacity_rows)
        verdict_frames.append(capacity_verdicts)
    if counter_frames:
        write_csv(out / "counterexamples.csv", pd.concat(counter_frames, ignore_index=True))
    if verdict_frames:
        write_csv(out / "counterexample_verdicts.csv", pd.concat(verdict_frames, ignore_index=True))

    payload = {
        "match_cache": args.match_cache,
        "shift_ratios": {"state": state_ratio, "task": task_ratio},
        "alphas": [float(a) for a in args.alphas],
        "shift_modes": list(args.shift_modes),
        "counterexamples": list(args.counterexamples),
        "repeats": int(args.repeats),
        "detection_threshold_accuracy": threshold,
        "detection_limits": limits.to_dict(orient="records"),
    }
    write_json(out / "summary.json", payload)

    lines = [
        "# T3 合成验证",
        "",
        f"- 真实位移比（取自 {args.match_cache}）：state={state_ratio:.3f}，task={task_ratio:.3f}",
        f"- 检出阈值（准确率，二项检验 alpha=0.05）：{threshold:.4f}",
        "",
        "## 检出限（最小可检出 alpha，alpha=0 假阳性率）",
        "",
        markdown_table(limits),
        "",
        "## 等身份注入下的轴间差（位移匹配零假设）",
        "",
        markdown_table(shift_null_summary),
        "",
        "## 反例判定",
        "",
    ]
    if verdict_frames:
        lines.append(markdown_table(pd.concat(verdict_frames, ignore_index=True)))
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] synthetic validation -> {out}")


if __name__ == "__main__":
    main()
