"""T3.2 聚合分布指标（MMD）与身份探针的背离演示。

作用
----
用合成数据展示：MMD 度量的是两组的整体分布差异，身份探针度量的是跨条件
识别同一个人的能力；两者测的不是同一件事，可能同时通过、也可能给出相反
的信号。

- ``shape_identity``：身份差异在均值（形状）上 → 身份探针高，MMD 低；
- ``scale_identity``：身份差异在尺度（个体方差）上 → 线性身份探针接近机会，
  MMD 低；
- ``scale_confound``：状态改变整体尺度（条件方差差异）→ MMD 高，身份探针接近机会。

输出（``--out``，默认 ``outputs/synth_audit/mmd_vs_probe``）
------------------------------------------------------------
- ``mmd_vs_probe.csv``：每个模式一行（mmd2、身份探针准确率、机会水平）。
- ``summary.json``、``report.md``。

运行::

    python scripts/audit/t3_mmd_vs_probe.py --out outputs/synth_audit/mmd_vs_probe
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

from audit.probes import ProbeSpec, fit_predict  # noqa: E402
from audit.stats import chance_test  # noqa: E402


def rbf_mmd2_unbiased(x: np.ndarray, y: np.ndarray, gamma: float | None = None) -> float:
    """无偏 MMD² 估计（RBF 核，带宽用合并样本的距离中位数）。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if gamma is None:
        combined = np.vstack([x, y])
        diffs = combined[:, None, :] - combined[None, :, :]
        sq = np.square(diffs).sum(axis=-1)
        upper = np.triu_indices(len(combined), k=1)
        distances = np.sqrt(np.maximum(sq[upper], 0.0))
        median = float(np.median(distances)) if len(distances) else 1.0
        if not np.isfinite(median) or median <= 0:
            median = 1.0
        gamma = 1.0 / (2.0 * median * median)
    n = len(x)
    m = len(y)
    if n < 2 or m < 2:
        raise ValueError("need at least 2 samples per group")
    xx = np.exp(-gamma * np.square(x[:, None, :] - x[None, :, :]).sum(axis=-1))
    yy = np.exp(-gamma * np.square(y[:, None, :] - y[None, :, :]).sum(axis=-1))
    xy = np.exp(-gamma * np.square(x[:, None, :] - y[None, :, :]).sum(axis=-1))
    xx_sum = (xx.sum() - np.trace(xx)) / (n * (n - 1))
    yy_sum = (yy.sum() - np.trace(yy)) / (m * (m - 1))
    return float(xx_sum + yy_sum - 2.0 * xy.mean())


def generate_mode(mode: str, *, n_subjects: int = 20, dim: int = 8, seed: int = 0):
    """生成一个模式的 (alert 特征, sleepy 特征, 被试标签)。"""
    rng = np.random.default_rng(seed)
    if mode == "shape_identity":
        means = rng.normal(0.0, 1.0, size=(n_subjects, dim))
        scales = np.ones(n_subjects)
        alert = means + rng.normal(0.0, 0.1, size=(n_subjects, dim))
        sleepy = means + rng.normal(0.0, 0.1, size=(n_subjects, dim))
    elif mode == "scale_identity":
        means = np.zeros((n_subjects, dim))
        scales = np.linspace(0.5, 2.0, n_subjects)
        alert = rng.normal(0.0, 1.0, size=(n_subjects, dim)) * scales[:, None]
        sleepy = rng.normal(0.0, 1.0, size=(n_subjects, dim)) * scales[:, None]
    elif mode == "scale_confound":
        means = np.zeros((n_subjects, dim))
        scales = np.ones(n_subjects)
        alert = rng.normal(0.0, 1.0, size=(n_subjects, dim))
        sleepy = rng.normal(0.0, 2.0, size=(n_subjects, dim))
    else:
        raise ValueError(f"unknown mode: {mode}")
    labels = np.asarray([f"s{index:02d}" for index in range(n_subjects)])
    del means, scales
    return alert, sleepy, labels


def main() -> None:
    parser = argparse.ArgumentParser(description="MMD vs identity probe divergence demo")
    parser.add_argument("--dim", type=int, default=8)
    parser.add_argument("--subjects", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/synth_audit/mmd_vs_probe")
    args = parser.parse_args()

    out = ensure_dir(args.out)
    rows: list[dict] = []
    for mode in ("shape_identity", "scale_identity", "scale_confound"):
        alert, sleepy, labels = generate_mode(
            mode, n_subjects=args.subjects, dim=args.dim, seed=args.seed,
        )
        mmd2 = rbf_mmd2_unbiased(alert, sleepy)
        prediction = fit_predict(
            alert, labels, sleepy, ProbeSpec(seed=args.seed), seed=args.seed
        )
        accuracy = float(np.mean(prediction["prediction"] == labels))
        test = chance_test(int(np.sum(prediction["prediction"] == labels)), len(labels), args.subjects)
        rows.append(
            {
                "mode": mode,
                "mmd2": mmd2,
                "identity_probe_accuracy": accuracy,
                "chance": 1.0 / args.subjects,
                "chance_ratio": accuracy / (1.0 / args.subjects),
                "p_vs_chance": test["p_value"],
            }
        )
        print(f"[{mode}] mmd2={mmd2:.4f} probe_acc={accuracy:.4f}")

    frame = pd.DataFrame(rows)
    write_csv(out / "mmd_vs_probe.csv", frame)
    write_json(
        out / "summary.json",
        {
            "dim": args.dim,
            "subjects": args.subjects,
            "seed": args.seed,
            "rows": rows,
        },
    )
    lines = [
        "# T3.2 MMD 与身份探针",
        "",
        markdown_table(frame),
        "",
        "MMD 度量两组整体分布差异；身份探针度量跨条件识别同一被试的能力。",
        "shape_identity：身份差异在均值上，探针高而 MMD 低；"
        "scale_identity：身份差异在个体尺度上，线性探针接近机会；"
        "scale_confound：状态改变整体尺度，MMD 高而探针接近机会。",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
