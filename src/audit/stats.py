"""统计口径（纯 numpy / pandas）。

- 受试者级配对检验：精确 Wilcoxon 符号秩（n ≤ 25 且无并列时用精确分布，
  否则用带并列校正的正态近似）、rank-biserial、Hodges–Lehmann 估计与 CI；
- 对机会水平的精确二项检验与 Wilson 区间；
- Holm 多重比较校正；
- 退化预测器比例、逐被试召回、最小可检出效应、bootstrap 区间。

不依赖 scipy，便于在任何只装了 numpy / pandas 的环境里复核。
"""

from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
import pandas as pd

Z_95: float = 1.959963984540054
Z_80: float = 0.8416212335729143


# ── 基础分布 ──────────────────────────────────────────────────────────


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(float(z) / math.sqrt(2.0)))


def normal_sf(z: float) -> float:
    return 1.0 - normal_cdf(z)


def _logsumexp(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return -math.inf
    peak = float(arr.max())
    return peak + float(np.log(np.sum(np.exp(arr - peak))))


def binomial_tail(k: int, n: int, p: float, alternative: str = "greater") -> float:
    """二项分布尾概率。``greater``: P(X ≥ k)；``less``: P(X ≤ k)。"""
    if n < 0 or not 0.0 <= p <= 1.0:
        raise ValueError("invalid binomial parameters")
    if alternative == "greater":
        support = range(max(int(k), 0), n + 1)
    elif alternative == "less":
        support = range(0, min(int(k), n) + 1)
    else:
        raise ValueError("alternative must be 'greater' or 'less'")
    if p == 0.0:
        return 1.0 if (alternative == "less" or k <= 0) else 0.0
    if p == 1.0:
        return 1.0 if (alternative == "greater" or k >= n) else 0.0
    logs = [
        math.lgamma(n + 1)
        - math.lgamma(i + 1)
        - math.lgamma(n - i + 1)
        + i * math.log(p)
        + (n - i) * math.log1p(-p)
        for i in support
    ]
    if not logs:
        return 0.0
    return float(min(1.0, max(0.0, math.exp(_logsumexp(logs)))))


def wilson_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """比例的 Wilson 置信区间。"""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = Z_95 if abs(alpha - 0.05) < 1e-12 else _z_for(alpha)
    phat = k / n
    denom = 1.0 + z * z / n
    center = (phat + z * z / (2 * n)) / denom
    half = z * math.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _z_for(alpha: float) -> float:
    """双侧 alpha 对应的正态分位数（Beasley–Springer–Moro 的简化二分）。"""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    lo, hi = 0.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 2.0 * normal_sf(mid) > alpha:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def chance_test(n_correct: int, n_test: int, n_classes: int, alpha: float = 0.05) -> dict:
    """录像级准确率对机会水平的精确二项检验（单侧：高于机会）。"""
    if n_classes < 2:
        raise ValueError("n_classes must be >= 2")
    chance = 1.0 / n_classes
    low, high = wilson_ci(int(n_correct), int(n_test), alpha)
    return {
        "n_correct": int(n_correct),
        "n_test": int(n_test),
        "n_classes": int(n_classes),
        "chance": chance,
        "accuracy": float(n_correct / n_test) if n_test else float("nan"),
        "p_value": binomial_tail(int(n_correct), int(n_test), chance, "greater"),
        "ci_low": low,
        "ci_high": high,
    }


# ── Wilcoxon 符号秩 ───────────────────────────────────────────────────


def _round_significant(values: np.ndarray, digits: int = 12) -> np.ndarray:
    """按有效数字取整，消除 1 ulp 量级的浮点噪声对并列判定的影响。

    录像级准确率是 k/n 的浮点近似，两个"数学上相等"的差值可能差 1 ulp；
    不处理的话精确检验会把它们当成不同秩，从而给出偏小的 p 值。
    """
    arr = np.asarray(values, dtype=np.float64)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return arr
    scale = float(np.max(np.abs(finite)))
    if scale == 0.0:
        return arr
    decimals = int(digits - 1 - math.floor(math.log10(scale)))
    return np.round(arr, decimals)


def _rank_average(values: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """平均秩（并列取平均），并返回并列组大小。"""
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    tie_sizes: list[int] = []
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        tie_sizes.append(j - i + 1)
        i = j + 1
    return ranks, tie_sizes


def _signed_rank_distribution(n: int) -> np.ndarray:
    """无并列时 W+ 的精确分布：``dp[s]`` = 秩和为 s 的子集数。"""
    total = n * (n + 1) // 2
    dp = np.zeros(total + 1, dtype=np.float64)
    dp[0] = 1.0
    for rank in range(1, n + 1):
        dp[rank:] += dp[:-rank].copy()
    return dp


def wilcoxon_signed_rank(
    differences: Sequence[float],
    alternative: str = "two-sided",
    *,
    exact_limit: int = 25,
) -> dict:
    """配对差值的 Wilcoxon 符号秩检验。

    零差值被剔除（返回 ``n_zero``）；存在并列或 n 超过 ``exact_limit``
    时退化为带并列校正的正态近似。
    """
    if alternative not in ("two-sided", "greater", "less"):
        raise ValueError("alternative must be 'two-sided', 'greater' or 'less'")
    diffs = np.asarray(differences, dtype=np.float64).reshape(-1)
    diffs = diffs[np.isfinite(diffs)]
    diffs = _round_significant(diffs)
    nonzero = diffs[diffs != 0.0]
    n_zero = int(len(diffs) - len(nonzero))
    n = int(len(nonzero))
    if n == 0:
        return {
            "n": 0,
            "n_zero": n_zero,
            "statistic": 0.0,
            "p_value": 1.0,
            "method": "degenerate",
            "w_plus": 0.0,
            "w_minus": 0.0,
        }

    ranks, tie_sizes = _rank_average(np.abs(nonzero))
    w_plus = float(ranks[nonzero > 0].sum())
    w_minus = float(ranks[nonzero < 0].sum())
    total = w_plus + w_minus
    has_ties = any(size > 1 for size in tie_sizes)

    if n <= exact_limit and not has_ties:
        dp = _signed_rank_distribution(n)
        cdf = np.cumsum(dp) / dp.sum()

        def prob_le(w: float) -> float:
            return float(cdf[int(math.floor(w))])

        def prob_gt(w: float) -> float:
            return float(1.0 - cdf[int(math.floor(w))])

        if alternative == "greater":
            p_value = prob_gt(w_plus - 1.0)
        elif alternative == "less":
            p_value = prob_le(w_plus)
        else:
            # 与 scipy 一致：2 × P(W+ ≤ min(W+, W−))，超过 1 时截断
            p_value = 2.0 * prob_le(min(w_plus, w_minus))
        method = "exact"
    else:
        mean = n * (n + 1) / 4.0
        var = n * (n + 1) * (2 * n + 1) / 24.0
        var -= sum(t**3 - t for t in tie_sizes) / 48.0
        sd = math.sqrt(max(var, 1e-12))
        if alternative == "greater":
            z = (w_plus - mean - 0.5) / sd
            p_value = normal_sf(z)
        elif alternative == "less":
            z = (w_plus - mean + 0.5) / sd
            p_value = normal_cdf(z)
        else:
            z = (min(w_plus, w_minus) - mean) / sd
            p_value = 2.0 * normal_cdf(z)
        method = "normal"

    return {
        "n": n,
        "n_zero": n_zero,
        "statistic": w_plus,
        "p_value": float(min(1.0, max(0.0, p_value))),
        "method": method,
        "w_plus": w_plus,
        "w_minus": w_minus,
        "total_rank": total,
    }


def rank_biserial(w_plus: float, w_minus: float) -> float:
    """匹配对 rank-biserial 相关： (W+ − W−) / (W+ + W−)。"""
    total = w_plus + w_minus
    if total <= 0:
        return float("nan")
    return float((w_plus - w_minus) / total)


def walsh_averages(differences: Sequence[float]) -> np.ndarray:
    """Walsh 平均 (d_i + d_j)/2, i ≤ j，升序。"""
    d = np.asarray(differences, dtype=np.float64).reshape(-1)
    n = len(d)
    iu = np.triu_indices(n)
    return np.sort(0.5 * (d[iu[0]] + d[iu[1]]))


def hodges_lehmann(
    differences: Sequence[float],
    alpha: float = 0.05,
    *,
    exact_limit: int = 25,
) -> dict:
    """Hodges–Lehmann 位置估计（配对差值）与 (1−alpha) 置信区间。"""
    d = np.asarray(differences, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    d = _round_significant(d)
    n = len(d)
    if n == 0:
        return {"estimate": float("nan"), "ci_low": float("nan"), "ci_high": float("nan"), "method": "degenerate"}
    walsh = walsh_averages(d)
    total = len(walsh)
    if n <= exact_limit and len(np.unique(np.abs(d))) == n and np.all(d != 0):
        dp = _signed_rank_distribution(n)
        cdf = np.cumsum(dp) / dp.sum()
        k = 0
        for candidate in range(1, total // 2 + 1):
            if cdf[candidate - 1] <= alpha / 2.0:
                k = candidate
            else:
                break
        method = "exact"
    else:
        z = Z_95 if abs(alpha - 0.05) < 1e-12 else _z_for(alpha)
        sd = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
        k = int(math.floor(total / 2.0 - z * sd))
        k = max(k, 0)
        method = "normal"
    if k <= 0:
        low, high = float(walsh[0]), float(walsh[-1])
    else:
        low, high = float(walsh[k - 1]), float(walsh[total - k])
    return {
        "estimate": float(np.median(walsh)),
        "ci_low": low,
        "ci_high": high,
        "method": method,
        "k": int(k),
    }


def paired_test(
    x: Sequence[float],
    y: Sequence[float],
    *,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> dict:
    """配对样本 x − y 的完整检验：Wilcoxon、rank-biserial、HL 估计与 CI。"""
    xa = np.asarray(x, dtype=np.float64).reshape(-1)
    ya = np.asarray(y, dtype=np.float64).reshape(-1)
    if len(xa) != len(ya):
        raise ValueError("paired samples must have the same length")
    diffs = xa - ya
    wil = wilcoxon_signed_rank(diffs, alternative)
    hl = hodges_lehmann(diffs, alpha)
    return {
        "n_pairs": int(len(diffs)),
        "mean_diff": float(np.mean(diffs)) if len(diffs) else float("nan"),
        "median_diff": float(np.median(diffs)) if len(diffs) else float("nan"),
        "sd_diff": float(np.std(diffs, ddof=1)) if len(diffs) > 1 else float("nan"),
        "statistic": wil["statistic"],
        "p_value": wil["p_value"],
        "method": wil["method"],
        "n_zero": wil["n_zero"],
        "rank_biserial": rank_biserial(wil["w_plus"], wil["w_minus"]),
        "hl_estimate": hl["estimate"],
        "hl_ci_low": hl["ci_low"],
        "hl_ci_high": hl["ci_high"],
        "hl_method": hl["method"],
        "alternative": alternative,
        "alpha": alpha,
    }


# ── 多重比较、区间、功效 ──────────────────────────────────────────────


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm–Bonferroni 校正后的 p 值（保持原顺序）。"""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return p
    order = np.argsort(p, kind="stable")
    adjusted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[np.ndarray], float] = np.mean,
    *,
    n_boot: int = 5000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    """非参数 bootstrap 百分位区间。"""
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(int(n_boot), len(arr)))
    stats = np.array([statistic(arr[row]) for row in idx], dtype=np.float64)
    low = float(np.quantile(stats, alpha / 2.0))
    high = float(np.quantile(stats, 1.0 - alpha / 2.0))
    return (low, high)


def min_detectable_effect(
    differences: Sequence[float],
    *,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """配对设计下、给定 alpha 与功效时可检出的最小真实差值（正态近似）。"""
    d = np.asarray(differences, dtype=np.float64).reshape(-1)
    d = d[np.isfinite(d)]
    n = len(d)
    if n < 2:
        return float("nan")
    z_alpha = Z_95 if abs(alpha - 0.05) < 1e-12 else _z_for(alpha)
    z_power = Z_80 if abs(power - 0.8) < 1e-12 else _z_for(2.0 * (1.0 - power))
    sd = float(np.std(d, ddof=1))
    return float((z_alpha + z_power) * sd / math.sqrt(n))


# ── 探针结果的聚合 ────────────────────────────────────────────────────


def degenerate_summary(results: Sequence[dict], keys: Sequence[str] = ("protocol", "probe")) -> pd.DataFrame:
    """按协议 / 口径汇总退化预测器比例与平均预测类别数。"""
    rows = []
    for result in results:
        rows.append(
            {
                **{key: result.get(key) for key in keys},
                "degenerate": bool(result.get("degenerate", False)),
                "n_predicted_classes": int(result.get("n_predicted_classes", 0)),
                "accuracy": float(result.get("accuracy", float("nan"))),
            }
        )
    if not rows:
        return pd.DataFrame(columns=list(keys) + ["n_runs", "degenerate_rate", "mean_predicted_classes", "mean_accuracy"])
    frame = pd.DataFrame(rows)
    grouped = frame.groupby(list(keys), sort=True, dropna=False)
    out = grouped.agg(
        n_runs=("degenerate", "size"),
        degenerate_rate=("degenerate", "mean"),
        mean_predicted_classes=("n_predicted_classes", "mean"),
        mean_accuracy=("accuracy", "mean"),
    ).reset_index()
    return out


def per_subject_scores(results: Sequence[dict]) -> pd.DataFrame:
    """逐被试召回：每个被试在每个协议 / 口径下被正确识别的比例（跨折与种子平均）。

    输入是探针结果列表（每条含 ``predictions``、``protocol``、``axis``、``probe``）。
    """
    rows = []
    for result in results:
        predictions = result.get("predictions")
        if predictions is None or len(predictions) == 0:
            continue
        frame = predictions.copy()
        frame["protocol"] = result.get("protocol", "")
        frame["axis"] = result.get("axis", "")
        frame["probe"] = result.get("probe", "")
        rows.append(frame[["protocol", "axis", "probe", "subject_id", "correct"]])
    if not rows:
        return pd.DataFrame(columns=["protocol", "axis", "probe", "subject_id", "recall", "n"])
    long = pd.concat(rows, ignore_index=True)
    grouped = long.groupby(["protocol", "axis", "probe", "subject_id"], sort=True)["correct"]
    out = grouped.agg(["mean", "size"]).reset_index()
    out.columns = ["protocol", "axis", "probe", "subject_id", "recall", "n"]
    return out


def paired_axis_test(
    per_subject: pd.DataFrame,
    *,
    axis_a: str = "task",
    axis_b: str = "state",
    probe: str | None = None,
    alpha: float = 0.05,
) -> dict:
    """受试者级轴间差检验：每个被试在两条轴上的平均召回之差。"""
    frame = per_subject
    if probe is not None:
        frame = frame[frame["probe"] == probe]
    a = frame[frame["axis"] == axis_a].groupby("subject_id")["recall"].mean()
    b = frame[frame["axis"] == axis_b].groupby("subject_id")["recall"].mean()
    common = sorted(set(a.index) & set(b.index))
    if len(common) < 2:
        raise ValueError("need at least 2 subjects present on both axes")
    xa = a.reindex(common).to_numpy()
    xb = b.reindex(common).to_numpy()
    result = paired_test(xa, xb, alpha=alpha)
    result.update(
        {
            "axis_a": axis_a,
            "axis_b": axis_b,
            "mean_a": float(np.mean(xa)),
            "mean_b": float(np.mean(xb)),
            "n_subjects": len(common),
            "n_a_gt_b": int(np.sum(xa > xb)),
            "n_a_lt_b": int(np.sum(xa < xb)),
            "n_ties": int(np.sum(xa == xb)),
            "mde": min_detectable_effect(xa - xb, alpha=alpha),
        }
    )
    return result
