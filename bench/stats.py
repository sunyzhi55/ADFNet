"""Small, dependency-light statistics helpers (Wilcoxon + Holm)."""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, wilcoxon

PAIRWISE_SIGNIFICANCE_COLUMNS: tuple[str, ...] = (
    "comparison",
    "model",
    "family",
    "group",
    "protocol_group",
    "metric",
    "a",
    "b",
    "mean_a",
    "mean_b",
    "median_diff",
    "diff",
    "n_pairs",
    "statistic",
    "p_raw",
    "p_holm",
    "alpha",
    "significant",
)


def empty_pairwise_table() -> pd.DataFrame:
    return pd.DataFrame(columns=list(PAIRWISE_SIGNIFICANCE_COLUMNS))


def _rank_biserial(differences: Sequence[float] | np.ndarray) -> float:
    """Matched-pairs rank-biserial correlation in [-1, 1] (zero diffs dropped)."""
    d = np.asarray(differences, dtype=float).reshape(-1)
    d = d[np.isfinite(d)]
    d = d[~np.isclose(d, 0.0, atol=1.0e-15, rtol=0.0)]
    if len(d) == 0:
        return 0.0
    ranks = rankdata(np.abs(d), method="average")
    w_pos = float(ranks[d > 0].sum())
    w_neg = float(ranks[d < 0].sum())
    total = w_pos + w_neg
    return float((w_pos - w_neg) / total) if total > 0 else 0.0


def _bootstrap_effect_ci(
    differences: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 20261219,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the rank-biserial effect size."""
    d = np.asarray(differences, dtype=float).reshape(-1)
    d = d[np.isfinite(d)]
    if len(d) < 3 or n_boot <= 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(int(seed))
    idx = rng.integers(0, len(d), size=(int(n_boot), len(d)))
    values = np.asarray([_rank_biserial(d[row]) for row in idx], dtype=float)
    return (
        float(np.quantile(values, alpha / 2.0)),
        float(np.quantile(values, 1.0 - alpha / 2.0)),
    )


def _mean_diff_ci(differences: np.ndarray) -> tuple[float, float]:
    d = np.asarray(differences, dtype=float).reshape(-1)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        mean = float(np.mean(d)) if len(d) else float("nan")
        return mean, mean
    half = 1.96 * float(np.std(d, ddof=1)) / math.sqrt(len(d))
    mean = float(np.mean(d))
    return mean - half, mean + half


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni adjusted p-values (preserves input order)."""
    p = np.asarray([np.nan if v is None else float(v) for v in p_values], dtype=float)
    out = np.full(len(p), np.nan, dtype=float)
    valid_idx = np.flatnonzero(np.isfinite(p))
    if len(valid_idx) == 0:
        return out.tolist()
    order = valid_idx[np.argsort(p[valid_idx], kind="stable")]
    m = len(order)
    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = min(1.0, float(p[idx]) * (m - rank))
        running = max(running, adjusted)
        out[idx] = running
    return out.tolist()


def paired_wilcoxon(
    a: Sequence[float] | np.ndarray,
    b: Sequence[float] | np.ndarray,
    *,
    alternative: str = "two-sided",
    bootstrap_ci: bool = False,
    n_boot: int = 1000,
    seed: int = 20261219,
) -> dict:
    """Paired Wilcoxon signed-rank test on finite pairs.

    Degenerate cases (fewer than two pairs, or all differences zero) return
    ``p=1.0`` and ``statistic=0.0`` instead of raising.
    """
    x = np.asarray(a, dtype=float).reshape(-1)
    y = np.asarray(b, dtype=float).reshape(-1)
    if len(x) != len(y):
        raise ValueError(f"paired samples differ in length: {len(x)} vs {len(y)}")
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    diff = x - y
    diff_ci_low, diff_ci_high = _mean_diff_ci(diff)
    effect = _rank_biserial(diff)
    diff_std = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    effect_ci_low, effect_ci_high = (
        _bootstrap_effect_ci(diff, n_boot=n_boot, seed=seed)
        if bootstrap_ci
        else (float("nan"), float("nan"))
    )
    result = {
        "n_pairs": int(len(diff)),
        "mean_a": float(np.mean(x)) if len(x) else float("nan"),
        "mean_b": float(np.mean(y)) if len(y) else float("nan"),
        "diff": float(np.mean(diff)) if len(diff) else float("nan"),
        "median_diff": float(np.median(diff)) if len(diff) else float("nan"),
        "statistic": 0.0,
        "p_raw": 1.0,
        "diff_std": diff_std,
        "diff_ci_low": diff_ci_low,
        "diff_ci_high": diff_ci_high,
        "effect_size": effect,
        "effect_size_type": "rank_biserial",
        "effect_size_ci_low": effect_ci_low,
        "effect_size_ci_high": effect_ci_high,
        "cohens_dz": (float(np.mean(diff)) / diff_std) if diff_std > 1.0e-12 else 0.0,
    }
    if len(diff) < 2 or np.allclose(diff, 0.0, atol=1e-15, rtol=0.0):
        return result
    try:
        test = wilcoxon(x, y, zero_method="wilcox", alternative=alternative)
        result["statistic"] = float(test.statistic)
        result["p_raw"] = float(test.pvalue)
    except ValueError:
        # e.g. all non-zero differences identical; scipy may still handle, but
        # keep the report robust for very small samples.
        result["statistic"] = 0.0
        result["p_raw"] = 1.0
    if not math.isfinite(result["p_raw"]):
        result["p_raw"] = 1.0
    return result


def one_sample_wilcoxon(
    values: Sequence[float] | np.ndarray,
    mu: float,
    *,
    alternative: str = "greater",
    bootstrap_ci: bool = False,
    n_boot: int = 1000,
    seed: int = 20261219,
) -> dict:
    x = np.asarray(values, dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    diff = x - float(mu)
    diff_ci_low, diff_ci_high = _mean_diff_ci(diff)
    effect = _rank_biserial(diff)
    diff_std = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    effect_ci_low, effect_ci_high = (
        _bootstrap_effect_ci(diff, n_boot=n_boot, seed=seed)
        if bootstrap_ci
        else (float("nan"), float("nan"))
    )
    result = {
        "n_pairs": int(len(x)),
        "mean": float(np.mean(x)) if len(x) else float("nan"),
        "mu": float(mu),
        "diff": float(np.mean(diff)) if len(diff) else float("nan"),
        "statistic": 0.0,
        "p_raw": 1.0,
        "diff_std": diff_std,
        "diff_ci_low": diff_ci_low,
        "diff_ci_high": diff_ci_high,
        "effect_size": effect,
        "effect_size_type": "rank_biserial",
        "effect_size_ci_low": effect_ci_low,
        "effect_size_ci_high": effect_ci_high,
        "cohens_dz": (float(np.mean(diff)) / diff_std) if diff_std > 1.0e-12 else 0.0,
    }
    if len(x) < 2 or np.allclose(diff, 0.0, atol=1e-15, rtol=0.0):
        return result
    try:
        test = wilcoxon(x - mu, zero_method="wilcox", alternative=alternative)
        result["statistic"] = float(test.statistic)
        result["p_raw"] = float(test.pvalue)
    except ValueError:
        pass
    if not math.isfinite(result["p_raw"]):
        result["p_raw"] = 1.0
    return result


def summarize_values(values: Iterable[float], *, prefix: str = "") -> dict:
    """Mean, sample std, standard error and normal 95% CI of finite values."""
    x = np.asarray(list(values), dtype=float).reshape(-1)
    x = x[np.isfinite(x)]
    n = int(len(x))
    if n == 0:
        return {
            f"{prefix}mean": float("nan"),
            f"{prefix}std": float("nan"),
            f"{prefix}n": 0,
            f"{prefix}ci_low": float("nan"),
            f"{prefix}ci_high": float("nan"),
        }
    mean = float(x.mean())
    std = float(x.std(ddof=1)) if n > 1 else 0.0
    half = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
    return {
        f"{prefix}mean": mean,
        f"{prefix}std": std,
        f"{prefix}n": n,
        f"{prefix}ci_low": mean - half,
        f"{prefix}ci_high": mean + half,
    }


def seed_averaged_fold_table(
    df: pd.DataFrame,
    *,
    condition_cols: Sequence[str],
    fold_col: str = "fold",
    seed_col: str = "seed",
    metric: str = "auc",
) -> pd.DataFrame:
    """Average each condition's metric over seeds per fold.

    The result is indexed by fold and has one column per condition value.  It
    is the paired unit used for significance tests (avoids treating repeated
    seeds as independent subjects).
    """
    cols = list(condition_cols)
    if not cols:
        raise ValueError("condition_cols must not be empty")
    frame = df[[*cols, fold_col, seed_col, metric]].copy()
    frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    frame = frame[np.isfinite(frame[metric])]
    per_seed = (
        frame.groupby([*cols, fold_col, seed_col], dropna=False, as_index=False)[metric]
        .mean()
    )
    per_condition = (
        per_seed.groupby([*cols, fold_col], dropna=False, as_index=False)[metric].mean()
    )
    if len(cols) == 1:
        pivot = per_condition.pivot(index=fold_col, columns=cols[0], values=metric)
    else:
        key = per_condition[cols].astype(str).agg("|".join, axis=1)
        per_condition = per_condition.assign(_key=key)
        pivot = per_condition.pivot(index=fold_col, columns="_key", values=metric)
    return pivot.sort_index()


def pairwise_from_pivot(
    pivot: pd.DataFrame,
    *,
    comparison: str,
    metric: str,
    alpha: float = 0.05,
    meta: dict | None = None,
    alternative: str = "two-sided",
) -> pd.DataFrame:
    """All unordered pairs of columns in a fold×condition pivot table."""
    columns = list(pivot.columns)
    rows: list[dict] = []
    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            a_name, b_name = columns[i], columns[j]
            pair = pivot[[a_name, b_name]].dropna()
            test = paired_wilcoxon(
                pair[a_name].to_numpy(),
                pair[b_name].to_numpy(),
                alternative=alternative,
                bootstrap_ci=True,
            )
            rows.append(
                {
                    "comparison": comparison,
                    "metric": metric,
                    "a": a_name,
                    "b": b_name,
                    **{k: v for k, v in (meta or {}).items()},
                    **test,
                }
            )
    if not rows:
        return empty_pairwise_table()
    out = pd.DataFrame(rows)
    out["p_holm"] = holm_adjust(out["p_raw"].tolist())
    out["alpha"] = float(alpha)
    out["significant"] = out["p_holm"] < float(alpha)
    return out
