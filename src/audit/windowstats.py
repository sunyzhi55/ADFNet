"""窗口级输入统计量（纯 numpy）。

用途
----
- 缓存里的 ``raw_stats``（每个窗口的原始输入统计量）；
- 原始特征探针：把特征表切成窗口后逐窗计算，再按录像平均。

内容
----
每个通道给均值与标准差；第 0 通道另给分位数（10/25/50/75/90%）、四分位距、偏度、
峰度、lag-1 自相关，以及取值落在中位数 ±10% 范围内的比例。"""

from __future__ import annotations

import numpy as np

QUANTILES: tuple[tuple[str, float], ...] = (
    ("q10", 0.10),
    ("q25", 0.25),
    ("median", 0.50),
    ("q75", 0.75),
    ("q90", 0.90),
)


def window_statistics(windows: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """每个窗口的统计量。

    Args:
        windows: ``[B, W, C]`` 的未缩放输入。

    Returns:
        ``([B, K] float32, 名称列表)``。
    """
    x = np.asarray(windows, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"windows must be [B, W, C]; got {x.shape}")
    columns: list[np.ndarray] = []
    names: list[str] = []
    for channel in range(x.shape[2]):
        col = x[:, :, channel]
        columns.append(col.mean(axis=1))
        names.append(f"ch{channel}_mean")
        columns.append(col.std(axis=1))
        names.append(f"ch{channel}_std")

    col0 = x[:, :, 0]
    quantiles = np.quantile(col0, [q for _, q in QUANTILES], axis=1)
    for (name, _), values in zip(QUANTILES, quantiles):
        columns.append(values)
        names.append(f"ch0_{name}")
    columns.append(quantiles[3] - quantiles[1])
    names.append("ch0_iqr")

    mean = col0.mean(axis=1, keepdims=True)
    std = col0.std(axis=1, keepdims=True)
    z = (col0 - mean) / np.where(std < 1e-8, 1.0, std)
    columns.append((z**3).mean(axis=1))
    names.append("ch0_skew")
    columns.append((z**4).mean(axis=1) - 3.0)
    names.append("ch0_kurtosis")

    a = col0[:, :-1] - mean
    b = col0[:, 1:] - mean
    denom = (a * a).sum(axis=1) * (b * b).sum(axis=1)
    autocorr = np.where(
        denom > 1e-12, (a * b).sum(axis=1) / np.sqrt(np.maximum(denom, 1e-12)), 0.0
    )
    columns.append(autocorr)
    names.append("ch0_lag1_autocorr")

    median = quantiles[2][:, None]
    scale = np.maximum(np.abs(median), 1e-6)
    columns.append((np.abs(col0 - median) < 0.1 * scale).mean(axis=1))
    names.append("ch0_near_median_frac")

    stats = np.stack(columns, axis=1)
    stats = np.nan_to_num(stats, nan=0.0, posinf=0.0, neginf=0.0)
    return stats.astype(np.float32), names
