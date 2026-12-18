"""原始注视动态特征族（无任务锚定）。

由校准后的屏幕注视点 ``gaze_screen_tf_calibrate_xy_px``（缺失时回退到
``gaze_screen_xy_px``）计算逐帧速度、大小、加速度与方向变化。它不含
任何目标信息，是审稿人要求的"原始 gaze dynamics"对照。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from .common import FeatureTable, fill_missing, frame_idx_from_records, parse_xy

FEATURE_NAMES: tuple[str, ...] = ("vx", "vy", "speed", "abs_accel", "direction_cos")
PRIMARY_FIELD: str = "gaze_screen_tf_calibrate_xy_px"
FALLBACK_FIELD: str = "gaze_screen_xy_px"
SOURCE: str = f"jsonl:{PRIMARY_FIELD}"


def _fill_xy(xy: np.ndarray) -> np.ndarray:
    """沿时间前向 / 后向填充缺失的注视点，仍缺失的填 0。"""
    return (
        pd.DataFrame(xy)
        .ffill()
        .bfill()
        .fillna(0.0)
        .to_numpy(dtype=np.float64)
    )


def build(records: Sequence[dict], task_type: str) -> FeatureTable:
    """一条录像的原始注视动态特征表（C=5）。"""
    del task_type
    n = len(records)
    xy = np.full((n, 2), np.nan, dtype=np.float64)
    n_primary = 0
    n_fallback = 0
    for position, record in enumerate(records):
        point = parse_xy(record.get(PRIMARY_FIELD))
        if point is not None:
            n_primary += 1
        else:
            point = parse_xy(record.get(FALLBACK_FIELD))
            if point is not None:
                n_fallback += 1
        if point is not None and np.isfinite(point).all():
            xy[position] = point

    n_missing = int(np.sum(~np.isfinite(xy).all(axis=1)))
    xy = _fill_xy(xy)
    velocity = np.diff(xy, axis=0, prepend=xy[:1])
    speed = np.linalg.norm(velocity, axis=1)
    accel = np.abs(np.diff(speed, prepend=speed[:1]))
    previous = np.vstack([velocity[:1], velocity[:-1]])
    denom = speed * np.linalg.norm(previous, axis=1)
    direction_cos = np.ones(n, dtype=np.float64)
    moving = denom > 1e-6
    direction_cos[moving] = (
        velocity[moving] * previous[moving]
    ).sum(axis=1) / denom[moving]

    X = np.stack(
        [velocity[:, 0], velocity[:, 1], speed, accel, direction_cos], axis=1
    )
    X, missing_rate = fill_missing(X)
    return FeatureTable(
        X=X,
        frame_idx=frame_idx_from_records(records),
        feature_names=list(FEATURE_NAMES),
        missing_rate=float(max(missing_rate, n_missing / max(n, 1))),
        source=SOURCE,
        extra={
            "n_primary": n_primary,
            "n_fallback": n_fallback,
            "n_missing_gaze": n_missing,
        },
    )
