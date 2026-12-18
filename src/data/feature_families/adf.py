"""ADF 特征族：与 ADFNet 主模型逐位一致的三通道。

直接调用 ``data.features.compute_adf_features``，因此特征表里的 ``adf``
与 ``ADFWindowDataset`` 产出的张量完全相同（同一函数、同一参数）。
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from data.features import compute_adf_features

from .common import FeatureTable, frame_idx_from_records

FEATURE_NAMES: tuple[str, ...] = ("drift", "diff", "local_mean")
SOURCE: str = "jsonl:deviation_px_after_calibrate"


def build(
    records: Sequence[dict],
    task_type: str,
    *,
    local_mean_size: int = 16,
    per_sample_norm: bool = False,
) -> FeatureTable:
    """一条录像的 ADF 三通道特征表。"""
    adf = compute_adf_features(list(records), task_type, local_mean_size, per_sample_norm)
    return FeatureTable(
        X=np.asarray(adf, dtype=np.float32),
        frame_idx=frame_idx_from_records(records),
        feature_names=list(FEATURE_NAMES),
        missing_rate=0.0,
        source=SOURCE,
        extra={
            "local_mean_size": int(local_mean_size),
            "per_sample_norm": bool(per_sample_norm),
        },
    )
