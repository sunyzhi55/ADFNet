"""EAR 小波特征族（来自 ``Data/Datapreprocess_mdfg_*``）。

MDFG 预处理用 MediaPipe FaceMesh 逐帧算 EAR，再对 1 s 窗（30 帧）、
0.5 s 步长（15 帧）做 db4 三层小波包分解，取 8 个节点的能量平方和：
dim0 是低频近似（EAR 的绝对水平），dim1–7 是细节子带（眨眼 / 闭眼瞬态）。
数组按 被试 → alert → sleepy → 时间 排序，每条录像是一段连续的
``(subject, label)`` 相同的行。

这里把每行铺到逐帧：原始视频帧 ``f`` 取 ``floor(f / 15)`` 行
（该行对应的 1 s 窗覆盖 ``[15i, 15i+30)``，因果地包含 f）。
能量是重尾量，建表时做 ``log10(1 + x)``。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .common import (
    FeatureTable,
    fill_missing,
    gather_by_frame_idx,
    recording_key,
    upsample_bins,
)

STEP_FRAMES: int = 15
FEATURE_NAMES: tuple[str, ...] = (
    "wp_aaa",
    "wp_aad",
    "wp_ada",
    "wp_add",
    "wp_daa",
    "wp_dad",
    "wp_dda",
    "wp_ddd",
)
SOURCE: str = "npy:mdfg_wavelet_db4_level3"


def _difficulty(directory: Path) -> str:
    """从 metadata.json 或目录名判断难度。"""
    suffix = directory.name.split("_")[-1]
    meta_path = directory / f"mdfg_{suffix}_metadata.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        difficulty = str(meta.get("difficulty", "")).lower()
        if difficulty in ("easy", "hard"):
            return difficulty
    name = directory.name.lower()
    for candidate in ("easy", "hard"):
        if candidate in name:
            return candidate
    raise ValueError(f"cannot determine difficulty for {directory}")


def load_runs(directories: Sequence[str | Path]) -> dict[str, np.ndarray]:
    """读取一个或多个难度目录，返回 ``{录像键: [n_rows, 8]}``。"""
    runs: dict[str, np.ndarray] = {}
    for raw in directories:
        directory = Path(raw)
        difficulty = _difficulty(directory)
        features = np.load(directory / f"mdfg_{difficulty}_features.npy")
        labels = np.load(directory / f"mdfg_{difficulty}_labels.npy")
        subjects = np.load(directory / f"mdfg_{difficulty}_subjects.npy")
        if not (len(features) == len(labels) == len(subjects)):
            raise ValueError(f"{directory}: features/labels/subjects length mismatch")
        start = 0
        for position in range(1, len(labels) + 1):
            boundary = position == len(labels)
            if not boundary:
                boundary = (
                    subjects[position] != subjects[start]
                    or labels[position] != labels[start]
                )
            if boundary:
                key = recording_key(subjects[start], difficulty, int(labels[start]))
                if key in runs:
                    raise ValueError(f"duplicate recording in MDFG arrays: {key}")
                runs[key] = np.asarray(features[start:position], dtype=np.float32)
                start = position
    return runs


def build(
    runs: dict[str, np.ndarray],
    frame_index: dict[str, np.ndarray] | None = None,
    *,
    step: int = STEP_FRAMES,
    log_transform: bool = True,
) -> dict[str, FeatureTable]:
    """把 MDFG 行铺到逐帧特征表；给定帧轴时对齐到该轴。"""
    tables: dict[str, FeatureTable] = {}
    for key, rows in runs.items():
        values = np.asarray(rows, dtype=np.float64)
        if values.ndim != 2 or values.shape[1] != len(FEATURE_NAMES):
            raise ValueError(
                f"{key}: expected [n_rows, {len(FEATURE_NAMES)}], got {values.shape}"
            )
        if log_transform:
            values = np.log10(1.0 + np.maximum(values, 0.0))
        if frame_index is not None and key in frame_index:
            frame_idx = np.asarray(frame_index[key], dtype=np.int64)
            X = gather_by_frame_idx(values, frame_idx, step)
            aligned = "jsonl"
        else:
            n_frames = len(values) * step
            X = upsample_bins(values, step, n_frames)
            frame_idx = np.arange(n_frames, dtype=np.int64)
            aligned = "native"
        X, missing_rate = fill_missing(X)
        tables[key] = FeatureTable(
            X=X,
            frame_idx=frame_idx,
            feature_names=list(FEATURE_NAMES),
            missing_rate=float(missing_rate),
            source=SOURCE,
            extra={
                "n_rows": int(len(values)),
                "step_frames": int(step),
                "log_transform": bool(log_transform),
                "aligned_to": aligned,
            },
        )
    return tables
