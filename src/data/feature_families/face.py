"""人脸几何特征族：按人脸框归一化的关键点 + 头姿。

关键点优先取 ``facial_landmark_35``（35 点），缺失时回退到
``RetinaFace_landmarks``（5 点）；坐标减去人脸框中心并除以人脸框尺度
（宽高的几何平均），因此与相机距离、脸在画面中的位置无关，只保留脸型
与五官相对位置——这些是强身份信息，用作身份探针的阳性对照。
"""

from __future__ import annotations

import ast
import json
import math
from collections import Counter
from typing import Sequence

import numpy as np

from .common import FeatureTable, fill_missing, frame_idx_from_records, parse_points

LANDMARK_FIELDS: tuple[str, ...] = ("facial_landmark_35", "RetinaFace_landmarks")
BBOX_FIELDS: tuple[str, ...] = ("face_detection_bbox", "RetinaFace_bbox")
DEFAULT_N_POINTS: int = 35
SOURCE: str = "jsonl:facial_landmark_35+RetinaFace_landmarks+pitch_yaw_rad"


def feature_names(n_points: int = DEFAULT_N_POINTS) -> list[str]:
    names = [
        f"lm{index:02d}_{axis}"
        for index in range(n_points)
        for axis in ("x", "y")
    ]
    return names + ["pitch", "yaw", "landmark_missing"]


def _parse_numbers(value) -> list[float]:
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return []
    if not isinstance(value, (list, tuple)):
        return []
    numbers = []
    for item in value:
        try:
            number = float(item)
        except (TypeError, ValueError):
            return []
        numbers.append(number)
    return numbers


def _bbox(record: dict) -> tuple[float, float, float] | None:
    """返回 (中心 x, 中心 y, 尺度)；尺度 = sqrt(宽 × 高)。"""
    for field in BBOX_FIELDS:
        numbers = _parse_numbers(record.get(field))
        if len(numbers) >= 4:
            x1, y1, x2, y2 = numbers[:4]
            width = abs(x2 - x1)
            height = abs(y2 - y1)
            if width <= 0 or height <= 0:
                return None
            return ((x1 + x2) / 2.0, (y1 + y2) / 2.0, math.sqrt(width * height))
    return None


def _landmarks(record: dict) -> tuple[list[tuple[float, float]], str]:
    for field in LANDMARK_FIELDS:
        points = parse_points(record.get(field))
        if points:
            return points, field
    return [], "none"


def build(
    records: Sequence[dict],
    task_type: str,
    *,
    n_points: int = DEFAULT_N_POINTS,
) -> FeatureTable:
    """一条录像的人脸几何特征表（C = 2·n_points + 3）。"""
    del task_type
    n = len(records)
    width = 2 * n_points
    X = np.full((n, width + 3), np.nan, dtype=np.float64)
    sources: Counter[str] = Counter()
    n_missing = 0
    for position, record in enumerate(records):
        points, source = _landmarks(record)
        sources[source] += 1
        bbox = _bbox(record)
        if points and bbox is not None:
            cx, cy, scale = bbox
            take = min(len(points), n_points)
            coords = np.asarray(points[:take], dtype=np.float64)
            X[position, : 2 * take] = ((coords - np.array([cx, cy])) / scale).reshape(-1)
        else:
            n_missing += 1
        pose = _parse_numbers(record.get("pitch_yaw_rad"))
        if len(pose) >= 2:
            X[position, width] = pose[0]
            X[position, width + 1] = pose[1]
        X[position, width + 2] = 0.0 if (points and bbox is not None) else 1.0

    X, missing_rate = fill_missing(X)
    table = FeatureTable(
        X=X,
        frame_idx=frame_idx_from_records(records),
        feature_names=feature_names(n_points),
        missing_rate=float(missing_rate),
        source=SOURCE,
        extra={
            "landmark_sources": dict(sources),
            "n_missing_landmarks": n_missing,
            "n_points": int(n_points),
        },
    )
    return table
