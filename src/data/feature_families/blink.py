"""blink 事件特征族（来自 ``Early-Drowsiness-Detection/artifacts/blink_events``）。

事件文件 ``{被试}_{状态}_{难度}_blink_events.csv`` 的列为
``start_frame, end_frame, peak_frame, duration_sec, amplitude,
mean_closed_ear, velocity``，帧号是原始视频帧号。

注意：仓库里现有的事件文件已被 per-individual z-score **原地覆盖**
（``duration_sec`` / ``amplitude`` / ``velocity`` 是标准化值）。帧号与
``mean_closed_ear`` 不受影响，因此默认只用它们重建通道；若整批事件文件
都是重新提取的原始版本，会额外加入幅度与速度。

通道数在整个特征族层面统一：只要有一个事件文件是标准化值（出现负值或
物理上不可能的幅度），全部录像都用 5 个基础通道，避免各录像通道数不同。

通道按 0.5 s（15 帧）分箱：起始事件数、闭眼帧占比、重叠事件的平均时长
（帧）、平均闭眼 EAR、距上次眨眼结束的秒数（上限 30 s）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .common import (
    LABEL_FROM_STATE,
    FeatureTable,
    fill_missing,
    gather_by_frame_idx,
    recording_key,
    upsample_bins,
)

BIN_FRAMES: int = 15
FPS: float = 30.0
CAP_SECONDS: float = 30.0
BASE_NAMES: tuple[str, ...] = (
    "n_starts",
    "closure_frac",
    "mean_duration_frames",
    "mean_closed_ear",
    "since_last_blink_sec",
)
RAW_EXTRA_NAMES: tuple[str, ...] = ("mean_amplitude", "mean_velocity")
SOURCE: str = "csv:blink_events"


def load_events(events_dir: str | Path) -> dict[str, pd.DataFrame]:
    """读取事件目录，返回 ``{录像键: 事件表}``。"""
    runs: dict[str, pd.DataFrame] = {}
    directory = Path(events_dir)
    suffix = "_blink_events.csv"
    for path in sorted(directory.glob(f"*{suffix}")):
        stem = path.name[: -len(suffix)]
        parts = stem.split("_")
        if len(parts) != 3:
            continue
        subject, status, difficulty = parts
        label = LABEL_FROM_STATE.get(status.lower())
        if label is None or difficulty.lower() not in ("easy", "hard"):
            continue
        key = recording_key(subject, difficulty.lower(), label)
        if key in runs:
            raise ValueError(f"duplicate blink event file for {key}: {path.name}")
        runs[key] = pd.read_csv(path)
    return runs


def is_raw(events: pd.DataFrame) -> bool:
    """事件文件是否为原始值（未被 per-individual z-score 原地覆盖）。"""
    if events.empty:
        return False
    return not is_normalized(events)


def is_normalized(events: pd.DataFrame) -> bool:
    """事件值看起来是否已被标准化。

    判据：``duration_sec`` / ``amplitude`` / ``velocity`` 任一列出现负值，
    或 ``amplitude`` 超过 1（原始 EAR 幅度是开眼与闭眼之差，不可能大于 1）。
    只看单列的符号会漏掉"只有一个事件且 z 值为正"的文件，因此同时检查幅度。
    """
    if events.empty:
        return False
    for column in ("duration_sec", "amplitude", "velocity"):
        if column not in events.columns:
            continue
        values = pd.to_numeric(events[column], errors="coerce").dropna()
        if len(values) == 0:
            continue
        if (values < 0).any():
            return True
    if "amplitude" in events.columns:
        values = pd.to_numeric(events["amplitude"], errors="coerce").dropna()
        if len(values) and (values > 1.0).any():
            return True
    return False


def _interval_overlap_sum(
    start_bins: np.ndarray,
    end_bins: np.ndarray,
    n_bins: int,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """每个箱内"与之重叠的事件"的权重和（事件跨多个箱时每箱都计入）。"""
    if weights is None:
        weights = np.ones(len(start_bins), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    diff = np.zeros(n_bins + 1, dtype=np.float64)
    np.add.at(diff, start_bins, weights)
    np.add.at(diff, end_bins + 1, -weights)
    return np.cumsum(diff)[:n_bins]


def bin_features(
    events: pd.DataFrame,
    n_video_frames: int,
    *,
    bin_frames: int = BIN_FRAMES,
    fps: float = FPS,
    cap_seconds: float = CAP_SECONDS,
    include_raw: bool | None = None,
) -> tuple[np.ndarray, list[str], bool]:
    """把事件表变成按箱的特征矩阵 ``[n_bins, C]``。

    ``include_raw`` 为 ``True`` / ``False`` 时强制是否加入幅度与速度两个通道；
    ``None`` 时按该事件表是否为原始值决定（单条调用时的旧行为）。
    """
    n_bins = int(np.ceil(max(int(n_video_frames), 1) / bin_frames))
    raw = is_raw(events) if include_raw is None else bool(include_raw)
    names = list(BASE_NAMES) + (list(RAW_EXTRA_NAMES) if raw else [])
    if events.empty:
        X = np.zeros((n_bins, len(names)), dtype=np.float64)
        X[:, 4] = cap_seconds
        return X, names, raw

    starts = pd.to_numeric(events["start_frame"], errors="coerce").fillna(0).to_numpy().astype(int)
    ends = pd.to_numeric(events["end_frame"], errors="coerce").fillna(0).to_numpy().astype(int)
    ends = np.maximum(ends, starts)
    durations = (ends - starts + 1).astype(np.float64)
    if "mean_closed_ear" in events.columns:
        closed = pd.to_numeric(events["mean_closed_ear"], errors="coerce").fillna(0.0).to_numpy()
    else:
        closed = np.zeros(len(events), dtype=np.float64)

    in_event = np.zeros(int(n_video_frames), dtype=bool)
    for start, end in zip(starts, ends):
        lo = max(int(start), 0)
        hi = min(int(end), int(n_video_frames) - 1)
        if hi >= lo:
            in_event[lo : hi + 1] = True
    padded = np.zeros(n_bins * bin_frames, dtype=bool)
    padded[: len(in_event)] = in_event
    closure_frac = padded.reshape(n_bins, bin_frames).mean(axis=1)

    start_bins = np.clip(starts // bin_frames, 0, n_bins - 1)
    end_bins = np.clip(ends // bin_frames, 0, n_bins - 1)
    overlap = _interval_overlap_sum(start_bins, end_bins, n_bins)
    denom = np.maximum(overlap, 1.0)
    duration_sum = _interval_overlap_sum(start_bins, end_bins, n_bins, durations)
    closed_sum = _interval_overlap_sum(start_bins, end_bins, n_bins, closed)
    n_starts = np.bincount(start_bins, minlength=n_bins).astype(np.float64)

    since_last = np.full(n_bins, cap_seconds, dtype=np.float64)
    sorted_ends = np.sort(ends)
    bin_starts = np.arange(n_bins) * bin_frames
    position = np.searchsorted(sorted_ends, bin_starts, side="left") - 1
    found = position >= 0
    last_end = np.where(found, sorted_ends[np.clip(position, 0, None)], -1)
    seconds = (bin_starts - last_end - 1) / fps
    since_last[found] = np.clip(seconds[found], 0.0, cap_seconds)

    columns = [
        n_starts,
        closure_frac,
        duration_sum / denom,
        closed_sum / denom,
        since_last,
    ]
    if raw and {"amplitude", "velocity"} <= set(events.columns):
        amplitude = pd.to_numeric(events["amplitude"], errors="coerce").fillna(0.0).to_numpy()
        velocity = pd.to_numeric(events["velocity"], errors="coerce").fillna(0.0).to_numpy()
        amplitude_sum = _interval_overlap_sum(start_bins, end_bins, n_bins, amplitude)
        velocity_sum = _interval_overlap_sum(start_bins, end_bins, n_bins, velocity)
        columns.append(amplitude_sum / denom)
        columns.append(velocity_sum / denom)
    elif raw:
        # 声称包含原始通道但事件表缺列：补零，保持通道数一致
        columns.append(np.zeros(n_bins, dtype=np.float64))
        columns.append(np.zeros(n_bins, dtype=np.float64))
    X = np.stack(columns, axis=1)
    return X, names, raw


def build(
    runs: dict[str, pd.DataFrame],
    frame_index: dict[str, np.ndarray] | None = None,
    *,
    bin_frames: int = BIN_FRAMES,
    fps: float = FPS,
    cap_seconds: float = CAP_SECONDS,
    include_raw: bool | None = None,
) -> dict[str, FeatureTable]:
    """把事件表变成逐帧特征表；给定帧轴时对齐到该轴。

    通道数在整个特征族层面统一：若 ``include_raw`` 未指定，只有全部非空
    事件文件都是原始值时才加入幅度与速度。
    """
    if include_raw is None:
        non_empty = [events for events in runs.values() if not events.empty]
        has_columns = all(
            {"amplitude", "velocity"} <= set(events.columns) for events in non_empty
        )
        include_raw = bool(non_empty) and has_columns and all(
            is_raw(events) for events in non_empty
        )
    tables: dict[str, FeatureTable] = {}
    for key, events in runs.items():
        if frame_index is not None and key in frame_index:
            frame_idx = np.asarray(frame_index[key], dtype=np.int64)
            n_video_frames = int(frame_idx.max()) + 1 if len(frame_idx) else 0
            aligned = "jsonl"
        else:
            if not events.empty and "end_frame" in events.columns:
                ends = pd.to_numeric(events["end_frame"], errors="coerce").fillna(0)
                n_video_frames = int(ends.max()) + 1
            else:
                n_video_frames = 0
            frame_idx = None
            aligned = "native"
        bins, names, raw = bin_features(
            events, n_video_frames, bin_frames=bin_frames, fps=fps,
            cap_seconds=cap_seconds, include_raw=include_raw,
        )
        if frame_idx is not None:
            X = gather_by_frame_idx(bins, frame_idx, bin_frames)
        else:
            X = upsample_bins(bins, bin_frames, max(n_video_frames, bin_frames))
            frame_idx = np.arange(X.shape[0], dtype=np.int64)
        X, missing_rate = fill_missing(X)
        tables[key] = FeatureTable(
            X=X,
            frame_idx=frame_idx,
            feature_names=names,
            missing_rate=float(missing_rate),
            source=SOURCE,
            extra={
                "n_events": int(len(events)),
                "raw_events": bool(raw),
                "include_raw_channels": bool(include_raw),
                "bin_frames": int(bin_frames),
                "aligned_to": aligned,
            },
        )
    return tables
