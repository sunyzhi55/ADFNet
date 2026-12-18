"""特征表数据集：把统一特征表切成与 ``ADFWindowDataset`` 相同的窗口。

同一特征族、同一帧轴下，本数据集产出的窗口与原生 ADF 数据集一一对应
（起点、长度、步长、录像顺序都一致），因此"同一分类器 × 多特征族"实验
只改变输入通道。

实现要点
--------
- 特征表在进程内按 (目录, 录像键) 共享，train / val / test 不会各存一份；
- 窗口在 ``__getitem__`` 时现切，不预先展开（通道数多的族尤其需要）；
- 通道 z-score 在取窗口时施加，缩放器由**训练折**拟合后传给验证 / 测试集，
  不修改共享数组。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from data.feature_families.common import (
    FeatureTable,
    load_table,
    recording_key,
    window_starts,
)
from data.io import SequenceInfo, filter_sequences_by_task

#: (特征表目录, 录像键) -> 特征表；同一进程内共享。
_TABLE_CACHE: dict[tuple[str, str], FeatureTable] = {}


def clear_table_cache() -> None:
    """清空共享的特征表缓存（测试或内存紧张时使用）。"""
    _TABLE_CACHE.clear()


def _load_shared(table_root: Path, family: str, key: str) -> FeatureTable:
    directory = str((Path(table_root) / family).resolve())
    cache_key = (directory, key)
    table = _TABLE_CACHE.get(cache_key)
    if table is None:
        path = Path(directory) / f"{key}.npz"
        if not path.exists():
            raise FileNotFoundError(
                f"feature table missing: {path} "
                "(run scripts/build_feature_tables.py for this family first)"
            )
        table = load_table(path)
        _TABLE_CACHE[cache_key] = table
    return table


@dataclass(frozen=True)
class FeatureWindowSample:
    """一个窗口的定位信息（不持有数据）。"""

    recording_key: str
    start: int
    window_idx: int
    label: int
    state_label: int
    task_label: int
    subject_id: str
    task_type: str
    path: Path


class FeatureWindowDataset(Dataset):
    """从特征表切窗的数据集。

    Args:
        sequences: 该折的录像（``SequenceInfo`` 列表）。
        table_root: 特征表根目录（其下为 ``<family>/<录像键>.npz``）。
        family: 特征族名。
        window_size / stride: 与 ``ADFWindowDataset`` 一致的窗口参数。
        task_mode: ``all`` / ``easy`` / ``hard``。
        target: 训练目标——``state``（alert=0, sleepy=1）或 ``task``（easy=0, hard=1）。
    """

    def __init__(
        self,
        sequences: Sequence[SequenceInfo] | None = None,
        table_root: str | Path = "outputs/feature_tables",
        family: str = "adf",
        window_size: int = 256,
        stride: int = 128,
        task_mode: str = "all",
        target: str = "state",
        **unused,
    ) -> None:
        if sequences is None:
            raise ValueError("sequences must be provided")
        if window_size <= 0 or stride <= 0:
            raise ValueError("window_size and stride must be positive")
        if target not in ("state", "task"):
            raise ValueError("target must be 'state' or 'task'")
        sequences = filter_sequences_by_task(list(sequences), task_mode)

        self.table_root = Path(table_root)
        self.family = family
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.target = target
        self.tables: dict[str, FeatureTable] = {}
        self.samples: list[FeatureWindowSample] = []

        for info in sequences:
            key = recording_key(info.subject_id, info.task_type, info.label)
            table = _load_shared(self.table_root, family, key)
            known = self.tables.get(key)
            if known is not None and known.n_frames != table.n_frames:
                raise ValueError(f"inconsistent frame counts for {key}")
            self.tables[key] = table
            state_label = int(info.label)
            task_label = int(str(info.task_type).lower() == "hard")
            label = state_label if target == "state" else task_label
            starts = window_starts(table.n_frames, self.window_size, self.stride)
            for window_idx, start in enumerate(starts):
                self.samples.append(
                    FeatureWindowSample(
                        recording_key=key,
                        start=int(start),
                        window_idx=int(window_idx),
                        label=label,
                        state_label=state_label,
                        task_label=task_label,
                        subject_id=str(info.subject_id),
                        task_type=str(info.task_type).lower(),
                        path=info.path,
                    )
                )

        if not self.samples:
            raise ValueError(
                f"no windows for family '{family}' (check table_root={self.table_root})"
            )
        first = self.tables[next(iter(self.tables))]
        self.n_channels = int(first.n_channels)
        self.feature_names = list(first.feature_names)
        self._scaler: tuple[np.ndarray, np.ndarray] | None = None

    # ── 通道标准化 ────────────────────────────────────────────────────

    def fit_channel_scaler(self) -> tuple[np.ndarray, np.ndarray]:
        """在当前数据集的全部帧上拟合每通道均值 / 标准差，并设为自己的缩放器。"""
        total = np.zeros(self.n_channels, dtype=np.float64)
        total_sq = np.zeros(self.n_channels, dtype=np.float64)
        count = 0
        for table in self.tables.values():
            if table.n_channels != self.n_channels:
                raise ValueError("channel count differs across recordings")
            values = table.X.astype(np.float64)
            total += values.sum(axis=0)
            total_sq += np.square(values).sum(axis=0)
            count += values.shape[0]
        mean = total / max(count, 1)
        variance = np.maximum(total_sq / max(count, 1) - np.square(mean), 0.0)
        std = np.sqrt(variance)
        std = np.where(std < 1e-6, 1.0, std)
        self.set_channel_scaler(mean, std)
        return mean, std

    def set_channel_scaler(self, mean, std) -> None:
        """设置取窗口时使用的缩放器（通常是训练折拟合的那一组）。"""
        mean = np.asarray(mean, dtype=np.float32).reshape(-1)
        std = np.asarray(std, dtype=np.float32).reshape(-1)
        if len(mean) != self.n_channels or len(std) != self.n_channels:
            raise ValueError("scaler length does not match channel count")
        std = np.where(np.abs(std) < 1e-6, 1.0, std).astype(np.float32)
        self._scaler = (mean, std)

    @property
    def channel_scaler(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._scaler

    def window_locator(self, index: int) -> tuple[str, int]:
        """第 ``index`` 个窗口的 (录像键, 起始帧偏移)。"""
        sample = self.samples[index]
        return sample.recording_key, int(sample.start)

    def raw_window(self, index: int) -> np.ndarray:
        """第 ``index`` 个窗口的未缩放输入 ``[W, C]``。"""
        sample = self.samples[index]
        table = self.tables[sample.recording_key]
        values = table.X[sample.start : sample.start + self.window_size]
        return np.ascontiguousarray(values, dtype=np.float32)

    # ── Dataset 接口 ─────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.samples)

    def window(self, index: int) -> np.ndarray:
        """取第 ``index`` 个窗口（已施加缩放器），返回 ``[W, C]`` float32。"""
        sample = self.samples[index]
        table = self.tables[sample.recording_key]
        values = table.X[sample.start : sample.start + self.window_size]
        if self._scaler is not None:
            mean, std = self._scaler
            values = (values - mean) / std
        return np.ascontiguousarray(values, dtype=np.float32)

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        table = self.tables[sample.recording_key]
        return {
            "adf": torch.from_numpy(self.window(index)),
            "label": torch.tensor([float(sample.label)], dtype=torch.float32),
            "state_label": torch.tensor([float(sample.state_label)], dtype=torch.float32),
            "task_label": torch.tensor([float(sample.task_label)], dtype=torch.float32),
            "dist_stats": torch.empty(0),
            "subject_id": sample.subject_id,
            "task_type": sample.task_type,
            "path": str(sample.path),
            "recording_key": sample.recording_key,
            "window_idx": sample.window_idx,
            "window_start_frame": int(table.frame_idx[sample.start]),
        }
