"""Feature-table data access, subject splits and sliding-window datasets."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from bench.features import load_manifest, load_recording_meta, load_table


@dataclass(frozen=True)
class RecordingInfo:
    key: str
    subject_id: str
    task_type: str
    label: int
    n_frames: int
    path: str = ""


@dataclass(frozen=True)
class NestedFold:
    fold_index: int
    name: str
    outer_subject: str
    train_subjects: tuple[str, ...]
    inner_subjects: tuple[str, ...]
    test_subjects: tuple[str, ...]

    @property
    def probe_subjects(self) -> tuple[str, ...]:
        return tuple(sorted((*self.train_subjects, *self.inner_subjects)))


def load_recordings(cfg) -> list[RecordingInfo]:
    """Load recording metadata from the feature cache manifest."""
    rows = load_recording_meta(cfg.feature_cache_dir, family=cfg.ref_family)
    recordings = [
        RecordingInfo(
            key=str(row["key"]),
            subject_id=str(row["subject_id"]),
            task_type=str(row["task_type"]).lower(),
            label=int(row["label"]),
            n_frames=int(row["n_frames"]),
            path=str(row.get("path", "")),
        )
        for row in rows
    ]
    if not recordings:
        raise ValueError(f"no recordings in feature cache {cfg.feature_cache_dir}")
    return recordings


def make_nested_folds(
    recordings: Sequence[RecordingInfo],
    *,
    seed: int,
    inner_val: int = 2,
) -> list[NestedFold]:
    """Nested leave-one-subject-out folds using ADFNet's inner-validation rule.

    For outer fold ``fold_index`` (subjects sorted), the two inner-validation
    subjects are sampled deterministically from the 19 remaining subjects with
    ``numpy.random.default_rng([seed, fold_index])``.  This matches
    ``scripts/run_loso.py --inner-val-subjects 2`` in the original ADFNet code.
    """
    subjects = sorted({rec.subject_id for rec in recordings})
    if len(subjects) < int(inner_val) + 2:
        raise ValueError(
            f"need at least inner_val+2 subjects; got {len(subjects)} with inner_val={inner_val}"
        )
    folds: list[NestedFold] = []
    for fold_index, outer in enumerate(subjects):
        remaining = [sid for sid in subjects if sid != outer]
        rng = np.random.default_rng([int(seed), int(fold_index)])
        chosen = rng.choice(np.asarray(remaining, dtype=object), size=int(inner_val), replace=False)
        inner = tuple(sorted(str(sid) for sid in chosen))
        inner_set = set(inner)
        train = tuple(sid for sid in remaining if sid not in inner_set)
        folds.append(
            NestedFold(
                fold_index=fold_index,
                name=f"loso_{outer}",
                outer_subject=outer,
                train_subjects=train,
                inner_subjects=inner,
                test_subjects=(outer,),
            )
        )
    return folds


def select_folds(folds: Sequence[NestedFold], max_folds: int = 0) -> list[NestedFold]:
    if not max_folds or int(max_folds) <= 0:
        return list(folds)
    return list(folds[: int(max_folds)])


def recordings_for_subjects(
    recordings: Iterable[RecordingInfo],
    subjects: Iterable[str],
    *,
    task_types: Sequence[str] | None = None,
) -> list[RecordingInfo]:
    keep = {str(sid) for sid in subjects}
    wanted_tasks = (
        None
        if task_types is None
        else {str(task).strip().lower() for task in task_types}
    )
    selected = [
        rec
        for rec in recordings
        if rec.subject_id in keep
        and (wanted_tasks is None or rec.task_type in wanted_tasks)
    ]
    found = {rec.subject_id for rec in selected}
    missing = sorted(keep - found)
    if missing:
        raise ValueError(f"no recordings for subjects: {missing}")
    return selected


def window_starts(n_frames: int, window_size: int = 256, stride: int = 128) -> np.ndarray:
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    if n_frames < window_size:
        return np.empty(0, dtype=np.int64)
    return np.arange(0, int(n_frames) - int(window_size) + 1, int(stride), dtype=np.int64)


@dataclass(frozen=True)
class WindowSample:
    recording_key: str
    subject_id: str
    task_type: str
    label: int
    window_idx: int
    start: int
    end: int


class FeatureStore:
    """Process-local feature-table cache for one family."""

    def __init__(self, cache_dir: str | Path, family: str):
        self.cache_dir = Path(cache_dir)
        self.family = str(family)
        self.manifest = load_manifest(self.cache_dir)
        family_manifest = (self.manifest.get("families") or {}).get(self.family)
        if not family_manifest:
            raise FileNotFoundError(
                f"feature family '{self.family}' missing from {self.cache_dir} manifest; "
                "run `python -m bench.cli features` first"
            )
        self.feature_names = list(family_manifest.get("feature_names", []))
        self.n_channels = int(
            family_manifest.get(
                "n_channels",
                len(self.feature_names) or family_manifest.get("channels", 0),
            )
        )
        if self.n_channels <= 0:
            raise ValueError(f"invalid channel count for family {self.family}")
        self._tables: dict[str, np.ndarray] = {}

    def get(self, key: str) -> np.ndarray:
        if key not in self._tables:
            X, names, _meta = load_table(self.cache_dir, self.family, key)
            if int(X.shape[1]) != self.n_channels:
                raise ValueError(
                    f"{self.family}/{key}: table has {X.shape[1]} channels, expected {self.n_channels}"
                )
            if not self.feature_names:
                self.feature_names = list(names)
            self._tables[key] = np.asarray(X, dtype=np.float32)
        return self._tables[key]

    def clear(self) -> None:
        self._tables.clear()

    def make_dataset(
        self,
        recordings: Sequence[RecordingInfo],
        *,
        window_size: int = 256,
        stride: int = 128,
        scaler: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> "WindowDataset":
        return WindowDataset(
            self,
            recordings,
            window_size=window_size,
            stride=stride,
            scaler=scaler,
        )


class WindowDataset(Dataset):
    """Sliding-window dataset with train-fold-only channel scaling."""

    def __init__(
        self,
        store: FeatureStore,
        recordings: Sequence[RecordingInfo],
        *,
        window_size: int = 256,
        stride: int = 128,
        scaler: tuple[np.ndarray, np.ndarray] | None = None,
    ):
        if window_size <= 0 or stride <= 0:
            raise ValueError("window_size and stride must be positive")
        self.store = store
        self.family = store.family
        self.window_size = int(window_size)
        self.stride = int(stride)
        self.recordings = list(recordings)
        self.n_channels = int(store.n_channels)
        self.feature_names = list(store.feature_names)
        self.samples: list[WindowSample] = []
        self._recording_index: dict[str, RecordingInfo] = {}
        for rec in self.recordings:
            X = store.get(rec.key)
            self._recording_index[rec.key] = rec
            starts = window_starts(len(X), self.window_size, self.stride)
            if len(starts) == 0:
                raise ValueError(
                    f"{rec.key}: {len(X)} frames < window_size {self.window_size}"
                )
            for window_idx, start in enumerate(starts):
                self.samples.append(
                    WindowSample(
                        recording_key=rec.key,
                        subject_id=rec.subject_id,
                        task_type=rec.task_type,
                        label=int(rec.label),
                        window_idx=int(window_idx),
                        start=int(start),
                        end=int(start + self.window_size),
                    )
                )
        if not self.samples:
            raise ValueError("dataset produced no windows")
        self._scaler: tuple[np.ndarray, np.ndarray] | None = None
        if scaler is not None:
            self.set_scaler(*scaler)
        self._dist_stats: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.samples)

    def fit_scaler(self) -> tuple[np.ndarray, np.ndarray]:
        """Fit per-channel mean/std on all frames of this dataset's recordings."""
        total = np.zeros(self.n_channels, dtype=np.float64)
        total_sq = np.zeros(self.n_channels, dtype=np.float64)
        count = 0
        for key in sorted(self._recording_index):
            values = self.store.get(key)
            if values.shape[1] != self.n_channels:
                raise ValueError("channel count differs across recordings")
            total += values.sum(axis=0, dtype=np.float64)
            total_sq += np.square(values, dtype=np.float64).sum(axis=0)
            count += values.shape[0]
        mean = total / max(count, 1)
        var = np.maximum(total_sq / max(count, 1) - np.square(mean), 0.0)
        std = np.sqrt(var)
        std = np.where(std < 1.0e-6, 1.0, std).astype(np.float32)
        self.set_scaler(mean.astype(np.float32), std)
        return mean.astype(np.float32), std

    def set_scaler(self, mean, std) -> None:
        mean_arr = np.asarray(mean, dtype=np.float32).reshape(-1)
        std_arr = np.asarray(std, dtype=np.float32).reshape(-1)
        if len(mean_arr) != self.n_channels or len(std_arr) != self.n_channels:
            raise ValueError(
                f"scaler length {len(mean_arr)}/{len(std_arr)} != channels {self.n_channels}"
            )
        std_arr = np.where(np.abs(std_arr) < 1.0e-6, 1.0, std_arr).astype(np.float32)
        self._scaler = (mean_arr, std_arr)

    @property
    def scaler(self) -> tuple[np.ndarray, np.ndarray] | None:
        return self._scaler

    def raw_window(self, index: int) -> np.ndarray:
        sample = self.samples[index]
        X = self.store.get(sample.recording_key)
        return np.ascontiguousarray(X[sample.start : sample.end], dtype=np.float32)

    def window(self, index: int) -> np.ndarray:
        values = self.raw_window(index)
        if self._scaler is not None:
            mean, std = self._scaler
            values = (values - mean) / std
        return np.ascontiguousarray(values, dtype=np.float32)

    def set_dist_stats(self, stats: np.ndarray) -> None:
        arr = np.asarray(stats, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[0] != len(self.samples):
            raise ValueError(
                f"dist_stats must have shape [{len(self.samples)}, F]; got {arr.shape}"
            )
        self._dist_stats = arr

    @property
    def has_dist_stats(self) -> bool:
        return self._dist_stats is not None

    def __getitem__(self, index: int) -> dict:
        sample = self.samples[index]
        item = {
            "x": torch.from_numpy(self.window(index)),
            "label": torch.tensor(float(sample.label), dtype=torch.float32),
            "state_label": torch.tensor(int(sample.label), dtype=torch.long),
            "task_label": torch.tensor(int(sample.task_type == "hard"), dtype=torch.long),
            "recording_id": sample.recording_key,
            "subject_id": sample.subject_id,
            "task_type": sample.task_type,
            "window_idx": int(sample.window_idx),
            "window_start": int(sample.start),
        }
        if self._dist_stats is not None:
            item["dist_stats"] = torch.from_numpy(self._dist_stats[index])
        else:
            item["dist_stats"] = torch.empty(0, dtype=torch.float32)
        return item
