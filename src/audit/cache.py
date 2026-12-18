"""窗口级特征缓存的读取（模型无关）。

作用
----
审计脚本通过本模块读取 ``scripts/dump_probe_features.py`` 写出的缓存，不加载
模型、不依赖 ADFNet 的代码。

缓存布局
--------
每个 (模型, 种子, 折) 一个文件::

    <cache_root>/seed{S}/loso_{XX}.npz              # 或
    <cache_root>/<model_tag>/seed{S}/loso_{XX}.npz

npz 内容（``N`` = 该折全部 80 条录像的窗口数）::

    recording_id[N]  subject_id[N]  task_type[N]  label[N]
    window_idx[N]    window_start_frame[N]
    fusion[N,192]  temp[N,128]  dist[N,64]  dist_stats[N,2]  logit[N]
    raw_stats[N,K]  raw_stats_names[K]
    meta_json                                      # JSON 字符串

主要接口
--------
- ``discover(cache_root, seeds, folds, model_tag)``：列出缓存文件。
- ``load_fold(entry, features)``：读取一个折，只加载请求的特征数组。
- ``window_table(fold, feature)``：整理成窗口表（每窗口一行）。
- ``iter_folds(...)``：逐折产出 (条目, 折数据)。
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from .protocols import WINDOW_COLUMNS

FEATURE_KEYS: tuple[str, ...] = (
    "fusion",
    "temp",
    "dist",
    "dist_stats",
    "logit",
    "raw_stats",
)
METADATA_KEYS: tuple[str, ...] = (
    "recording_id",
    "subject_id",
    "task_type",
    "label",
    "window_idx",
    "window_start_frame",
)

_SEED_RE = re.compile(r"seed(?P<seed>\d+)$")
_FOLD_RE = re.compile(r"^loso_(?P<fold>.+)\.npz$")


@dataclass(frozen=True)
class CacheEntry:
    seed: int
    fold: str
    path: Path
    model_tag: str = ""


@dataclass
class FoldData:
    """一个折的缓存内容。"""

    seed: int
    fold: str
    path: Path
    meta: dict
    arrays: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def n_windows(self) -> int:
        return int(len(self.arrays["recording_id"]))

    def has(self, feature: str) -> bool:
        return feature in self.arrays

    def feature_width(self, feature: str) -> int:
        array = self.arrays[feature]
        return 1 if array.ndim == 1 else int(array.shape[1])


def _parse_entry(path: Path, cache_root: Path) -> CacheEntry | None:
    match = _FOLD_RE.match(path.name)
    if match is None:
        return None
    seed_dir = path.parent
    seed_match = _SEED_RE.match(seed_dir.name)
    if seed_match is None:
        return None
    model_tag = ""
    if seed_dir.parent != cache_root:
        model_tag = seed_dir.parent.name
    return CacheEntry(
        seed=int(seed_match.group("seed")),
        fold=match.group("fold"),
        path=path,
        model_tag=model_tag,
    )


def discover(
    cache_root: str | Path,
    seeds: Sequence[int] | None = None,
    folds: Sequence[str] | None = None,
    model_tag: str | None = None,
) -> list[CacheEntry]:
    """列出缓存文件，按 (model_tag, seed, fold) 排序。"""
    root = Path(cache_root)
    if not root.exists():
        raise FileNotFoundError(f"cache root does not exist: {root}")
    entries: list[CacheEntry] = []
    for path in sorted(root.rglob("loso_*.npz")):
        entry = _parse_entry(path, root)
        if entry is None:
            continue
        if seeds is not None and entry.seed not in {int(s) for s in seeds}:
            continue
        if folds is not None and entry.fold not in set(folds):
            continue
        if model_tag is not None and entry.model_tag != model_tag:
            continue
        entries.append(entry)
    entries.sort(key=lambda e: (e.model_tag, e.seed, e.fold))
    if not entries:
        raise FileNotFoundError(
            f"no cache files under {root} for seeds={seeds}, folds={folds}, model_tag={model_tag}"
        )
    return entries


def load_fold(entry: CacheEntry, features: Sequence[str] = ("fusion",)) -> FoldData:
    """读取一个折；只加载请求的特征数组以控制内存。"""
    for feature in features:
        if feature not in FEATURE_KEYS:
            raise ValueError(f"unknown feature key: {feature!r}")
    with np.load(entry.path, allow_pickle=False) as data:
        keys = set(data.files)
        missing_meta = [key for key in METADATA_KEYS if key not in keys]
        if missing_meta:
            raise ValueError(f"{entry.path} missing metadata arrays: {missing_meta}")
        arrays = {key: np.asarray(data[key]) for key in METADATA_KEYS}
        for feature in features:
            if feature not in keys:
                continue
            arrays[feature] = np.asarray(data[feature])
        arrays["raw_stats_names"] = (
            np.asarray(data["raw_stats_names"]) if "raw_stats_names" in keys else np.array([])
        )
        meta_raw = data["meta_json"] if "meta_json" in keys else None
    meta = json.loads(str(meta_raw.item())) if meta_raw is not None else {}
    return FoldData(seed=entry.seed, fold=entry.fold, path=entry.path, meta=meta, arrays=arrays)


def window_table(fold: FoldData, feature: str = "fusion") -> pd.DataFrame:
    """把一个折的某个特征整理成窗口表（``WINDOW_COLUMNS``）。"""
    if not fold.has(feature):
        raise KeyError(f"feature '{feature}' not present in {fold.path}")
    array = fold.arrays[feature]
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    if len(array) != fold.n_windows:
        raise ValueError(f"feature '{feature}' length {len(array)} != n_windows {fold.n_windows}")
    frame = pd.DataFrame(
        {
            "recording_id": fold.arrays["recording_id"].astype(str),
            "subject_id": fold.arrays["subject_id"].astype(str),
            "task_type": fold.arrays["task_type"].astype(str),
            "label": fold.arrays["label"].astype(int),
            "window_idx": fold.arrays["window_idx"].astype(int),
            "feature": list(array.astype(np.float32)),
        }
    )
    if "window_start_frame" in fold.arrays:
        frame["window_start_frame"] = fold.arrays["window_start_frame"].astype(int)
    return frame


def iter_folds(
    cache_root: str | Path,
    seeds: Sequence[int] | None = None,
    folds: Sequence[str] | None = None,
    features: Sequence[str] = ("fusion",),
    model_tag: str | None = None,
) -> Iterator[tuple[CacheEntry, FoldData]]:
    """逐折产出 (条目, 折数据)。"""
    for entry in discover(cache_root, seeds=seeds, folds=folds, model_tag=model_tag):
        yield entry, load_fold(entry, features=features)


def recording_meta(fold: FoldData) -> pd.DataFrame:
    """录像级元数据表（由 ``meta_json`` 中的 ``recordings`` 列表展开）。"""
    records = fold.meta.get("recordings") or []
    if not records:
        return pd.DataFrame(columns=["recording_id", "subject_id", "task_type", "label"])
    return pd.DataFrame(records)


def cache_overview(cache_root: str | Path, seeds: Sequence[int] | None = None) -> pd.DataFrame:
    """缓存清单：每个文件的种子、折、窗口数、可用特征。"""
    rows = []
    for entry in discover(cache_root, seeds=seeds):
        with np.load(entry.path, allow_pickle=False) as data:
            keys = set(data.files)
            n_windows = int(len(data["recording_id"])) if "recording_id" in keys else 0
            available = [key for key in FEATURE_KEYS if key in keys]
        rows.append(
            {
                "model_tag": entry.model_tag,
                "seed": entry.seed,
                "fold": entry.fold,
                "n_windows": n_windows,
                "features": ",".join(available),
                "path": str(entry.path),
            }
        )
    return pd.DataFrame(rows)


def validate_columns(frame: pd.DataFrame) -> None:
    """确认窗口表包含必需列。"""
    missing = set(WINDOW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"window table missing columns: {sorted(missing)}")
