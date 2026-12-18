"""特征族的公共工具：录像键、特征表、帧轴、缺失填充、窗口起点。

特征表（feature table）把每条录像表示成 ``[n_frames, C]`` 的逐帧数组，
并记录每一行对应的原始视频帧号 ``frame_idx``。所有特征族都映射到
**同一条帧轴**（jsonl 的行序与 ``frame_idx``），因此各族切出的窗口
（256 帧 / 步长 128）完全一致，可以喂给同一个网络、同一套折。

本模块只依赖 numpy / pandas / 标准库。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

STATE_FROM_LABEL: dict[int, str] = {0: "alert", 1: "sleepy"}
LABEL_FROM_STATE: dict[str, int] = {"alert": 0, "sleep": 1, "sleepy": 1}


def normalize_subject_id(value) -> str:
    """被试 id 统一成两位字符串：``1`` / ``"1"`` / ``"01"`` -> ``"01"``。"""
    text = str(value).strip()
    return text.zfill(2) if text.isdigit() else text


def recording_key(subject_id, task_type: str, label: int) -> str:
    """录像键：``{被试}_{任务}_{状态}``，例如 ``01_easy_alert``。"""
    state = STATE_FROM_LABEL.get(int(label))
    if state is None:
        raise ValueError(f"label must be 0 (alert) or 1 (sleepy); got {label!r}")
    task = str(task_type).lower()
    if task not in ("easy", "hard"):
        raise ValueError(f"task_type must be 'easy' or 'hard'; got {task_type!r}")
    return f"{normalize_subject_id(subject_id)}_{task}_{state}"


def parse_recording_key(key: str) -> tuple[str, str, int]:
    """``01_easy_alert`` -> ``("01", "easy", 0)``。"""
    parts = str(key).split("_")
    if len(parts) != 3:
        raise ValueError(f"invalid recording key: {key!r}")
    subject, task, state = parts
    if state not in LABEL_FROM_STATE:
        raise ValueError(f"invalid state in recording key: {key!r}")
    return normalize_subject_id(subject), task.lower(), LABEL_FROM_STATE[state]


@dataclass
class FeatureTable:
    """一条录像的逐帧特征。"""

    X: np.ndarray
    frame_idx: np.ndarray
    feature_names: list[str]
    missing_rate: float = 0.0
    source: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.frame_idx = np.asarray(self.frame_idx, dtype=np.int64).reshape(-1)
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2-D [n_frames, C]; got {self.X.shape}")
        if len(self.X) != len(self.frame_idx):
            raise ValueError(
                f"X has {len(self.X)} rows but frame_idx has {len(self.frame_idx)}"
            )
        if len(self.feature_names) != self.X.shape[1]:
            raise ValueError(
                f"feature_names has {len(self.feature_names)} entries for "
                f"{self.X.shape[1]} channels"
            )

    @property
    def n_frames(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    def drop_constant_nan_columns(self) -> "FeatureTable":
        """去掉整条录像都是 NaN 的列（例如该录像没有 35 点关键点时的尾部维度）。"""
        keep = ~np.all(np.isnan(self.X), axis=0)
        if bool(keep.all()):
            return self
        names = [name for name, flag in zip(self.feature_names, keep) if flag]
        return FeatureTable(
            X=self.X[:, keep],
            frame_idx=self.frame_idx,
            feature_names=names,
            missing_rate=self.missing_rate,
            source=self.source,
            extra=dict(self.extra, dropped_columns=int((~keep).sum())),
        )


def save_table(path: str | Path, table: FeatureTable) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        X=table.X.astype(np.float32),
        frame_idx=table.frame_idx.astype(np.int64),
        feature_names=np.array(table.feature_names, dtype=object).astype(str),
        missing_rate=np.array(float(table.missing_rate)),
        source=np.array(str(table.source)),
        extra_json=np.array(json.dumps(table.extra, ensure_ascii=False)),
    )
    return target


def load_table(path: str | Path) -> FeatureTable:
    with np.load(Path(path), allow_pickle=False) as data:
        return FeatureTable(
            X=np.asarray(data["X"], dtype=np.float32),
            frame_idx=np.asarray(data["frame_idx"], dtype=np.int64),
            feature_names=[str(name) for name in data["feature_names"].tolist()],
            missing_rate=float(data["missing_rate"]) if "missing_rate" in data.files else 0.0,
            source=str(data["source"]) if "source" in data.files else "",
            extra=json.loads(str(data["extra_json"].item())) if "extra_json" in data.files else {},
        )


# ── 帧轴 ──────────────────────────────────────────────────────────────


def window_starts(
    n_frames: int,
    window_size: int = 256,
    stride: int = 128,
    start: int = 0,
) -> np.ndarray:
    """与 ``ADFWindowDataset`` 完全一致的窗口起点。"""
    if window_size <= 0 or stride <= 0:
        raise ValueError("window_size and stride must be positive")
    return np.arange(int(start), int(n_frames) - int(window_size) + 1, int(stride), dtype=np.int64)


def frame_idx_from_records(records: Sequence[dict]) -> np.ndarray:
    """从 jsonl 记录取 ``frame_idx``；缺失时退化为行号。"""
    values = []
    fallback = False
    for position, record in enumerate(records):
        raw = record.get("frame_idx")
        try:
            values.append(int(raw))
        except (TypeError, ValueError):
            fallback = True
            values.append(position)
    if fallback:
        return np.arange(len(records), dtype=np.int64)
    return np.asarray(values, dtype=np.int64)


def gaps_in_frame_idx(frame_idx: np.ndarray) -> int:
    """帧号不连续（跳帧）的次数。"""
    idx = np.asarray(frame_idx, dtype=np.int64).reshape(-1)
    if len(idx) < 2:
        return 0
    return int(np.sum(np.diff(idx) != 1))


def upsample_bins(values: np.ndarray, step: int, n_frames: int, offset: int = 0) -> np.ndarray:
    """把按 ``step`` 帧分箱的数组铺到逐帧：帧 f 取 ``floor((f + offset) / step)`` 箱。"""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    if step <= 0:
        raise ValueError("step must be positive")
    bins = (np.arange(int(n_frames), dtype=np.int64) + int(offset)) // int(step)
    bins = np.clip(bins, 0, len(values) - 1)
    return values[bins]


def gather_by_frame_idx(
    values: np.ndarray,
    frame_idx: np.ndarray,
    step: int,
    offset: int = 0,
) -> np.ndarray:
    """按原始视频帧号取箱：``values[floor((frame_idx + offset) / step)]``。"""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(-1, 1)
    bins = (np.asarray(frame_idx, dtype=np.int64) + int(offset)) // int(step)
    bins = np.clip(bins, 0, len(values) - 1)
    return values[bins]


# ── 缺失处理 ──────────────────────────────────────────────────────────


def fill_missing(X: np.ndarray, *, method: str = "linear") -> tuple[np.ndarray, float]:
    """沿时间插值填充 NaN，返回 (填充后的数组, 缺失率)。

    先按列做线性插值；列首尾仍为 NaN 的用该列均值，全 NaN 的列填 0。
    缺失率按元素计。
    """
    X = np.asarray(X, dtype=np.float64).copy()
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    total = X.size
    missing = int(np.isnan(X).sum())
    if total == 0:
        return X.astype(np.float32), 0.0
    if missing == 0:
        return X.astype(np.float32), 0.0
    if method == "zero":
        return np.nan_to_num(X, nan=0.0).astype(np.float32), missing / total

    n = X.shape[0]
    positions = np.arange(n, dtype=np.float64)
    for column in range(X.shape[1]):
        col = X[:, column]
        nan_mask = np.isnan(col)
        if not nan_mask.any():
            continue
        valid = ~nan_mask
        if not valid.any():
            X[:, column] = 0.0
            continue
        col[nan_mask] = np.interp(positions[nan_mask], positions[valid], col[valid])
        X[:, column] = col
    return X.astype(np.float32), missing / total


def safe_float(value, default: float = float("nan")) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return result if math.isfinite(result) else default


def parse_xy(value) -> tuple[float, float] | None:
    """把 ``[x, y]`` / ``"[[x, y]]"`` / ``[[x, y]]`` 解析成 (x, y)。"""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            try:
                import ast

                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
    if isinstance(value, dict):
        if "x" in value and "y" in value:
            return safe_float(value["x"]), safe_float(value["y"])
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(v, (int, float, str)) for v in value):
            return safe_float(value[0]), safe_float(value[1])
        if len(value) >= 1 and isinstance(value[0], (list, tuple)) and len(value[0]) >= 2:
            return safe_float(value[0][0]), safe_float(value[0][1])
    return None


def parse_points(value) -> list[tuple[float, float]]:
    """把关键点字段解析成 [(x, y), ...]，兼容字符串编码。"""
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
                import ast

                value = ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return []
    if not isinstance(value, (list, tuple)):
        return []
    points: list[tuple[float, float]] = []
    for item in value:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x, y = safe_float(item[0]), safe_float(item[1])
            if math.isfinite(x) and math.isfinite(y):
                points.append((x, y))
    return points


def index_summary(tables: dict[str, FeatureTable]) -> list[dict]:
    """把一组特征表整理成 index.json 的记录列表。"""
    rows = []
    for key in sorted(tables):
        table = tables[key]
        subject, task, label = parse_recording_key(key)
        rows.append(
            {
                "recording_id": key,
                "subject_id": subject,
                "task_type": task,
                "label": label,
                "n_frames": table.n_frames,
                "n_channels": table.n_channels,
                "missing_rate": round(float(table.missing_rate), 6),
                "n_frame_gaps": gaps_in_frame_idx(table.frame_idx),
                "source": table.source,
                **table.extra,
            }
        )
    return rows


def write_index(path: str | Path, rows: Iterable[dict], extra: dict | None = None) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {"recordings": list(rows)}
    if extra:
        payload.update(extra)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return target


def read_index(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def default_jsonl_root(repo_root: str | Path) -> str | None:
    """读取 ``<repo_root>/configs/default.yaml`` 的 ``data.root``；读不到时返回 ``None``。"""
    config_path = Path(repo_root) / "configs" / "default.yaml"
    if not config_path.exists():
        return None
    try:
        import yaml
    except ImportError:
        return None
    with config_path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return (cfg.get("data") or {}).get("root")
