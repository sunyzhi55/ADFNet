"""审计协议：把"不变性"分解到条件单元与条件轴上。

本模块只依赖 numpy / pandas，不依赖 ADFNet 的模型代码。

约定
----
录像表（recording table）：每条录像一行，列为
``recording_id, subject_id, task_type, label, n_windows, feature``，
其中 ``feature`` 是 object 列，元素为 1-D ndarray（录像级表征）。

窗口表（window table）：每个窗口一行，列为
``recording_id, subject_id, task_type, label, window_idx, feature``。

条件单元（cell）：``easy/hard × alert/sleepy``。标签 0 = alert，1 = sleepy。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

TASKS: tuple[str, ...] = ("easy", "hard")
STATES: tuple[str, ...] = ("alert", "sleepy")
STATE_LABELS: dict[str, int] = {"alert": 0, "sleepy": 1}
LABEL_STATES: dict[int, str] = {0: "alert", 1: "sleepy"}
CONDITIONS: tuple[str, ...] = ("alert", "sleepy", "easy", "hard")

RECORDING_COLUMNS: tuple[str, ...] = (
    "recording_id", "subject_id", "task_type", "label", "n_windows", "feature",
)
WINDOW_COLUMNS: tuple[str, ...] = (
    "recording_id", "subject_id", "task_type", "label", "window_idx", "feature",
)


# ── 条件单元 ──────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Cell:
    """一个条件单元：任务难度 × 状态。"""

    task: str
    state: str

    def __post_init__(self) -> None:
        if self.task not in TASKS:
            raise ValueError(f"unknown task: {self.task!r}")
        if self.state not in STATES:
            raise ValueError(f"unknown state: {self.state!r}")

    @property
    def name(self) -> str:
        return f"{self.task}_{self.state}"

    @property
    def label(self) -> int:
        return STATE_LABELS[self.state]

    @classmethod
    def parse(cls, name: str) -> "Cell":
        task, _, state = str(name).lower().partition("_")
        return cls(task, state)


CELLS: tuple[Cell, ...] = (
    Cell("easy", "alert"),
    Cell("easy", "sleepy"),
    Cell("hard", "alert"),
    Cell("hard", "sleepy"),
)
CELL_BY_NAME: dict[str, Cell] = {cell.name: cell for cell in CELLS}


def condition_mask(df: pd.DataFrame, condition: str) -> np.ndarray:
    """条件名 -> 布尔掩码。``alert``/``sleepy`` 按标签，``easy``/``hard`` 按任务。"""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition: {condition!r}")
    if condition in STATES:
        return df["label"].to_numpy() == STATE_LABELS[condition]
    return df["task_type"].astype(str).str.lower().to_numpy() == condition


def cell_mask(df: pd.DataFrame, cell: Cell | str) -> np.ndarray:
    """单元 -> 布尔掩码（任务与状态同时满足）。"""
    if isinstance(cell, str):
        cell = Cell.parse(cell)
    return condition_mask(df, cell.task) & condition_mask(df, cell.state)


# ── 协议 ──────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class AxisProtocol:
    """混合跨条件协议：训练侧 / 测试侧各含两种录像（每人每侧 2 条）。

    与 ``src/training/probe.py`` 中的 ``ProbeProtocol`` 字段一致，
    因此 ``alert_to_sleepy`` 等名称可以与既有产物逐行对齐。
    """

    name: str
    train_condition: str
    test_condition: str

    @property
    def axis(self) -> str:
        return protocol_axis(self)


@dataclass(frozen=True)
class CellProtocol:
    """单元对协议：训练侧 / 测试侧各是一个单元（每人每侧 1 条）。"""

    name: str
    train_cell: Cell
    test_cell: Cell

    @property
    def axis(self) -> str:
        return protocol_axis(self)


Protocol = AxisProtocol | CellProtocol

POOLED_PROTOCOLS: tuple[AxisProtocol, ...] = (
    AxisProtocol("alert_to_sleepy", "alert", "sleepy"),
    AxisProtocol("sleepy_to_alert", "sleepy", "alert"),
    AxisProtocol("easy_to_hard", "easy", "hard"),
    AxisProtocol("hard_to_easy", "hard", "easy"),
)
POOLED_PROTOCOL_BY_NAME: dict[str, AxisProtocol] = {p.name: p for p in POOLED_PROTOCOLS}


def _cell_shift(train: Cell, test: Cell) -> str:
    task_changed = train.task != test.task
    state_changed = train.state != test.state
    if task_changed and state_changed:
        return "both"
    if task_changed:
        return "task"
    if state_changed:
        return "state"
    raise ValueError("train and test cells are identical")


def cell_protocols() -> tuple[CellProtocol, ...]:
    """12 个有序单元对（4 个单元两两不同）。"""
    protocols: list[CellProtocol] = []
    for train in CELLS:
        for test in CELLS:
            if train == test:
                continue
            shift = _cell_shift(train, test)
            protocols.append(
                CellProtocol(f"{train.name}__to__{test.name}", train, test)
            )
    return tuple(protocols)


CELL_PROTOCOLS: tuple[CellProtocol, ...] = cell_protocols()
CELL_PROTOCOL_BY_NAME: dict[str, CellProtocol] = {p.name: p for p in CELL_PROTOCOLS}


def protocol_axis(protocol: Protocol) -> str:
    """协议跨越的轴：``state`` / ``task`` / ``both``。"""
    if isinstance(protocol, AxisProtocol):
        sides = {protocol.train_condition, protocol.test_condition}
        if sides <= {"alert", "sleepy"}:
            return "state"
        if sides <= {"easy", "hard"}:
            return "task"
        return "both"
    return _cell_shift(protocol.train_cell, protocol.test_cell)


def protocol_masks(df: pd.DataFrame, protocol: Protocol) -> tuple[np.ndarray, np.ndarray]:
    """返回 (训练掩码, 测试掩码)。"""
    if isinstance(protocol, AxisProtocol):
        return (
            condition_mask(df, protocol.train_condition),
            condition_mask(df, protocol.test_condition),
        )
    return cell_mask(df, protocol.train_cell), cell_mask(df, protocol.test_cell)


def split_protocol(
    df: pd.DataFrame,
    protocol: Protocol,
    *,
    expected_per_subject: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按协议切分录像表，并校验闭集约束。

    闭集：训练侧与测试侧必须包含完全相同的被试集合，且每个被试在两侧
    至少各有一条录像。``expected_per_subject`` 非空时，强制每侧每人恰好
    该条数（与旧版 ``evaluate_protocol`` 的 2 条 / 侧一致）。
    """
    if df.empty:
        raise ValueError("recording table is empty")
    missing = set(RECORDING_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"recording table missing columns: {sorted(missing)}")

    train_mask, test_mask = protocol_masks(df, protocol)
    train_df = df.loc[train_mask]
    test_df = df.loc[test_mask]
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"protocol '{protocol.name}' has empty split: "
            f"train={len(train_df)}, test={len(test_df)}"
        )

    train_subjects = set(train_df["subject_id"].astype(str))
    test_subjects = set(test_df["subject_id"].astype(str))
    if train_subjects != test_subjects:
        raise ValueError(
            f"protocol '{protocol.name}' requires the same participants on both sides; "
            f"train-only={sorted(train_subjects - test_subjects)}, "
            f"test-only={sorted(test_subjects - train_subjects)}"
        )
    if len(train_subjects) < 2:
        raise ValueError(
            f"protocol '{protocol.name}' needs at least 2 identities; "
            f"got {len(train_subjects)}"
        )
    if expected_per_subject is not None:
        expected = expected_per_subject * len(train_subjects)
        if len(train_df) != expected or len(test_df) != expected:
            raise ValueError(
                f"protocol '{protocol.name}' expects {expected_per_subject} recordings "
                f"per subject on each side ({expected} total); "
                f"got train={len(train_df)}, test={len(test_df)}"
            )
    return train_df, test_df


# ── 表构建 ────────────────────────────────────────────────────────────


def _stack_features(values: Iterable) -> np.ndarray:
    arrays = [np.asarray(v, dtype=np.float32).reshape(-1) for v in values]
    if not arrays:
        raise ValueError("no feature vectors to stack")
    width = {a.shape[0] for a in arrays}
    if len(width) != 1:
        raise ValueError(f"inconsistent feature widths: {sorted(width)}")
    return np.stack(arrays, axis=0)


def recording_table_from_windows(
    window_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
) -> pd.DataFrame:
    """把窗口表按录像求平均，得到录像表（保持录像首次出现的顺序）。"""
    if window_df.empty:
        raise ValueError("window table is empty")
    required = {"recording_id", "subject_id", "task_type", "label", "window_idx", feature_col}
    missing = required - set(window_df.columns)
    if missing:
        raise ValueError(f"window table missing columns: {sorted(missing)}")

    order: list[str] = []
    groups: dict[str, dict] = {}
    for row in window_df.itertuples(index=False):
        key = str(getattr(row, "recording_id"))
        subject_id = str(getattr(row, "subject_id"))
        task_type = str(getattr(row, "task_type")).lower()
        label = int(getattr(row, "label"))
        vector = np.asarray(getattr(row, feature_col), dtype=np.float32).reshape(-1)
        if key not in groups:
            groups[key] = {
                "subject_id": subject_id,
                "task_type": task_type,
                "label": label,
                "vectors": [],
            }
            order.append(key)
        group = groups[key]
        if (
            group["subject_id"] != subject_id
            or group["task_type"] != task_type
            or group["label"] != label
        ):
            raise ValueError(
                f"recording '{key}' has inconsistent metadata across windows"
            )
        group["vectors"].append(vector)

    rows = []
    for key in order:
        group = groups[key]
        stacked = np.stack(group["vectors"], axis=0)
        rows.append(
            {
                "recording_id": key,
                "subject_id": group["subject_id"],
                "task_type": group["task_type"],
                "label": group["label"],
                "n_windows": len(group["vectors"]),
                "feature": stacked.mean(axis=0).astype(np.float32),
            }
        )
    return pd.DataFrame(rows, columns=list(RECORDING_COLUMNS))


def half_split_masks(window_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """按时间把每条录像的窗口切成前半 / 后半，返回两个布尔掩码。

    窗口按 ``window_idx`` 升序排列；奇数个窗口时多出的一个归后半。
    前后半不共享帧（同录像内窗口互不重叠时），用于"同条件上界"。
    """
    if window_df.empty:
        raise ValueError("window table is empty")
    if "window_idx" not in window_df.columns:
        raise ValueError("window table missing column: window_idx")

    first = np.zeros(len(window_df), dtype=bool)
    second = np.zeros(len(window_df), dtype=bool)
    for _, idx in window_df.groupby("recording_id", sort=False).indices.items():
        pos = np.asarray(idx, dtype=int)  # 位置索引，与 DataFrame 的 index 标签无关
        order = np.argsort(window_df["window_idx"].to_numpy()[pos], kind="stable")
        pos = pos[order]
        n = len(pos)
        if n < 2:
            raise ValueError(
                f"recording '{window_df['recording_id'].iloc[pos[0]]}' has {n} window(s); "
                "half split needs at least 2"
            )
        cut = n // 2
        first[pos[:cut]] = True
        second[pos[cut:]] = True
    return first, second


def cell_of_row(task_type: str, label: int) -> Cell:
    """(task_type, label) -> Cell。"""
    return Cell(str(task_type).lower(), LABEL_STATES[int(label)])


def cell_counts(df: pd.DataFrame) -> dict[str, int]:
    """每个单元的录像数（用于协议表的完整性检查）。"""
    counts: dict[str, int] = {}
    for cell in CELLS:
        counts[cell.name] = int(cell_mask(df, cell).sum())
    return counts


def subject_counts(df: pd.DataFrame) -> dict[str, int]:
    """每个被试的录像数。"""
    return df.groupby("subject_id").size().astype(int).to_dict()


def protocol_table(df: pd.DataFrame, protocols: Sequence[Protocol] | None = None) -> pd.DataFrame:
    """协议规模表：每个协议的训练 / 测试录像数、身份数、机会水平。"""
    if protocols is None:
        protocols = tuple(POOLED_PROTOCOLS) + CELL_PROTOCOLS
    rows = []
    for protocol in protocols:
        try:
            train_df, test_df = split_protocol(df, protocol)
        except ValueError as exc:
            rows.append(
                {
                    "protocol": protocol.name,
                    "axis": protocol_axis(protocol),
                    "n_train": 0,
                    "n_test": 0,
                    "n_classes": 0,
                    "chance": np.nan,
                    "error": str(exc),
                }
            )
            continue
        n_classes = train_df["subject_id"].nunique()
        rows.append(
            {
                "protocol": protocol.name,
                "axis": protocol_axis(protocol),
                "n_train": int(len(train_df)),
                "n_test": int(len(test_df)),
                "n_classes": int(n_classes),
                "chance": float(1.0 / n_classes),
                "error": "",
            }
        )
    return pd.DataFrame(rows)
