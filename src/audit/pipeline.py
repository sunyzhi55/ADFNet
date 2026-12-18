"""审计脚本共用的流程（模型无关）：读缓存 → 训练侧录像表 → 跑协议。

"训练侧"指该折状态模型见过的 19 名被试：闭集身份探针只在这些被试的
录像上训练与测试（与既有 ``identity_probe`` 产物一致）；留出被试的 4 条
录像也在缓存里，但只用于"见过 / 未见"这类额外分析。
"""

from __future__ import annotations

from typing import Iterator, Sequence

import numpy as np
import pandas as pd

from .cache import CacheEntry, FoldData, discover, load_fold, window_table
from .probes import ProbeSpec, run_protocol, run_recording_probe, run_window_probe
from .protocols import (
    CELL_PROTOCOLS,
    CELLS,
    POOLED_PROTOCOLS,
    Cell,
    cell_mask,
    half_split_masks,
    protocol_axis,
    recording_table_from_windows,
    split_protocol,
)


def heldout_subjects(fold: FoldData) -> set[str]:
    return {str(subject) for subject in (fold.meta.get("heldout_subjects") or [])}


def training_side(fold: FoldData, windows: pd.DataFrame) -> pd.DataFrame:
    """去掉留出被试的窗口（保持原有顺序）。"""
    heldout = heldout_subjects(fold)
    if not heldout:
        return windows.reset_index(drop=True)
    mask = ~windows["subject_id"].astype(str).isin(heldout)
    return windows.loc[mask].reset_index(drop=True)


def iter_fold_tables(
    cache_root: str,
    seeds: Sequence[int] | None = None,
    folds: Sequence[str] | None = None,
    *,
    feature: str = "fusion",
    model_tag: str | None = None,
    training_side_only: bool = True,
) -> Iterator[tuple[CacheEntry, FoldData, pd.DataFrame, pd.DataFrame]]:
    """逐折产出 (条目, 折数据, 窗口表, 录像表)。"""
    for entry in discover(cache_root, seeds=seeds, folds=folds, model_tag=model_tag):
        fold = load_fold(entry, features=(feature,))
        windows = window_table(fold, feature)
        if training_side_only:
            windows = training_side(fold, windows)
        yield entry, fold, windows, recording_table_from_windows(windows)


def with_run_info(result: dict, entry: CacheEntry, **extra) -> dict:
    """给探针结果补上种子 / 折 / 模型标签。"""
    result["seed"] = int(entry.seed)
    result["fold"] = entry.fold
    result["model_tag"] = entry.model_tag
    for key, value in extra.items():
        result[key] = value
    return result


def run_pooled(
    recording_df: pd.DataFrame,
    spec: ProbeSpec,
    *,
    seed: int = 0,
    window_df: pd.DataFrame | None = None,
    expected_per_subject: int | None = 2,
) -> list[dict]:
    """四种混合跨条件协议（顺序与 ``POOLED_PROTOCOLS`` 一致）。"""
    return [
        run_protocol(
            recording_df, protocol, spec, seed=seed,
            expected_per_subject=expected_per_subject, window_df=window_df,
        )
        for protocol in POOLED_PROTOCOLS
    ]


def run_cells(
    recording_df: pd.DataFrame,
    spec: ProbeSpec,
    *,
    seed: int = 0,
    window_df: pd.DataFrame | None = None,
) -> list[dict]:
    """12 个单元对协议（每人每侧 1 条；顺序与 ``CELL_PROTOCOLS`` 一致）。"""
    return [
        run_protocol(
            recording_df, protocol, spec, seed=seed,
            expected_per_subject=1, window_df=window_df,
        )
        for protocol in CELL_PROTOCOLS
    ]


def run_same_condition(
    windows: pd.DataFrame,
    spec: ProbeSpec,
    *,
    seed: int = 0,
    cells: Sequence[Cell] = CELLS,
) -> list[dict]:
    """同条件上界：每个单元内按时间前后半切分，双向各一次。

    训练与测试都在同一条录像内（不同时间段），因此衡量的是"同会话身份"，
    包含会话特异成分，是跨条件身份准确率的上界。
    """
    if spec.level != "window":
        raise ValueError("same-condition halves need a window-level probe")
    first, second = half_split_masks(windows)
    results: list[dict] = []
    for cell in cells:
        mask = cell_mask(windows, cell)
        for direction, (train_mask, test_mask) in (
            ("first_to_second", (first, second)),
            ("second_to_first", (second, first)),
        ):
            train_windows = windows.loc[mask & train_mask]
            test_windows = windows.loc[mask & test_mask]
            if train_windows.empty or test_windows.empty:
                continue
            result = run_window_probe(
                train_windows, test_windows, spec,
                protocol=f"same::{cell.name}::{direction}",
                axis="same_condition",
                seed=seed,
            )
            result["cell"] = cell.name
            result["direction"] = direction
            results.append(result)
    return results


def pooled_protocol_table(recording_df: pd.DataFrame) -> pd.DataFrame:
    """当前录像表上四种混合协议的规模（用于报告）。"""
    rows = []
    for protocol in POOLED_PROTOCOLS:
        train_df, test_df = split_protocol(recording_df, protocol, expected_per_subject=2)
        rows.append(
            {
                "protocol": protocol.name,
                "axis": protocol_axis(protocol),
                "n_train": len(train_df),
                "n_test": len(test_df),
                "n_classes": int(train_df["subject_id"].nunique()),
            }
        )
    return pd.DataFrame(rows)


def recording_features(recording_df: pd.DataFrame) -> np.ndarray:
    """录像表 -> 特征矩阵。"""
    return np.stack(recording_df["feature"].to_numpy(), axis=0)


def replace_features(recording_df: pd.DataFrame, features: np.ndarray) -> pd.DataFrame:
    """返回替换了 ``feature`` 列的录像表副本（保持行序）。"""
    out = recording_df.copy()
    out["feature"] = list(np.asarray(features, dtype=np.float32))
    return out


def aligned_recording_tables(
    recording_df: pd.DataFrame,
    protocol,
    alignment: str,
    *,
    lda_axis: str | None = None,
    shrinkage: float = 0.1,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按协议切分后，对训练 / 测试特征施加对齐变换。

    ``lda`` 需要 ``lda_axis``（``state`` / ``task``）：判别方向在训练侧被试
    的两种条件录像上拟合，只用条件标签。
    """
    from .alignment import apply_alignment

    train_df, test_df = split_protocol(recording_df, protocol, expected_per_subject=2)
    x_train = recording_features(train_df)
    x_test = recording_features(test_df)
    lda_x = lda_y = None
    if alignment == "lda":
        if lda_axis is None:
            raise ValueError("lda alignment needs lda_axis")
        from .alignment import axis_conditions

        cond_a, cond_b = axis_conditions(lda_axis)
        from .protocols import condition_mask

        mask_a = condition_mask(recording_df, cond_a)
        mask_b = condition_mask(recording_df, cond_b)
        lda_x = np.concatenate(
            [
                recording_features(recording_df.loc[mask_a]),
                recording_features(recording_df.loc[mask_b]),
            ],
            axis=0,
        )
        lda_y = np.concatenate(
            [
                np.zeros(int(mask_a.sum()), dtype=int),
                np.ones(int(mask_b.sum()), dtype=int),
            ]
        )
    a_train, a_test = apply_alignment(
        alignment, x_train, x_test,
        lda_fit_x=lda_x, lda_fit_y=lda_y, shrinkage=shrinkage,
    )
    return replace_features(train_df, a_train), replace_features(test_df, a_test)


def run_aligned_protocol(
    recording_df: pd.DataFrame,
    protocol,
    spec: ProbeSpec,
    alignment: str,
    *,
    seed: int = 0,
    lda_axis: str | None = None,
    shrinkage: float = 0.1,
) -> dict:
    """对齐后跑一个录像级协议。"""
    if spec.level != "recording":
        raise ValueError("aligned protocols are recording-level")
    train_df, test_df = aligned_recording_tables(
        recording_df, protocol, alignment, lda_axis=lda_axis, shrinkage=shrinkage,
    )
    result = run_recording_probe(
        train_df, test_df, spec,
        protocol=protocol.name, axis=protocol_axis(protocol), seed=seed,
    )
    result["alignment"] = alignment
    return result
