"""合成验证的数据生成与协议评估（纯 numpy / pandas，不依赖模型代码）。

用途
----
构造身份结构与条件位移已知的表征，检验审计协议能否：

1. 恢复注入的身份残留强度（检出限、假阳性率）；
2. 区分“身份信息不存在”与“身份信息被条件位移遮蔽”；
3. 区分“录制级线性探针看不见”与“窗口级 / 更多样本能看见”。

生成模型
--------
每个被试 i、任务 t（easy/hard）、状态 s（alert/sleepy）的记录均值

    mu[i,t,s] = U[i] + T[i,s] + S[i,t] + shift_state * [s=sleepy] + shift_task * [t=hard]

- ``U[i]``：跨所有条件共享的身份码，同时出现在两条轴上；
- ``T[i,s]``：只随状态变化、跨任务不变的身份码，能在**任务轴**上迁移；
- ``S[i,t]``：只随任务变化、跨状态不变的身份码，能在**警觉轴**上迁移。

每个录像的窗口 = 记录均值 + 独立高斯噪声。录像级表征即窗口均值。
位移向量长度 = ``shift_ratio × 身份散布``，使合成数据的位移比 R = Δ / S_id
与真实缓存可比。
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .probes import ProbeSpec
from .protocols import (
    POOLED_PROTOCOLS,
    STATES,
    TASKS,
    RECORDING_COLUMNS,
    WINDOW_COLUMNS,
    protocol_axis,
    recording_table_from_windows,
)
from .stats import binomial_tail

TASK_LABELS: dict[str, int] = {"easy": 0, "hard": 1}
STATE_LABELS: dict[str, int] = {"alert": 0, "sleepy": 1}
SUBJECTS_IN_CELL: int = 4


@dataclass(frozen=True)
class SyntheticSpec:
    """合成数据的参数。

    Attributes:
        n_subjects: 被试数（类别数，机会水平 1 / n_subjects）。
        dim: 表征维度。
        n_windows: 每条录像的窗口数。
        shared_identity: 共享身份码强度。
        task_axis_identity: 能在任务轴迁移的身份码强度（对应 T[i,s]）。
        state_axis_identity: 能在警觉轴迁移的身份码强度（对应 S[i,t]）。
        state_shift_ratio: 警觉轴位移比 R_state = Δ_state / S_id。
        task_shift_ratio: 任务轴位移比 R_task = Δ_task / S_id。
        noise: 窗口级噪声标准差。
        seed: 随机种子。
    """

    n_subjects: int = 20
    dim: int = 16
    n_windows: int = 69
    shared_identity: float = 1.0
    task_axis_identity: float = 0.0
    state_axis_identity: float = 0.0
    state_shift_ratio: float = 2.66
    task_shift_ratio: float = 0.77
    noise: float = 1.0
    seed: int = 0

    def replace(self, **changes) -> "SyntheticSpec":
        return SyntheticSpec(**{**self.__dict__, **changes})


def _subject_ids(n_subjects: int) -> list[str]:
    return [f"{index + 1:02d}" for index in range(n_subjects)]


def _unit_vector(rng: np.random.Generator, dim: int) -> np.ndarray:
    vector = rng.normal(size=dim)
    norm = float(np.linalg.norm(vector))
    if norm <= 0:
        vector = np.zeros(dim)
        vector[0] = 1.0
        return vector
    return vector / norm


def _subject_spread(centroids: np.ndarray) -> float:
    diffs = centroids[:, None, :] - centroids[None, :, :]
    distances = np.linalg.norm(diffs, axis=-1)
    upper = np.triu_indices(len(centroids), k=1)
    return float(distances[upper].mean()) if len(upper[0]) else 0.0


def generate(spec: SyntheticSpec) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """生成一条合成数据集。

    Returns:
        (窗口表, 录像表, 元信息)。窗口表列见 ``WINDOW_COLUMNS``，录像表列见
        ``RECORDING_COLUMNS``；元信息含位移向量长度、身份散布等。
    """
    rng = np.random.default_rng(spec.seed)
    n = int(spec.n_subjects)
    dim = int(spec.dim)
    if n < 3:
        raise ValueError("n_subjects must be >= 3")
    if dim < 1:
        raise ValueError("dim must be >= 1")

    shared = rng.normal(size=(n, dim)) * float(spec.shared_identity)
    task_code = rng.normal(size=(n, 2, dim)) * float(spec.task_axis_identity)
    state_code = rng.normal(size=(n, 2, dim)) * float(spec.state_axis_identity)

    # 先算不含位移的单元均值，用于确定身份散布与位移长度
    base: dict[tuple[int, int, int], np.ndarray] = {}
    for index in range(n):
        for t_index in range(2):
            for s_index in range(2):
                base[(index, t_index, s_index)] = (
                    shared[index] + task_code[index, s_index] + state_code[index, t_index]
                )
    centroids = np.stack(
        [
            np.mean([base[(index, t, s)] for t in range(2) for s in range(2)], axis=0)
            for index in range(n)
        ],
        axis=0,
    )
    spread = _subject_spread(centroids)
    direction_state = _unit_vector(rng, dim)
    direction_task = _unit_vector(rng, dim)
    state_shift = direction_state * float(spec.state_shift_ratio) * spread
    task_shift = direction_task * float(spec.task_shift_ratio) * spread

    subjects = _subject_ids(n)
    window_rows: list[dict] = []
    for index in range(n):
        sid = subjects[index]
        for task in TASKS:
            t_index = TASK_LABELS[task]
            for state in STATES:
                s_index = STATE_LABELS[state]
                mean = (
                    base[(index, t_index, s_index)]
                    + state_shift * s_index
                    + task_shift * t_index
                )
                noise = rng.normal(size=(int(spec.n_windows), dim)) * float(spec.noise)
                windows = mean[None, :] + noise
                recording_id = f"{sid}_{task}_{state}"
                for window_index in range(int(spec.n_windows)):
                    window_rows.append(
                        {
                            "recording_id": recording_id,
                            "subject_id": sid,
                            "task_type": task,
                            "label": s_index,
                            "window_idx": window_index,
                            "feature": windows[window_index].astype(np.float32),
                        }
                    )
    windows_df = pd.DataFrame(window_rows, columns=list(WINDOW_COLUMNS))
    recording_df = recording_table_from_windows(windows_df)[list(RECORDING_COLUMNS)]
    meta = {
        "n_subjects": n,
        "dim": dim,
        "n_windows": int(spec.n_windows),
        "shared_identity": float(spec.shared_identity),
        "task_axis_identity": float(spec.task_axis_identity),
        "state_axis_identity": float(spec.state_axis_identity),
        "state_shift_ratio": float(spec.state_shift_ratio),
        "task_shift_ratio": float(spec.task_shift_ratio),
        "noise": float(spec.noise),
        "seed": int(spec.seed),
        "identity_spread": float(spread),
        "state_shift_norm": float(np.linalg.norm(state_shift)),
        "task_shift_norm": float(np.linalg.norm(task_shift)),
        "chance": 1.0 / n,
    }
    return windows_df, recording_df, meta


def detection_threshold(n_test: int, n_classes: int, alpha: float = 0.05) -> float:
    """单侧二项检验在 ``alpha`` 下的最小可检出准确率（准确率阈值）。"""
    chance = 1.0 / n_classes
    for correct in range(1, n_test + 1):
        if binomial_tail(correct, n_test, chance, "greater") < alpha:
            return correct / n_test
    return 1.0


def _axis_means(results: dict[str, dict]) -> dict[str, float]:
    by_axis: dict[str, list[float]] = {"state": [], "task": []}
    for protocol in POOLED_PROTOCOLS:
        result = results.get(protocol.name)
        if result is not None:
            by_axis[protocol.axis].append(float(result["accuracy"]))
    return {axis: float(np.mean(values)) for axis, values in by_axis.items() if values}


def evaluate_axis(
    recording_df: pd.DataFrame,
    *,
    alignment: str = "none",
    seed: int = 0,
) -> dict[str, float]:
    """在四种混合协议上评估一条轴的身份准确率（录像级）。"""
    from .pipeline import run_aligned_protocol

    spec = ProbeSpec()
    results = {}
    for protocol in POOLED_PROTOCOLS:
        results[protocol.name] = run_aligned_protocol(
            recording_df, protocol, spec, alignment, seed=seed, lda_axis=protocol.axis
        )
    return _axis_means(results)


def evaluate_axis_window(
    recording_df: pd.DataFrame,
    windows_df: pd.DataFrame,
    *,
    seed: int = 0,
    k_shot: int | None = None,
) -> dict[str, float]:
    """窗口级探针（录像级聚合）下的两条轴准确率。"""
    from .pipeline import run_pooled

    spec = ProbeSpec(level="window", k_shot=k_shot)
    results = {
        result["protocol"]: result
        for result in run_pooled(recording_df, spec, seed=seed, window_df=windows_df)
    }
    return _axis_means(results)


def axis_counts(accuracy: float, n_test: int) -> int:
    """把平均准确率换算成正确个数（用于二项检验）。"""
    return int(round(float(accuracy) * int(n_test)))


def json_dumps(value) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2)
