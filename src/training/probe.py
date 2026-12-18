"""录像级身份线性探针（recording-level identity probe）的兼容入口。

实验协议
--------
1. 冻结已训练好的状态识别模型，只把 ``fusion_feature`` 当作表征；
2. 每条录像内的所有窗口特征取平均，得到该录像的一个特征向量；
3. 只用当前 LOSO 折的 19 名训练侧被试（19 类身份分类），外层留出被试
   不参与探针的训练或测试；
4. 四种跨条件划分，每种划分用 38 条录像训练、另外 38 条录像测试；
5. 标准化器（StandardScaler）只在探针训练录像上拟合，随后训练
   类别平衡、L2 正则化的逻辑回归（``C=1``，最多 3000 次迭代）；
6. 以录像级身份准确率为指标，随机机会水平为 ``1 / n_subjects``。

实现说明
--------
协议与探针的正式实现已迁移到模型无关的 ``audit`` 子包
（``audit.protocols`` / ``audit.probes``）。本模块保留原有函数签名、
返回键与报错信息，既有脚本（``scripts/identity_probe.py``）与测试无需改动；
``evaluate_protocol`` 内部委托给 ``audit``。``average_recording_features``
与 ``fit_probe`` 保留为旧管线的辅助函数，语义与 ``audit`` 中的对应实现一致。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from audit.probes import ProbeSpec, run_recording_probe
from audit.protocols import (
    POOLED_PROTOCOLS,
    POOLED_PROTOCOL_BY_NAME,
    AxisProtocol,
    split_protocol,
)


@dataclass(frozen=True)
class ProbeProtocol:
    """一种跨条件身份探针划分。"""

    name: str
    train_condition: str
    test_condition: str


#: 四种跨条件划分；两侧录像不同，但包含同一批训练侧被试。
PROTOCOLS: tuple[ProbeProtocol, ...] = tuple(
    ProbeProtocol(p.name, p.train_condition, p.test_condition) for p in POOLED_PROTOCOLS
)

#: 条件名 -> 录像级 DataFrame 上的布尔掩码。
CONDITIONS: dict[str, Callable[[pd.DataFrame], np.ndarray]] = {
    "alert": lambda df: df["label"].to_numpy() == 0,
    "sleepy": lambda df: df["label"].to_numpy() == 1,
    "easy": lambda df: df["task_type"].to_numpy() == "easy",
    "hard": lambda df: df["task_type"].to_numpy() == "hard",
}


def average_recording_features(
    features: np.ndarray,
    recording_ids: Sequence[str],
    subject_ids: Sequence[str],
    task_types: Sequence[str],
    labels: Sequence[int],
) -> pd.DataFrame:
    """把窗口级特征按录像求平均，返回每条录像一行。

    Args:
        features: ``[n_windows, feat_dim]`` 的窗口级表征。
        recording_ids: 每个窗口所属录像的路径/ID。
        subject_ids: 每个窗口所属被试 ID。
        task_types: 每个窗口所属任务类型（easy / hard）。
        labels: 每个窗口所属的疲劳标签（0=alert, 1=sleepy）。

    Returns:
        DataFrame，列包括 ``recording_id``、``subject_id``、``task_type``、
        ``label``、``n_windows``、``feature``（object 列，元素为 1-D ndarray）。
    """
    features = np.asarray(features, dtype=np.float32)
    if features.ndim != 2:
        raise ValueError(f"features must be 2-D [n_windows, feat_dim]; got {features.shape}")
    n = features.shape[0]
    for name, values in (
        ("recording_ids", recording_ids),
        ("subject_ids", subject_ids),
        ("task_types", task_types),
        ("labels", labels),
    ):
        if len(values) != n:
            raise ValueError(f"{name} length {len(values)} != n_windows {n}")

    groups: dict[str, dict] = {}
    order: list[str] = []
    for feature, rec_id, subject_id, task_type, label in zip(
        features, recording_ids, subject_ids, task_types, labels,
    ):
        key = str(rec_id)
        if key not in groups:
            groups[key] = {
                "subject_id": str(subject_id),
                "task_type": str(task_type).lower(),
                "label": int(label),
                "vectors": [],
            }
            order.append(key)
        group = groups[key]
        if group["subject_id"] != str(subject_id):
            raise ValueError(
                f"recording '{key}' is associated with multiple subjects: "
                f"{group['subject_id']} vs {subject_id}"
            )
        if group["task_type"] != str(task_type).lower() or group["label"] != int(label):
            raise ValueError(
                f"recording '{key}' has inconsistent condition/label across windows"
            )
        group["vectors"].append(feature)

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
    return pd.DataFrame(rows)


def fit_probe(
    train_features: np.ndarray,
    train_labels: Sequence,
    seed: int = 0,
) -> tuple[StandardScaler, LogisticRegression]:
    """在训练录像上拟合 StandardScaler + 类别平衡 L2 逻辑回归。

    标准化器只接触 ``train_features``，测试录像仅在预测时变换。
    """
    x_train = np.asarray(train_features, dtype=np.float64)
    y_train = np.asarray(train_labels)
    if x_train.ndim != 2:
        raise ValueError(f"train_features must be 2-D; got {x_train.shape}")
    if len(x_train) != len(y_train):
        raise ValueError("train_features and train_labels length mismatch")

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_train)
    clf = LogisticRegression(
        C=1.0,
        penalty="l2",
        solver="lbfgs",
        max_iter=3000,
        class_weight="balanced",
        random_state=seed,
    )
    clf.fit(x_scaled, y_train)
    return scaler, clf


def _as_axis_protocol(protocol: ProbeProtocol) -> AxisProtocol:
    known = POOLED_PROTOCOL_BY_NAME.get(protocol.name)
    if known is not None:
        return known
    return AxisProtocol(protocol.name, protocol.train_condition, protocol.test_condition)


def evaluate_protocol(
    recording_df: pd.DataFrame,
    protocol: ProbeProtocol,
    seed: int = 0,
) -> dict:
    """按一种跨条件协议训练/测试身份探针，返回录像级准确率及规模统计。

    严格要求训练侧与测试侧包含**完全相同**的被试集合，且每个训练被试
    至少有一条训练录像（否则该身份类无法被学习）；本入口进一步要求每侧
    每人恰好 2 条录像（38 / 38），与旧版一致。
    """
    if recording_df.empty:
        raise ValueError("recording_df is empty")
    required = {"recording_id", "subject_id", "task_type", "label", "feature"}
    missing_cols = required - set(recording_df.columns)
    if missing_cols:
        raise ValueError(f"recording_df missing columns: {sorted(missing_cols)}")

    axis_protocol = _as_axis_protocol(protocol)
    train_df, test_df = split_protocol(
        recording_df, axis_protocol, expected_per_subject=2,
    )
    result = run_recording_probe(
        train_df,
        test_df,
        ProbeSpec(seed=int(seed)),
        protocol=protocol.name,
        axis=axis_protocol.axis,
        seed=int(seed),
    )
    class_counts = train_df["subject_id"].astype(str).value_counts()

    return {
        "protocol": protocol.name,
        "train_condition": protocol.train_condition,
        "test_condition": protocol.test_condition,
        "n_train_recordings": int(len(train_df)),
        "n_test_recordings": int(len(test_df)),
        "n_train_subjects": int(result["n_classes"]),
        "n_test_subjects": int(test_df["subject_id"].astype(str).nunique()),
        "n_classes": int(result["n_classes"]),
        "min_train_recordings_per_class": int(class_counts.min()),
        "chance_accuracy": float(result["chance"]),
        "accuracy": float(result["accuracy"]),
    }
