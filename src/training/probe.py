"""录像级身份线性探针（recording-level identity probe）的核心工具。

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

本模块只包含与模型无关的纯函数，便于单元测试；checkpoint 加载、特征
提取和 LOSO 调度在 ``scripts/identity_probe.py`` 中。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class ProbeProtocol:
    """一种跨条件身份探针划分。"""

    name: str
    train_condition: str
    test_condition: str


#: 四种跨条件划分；两侧录像不同，但包含同一批训练侧被试。
PROTOCOLS: tuple[ProbeProtocol, ...] = (
    ProbeProtocol("alert_to_sleepy", "alert", "sleepy"),
    ProbeProtocol("sleepy_to_alert", "sleepy", "alert"),
    ProbeProtocol("easy_to_hard", "easy", "hard"),
    ProbeProtocol("hard_to_easy", "hard", "easy"),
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
        labels: 每个窗口的疲劳标签（0=alert, 1=sleepy）。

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


def evaluate_protocol(
    recording_df: pd.DataFrame,
    protocol: ProbeProtocol,
    seed: int = 0,
) -> dict:
    """按一种跨条件协议训练/测试身份探针，返回录像级准确率及规模统计。

    严格要求训练侧与测试侧包含**完全相同**的被试集合，且每个训练被试
    至少有一条训练录像（否则该身份类无法被学习）。
    """
    if recording_df.empty:
        raise ValueError("recording_df is empty")
    required = {"recording_id", "subject_id", "task_type", "label", "feature"}
    missing_cols = required - set(recording_df.columns)
    if missing_cols:
        raise ValueError(f"recording_df missing columns: {sorted(missing_cols)}")

    train_mask = CONDITIONS[protocol.train_condition](recording_df)
    test_mask = CONDITIONS[protocol.test_condition](recording_df)
    train_df = recording_df.loc[train_mask]
    test_df = recording_df.loc[test_mask]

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

    train_labels = train_df["subject_id"].astype(str).to_numpy()
    test_labels = test_df["subject_id"].astype(str).to_numpy()
    class_counts = pd.Series(train_labels).value_counts()
    missing_classes = sorted(train_subjects - set(class_counts.index))
    if missing_classes:
        raise ValueError(
            f"protocol '{protocol.name}' has no training recordings for: {missing_classes}"
        )
    n_classes = len(train_subjects)
    if n_classes < 2:
        raise ValueError(
            f"protocol '{protocol.name}' needs at least 2 identities; got {n_classes}"
        )
    expected_per_side = 2 * n_classes
    if len(train_df) != expected_per_side or len(test_df) != expected_per_side:
        raise ValueError(
            f"protocol '{protocol.name}' expects 2 recordings per subject on each side "
            f"({expected_per_side} total); got train={len(train_df)}, test={len(test_df)}"
        )

    x_train = np.stack(train_df["feature"].to_numpy(), axis=0)
    x_test = np.stack(test_df["feature"].to_numpy(), axis=0)
    scaler, clf = fit_probe(x_train, train_labels, seed=seed)
    predictions = clf.predict(scaler.transform(np.asarray(x_test, dtype=np.float64)))
    accuracy = float(np.mean(predictions == test_labels))

    return {
        "protocol": protocol.name,
        "train_condition": protocol.train_condition,
        "test_condition": protocol.test_condition,
        "n_train_recordings": int(len(train_df)),
        "n_test_recordings": int(len(test_df)),
        "n_train_subjects": int(n_classes),
        "n_test_subjects": int(len(test_subjects)),
        "n_classes": int(n_classes),
        "min_train_recordings_per_class": int(class_counts.min()),
        "chance_accuracy": float(1.0 / n_classes),
        "accuracy": accuracy,
    }
