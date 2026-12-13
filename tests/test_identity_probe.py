"""录像级身份线性探针的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.probe import (  # noqa: E402
    PROTOCOLS,
    average_recording_features,
    evaluate_protocol,
    fit_probe,
)


def _make_recording_table(n_subjects: int = 19, feature_dim: int = 8, seed: int = 0) -> pd.DataFrame:
    """合成 19 人 × 4 条录像；身份信号远强于条件偏移。"""
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0.0, 1.0, size=(n_subjects, feature_dim))
    condition_offsets = {
        ("easy", 0): rng.normal(0.0, 0.05, size=feature_dim),
        ("easy", 1): rng.normal(0.0, 0.05, size=feature_dim),
        ("hard", 0): rng.normal(0.0, 0.05, size=feature_dim),
        ("hard", 1): rng.normal(0.0, 0.05, size=feature_dim),
    }

    rows = []
    for subject_idx in range(n_subjects):
        for (task_type, label), offset in condition_offsets.items():
            feature = (
                centroids[subject_idx]
                + offset
                + rng.normal(0.0, 0.01, size=feature_dim)
            ).astype(np.float32)
            rows.append(
                {
                    "recording_id": f"s{subject_idx:02d}_{task_type}_{'alert' if label == 0 else 'sleepy'}",
                    "subject_id": f"s{subject_idx:02d}",
                    "task_type": task_type,
                    "label": label,
                    "n_windows": 5,
                    "feature": feature,
                }
            )
    return pd.DataFrame(rows)


def test_average_recording_features_groups_and_averages() -> None:
    features = np.asarray(
        [
            [1.0, 0.0],
            [3.0, 2.0],
            [5.0, 4.0],
            [7.0, 6.0],
        ],
        dtype=np.float32,
    )
    recording_ids = ["rec_a", "rec_a", "rec_b", "rec_b"]
    subject_ids = ["s1", "s1", "s2", "s2"]
    task_types = ["easy", "easy", "hard", "hard"]
    labels = [0, 0, 1, 1]

    table = average_recording_features(
        features, recording_ids, subject_ids, task_types, labels,
    )

    assert len(table) == 2
    assert list(table["recording_id"]) == ["rec_a", "rec_b"]
    np.testing.assert_allclose(table.loc[0, "feature"], [2.0, 1.0])
    np.testing.assert_allclose(table.loc[1, "feature"], [6.0, 5.0])
    assert table.loc[0, "n_windows"] == 2
    assert table.loc[1, "subject_id"] == "s2"
    assert table.loc[1, "task_type"] == "hard"
    assert table.loc[1, "label"] == 1


def test_average_recording_features_rejects_inconsistent_metadata() -> None:
    features = np.zeros((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="multiple subjects"):
        average_recording_features(
            features, ["r", "r"], ["s1", "s2"], ["easy", "easy"], [0, 0],
        )


def test_fit_probe_scaler_is_fitted_on_train_only() -> None:
    rng = np.random.default_rng(0)
    x_train = rng.normal(10.0, 2.0, size=(20, 4))
    y_train = np.asarray([f"s{i % 4}" for i in range(20)])
    scaler, _ = fit_probe(x_train, y_train)
    np.testing.assert_allclose(scaler.mean_, x_train.mean(axis=0), rtol=1e-7)
    np.testing.assert_allclose(scaler.scale_, x_train.std(axis=0), rtol=1e-7)


@pytest.mark.parametrize("protocol", PROTOCOLS, ids=[p.name for p in PROTOCOLS])
def test_evaluate_protocol_cross_condition_identity_is_high(protocol) -> None:
    table = _make_recording_table(n_subjects=19)
    result = evaluate_protocol(table, protocol, seed=0)

    assert result["n_classes"] == 19
    assert result["n_train_recordings"] == 38
    assert result["n_test_recordings"] == 38
    assert result["n_train_subjects"] == 19
    assert result["n_test_subjects"] == 19
    assert result["chance_accuracy"] == pytest.approx(1.0 / 19.0)
    assert result["accuracy"] > 0.9


def test_evaluate_protocol_rejects_different_participants() -> None:
    table = _make_recording_table(n_subjects=6)
    # 把 sleepy 侧的一个被试换掉，训练/测试被试集合不再一致
    sleepy = table["label"].to_numpy() == 1
    table.loc[table.index[sleepy][0], "subject_id"] = "outsider"

    with pytest.raises(ValueError, match="same participants"):
        evaluate_protocol(table, PROTOCOLS[0], seed=0)
