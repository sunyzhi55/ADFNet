"""合成验证模块（``src/audit/synthetic.py``）的单元测试。"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.synthetic import (  # noqa: E402
    SyntheticSpec,
    detection_threshold,
    generate,
)


def test_generate_shapes_and_columns() -> None:
    spec = SyntheticSpec(n_subjects=5, dim=6, n_windows=4, seed=3)
    windows, recording, meta = generate(spec)
    assert len(recording) == 5 * 4
    assert len(windows) == 5 * 4 * 4
    assert list(recording.columns) == [
        "recording_id", "subject_id", "task_type", "label", "n_windows", "feature",
    ]
    assert meta["chance"] == pytest.approx(0.2)
    assert recording["feature"].iloc[0].shape == (6,)
    assert set(recording["task_type"]) == {"easy", "hard"}
    assert set(recording["label"]) == {0, 1}
    assert meta["identity_spread"] >= 0


def test_generate_recording_equals_window_mean() -> None:
    spec = SyntheticSpec(n_subjects=4, dim=5, n_windows=3, noise=0.5, seed=7)
    windows, recording, _meta = generate(spec)
    for _, row in recording.iterrows():
        subset = windows[windows["recording_id"] == row["recording_id"]]
        mean = np.stack(subset["feature"].to_numpy()).mean(axis=0)
        np.testing.assert_allclose(row["feature"], mean, rtol=1e-5, atol=1e-5)


def test_generate_is_deterministic() -> None:
    spec = SyntheticSpec(n_subjects=3, dim=4, n_windows=2, seed=11)
    _, rec_a, meta_a = generate(spec)
    _, rec_b, meta_b = generate(spec)
    assert meta_a == meta_b
    np.testing.assert_allclose(rec_a["feature"].iloc[0], rec_b["feature"].iloc[0])


def test_shift_scale_grows_with_ratio() -> None:
    small = SyntheticSpec(n_subjects=6, dim=8, n_windows=2, shared_identity=1.0,
                          state_shift_ratio=0.5, task_shift_ratio=0.5, seed=5)
    large = small.replace(state_shift_ratio=3.0, task_shift_ratio=3.0)
    _, _, meta_small = generate(small)
    _, _, meta_large = generate(large)
    assert meta_large["state_shift_norm"] > meta_small["state_shift_norm"]
    assert meta_large["identity_spread"] == pytest.approx(meta_small["identity_spread"])


def test_detection_threshold_above_chance() -> None:
    threshold = detection_threshold(76, 20, 0.05)
    assert threshold > 0.05
    assert threshold <= 1.0
    assert detection_threshold(76, 20, 0.001) >= threshold


def test_zero_identity_has_small_spread() -> None:
    spec = SyntheticSpec(
        n_subjects=5, dim=4, n_windows=3,
        shared_identity=0.0, task_axis_identity=0.0, state_axis_identity=0.0,
        seed=9,
    )
    _, _, meta = generate(spec)
    assert meta["identity_spread"] < 1e-6
