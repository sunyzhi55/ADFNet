from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import ADFWindowDataset, collect_alert_distances
from data.io import discover_sequences, parse_sequence_filename


def _record(idx: int) -> dict:
    return {
        "timestamp": idx / 25,
        "frame_idx": idx,
        "gaze_screen_tf_calibrate_xy_px": [float(idx), 0.0],
        "target_xy_px": [float(idx + 3), 4.0],
        "deviation_px_before_calibrate": float(idx) + 0.25,
        "deviation_px_after_calibrate": float(idx) + 0.25,
        "bbox": [0, 0, 10, 10],
        "landmarks": [[float(i), float(i + 1)] for i in range(35)],
        "confidence": 0.99,
    }


def _write_sequence(path: Path, n_frames: int) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for idx in range(n_frames):
            handle.write(json.dumps(_record(idx), ensure_ascii=False) + "\n")


def test_parse_sequence_filename() -> None:
    info = parse_sequence_filename("S01_easy_alert.jsonl")
    assert info.subject_id == "S01"
    assert info.task_type == "easy"
    assert info.label == 0


def test_dataset_windowing_and_label(tmp_path: Path) -> None:
    data_file = tmp_path / "S01_easy_sleepy.jsonl"
    with data_file.open("w", encoding="utf-8") as handle:
        for idx in range(5):
            handle.write(json.dumps(_record(idx), ensure_ascii=False) + "\n")
    sequences = discover_sequences(tmp_path)
    dataset = ADFWindowDataset(sequences=sequences, window_size=4, stride=1, local_mean_size=2)
    assert len(dataset) == 2
    sample = dataset[0]
    assert sample["adf"].shape == (4, 3)
    assert sample["label"].item() == 1.0
    assert sample["landmarks"].shape[0] == 70
    assert sample["subject_id"] == "S01"
    assert sample["adf"][:, 0].tolist() == [0.25, 1.25, 2.25, 3.25]


def test_self_calibration_frame_split(tmp_path: Path) -> None:
    """selfcal 帧级切分：alert 视频前 B 帧只作标定源，窗口从第 B 帧之后切；sleep 视频不受影响。"""
    _write_sequence(tmp_path / "S01_easy_alert.jsonl", 100)
    _write_sequence(tmp_path / "S01_easy_sleepy.jsonl", 100)
    sequences = discover_sequences(tmp_path)

    fraction = 0.1  # B = round(0.1 * 100) = 10 帧
    dataset = ADFWindowDataset(
        sequences=sequences, window_size=10, stride=5, local_mean_size=2,
        self_calibration_fraction=fraction,
    )
    # alert: 窗口起点 range(10, 91, 5) → 17 个；sleep: range(0, 91, 5) → 19 个
    alert_windows = [s for s in dataset.samples if s.label == 0]
    sleep_windows = [s for s in dataset.samples if s.label == 1]
    assert len(alert_windows) == 17
    assert len(sleep_windows) == 19
    # 标定源 = alert 视频前 10 帧的 drift
    calib = dataset.calibration_distances["S01"]
    assert calib.shape == (10,)
    np.testing.assert_allclose(calib, np.arange(10, dtype=np.float32) + 0.25, rtol=1e-5)

    # 不启用 selfcal 时行为与原来一致：无标定预留，窗口从头切
    plain = ADFWindowDataset(sequences=sequences, window_size=10, stride=5, local_mean_size=2)
    assert len([s for s in plain.samples if s.label == 0]) == 19
    assert plain.calibration_distances == {}


def test_collect_alert_distances_subject_filter(tmp_path: Path) -> None:
    for subject in ("S01", "S02"):
        _write_sequence(tmp_path / f"{subject}_easy_alert.jsonl", 40)
        _write_sequence(tmp_path / f"{subject}_easy_sleepy.jsonl", 40)
    dataset = ADFWindowDataset(
        sequences=discover_sequences(tmp_path), window_size=10, stride=5, local_mean_size=2,
    )
    all_alert = collect_alert_distances(dataset)
    s01_only = collect_alert_distances(dataset, subjects={"S01"})
    assert s01_only.size * 2 == all_alert.size


def test_attach_distribution_stats_per_subject(tmp_path: Path) -> None:
    """per-subject 参考分布：每个被试用自己的标定帧拟合，特征按各自参考计算。"""
    from models.distribution import ReferenceDistribution

    for subject in ("S01", "S02"):
        _write_sequence(tmp_path / f"{subject}_easy_alert.jsonl", 60)
        _write_sequence(tmp_path / f"{subject}_easy_sleepy.jsonl", 60)
    dataset = ADFWindowDataset(
        sequences=discover_sequences(tmp_path), window_size=10, stride=5, local_mean_size=2,
        self_calibration_fraction=0.2,
    )
    assert set(dataset.calibration_distances) == {"S01", "S02"}
    refs = {
        sid: ReferenceDistribution.fit(
            dist, dist_type="gaussian", reference_sample_count=32,
            enable_soft_dtw=False,
        )
        for sid, dist in dataset.calibration_distances.items()
    }
    mean, std = dataset.attach_distribution_stats_per_subject(refs, feature_window=None)
    assert mean.shape == (2,) and std.shape == (2,)
    for sample in dataset.samples:
        assert sample.dist_stats is not None
        assert sample.dist_stats.shape == (2,)
        assert np.isfinite(sample.dist_stats).all()
    # 标准化后全体特征均值≈0
    stacked = np.stack([s.dist_stats for s in dataset.samples])
    np.testing.assert_allclose(stacked.mean(axis=0), 0.0, atol=1e-5)

