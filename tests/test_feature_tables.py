"""统一特征表（``src/data/feature_families``）与建表 / 校验脚本的测试。

只用 numpy / pandas 与标准库，因此不依赖 torch / scikit-learn。
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.feature_families import adf, blink, ear, face, gaze  # noqa: E402
from data.feature_families.common import (  # noqa: E402
    FeatureTable,
    fill_missing,
    frame_idx_from_records,
    gather_by_frame_idx,
    load_table,
    normalize_subject_id,
    parse_recording_key,
    recording_key,
    save_table,
    upsample_bins,
    window_starts,
)
from data.features import compute_adf_features  # noqa: E402

N_FRAMES = 600


def _records(n: int = N_FRAMES, *, seed: int = 0, drop_every: int = 0) -> list[dict]:
    """合成 jsonl 记录；``drop_every`` > 0 时每隔若干帧丢掉人脸字段。"""
    rng = np.random.default_rng(seed)
    records = []
    for frame in range(n):
        record = {
            "timestamp": frame / 30.0,
            "frame_idx": frame,
            "pitch_yaw_rad": [0.1 + 0.01 * rng.normal(), -0.3 + 0.01 * rng.normal()],
            "gaze_xyz": [0.01, -0.03, 0.99],
            "gaze_screen_xy_mm": [315.2, 182.1],
            "gaze_screen_xy_px": [1345.0 + rng.normal(), 702.0 + rng.normal()],
            "gaze_screen_tf_calibrate_xy_px": [1268.4 + rng.normal(), 713.2 + rng.normal()],
            "target_xy_px": [1280.0, 720.0],
            "deviation_px_before_calibrate": 65.0 + rng.normal(),
            "deviation_px_after_calibrate": 13.0 + rng.normal(),
            "confidence": 0.99,
        }
        if not (drop_every and frame % drop_every == 0):
            record["face_detection_bbox"] = [412, 216, 871, 799]
            record["RetinaFace_landmarks"] = [[520.0, 311.0], [541.0, 320.0], [600.0, 400.0], [660.0, 320.0], [690.0, 311.0]]
            record["facial_landmark_35"] = [
                [412.0 + 13.0 * k, 216.0 + 17.0 * k] for k in range(35)
            ]
        records.append(record)
    return records


def _write_jsonl(root: Path, subject: str, task: str, state: str, records: list[dict]) -> Path:
    path = root / f"{subject}_{task}_{state}.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    return path


# ── common ────────────────────────────────────────────────────────────


def test_recording_key_roundtrip_and_subject_padding() -> None:
    assert recording_key(1, "easy", 0) == "01_easy_alert"
    assert recording_key("1", "hard", 1) == "01_hard_sleepy"
    assert normalize_subject_id("7") == "07"
    assert parse_recording_key("07_hard_sleepy") == ("07", "hard", 1)
    with pytest.raises(ValueError):
        recording_key("07", "medium", 0)
    with pytest.raises(ValueError):
        recording_key("07", "easy", 2)


def test_window_starts_matches_dataset_convention() -> None:
    starts = window_starts(9000, 256, 128)
    assert len(starts) == 69
    assert starts[0] == 0 and starts[-1] == 8704
    assert np.all(np.diff(starts) == 128)
    assert len(window_starts(255, 256, 128)) == 0


def test_fill_missing_interpolates_and_reports_rate() -> None:
    X = np.array([[0.0, np.nan], [1.0, 2.0], [2.0, np.nan], [3.0, 6.0]])
    filled, rate = fill_missing(X)
    assert not np.isnan(filled).any()
    np.testing.assert_allclose(filled[:, 1], [2.0, 2.0, 4.0, 6.0], atol=1e-6)
    assert rate == pytest.approx(0.25)
    all_nan = np.full((4, 2), np.nan)
    filled_all, rate_all = fill_missing(all_nan)
    assert np.all(filled_all == 0.0)
    assert rate_all == pytest.approx(1.0)


def test_upsample_and_gather_by_frame_idx() -> None:
    values = np.arange(6, dtype=np.float32).reshape(3, 2)  # 行：[0,1] [2,3] [4,5]
    upsampled = upsample_bins(values, 2, 6)
    assert upsampled.shape == (6, 2)
    np.testing.assert_allclose(upsampled[0], values[0])
    np.testing.assert_allclose(upsampled[2], values[1])
    frame_idx = np.array([0, 1, 5, 9])
    gathered = gather_by_frame_idx(values, frame_idx, 2)
    # 箱号 = floor(frame / 2) = [0, 0, 2, 4]，超出范围的截到最后一箱
    np.testing.assert_allclose(gathered[:, 0], [0.0, 0.0, 4.0, 4.0])


def test_feature_table_roundtrip(tmp_path: Path) -> None:
    table = FeatureTable(
        X=np.arange(12, dtype=np.float32).reshape(4, 3),
        frame_idx=np.array([0, 1, 2, 3]),
        feature_names=["a", "b", "c"],
        missing_rate=0.1,
        source="test",
        extra={"note": "x"},
    )
    path = save_table(tmp_path / "t.npz", table)
    loaded = load_table(path)
    np.testing.assert_allclose(loaded.X, table.X)
    assert loaded.feature_names == ["a", "b", "c"]
    assert loaded.extra["note"] == "x"
    with pytest.raises(ValueError):
        FeatureTable(X=np.zeros((3, 2)), frame_idx=np.zeros(4), feature_names=["a", "b"])


# ── jsonl 族 ──────────────────────────────────────────────────────────


def test_adf_table_matches_compute_adf_features() -> None:
    records = _records(seed=1)
    table = adf.build(records, "easy", local_mean_size=16, per_sample_norm=False)
    expected = compute_adf_features(records, "easy", 16, False)
    np.testing.assert_allclose(table.X, expected, rtol=0, atol=0)
    assert table.feature_names == ["drift", "diff", "local_mean"]
    assert table.n_frames == N_FRAMES
    np.testing.assert_array_equal(table.frame_idx, np.arange(N_FRAMES))


def test_gaze_table_constant_velocity() -> None:
    records = _records(seed=2)
    for frame, record in enumerate(records):
        record["gaze_screen_tf_calibrate_xy_px"] = [100.0 + 2.0 * frame, 50.0]
    table = gaze.build(records, "easy")
    assert table.n_channels == 5
    np.testing.assert_allclose(table.X[1:, 0], 2.0, atol=1e-5)
    np.testing.assert_allclose(table.X[1:, 1], 0.0, atol=1e-5)
    np.testing.assert_allclose(table.X[1:, 2], 2.0, atol=1e-5)
    np.testing.assert_allclose(table.X[1, 3], 2.0, atol=1e-5)  # 速度从 0 起步的那一步
    np.testing.assert_allclose(table.X[2:, 3], 0.0, atol=1e-5)
    np.testing.assert_allclose(table.X[1:, 4], 1.0, atol=1e-5)


def test_gaze_table_handles_missing_gaze() -> None:
    records = _records(seed=3)
    for frame in range(0, N_FRAMES, 10):
        records[frame].pop("gaze_screen_tf_calibrate_xy_px")
        records[frame].pop("gaze_screen_xy_px")
    table = gaze.build(records, "easy")
    assert np.isfinite(table.X).all()
    assert table.extra["n_missing_gaze"] == N_FRAMES // 10
    assert table.missing_rate > 0


def test_face_table_is_invariant_to_bbox_shift_and_scale() -> None:
    """关键点与人脸框做同一仿射变换后，归一化特征不变。"""
    records = _records(seed=4, n=40)
    table_a = face.build(records, "easy")
    x1, y1, x2, y2 = 412.0, 216.0, 871.0, 799.0
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    width, height = x2 - x1, y2 - y1
    factor = 1.5
    new_cx, new_cy = cx + 100.0, cy - 50.0
    transformed = []
    for record in records:
        clone = dict(record)
        clone["face_detection_bbox"] = [
            new_cx - width * factor / 2.0,
            new_cy - height * factor / 2.0,
            new_cx + width * factor / 2.0,
            new_cy + height * factor / 2.0,
        ]
        clone["facial_landmark_35"] = [
            [(x - cx) * factor + new_cx, (y - cy) * factor + new_cy]
            for x, y in record["facial_landmark_35"]
        ]
        clone.pop("RetinaFace_landmarks", None)
        transformed.append(clone)
    table_b = face.build(transformed, "easy")
    np.testing.assert_allclose(table_a.X[:, :70], table_b.X[:, :70], atol=1e-5)
    np.testing.assert_allclose(table_a.X[:, 70:72], table_b.X[:, 70:72], atol=1e-6)
    assert table_a.n_channels == 73
    assert table_a.X[:, 72].max() == 0.0


def test_face_table_flags_missing_landmarks() -> None:
    records = _records(seed=5, drop_every=4)
    table = face.build(records, "easy")
    assert table.extra["n_missing_landmarks"] == N_FRAMES // 4
    assert np.isfinite(table.X).all()
    assert table.X[:, 72].sum() == N_FRAMES // 4


def test_face_table_falls_back_to_five_points() -> None:
    records = _records(seed=6, n=30)
    for record in records:
        record.pop("facial_landmark_35")
    table = face.build(records, "easy")
    assert table.extra["landmark_sources"] == {"RetinaFace_landmarks": 30}
    assert np.isfinite(table.X).all()
    # 5 点关键点填在前 10 维；其余维度全 NaN，被填充为 0
    assert np.all(table.X[:, 10:70] == 0.0)
    assert np.any(table.X[:, :10] != 0.0)


def test_frame_idx_from_records_falls_back_to_position() -> None:
    """任何一条记录缺 ``frame_idx`` 时整条轴退化为行号（保持单调一致）。"""
    records = [{"frame_idx": 5}, {"frame_idx": 6}, {}]
    np.testing.assert_array_equal(frame_idx_from_records(records), [0, 1, 2])
    complete = [{"frame_idx": 5}, {"frame_idx": 6}, {"frame_idx": 9}]
    np.testing.assert_array_equal(frame_idx_from_records(complete), [5, 6, 9])


# ── npy 族 ────────────────────────────────────────────────────────────


def _write_npy_family(directory: Path, prefix: str, difficulty: str, rows_per_recording: int, dim: int) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    features, labels, subjects = [], [], []
    for subject in (1, 2):
        for label in (0, 1):
            block = np.arange(rows_per_recording * dim, dtype=np.float32).reshape(rows_per_recording, dim)
            block = block + 1000.0 * subject + 10.0 * label
            features.append(block)
            labels.extend([label] * rows_per_recording)
            subjects.extend([subject] * rows_per_recording)
    np.save(directory / f"{prefix}_{difficulty}_features.npy", np.concatenate(features))
    np.save(directory / f"{prefix}_{difficulty}_labels.npy", np.asarray(labels, dtype=np.int64))
    np.save(directory / f"{prefix}_{difficulty}_subjects.npy", np.asarray(subjects, dtype=np.int64))
    (directory / f"{prefix}_{difficulty}_metadata.json").write_text(
        json.dumps({"difficulty": difficulty, "feature_dim": dim}), encoding="utf-8"
    )


def test_ear_loader_splits_runs_and_builds_tables(tmp_path: Path) -> None:
    directory = tmp_path / "Datapreprocess_mdfg_easy"
    _write_npy_family(directory, "mdfg", "easy", rows_per_recording=10, dim=8)
    runs = ear.load_runs([directory])
    assert set(runs) == {"01_easy_alert", "01_easy_sleepy", "02_easy_alert", "02_easy_sleepy"}
    assert all(value.shape == (10, 8) for value in runs.values())

    frame_index = {key: np.arange(0, 150, 3, dtype=np.int64) for key in runs}
    tables = ear.build(runs, frame_index, log_transform=False)
    table = tables["01_easy_alert"]
    assert table.n_frames == 50
    assert table.n_channels == 8
    assert table.extra["aligned_to"] == "jsonl"
    np.testing.assert_allclose(table.X[0], runs["01_easy_alert"][0])
    np.testing.assert_allclose(table.X[5], runs["01_easy_alert"][1])  # frame 15 -> row 1
    np.testing.assert_allclose(table.X[-1], runs["01_easy_alert"][9])  # frame 147 -> row 9

    native = ear.build(runs, None, log_transform=True)["01_easy_alert"]
    assert native.n_frames == 150
    assert native.extra["aligned_to"] == "native"
    assert native.X.max() < np.log10(1.0 + runs["01_easy_alert"].max() + 1e-6) + 1e-6


# ── blink 族 ──────────────────────────────────────────────────────────


def _events(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "start_frame": start,
                "end_frame": end,
                "peak_frame": (start + end) // 2,
                "duration_sec": (end - start + 1) / 30.0,
                "amplitude": 0.1,
                "mean_closed_ear": closed,
                "velocity": 1.0,
            }
            for start, end, closed in rows
        ]
    )


def test_blink_bin_features_counts_and_intervals() -> None:
    events = _events([(0, 2, 0.15), (20, 26, 0.12), (40, 40, 0.18)])
    X, names, raw = blink.bin_features(events, 60)
    assert names == list(blink.BASE_NAMES) + list(blink.RAW_EXTRA_NAMES)
    assert raw is True
    assert X.shape == (4, 7)
    np.testing.assert_allclose(X[:, 0], [1.0, 1.0, 1.0, 0.0])  # 每箱起始事件数
    np.testing.assert_allclose(X[0, 1], 3.0 / 15.0)  # 闭眼帧占比
    np.testing.assert_allclose(X[1, 1], 7.0 / 15.0)
    np.testing.assert_allclose(X[0, 2], 3.0)  # 平均时长（帧）
    np.testing.assert_allclose(X[1, 2], 7.0)
    np.testing.assert_allclose(X[0, 3], 0.15)
    assert X[0, 4] == pytest.approx(blink.CAP_SECONDS)  # 第一个箱之前没有事件
    assert X[1, 4] == pytest.approx((15 - 2 - 1) / 30.0)
    assert X[3, 4] == pytest.approx((45 - 40 - 1) / 30.0)


def test_blink_detects_in_place_normalized_events() -> None:
    events = _events([(0, 2, 0.15), (20, 26, 0.12)])
    events["duration_sec"] = [-1.0, -2.0]
    events["amplitude"] = [-1.5, -1.2]
    assert blink.is_raw(events) is False
    X, names, raw = blink.bin_features(events, 60)
    assert raw is False
    assert names == list(blink.BASE_NAMES)
    assert X.shape == (4, 5)


def test_blink_empty_events_gives_cap() -> None:
    X, names, raw = blink.bin_features(pd.DataFrame(), 30)
    assert raw is False
    assert X.shape == (2, 5)
    assert np.all(X[:, 4] == blink.CAP_SECONDS)


def test_blink_detects_single_positive_zscored_event() -> None:
    """只有 1 个事件、z 值恰好为正的文件也要判为已标准化。"""
    events = _events([(13, 16, 0.184)])
    events["duration_sec"] = [0.8367]
    events["amplitude"] = [1.9396]  # 原始 EAR 幅度不可能大于 1
    events["velocity"] = [-1.4224]
    assert blink.is_normalized(events) is True
    assert blink.is_raw(events) is False


def test_blink_build_keeps_channel_count_uniform() -> None:
    """同一批事件文件里混有原始值与标准化值时，全部录像都用 5 个通道。"""
    raw_events = _events([(0, 2, 0.15), (20, 26, 0.12)])
    normalized = _events([(0, 2, 0.15), (20, 26, 0.12)])
    normalized["duration_sec"] = [-1.0, -2.0]
    normalized["amplitude"] = [-1.5, -1.2]
    runs = {"01_easy_alert": raw_events, "01_easy_sleepy": normalized}
    tables = blink.build(runs, None)
    assert all(table.n_channels == 5 for table in tables.values())
    assert all(len(table.feature_names) == 5 for table in tables.values())
    assert all(table.extra["include_raw_channels"] is False for table in tables.values())


def test_blink_build_all_raw_uses_seven_channels() -> None:
    """整批都是原始值（含空事件文件）时，全部录像都用 7 个通道。"""
    runs = {
        "01_easy_alert": _events([(0, 2, 0.15)]),
        "01_easy_sleepy": pd.DataFrame(),
    }
    tables = blink.build(runs, None)
    assert all(table.n_channels == 7 for table in tables.values())
    assert tables["01_easy_sleepy"].X.shape[1] == 7
    assert tables["01_easy_sleepy"].X[:, 4].max() == blink.CAP_SECONDS


def test_blink_load_events_normalizes_keys(tmp_path: Path) -> None:
    _events([(0, 2, 0.15)]).to_csv(tmp_path / "1_alert_easy_blink_events.csv", index=False)
    _events([(5, 9, 0.12)]).to_csv(tmp_path / "02_sleepy_hard_blink_events.csv", index=False)
    (tmp_path / "notes.txt").write_text("ignore me", encoding="utf-8")
    runs = blink.load_events(tmp_path)
    assert set(runs) == {"01_easy_alert", "02_hard_sleepy"}


# ── 脚本端到端 ────────────────────────────────────────────────────────


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ROOT / "scripts" / script), *args],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )


def test_build_and_validate_scripts_end_to_end(tmp_path: Path) -> None:
    jsonl_root = tmp_path / "jsonl"
    jsonl_root.mkdir()
    for subject in ("01", "02"):
        for task in ("easy", "hard"):
            for state in ("alert", "sleepy"):
                seed = sum(ord(ch) for ch in f"{subject}{task}{state}")
                _write_jsonl(jsonl_root, subject, task, state, _records(n=400, seed=seed))
    mdfg_dirs = []
    for difficulty in ("easy", "hard"):
        directory = tmp_path / f"Datapreprocess_mdfg_{difficulty}"
        _write_npy_family(directory, "mdfg", difficulty, rows_per_recording=20, dim=8)
        mdfg_dirs.append(str(directory))
    blink_dir = tmp_path / "blink_events"
    blink_dir.mkdir()
    for subject in ("1", "2"):
        for task in ("easy", "hard"):
            for state in ("alert", "sleepy"):
                _events([(3, 6, 0.15), (40, 48, 0.12)]).to_csv(
                    blink_dir / f"{subject}_{state}_{task}_blink_events.csv", index=False
                )

    out = tmp_path / "tables"
    for family in ("adf", "gaze", "face"):
        result = _run(
            "build_feature_tables.py", "--family", family,
            "--jsonl-root", str(jsonl_root), "--out", str(out),
        )
        assert result.returncode == 0, result.stderr
    for family, extra in (
        ("ear", ["--mdfg-dir", ",".join(mdfg_dirs)]),
        ("blink", ["--blink-events-dir", str(blink_dir)]),
    ):
        result = _run(
            "build_feature_tables.py", "--family", family, "--out", str(out), *extra,
        )
        assert result.returncode == 0, result.stderr

    assert (out / "_frame_index.npz").exists()
    for family in ("adf", "gaze", "face", "ear", "blink"):
        index = json.loads((out / family / "index.json").read_text(encoding="utf-8"))
        assert index["n_recordings"] == 8
        assert index["frame_index_aligned"] is True

    result = _run(
        "validate_feature_tables.py", "--tables", str(out), "--expect-recordings", "8",
    )
    assert result.returncode == 0, result.stdout + result.stderr
    report = json.loads((out / "validation_report.json").read_text(encoding="utf-8"))
    assert report["failures"] == []
    assert set(report["families"]) == {"adf", "gaze", "face", "ear", "blink"}
    assert report["families"]["adf"]["total_windows"] == 8 * len(window_starts(400, 256, 128))
