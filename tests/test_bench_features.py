"""Unit tests for ``bench.features``.

Everything here is synthetic (temporary JSONL files + temporary eye-metrics npz
files); no real dataset is required or read.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bench import features as bf  # noqa: E402


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def two_subject_keys() -> list[str]:
    return [
        f"{subject}_{task}_{state}"
        for subject in ("01", "02")
        for task in ("easy", "hard")
        for state in ("alert", "sleepy")
    ]


def _default_records(key: str, n: int, *, seed: int = 0) -> list[dict]:
    """Records that are valid for all eight families (deterministic values)."""
    subject, task, _label = key.split("_")
    rng = np.random.default_rng(seed)
    records: list[dict] = []
    for t in range(n):
        gx = 200.0 + 3.0 * t + float(rng.normal(0.0, 0.05))
        gy = 150.0 + 1.5 * t + float(rng.normal(0.0, 0.05))
        gaze = [gx, gy]
        if task == "easy":
            target_x, target_y = 520.0, 430.0
            dev = float(np.hypot(gx - target_x, gy - target_y))
            target_fields = {"target_xy_px": [target_x, target_y]}
        else:
            centers = [[480.0, 380.0], [560.0, 450.0]]
            dev = float(min(np.hypot(gx - cx, gy - cy) for cx, cy in centers))
            target_fields = {"target_centers_xy_px": centers}
        records.append(
            {
                "frame_idx": t + 1,
                "timestamp": t / 30.0,
                "deviation_px_after_calibrate": dev,
                "gaze_screen_tf_calibrate_xy_px": gaze,
                "gaze_screen_xy_px": [gx + 7.0, gy - 5.0],
                "gaze_xyz": [0.05 * t + 0.1, -0.2 + 0.01 * t, 1.0],
                "facial_landmark_35": [
                    [gx + k * 0.5, gy + k * 0.25] for k in range(35)
                ],
                "face_detection_bbox": [gx - 60.0, gy - 70.0, gx + 60.0, gy + 70.0],
                "pitch_yaw_rad": [0.1, -0.2],
                **target_fields,
            }
        )
    return records


def _default_eye(
    key: str, n_eye: int, *, seed: int = 0, fps: float = 30.0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 1000)
    t = np.arange(n_eye, dtype=np.float64)
    return {
        "ear_l": 0.25 + 0.03 * np.sin(0.2 * t) + rng.normal(0.0, 0.002, n_eye),
        "ear_r": 0.27 + 0.03 * np.sin(0.2 * t + 0.3) + rng.normal(0.0, 0.002, n_eye),
        "mar": 0.15 + 0.05 * np.cos(0.15 * t) + rng.normal(0.0, 0.002, n_eye),
        "fps": np.asarray([fps], dtype=np.float64),
    }


def _write_recording(
    jsonl_root,
    eye_root,
    key: str,
    records: list[dict] | None = None,
    eye: dict[str, np.ndarray] | None = None,
    *,
    n: int = 12,
    offset: int = 1,
    seed: int = 0,
    fps: float = 30.0,
):
    """Write ``<key>.jsonl`` and ``<key>__training_video.npz`` for one recording."""
    jsonl_root = Path(jsonl_root)
    eye_root = Path(eye_root)
    jsonl_root.mkdir(parents=True, exist_ok=True)
    eye_root.mkdir(parents=True, exist_ok=True)
    if records is None:
        records = _default_records(key, n, seed=seed)
    n_frames = len(records)
    if eye is None:
        eye = _default_eye(key, n_frames + offset, seed=seed, fps=fps)
    (jsonl_root / f"{key}.jsonl").write_text(
        "\n".join(json.dumps(record) for record in records) + "\n",
        encoding="utf-8",
    )
    np.savez(eye_root / f"{key}__training_video.npz", **eye)
    return records, eye


def _make_dataset(jsonl_root, eye_root, keys=None, *, n: int = 12, offset: int = 1):
    if keys is None:
        keys = two_subject_keys()
    for index, key in enumerate(keys):
        _write_recording(
            jsonl_root, eye_root, key, n=n, offset=offset, seed=index
        )
    return list(keys)


def _cache(tmp_path, jsonl_root, eye_root, name: str = "case", **kwargs):
    cache_dir = tmp_path / name / "cache" / "features"
    result = bf.build_feature_cache(jsonl_root, eye_root, cache_dir, **kwargs)
    return cache_dir, result


def _read_npz_payload(path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {name: np.array(data[name], copy=True) for name in data.files}


def _write_npz_payload(path, payload: dict[str, np.ndarray]) -> None:
    np.savez_compressed(path, **payload)


def _face_record(
    t: int,
    *,
    center: tuple[float, float] = (100.0, 50.0),
    scale: float = 1.0,
    drop_landmarks: bool = False,
    drop_bbox: bool = False,
):
    """Face record whose *normalised* landmarks are independent of center/scale."""
    cx, cy = center
    bbox = [
        cx - 20.0 * scale,
        cy - 30.0 * scale,
        cx + 20.0 * scale,
        cy + 30.0 * scale,
    ]
    points = [
        [
            cx + ((k - 17.0) * 0.7 + 0.1 * t) * scale,
            cy + ((k - 17.0) * 0.4 + 0.05 * t + (k % 3) * 0.1) * scale,
        ]
        for k in range(35)
    ]
    record: dict = {
        "frame_idx": t + 1,
        "timestamp": t / 30.0,
        "pitch_yaw_rad": [0.5, -0.4],
    }
    if not drop_landmarks:
        record["facial_landmark_35"] = points
    if not drop_bbox:
        record["face_detection_bbox"] = bbox
    geometry = (cx, cy, math.sqrt((40.0 * scale) * (60.0 * scale)))
    return record, points, geometry


# ---------------------------------------------------------------------------
# Constants / channel names
# ---------------------------------------------------------------------------


def test_families_dims_and_channel_names():
    assert bf.FAMILIES == (
        "gaze_target_deviation",
        "gaze_target_deviation_adf",
        "eye_position",
        "eye_motion",
        "gaze_angular",
        "ear",
        "mar",
        "face_landmarks",
    )
    assert bf.FAMILY_DIMS == {
        "gaze_target_deviation": 1,
        "gaze_target_deviation_adf": 3,
        "eye_position": 2,
        "eye_motion": 3,
        "gaze_angular": 2,
        "ear": 2,
        "mar": 1,
        "face_landmarks": 70,
    }
    assert bf.FEATURE_NAMES["gaze_target_deviation"] == ("deviation",)
    assert bf.FEATURE_NAMES["gaze_target_deviation_adf"] == (
        "drift",
        "diff",
        "local_mean",
    )
    assert bf.FEATURE_NAMES["eye_position"] == ("gaze_x", "gaze_y")
    assert bf.FEATURE_NAMES["eye_motion"] == ("dx", "dy", "speed")
    assert bf.FEATURE_NAMES["gaze_angular"] == ("omega", "alpha")
    assert bf.FEATURE_NAMES["ear"] == ("ear_left", "ear_right")
    assert bf.FEATURE_NAMES["mar"] == ("mar",)
    face_names = bf.FEATURE_NAMES["face_landmarks"]
    assert face_names[:4] == ("lm00_x", "lm00_y", "lm01_x", "lm01_y")
    assert face_names[-2:] == ("lm34_x", "lm34_y")
    assert "pitch" not in face_names and "landmark_missing" not in face_names
    for family in bf.FAMILIES:
        assert len(bf.FEATURE_NAMES[family]) == bf.FAMILY_DIMS[family]
    assert sum(bf.FAMILY_DIMS.values()) == 84
    assert bf.REFERENCE_FAMILY == "gaze_target_deviation_adf"
    assert len(bf.expected_recording_keys()) == 80
    assert len(set(bf.expected_recording_keys())) == 80
    assert bf.parse_recording_key("1_easy_alert") == ("01", "easy", 0)
    assert bf.recording_key("01", "hard", 1) == "01_hard_sleepy"


# ---------------------------------------------------------------------------
# Build / manifest / loaders
# ---------------------------------------------------------------------------


def test_build_cache_layout_manifest_and_loaders(tmp_path):
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    keys = _make_dataset(jsonl, eye, n=12)
    cache_dir, result = _cache(tmp_path, jsonl, eye)

    assert result["n_recordings"] == 8
    assert result["n_built"] == 8 * 8
    assert result["n_skipped"] == 0
    assert result["ok"] is True
    assert result["n_built_by_family"] == {family: 8 for family in bf.FAMILIES}
    assert result["n_skipped_by_family"] == {family: 0 for family in bf.FAMILIES}

    root = cache_dir / "features"
    manifest_path = root / "manifest.json"
    assert manifest_path.is_file()
    manifest = bf.load_manifest(cache_dir)
    assert manifest == json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["n_recordings"] == 8
    assert manifest["eye_offset"] == "auto"
    assert manifest["built_at"] and manifest["updated_at"]
    assert list(manifest["families"]) == list(bf.FAMILIES)
    assert set(manifest["recordings"]) == set(keys)

    for family in bf.FAMILIES:
        block = manifest["families"][family]
        assert block["dim"] == bf.FAMILY_DIMS[family]
        assert block["n_channels"] == bf.FAMILY_DIMS[family]
        assert block["feature_names"] == list(bf.FAMILY_CHANNELS[family])
        assert block["n_recordings"] == 8
        assert block["total_frames"] == 8 * 12
        assert 0.0 <= block["missing_rate"] <= 1.0
        assert block["built_at"]
        assert len(block["recordings"]) == 8
        assert (root / family).is_dir()
        for key in keys:
            entry = block["recordings"][key]
            assert entry["key"] == key
            assert entry["family"] == family
            assert entry["n_frames"] == 12
            assert entry["n_channels"] == bf.FAMILY_DIMS[family]
            assert entry["n_jsonl"] == 12
            assert entry["n_eye"] == 13
            assert entry["eye_offset"] == 1
            assert entry["built_at"]
            assert entry["missing_rate"] == 0.0
            npz_path = root / family / f"{key}.npz"
            assert npz_path.is_file()
            assert (cache_dir / entry["path"]).is_file()
            assert entry["path"] == f"features/{family}/{key}.npz"

    # load_table -> FeatureTable dataclass (and 3-value unpacking)
    key0 = keys[0]
    table = bf.load_table(cache_dir, "eye_position", key0)
    assert isinstance(table, bf.FeatureTable)
    assert table.X.dtype == np.float32
    assert table.X.shape == (12, 2)
    assert table.frame_idx.dtype == np.int64
    assert table.frame_idx.tolist() == list(range(1, 13))
    assert table.feature_names == ["gaze_x", "gaze_y"]
    assert table.n_frames == 12 and table.n_channels == 2
    assert table.family == "eye_position" and table.key == key0
    assert table.meta["key"] == key0
    assert table.meta["family"] == "eye_position"
    assert table.meta["subject_id"] == "01"
    assert table.meta["task_type"] == "easy"
    assert table.meta["label"] == 0
    assert table.meta["n_frames"] == 12
    assert table.meta["eye_offset"] == 1
    assert table.meta["n_eye"] == 13
    expected_path = str((root / "eye_position" / f"{key0}.npz").resolve())
    assert table.meta["path"] == expected_path
    assert Path(table.meta["path"]).is_file()
    X, names, meta = table
    assert X is table.X and names == table.feature_names and meta is table.meta

    # load_recording_meta: sorted by (subject_id, task_type, label)
    rows = bf.load_recording_meta(cache_dir)
    expected_order = sorted(
        keys,
        key=lambda k: (k.split("_")[0], k.split("_")[1], 0 if k.endswith("alert") else 1),
    )
    assert [row["key"] for row in rows] == expected_order
    assert len(rows) == 8
    for row in rows:
        for field in ("key", "subject_id", "task_type", "label", "n_frames", "path"):
            assert field in row
        assert Path(row["path"]).is_file()
        assert row["n_frames"] == 12
        assert row["family"] == "gaze_target_deviation_adf"
        assert row["eye_offset"] == 1 and row["n_eye"] == 13
    assert rows[0]["key"] == "01_easy_alert" and rows[0]["label"] == 0
    assert rows[1]["key"] == "01_easy_sleepy" and rows[1]["label"] == 1
    ear_rows = bf.load_recording_meta(cache_dir, family="ear")
    assert [row["key"] for row in ear_rows] == expected_order


# ---------------------------------------------------------------------------
# Frame alignment / eye_offset
# ---------------------------------------------------------------------------


def test_frame_alignment_and_eye_offset_rules(tmp_path):
    n = 6
    key = "01_easy_alert"
    records = [{"frame_idx": 100 + t, "timestamp": t / 30.0} for t in range(n)]
    eye_arrays = {
        "ear_l": np.array([99.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        "ear_r": np.array([99.0, 0.11, 0.21, 0.31, 0.41, 0.51, 0.61]),
        "mar": np.array([99.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65]),
        "fps": np.array([30.0]),
    }
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records, eye=eye_arrays)

    # auto: n_eye == n_jsonl + 1 -> drop eye frame 0
    cache_dir, result = _cache(
        tmp_path, jsonl, eye, families=("ear", "eye_position", "gaze_target_deviation")
    )
    assert result["ok"] is True
    table = bf.load_table(cache_dir, "ear", key)
    assert table.X.shape == (n, 2)
    np.testing.assert_allclose(table.X[:, 0], eye_arrays["ear_l"][1:], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(table.X[:, 1], eye_arrays["ear_r"][1:], rtol=1e-6, atol=1e-6)
    assert table.frame_idx.tolist() == [100, 101, 102, 103, 104, 105]
    assert table.meta["n_frames"] == n
    assert table.meta["eye_offset"] == 1 and table.meta["n_eye"] == n + 1
    # the other families share the exact same frame axis
    position = bf.load_table(cache_dir, "eye_position", key)
    drift = bf.load_table(cache_dir, "gaze_target_deviation", key)
    np.testing.assert_array_equal(position.frame_idx, table.frame_idx)
    np.testing.assert_array_equal(drift.frame_idx, table.frame_idx)
    assert position.X.shape == (n, 2) and drift.X.shape == (n, 1)

    manifest = bf.load_manifest(cache_dir)
    entry = manifest["families"]["ear"]["recordings"][key]
    assert entry["eye_offset"] == 1 and entry["n_eye"] == n + 1
    assert entry["n_jsonl"] == n and entry["n_frames"] == n
    assert manifest["recordings"][key]["eye_offset"] == 1
    assert manifest["recordings"][key]["n_eye"] == n + 1
    assert manifest["recordings"][key]["n_jsonl"] == n
    assert manifest["recordings"][key]["alignment"]["eye_offset"] == 1
    assert manifest["recordings"][key]["alignment"]["n_eye"] == n + 1
    assert manifest["recordings"][key]["alignment"]["eye_offset_mode"] == "auto"
    # only requested families were built, listed in canonical FAMILIES order
    assert list(manifest["families"]) == [
        "gaze_target_deviation",
        "eye_position",
        "ear",
    ]
    assert not (cache_dir / "features" / "mar").exists()

    # auto: n_eye == n_jsonl -> offset 0 (keep eye frame 0)
    jsonl0 = tmp_path / "jsonl0"
    eye0 = tmp_path / "eye0"
    eye0_arrays = {
        "ear_l": eye_arrays["ear_l"][1:].copy(),
        "ear_r": eye_arrays["ear_r"][1:].copy(),
        "mar": eye_arrays["mar"][1:].copy(),
        "fps": np.array([30.0]),
    }
    _write_recording(jsonl0, eye0, key, records=records, eye=eye0_arrays)
    cache0, result0 = _cache(tmp_path, jsonl0, eye0, name="case0", families=("ear",))
    assert result0["ok"] is True
    table0 = bf.load_table(cache0, "ear", key)
    np.testing.assert_allclose(table0.X[:, 0], eye0_arrays["ear_l"], rtol=1e-6, atol=1e-6)
    manifest0 = bf.load_manifest(cache0)
    entry0 = manifest0["families"]["ear"]["recordings"][key]
    assert entry0["eye_offset"] == 0
    assert entry0["n_eye"] == n and entry0["n_jsonl"] == n
    assert manifest0["recordings"][key]["eye_offset"] == 0

    # explicit eye_offset=1 works for n_eye == n_jsonl + 1
    cache1, result1 = _cache(
        tmp_path, jsonl, eye, name="case1", families=("ear",), eye_offset=1
    )
    assert result1["ok"] is True
    table1 = bf.load_table(cache1, "ear", key)
    np.testing.assert_allclose(table1.X[:, 0], eye_arrays["ear_l"][1:], rtol=1e-6, atol=1e-6)
    assert bf.load_manifest(cache1)["recordings"][key]["eye_offset"] == 1

    # explicit eye_offset=0 works for n_eye == n_jsonl
    cache2, result2 = _cache(
        tmp_path, jsonl0, eye0, name="case2", families=("ear",), eye_offset=0
    )
    assert result2["ok"] is True
    np.testing.assert_allclose(
        bf.load_table(cache2, "ear", key).X[:, 0], eye0_arrays["ear_l"], rtol=1e-6
    )

    # explicit eye_offset=0 on a n_jsonl+1 file -> error
    with pytest.raises(ValueError, match="eye_offset=0"):
        bf.build_feature_cache(
            jsonl, eye, tmp_path / "bad0" / "cache" / "features",
            families=("ear",), eye_offset=0,
        )
    # explicit eye_offset=1 on a n_jsonl file -> error
    with pytest.raises(ValueError, match="eye_offset=1"):
        bf.build_feature_cache(
            jsonl0, eye0, tmp_path / "bad1" / "cache" / "features",
            families=("ear",), eye_offset=1,
        )
    # auto with n_eye == n_jsonl + 2 -> clear error naming the recording
    jsonl_bad = tmp_path / "jsonl_bad"
    eye_bad = tmp_path / "eye_bad"
    eye8 = {
        name: (np.concatenate([array, array[:1]]) if name != "fps" else array)
        for name, array in eye_arrays.items()
    }
    _write_recording(jsonl_bad, eye_bad, key, records=records, eye=eye8)
    with pytest.raises(ValueError, match="auto") as excinfo:
        bf.build_feature_cache(
            jsonl_bad, eye_bad, tmp_path / "bad_auto" / "cache" / "features"
        )
    assert key in str(excinfo.value)
    assert "n_eye=8" in str(excinfo.value) and "n_jsonl=6" in str(excinfo.value)
    # invalid eye_offset value
    with pytest.raises(ValueError, match="eye_offset"):
        bf.build_feature_cache(
            jsonl, eye, tmp_path / "bad_mode" / "cache" / "features", eye_offset=2
        )


# ---------------------------------------------------------------------------
# F1 / F2: gaze_target_deviation and its ADF variant
# ---------------------------------------------------------------------------


def test_gaze_target_deviation_and_adf_values(tmp_path):
    key = "01_easy_alert"
    n = 20
    devs = np.array([float(t * t) for t in range(n)], dtype=np.float64)
    records = [
        {"frame_idx": t + 1, "deviation_px_after_calibrate": float(devs[t])}
        for t in range(n)
    ]
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records)
    cache_dir, result = _cache(
        tmp_path,
        jsonl,
        eye,
        families=("gaze_target_deviation", "gaze_target_deviation_adf"),
    )
    assert result["ok"] is True
    drift = bf.load_table(cache_dir, "gaze_target_deviation", key)
    adf = bf.load_table(cache_dir, "gaze_target_deviation_adf", key)
    assert drift.X.shape == (n, 1)
    assert adf.X.shape == (n, 3)
    assert drift.feature_names == ["deviation"]
    assert adf.feature_names == ["drift", "diff", "local_mean"]
    np.testing.assert_allclose(drift.X[:, 0], devs, rtol=1e-6, atol=1e-5)
    np.testing.assert_allclose(adf.X[:, 0], devs, rtol=1e-6, atol=1e-5)
    expected_diff = np.diff(devs, prepend=devs[:1])
    np.testing.assert_allclose(adf.X[:, 1], expected_diff, rtol=1e-5, atol=1e-4)
    expected_mean = np.array(
        [devs[max(0, t - 15) : t + 1].mean() for t in range(n)]
    )
    np.testing.assert_allclose(adf.X[:, 2], expected_mean, rtol=1e-5, atol=1e-4)
    # first frame: diff 0, local_mean equals drift
    assert adf.X[0, 1] == 0.0
    np.testing.assert_allclose(adf.X[0, 2], devs[0], rtol=1e-6)
    # drift of F2 is exactly F1's channel 0
    np.testing.assert_array_equal(adf.X[:, 0], drift.X[:, 0])
    assert drift.meta["missing_rate"] == 0.0
    assert adf.meta["missing_rate"] == 0.0
    assert drift.frame_idx.tolist() == list(range(1, n + 1))


def test_gaze_target_deviation_fallbacks(tmp_path):
    n = 4
    records_easy = [
        {
            "frame_idx": t + 1,
            "deviation_px_after_calibrate": None,
            "gaze_screen_tf_calibrate_xy_px": None,  # -> raw gaze fallback
            "gaze_screen_xy_px": [10.0 + t, 20.0],
            "target_xy_px": [13.0 + t, 24.0],
        }
        for t in range(n)
    ]
    records_hard = [
        {
            "frame_idx": t + 1,
            "deviation_px_after_calibrate": None,
            "gaze_screen_tf_calibrate_xy_px": [100.0, 100.0],
            "gaze_screen_xy_px": [0.0, 0.0],  # must be ignored: calibrated exists
            "target_centers_xy_px": [[103.0, 104.0], [200.0, 200.0]],
        }
        for t in range(n)
    ]
    records_missing = [
        {"frame_idx": t + 1, "deviation_px_after_calibrate": None}
        for t in range(5)
    ]
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, "01_easy_alert", records=records_easy, seed=1)
    _write_recording(jsonl, eye, "01_hard_alert", records=records_hard, seed=2)
    _write_recording(jsonl, eye, "01_hard_sleepy", records=records_missing, seed=3)
    cache_dir, result = _cache(
        tmp_path,
        jsonl,
        eye,
        families=("gaze_target_deviation", "gaze_target_deviation_adf"),
    )
    assert result["ok"] is True
    easy = bf.load_table(cache_dir, "gaze_target_deviation", "01_easy_alert")
    hard = bf.load_table(cache_dir, "gaze_target_deviation", "01_hard_alert")
    # easy: raw gaze [10+t, 20] vs target [13+t, 24] -> (3, 4) -> 5 px
    np.testing.assert_allclose(easy.X[:, 0], np.full(n, 5.0), rtol=1e-5, atol=1e-5)
    # hard: min over centres: sqrt(3^2 + 4^2) = 5 px
    np.testing.assert_allclose(hard.X[:, 0], np.full(n, 5.0), rtol=1e-5, atol=1e-5)

    manifest = bf.load_manifest(cache_dir)
    easy_entry = manifest["families"]["gaze_target_deviation"]["recordings"]["01_easy_alert"]
    assert easy_entry["n_deviation_field_missing"] == n
    assert easy_entry["n_fallback_used"] == n
    assert easy_entry["n_missing_frames"] == 0
    assert easy_entry["missing_rate"] == 0.0
    hard_entry = manifest["families"]["gaze_target_deviation"]["recordings"]["01_hard_alert"]
    assert hard_entry["n_fallback_used"] == n  # calibrated gaze preferred over raw

    adf_hard = bf.load_table(cache_dir, "gaze_target_deviation_adf", "01_hard_alert")
    np.testing.assert_array_equal(adf_hard.X[:, 0], hard.X[:, 0])
    np.testing.assert_allclose(adf_hard.X[0, 1], 0.0)

    # completely unrecoverable frames -> finite zeros (no NaN/Inf), counted
    missing = bf.load_table(cache_dir, "gaze_target_deviation", "01_hard_sleepy")
    assert missing.X.shape == (5, 1)
    assert np.isfinite(missing.X).all()
    np.testing.assert_allclose(missing.X[:, 0], np.zeros(5))
    adf_missing = bf.load_table(cache_dir, "gaze_target_deviation_adf", "01_hard_sleepy")
    assert np.isfinite(adf_missing.X).all()
    np.testing.assert_allclose(adf_missing.X, np.zeros((5, 3)))
    missing_entry = manifest["families"]["gaze_target_deviation"]["recordings"]["01_hard_sleepy"]
    assert missing_entry["n_unrecoverable"] == 5
    assert missing_entry["n_missing_frames"] == 5
    assert missing_entry["missing_rate"] == 1.0
    assert missing_entry["n_fallback_used"] == 0


# ---------------------------------------------------------------------------
# F3 / F4: eye_position and eye_motion
# ---------------------------------------------------------------------------


def test_eye_position_and_motion_values(tmp_path):
    key = "01_easy_alert"
    n = 5
    rows = [
        (0.0, [0.0, 0.0], [99.0, 99.0]),
        (0.25, [3.0, 4.0], [99.0, 99.0]),
        (0.75, None, [6.0, 8.0]),  # calibrated missing -> raw gaze
        (0.75, None, None),  # both missing -> ffill from (6, 8)
        (1.25, [9.0, 14.0], [99.0, 99.0]),
    ]
    records = [
        {
            "frame_idx": t + 1,
            "timestamp": ts,
            "gaze_screen_tf_calibrate_xy_px": calibrated,
            "gaze_screen_xy_px": raw,
        }
        for t, (ts, calibrated, raw) in enumerate(rows)
    ]
    eye_arrays = {
        "ear_l": np.zeros(n + 1),
        "ear_r": np.zeros(n + 1),
        "mar": np.zeros(n + 1),
        "fps": np.array([30.0]),
    }
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records, eye=eye_arrays)
    cache_dir, result = _cache(
        tmp_path, jsonl, eye, families=("eye_position", "eye_motion")
    )
    assert result["ok"] is True
    position = bf.load_table(cache_dir, "eye_position", key)
    motion = bf.load_table(cache_dir, "eye_motion", key)

    expected_position = np.array(
        [[0.0, 0.0], [3.0, 4.0], [6.0, 8.0], [6.0, 8.0], [9.0, 14.0]]
    )
    np.testing.assert_allclose(position.X, expected_position, rtol=1e-6, atol=1e-6)
    assert position.feature_names == ["gaze_x", "gaze_y"]

    expected_delta = np.zeros((n, 2))
    expected_delta[1:] = expected_position[1:] - expected_position[:-1]
    dt = np.array([np.nan, 0.25, 0.5, 1.0 / 30.0, 0.5])
    expected_speed = np.zeros(n)
    expected_speed[1:] = np.linalg.norm(expected_delta[1:], axis=1) / dt[1:]
    np.testing.assert_allclose(motion.X[:, 0], expected_delta[:, 0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(motion.X[:, 1], expected_delta[:, 1], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(motion.X[:, 2], expected_speed, rtol=1e-5, atol=1e-5)
    assert motion.feature_names == ["dx", "dy", "speed"]
    assert list(motion.X[0]) == [0.0, 0.0, 0.0]

    manifest = bf.load_manifest(cache_dir)
    position_entry = manifest["families"]["eye_position"]["recordings"][key]
    assert position_entry["n_gaze_primary_missing"] == 2
    assert position_entry["n_gaze_fallback_used"] == 1
    assert position_entry["n_missing_frames"] == 1
    assert position_entry["missing_rate"] == pytest.approx(1.0 / 5.0)
    motion_entry = manifest["families"]["eye_motion"]["recordings"][key]
    assert motion_entry["n_dt_fallback"] == 1
    assert motion_entry["n_gaze_missing"] == 1
    assert motion_entry["n_gaze_primary_missing"] == 2
    assert motion_entry["n_gaze_fallback_used"] == 1
    assert motion_entry["n_missing_frames"] == 1
    assert motion_entry["missing_rate"] == pytest.approx(1.0 / 5.0)


def test_eye_motion_uses_fps_when_timestamps_missing(tmp_path):
    n = 3
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    records = [
        {"frame_idx": t + 1, "gaze_screen_tf_calibrate_xy_px": [10.0 * t, 0.0]}
        for t in range(n)
    ]
    _write_recording(
        jsonl,
        eye,
        "01_easy_alert",
        records=records,
        eye={
            "ear_l": np.zeros(n + 1),
            "ear_r": np.zeros(n + 1),
            "mar": np.zeros(n + 1),
            "fps": np.array([10.0]),
        },
    )
    records2 = [
        {"frame_idx": t + 1, "gaze_screen_tf_calibrate_xy_px": [10.0 * t, 0.0]}
        for t in range(n)
    ]
    _write_recording(
        jsonl,
        eye,
        "01_easy_sleepy",
        records=records2,
        eye={
            "ear_l": np.zeros(n + 1),
            "ear_r": np.zeros(n + 1),
            "mar": np.zeros(n + 1),
            # no "fps" array -> default 30 fps
        },
    )
    cache_dir, result = _cache(tmp_path, jsonl, eye, families=("eye_motion",))
    assert result["ok"] is True
    table = bf.load_table(cache_dir, "eye_motion", "01_easy_alert")
    np.testing.assert_allclose(table.X[:, 0], [0.0, 10.0, 10.0], rtol=1e-6)
    # 10 px / (1/10 s) = 100 px/s
    np.testing.assert_allclose(table.X[:, 2], [0.0, 100.0, 100.0], rtol=1e-5, atol=1e-4)
    entry = bf.load_manifest(cache_dir)["families"]["eye_motion"]["recordings"]["01_easy_alert"]
    assert entry["n_dt_fallback"] == n - 1
    assert entry["fps"] == 10.0
    assert entry["n_missing_frames"] == n - 1

    default_table = bf.load_table(cache_dir, "eye_motion", "01_easy_sleepy")
    # default fps 30 -> 10 px / (1/30 s) = 300 px/s
    np.testing.assert_allclose(
        default_table.X[:, 2], [0.0, 300.0, 300.0], rtol=1e-5, atol=1e-4
    )
    default_entry = bf.load_manifest(cache_dir)["families"]["eye_motion"]["recordings"][
        "01_easy_sleepy"
    ]
    assert default_entry["fps"] == 30.0
    assert default_entry["n_dt_fallback"] == n - 1


# ---------------------------------------------------------------------------
# F5: gaze_angular
# ---------------------------------------------------------------------------


def test_gaze_angular_values_and_invalid_vectors(tmp_path):
    key = "01_easy_alert"
    n = 6
    xyz = [
        [1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0],  # non-unit input -> normalised to +y
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 0.0],  # zero vector -> invalid, interpolated between z and y
        [0.0, 1.0, 0.0],
    ]
    records = [
        {"frame_idx": t + 1, "timestamp": 0.5 * t, "gaze_xyz": xyz[t]}
        for t in range(n)
    ]
    eye_arrays = {
        "ear_l": np.zeros(n + 1),
        "ear_r": np.zeros(n + 1),
        "mar": np.zeros(n + 1),
        "fps": np.array([2.0]),
    }
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records, eye=eye_arrays)
    cache_dir, result = _cache(tmp_path, jsonl, eye, families=("gaze_angular",))
    assert result["ok"] is True
    table = bf.load_table(cache_dir, "gaze_angular", key)
    assert table.X.shape == (n, 2)
    assert table.feature_names == ["omega", "alpha"]

    # dt = 0.5 s.  theta_t = atan2(||cross||, dot):
    # t1: (1,0,0)->(0,1,0) = pi/2; t2: 0; t3: pi/2;
    # t4: (0,0,1)->(0,1/sqrt2,1/sqrt2) = pi/4; t5: pi/4.
    omega = np.array([0.0, math.pi, 0.0, math.pi, math.pi / 2.0, math.pi / 2.0])
    alpha = np.zeros(n)
    alpha[1:] = (omega[1:] - omega[:-1]) / 0.5
    np.testing.assert_allclose(table.X[:, 0], omega, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(table.X[:, 1], alpha, rtol=1e-5, atol=1e-5)
    assert table.X[0, 0] == 0.0 and table.X[0, 1] == 0.0

    manifest = bf.load_manifest(cache_dir)
    entry = manifest["families"]["gaze_angular"]["recordings"][key]
    assert entry["n_xyz_invalid"] == 1
    assert entry["n_dt_fallback"] == 0
    assert entry["n_vector_fallback"] == 0
    assert entry["n_missing_frames"] == 1
    assert entry["missing_rate"] == pytest.approx(1.0 / 6.0)

    # a recording with no valid gaze_xyz at all -> finite zeros, no NaN/Inf
    key2 = "01_easy_sleepy"
    records2 = [{"frame_idx": t + 1, "timestamp": 0.5 * t} for t in range(4)]
    _write_recording(
        jsonl,
        eye,
        key2,
        records=records2,
        eye={
            "ear_l": np.zeros(5),
            "ear_r": np.zeros(5),
            "mar": np.zeros(5),
            "fps": np.array([2.0]),
        },
    )
    cache2, result2 = _cache(tmp_path, jsonl, eye, name="case2", families=("gaze_angular",))
    assert result2["ok"] is True
    table2 = bf.load_table(cache2, "gaze_angular", key2)
    assert np.isfinite(table2.X).all()
    np.testing.assert_allclose(table2.X, np.zeros((4, 2)))
    entry2 = bf.load_manifest(cache2)["families"]["gaze_angular"]["recordings"][key2]
    assert entry2["n_xyz_invalid"] == 4
    assert entry2["n_missing_frames"] == 4
    assert entry2["missing_rate"] == 1.0


# ---------------------------------------------------------------------------
# F6 / F7: ear and mar
# ---------------------------------------------------------------------------


def test_ear_mar_alignment_linear_fill_and_all_missing(tmp_path):
    key = "01_easy_alert"
    n = 5
    records = [{"frame_idx": t + 1, "timestamp": t / 30.0} for t in range(n)]
    eye_arrays = {
        # frame 0 is the dropped extra eye frame (99.0 markers)
        "ear_l": np.array([99.0, 0.1, 0.2, np.nan, 0.4, 0.5]),
        "ear_r": np.array([99.0, 0.2, np.nan, np.nan, 0.8, 1.0]),
        "mar": np.array([99.0, 0.1, 0.2, 0.3, np.nan, 0.5]),
        "fps": np.array([30.0]),
    }
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records, eye=eye_arrays)

    # second recording: leading/trailing gaps + all-missing channels
    key3 = "01_hard_alert"
    records3 = [{"frame_idx": t + 1, "timestamp": t / 30.0} for t in range(4)]
    eye3 = {
        "ear_l": np.array([99.0, np.nan, 0.2, 0.3, np.nan]),
        "ear_r": np.array([99.0, np.nan, np.nan, np.nan, np.nan]),
        "mar": np.array([99.0, np.nan, np.nan, np.nan, np.nan]),
        "fps": np.array([30.0]),
    }
    _write_recording(jsonl, eye, key3, records=records3, eye=eye3)

    cache_dir, result = _cache(tmp_path, jsonl, eye, families=("ear", "mar"))
    assert result["ok"] is True
    ear = bf.load_table(cache_dir, "ear", key)
    mar = bf.load_table(cache_dir, "mar", key)
    assert ear.X.shape == (n, 2) and mar.X.shape == (n, 1)
    np.testing.assert_allclose(ear.X[:, 0], [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ear.X[:, 1], [0.2, 0.4, 0.6, 0.8, 1.0], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(mar.X[:, 0], [0.1, 0.2, 0.3, 0.4, 0.5], rtol=1e-6, atol=1e-6)
    assert ear.feature_names == ["ear_left", "ear_right"]
    assert mar.feature_names == ["mar"]
    assert ear.frame_idx.tolist() == [1, 2, 3, 4, 5]

    manifest = bf.load_manifest(cache_dir)
    ear_entry = manifest["families"]["ear"]["recordings"][key]
    assert ear_entry["n_missing_frames"] == 2
    assert ear_entry["n_ear_left_missing"] == 1
    assert ear_entry["n_ear_right_missing"] == 2
    assert ear_entry["missing_rate"] == pytest.approx(2.0 / 5.0)
    mar_entry = manifest["families"]["mar"]["recordings"][key]
    assert mar_entry["n_mar_missing"] == 1
    assert mar_entry["n_missing_frames"] == 1
    assert mar_entry["missing_rate"] == pytest.approx(1.0 / 5.0)

    # edge gaps take the nearest valid value (numpy.interp convention);
    # channels with no valid value are filled with 0.
    ear3 = bf.load_table(cache_dir, "ear", key3)
    np.testing.assert_allclose(ear3.X[:, 0], [0.2, 0.2, 0.3, 0.3], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(ear3.X[:, 1], [0.0, 0.0, 0.0, 0.0], atol=0.0)
    mar3 = bf.load_table(cache_dir, "mar", key3)
    np.testing.assert_allclose(mar3.X, np.zeros((4, 1)), atol=0.0)
    entry3 = manifest["families"]["ear"]["recordings"][key3]
    assert entry3["n_ear_left_missing"] == 2
    assert entry3["n_ear_right_missing"] == 4
    assert entry3["n_missing_frames"] == 4
    assert entry3["missing_rate"] == 1.0
    assert manifest["families"]["mar"]["recordings"][key3]["missing_rate"] == 1.0
    assert np.isfinite(ear3.X).all() and np.isfinite(mar3.X).all()


# ---------------------------------------------------------------------------
# F8: face_landmarks
# ---------------------------------------------------------------------------


def test_face_landmarks_normalization_interpolation_and_zero_fill(tmp_path):
    key = "01_easy_alert"
    n = 6
    records: list[dict] = []
    raw_valid: dict[int, np.ndarray] = {}
    for t in range(n):
        record, points, (cx, cy, scale) = _face_record(
            t, drop_landmarks=(t == 2), drop_bbox=(t == 4)
        )
        records.append(record)
        if t not in (2, 4):
            raw_valid[t] = ((np.asarray(points) - np.array([cx, cy])) / scale).reshape(-1)
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records)

    # same normalised geometry on a shifted, scaled face (scale 2.5, shifted centre)
    key2 = "01_easy_sleepy"
    records2 = [_face_record(t, center=(137.0, 29.0), scale=2.5)[0] for t in range(4)]
    _write_recording(jsonl, eye, key2, records=records2)
    # landmarks entirely missing -> zero fill
    key3 = "01_hard_alert"
    records3 = [_face_record(t, drop_landmarks=True)[0] for t in range(4)]
    _write_recording(jsonl, eye, key3, records=records3)

    cache_dir, result = _cache(tmp_path, jsonl, eye, families=("face_landmarks",))
    assert result["ok"] is True
    table = bf.load_table(cache_dir, "face_landmarks", key)
    assert table.X.shape == (n, 70)
    assert table.X.dtype == np.float32
    assert table.feature_names == list(bf.FAMILY_CHANNELS["face_landmarks"])
    assert "pitch" not in table.feature_names
    assert "landmark_missing" not in table.feature_names

    expected = np.zeros((n, 70))
    for t, vector in raw_valid.items():
        expected[t] = vector
    # frame 2 (missing landmarks) and frame 4 (missing bbox) are interior gaps
    expected[2] = (expected[1] + expected[3]) / 2.0
    expected[4] = (expected[3] + expected[5]) / 2.0
    np.testing.assert_allclose(table.X, expected, rtol=1e-5, atol=1e-5)
    assert np.isfinite(table.X).all()
    meta = table.meta
    assert meta["n_missing_frames"] == 2
    assert meta["n_missing_landmarks"] == 2
    assert meta["n_missing_landmark_field"] == 1
    assert meta["n_missing_bbox_field"] == 1
    assert meta["missing_rate"] == pytest.approx(2.0 / 6.0)

    # bbox centre/scale invariance: normalised values match the unit-scale face
    table2 = bf.load_table(cache_dir, "face_landmarks", key2)
    assert np.isfinite(table2.X).all()
    for t in range(4):
        np.testing.assert_allclose(table2.X[t], expected[t], rtol=1e-5, atol=1e-5)

    # all frames bad -> zeros, counted in metadata
    table3 = bf.load_table(cache_dir, "face_landmarks", key3)
    assert np.isfinite(table3.X).all()
    np.testing.assert_allclose(table3.X, np.zeros((4, 70)), atol=0.0)
    assert table3.meta["n_missing_landmarks"] == 4
    assert table3.meta["n_missing_landmark_field"] == 4
    assert table3.meta["n_missing_bbox_field"] == 0
    assert table3.meta["missing_rate"] == 1.0


def test_face_landmarks_missing_17_frames_are_interpolated(tmp_path):
    key = "01_easy_alert"
    n = 40
    missing = set(range(4, 21))
    assert len(missing) == 17
    records = [
        _face_record(t, drop_landmarks=(t in missing))[0] for t in range(n)
    ]
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    _write_recording(jsonl, eye, key, records=records)
    cache_dir, result = _cache(tmp_path, jsonl, eye, families=("face_landmarks",))
    assert result["ok"] is True
    table = bf.load_table(cache_dir, "face_landmarks", key)
    assert table.X.shape == (n, 70)
    assert np.isfinite(table.X).all()
    assert table.meta["n_missing_landmarks"] == 17
    assert table.meta["n_missing_landmark_field"] == 17
    assert table.meta["n_missing_bbox_field"] == 0
    assert table.meta["missing_rate"] == pytest.approx(17.0 / 40.0)
    # sane non-missing value: normalised landmark 0 at t=0
    k = np.arange(35, dtype=np.float64)
    expected_t0 = np.stack(
        [(k - 17.0) * 0.7, (k - 17.0) * 0.4 + (k % 3) * 0.1], axis=1
    ).reshape(-1) / math.sqrt(40.0 * 60.0)
    np.testing.assert_allclose(table.X[0], expected_t0, rtol=1e-5, atol=1e-5)
    # all 17 missing frames are interior: linear between frame 3 and frame 21
    for t in missing:
        expected = table.X[3] + (table.X[21] - table.X[3]) * ((t - 3) / (21 - 3))
        np.testing.assert_allclose(table.X[t], expected, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# Caching: reuse, corruption-triggered rebuild, incremental build, force
# ---------------------------------------------------------------------------


def test_cache_reuse_incremental_and_force(tmp_path):
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    keys = [
        f"01_{task}_{state}"
        for task in ("easy", "hard")
        for state in ("alert", "sleepy")
    ]
    for index, key in enumerate(keys):
        _write_recording(jsonl, eye, key, n=10, seed=index)
    cache_dir = tmp_path / "cache" / "features"
    families = ("ear", "mar")

    r1 = bf.build_feature_cache(jsonl, eye, cache_dir, families=families)
    assert r1["n_built"] == 8 and r1["n_skipped"] == 0
    assert r1["ok"] is True
    manifest1 = bf.load_manifest(cache_dir)
    ear_paths = {
        key: cache_dir / "features" / "ear" / f"{key}.npz" for key in keys
    }
    mtimes = {key: path.stat().st_mtime_ns for key, path in ear_paths.items()}

    # second identical build: everything reused, files untouched
    r2 = bf.build_feature_cache(jsonl, eye, cache_dir, families=families)
    assert r2["n_built"] == 0 and r2["n_skipped"] == 8
    assert r2["n_built_by_family"] == {"ear": 0, "mar": 0}
    for key, path in ear_paths.items():
        assert path.stat().st_mtime_ns == mtimes[key]
        assert (
            bf.load_manifest(cache_dir)["families"]["ear"]["recordings"][key]["built_at"]
            == manifest1["families"]["ear"]["recordings"][key]["built_at"]
        )
    assert r2["ok"] is True

    # force=True rebuilds every requested recording
    r3 = bf.build_feature_cache(jsonl, eye, cache_dir, families=families, force=True)
    assert r3["n_built"] == 8 and r3["n_skipped"] == 0
    for key, path in ear_paths.items():
        assert path.stat().st_mtime_ns != mtimes[key]
    assert bf.validate_feature_cache(cache_dir, families=families)["ok"] is True

    # a corrupted cached npz (NaN) is detected and recomputed with force=False
    target = ear_paths[keys[0]]
    payload = _read_npz_payload(target)
    bad = dict(payload)
    bad["X"] = np.full_like(payload["X"], np.nan)
    _write_npz_payload(target, bad)
    r4 = bf.build_feature_cache(jsonl, eye, cache_dir, families=("ear",))
    assert r4["n_built_by_family"] == {"ear": 1}
    assert r4["n_skipped_by_family"] == {"ear": 3}
    repaired = bf.load_table(cache_dir, "ear", keys[0])
    assert np.isfinite(repaired.X).all()

    # incremental: a new subject (4 new recordings) is added and built while
    # the existing recordings remain cached
    new_keys = [
        f"02_{task}_{state}"
        for task in ("easy", "hard")
        for state in ("alert", "sleepy")
    ]
    for index, key in enumerate(new_keys):
        _write_recording(jsonl, eye, key, n=10, seed=10 + index)
    r5 = bf.build_feature_cache(jsonl, eye, cache_dir, families=families)
    assert r5["n_recordings"] == 8
    assert r5["n_built"] == 8 and r5["n_skipped"] == 8
    manifest5 = bf.load_manifest(cache_dir)
    assert len(manifest5["families"]["ear"]["recordings"]) == 8
    assert set(manifest5["recordings"]) == set(keys + new_keys)
    assert r5["ok"] is True

    # force on a single family rebuilds only that family
    r6 = bf.build_feature_cache(jsonl, eye, cache_dir, families=("ear",), force=True)
    assert r6["n_built_by_family"] == {"ear": 8}
    assert r6["n_skipped_by_family"] == {"ear": 0}
    manifest6 = bf.load_manifest(cache_dir)
    assert len(manifest6["families"]["mar"]["recordings"]) == 8
    assert bf.validate_feature_cache(cache_dir, families=families)["ok"] is True


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_validate_feature_cache_reports_ok_and_detects_corruption(tmp_path):
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    keys = _make_dataset(jsonl, eye, n=10)
    cache_dir, result = _cache(tmp_path, jsonl, eye)
    assert result["ok"] is True

    report = bf.validate_feature_cache(cache_dir)
    assert report["ok"] is True
    assert report["valid"] is True
    assert report["failures"] == []
    assert report["n_recordings"] == 8
    assert report["n_subjects"] == 2
    assert report["partial"] is True
    assert report["require_full_grid"] is False
    # a 2-subject cache is partial: the other 72 grid keys are reported as missing
    assert report["missing_keys"] == sorted(
        set(bf.expected_recording_keys()) - set(keys)
    )
    assert len(report["missing_keys"]) == 72
    assert report["unexpected_keys"] == []
    for family in bf.FAMILIES:
        fam_report = report["families"][family]
        assert fam_report["ok"] is True
        assert fam_report["dim"] == bf.FAMILY_DIMS[family]
        assert fam_report["n_recordings"] == 8
        assert fam_report["n_subjects"] == 2
        assert fam_report["channels_ok"] is True
        assert fam_report["dims_ok"] is True
        assert fam_report["frame_axis_ok"] is True
        assert fam_report["finite_ok"] is True
        assert fam_report["dtype_ok"] is True
        assert fam_report["missing_files"] == []

    ear_path = cache_dir / "features" / "ear" / f"{keys[0]}.npz"
    good_ear = _read_npz_payload(ear_path)

    # (a) NaN in X
    bad = dict(good_ear)
    bad["X"] = good_ear["X"].copy()
    bad["X"][0, 0] = np.nan
    _write_npz_payload(ear_path, bad)
    report = bf.validate_feature_cache(cache_dir)
    assert report["ok"] is False
    assert report["families"]["ear"]["finite_ok"] is False
    assert any("non-finite" in failure for failure in report["failures"])
    assert any("NaN" in failure for failure in report["failures"])
    _write_npz_payload(ear_path, good_ear)
    assert bf.validate_feature_cache(cache_dir)["ok"] is True

    # (b) wrong channel count
    bad = dict(good_ear)
    bad["X"] = good_ear["X"][:, :1]
    _write_npz_payload(ear_path, bad)
    report = bf.validate_feature_cache(cache_dir)
    assert report["ok"] is False
    assert report["families"]["ear"]["dims_ok"] is False
    assert any("dim" in failure for failure in report["failures"])
    _write_npz_payload(ear_path, good_ear)
    assert bf.validate_feature_cache(cache_dir)["ok"] is True

    # (c) frame axis mismatch between families
    motion_path = cache_dir / "features" / "eye_motion" / f"{keys[0]}.npz"
    good_motion = _read_npz_payload(motion_path)
    bad = dict(good_motion)
    bad["frame_idx"] = good_motion["frame_idx"] + 1
    _write_npz_payload(motion_path, bad)
    report = bf.validate_feature_cache(cache_dir)
    assert report["ok"] is False
    assert report["families"]["eye_motion"]["frame_axis_ok"] is False
    assert any("frame axis" in failure for failure in report["failures"])
    _write_npz_payload(motion_path, good_motion)
    assert bf.validate_feature_cache(cache_dir)["ok"] is True

    # (d) missing cache file
    ear_path.unlink()
    report = bf.validate_feature_cache(cache_dir)
    assert report["ok"] is False
    assert report["families"]["ear"]["missing_files"]
    assert any("missing cache file" in failure for failure in report["failures"])
    # rebuild repairs the single missing file
    rebuilt = bf.build_feature_cache(jsonl, eye, cache_dir, families=("ear",))
    assert rebuilt["n_built_by_family"] == {"ear": 1}
    assert bf.validate_feature_cache(cache_dir)["ok"] is True


def test_validate_full_20_subject_grid(tmp_path):
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    keys = list(bf.expected_recording_keys())
    assert len(keys) == 80
    for key in keys:
        records = [{"frame_idx": t + 1, "timestamp": t / 30.0} for t in range(3)]
        eye_arrays = {
            "ear_l": np.full(4, 0.2),
            "ear_r": np.full(4, 0.2),
            "mar": np.full(4, 0.1),
            "fps": np.array([30.0]),
        }
        _write_recording(jsonl, eye, key, records=records, eye=eye_arrays)
    cache_dir = tmp_path / "cache" / "features"
    result = bf.build_feature_cache(jsonl, eye, cache_dir, families=("mar",))
    assert result["n_recordings"] == 80 and result["n_built"] == 80
    report = bf.validate_feature_cache(cache_dir, families=("mar",))
    assert report["ok"] is True, report["failures"]
    assert report["n_recordings"] == 80
    assert report["n_subjects"] == 20
    assert report["expected_recordings"] == 80
    assert report["require_full_grid"] is True
    assert report["partial"] is False
    assert report["missing_keys"] == [] and report["unexpected_keys"] == []
    assert report["families"]["mar"]["n_subjects"] == 20
    assert bf.load_recording_meta(cache_dir, family="mar")[0]["key"] == "01_easy_alert"
    assert len(bf.load_recording_meta(cache_dir, family="mar")) == 80

    # removing one recording leaves 19 complete subjects + 3 cells -> grid incomplete
    moved = tmp_path / "moved"
    moved.mkdir()
    (jsonl / "20_hard_sleepy.jsonl").rename(moved / "20_hard_sleepy.jsonl")
    rebuilt = bf.build_feature_cache(
        jsonl, eye, cache_dir, families=("mar",), force=True
    )
    assert rebuilt["n_recordings"] == 79
    report2 = bf.validate_feature_cache(cache_dir, families=("mar",))
    assert report2["ok"] is False
    assert report2["missing_keys"] == ["20_hard_sleepy"]
    assert report2["n_subjects"] == 20
    assert report2["require_full_grid"] is True
    assert report2["partial"] is True
    assert any("grid incomplete" in failure for failure in report2["failures"])
    # the per-family checks themselves still pass; the grid failure is cache-level
    assert report2["families"]["mar"]["ok"] is True
    assert report2["families"]["mar"]["n_recordings"] == 79

    # explicitly relaxing the full-grid requirement turns missing keys into warnings
    relaxed = bf.validate_feature_cache(
        cache_dir, families=("mar",), require_full_grid=False
    )
    assert relaxed["ok"] is True
    assert relaxed["missing_keys"] == ["20_hard_sleepy"]
    assert relaxed["partial"] is True
    assert relaxed["warnings"]


# ---------------------------------------------------------------------------
# Errors / argument validation
# ---------------------------------------------------------------------------


def test_load_errors_are_clear(tmp_path):
    with pytest.raises(FileNotFoundError):
        bf.load_manifest(tmp_path / "does_not_exist")
    empty_cache = tmp_path / "empty" / "cache" / "features"
    with pytest.raises(FileNotFoundError):
        bf.load_table(empty_cache, "ear", "01_easy_alert")
    with pytest.raises(FileNotFoundError):
        bf.load_recording_meta(empty_cache)
    with pytest.raises(ValueError):
        bf.load_table(empty_cache, "not_a_family", "01_easy_alert")
    with pytest.raises(ValueError):
        bf.load_table(empty_cache, "ear", "not-a-valid-key")

    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    keys = _make_dataset(jsonl, eye, n=8)
    cache_dir, _ = _cache(tmp_path, jsonl, eye, families=("ear",))
    # family not built into the manifest
    with pytest.raises(KeyError):
        bf.load_recording_meta(cache_dir, family="mar")
    # family known but file not built
    with pytest.raises(FileNotFoundError):
        bf.load_table(cache_dir, "mar", keys[0])
    # malformed key -> ValueError, even though the file does not exist
    with pytest.raises(ValueError):
        bf.load_table(cache_dir, "ear", "bad-key")
    # validate on a directory without manifest returns a report, never raises
    report = bf.validate_feature_cache(tmp_path / "no_cache")
    assert report["ok"] is False and report["failures"]


def test_build_argument_validation(tmp_path):
    jsonl = tmp_path / "jsonl"
    eye = tmp_path / "eye"
    jsonl.mkdir()
    eye.mkdir()
    cache_dir = tmp_path / "cache" / "features"
    with pytest.raises(ValueError, match="unknown feature family"):
        bf.build_feature_cache(jsonl, eye, cache_dir, families=("not_a_family",))
    with pytest.raises(ValueError, match="at least one"):
        bf.build_feature_cache(jsonl, eye, cache_dir, families=())
    with pytest.raises(FileNotFoundError):
        bf.build_feature_cache(jsonl, eye, cache_dir)  # no JSONL recordings yet
    with pytest.raises(ValueError, match="eye_offset"):
        bf.build_feature_cache(jsonl, eye, cache_dir, eye_offset=2)
    assert not (cache_dir / "features").exists()
