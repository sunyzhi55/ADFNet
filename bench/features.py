"""Unified per-frame feature families for the FatigueGuard bench suite.

This module is a self-contained implementation (standard library + numpy only)
of the eight per-frame feature families defined in ``EXPERIMENT_SUITE_SPEC.md``
section 2 and ``Feature_choice.md``.  Both projects (ADFNet and
Fatigue-Contrast-exp) carry an identical, independent copy of this file; there
is no cross-project import.

Cache layout
------------
``cache_dir`` is the cache base directory, e.g. ``outputs/cache``.
Everything this module reads/writes lives under it:

    <cache_dir>/features/manifest.json
    <cache_dir>/features/{family}/{subject}_{task}_{state}.npz

(The extra ``features`` sub-directory is intentional: callers pass
``outputs/cache`` and all public helpers resolve the same root.)

Each npz stores ``X`` (float32 ``[T, C]``), ``frame_idx`` (int64 ``[T]``, the
original JSONL frame numbers in row order), ``feature_names`` (str ``[C]``) and
``meta_json`` (JSON string with recording metadata).  The manifest records the
channel names, per-recording frame counts, alignment information, missing
rates, build times and per-recording metadata.

Frame alignment
---------------
Every one of the 80 eye-metrics npz files has one more frame than the matching
JSONL.  ``eye_offset="auto"`` therefore resolves per recording:

* ``n_eye == n_jsonl``      -> offset 0 (use the eye arrays as-is);
* ``n_eye == n_jsonl + 1``  -> offset 1 (drop eye frame 0);
* anything else             -> clear ``ValueError``.

Explicit offsets ``0`` / ``1`` require exactly ``n_eye == n_jsonl + offset``.
After alignment all families share the JSONL frame axis and window start
indices.  The resolved offset, ``n_jsonl`` and ``n_eye`` are stored per
recording (and per family) in the manifest.

Missing-value conventions (all outputs are finite)
--------------------------------------------------
* ``gaze_target_deviation``: use ``deviation_px_after_calibrate``; when it is
  missing/invalid fall back to ``||gaze - target_xy_px||`` for easy and
  ``min ||gaze - target_centers_xy_px||`` for hard, where gaze prefers
  ``gaze_screen_tf_calibrate_xy_px`` and then ``gaze_screen_xy_px``.  Frames
  that are still unavailable are filled with 0 (legacy ADF behaviour).
* ``gaze_target_deviation_adf``: drift is exactly the F1 value; ``diff`` is the
  first difference (frame 0 = 0); ``local_mean`` is the causal mean over the
  current and previous 15 frames.
* ``eye_position``: calibrated gaze with raw-gaze fallback, then forward fill
  followed by backward fill; anything left is 0.  No normalisation.
* ``eye_motion``: dx/dy are adjacent-frame differences of the filled gaze
  position (frame 0 = 0); ``speed = sqrt(dx^2 + dy^2) / dt`` where ``dt`` is the
  timestamp difference and invalid/missing/non-positive ``dt`` falls back to
  ``1 / fps`` (fps from the eye npz, default 30).
* ``gaze_angular``: ``gaze_xyz`` is normalised to a unit vector; missing or
  zero-norm vectors are component-wise linearly interpolated (nearest valid
  vector at the ends), re-normalised, and a neutral ``[1, 0, 0]`` is used only
  if no valid vector exists.  ``theta = atan2(||g_a x g_b||, g_a . g_b)``,
  ``omega = theta / dt`` and ``alpha = diff(omega) / dt`` (first frame 0).
* ``ear`` / ``mar``: aligned eye arrays, column-wise linear interpolation
  (nearest valid value at the ends, as ``numpy.interp`` does) and 0 for
  channels with no valid value at all.
* ``face_landmarks``: 35 points x 2 from ``facial_landmark_35``; per frame
  subtract the ``face_detection_bbox`` centre and divide by
  ``sqrt(width * height)``.  Frames with missing/invalid landmarks or bbox are
  linearly interpolated per dimension (nearest valid value at the ends) and
  channels with no valid frame are filled with 0.  ``pitch``/``yaw`` and
  ``landmark_missing`` are *not* channels.

``missing_rate`` in the manifest is ``n_missing_frames / n_frames`` where
``n_missing_frames`` counts frames whose source input was missing/invalid (or
that had to be imputed); family-specific counters (``n_dt_fallback``,
``n_missing_landmarks``, ``n_fallback_used`` ...) are stored next to it.

The public loader ``load_table`` returns a :class:`FeatureTable` dataclass with
``X``, ``frame_idx``, ``feature_names`` and ``meta`` attributes (and also
supports ``X, feature_names, meta = load_table(...)`` unpacking).
"""

from __future__ import annotations

import ast
import json
import math
import os
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

__all__ = [
    "FAMILIES",
    "FAMILY_DIMS",
    "FEATURE_NAMES",
    "FAMILY_CHANNELS",
    "CHANNEL_NAMES",
    "REFERENCE_FAMILY",
    "LOCAL_MEAN_SIZE",
    "DEFAULT_FPS",
    "EXPECTED_SUBJECTS",
    "EXPECTED_TASKS",
    "EXPECTED_STATES",
    "FeatureTable",
    "expected_recording_keys",
    "recording_key",
    "parse_recording_key",
    "cache_features_root",
    "manifest_path",
    "table_path",
    "build_feature_cache",
    "load_manifest",
    "load_table",
    "load_recording_meta",
    "validate_feature_cache",
]

# ---------------------------------------------------------------------------
# Constants: families, dimensions and exact channel names
# ---------------------------------------------------------------------------

FAMILIES: tuple[str, ...] = (
    "gaze_target_deviation",
    "gaze_target_deviation_adf",
    "eye_position",
    "eye_motion",
    "gaze_angular",
    "ear",
    "mar",
    "face_landmarks",
)

REFERENCE_FAMILY: str = "gaze_target_deviation_adf"
LOCAL_MEAN_SIZE: int = 16
DEFAULT_FPS: float = 30.0
VECTOR_EPS: float = 1e-8
_FACE_LANDMARK_POINTS: int = 35
SCHEMA_VERSION: int = 1
CACHE_SUBDIR: str = "features"


def _face_channel_names() -> tuple[str, ...]:
    return tuple(
        f"lm{index:02d}_{axis}"
        for index in range(_FACE_LANDMARK_POINTS)
        for axis in ("x", "y")
    )


FEATURE_NAMES: dict[str, tuple[str, ...]] = {
    "gaze_target_deviation": ("deviation",),
    "gaze_target_deviation_adf": ("drift", "diff", "local_mean"),
    "eye_position": ("gaze_x", "gaze_y"),
    "eye_motion": ("dx", "dy", "speed"),
    "gaze_angular": ("omega", "alpha"),
    "ear": ("ear_left", "ear_right"),
    "mar": ("mar",),
    "face_landmarks": _face_channel_names(),
}
# Friendly aliases (all point at the same mapping).
FAMILY_CHANNELS: dict[str, tuple[str, ...]] = FEATURE_NAMES
CHANNEL_NAMES: dict[str, tuple[str, ...]] = FEATURE_NAMES

FAMILY_DIMS: dict[str, int] = {
    family: len(FEATURE_NAMES[family]) for family in FAMILIES
}

EXPECTED_SUBJECTS: tuple[str, ...] = tuple(f"{index:02d}" for index in range(1, 21))
EXPECTED_TASKS: tuple[str, ...] = ("easy", "hard")
EXPECTED_STATES: tuple[str, ...] = ("alert", "sleepy")
EXPECTED_N_RECORDINGS: int = (
    len(EXPECTED_SUBJECTS) * len(EXPECTED_TASKS) * len(EXPECTED_STATES)
)

_STATE_FROM_LABEL: dict[int, str] = {0: "alert", 1: "sleepy"}
_LABEL_FROM_STATE: dict[str, int] = {"alert": 0, "sleepy": 1, "sleep": 1}
_EYE_ALIGNMENT_KEYS: tuple[str, ...] = ("ear_l", "ear_r", "mar")


def expected_recording_keys() -> tuple[str, ...]:
    """Return the fixed 20 subjects x easy/hard x alert/sleepy key grid (80)."""
    return tuple(
        f"{subject}_{task}_{state}"
        for subject in EXPECTED_SUBJECTS
        for task in EXPECTED_TASKS
        for state in EXPECTED_STATES
    )


# ---------------------------------------------------------------------------
# Feature table container
# ---------------------------------------------------------------------------


@dataclass
class FeatureTable:
    """One cached per-frame feature table for one recording.

    Attributes
    ----------
    X:
        ``float32`` array of shape ``[T, C]`` (frames x channels); always finite.
    frame_idx:
        ``int64`` array of shape ``[T]`` with the original JSONL frame numbers
        in row order (identical across families for the same recording).
    feature_names:
        List of ``C`` channel names in the exact order of the columns of ``X``.
    meta:
        Recording metadata dict (key, subject_id, task_type, label, n_frames,
        family, n_channels, path, missing_rate, n_jsonl, n_eye, eye_offset,
        alignment_rule, built_at, family-specific counters, ...).  ``path`` is
        the absolute path of the npz file on disk.

    The dataclass also supports three-value tuple unpacking for convenience:
    ``X, feature_names, meta = load_table(cache_dir, family, key)``.
    """

    X: np.ndarray
    frame_idx: np.ndarray
    feature_names: list[str]
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.X = np.asarray(self.X, dtype=np.float32)
        self.frame_idx = np.asarray(self.frame_idx, dtype=np.int64).reshape(-1)
        self.feature_names = [str(name) for name in self.feature_names]
        if not isinstance(self.meta, dict):
            raise TypeError(f"meta must be a dict, got {type(self.meta).__name__}")
        if self.X.ndim != 2:
            raise ValueError(f"X must be 2-D [n_frames, C], got shape {self.X.shape}")
        if len(self.X) != len(self.frame_idx):
            raise ValueError(
                f"X has {len(self.X)} rows but frame_idx has {len(self.frame_idx)} entries"
            )
        if len(self.feature_names) != self.X.shape[1]:
            raise ValueError(
                f"feature_names has {len(self.feature_names)} entries for "
                f"{self.X.shape[1]} channels"
            )

    @property
    def n_frames(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_channels(self) -> int:
        return int(self.X.shape[1])

    @property
    def family(self) -> str:
        return str(self.meta.get("family", ""))

    @property
    def key(self) -> str:
        return str(self.meta.get("key", ""))

    def __iter__(self) -> Iterator[Any]:
        # Deliberately yields (X, feature_names, meta): the tuple form allowed
        # by the spec.  frame_idx is available as an attribute only.
        yield self.X
        yield self.feature_names
        yield self.meta


# ---------------------------------------------------------------------------
# Recording-key helpers
# ---------------------------------------------------------------------------


def parse_recording_key(key: str) -> tuple[str, str, int]:
    """Parse ``"01_easy_alert"`` -> ``("01", "easy", 0)``.

    ``"1_easy_alert"`` is normalised to subject ``"01"``; ``"sleep"`` is
    accepted as an alias for ``"sleepy"`` (label 1).  Raises ``ValueError``
    for anything else.
    """
    text = str(key).strip()
    parts = text.split("_")
    if len(parts) != 3:
        raise ValueError(
            f"invalid recording key {key!r}: expected '{{subject}}_{{task}}_{{state}}' "
            "such as '01_easy_alert'"
        )
    subject, task, state = parts
    if not subject.isdigit():
        raise ValueError(f"invalid subject id in recording key {key!r}")
    subject = subject.zfill(2)
    task = task.lower()
    if task not in ("easy", "hard"):
        raise ValueError(f"invalid task type in recording key {key!r}: {task!r}")
    state = state.lower()
    if state not in _LABEL_FROM_STATE:
        raise ValueError(f"invalid state in recording key {key!r}: {state!r}")
    return subject, task, int(_LABEL_FROM_STATE[state])


def recording_key(subject, task, label) -> str:
    """Canonical key ``{subject:02d}_{task}_{state}`` from its components."""
    subject_id = str(subject).strip()
    subject_id = subject_id.zfill(2) if subject_id.isdigit() else subject_id
    task_type = str(task).strip().lower()
    if task_type not in ("easy", "hard"):
        raise ValueError(f"task must be 'easy' or 'hard', got {task!r}")
    try:
        label_int = int(label)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"label must be 0 (alert) or 1 (sleepy), got {label!r}") from exc
    if label_int not in _STATE_FROM_LABEL:
        raise ValueError(f"label must be 0 (alert) or 1 (sleepy), got {label!r}")
    return f"{subject_id}_{task_type}_{_STATE_FROM_LABEL[label_int]}"


def _canonical_key(key: str) -> str:
    subject, task, label = parse_recording_key(key)
    return f"{subject}_{task}_{_STATE_FROM_LABEL[label]}"


# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------


def cache_features_root(cache_dir) -> Path:
    """Root directory holding ``manifest.json`` and the family sub-directories.

    ``cache_dir`` is the cache base (``.../outputs/cache``); the returned path is
    ``<cache_dir>/features``.
    """
    return Path(cache_dir) / CACHE_SUBDIR


def manifest_path(cache_dir) -> Path:
    """Path of ``<cache_dir>/features/manifest.json``."""
    return cache_features_root(cache_dir) / "manifest.json"


def _family_dir(cache_dir, family: str) -> Path:
    return cache_features_root(cache_dir) / family


def table_path(cache_dir, family: str, key: str) -> Path:
    """Path of the cached npz for ``(family, key)``."""
    if family not in FAMILY_DIMS:
        raise ValueError(
            f"unknown feature family {family!r}; valid families: {list(FAMILIES)}"
        )
    return _family_dir(cache_dir, family) / f"{_canonical_key(key)}.npz"


# ---------------------------------------------------------------------------
# Small parsing / sanitising helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _py_scalar(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _finite_float(value: Any) -> float:
    """Best-effort conversion to a finite Python float; NaN when not possible."""
    if value is None or isinstance(value, bool):
        return math.nan
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return math.nan
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if math.isfinite(number) else math.nan


def _strip_json_text(value: Any) -> Any:
    """Accept JSON / Python-literal encoded strings for list-like fields."""
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            try:
                return ast.literal_eval(text)
            except (ValueError, SyntaxError):
                return None
    return value


def _as_floats(value: Any, length: int) -> np.ndarray | None:
    value = _strip_json_text(value)
    if not isinstance(value, (list, tuple)) or len(value) < length:
        return None
    numbers = [_finite_float(item) for item in value[:length]]
    if not all(math.isfinite(number) for number in numbers):
        return None
    return np.asarray(numbers, dtype=np.float64)


def _as_point(value: Any) -> np.ndarray | None:
    """Parse an ``[x, y]`` / ``[[x, y]]`` / ``{"x":..,"y":..}`` value."""
    value = _strip_json_text(value)
    if value is None:
        return None
    if isinstance(value, dict):
        x, y = _finite_float(value.get("x")), _finite_float(value.get("y"))
        if math.isfinite(x) and math.isfinite(y):
            return np.asarray([x, y], dtype=np.float64)
        return None
    if isinstance(value, (list, tuple)):
        if len(value) == 2 and not isinstance(value[0], (list, tuple, dict)):
            x, y = _finite_float(value[0]), _finite_float(value[1])
            if math.isfinite(x) and math.isfinite(y):
                return np.asarray([x, y], dtype=np.float64)
            return None
        if len(value) >= 1 and isinstance(value[0], (list, tuple, dict)):
            return _as_point(value[0])
    return None


def _as_points(value: Any) -> np.ndarray | None:
    """Parse a single ``[x, y]`` or a list of points into ``[N, 2]``."""
    value = _strip_json_text(value)
    if value is None:
        return None
    if isinstance(value, dict):
        point = _as_point(value)
        return None if point is None else point.reshape(1, 2)
    if not isinstance(value, (list, tuple)) or len(value) == 0:
        return None
    if len(value) == 2 and not isinstance(value[0], (list, tuple, dict)):
        point = _as_point(value)
        return None if point is None else point.reshape(1, 2)
    points = []
    for item in value:
        point = _as_point(item)
        if point is None:
            return None
        points.append(point)
    return np.asarray(points, dtype=np.float64)


def _bbox_geometry(value: Any) -> tuple[float, float, float] | None:
    """Return ``(center_x, center_y, sqrt(width * height))`` for bbox ``[x1,y1,x2,y2]``."""
    value = _strip_json_text(value)
    if not isinstance(value, (list, tuple)) or len(value) < 4:
        return None
    x1, y1, x2, y2 = (_finite_float(item) for item in value[:4])
    if not all(math.isfinite(item) for item in (x1, y1, x2, y2)):
        return None
    width = abs(x2 - x1)
    height = abs(y2 - y1)
    if width <= 0.0 or height <= 0.0:
        return None
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0, math.sqrt(width * height)


# ---------------------------------------------------------------------------
# Missing-value fill helpers
# ---------------------------------------------------------------------------


def _linear_interp_fill(X: np.ndarray) -> np.ndarray:
    """Column-wise linear interpolation along frames.

    Uses ``numpy.interp`` semantics: interior gaps are interpolated linearly,
    leading/trailing gaps take the nearest valid value, and a column with no
    valid value at all is filled with 0.  Returns a float64 copy.
    """
    out = np.array(X, dtype=np.float64, copy=True)
    was_1d = out.ndim == 1
    if was_1d:
        out = out.reshape(-1, 1)
    if out.ndim != 2:
        raise ValueError(f"_linear_interp_fill expects 1-D or 2-D input, got {out.shape}")
    n = out.shape[0]
    if n == 0:
        return out.reshape(-1) if was_1d else out
    positions = np.arange(n, dtype=np.float64)
    for column in range(out.shape[1]):
        col = out[:, column]
        valid = np.isfinite(col)
        if valid.all():
            continue
        if not valid.any():
            out[:, column] = 0.0
            continue
        out[:, column] = np.interp(positions, positions[valid], col[valid])
    return out.reshape(-1) if was_1d else out


def _ffill_bfill_fill(X: np.ndarray) -> np.ndarray:
    """Forward-fill, then backward-fill missing values; all-missing -> 0."""
    out = np.array(X, dtype=np.float64, copy=True)
    was_1d = out.ndim == 1
    if was_1d:
        out = out.reshape(-1, 1)
    if out.ndim != 2:
        raise ValueError(f"_ffill_bfill_fill expects 1-D or 2-D input, got {out.shape}")
    n = out.shape[0]
    if n == 0:
        return out.reshape(-1) if was_1d else out
    index = np.arange(n)
    for column in range(out.shape[1]):
        col = out[:, column]
        valid = np.isfinite(col)
        if valid.all():
            continue
        if not valid.any():
            out[:, column] = 0.0
            continue
        previous = np.maximum.accumulate(np.where(valid, index, -1))
        following = np.minimum.accumulate(np.where(valid, index, n)[::-1])[::-1]
        source = np.where(previous >= 0, previous, following)
        out[:, column] = col[source]
    return out.reshape(-1) if was_1d else out


# ---------------------------------------------------------------------------
# Raw signal extraction shared by several families
# ---------------------------------------------------------------------------


def _gaze_xy_track(records: Sequence[dict]) -> tuple[np.ndarray, dict[str, int]]:
    """Raw gaze screen positions with calibrated -> raw fallback (NaN if absent)."""
    xy = np.full((len(records), 2), np.nan, dtype=np.float64)
    n_primary_missing = 0
    n_fallback = 0
    for position, record in enumerate(records):
        point = _as_point(record.get("gaze_screen_tf_calibrate_xy_px"))
        if point is None:
            n_primary_missing += 1
            point = _as_point(record.get("gaze_screen_xy_px"))
            if point is not None:
                n_fallback += 1
        if point is not None:
            xy[position] = point
    stats = {
        "n_gaze_primary_missing": int(n_primary_missing),
        "n_gaze_fallback_used": int(n_fallback),
    }
    return xy, stats


def _gaze_filled(
    records: Sequence[dict],
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Filled gaze positions (ffill/bfill/0), mask of imputed frames and stats."""
    raw, stats = _gaze_xy_track(records)
    missing_mask = ~np.isfinite(raw).all(axis=1)
    filled = _ffill_bfill_fill(raw)
    stats = dict(stats)
    stats["n_missing_frames"] = int(missing_mask.sum())
    return filled, missing_mask, stats


def _target_distance(record: dict, gaze: np.ndarray, task_type: str) -> float | None:
    """Distance from gaze to the task target (easy: single; hard: nearest centre)."""
    if task_type == "hard":
        targets = _as_points(record.get("target_centers_xy_px"))
        if targets is None or len(targets) == 0:
            return None
        distances = np.linalg.norm(targets - gaze.reshape(1, 2), axis=1)
        return float(np.min(distances))
    if task_type == "easy":
        targets = _as_points(record.get("target_xy_px"))
        if targets is None or len(targets) == 0:
            return None
        return float(np.linalg.norm(gaze - targets[0]))
    raise ValueError(f"unknown task_type {task_type!r}; expected 'easy' or 'hard'")


def _deviation_series(
    records: Sequence[dict], task_type: str
) -> tuple[np.ndarray, dict[str, int]]:
    """F1 drift series (NaN -> 0) plus missing/fallback counters."""
    n = len(records)
    raw = np.full(n, np.nan, dtype=np.float64)
    n_field_missing = 0
    n_fallback = 0
    for position, record in enumerate(records):
        value = _finite_float(record.get("deviation_px_after_calibrate"))
        if math.isfinite(value):
            raw[position] = value
            continue
        n_field_missing += 1
        gaze = _as_point(record.get("gaze_screen_tf_calibrate_xy_px"))
        if gaze is None:
            gaze = _as_point(record.get("gaze_screen_xy_px"))
        if gaze is None:
            continue
        distance = _target_distance(record, gaze, task_type)
        if distance is None:
            continue
        raw[position] = distance
        n_fallback += 1
    missing_mask = ~np.isfinite(raw)
    n_unrecoverable = int(missing_mask.sum())
    drift = np.where(missing_mask, 0.0, raw)
    stats = {
        "n_missing_frames": n_unrecoverable,
        "n_unrecoverable": n_unrecoverable,
        "n_deviation_field_missing": int(n_field_missing),
        "n_fallback_used": int(n_fallback),
    }
    return drift, stats


def _frame_dt(records: Sequence[dict], fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Per-frame ``dt`` and a mask of frames that used the ``1/fps`` fallback."""
    n = len(records)
    try:
        fps_value = float(fps)
    except (TypeError, ValueError):
        fps_value = math.nan
    if not (math.isfinite(fps_value) and fps_value > 0.0):
        fps_value = DEFAULT_FPS
    fallback = 1.0 / fps_value
    dt = np.full(n, fallback, dtype=np.float64)
    fallback_mask = np.zeros(n, dtype=bool)
    for position in range(1, n):
        current = _finite_float(records[position].get("timestamp"))
        previous = _finite_float(records[position - 1].get("timestamp"))
        value = current - previous
        if math.isfinite(value) and value > 0.0:
            dt[position] = value
        else:
            dt[position] = fallback
            fallback_mask[position] = True
    return dt, fallback_mask


def _causal_sliding_mean(values: np.ndarray, window: int = LOCAL_MEAN_SIZE) -> np.ndarray:
    """Causal moving average: ``mean(values[max(0, t-window+1) : t+1])``."""
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    n = len(values)
    if window <= 1 or n == 0:
        return values.copy()
    cumulative = np.concatenate([[0.0], np.cumsum(values)])
    index = np.arange(n)
    start = np.maximum(0, index - window + 1)
    return (cumulative[index + 1] - cumulative[start]) / (index - start + 1)


# ---------------------------------------------------------------------------
# Per-family extractors.  Each returns (X float64 [T, C], stats dict).
# ---------------------------------------------------------------------------


def _eye_motion(records: Sequence[dict], fps: float) -> tuple[np.ndarray, dict[str, int]]:
    filled, gaze_missing, gaze_stats = _gaze_filled(records)
    n = len(records)
    dt, dt_missing = _frame_dt(records, fps)
    delta = np.zeros((n, 2), dtype=np.float64)
    if n >= 2:
        delta[1:] = filled[1:] - filled[:-1]
    distance = np.hypot(delta[:, 0], delta[:, 1])
    speed = np.zeros(n, dtype=np.float64)
    if n >= 2:
        speed[1:] = distance[1:] / dt[1:]
    X = np.stack([delta[:, 0], delta[:, 1], speed], axis=1)
    missing_mask = gaze_missing | dt_missing
    stats = {
        "n_missing_frames": int(missing_mask.sum()),
        "n_gaze_missing": int(gaze_missing.sum()),
        "n_gaze_primary_missing": gaze_stats["n_gaze_primary_missing"],
        "n_gaze_fallback_used": gaze_stats["n_gaze_fallback_used"],
        "n_dt_fallback": int(dt_missing.sum()),
    }
    return X, stats


def _gaze_angular(records: Sequence[dict], fps: float) -> tuple[np.ndarray, dict[str, int]]:
    n = len(records)
    raw = np.full((n, 3), np.nan, dtype=np.float64)
    invalid = np.zeros(n, dtype=bool)
    for position, record in enumerate(records):
        vector = _as_floats(record.get("gaze_xyz"), 3)
        if vector is None or float(np.linalg.norm(vector)) < VECTOR_EPS:
            invalid[position] = True
            continue
        raw[position] = vector
    filled = _linear_interp_fill(raw)
    norms = np.linalg.norm(filled, axis=1)
    unit = np.zeros((n, 3), dtype=np.float64)
    good = norms >= VECTOR_EPS
    unit[good] = filled[good] / norms[good, None]
    n_vector_fallback = int((~good).sum())
    if (~good).any():
        unit[~good] = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    dt, dt_missing = _frame_dt(records, fps)
    omega = np.zeros(n, dtype=np.float64)
    alpha = np.zeros(n, dtype=np.float64)
    if n >= 2:
        previous = unit[:-1]
        current = unit[1:]
        cross = np.cross(previous, current)
        theta = np.arctan2(
            np.linalg.norm(cross, axis=1),
            np.einsum("ij,ij->i", previous, current),
        )
        omega[1:] = theta / dt[1:]
        alpha[1:] = (omega[1:] - omega[:-1]) / dt[1:]
    X = np.stack([omega, alpha], axis=1)
    missing_mask = invalid | dt_missing
    stats = {
        "n_missing_frames": int(missing_mask.sum()),
        "n_xyz_invalid": int(invalid.sum()),
        "n_vector_fallback": n_vector_fallback,
        "n_dt_fallback": int(dt_missing.sum()),
    }
    return X, stats


def _ear_family(
    eye_arrays: dict[str, np.ndarray], n: int
) -> tuple[np.ndarray, dict[str, int]]:
    missing = [name for name in ("ear_l", "ear_r") if name not in eye_arrays]
    if missing:
        raise ValueError(
            f"eye metrics npz is missing array(s) {missing} required by family 'ear'"
        )
    left = np.asarray(eye_arrays["ear_l"], dtype=np.float64).reshape(-1)
    right = np.asarray(eye_arrays["ear_r"], dtype=np.float64).reshape(-1)
    if left.size != n or right.size != n:
        raise ValueError(
            f"aligned ear arrays have lengths {left.size}/{right.size}, expected {n}"
        )
    raw = np.stack([left, right], axis=1)
    missing_mask = ~np.isfinite(raw).all(axis=1)
    filled = _linear_interp_fill(raw)
    stats = {
        "n_missing_frames": int(missing_mask.sum()),
        "n_ear_left_missing": int((~np.isfinite(left)).sum()),
        "n_ear_right_missing": int((~np.isfinite(right)).sum()),
    }
    return filled, stats


def _mar_family(
    eye_arrays: dict[str, np.ndarray], n: int
) -> tuple[np.ndarray, dict[str, int]]:
    if "mar" not in eye_arrays:
        raise ValueError(
            "eye metrics npz is missing array 'mar' required by family 'mar'"
        )
    values = np.asarray(eye_arrays["mar"], dtype=np.float64).reshape(-1)
    if values.size != n:
        raise ValueError(f"aligned mar array has length {values.size}, expected {n}")
    raw = values.reshape(-1, 1)
    missing_mask = ~np.isfinite(raw).all(axis=1)
    filled = _linear_interp_fill(raw)
    stats = {
        "n_missing_frames": int(missing_mask.sum()),
        "n_mar_missing": int((~np.isfinite(values)).sum()),
    }
    return filled, stats


def _face_landmarks(records: Sequence[dict]) -> tuple[np.ndarray, dict[str, int]]:
    n = len(records)
    width = 2 * _FACE_LANDMARK_POINTS
    raw = np.full((n, width), np.nan, dtype=np.float64)
    n_missing = 0
    n_missing_landmark_field = 0
    n_missing_bbox_field = 0
    for position, record in enumerate(records):
        points = _as_points(record.get("facial_landmark_35"))
        bbox = _bbox_geometry(record.get("face_detection_bbox"))
        landmarks_ok = points is not None and points.shape[0] >= _FACE_LANDMARK_POINTS
        bbox_ok = bbox is not None
        if not landmarks_ok:
            n_missing_landmark_field += 1
        if not bbox_ok:
            n_missing_bbox_field += 1
        if not (landmarks_ok and bbox_ok):
            n_missing += 1
            continue
        center_x, center_y, scale = bbox
        coords = points[:_FACE_LANDMARK_POINTS]
        raw[position] = ((coords - np.asarray([center_x, center_y])) / scale).reshape(-1)
    filled = _linear_interp_fill(raw)
    stats = {
        "n_missing_frames": int(n_missing),
        "n_missing_landmarks": int(n_missing),
        "n_missing_landmark_field": int(n_missing_landmark_field),
        "n_missing_bbox_field": int(n_missing_bbox_field),
    }
    return filled, stats


def _extract_family(
    family: str,
    records: Sequence[dict],
    task_type: str,
    eye_arrays: dict[str, np.ndarray],
    fps: float,
) -> tuple[np.ndarray, dict[str, int]]:
    """Compute one family's feature matrix ``X float32 [T, C]`` for a recording."""
    if family == "gaze_target_deviation":
        drift, stats = _deviation_series(records, task_type)
        X = drift.reshape(-1, 1)
    elif family == "gaze_target_deviation_adf":
        drift, stats = _deviation_series(records, task_type)
        diff = np.diff(drift, prepend=drift[:1])
        local_mean = _causal_sliding_mean(drift, LOCAL_MEAN_SIZE)
        X = np.stack([drift, diff, local_mean], axis=1)
    elif family == "eye_position":
        X, _missing, stats = _gaze_filled(records)
    elif family == "eye_motion":
        X, stats = _eye_motion(records, fps)
    elif family == "gaze_angular":
        X, stats = _gaze_angular(records, fps)
    elif family == "ear":
        X, stats = _ear_family(eye_arrays, len(records))
    elif family == "mar":
        X, stats = _mar_family(eye_arrays, len(records))
    elif family == "face_landmarks":
        X, stats = _face_landmarks(records)
    else:
        raise ValueError(
            f"unknown feature family {family!r}; valid families: {list(FAMILIES)}"
        )
    X = np.asarray(X, dtype=np.float32)
    expected_shape = (len(records), FAMILY_DIMS[family])
    if X.shape != expected_shape:
        raise RuntimeError(
            f"internal error: family {family!r} produced shape {X.shape}, "
            f"expected {expected_shape}"
        )
    if not np.isfinite(X).all():
        bad = int((~np.isfinite(X)).sum())
        raise ValueError(
            f"family {family!r} produced {bad} non-finite values from raw inputs; "
            "cannot cache NaN/Inf"
        )
    return X, {key: int(_py_scalar(value)) for key, value in stats.items()}


def _frame_idx_from_records(records: Sequence[dict]) -> np.ndarray:
    """Frame axis from JSONL ``frame_idx``; falls back to row positions if any bad."""
    values: list[int] = []
    fallback = False
    for record in records:
        raw = record.get("frame_idx")
        if raw is None or isinstance(raw, bool):
            fallback = True
            break
        try:
            values.append(int(raw))
        except (TypeError, ValueError, OverflowError):
            fallback = True
            break
    if fallback or len(values) != len(records):
        return np.arange(len(records), dtype=np.int64)
    return np.asarray(values, dtype=np.int64)


# ---------------------------------------------------------------------------
# Input discovery / reading
# ---------------------------------------------------------------------------


def _discover_recordings(jsonl_root) -> list[dict[str, Any]]:
    root = Path(jsonl_root)
    if not root.exists():
        raise FileNotFoundError(f"jsonl_root does not exist: {root}")
    if not root.is_dir():
        raise NotADirectoryError(f"jsonl_root is not a directory: {root}")
    paths = sorted(path for path in root.glob("*.jsonl") if path.is_file())
    if not paths:
        raise FileNotFoundError(f"no *.jsonl recordings found directly under {root}")
    found: list[dict[str, Any]] = []
    seen: dict[str, Path] = {}
    for path in paths:
        try:
            subject, task, label = parse_recording_key(path.stem)
        except ValueError as exc:
            raise ValueError(
                f"invalid JSONL filename under {root}: {path.name!r} "
                "(expected '{subject}_{task}_{state}.jsonl')"
            ) from exc
        key = f"{subject}_{task}_{_STATE_FROM_LABEL[label]}"
        if key in seen:
            raise ValueError(
                f"duplicate recording key {key!r}: {seen[key].name} and {path.name}"
            )
        seen[key] = path
        found.append(
            {
                "key": key,
                "subject_id": subject,
                "task_type": task,
                "label": int(label),
                "path": path,
            }
        )
    found.sort(key=lambda item: (item["subject_id"], item["task_type"], item["label"]))
    return found


def _count_jsonl_records(path) -> int:
    count = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def _read_jsonl(path) -> list[dict]:
    records: list[dict] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                record = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"invalid JSON in {path} at line {line_number}: {exc}"
                ) from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"JSONL record in {path} at line {line_number} is not an object"
                )
            records.append(record)
    if not records:
        raise ValueError(f"recording has no frames: {path}")
    return records


def _resolve_eye_path(eye_root, key: str) -> Path:
    root = Path(eye_root)
    candidates = [
        root / f"{key}__training_video.npz",
        root / "signals" / f"{key}__training_video.npz",
        root / f"{key}.npz",
        root / "signals" / f"{key}.npz",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    looked = ", ".join(str(candidate) for candidate in candidates)
    raise FileNotFoundError(
        f"eye metrics npz not found for recording {key!r}; looked for: {looked}"
    )


def _load_eye_npz(eye_root, key: str) -> dict[str, Any]:
    """Load the aligned-source eye arrays (ear_l, ear_r, mar, fps) for a recording."""
    path = _resolve_eye_path(eye_root, key)
    try:
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            arrays: dict[str, np.ndarray] = {}
            for name in _EYE_ALIGNMENT_KEYS:
                if name in files:
                    arrays[name] = np.asarray(data[name], dtype=np.float64).reshape(-1)
            fps = float(DEFAULT_FPS)
            if "fps" in files:
                raw_fps = np.asarray(data["fps"], dtype=np.float64).reshape(-1)
                finite = [
                    float(value)
                    for value in raw_fps
                    if math.isfinite(float(value)) and float(value) > 0.0
                ]
                if finite:
                    fps = finite[0]
    except Exception as exc:  # noqa: BLE001 - add path context to any read error
        raise ValueError(f"failed to read eye metrics npz {path}: {exc}") from exc
    n_eye: int | None = None
    for name in _EYE_ALIGNMENT_KEYS:
        if name in arrays and arrays[name].size > 0:
            n_eye = int(arrays[name].size)
            break
    if n_eye is None:
        raise ValueError(
            f"eye metrics npz {path} contains none of {list(_EYE_ALIGNMENT_KEYS)} "
            "with data; cannot determine n_eye for frame alignment"
        )
    for name, array in arrays.items():
        if array.size != n_eye:
            raise ValueError(
                f"eye metrics npz {path}: array {name!r} has length {array.size}, "
                f"expected n_eye={n_eye}"
            )
    return {"path": str(path), "arrays": arrays, "n_eye": n_eye, "fps": float(fps)}


# ---------------------------------------------------------------------------
# eye_offset resolution
# ---------------------------------------------------------------------------


def _normalize_eye_offset_mode(value: Any) -> str | int:
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "auto":
            return "auto"
        if text in ("0", "1"):
            return int(text)
    elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if int(value) in (0, 1):
            return int(value)
    raise ValueError(f"eye_offset must be 'auto', 0 or 1; got {value!r}")


def _resolve_eye_offset(
    mode: str | int, n_jsonl: int, n_eye: int, *, key: str = ""
) -> tuple[int, str]:
    """Resolve the eye frame offset and return ``(offset, rule_description)``."""
    prefix = f"recording {key!r}: " if key else ""
    if mode == "auto":
        if n_eye == n_jsonl:
            return 0, "n_eye == n_jsonl -> offset 0 (use eye frames as-is)"
        if n_eye == n_jsonl + 1:
            return 1, "n_eye == n_jsonl + 1 -> offset 1 (drop eye frame 0)"
        raise ValueError(
            f"{prefix}eye/jsonl frame mismatch: n_eye={n_eye}, n_jsonl={n_jsonl}; "
            "eye_offset='auto' requires n_eye == n_jsonl or n_eye == n_jsonl + 1"
        )
    offset = int(mode)
    if n_eye != n_jsonl + offset:
        raise ValueError(
            f"{prefix}eye/jsonl frame mismatch: n_eye={n_eye}, n_jsonl={n_jsonl}, "
            f"but eye_offset={offset} requires n_eye == n_jsonl + {offset}"
        )
    if offset == 1:
        return 1, "explicit eye_offset=1; n_eye == n_jsonl + 1 (drop eye frame 0)"
    return 0, "explicit eye_offset=0; n_eye == n_jsonl (use eye frames as-is)"


def _normalize_families(families) -> tuple[str, ...]:
    if isinstance(families, str):
        families = (families,)
    result: list[str] = []
    for family in families:
        name = str(family)
        if name not in FAMILY_DIMS:
            raise ValueError(
                f"unknown feature family {family!r}; valid families: {list(FAMILIES)}"
            )
        if name not in result:
            result.append(name)
    if not result:
        raise ValueError("families must contain at least one family")
    return tuple(result)


# ---------------------------------------------------------------------------
# npz / manifest IO
# ---------------------------------------------------------------------------


def _npz_text(array: Any) -> str:
    arr = np.asarray(array)
    if arr.ndim == 0:
        return str(arr.item())
    return str(arr.reshape(-1)[0])


def _write_npz(
    path: Path,
    X: np.ndarray,
    frame_idx: np.ndarray,
    feature_names: Sequence[str],
    meta: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary_name = tempfile.mkstemp(
        prefix=path.name + ".", suffix=".tmp.npz", dir=str(path.parent)
    )
    os.close(handle)
    try:
        np.savez_compressed(
            temporary_name,
            X=np.asarray(X, dtype=np.float32),
            frame_idx=np.asarray(frame_idx, dtype=np.int64),
            feature_names=np.asarray(list(feature_names), dtype=str),
            meta_json=np.asarray(json.dumps(meta, ensure_ascii=False)),
        )
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except OSError:
            pass
        raise


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def _read_manifest_file(path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"feature cache manifest is not a JSON object: {path}")
    return data


def _read_manifest_optional(path) -> dict[str, Any] | None:
    path = Path(path)
    if not path.is_file():
        return None
    try:
        return _read_manifest_file(path)
    except Exception:  # noqa: BLE001 - corrupt manifest is treated as absent
        return None


# ---------------------------------------------------------------------------
# Cache-build helpers
# ---------------------------------------------------------------------------


def _rel_path(family: str, key: str) -> str:
    return f"{CACHE_SUBDIR}/{family}/{key}.npz"


def _build_contexts(
    discoveries: Sequence[dict[str, Any]], eye_root, mode: str | int
) -> list[dict[str, Any]]:
    contexts: list[dict[str, Any]] = []
    for discovery in discoveries:
        key = discovery["key"]
        n_jsonl = _count_jsonl_records(discovery["path"])
        if n_jsonl < 1:
            raise ValueError(f"recording {key!r} has 0 frames: {discovery['path']}")
        eye = _load_eye_npz(eye_root, key)
        n_eye = int(eye["n_eye"])
        offset, rule = _resolve_eye_offset(mode, n_jsonl, n_eye, key=key)
        aligned: dict[str, np.ndarray] = {}
        for name, array in eye["arrays"].items():
            sliced = np.asarray(array[offset : offset + n_jsonl], dtype=np.float64)
            if sliced.size != n_jsonl:
                raise ValueError(
                    f"recording {key!r}: aligned eye array {name!r} has "
                    f"{sliced.size} frames, expected {n_jsonl}"
                )
            aligned[name] = sliced
        contexts.append(
            {
                "key": key,
                "subject_id": discovery["subject_id"],
                "task_type": discovery["task_type"],
                "label": int(discovery["label"]),
                "jsonl_path": str(Path(discovery["path"]).resolve()),
                "n_jsonl": int(n_jsonl),
                "eye_path": eye["path"],
                "n_eye": n_eye,
                "eye_offset": int(offset),
                "alignment_rule": rule,
                "fps": float(eye["fps"]),
                "eye_arrays": aligned,
            }
        )
    return contexts


def _read_records_for_context(context: dict[str, Any]) -> list[dict]:
    records = _read_jsonl(context["jsonl_path"])
    if len(records) != int(context["n_jsonl"]):
        raise RuntimeError(
            f"recording {context['key']!r}: JSONL changed between scan "
            f"({context['n_jsonl']} frames) and parse ({len(records)} frames)"
        )
    return records


_ENTRY_REQUIRED_KEYS: tuple[str, ...] = (
    "key",
    "subject_id",
    "task_type",
    "label",
    "n_frames",
    "n_channels",
    "path",
    "missing_rate",
    "n_missing_frames",
    "n_jsonl",
    "n_eye",
    "eye_offset",
    "built_at",
)


def _make_entry(
    family: str,
    context: dict[str, Any],
    stats: dict[str, int],
    mode: str | int,
    built_at: str,
) -> dict[str, Any]:
    n = int(context["n_jsonl"])
    missing = int(stats.get("n_missing_frames", 0))
    entry: dict[str, Any] = {
        "key": context["key"],
        "subject_id": context["subject_id"],
        "task_type": context["task_type"],
        "label": int(context["label"]),
        "family": family,
        "n_frames": n,
        "n_channels": int(FAMILY_DIMS[family]),
        "path": _rel_path(family, context["key"]),
        "missing_rate": round(float(missing) / float(n), 8),
        "n_missing_frames": missing,
        "n_jsonl": int(context["n_jsonl"]),
        "n_eye": int(context["n_eye"]),
        "eye_offset": int(context["eye_offset"]),
        "eye_offset_mode": mode if isinstance(mode, str) else int(mode),
        "alignment_rule": context["alignment_rule"],
        "fps": float(context["fps"]),
        "built_at": built_at,
    }
    for name, value in stats.items():
        if name in entry:
            continue
        entry[name] = _py_scalar(value)
    return entry


def _entry_is_reusable(
    old: Any, context: dict[str, Any], family: str
) -> bool:
    if not isinstance(old, dict):
        return False
    if any(name not in old for name in _ENTRY_REQUIRED_KEYS):
        return False
    try:
        if old.get("key") != context["key"]:
            return False
        if old.get("subject_id") != context["subject_id"]:
            return False
        if old.get("task_type") != context["task_type"]:
            return False
        if int(old.get("label")) != int(context["label"]):
            return False
        if int(old.get("n_frames")) != int(context["n_jsonl"]):
            return False
        if int(old.get("n_channels")) != int(FAMILY_DIMS[family]):
            return False
        if int(old.get("n_jsonl")) != int(context["n_jsonl"]):
            return False
        if int(old.get("n_eye")) != int(context["n_eye"]):
            return False
        if int(old.get("eye_offset")) != int(context["eye_offset"]):
            return False
        rate = float(old.get("missing_rate"))
        if not (math.isfinite(rate) and 0.0 <= rate <= 1.0):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _refresh_entry(
    old: dict[str, Any],
    context: dict[str, Any],
    family: str,
    mode: str | int,
) -> dict[str, Any]:
    entry = dict(old)
    entry.update(
        {
            "key": context["key"],
            "subject_id": context["subject_id"],
            "task_type": context["task_type"],
            "label": int(context["label"]),
            "family": family,
            "n_frames": int(context["n_jsonl"]),
            "n_channels": int(FAMILY_DIMS[family]),
            "path": _rel_path(family, context["key"]),
            "n_jsonl": int(context["n_jsonl"]),
            "n_eye": int(context["n_eye"]),
            "eye_offset": int(context["eye_offset"]),
            "eye_offset_mode": mode if isinstance(mode, str) else int(mode),
            "alignment_rule": context["alignment_rule"],
            "fps": float(context["fps"]),
        }
    )
    return entry


def _cached_npz_ok(path, n_frames: int, family: str) -> bool:
    """Light structural/finiteness check used to decide whether a cache file is reusable."""
    path = Path(path)
    if not path.is_file():
        return False
    dim = int(FAMILY_DIMS[family])
    expected_names = list(FEATURE_NAMES[family])
    try:
        with np.load(path, allow_pickle=False) as data:
            files = set(data.files)
            if not {"X", "frame_idx", "feature_names", "meta_json"} <= files:
                return False
            X = np.asarray(data["X"])
            frame_idx = np.asarray(data["frame_idx"])
            names = [str(name) for name in data["feature_names"].tolist()]
            meta = json.loads(_npz_text(data["meta_json"]))
    except Exception:  # noqa: BLE001 - any unreadable cache is "not reusable"
        return False
    if X.dtype != np.float32 or X.shape != (int(n_frames), dim):
        return False
    if not np.isfinite(X).all():
        return False
    if frame_idx.dtype != np.int64 or frame_idx.shape != (int(n_frames),):
        return False
    if names != expected_names:
        return False
    if not isinstance(meta, dict):
        return False
    try:
        if int(meta.get("n_frames", -1)) != int(n_frames):
            return False
    except (TypeError, ValueError):
        return False
    return True


def _assemble_manifest(
    cache_root: Path,
    jsonl_root,
    eye_root,
    mode: str | int,
    contexts: Sequence[dict[str, Any]],
    manifest_families: dict[str, Any],
    previous: dict[str, Any] | None,
    now: str,
) -> dict[str, Any]:
    recordings_block: dict[str, Any] = {}
    for context in contexts:
        key = context["key"]
        mode_value = mode if isinstance(mode, str) else int(mode)
        recordings_block[key] = {
            "key": key,
            "subject_id": context["subject_id"],
            "task_type": context["task_type"],
            "label": int(context["label"]),
            "n_frames": int(context["n_jsonl"]),
            "n_jsonl": int(context["n_jsonl"]),
            "n_eye": int(context["n_eye"]),
            "eye_offset": int(context["eye_offset"]),
            "eye_offset_mode": mode_value,
            "alignment_rule": context["alignment_rule"],
            "alignment": {
                "mode": mode_value,
                "eye_offset_mode": mode_value,
                "rule": context["alignment_rule"],
                "n_jsonl": int(context["n_jsonl"]),
                "n_eye": int(context["n_eye"]),
                "eye_offset": int(context["eye_offset"]),
            },
            "fps": float(context["fps"]),
            "jsonl_path": context["jsonl_path"],
            "eye_path": context["eye_path"],
        }
    ordered_families: dict[str, Any] = {}
    for family in FAMILIES:
        if family in manifest_families:
            ordered_families[family] = manifest_families[family]
    for family, block in manifest_families.items():
        if family not in ordered_families:
            ordered_families[family] = block
    first_built_at = now
    if isinstance(previous, dict):
        earlier = previous.get("first_built_at") or previous.get("built_at")
        if isinstance(earlier, str) and earlier:
            first_built_at = earlier
    mode_value = mode if isinstance(mode, str) else int(mode)
    return {
        "schema_version": SCHEMA_VERSION,
        "module": "bench.features",
        "cache_dir": str(cache_root.resolve()),
        "features_root": str(cache_features_root(cache_root).resolve()),
        "jsonl_root": str(Path(jsonl_root).resolve()),
        "eye_root": str(Path(eye_root).resolve()),
        "eye_offset": mode_value,
        "local_mean_size": LOCAL_MEAN_SIZE,
        "default_fps": DEFAULT_FPS,
        "built_at": now,
        "updated_at": now,
        "first_built_at": first_built_at,
        "n_recordings": len(contexts),
        "families": ordered_families,
        "recordings": recordings_block,
    }


# ---------------------------------------------------------------------------
# Public API: build / load / validate
# ---------------------------------------------------------------------------


def build_feature_cache(
    jsonl_root,
    eye_root,
    cache_dir,
    families: Sequence[str] = FAMILIES,
    eye_offset: str | int = "auto",
    force: bool = False,
) -> dict[str, Any]:
    """Build (or incrementally refresh) the per-frame feature cache.

    Parameters
    ----------
    jsonl_root:
        Directory containing the 80 ``{subject}_{task}_{state}.jsonl`` files.
    eye_root:
        Directory containing ``{key}__training_video.npz`` (either directly or
        under a ``signals/`` sub-directory), or their parent.
    cache_dir:
        The cache base (``.../outputs/cache``).  Outputs are written to
        ``<cache_dir>/features/{family}/{key}.npz`` and
        ``<cache_dir>/features/manifest.json``.
    families:
        Families to build/refresh (default: all eight, in canonical order).
    eye_offset:
        ``"auto"`` (default), ``0`` or ``1``.  See module docstring.
    force:
        Recompute the requested families even if a valid cache exists.

    Returns
    -------
    dict
        Summary with ``cache_dir``, ``features_root``, ``manifest_path``,
        ``families``, ``n_recordings``, ``n_built``, ``n_skipped``,
        ``n_built_by_family``, ``n_skipped_by_family``, ``eye_offset``,
        ``built_at``, ``ok``, ``validation`` (report of
        :func:`validate_feature_cache` for the requested families) and
        ``manifest`` (the manifest that was written).

    Notes
    -----
    * With ``force=False`` a recording/family is reused when its manifest
      entry matches the current JSONL/eye frame counts and offset, the npz
      exists, has the right shape/dtype/channel names and contains no
      NaN/Inf.  Otherwise it is recomputed (and counted in ``n_built``).
    * The manifest is merged: families not listed in ``families`` keep their
      previous entries; requested families are rebuilt from the recordings
      currently present under ``jsonl_root`` (so removed JSONL files drop out
      of the requested families' manifest blocks).
    * All files are written atomically (temp file + ``os.replace``).
    """
    family_list = _normalize_families(families)
    mode = _normalize_eye_offset_mode(eye_offset)
    jsonl_root = Path(jsonl_root)
    eye_root = Path(eye_root)
    cache_root = Path(cache_dir)
    root = cache_features_root(cache_root)

    discoveries = _discover_recordings(jsonl_root)
    mpath = manifest_path(cache_root)
    previous = _read_manifest_optional(mpath)
    prev_families: dict[str, Any] = {}
    if isinstance(previous, dict) and isinstance(previous.get("families"), dict):
        prev_families = previous["families"]

    contexts = _build_contexts(discoveries, eye_root, mode)
    root.mkdir(parents=True, exist_ok=True)
    now = _utc_now()

    manifest_families: dict[str, Any] = {}
    for family, block in prev_families.items():
        if family in family_list:
            continue
        if isinstance(block, dict):
            manifest_families[family] = block

    records_by_key: dict[str, list[dict]] = {}
    built_by_family: dict[str, int] = {}
    skipped_by_family: dict[str, int] = {}

    for family in family_list:
        dim = int(FAMILY_DIMS[family])
        channel_names = list(FEATURE_NAMES[family])
        family_dir = _family_dir(cache_root, family)
        family_dir.mkdir(parents=True, exist_ok=True)

        family_previous = prev_families.get(family)
        if not isinstance(family_previous, dict):
            family_previous = {}
        previous_entries = family_previous.get("recordings")
        if not isinstance(previous_entries, dict):
            previous_entries = {}
        previous_usable = (
            not force
            and bool(previous_entries)
            and int(family_previous.get("dim", -1) or -1) == dim
            and isinstance(family_previous.get("feature_names"), list)
            and [str(name) for name in family_previous["feature_names"]]
            == channel_names
        )

        entries: dict[str, Any] = {}
        built_here = 0
        skipped_here = 0
        for context in contexts:
            key = context["key"]
            entry: dict[str, Any] | None = None
            if previous_usable:
                old = previous_entries.get(key)
                if _entry_is_reusable(old, context, family):
                    cached_path = cache_root / _rel_path(family, key)
                    if _cached_npz_ok(cached_path, int(context["n_jsonl"]), family):
                        entry = _refresh_entry(old, context, family, mode)
                        skipped_here += 1
            if entry is None:
                if key not in records_by_key:
                    records_by_key[key] = _read_records_for_context(context)
                records = records_by_key[key]
                X, stats = _extract_family(
                    family,
                    records,
                    context["task_type"],
                    context["eye_arrays"],
                    context["fps"],
                )
                frame_idx = _frame_idx_from_records(records)
                entry = _make_entry(family, context, stats, mode, now)
                _write_npz(
                    cache_root / entry["path"], X, frame_idx, channel_names, dict(entry)
                )
                built_here += 1
            entries[key] = entry

        total_frames = sum(int(item["n_frames"]) for item in entries.values())
        total_missing = sum(int(item["n_missing_frames"]) for item in entries.values())
        if built_here > 0:
            family_built_at = now
        else:
            previous_built_at = family_previous.get("built_at")
            family_built_at = (
                previous_built_at
                if isinstance(previous_built_at, str) and previous_built_at
                else now
            )
        mode_value = mode if isinstance(mode, str) else int(mode)
        manifest_families[family] = {
            "dim": dim,
            "n_channels": dim,
            "feature_names": channel_names,
            "n_recordings": len(entries),
            "total_frames": int(total_frames),
            "n_missing_frames": int(total_missing),
            "missing_rate": (
                round(float(total_missing) / float(total_frames), 8)
                if total_frames
                else 0.0
            ),
            "eye_offset_mode": mode_value,
            "built_at": family_built_at,
            "updated_at": now,
            "recordings": entries,
        }
        built_by_family[family] = int(built_here)
        skipped_by_family[family] = int(skipped_here)

    manifest = _assemble_manifest(
        cache_root,
        jsonl_root,
        eye_root,
        mode,
        contexts,
        manifest_families,
        previous,
        now,
    )
    _write_json(mpath, manifest)
    validation = validate_feature_cache(cache_root, families=family_list)
    built_total = int(sum(built_by_family.values()))
    skipped_total = int(sum(skipped_by_family.values()))
    return {
        "cache_dir": str(cache_root),
        "features_root": str(root),
        "manifest_path": str(mpath),
        "families": list(family_list),
        "n_recordings": int(len(contexts)),
        "n_built": built_total,
        "n_skipped": skipped_total,
        "n_built_by_family": built_by_family,
        "n_skipped_by_family": skipped_by_family,
        "eye_offset": mode if isinstance(mode, str) else int(mode),
        "built_at": now,
        "ok": bool(validation["ok"]),
        "validation": validation,
        "manifest": manifest,
    }


def load_manifest(cache_dir) -> dict[str, Any]:
    """Load ``<cache_dir>/features/manifest.json`` as a dict.

    Raises ``FileNotFoundError`` (with a hint to run ``build_feature_cache``)
    when the manifest does not exist.
    """
    path = manifest_path(cache_dir)
    if not path.is_file():
        raise FileNotFoundError(
            f"feature cache manifest not found: {path} "
            "(run build_feature_cache first)"
        )
    return _read_manifest_file(path)


def _public_key_text(key: str) -> str:
    """Return the verbatim recording key of a ``key_scheme='public'`` cache.

    Public caches (for example GazeBaseVR) use arbitrary recording keys such as
    ``gbr_002_r1_s1_PUR_alert`` instead of the fixed ``{subject}_{task}_{state}``
    grid, so the key is neither parsed nor canonicalised.  Path-like values are
    still rejected so a key can never escape the family cache directory.
    """
    text = str(key).strip()
    if (
        not text
        or text in (".", "..")
        or "/" in text
        or "\\" in text
        or "\x00" in text
    ):
        raise ValueError(f"invalid public recording key {key!r}")
    return text


def _is_public_key_scheme(cache_dir) -> bool:
    """Whether the cache manifest opts into arbitrary ``key_scheme='public'`` keys.

    A missing or unreadable manifest is not public, so ordinary caches keep the
    strict ``{subject}_{task}_{state}`` key validation.
    """
    manifest = _read_manifest_optional(manifest_path(cache_dir))
    return isinstance(manifest, dict) and manifest.get("key_scheme") == "public"


def load_table(cache_dir, family: str, key: str) -> FeatureTable:
    """Load one cached feature table.

    Returns a :class:`FeatureTable` dataclass with attributes

    * ``X``: float32 ``[T, C]``;
    * ``frame_idx``: int64 ``[T]`` (JSONL frame numbers, shared by all families);
    * ``feature_names``: list of ``C`` channel names;
    * ``meta``: dict with the recording metadata (``key``, ``subject_id``,
      ``task_type``, ``label``, ``family``, ``n_frames``, ``n_channels``,
      ``path`` (absolute npz path), ``rel_path``, ``cache_dir``,
      ``missing_rate``, ``n_jsonl``, ``n_eye``, ``eye_offset``,
      ``alignment_rule``, ``built_at`` and family-specific counters).

    For convenience the dataclass can also be unpacked as
    ``X, feature_names, meta = load_table(cache_dir, family, key)``.

    Raises ``ValueError`` for an unknown family / malformed key or a cache
    file that does not match the family schema, and ``FileNotFoundError`` when
    the npz is missing (run ``build_feature_cache`` with ``force=True``).

    Public caches
    -------------
    When the cache manifest sets ``"key_scheme": "public"`` (for example the
    GazeBaseVR cache built by ``PublicData_Preprocess``), ``key`` is used
    verbatim as the recording key and may be an arbitrary string such as
    ``gbr_002_r1_s1_PUR_alert``.  For ordinary caches (no ``key_scheme`` or any
    other value) the fixed ``{subject}_{task}_{state}`` validation is unchanged
    and malformed keys still raise ``ValueError``.
    """
    if family not in FAMILY_DIMS:
        raise ValueError(
            f"unknown feature family {family!r}; valid families: {list(FAMILIES)}"
        )
    cache_root = Path(cache_dir)
    if _is_public_key_scheme(cache_root):
        canonical = _public_key_text(key)
        subject, task, label = "", "", 0
        path = _family_dir(cache_root, family) / f"{canonical}.npz"
    else:
        subject, task, label = parse_recording_key(key)
        canonical = f"{subject}_{task}_{_STATE_FROM_LABEL[label]}"
        path = table_path(cache_root, family, canonical)
    if not path.is_file():
        raise FileNotFoundError(
            f"feature cache file not found: {path} "
            "(run build_feature_cache first, or with force=True)"
        )
    with np.load(path, allow_pickle=False) as data:
        files = set(data.files)
        missing = [
            name
            for name in ("X", "frame_idx", "feature_names", "meta_json")
            if name not in files
        ]
        if missing:
            raise ValueError(
                f"cache npz {path} is missing required array(s) {missing}; "
                "rebuild it with build_feature_cache(..., force=True)"
            )
        X = np.asarray(data["X"], dtype=np.float32)
        frame_idx = np.asarray(data["frame_idx"], dtype=np.int64).reshape(-1)
        feature_names = [str(name) for name in data["feature_names"].tolist()]
        meta_text = _npz_text(data["meta_json"])
    try:
        meta = json.loads(meta_text)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"cache npz {path} has invalid meta_json; "
            "rebuild it with build_feature_cache(..., force=True)"
        ) from exc
    if not isinstance(meta, dict):
        raise ValueError(f"cache npz {path} meta_json is not a JSON object")
    expected_names = list(FEATURE_NAMES[family])
    if feature_names != expected_names:
        raise ValueError(
            f"cache npz {path} feature names do not match family {family!r} "
            f"(got {feature_names[:4]}...); rebuild the cache"
        )
    if X.ndim != 2 or int(X.shape[1]) != len(expected_names):
        raise ValueError(
            f"cache npz {path} has X shape {tuple(X.shape)}, expected "
            f"(*, {len(expected_names)}) for family {family!r}; rebuild the cache"
        )
    if len(frame_idx) != int(X.shape[0]):
        raise ValueError(
            f"cache npz {path}: frame_idx has {len(frame_idx)} entries for "
            f"{int(X.shape[0])} frames; rebuild the cache"
        )

    meta = dict(meta)
    meta["key"] = canonical
    meta["family"] = family
    meta.setdefault("subject_id", subject)
    meta.setdefault("task_type", task)
    meta.setdefault("label", int(label))
    meta["n_frames"] = int(X.shape[0])
    meta["n_channels"] = int(X.shape[1])
    meta["rel_path"] = _rel_path(family, canonical)
    meta["path"] = str(path.resolve())
    meta["cache_dir"] = str(cache_root)
    return FeatureTable(
        X=X, frame_idx=frame_idx, feature_names=feature_names, meta=meta
    )


def _public_recording_meta(
    entry: dict[str, Any], family: str, cache_root: Path
) -> dict[str, Any]:
    row = dict(entry)
    key = str(row.get("key", ""))
    try:
        default_subject, default_task, default_label = parse_recording_key(key)
    except ValueError:
        default_subject, default_task, default_label = "", "", 0
    row.setdefault("key", key)
    row.setdefault("subject_id", default_subject)
    row.setdefault("task_type", default_task)
    row.setdefault("label", int(default_label))
    row.setdefault("family", family)
    row.setdefault("n_frames", int(row.get("n_jsonl", 0) or 0))
    rel = row.get("path")
    if isinstance(rel, str) and rel:
        candidate = Path(rel)
        if not candidate.is_absolute():
            candidate = cache_root / candidate
        row["rel_path"] = rel
        row["path"] = str(candidate.resolve())
    return row


def load_recording_meta(
    cache_dir, family: str = REFERENCE_FAMILY
) -> list[dict[str, Any]]:
    """Return per-recording metadata for ``family`` sorted by (subject, task, label).

    Each dict contains at least ``key``, ``subject_id``, ``task_type``,
    ``label``, ``n_frames`` and ``path`` (absolute npz path), plus the
    alignment fields (``n_jsonl``, ``n_eye``, ``eye_offset``,
    ``alignment_rule``), ``missing_rate``, ``built_at`` and family counters.

    Raises ``FileNotFoundError`` if the manifest is missing and ``KeyError`` if
    ``family`` was not built into the manifest.
    """
    manifest = load_manifest(cache_dir)
    mpath = manifest_path(cache_dir)
    families = manifest.get("families")
    if not isinstance(families, dict) or family not in families:
        available = sorted(families) if isinstance(families, dict) else []
        raise KeyError(
            f"family {family!r} is not present in manifest {mpath}; "
            f"available families: {available}; run build_feature_cache for it"
        )
    block = families[family]
    entries = block.get("recordings") if isinstance(block, dict) else None
    if not isinstance(entries, dict):
        raise ValueError(f"manifest family block for {family!r} has no recordings")
    cache_root = Path(cache_dir)
    rows = [
        _public_recording_meta(entry, family, cache_root)
        for entry in entries.values()
        if isinstance(entry, dict)
    ]

    def sort_key(row: dict[str, Any]) -> tuple[str, str, int, str]:
        try:
            label = int(row.get("label", 0))
        except (TypeError, ValueError):
            label = 0
        return (
            str(row.get("subject_id", "")),
            str(row.get("task_type", "")),
            label,
            str(row.get("key", "")),
        )

    rows.sort(key=sort_key)
    return rows


def _early_validation_failure(
    cache_root: Path, family_list: Sequence[str], message: str
) -> dict[str, Any]:
    families: dict[str, Any] = {}
    for family in family_list:
        families[family] = {
            "ok": False,
            "dim": int(FAMILY_DIMS[family]),
            "n_recordings": 0,
            "n_loaded": 0,
            "n_subjects": 0,
            "channels_ok": False,
            "dims_ok": False,
            "frame_axis_ok": False,
            "finite_ok": False,
            "dtype_ok": False,
            "manifest_ok": False,
            "missing_files": [],
            "failures": [message],
            "warnings": [],
        }
    return {
        "ok": False,
        "valid": False,
        "cache_dir": str(cache_root),
        "features_root": str(cache_features_root(cache_root)),
        "manifest_path": str(manifest_path(cache_root)),
        "families": families,
        "n_recordings": 0,
        "n_subjects": 0,
        "expected_recordings": None,
        "require_full_grid": None,
        "partial": True,
        "missing_keys": [],
        "unexpected_keys": [],
        "failures": [message],
        "warnings": [],
    }


def validate_feature_cache(
    cache_dir,
    families: Sequence[str] = FAMILIES,
    *,
    expected_keys: Sequence[str] | None = None,
    require_full_grid: bool | None = None,
) -> dict[str, Any]:
    """Validate a built cache and return a report dict (never raises on bad cache).

    Checks performed
    ----------------
    * manifest exists and is readable, has the requested families with the
      expected dimensions and exact channel names;
    * the recording grid: by default (``require_full_grid=None``) the full
      ``20 subjects x easy/hard x alert/sleepy`` grid (80 keys) is enforced
      when the cache has 20 subjects or >= 80 recordings, or when
      ``require_full_grid=True``.  Small synthetic caches (fewer subjects) are
      treated as partial: missing standard keys become warnings, while
      unexpected keys always fail.  Forward the explicit flag to enforce the
      full grid strictly.  ``expected_keys`` can supply a custom key set;
    * every family's npz exists and holds ``X`` float32 ``[T, C]`` with the
      expected ``C``, int64 ``frame_idx`` of length ``T``, exact
      ``feature_names`` and parsable ``meta_json``; ``T`` equals the manifest
      ``n_frames``/``n_jsonl``; ``n_eye == n_jsonl + eye_offset`` with
      ``eye_offset in {0, 1}``;
    * the frame axis (``frame_idx`` / ``T``) is identical across all requested
      families for each recording;
    * no NaN/Inf anywhere in ``X``.

    Returns
    -------
    dict
        ``ok`` / ``valid`` (bool), ``families`` (per-family report with
        ``dims_ok``, ``channels_ok``, ``frame_axis_ok``, ``finite_ok``,
        ``dtype_ok``, ``manifest_ok``, ``missing_files``, ``failures``),
        flat ``failures`` / ``warnings``, ``n_recordings``, ``n_subjects``,
        ``expected_recordings``, ``require_full_grid``, ``partial``,
        ``missing_keys``, ``unexpected_keys``, and the resolved paths.
    """
    family_list = _normalize_families(families)
    cache_root = Path(cache_dir)
    root = cache_features_root(cache_root)
    mpath = manifest_path(cache_root)
    if not mpath.is_file():
        return _early_validation_failure(
            cache_root,
            family_list,
            f"manifest not found: {mpath} (run build_feature_cache first)",
        )
    try:
        manifest = _read_manifest_file(mpath)
    except Exception as exc:  # noqa: BLE001 - report instead of raising
        return _early_validation_failure(
            cache_root, family_list, f"failed to read manifest {mpath}: {exc}"
        )

    failures: list[str] = []
    warnings: list[str] = []
    manifest_families = (
        manifest.get("families") if isinstance(manifest.get("families"), dict) else {}
    )
    global_recordings = (
        manifest.get("recordings")
        if isinstance(manifest.get("recordings"), dict)
        else {}
    )

    if global_recordings:
        base_keys = sorted(str(key) for key in global_recordings)
    else:
        union: set[str] = set()
        for family in family_list:
            block = manifest_families.get(family)
            if isinstance(block, dict) and isinstance(block.get("recordings"), dict):
                union.update(str(key) for key in block["recordings"])
        base_keys = sorted(union)
        if base_keys:
            warnings.append(
                "manifest has no global 'recordings' block; using per-family keys"
            )
    base_key_set = set(base_keys)

    # ---- recording grid checks -------------------------------------------
    subject_by_key: dict[str, str] = {}
    for key in base_keys:
        info = global_recordings.get(key)
        info = info if isinstance(info, dict) else {}
        try:
            subject, task, label = parse_recording_key(key)
        except ValueError:
            failures.append(f"invalid recording key in cache: {key!r}")
            subject_by_key[key] = "??"
            continue
        subject_by_key[key] = str(info.get("subject_id", subject))
        if info:
            if "subject_id" in info and str(info["subject_id"]) != subject:
                failures.append(
                    f"manifest recording {key!r}: subject_id {info['subject_id']!r} "
                    f"does not match key ({subject!r})"
                )
            if "task_type" in info and str(info["task_type"]) != task:
                failures.append(
                    f"manifest recording {key!r}: task_type {info['task_type']!r} "
                    f"does not match key ({task!r})"
                )
            if "label" in info:
                try:
                    label_ok = int(info["label"]) == int(label)
                except (TypeError, ValueError):
                    label_ok = False
                if not label_ok:
                    failures.append(
                        f"manifest recording {key!r}: label {info['label']!r} "
                        f"does not match key ({label})"
                    )
    n_subjects = len(set(subject_by_key.values()))
    grid = list(expected_recording_keys())
    grid_set = set(grid)
    if expected_keys is not None:
        expected_set = set(str(key) for key in expected_keys)
        missing_keys = sorted(expected_set - base_key_set)
        unexpected_keys = sorted(base_key_set - expected_set)
        require_full = True
        expected_count: int | None = len(expected_set)
    else:
        missing_keys = sorted(grid_set - base_key_set)
        unexpected_keys = sorted(base_key_set - grid_set)
        if require_full_grid is None:
            require_full = (
                (not base_keys)
                or n_subjects >= len(EXPECTED_SUBJECTS)
                or len(base_keys) >= EXPECTED_N_RECORDINGS
            )
        else:
            require_full = bool(require_full_grid)
        expected_count = len(grid) if require_full else None

    if not base_keys:
        failures.append("manifest contains no recordings")
    if unexpected_keys:
        shown = unexpected_keys[:8]
        failures.append(
            f"unexpected recording keys outside the expected grid "
            f"({len(unexpected_keys)}): {shown}"
        )
    if require_full and missing_keys:
        shown = missing_keys[:8]
        failures.append(
            f"recording grid incomplete: missing {len(missing_keys)} of "
            f"{expected_count} expected recordings: {shown}"
        )
    elif missing_keys:
        warnings.append(
            f"partial cache: {len(missing_keys)} standard grid recordings are not "
            "built (pass require_full_grid=True to enforce the 20x4 grid)"
        )
    partial = bool(missing_keys) or bool(unexpected_keys) or not require_full

    # ---- per-family checks ----------------------------------------------
    family_reports: dict[str, Any] = {}
    axis_reference: dict[str, tuple[str, np.ndarray, int]] = {}

    for family in family_list:
        dim = int(FAMILY_DIMS[family])
        expected_names = list(FEATURE_NAMES[family])
        fam_report: dict[str, Any] = {
            "ok": True,
            "dim": dim,
            "n_recordings": len(base_keys),
            "n_loaded": 0,
            "n_subjects": 0,
            "channels_ok": True,
            "dims_ok": True,
            "frame_axis_ok": True,
            "finite_ok": True,
            "dtype_ok": True,
            "manifest_ok": True,
            "missing_files": [],
            "failures": [],
            "warnings": [],
        }
        fam_fail: list[str] = fam_report["failures"]
        fam_warn: list[str] = fam_report["warnings"]
        block = manifest_families.get(family)
        if not isinstance(block, dict):
            fam_report["manifest_ok"] = False
            fam_report["channels_ok"] = False
            fam_report["dims_ok"] = False
            fam_report["frame_axis_ok"] = False
            fam_report["finite_ok"] = False
            fam_report["dtype_ok"] = False
            fam_fail.append(f"family {family!r} is not present in manifest families")
            fam_report["ok"] = False
            family_reports[family] = fam_report
            failures.extend(f"[{family}] {message}" for message in fam_fail)
            continue

        # family-level manifest metadata
        try:
            block_dim = int(block.get("dim"))
        except (TypeError, ValueError):
            block_dim = -1
        if block_dim != dim:
            fam_report["dims_ok"] = False
            fam_report["manifest_ok"] = False
            fam_fail.append(
                f"manifest dim {block.get('dim')!r} does not match expected {dim}"
            )
        block_names = block.get("feature_names")
        if not isinstance(block_names, list) or [
            str(name) for name in block_names
        ] != expected_names:
            fam_report["channels_ok"] = False
            fam_report["manifest_ok"] = False
            fam_fail.append("manifest feature_names do not match the expected channels")
        try:
            family_rate = float(block.get("missing_rate"))
            if not (math.isfinite(family_rate) and 0.0 <= family_rate <= 1.0):
                fam_report["manifest_ok"] = False
                fam_fail.append(
                    f"family missing_rate {block.get('missing_rate')!r} is not in [0, 1]"
                )
        except (TypeError, ValueError):
            fam_report["manifest_ok"] = False
            fam_fail.append("family missing_rate is missing or not numeric")

        entries = block.get("recordings")
        if not isinstance(entries, dict):
            fam_report["manifest_ok"] = False
            fam_fail.append("manifest family block has no 'recordings' mapping")
            entries = {}
        entry_keys = set(str(key) for key in entries)
        missing_entries = sorted(base_key_set - entry_keys)
        extra_entries = sorted(entry_keys - base_key_set)
        if missing_entries:
            fam_report["manifest_ok"] = False
            fam_fail.append(
                f"manifest missing entries for {len(missing_entries)} recordings: "
                f"{missing_entries[:8]}"
            )
        if extra_entries:
            fam_report["manifest_ok"] = False
            fam_fail.append(
                f"manifest has {len(extra_entries)} recordings outside the global "
                f"recording set: {extra_entries[:8]}"
            )

        loaded = 0
        subjects_seen: set[str] = set()
        for key in base_keys:
            entry = entries.get(key)
            if not isinstance(entry, dict):
                fam_report["manifest_ok"] = False
                fam_fail.append(f"missing manifest entry for recording {key!r}")
                continue
            try:
                expected_subject, expected_task, expected_label = parse_recording_key(key)
            except ValueError:
                expected_subject = expected_task = None
                expected_label = None
            try:
                entry_subject = str(entry.get("subject_id"))
                entry_task = str(entry.get("task_type"))
                entry_label = int(entry.get("label", -1))
            except (TypeError, ValueError):
                entry_subject, entry_task, entry_label = "", "", -1
            if expected_subject is not None:
                subjects_seen.add(expected_subject)
                if (
                    entry_subject != expected_subject
                    or entry_task != expected_task
                    or entry_label != int(expected_label)
                ):
                    fam_report["manifest_ok"] = False
                    fam_fail.append(
                        f"{key}: manifest subject_id/task_type/label inconsistent "
                        "with the recording key"
                    )
            entry_rate = entry.get("missing_rate")
            try:
                rate_value = float(entry_rate)
                rate_ok = math.isfinite(rate_value) and 0.0 <= rate_value <= 1.0
            except (TypeError, ValueError):
                rate_ok = False
            if not rate_ok:
                fam_report["manifest_ok"] = False
                fam_fail.append(
                    f"{key}: missing_rate {entry_rate!r} is not in [0, 1]"
                )
            entry_rel = entry.get("path")
            if not isinstance(entry_rel, str) or not entry_rel:
                fam_report["manifest_ok"] = False
                fam_fail.append(f"{key}: manifest entry has no path")
                entry_rel = _rel_path(family, key)
            entry_path = Path(entry_rel)
            if not entry_path.is_absolute():
                entry_path = cache_root / entry_path
            if not entry_path.is_file():
                fam_report["missing_files"].append(str(entry_path))
                fam_fail.append(f"{key}: missing cache file {entry_path}")
                continue
            # alignment fields from the manifest
            try:
                n_frames_manifest = int(entry.get("n_frames"))
                n_jsonl = int(entry.get("n_jsonl"))
                n_eye = int(entry.get("n_eye"))
                eye_offset = int(entry.get("eye_offset"))
            except (TypeError, ValueError):
                fam_report["manifest_ok"] = False
                fam_fail.append(
                    f"{key}: invalid n_frames/n_jsonl/n_eye/eye_offset in manifest"
                )
                continue
            if (
                eye_offset not in (0, 1)
                or n_eye != n_jsonl + eye_offset
                or n_frames_manifest != n_jsonl
            ):
                fam_report["manifest_ok"] = False
                fam_fail.append(
                    f"{key}: inconsistent frame alignment (n_frames={n_frames_manifest}, "
                    f"n_jsonl={n_jsonl}, n_eye={n_eye}, eye_offset={eye_offset})"
                )
            info = global_recordings.get(key)
            if isinstance(info, dict):
                for field_name, local_value in (
                    ("n_jsonl", n_jsonl),
                    ("n_eye", n_eye),
                    ("eye_offset", eye_offset),
                ):
                    if field_name in info:
                        try:
                            matches = int(info[field_name]) == local_value
                        except (TypeError, ValueError):
                            matches = False
                        if not matches:
                            fam_report["manifest_ok"] = False
                            fam_fail.append(
                                f"{key}: manifest {field_name}={info[field_name]!r} "
                                f"differs from family entry value {local_value}"
                            )
            # load npz
            try:
                with np.load(entry_path, allow_pickle=False) as data:
                    data_files = set(data.files)
                    needed = ("X", "frame_idx", "feature_names", "meta_json")
                    absent = [name for name in needed if name not in data_files]
                    if absent:
                        fam_report["manifest_ok"] = False
                        fam_fail.append(
                            f"{key}: npz is missing required array(s) {absent}"
                        )
                        continue
                    X = np.asarray(data["X"])
                    frame_idx = np.asarray(data["frame_idx"])
                    raw_names = data["feature_names"]
                    names = (
                        [str(name) for name in raw_names.tolist()]
                        if getattr(raw_names, "ndim", 0) >= 1
                        else []
                    )
                    meta_text = _npz_text(data["meta_json"])
            except Exception as exc:  # noqa: BLE001
                fam_report["manifest_ok"] = False
                fam_fail.append(
                    f"{key}: failed to read npz ({type(exc).__name__}: {exc})"
                )
                continue
            loaded += 1

            # X shape / dtype / finiteness
            if X.ndim != 2 or int(X.shape[1]) != dim or int(X.shape[0]) != n_frames_manifest:
                fam_report["dims_ok"] = False
                fam_fail.append(
                    f"{key}: X shape {tuple(X.shape)} does not match expected "
                    f"({n_frames_manifest}, {dim}) [dim/frame mismatch]"
                )
            elif X.dtype != np.float32:
                fam_report["dtype_ok"] = False
                fam_fail.append(f"{key}: X dtype {X.dtype} != float32")
            if X.size and not np.isfinite(X).all():
                bad = int((~np.isfinite(X)).sum())
                fam_report["finite_ok"] = False
                fam_fail.append(
                    f"{key}: {bad} non-finite values (NaN/Inf) in X"
                )
            if names != expected_names:
                fam_report["channels_ok"] = False
                fam_fail.append(
                    f"{key}: feature_names mismatch (got {len(names)} names for "
                    f"{dim} channels)"
                )
            # frame axis
            if frame_idx.ndim != 1 or int(frame_idx.shape[0]) != n_frames_manifest:
                fam_report["frame_axis_ok"] = False
                fam_fail.append(
                    f"{key}: frame_idx shape {tuple(frame_idx.shape)} does not match "
                    f"n_frames={n_frames_manifest}"
                )
            else:
                if frame_idx.dtype != np.int64:
                    fam_report["dtype_ok"] = False
                    fam_fail.append(
                        f"{key}: frame_idx dtype {frame_idx.dtype} != int64"
                    )
                if key in axis_reference:
                    reference_family, reference_axis, reference_len = axis_reference[key]
                    if reference_len != n_frames_manifest or not np.array_equal(
                        frame_idx, reference_axis
                    ):
                        fam_report["frame_axis_ok"] = False
                        fam_fail.append(
                            f"{key}: frame axis differs from family "
                            f"{reference_family!r} ({n_frames_manifest} vs "
                            f"{reference_len} frames / frame_idx values)"
                        )
                else:
                    axis_reference[key] = (family, frame_idx.copy(), n_frames_manifest)
            # meta_json consistency
            try:
                npz_meta = json.loads(meta_text)
            except Exception:  # noqa: BLE001
                npz_meta = None
            if not isinstance(npz_meta, dict):
                fam_report["manifest_ok"] = False
                fam_fail.append(f"{key}: npz meta_json is not a valid JSON object")
            else:
                try:
                    meta_frames = int(npz_meta.get("n_frames", -1))
                except (TypeError, ValueError):
                    meta_frames = -1
                if meta_frames != n_frames_manifest:
                    fam_report["manifest_ok"] = False
                    fam_fail.append(
                        f"{key}: npz meta_json n_frames={npz_meta.get('n_frames')!r} "
                        f"!= manifest n_frames={n_frames_manifest}"
                    )
                if "key" in npz_meta and str(npz_meta["key"]) != key:
                    fam_report["manifest_ok"] = False
                    fam_fail.append(
                        f"{key}: npz meta_json key={npz_meta['key']!r} does not match"
                    )

        fam_report["n_loaded"] = int(loaded)
        fam_report["n_subjects"] = int(
            len(subjects_seen)
            if subjects_seen
            else len({subject_by_key.get(key, "??") for key in base_keys if key in entries})
        )
        fam_report["missing_files"] = sorted(set(fam_report["missing_files"]))
        fam_report["ok"] = not fam_fail
        failures.extend(f"[{family}] {message}" for message in fam_fail)
        warnings.extend(f"[{family}] {message}" for message in fam_warn)
        family_reports[family] = fam_report

    ok = not failures
    return {
        "ok": ok,
        "valid": ok,
        "cache_dir": str(cache_root),
        "features_root": str(root),
        "manifest_path": str(mpath),
        "families": family_reports,
        "n_recordings": len(base_keys),
        "n_subjects": int(n_subjects),
        "expected_recordings": expected_count,
        "require_full_grid": bool(require_full),
        "partial": bool(partial),
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "failures": failures,
        "warnings": warnings,
    }
