"""Identity-probe protocols (4 pooled + 12 cell-pair) and probe helpers."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# scikit-learn >=1.10 deprecates the legacy ``C`` parameter; older server
# versions do not have ``alpha``.  Keep ``C`` for cross-version compatibility
# and silence only this noisy deprecation warning.
warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)

TASKS: tuple[str, ...] = ("easy", "hard")
STATES: tuple[str, ...] = ("alert", "sleepy")
LABEL_FROM_STATE: dict[str, int] = {"alert": 0, "sleepy": 1}
STATE_FROM_LABEL: dict[int, str] = {0: "alert", 1: "sleepy"}
CELLS: tuple[str, ...] = (
    "easy_alert",
    "easy_sleepy",
    "hard_alert",
    "hard_sleepy",
)

PROTOCOL_GROUPS: tuple[str, ...] = (
    "pooled",
    "fixed_task_cross_state",
    "fixed_state_cross_task",
    "joint_shift",
)


@dataclass(frozen=True)
class ProbeProtocol:
    name: str
    protocol_group: str
    axis: str
    train_condition: str
    test_condition: str
    expected_per_subject: int

    @property
    def n_train_recordings(self) -> int:
        return 19 * self.expected_per_subject

    @property
    def n_test_recordings(self) -> int:
        return 19 * self.expected_per_subject


POOLED_PROTOCOLS: tuple[ProbeProtocol, ...] = (
    ProbeProtocol("alert_to_sleepy", "pooled", "state", "alert", "sleepy", 2),
    ProbeProtocol("sleepy_to_alert", "pooled", "state", "sleepy", "alert", 2),
    ProbeProtocol("easy_to_hard", "pooled", "task", "easy", "hard", 2),
    ProbeProtocol("hard_to_easy", "pooled", "task", "hard", "easy", 2),
)

_CELL_TRANSITIONS: tuple[tuple[str, str, str, str], ...] = (
    # fixed task, crossing state
    ("easy_alert", "easy_sleepy", "fixed_task_cross_state", "state"),
    ("easy_sleepy", "easy_alert", "fixed_task_cross_state", "state"),
    ("hard_alert", "hard_sleepy", "fixed_task_cross_state", "state"),
    ("hard_sleepy", "hard_alert", "fixed_task_cross_state", "state"),
    # fixed state, crossing task
    ("easy_alert", "hard_alert", "fixed_state_cross_task", "task"),
    ("hard_alert", "easy_alert", "fixed_state_cross_task", "task"),
    ("easy_sleepy", "hard_sleepy", "fixed_state_cross_task", "task"),
    ("hard_sleepy", "easy_sleepy", "fixed_state_cross_task", "task"),
    # both state and task change
    ("easy_alert", "hard_sleepy", "joint_shift", "both"),
    ("hard_sleepy", "easy_alert", "joint_shift", "both"),
    ("easy_sleepy", "hard_alert", "joint_shift", "both"),
    ("hard_alert", "easy_sleepy", "joint_shift", "both"),
)

CELL_PROTOCOLS: tuple[ProbeProtocol, ...] = tuple(
    ProbeProtocol(
        f"{train_cell}__to__{test_cell}",
        group,
        axis,
        train_cell,
        test_cell,
        1,
    )
    for train_cell, test_cell, group, axis in _CELL_TRANSITIONS
)

ALL_PROTOCOLS: tuple[ProbeProtocol, ...] = POOLED_PROTOCOLS + CELL_PROTOCOLS
PROTOCOL_BY_NAME: dict[str, ProbeProtocol] = {p.name: p for p in ALL_PROTOCOLS}


def parse_condition(condition: str) -> tuple[str, str | None]:
    """Return (kind, value): kind is state/task/cell."""
    text = str(condition).lower()
    if text in ("alert", "sleepy"):
        return "state", text
    if text in ("easy", "hard"):
        return "task", text
    if text in CELLS:
        task, _, state = text.partition("_")
        return "cell", f"{task}_{state}"
    raise ValueError(f"unknown condition: {condition!r}")


def condition_mask(df: pd.DataFrame, condition: str) -> np.ndarray:
    kind, value = parse_condition(condition)
    if kind == "state":
        return (df["label"].astype(int).to_numpy() == LABEL_FROM_STATE[value]).astype(bool)
    if kind == "task":
        return (df["task_type"].astype(str).str.lower().to_numpy() == value)
    task, state = str(value).split("_", 1)
    return (
        (df["task_type"].astype(str).str.lower().to_numpy() == task)
        & (df["label"].astype(int).to_numpy() == LABEL_FROM_STATE[state])
    )


def check_recording_table(df: pd.DataFrame) -> None:
    required = {"recording_id", "subject_id", "task_type", "label", "feature"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"recording table missing columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("recording table is empty")
    by_subject = (
        df.assign(_cell=df["task_type"].astype(str) + "_" + df["label"].astype(int).map(STATE_FROM_LABEL))
        .groupby("subject_id")["_cell"]
        .apply(lambda s: set(s))
    )
    expected = set(CELLS)
    bad = {sid: sorted(cells) for sid, cells in by_subject.items() if cells != expected}
    if bad:
        raise ValueError(
            "every subject must have easy/hard x alert/sleepy recordings; "
            f"offending subjects: {bad}"
        )
    if df["recording_id"].duplicated().any():
        raise ValueError("duplicate recording ids in recording table")


def split_protocol(
    df: pd.DataFrame, protocol: ProbeProtocol
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    check_recording_table(df)
    train_mask = condition_mask(df, protocol.train_condition)
    test_mask = condition_mask(df, protocol.test_condition)
    train_df = df.loc[train_mask].copy()
    test_df = df.loc[test_mask].copy()
    if train_df.empty or test_df.empty:
        raise ValueError(
            f"protocol {protocol.name}: empty split train={len(train_df)} test={len(test_df)}"
        )
    train_subjects = set(train_df["subject_id"].astype(str))
    test_subjects = set(test_df["subject_id"].astype(str))
    if train_subjects != test_subjects:
        raise ValueError(
            f"protocol {protocol.name}: train/test subjects differ; "
            f"train-only={sorted(train_subjects - test_subjects)}, "
            f"test-only={sorted(test_subjects - train_subjects)}"
        )
    n_subjects = len(train_subjects)
    expected = protocol.expected_per_subject * n_subjects
    if len(train_df) != expected or len(test_df) != expected:
        raise ValueError(
            f"protocol {protocol.name}: expected {protocol.expected_per_subject} recordings/"
            f"subject ({expected} total), got train={len(train_df)}, test={len(test_df)}"
        )
    if n_subjects < 2:
        raise ValueError(f"protocol {protocol.name}: need at least 2 identities")
    meta = {
        "n_train_recordings": int(len(train_df)),
        "n_test_recordings": int(len(test_df)),
        "n_train_subjects": int(n_subjects),
        "n_test_subjects": int(len(test_subjects)),
        "n_classes": int(n_subjects),
        "chance": float(1.0 / n_subjects),
    }
    return train_df, test_df, meta


def recording_table_from_windows(
    window_df: pd.DataFrame,
    *,
    feature_col: str = "feature",
) -> pd.DataFrame:
    """Average window-level features per recording (order preserved)."""
    required = {
        "recording_id",
        "subject_id",
        "task_type",
        "label",
        "window_idx",
        feature_col,
    }
    missing = required - set(window_df.columns)
    if missing:
        raise ValueError(f"window table missing columns: {sorted(missing)}")
    order: list[str] = []
    groups: dict[str, dict] = {}
    for row in window_df.itertuples(index=False):
        key = str(getattr(row, "recording_id"))
        subject = str(getattr(row, "subject_id"))
        task = str(getattr(row, "task_type")).lower()
        label = int(getattr(row, "label"))
        vector = np.asarray(getattr(row, feature_col), dtype=np.float32).reshape(-1)
        if key not in groups:
            groups[key] = {
                "subject_id": subject,
                "task_type": task,
                "label": label,
                "vectors": [],
                "windows": [],
            }
            order.append(key)
        group = groups[key]
        if (
            group["subject_id"] != subject
            or group["task_type"] != task
            or group["label"] != label
        ):
            raise ValueError(f"recording {key}: inconsistent metadata across windows")
        group["vectors"].append(vector)
        group["windows"].append(int(getattr(row, "window_idx")))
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
                "n_windows": int(len(group["windows"])),
                "feature": stacked.mean(axis=0).astype(np.float32),
            }
        )
    return pd.DataFrame(rows)


def _balanced_accuracy_from_predictions(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    y_true = np.asarray(y_true, dtype=object)
    y_pred = np.asarray(y_pred, dtype=object)
    recalls = []
    for cls in np.unique(y_true):
        mask = y_true == cls
        recalls.append(float(np.mean(y_pred[mask] == cls)))
    return float(np.mean(recalls)) if recalls else float("nan")


def _fit_recording_probe(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 3000,
) -> tuple[float, float, int, np.ndarray, np.ndarray]:
    x_train = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in train_df["feature"]], axis=0)
    x_test = np.stack([np.asarray(v, dtype=np.float64).reshape(-1) for v in test_df["feature"]], axis=0)
    y_train = train_df["subject_id"].astype(str).to_numpy()
    y_true = test_df["subject_id"].astype(str).to_numpy()
    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train)
    xv = scaler.transform(x_test)
    clf = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=int(max_iter),
        class_weight="balanced",
        random_state=int(seed),
    )
    clf.fit(xt, y_train)
    y_pred = clf.predict(xv).astype(str)
    accuracy = float(np.mean(y_pred == y_true))
    balanced = _balanced_accuracy_from_predictions(y_true, y_pred)
    return accuracy, balanced, int(len(np.unique(y_pred))), y_pred, clf.classes_.astype(str)


def evaluate_protocol(
    recording_df: pd.DataFrame,
    protocol: ProbeProtocol | str,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 3000,
) -> dict:
    if isinstance(protocol, str):
        protocol = PROTOCOL_BY_NAME[protocol]
    train_df, test_df, meta = split_protocol(recording_df, protocol)
    accuracy, balanced, n_pred, _pred, _classes = _fit_recording_probe(
        train_df, test_df, seed=seed, C=C, max_iter=max_iter
    )
    return {
        "protocol": protocol.name,
        "protocol_group": protocol.protocol_group,
        "axis": protocol.axis,
        "train_condition": protocol.train_condition,
        "test_condition": protocol.test_condition,
        **meta,
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "n_predicted_classes": n_pred,
        "degenerate": bool(n_pred <= 1),
    }


def evaluate_all_protocols(
    recording_df: pd.DataFrame,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 3000,
    protocols: Iterable[ProbeProtocol] = ALL_PROTOCOLS,
) -> list[dict]:
    return [
        evaluate_protocol(recording_df, protocol, seed=seed, C=C, max_iter=max_iter)
        for protocol in protocols
    ]


def evaluate_protocols_from_window_df(
    window_df: pd.DataFrame,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 3000,
    protocols: Iterable[ProbeProtocol] = ALL_PROTOCOLS,
) -> list[dict]:
    recording_df = recording_table_from_windows(window_df)
    return evaluate_all_protocols(
        recording_df, seed=seed, C=C, max_iter=max_iter, protocols=protocols
    )


def fit_window_identity_probe(
    train_windows: pd.DataFrame,
    test_windows: pd.DataFrame,
    *,
    seed: int,
    C: float = 1.0,
    max_iter: int = 3000,
) -> dict:
    """Window-level identity probe with recording-level probability pooling.

    Used by the supplementary same-recording control.  Both tables need
    ``recording_id, subject_id, feature``.  The scaler and classifier only see
    ``train_windows``.
    """
    x_train = np.stack(
        [np.asarray(v, dtype=np.float64).reshape(-1) for v in train_windows["feature"]],
        axis=0,
    )
    x_test = np.stack(
        [np.asarray(v, dtype=np.float64).reshape(-1) for v in test_windows["feature"]],
        axis=0,
    )
    y_train = train_windows["subject_id"].astype(str).to_numpy()
    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train)
    xv = scaler.transform(x_test)
    clf = LogisticRegression(
        C=float(C),
        solver="lbfgs",
        max_iter=int(max_iter),
        class_weight="balanced",
        random_state=int(seed),
    )
    clf.fit(xt, y_train)
    proba = clf.predict_proba(xv)
    classes = clf.classes_.astype(str)
    test = test_windows[["recording_id", "subject_id"]].copy()
    test = test.reset_index(drop=True)
    # Average class probabilities over all test windows of each recording.
    proba_df = pd.DataFrame(proba, columns=[f"p_{c}" for c in classes])
    merged = pd.concat([test, proba_df], axis=1)
    grouped = merged.groupby(["recording_id", "subject_id"], sort=False)[
        [f"p_{c}" for c in classes]
    ].mean()
    pred_idx = grouped.to_numpy().argmax(axis=1)
    pred = classes[pred_idx]
    y_true = grouped.index.get_level_values("subject_id").astype(str).to_numpy()
    accuracy = float(np.mean(pred == y_true))
    balanced = _balanced_accuracy_from_predictions(y_true, pred)
    return {
        "accuracy": accuracy,
        "balanced_accuracy": balanced,
        "n_test_recordings": int(len(y_true)),
        "n_train_windows": int(len(train_windows)),
        "n_test_windows": int(len(test_windows)),
        "n_predicted_classes": int(len(np.unique(pred))),
        "degenerate": bool(len(np.unique(pred)) <= 1),
        "chance": float(1.0 / len(classes)),
    }
