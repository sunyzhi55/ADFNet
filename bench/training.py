"""State-recognition training/evaluation, window-feature extraction and jobs."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
import warnings
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

from bench.config import BenchConfig
from bench.data import (
    FeatureStore,
    NestedFold,
    RecordingInfo,
    WindowDataset,
    load_recordings,
    make_nested_folds,
    recordings_for_subjects,
    select_folds,
)
from bench.models import build_model

warnings.filterwarnings("ignore", message="'C' was deprecated.*", category=FutureWarning)
warnings.filterwarnings(
    "ignore", message=r"The `probability` parameter was deprecated.*", category=FutureWarning
)

STATE_METRICS: tuple[str, ...] = (
    # Primary metrics: window-level, matching ADFNet's original
    # ``loso_metrics_all.csv`` (binary_metrics over held-out windows).
    "auc",
    "acc",
    "balanced_accuracy",
    "f1",
    "precision",
    "recall",
    # Explicit window-level aliases (same values as the primary columns).
    "window_auc",
    "window_acc",
    "window_f1",
    # Auxiliary recording-level metrics (average window probability per
    # recording, then evaluate the 4 held-out recordings of the outer subject).
    "recording_auc",
    "recording_acc",
    "recording_balanced_accuracy",
    "recording_f1",
    "recording_precision",
    "recording_recall",
)

# Bump when the meaning/columns of state outputs or markers change in a way
# that makes older cached runs incompatible.  Markers without the current
# schema are ignored and the job is re-run.
OUTPUT_SCHEMA_VERSION: int = 2

# Columns that are identifiers/counts rather than performance metrics; they
# are left blank in the trailing ``mean`` / ``std`` summary rows.
SUMMARY_NON_METRIC_COLUMNS: frozenset[str] = frozenset(
    {
        "seed",
        "n_train_subjects",
        "n_val_subjects",
        "n_train_windows",
        "n_val_windows",
        "n_test_recordings",
        "n_test_windows",
    }
)


def fold_rows_only(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop trailing ``mean``/``std`` summary rows from a loso metrics table."""
    if frame.empty or "fold" not in frame.columns:
        return frame
    folds = frame["fold"].astype(str)
    return frame[~folds.isin(["mean", "std"])].reset_index(drop=True)


def with_summary_rows(frame: pd.DataFrame) -> pd.DataFrame:
    """Append ``mean`` and ``std`` rows (ddof=1) after the per-fold rows.

    Mirrors the original ADFNet ``loso_metrics_*.csv`` convention: the last
    two rows summarise every numeric metric column; identifiers such as seed /
    subject counts / window counts are blank in those rows.  If the table
    already contains summary rows they are replaced, not duplicated.
    """
    rows = fold_rows_only(frame)
    if rows.empty:
        return rows
    rows = rows.copy()
    if "eval_task" in rows.columns and "train_task_mode" not in rows.columns:
        # Older outputs (schema v2 before this column existed) are all-task
        # state models evaluated on all/easy/hard subsets.
        insert_at = int(rows.columns.get_loc("eval_task")) + 1
        rows.insert(insert_at, "train_task_mode", "all")
    numeric_cols = [
        column
        for column in rows.columns
        if column not in SUMMARY_NON_METRIC_COLUMNS
        and pd.api.types.is_numeric_dtype(rows[column])
        and not pd.api.types.is_bool_dtype(rows[column])
    ]
    mean_row: dict = {"fold": "mean"}
    std_row: dict = {"fold": "std"}
    for column in numeric_cols:
        values = pd.to_numeric(rows[column], errors="coerce")
        mean_row[column] = float(values.mean())
        std_row[column] = float(values.std(ddof=1)) if values.notna().sum() > 1 else float("nan")
    return pd.concat([rows, pd.DataFrame([mean_row, std_row])], ignore_index=True, sort=False)


def state_config_signature(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold_name: str | None = None,
    task_mode: str = "all",
) -> str:
    """Stable hash of all training-relevant settings (resume safety)."""
    payload = {
        "model": str(model_name),
        "family": str(family),
        "seed": int(seed),
        "task_mode": str(task_mode),
        "fold": fold_name,
        "window_size": int(cfg.window_size),
        "stride": int(cfg.stride),
        "inner_val": int(cfg.inner_val),
        "epochs": int(cfg.epochs),
        "patience": int(cfg.patience),
        "batch_size": int(cfg.batch_size),
        "lr": float(cfg.lr),
        "weight_decay": float(cfg.weight_decay),
        "grad_clip": float(cfg.grad_clip),
        "monitor": str(cfg.monitor),
        "lr_policy": str(cfg.lr_policy),
        "pct_start": float(cfg.pct_start),
        "threshold": float(cfg.threshold),
        "adfnet_encoder": str(cfg.adfnet_encoder),
        "dist_feature_window": int(cfg.dist_feature_window),
        "dist_reference_samples": int(cfg.dist_reference_samples),
        "dist_eps": float(cfg.dist_eps),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


# ── generic helpers ────────────────────────────────────────────────────


def seed_everything(seed: int) -> None:
    import random

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def resolve_device(cfg: BenchConfig) -> torch.device:
    text = str(cfg.device or "auto")
    if text.lower() == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if text.lower() == "cuda":
        text = "cuda:0"
    return torch.device(text)


def _json_default(value: Any):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"cannot serialize {type(value)!r}")


def write_json(path: str | Path, payload: dict) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    os.replace(tmp, target)
    return target


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=int).reshape(-1)
    y_score = np.asarray(y_score, dtype=float).reshape(-1)
    finite = np.isfinite(y_score)
    y_true, y_score = y_true[finite], y_score[finite]
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))


def binary_metrics(y_true: Sequence[int], y_score: Sequence[float], threshold: float = 0.5) -> dict:
    y = np.asarray(y_true, dtype=int).reshape(-1)
    s = np.asarray(y_score, dtype=float).reshape(-1)
    if len(y) != len(s):
        raise ValueError("y_true and y_score length mismatch")
    pred = (s >= float(threshold)).astype(int)
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "auc": _safe_auc(y, s),
        "acc": float(accuracy_score(y, pred)) if len(y) else float("nan"),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred))
        if len(np.unique(y)) > 1
        else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)) if len(y) else float("nan"),
        "precision": float(precision_score(y, pred, zero_division=0)) if len(y) else float("nan"),
        "recall": float(recall_score(y, pred, zero_division=0)) if len(y) else float("nan"),
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
        "cm_tp": tp,
    }


def aggregate_recording_predictions(window_rows: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Average window probabilities per recording; one row per recording."""
    required = {"recording_id", "subject_id", "task_type", "label", "prob"}
    missing = required - set(window_rows.columns)
    if missing:
        raise ValueError(f"prediction table missing columns: {sorted(missing)}")
    grouped = (
        window_rows.groupby("recording_id", sort=False, as_index=False)
        .agg(
            subject_id=("subject_id", "first"),
            task_type=("task_type", "first"),
            label=("label", "first"),
            prob=("prob", "mean"),
            n_windows=("prob", "size"),
        )
    )
    grouped["pred"] = (grouped["prob"].to_numpy() >= float(threshold)).astype(int)
    return grouped


def evaluate_prediction_rows(
    window_rows: pd.DataFrame,
    *,
    threshold: float = 0.5,
    eval_tasks: Sequence[str] = ("all", "easy", "hard"),
) -> dict[str, dict]:
    """Return window-level (primary) + recording-level (auxiliary) metrics.

    The primary keys (``auc``, ``acc``, ``f1``, ``precision``, ``recall``,
    ``balanced_accuracy``, ``cm_*``) are **window-level**, matching the
    original ADFNet ``loso_metrics_all.csv`` convention.  Recording-level
    metrics are prefixed with ``recording_``; averaging ~69 windows per
    recording reduces noise and can look near-perfect even when window-level
    AUC is clearly below 1, so it must not be used to judge convergence or
    report the main state result.
    """
    if window_rows.empty:
        raise ValueError("no window predictions to evaluate")
    out: dict[str, dict] = {}
    for eval_task in eval_tasks:
        if eval_task == "all":
            subset = window_rows
        else:
            subset = window_rows[window_rows["task_type"].astype(str).str.lower() == eval_task]
        if subset.empty:
            raise ValueError(f"no predictions for eval task {eval_task!r}")
        rec = aggregate_recording_predictions(subset, threshold=threshold)
        y_rec = rec["label"].to_numpy(dtype=int)
        p_rec = rec["prob"].to_numpy(dtype=float)
        rec_metrics = binary_metrics(y_rec, p_rec, threshold=threshold)
        y_win = subset["label"].to_numpy(dtype=int)
        p_win = subset["prob"].to_numpy(dtype=float)
        win_metrics = binary_metrics(y_win, p_win, threshold=threshold)
        out[eval_task] = {
            "n_test_recordings": int(len(rec)),
            "n_test_windows": int(len(subset)),
            **win_metrics,
            "window_auc": win_metrics["auc"],
            "window_acc": win_metrics["acc"],
            "window_f1": win_metrics["f1"],
            "recording_auc": rec_metrics["auc"],
            "recording_acc": rec_metrics["acc"],
            "recording_balanced_accuracy": rec_metrics["balanced_accuracy"],
            "recording_f1": rec_metrics["f1"],
            "recording_precision": rec_metrics["precision"],
            "recording_recall": rec_metrics["recall"],
            "recording_cm_tn": rec_metrics["cm_tn"],
            "recording_cm_fp": rec_metrics["cm_fp"],
            "recording_cm_fn": rec_metrics["cm_fn"],
            "recording_cm_tp": rec_metrics["cm_tp"],
        }
    return out


def _call_model(model: nn.Module, x: torch.Tensor, ctx: dict | None):
    if ctx is None:
        return model(x)
    return model(x, context=ctx)


def _batch_context(batch: dict, device: torch.device) -> dict | None:
    stats = batch.get("dist_stats")
    if stats is None or stats.numel() == 0:
        return None
    return {"dist_stats": stats.to(device, non_blocking=device.type == "cuda")}


@torch.no_grad()
def predict_window_rows(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    return_embeddings: bool = False,
) -> pd.DataFrame:
    model.eval()
    rows: list[dict] = []
    for batch in loader:
        x = batch["x"].to(device, non_blocking=device.type == "cuda")
        ctx = _batch_context(batch, device)
        if return_embeddings:
            if ctx is None:
                emb = model.encode(x)
            else:
                emb = model.encode(x, context=ctx)
            logits = None
        else:
            logits = _call_model(model, x, ctx).reshape(-1).float()
            emb = None
        probs = (
            torch.sigmoid(logits).detach().cpu().numpy().astype(float).tolist()
            if logits is not None
            else [float("nan")] * len(batch["recording_id"])
        )
        emb_np = emb.detach().float().cpu().numpy() if emb is not None else None
        labels = batch["state_label"].detach().cpu().numpy().astype(int).tolist()
        for i, key in enumerate(batch["recording_id"]):
            row = {
                "recording_id": str(key),
                "subject_id": str(batch["subject_id"][i]),
                "task_type": str(batch["task_type"][i]).lower(),
                "label": int(labels[i]),
                "window_idx": int(batch["window_idx"][i].item()),
                "prob": float(probs[i]),
            }
            if emb_np is not None:
                row["feature"] = emb_np[i].astype(np.float32)
            rows.append(row)
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError("model produced no predictions/embeddings")
    return frame


# ── model construction ─────────────────────────────────────────────────


def _build_model(
    cfg: BenchConfig, model_name: str, in_channels: int, *, seed: int = 0
) -> nn.Module:
    kwargs: dict[str, Any] = {"seed": int(seed)}
    if cfg.project == "adfnet":
        kwargs["temporal_encoder"] = cfg.adfnet_encoder
    return build_model(
        model_name,
        in_channels=in_channels,
        seq_len=int(cfg.window_size),
        **kwargs,
    )


# ── classical baselines ────────────────────────────────────────────────


def window_statistics(dataset: WindowDataset) -> np.ndarray:
    """Per-window mean/std for every channel (2C dimensions)."""
    rows = []
    for index in range(len(dataset)):
        values = dataset.raw_window(index).astype(np.float64)
        rows.append(
            np.concatenate(
                [values.mean(axis=0), values.std(axis=0)], axis=0
            )
        )
    return np.asarray(rows, dtype=np.float32)


def _classical_score(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(float)
    scores = np.asarray(model.decision_function(X), dtype=float).reshape(-1)
    # Map SVM margins to a probability-like score; threshold 0.5 <=> margin 0.
    scores = np.clip(scores, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-scores))


def _fit_classical(train_X: np.ndarray, train_y: np.ndarray, model_name: str, C: float, seed: int):
    scaler = StandardScaler()
    X = scaler.fit_transform(train_X)
    if model_name == "logreg":
        model = LogisticRegression(
            C=float(C),
            solver="lbfgs",
            max_iter=3000,
            class_weight="balanced",
            random_state=int(seed),
        )
    elif model_name == "svm":
        model = SVC(
            C=float(C),
            kernel="rbf",
            gamma="scale",
            class_weight="balanced",
            probability=False,
            random_state=int(seed),
            cache_size=1000,
        )
    else:  # pragma: no cover
        raise ValueError(f"unknown classical model: {model_name}")
    model.fit(X, train_y)
    return scaler, model


def _predict_classical(scaler, model, X: np.ndarray) -> np.ndarray:
    return _classical_score(model, scaler.transform(X))


def _window_rows_with_scores(dataset: WindowDataset, scores: np.ndarray) -> pd.DataFrame:
    rows = []
    for sample, score in zip(dataset.samples, scores):
        rows.append(
            {
                "recording_id": sample.recording_key,
                "subject_id": sample.subject_id,
                "task_type": sample.task_type,
                "label": int(sample.label),
                "window_idx": int(sample.window_idx),
                "prob": float(score),
            }
        )
    return pd.DataFrame(rows)


def train_classical_fold(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold: NestedFold,
    recordings: Sequence[RecordingInfo],
    store: FeatureStore,
    *,
    task_mode: str = "all",
) -> dict:
    task_types = None if task_mode == "all" else (task_mode,)
    train_recs = recordings_for_subjects(
        recordings, fold.train_subjects, task_types=task_types
    )
    inner_recs = recordings_for_subjects(
        recordings, fold.inner_subjects, task_types=task_types
    )
    test_recs = recordings_for_subjects(
        recordings, fold.test_subjects, task_types=task_types
    )
    train_ds = store.make_dataset(
        train_recs, window_size=cfg.window_size, stride=cfg.stride
    )
    train_ds.fit_scaler()
    val_ds = store.make_dataset(
        inner_recs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        scaler=train_ds.scaler,
    )
    test_ds = store.make_dataset(
        test_recs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        scaler=train_ds.scaler,
    )
    X_tr = window_statistics(train_ds)
    X_va = window_statistics(val_ds)
    X_te = window_statistics(test_ds)
    y_tr = np.asarray([s.label for s in train_ds.samples], dtype=int)
    grid = [0.01, 0.1, 1.0, 10.0] if model_name == "logreg" else [0.1, 1.0, 10.0]
    best_C = grid[0]
    best_auc = -float("inf")
    best_val_metrics: dict | None = None
    selection: dict[str, float] = {}
    for C in grid:
        scaler, clf = _fit_classical(X_tr, y_tr, model_name, C, seed)
        val_scores = _predict_classical(scaler, clf, X_va)
        val_rows = _window_rows_with_scores(val_ds, val_scores)
        val_metrics = evaluate_prediction_rows(
            val_rows, threshold=cfg.threshold, eval_tasks=(task_mode,)
        )[task_mode]
        auc = float(val_metrics["auc"])
        selection[f"C={C:g}"] = auc
        if math.isfinite(auc) and auc > best_auc:
            best_auc = auc
            best_C = C
            best_val_metrics = val_metrics
    scaler, clf = _fit_classical(X_tr, y_tr, model_name, best_C, seed)
    train_scores = _predict_classical(scaler, clf, X_tr)
    train_rows = _window_rows_with_scores(train_ds, train_scores)
    train_metrics = evaluate_prediction_rows(
        train_rows, threshold=cfg.threshold, eval_tasks=("all",)
    )["all"]
    test_scores = _predict_classical(scaler, clf, X_te)
    test_rows = _window_rows_with_scores(test_ds, test_scores)
    metrics = evaluate_prediction_rows(
        test_rows, threshold=cfg.threshold, eval_tasks=(task_mode,)
    )
    best_val = best_val_metrics or {
        key: float("nan")
        for key in (
            "auc",
            "acc",
            "balanced_accuracy",
            "f1",
            "precision",
            "recall",
            "recording_auc",
            "recording_acc",
            "recording_balanced_accuracy",
            "recording_f1",
        )
    }
    rows = []
    for eval_task in (task_mode,):
        rows.append(
            {
                "fold": fold.name,
                "val_subject": fold.outer_subject,
                "model": model_name,
                "family": family,
                "seed": int(seed),
                "eval_task": eval_task,
                "train_task_mode": task_mode,
                "n_train_subjects": len(fold.train_subjects),
                "n_val_subjects": len(fold.inner_subjects),
                "inner_val_subjects": ",".join(fold.inner_subjects),
                "n_train_windows": int(len(train_ds)),
                "n_val_windows": int(len(val_ds)),
                "n_epochs": 0,
                "early_stopped": False,
                "selection_monitor": "inner_val_window_auc",
                "best_epoch": 0,
                "best_val_auc": float(best_val["auc"]),
                "best_val_f1": float(best_val["f1"]),
                "best_val_acc": float(best_val["acc"]),
                "best_val_balanced_accuracy": float(best_val["balanced_accuracy"]),
                "best_val_precision": float(best_val["precision"]),
                "best_val_recall": float(best_val["recall"]),
                "best_val_loss": float("nan"),
                "best_val_recording_auc": float(best_val["recording_auc"]),
                "best_val_recording_acc": float(best_val["recording_acc"]),
                "best_val_recording_balanced_accuracy": float(
                    best_val["recording_balanced_accuracy"]
                ),
                "best_val_recording_f1": float(best_val["recording_f1"]),
                "best_train_auc": float(train_metrics["auc"]),
                "best_train_acc": float(train_metrics["acc"]),
                "best_train_balanced_accuracy": float(
                    train_metrics["balanced_accuracy"]
                ),
                "best_train_f1": float(train_metrics["f1"]),
                "best_train_precision": float(train_metrics["precision"]),
                "best_train_recall": float(train_metrics["recall"]),
                "best_train_loss": float("nan"),
                "best_train_recording_auc": float(train_metrics["recording_auc"]),
                "best_train_recording_acc": float(train_metrics["recording_acc"]),
                "best_train_recording_f1": float(train_metrics["recording_f1"]),
                "c_selected": float(best_C),
                **metrics[eval_task],
            }
        )
    return {
        "rows": rows,
        "selection": selection,
        "n_train_windows": int(len(train_ds)),
        "n_val_windows": int(len(val_ds)),
    }


# ── deep model training ────────────────────────────────────────────────


def train_deep_fold(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold: NestedFold,
    recordings: Sequence[RecordingInfo],
    store: FeatureStore,
    device: torch.device,
    *,
    checkpoint_path: Path,
    history_path: Path | None = None,
    task_mode: str = "all",
) -> dict:
    task_types = None if task_mode == "all" else (task_mode,)
    train_recs = recordings_for_subjects(
        recordings, fold.train_subjects, task_types=task_types
    )
    inner_recs = recordings_for_subjects(
        recordings, fold.inner_subjects, task_types=task_types
    )
    test_recs = recordings_for_subjects(
        recordings, fold.test_subjects, task_types=task_types
    )
    train_ds = store.make_dataset(
        train_recs, window_size=cfg.window_size, stride=cfg.stride
    )
    train_ds.fit_scaler()
    val_ds = store.make_dataset(
        inner_recs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        scaler=train_ds.scaler,
    )
    test_ds = store.make_dataset(
        test_recs,
        window_size=cfg.window_size,
        stride=cfg.stride,
        scaler=train_ds.scaler,
    )

    seed_everything(int(seed) * 1000 + int(fold.fold_index) + 1)
    model = _build_model(
        cfg, model_name, store.n_channels, seed=int(seed)
    ).to(device)
    model_extras: dict = {}
    if bool(getattr(model, "requires_distribution", False)):
        from bench import adf_support

        model_extras = adf_support.prepare_training(
            cfg, train_ds, val_ds, int(seed), test_dataset=test_ds
        )

    generator = torch.Generator()
    generator.manual_seed(int(seed) * 1000 + int(fold.fold_index) + 17)
    train_loader = DataLoader(
        train_ds,
        batch_size=int(cfg.batch_size),
        shuffle=True,
        num_workers=int(cfg.num_workers),
        generator=generator,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=int(cfg.num_workers),
        pin_memory=device.type == "cuda",
    )
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(cfg.lr),
        weight_decay=float(cfg.weight_decay),
    )
    total_steps = max(1, int(cfg.epochs) * len(train_loader))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(cfg.lr),
        total_steps=total_steps,
        pct_start=float(cfg.pct_start),
        anneal_strategy="cos",
        cycle_momentum=True,
    )

    best_score = -float("inf")
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    history: list[dict] = []
    for epoch in range(1, int(cfg.epochs) + 1):
        model.train()
        running_loss = 0.0
        n_batches = 0
        train_probs: list[np.ndarray] = []
        train_labels: list[np.ndarray] = []
        train_recording_ids: list[str] = []
        train_subject_ids: list[str] = []
        train_task_types: list[str] = []
        for batch in train_loader:
            x = batch["x"].to(device, non_blocking=device.type == "cuda")
            y = batch["label"].to(device, non_blocking=device.type == "cuda")
            ctx = _batch_context(batch, device)
            optimizer.zero_grad(set_to_none=True)
            logits = _call_model(model, x, ctx).reshape(-1)
            loss = criterion(logits, y)
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                continue
            loss.backward()
            if cfg.grad_clip and float(cfg.grad_clip) > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.detach().cpu())
            n_batches += 1
            train_probs.append(
                torch.sigmoid(logits.detach()).cpu().numpy().astype(float)
            )
            train_labels.append(
                batch["state_label"].detach().cpu().numpy().astype(int)
            )
            train_recording_ids.extend(str(v) for v in batch["recording_id"])
            train_subject_ids.extend(str(v) for v in batch["subject_id"])
            train_task_types.extend(str(v).lower() for v in batch["task_type"])

        train_loss = running_loss / max(n_batches, 1)
        if train_probs:
            train_rows = pd.DataFrame(
                {
                    "recording_id": train_recording_ids,
                    "subject_id": train_subject_ids,
                    "task_type": train_task_types,
                    "label": np.concatenate(train_labels, axis=0),
                    "prob": np.concatenate(train_probs, axis=0),
                }
            )
            train_metrics = evaluate_prediction_rows(
                train_rows, threshold=cfg.threshold, eval_tasks=("all",)
            )["all"]
        else:
            train_rows = pd.DataFrame()
            train_metrics = {
                key: float("nan")
                for key in (
                    "auc",
                    "acc",
                    "balanced_accuracy",
                    "f1",
                    "precision",
                    "recall",
                    "cm_tn",
                    "cm_fp",
                    "cm_fn",
                    "cm_tp",
                    "recording_auc",
                    "recording_acc",
                    "recording_balanced_accuracy",
                    "recording_f1",
                )
            }

        val_rows = predict_window_rows(model, val_loader, device)
        val_metrics = evaluate_prediction_rows(
            val_rows, threshold=cfg.threshold, eval_tasks=(task_mode,)
        )[task_mode]
        val_loss = _binary_cross_entropy(val_rows, device)
        # Selection uses window-level metrics (~554 windows on 2 inner subjects):
        # recording-level AUC on only 8 recordings saturates at 1.0 after epoch
        # one and would stop training far too early.
        val_auc = float(val_metrics["auc"])
        val_f1 = float(val_metrics["f1"])
        monitor = val_auc if cfg.monitor == "val_auc" else val_f1
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            # Train metrics are collected during the training pass (dropout on),
            # matching the original ADFNet history.csv convention.
            "train_auc": float(train_metrics["auc"]),
            "train_acc": float(train_metrics["acc"]),
            "train_balanced_accuracy": float(train_metrics["balanced_accuracy"]),
            "train_f1": float(train_metrics["f1"]),
            "train_precision": float(train_metrics["precision"]),
            "train_recall": float(train_metrics["recall"]),
            "train_cm_tn": int(train_metrics["cm_tn"]),
            "train_cm_fp": int(train_metrics["cm_fp"]),
            "train_cm_fn": int(train_metrics["cm_fn"]),
            "train_cm_tp": int(train_metrics["cm_tp"]),
            # Validation metrics are computed in eval mode; primary = window-level.
            "val_auc": val_auc,
            "val_acc": float(val_metrics["acc"]),
            "val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
            "val_f1": val_f1,
            "val_precision": float(val_metrics["precision"]),
            "val_recall": float(val_metrics["recall"]),
            "val_cm_tn": int(val_metrics["cm_tn"]),
            "val_cm_fp": int(val_metrics["cm_fp"]),
            "val_cm_fn": int(val_metrics["cm_fn"]),
            "val_cm_tp": int(val_metrics["cm_tp"]),
            # Recording-level metrics are auxiliary (noisy on 8 recordings).
            "train_recording_auc": float(train_metrics["recording_auc"]),
            "train_recording_acc": float(train_metrics["recording_acc"]),
            "train_recording_balanced_accuracy": float(
                train_metrics["recording_balanced_accuracy"]
            ),
            "train_recording_f1": float(train_metrics["recording_f1"]),
            "val_recording_auc": float(val_metrics["recording_auc"]),
            "val_recording_acc": float(val_metrics["recording_acc"]),
            "val_recording_f1": float(val_metrics["recording_f1"]),
            "val_recording_balanced_accuracy": float(
                val_metrics["recording_balanced_accuracy"]
            ),
        }
        # Primary selection is window-level inner-val AUROC (or F1).  When the
        # metric is tied (e.g. it saturates at 1.0) prefer the lower validation
        # loss; this prevents locking `best_epoch` to epoch 1 while the model is
        # still visibly improving.
        score_finite = math.isfinite(monitor)
        score_better = score_finite and monitor > best_score + 1.0e-7
        score_tied_better_loss = (
            score_finite
            and abs(monitor - best_score) <= 1.0e-7
            and val_loss < best_loss - 1.0e-12
        )
        improved = best_epoch == 0 or score_better or score_tied_better_loss
        if improved:
            best_score = float(monitor) if math.isfinite(monitor) else -float("inf")
            best_loss = float(val_loss)
            best_epoch = epoch
            bad_epochs = 0
            payload = {
                "format": "bench_state_v1",
                "model_name": model_name,
                "family": family,
                "seed": int(seed),
                "fold": fold.name,
                "fold_index": int(fold.fold_index),
                "outer_subject": fold.outer_subject,
                "train_subjects": list(fold.train_subjects),
                "inner_subjects": list(fold.inner_subjects),
                "test_subjects": list(fold.test_subjects),
                "window_size": int(cfg.window_size),
                "stride": int(cfg.stride),
                "n_channels": int(store.n_channels),
                "feature_names": list(store.feature_names),
                "config": cfg.to_env(),
                "state_dict": model.state_dict(),
                "scaler": {
                    "mean": np.asarray(train_ds.scaler[0], dtype=np.float32),
                    "std": np.asarray(train_ds.scaler[1], dtype=np.float32),
                },
                "model_extras": model_extras,
                "best_epoch": int(best_epoch),
                "best_val_auc": float(val_auc),
                "best_val_f1": float(val_f1),
                "best_val_acc": float(val_metrics["acc"]),
                "best_val_balanced_accuracy": float(val_metrics["balanced_accuracy"]),
                "best_val_precision": float(val_metrics["precision"]),
                "best_val_recall": float(val_metrics["recall"]),
                "best_val_loss": float(val_loss),
                "best_val_recording_auc": float(val_metrics["recording_auc"]),
                "best_val_recording_acc": float(val_metrics["recording_acc"]),
                "best_val_recording_balanced_accuracy": float(
                    val_metrics["recording_balanced_accuracy"]
                ),
                "best_val_recording_f1": float(val_metrics["recording_f1"]),
                "best_train_auc": float(train_metrics["auc"]),
                "best_train_acc": float(train_metrics["acc"]),
                "best_train_balanced_accuracy": float(
                    train_metrics["balanced_accuracy"]
                ),
                "best_train_f1": float(train_metrics["f1"]),
                "best_train_precision": float(train_metrics["precision"]),
                "best_train_recall": float(train_metrics["recall"]),
                "best_train_loss": float(train_loss),
                "best_train_recording_auc": float(train_metrics["recording_auc"]),
                "best_train_recording_acc": float(train_metrics["recording_acc"]),
                "best_train_recording_f1": float(train_metrics["recording_f1"]),
            }
            _atomic_torch_save(payload, checkpoint_path)
        else:
            bad_epochs += 1
        will_stop = bad_epochs >= int(cfg.patience)
        row.update(
            {
                "result_selection_monitor": str(cfg.monitor),
                "result_selection_best": float(best_score)
                if math.isfinite(best_score)
                else float("nan"),
                "result_selection_improved": bool(improved),
                "early_stop_monitor": str(cfg.monitor),
                "early_stop_best": float(best_score)
                if math.isfinite(best_score)
                else float("nan"),
                "early_stop_bad_epochs": int(bad_epochs),
                "early_stop_improved": bool(improved),
                "early_stopped": bool(will_stop),
            }
        )
        history.append(row)
        if history_path is not None:
            history_path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(history).to_csv(history_path, index=False)
        if will_stop:
            break

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    test_rows = predict_window_rows(model, test_loader, device)
    metrics = evaluate_prediction_rows(
        test_rows, threshold=cfg.threshold, eval_tasks=(task_mode,)
    )
    n_epochs = int(len(history))
    stopped_early = bool(history[-1].get("early_stopped", False)) if history else False
    rows = []
    for eval_task in (task_mode,):
        rows.append(
            {
                "fold": fold.name,
                "val_subject": fold.outer_subject,
                "model": model_name,
                "family": family,
                "seed": int(seed),
                "eval_task": eval_task,
                "train_task_mode": task_mode,
                "n_train_subjects": len(fold.train_subjects),
                "n_val_subjects": len(fold.inner_subjects),
                "inner_val_subjects": ",".join(fold.inner_subjects),
                "n_train_windows": int(len(train_ds)),
                "n_val_windows": int(len(val_ds)),
                "n_epochs": n_epochs,
                "early_stopped": stopped_early,
                "selection_monitor": str(cfg.monitor),
                "best_epoch": int(checkpoint.get("best_epoch", best_epoch)),
                "best_val_auc": float(checkpoint.get("best_val_auc", float("nan"))),
                "best_val_f1": float(checkpoint.get("best_val_f1", float("nan"))),
                "best_val_acc": float(checkpoint.get("best_val_acc", float("nan"))),
                "best_val_balanced_accuracy": float(
                    checkpoint.get("best_val_balanced_accuracy", float("nan"))
                ),
                "best_val_precision": float(
                    checkpoint.get("best_val_precision", float("nan"))
                ),
                "best_val_recall": float(
                    checkpoint.get("best_val_recall", float("nan"))
                ),
                "best_val_loss": float(checkpoint.get("best_val_loss", float("nan"))),
                "best_val_recording_auc": float(
                    checkpoint.get("best_val_recording_auc", float("nan"))
                ),
                "best_val_recording_acc": float(
                    checkpoint.get("best_val_recording_acc", float("nan"))
                ),
                "best_val_recording_balanced_accuracy": float(
                    checkpoint.get("best_val_recording_balanced_accuracy", float("nan"))
                ),
                "best_val_recording_f1": float(
                    checkpoint.get("best_val_recording_f1", float("nan"))
                ),
                "best_train_auc": float(checkpoint.get("best_train_auc", float("nan"))),
                "best_train_acc": float(checkpoint.get("best_train_acc", float("nan"))),
                "best_train_balanced_accuracy": float(
                    checkpoint.get("best_train_balanced_accuracy", float("nan"))
                ),
                "best_train_f1": float(checkpoint.get("best_train_f1", float("nan"))),
                "best_train_precision": float(
                    checkpoint.get("best_train_precision", float("nan"))
                ),
                "best_train_recall": float(
                    checkpoint.get("best_train_recall", float("nan"))
                ),
                "best_train_loss": float(checkpoint.get("best_train_loss", float("nan"))),
                "best_train_recording_auc": float(
                    checkpoint.get("best_train_recording_auc", float("nan"))
                ),
                "best_train_recording_acc": float(
                    checkpoint.get("best_train_recording_acc", float("nan"))
                ),
                "best_train_recording_f1": float(
                    checkpoint.get("best_train_recording_f1", float("nan"))
                ),
                "c_selected": float("nan"),
                **metrics[eval_task],
            }
        )
    return {
        "rows": rows,
        "history": history,
        "best_epoch": int(checkpoint.get("best_epoch", best_epoch)),
        "n_train_windows": int(len(train_ds)),
        "n_val_windows": int(len(val_ds)),
    }


def _binary_cross_entropy(rows: pd.DataFrame, device: torch.device) -> float:
    if rows.empty:
        return float("nan")
    y = torch.tensor(rows["label"].to_numpy(dtype=float), device=device)
    p = torch.tensor(rows["prob"].to_numpy(dtype=float), device=device).clamp(1e-7, 1 - 1e-7)
    return float(nn.functional.binary_cross_entropy(p, y).detach().cpu())


# ── checkpoints and extraction ─────────────────────────────────────────


def load_state_checkpoint(cfg: BenchConfig, checkpoint_path: str | Path, device: torch.device):
    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(f"state checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    model_name = str(checkpoint["model_name"])
    model_cfg = cfg
    saved_cfg = checkpoint.get("config") or {}
    try:
        # The saved config wins for architecture-critical settings, so a
        # checkpoint can still be loaded after the shell encoder was changed
        # (e.g. transformer smoke -> mamba production).
        if saved_cfg.get("BENCH_ADFNET_ENCODER"):
            model_cfg = replace(
                model_cfg,
                adfnet_encoder=str(saved_cfg["BENCH_ADFNET_ENCODER"]),
            )
        if saved_cfg.get("BENCH_DIST_EPS") is not None:
            model_cfg = replace(model_cfg, dist_eps=float(saved_cfg["BENCH_DIST_EPS"]))
    except (TypeError, ValueError):
        model_cfg = cfg
    model = _build_model(
        model_cfg,
        model_name,
        int(checkpoint["n_channels"]),
        seed=int(checkpoint.get("seed", 0)),
    ).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, checkpoint


def extract_window_features(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold: NestedFold,
    recordings: Sequence[RecordingInfo],
    *,
    checkpoint_path: str | Path | None = None,
    device: torch.device | None = None,
    subjects: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Extract frozen window-level 64-d representations for one outer fold."""
    device = device or resolve_device(cfg)
    ckpt_path = (
        Path(checkpoint_path)
        if checkpoint_path is not None
        else state_fold_dir(cfg, model_name, family, seed, fold) / "best.pt"
    )
    model, checkpoint = load_state_checkpoint(cfg, ckpt_path, device)
    if int(checkpoint["n_channels"]) != int(FeatureStore(cfg.feature_cache_dir, family).n_channels):
        raise ValueError("checkpoint channel count does not match feature family")
    store = FeatureStore(cfg.feature_cache_dir, family)
    if subjects is None:
        probe_subjects = fold.probe_subjects
    else:
        probe_subjects = tuple(subjects)
    recs = recordings_for_subjects(recordings, probe_subjects)
    dataset = store.make_dataset(
        recs, window_size=cfg.window_size, stride=cfg.stride
    )
    scaler = checkpoint.get("scaler")
    if scaler is None:
        raise ValueError("checkpoint missing channel scaler")
    dataset.set_scaler(scaler["mean"], scaler["std"])
    if bool(getattr(model, "requires_distribution", False)):
        from bench import adf_support

        adf_support.restore_for_inference(cfg, dataset, checkpoint)
    loader = DataLoader(
        dataset,
        batch_size=int(cfg.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=False,
    )
    frame = predict_window_rows(model, loader, device, return_embeddings=True)
    frame["fold"] = fold.name
    frame["val_subject"] = fold.outer_subject
    return frame


# ── job paths / markers ────────────────────────────────────────────────


def state_seed_dir(cfg: BenchConfig, model_name: str, family: str, seed: int) -> Path:
    return cfg.checkpoint_root / model_name / family / f"seed{int(seed)}"


def state_job_dir(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    task_mode: str = "all",
) -> Path:
    base = cfg.state_dir / "loso" / model_name / family / f"seed{int(seed)}"
    return base if task_mode == "all" else base / task_mode


def state_fold_dir(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold: NestedFold,
    task_mode: str = "all",
) -> Path:
    base = state_seed_dir(cfg, model_name, family, seed)
    if task_mode != "all":
        base = base / task_mode
    return base / f"fold_{fold.outer_subject}"


def identity_job_dir(cfg: BenchConfig, model_name: str, family: str, seed: int) -> Path:
    return cfg.identity_dir / "loso" / model_name / family / f"seed{int(seed)}"


def _marker_path(cfg: BenchConfig, kind: str, model_name: str, family: str, seed: int) -> Path:
    return cfg.marker_root / kind / f"{model_name}__{family}__seed{int(seed)}.json"


def _state_marker(cfg, model, family, seed, task_mode: str = "all"):
    path = _marker_path(cfg, "state", model, family, seed)
    if task_mode != "all":
        path = path.with_name(path.name[: -len(".json")] + f"__{task_mode}.json")
    return path


def _probe_marker(cfg, model, family, seed):
    return _marker_path(cfg, "identity", model, family, seed)


def _expected_fold_names(cfg: BenchConfig, seed: int) -> list[str]:
    recordings = load_recordings(cfg)
    folds = select_folds(
        make_nested_folds(recordings, seed=int(seed), inner_val=int(cfg.inner_val)),
        cfg.max_folds,
    )
    return [fold.name for fold in folds]


def state_job_complete(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    task_mode: str = "all",
) -> bool:
    marker = _state_marker(cfg, model_name, family, seed, task_mode)
    job_dir = state_job_dir(cfg, model_name, family, seed, task_mode)
    seed_dir = state_seed_dir(cfg, model_name, family, seed)
    cache_task_dir = seed_dir if task_mode == "all" else seed_dir / task_mode
    mode_file = f"loso_metrics_{task_mode}.csv"
    if not marker.exists():
        return False
    if not (job_dir / mode_file).exists():
        return False
    # Per-seed convenience copies: task dir + seed-root copy.
    if not (cache_task_dir / mode_file).exists():
        return False
    if not (seed_dir / mode_file).exists():
        return False
    if not (state_job_dir(cfg, model_name, family, seed, "all") / mode_file).exists():
        return False
    try:
        payload = read_json(marker)
        expected = set(_expected_fold_names(cfg, seed))
        return (
            bool(payload.get("complete"))
            and int(payload.get("schema_version", 0)) == OUTPUT_SCHEMA_VERSION
            and set(payload.get("folds", [])) == expected
            and (
                "config_signature" not in payload
                or payload.get("config_signature")
                == state_config_signature(cfg, model_name, family, seed, task_mode=task_mode)
            )
        )
    except Exception:
        return False


def probe_job_complete(cfg: BenchConfig, model_name: str, family: str, seed: int) -> bool:
    marker = _probe_marker(cfg, model_name, family, seed)
    if not marker.exists() or not (
        identity_job_dir(cfg, model_name, family, seed) / "identity_metrics.csv"
    ).exists():
        return False
    try:
        # A retrained state model (its marker is rewritten) invalidates the
        # identity job even though the probe marker still exists.
        state_marker = _state_marker(cfg, model_name, family, seed)
        if (
            state_marker.exists()
            and state_marker.stat().st_mtime > marker.stat().st_mtime
        ):
            return False
    except OSError:
        return False
    try:
        payload = read_json(marker)
        return (
            bool(payload.get("complete"))
            and int(payload.get("schema_version", 0)) == OUTPUT_SCHEMA_VERSION
            and set(payload.get("folds", [])) == set(_expected_fold_names(cfg, seed))
        )
    except Exception:
        return False


def _fold_metrics_path(
    cfg, model_name, family, seed, fold, task_mode: str = "all"
) -> Path:
    return (
        state_fold_dir(cfg, model_name, family, seed, fold, task_mode)
        / "fold_metrics.json"
    )


def run_state_job(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    *,
    task_mode: str = "all",
    force: bool = False,
    log=print,
) -> Path:
    """Train one state classifier (model × family × seed × task_mode) over selected folds."""
    if task_mode not in ("all", "easy", "hard"):
        raise ValueError(f"unknown task mode: {task_mode!r}")
    if cfg.project == "adfnet" and model_name == "adfnet":
        if family not in cfg.adfnet_full_families:
            raise ValueError(
                f"full ADFNet is only trained on {cfg.adfnet_full_families}; got family={family!r}"
            )
    job_dir = state_job_dir(cfg, model_name, family, seed, task_mode)
    marker = _state_marker(cfg, model_name, family, seed, task_mode)
    if not force and state_job_complete(cfg, model_name, family, seed, task_mode):
        log(f"[skip] state {model_name}/{family}/seed{seed}/{task_mode}: complete")
        return job_dir
    device = resolve_device(cfg)
    recordings = load_recordings(cfg)
    folds = select_folds(
        make_nested_folds(recordings, seed=int(seed), inner_val=int(cfg.inner_val)),
        cfg.max_folds,
    )
    store = FeatureStore(cfg.feature_cache_dir, family)
    rows: list[dict] = []
    done_folds: list[str] = []
    t0 = time.time()
    for fold in folds:
        fold_dir = state_fold_dir(cfg, model_name, family, seed, fold, task_mode)
        fold_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = _fold_metrics_path(
            cfg, model_name, family, seed, fold, task_mode
        )
        checkpoint_path = fold_dir / "best.pt"
        if (
            not force
            and metrics_path.exists()
            and (model_name in ("logreg", "svm") or checkpoint_path.exists())
        ):
            fold_payload = read_json(metrics_path)
            fold_signature = fold_payload.get("config_signature")
            if int(fold_payload.get("schema_version", 0)) == OUTPUT_SCHEMA_VERSION and (
                fold_signature is None
                or fold_signature
                == state_config_signature(
                    cfg, model_name, family, seed, fold.name, task_mode=task_mode
                )
            ):
                rows.extend(fold_payload["rows"])
                done_folds.append(fold.name)
                log(f"[resume] {model_name}/{family}/seed{seed}/{task_mode} {fold.name}")
                continue
        fold_start = time.time()
        if model_name in ("logreg", "svm"):
            result = train_classical_fold(
                cfg,
                model_name,
                family,
                int(seed),
                fold,
                recordings,
                store,
                task_mode=task_mode,
            )
        else:
            result = train_deep_fold(
                cfg,
                model_name,
                family,
                int(seed),
                fold,
                recordings,
                store,
                device,
                checkpoint_path=checkpoint_path,
                history_path=fold_dir / "history.csv",
                task_mode=task_mode,
            )
        write_json(
            metrics_path,
            {
                "schema_version": OUTPUT_SCHEMA_VERSION,
                "config_signature": state_config_signature(
                    cfg, model_name, family, seed, fold.name, task_mode=task_mode
                ),
                "model": model_name,
                "family": family,
                "seed": int(seed),
                "task_mode": task_mode,
                "fold": fold.name,
                "rows": result["rows"],
                "selection": result.get("selection", {}),
                "elapsed_seconds": round(time.time() - fold_start, 2),
            },
        )
        rows.extend(result["rows"])
        done_folds.append(fold.name)
        mode_row = next(r for r in result["rows"] if r["eval_task"] == task_mode)
        log(
            f"[fold] {model_name}/{family}/seed{seed}/{task_mode} {fold.name} "
            f"auc={mode_row['auc']:.4f} f1={mode_row['f1']:.4f} "
            f"best_epoch={mode_row['best_epoch']} ({time.time() - fold_start:.1f}s)"
        )
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise RuntimeError(
            f"state job produced no rows: {model_name}/{family}/seed{seed}/{task_mode}"
        )
    job_dir.mkdir(parents=True, exist_ok=True)
    # One file per training mode: loso_metrics_all / easy / hard.
    # The cache tree keeps all-task fold dirs at seed root and easy/hard fold
    # dirs under seed/easy and seed/hard; the three summary CSVs always sit at
    # the seed root for direct inspection.
    mode_file = f"loso_metrics_{task_mode}.csv"
    part = frame.sort_values("fold").reset_index(drop=True)
    summary = with_summary_rows(part)
    seed_root = state_seed_dir(cfg, model_name, family, seed)
    cache_task_dir = seed_root if task_mode == "all" else seed_root / task_mode
    cache_task_dir.mkdir(parents=True, exist_ok=True)
    seed_root.mkdir(parents=True, exist_ok=True)
    main_seed_root = state_job_dir(cfg, model_name, family, seed, "all")
    main_seed_root.mkdir(parents=True, exist_ok=True)
    summary.to_csv(job_dir / mode_file, index=False)
    summary.to_csv(main_seed_root / mode_file, index=False)
    summary.to_csv(cache_task_dir / mode_file, index=False)
    summary.to_csv(seed_root / mode_file, index=False)
    write_json(
        marker,
        {
            "complete": True,
            "schema_version": OUTPUT_SCHEMA_VERSION,
            "config_signature": state_config_signature(
                cfg, model_name, family, seed, task_mode=task_mode
            ),
            "model": model_name,
            "family": family,
            "seed": int(seed),
            "task_mode": task_mode,
            "folds": done_folds,
            "n_folds": len(folds),
            "elapsed_seconds": round(time.time() - t0, 1),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    log(
        f"[done] state {model_name}/{family}/seed{seed}/{task_mode}: {len(done_folds)} folds "
        f"in {time.time() - t0:.1f}s -> {job_dir}"
    )
    return job_dir


def run_probe_job(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    *,
    force: bool = False,
    log=print,
) -> Path:
    """Extract frozen embeddings and evaluate the 16 identity protocols."""
    from bench.probes import evaluate_all_protocols, recording_table_from_windows

    if model_name in ("logreg", "svm"):
        raise ValueError("logreg/svm are traditional state baselines and get no identity probe")
    job_dir = identity_job_dir(cfg, model_name, family, seed)
    marker = _probe_marker(cfg, model_name, family, seed)
    if not force and probe_job_complete(cfg, model_name, family, seed):
        log(f"[skip] identity {model_name}/{family}/seed{seed}: complete")
        return job_dir
    device = resolve_device(cfg)
    recordings = load_recordings(cfg)
    folds = select_folds(
        make_nested_folds(recordings, seed=int(seed), inner_val=int(cfg.inner_val)),
        cfg.max_folds,
    )
    cache_dir = (
        cfg.marker_root
        / f"identity_folds_v{OUTPUT_SCHEMA_VERSION}"
        / model_name
        / family
        / f"seed{int(seed)}"
    )
    all_rows: list[dict] = []
    t0 = time.time()
    for fold in folds:
        fold_cache = cache_dir / f"{fold.name}.csv"
        checkpoint_path = (
            state_fold_dir(cfg, model_name, family, seed, fold) / "best.pt"
        )
        cache_is_current = fold_cache.exists() and (
            not checkpoint_path.exists()
            or fold_cache.stat().st_mtime >= checkpoint_path.stat().st_mtime
        )
        if not force and cache_is_current:
            all_rows.extend(pd.read_csv(fold_cache).to_dict(orient="records"))
            log(f"[resume] identity {model_name}/{family}/seed{seed} {fold.name}")
            continue
        fold_start = time.time()
        window_df = extract_window_features(
            cfg, model_name, family, int(seed), fold, recordings, device=device
        )
        recording_df = recording_table_from_windows(window_df)
        rows = evaluate_all_protocols(
            recording_df,
            seed=int(seed),
            C=float(cfg.probe_C),
            max_iter=int(cfg.probe_max_iter),
        )
        fold_rows = []
        for row in rows:
            fold_rows.append(
                {
                    "model": model_name,
                    "family": family,
                    "seed": int(seed),
                    "fold": fold.name,
                    "val_subject": fold.outer_subject,
                    **row,
                }
            )
        fold_frame = pd.DataFrame(fold_rows)
        fold_cache.parent.mkdir(parents=True, exist_ok=True)
        fold_frame.to_csv(fold_cache, index=False)
        all_rows.extend(fold_rows)
        pooled = fold_frame[fold_frame["protocol_group"] == "pooled"]["accuracy"].mean()
        log(
            f"[probe] {model_name}/{family}/seed{seed} {fold.name} "
            f"pooled_acc={pooled:.4f} ({time.time() - fold_start:.1f}s)"
        )
    if not all_rows:
        raise RuntimeError(f"probe job produced no rows: {model_name}/{family}/seed{seed}")
    frame = pd.DataFrame(all_rows)
    job_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(job_dir / "identity_metrics.csv", index=False)
    write_json(
        marker,
        {
            "complete": True,
            "schema_version": OUTPUT_SCHEMA_VERSION,
            "model": model_name,
            "family": family,
            "seed": int(seed),
            "folds": [f.name for f in folds],
            "n_protocols": 16,
            "elapsed_seconds": round(time.time() - t0, 1),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    log(
        f"[done] identity {model_name}/{family}/seed{seed}: {len(folds)} folds "
        f"in {time.time() - t0:.1f}s -> {job_dir}"
    )
    return job_dir
