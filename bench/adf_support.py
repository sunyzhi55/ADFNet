"""ADFNet-specific Gamma reference / distribution-feature support.

Only the full ``adfnet`` model uses the distribution branch.  The reference
distribution is fitted on alert windows from the 17 training subjects of the
outer fold; the inner-validation subjects and the held-out subject never enter
the fit.  Features are computed from the raw (unscaled) first channel, which
for the native ADF feature family is the gaze-target deviation.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC = PROJECT_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from models.distribution import ReferenceDistribution  # noqa: E402


def _raw_stats(reference: ReferenceDistribution, dataset, feature_window: int) -> np.ndarray:
    raw = np.stack([dataset.raw_window(index) for index in range(len(dataset))], axis=0)
    if raw.ndim != 3 or raw.shape[-1] < 1:
        raise ValueError(f"expected [N,T,C] raw windows; got {raw.shape}")
    values = reference.features_numpy(raw, feature_window=int(feature_window))
    return np.nan_to_num(
        values, nan=0.0, posinf=1.0e6, neginf=-1.0e6
    ).astype(np.float32)


def prepare_training(cfg, train_dataset, val_dataset, seed: int, test_dataset=None) -> dict:
    """Fit the Gamma reference on training alerts and attach normalized stats."""
    values: list[np.ndarray] = []
    for index, sample in enumerate(train_dataset.samples):
        if int(sample.label) == 0:
            values.append(train_dataset.raw_window(index)[:, 0])
    if not values:
        raise ValueError("no alert windows in the training split; cannot fit Gamma reference")
    reference = ReferenceDistribution.fit(
        np.concatenate(values, axis=0).astype(np.float32),
        dist_type="gamma",
        reference_sample_count=int(cfg.dist_reference_samples),
        eps=float(cfg.dist_eps),
        seed=int(seed),
        enable_mean_log_likelihood=True,
        enable_wasserstein=True,
    )
    feature_window = int(cfg.dist_feature_window)
    train_raw = _raw_stats(reference, train_dataset, feature_window)
    val_raw = _raw_stats(reference, val_dataset, feature_window)
    mean = train_raw.mean(axis=0).astype(np.float32)
    std = train_raw.std(axis=0).astype(np.float32)
    std = np.where(std < 1.0e-6, 1.0, std).astype(np.float32)
    train_dataset.set_dist_stats((train_raw - mean) / std)
    val_dataset.set_dist_stats((val_raw - mean) / std)
    if test_dataset is not None:
        test_raw = _raw_stats(reference, test_dataset, feature_window)
        test_dataset.set_dist_stats((test_raw - mean) / std)
    return {
        "gamma_reference": reference.to_checkpoint(),
        "dist_stats_normalizer": {"mean": mean, "std": std},
        "dist_feature_window": feature_window,
        "dist_source_channel": 0,
    }


def restore_for_inference(cfg, dataset, checkpoint: dict) -> None:
    """Attach the checkpoint's distribution features to an inference dataset."""
    extras = checkpoint.get("model_extras") or {}
    state = extras.get("gamma_reference")
    if state is None:
        raise ValueError("ADFNet checkpoint is missing model_extras.gamma_reference")
    saved_cfg = checkpoint.get("config") or {}
    eps = float(saved_cfg.get("BENCH_DIST_EPS", cfg.dist_eps))
    reference = ReferenceDistribution.from_checkpoint(
        state, {"distribution": {"eps": eps}}
    )
    feature_window = int(extras.get("dist_feature_window", cfg.dist_feature_window))
    normalizer = extras.get("dist_stats_normalizer") or {}
    mean = np.asarray(normalizer.get("mean"), dtype=np.float32).reshape(-1)
    std = np.asarray(normalizer.get("std"), dtype=np.float32).reshape(-1)
    if mean.size == 0 or std.size == 0:
        raise ValueError("ADFNet checkpoint is missing dist_stats_normalizer")
    std = np.where(std < 1.0e-6, 1.0, std).astype(np.float32)
    raw = _raw_stats(reference, dataset, feature_window)
    dataset.set_dist_stats((raw - mean) / std)
