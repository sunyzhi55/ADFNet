"""Tiny end-to-end ADFNet test (full model + temporal backbone).

Uses the transformer temporal encoder so it can run locally without
``mamba_ssm``; the production shell config uses mamba.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from bench.aggregate import aggregate_main, aggregate_supple
from bench.config import load_config
from bench.features import FEATURE_NAMES, recording_key
from bench.supple import run_same_recording_job, run_synthetic
from bench.training import run_probe_job, run_state_job


def _make_feature_cache(out_root: Path, families: tuple[str, ...], n_subjects: int = 20, n_frames: int = 128) -> None:
    cache = out_root / "cache"
    features_root = cache / "features"
    features_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)
    family_blocks = {}
    top_recordings = {}
    for family in families:
        names = list(FEATURE_NAMES[family])
        fam_dir = features_root / family
        fam_dir.mkdir(parents=True, exist_ok=True)
        entries = {}
        for subject_index in range(1, n_subjects + 1):
            subject = f"{subject_index:02d}"
            for task in ("easy", "hard"):
                for state, label in (("alert", 0), ("sleepy", 1)):
                    key = recording_key(subject, task, label)
                    t = np.arange(n_frames, dtype=np.float32)
                    cols = []
                    for channel in range(len(names)):
                        if family == "gaze_target_deviation_adf" and channel == 0:
                            cols.append(
                                20.0 + 5.0 * np.sin(t / 9.0 + subject_index) + rng.normal(0, 0.5, n_frames)
                            )
                        else:
                            cols.append(rng.normal(0.0, 1.0, n_frames) + 0.1 * np.sin(t / 7.0))
                    X = np.stack(cols, axis=1).astype(np.float32)
                    meta = {
                        "key": key,
                        "subject_id": subject,
                        "task_type": task,
                        "label": label,
                        "family": family,
                        "n_frames": n_frames,
                    }
                    np.savez_compressed(
                        fam_dir / f"{key}.npz",
                        X=X,
                        frame_idx=np.arange(n_frames, dtype=np.int64),
                        feature_names=np.asarray(names, dtype=str),
                        meta_json=np.asarray(json.dumps(meta)),
                    )
                    rel = f"features/{family}/{key}.npz"
                    entries[key] = {
                        **meta,
                        "n_channels": len(names),
                        "path": rel,
                        "missing_rate": 0.0,
                        "n_missing_frames": 0,
                        "n_jsonl": n_frames,
                        "n_eye": n_frames,
                        "eye_offset": 0,
                        "alignment_rule": "synthetic",
                        "fps": 30.0,
                    }
                    top_recordings[key] = {
                        "key": key,
                        "subject_id": subject,
                        "task_type": task,
                        "label": label,
                        "n_frames": n_frames,
                    }
        family_blocks[family] = {
            "dim": len(names),
            "n_channels": len(names),
            "feature_names": names,
            "n_recordings": len(entries),
            "recordings": entries,
        }
    manifest = {
        "schema_version": 1,
        "cache_dir": str(cache),
        "features_root": str(features_root),
        "n_recordings": len(top_recordings),
        "families": family_blocks,
        "recordings": top_recordings,
    }
    (features_root / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _config(tmp_path: Path):
    families = ["gaze_target_deviation_adf", "eye_position"]
    cfg = load_config(
        {
            "project": "adfnet",
            "output_root": str(tmp_path / "out"),
            "jsonl_root": str(tmp_path),
            "eye_root": str(tmp_path),
            "families": families,
            "models": ["adfnet", "adfnet_t"],
            "probe_models": ["adfnet", "adfnet_t"],
            "seeds": [7],
            "supple_models": ["adfnet_t"],
            "supple_families": ["eye_position"],
            "supple_seeds": [7],
            "gpu_ids": ["cpu"],
            "device": "cpu",
            "adfnet_encoder": "transformer",
            "adfnet_full_families": ["gaze_target_deviation_adf"],
            "max_folds": 1,
            "epochs": 1,
            "patience": 1,
            "inner_val": 2,
            "window_size": 32,
            "stride": 32,
            "batch_size": 16,
            "num_workers": 0,
            "model_comparison_models": ["adfnet"],
            "identity_model_comparison_models": ["adfnet"],
            "external_main_dirs": [],
            "synth_strengths": [0.0, 1.0],
            "synth_repeats": 1,
            "synth_windows": 8,
            "synth_noise": 1.0,
            "synth_shift": 1.0,
        }
    )
    _make_feature_cache(cfg.output_root, tuple(families))
    return cfg


def test_adfnet_full_and_backbone_pipeline(tmp_path: Path) -> None:
    cfg = _config(tmp_path)
    silent = lambda *args, **kwargs: None
    assert len(cfg.state_pairs()) == 3
    for task_mode in ("all", "easy", "hard"):
        for model_name, family in cfg.state_pairs():
            run_state_job(
                cfg, model_name, family, 7, task_mode=task_mode, force=True, log=silent
            )
    for model_name, family in cfg.probe_pairs():
        run_probe_job(cfg, model_name, family, 7, force=True, log=silent)

    manifest = aggregate_main(cfg, log=silent)
    assert manifest["warnings"] == []
    all_state = pd.read_csv(cfg.state_dir / "loso_metrics_all.csv")
    assert len(all_state) == 5  # 3 all-task fold rows + mean + std
    assert list(all_state["fold"].tail(2)) == ["mean", "std"]
    fold_rows = all_state[all_state["fold"].astype(str).str.startswith("loso_")]
    assert len(fold_rows) == 3
    assert set(fold_rows["train_task_mode"]) == {"all"}
    assert set(fold_rows["eval_task"]) == {"all"}
    # Primary auc/f1 are window-level; recording_* are auxiliary.  The two
    # levels must be stored separately and must not be aliases of each other.
    assert "recording_auc" in all_state.columns
    assert np.allclose(all_state["auc"], all_state["window_auc"], equal_nan=True)
    assert "recording_f1" in all_state.columns
    history = pd.read_csv(
        cfg.checkpoint_root
        / "adfnet"
        / "gaze_target_deviation_adf"
        / "seed7"
        / "fold_01"
        / "history.csv"
    )
    assert {"val_auc", "val_recording_auc"}.issubset(history.columns)
    for column in (
        "train_auc",
        "train_acc",
        "train_f1",
        "val_auc",
        "val_acc",
        "val_f1",
        "val_precision",
        "val_recall",
        "train_cm_tn",
        "val_cm_tp",
        "result_selection_improved",
        "early_stop_bad_epochs",
        "early_stopped",
    ):
        assert column in history.columns, column
    seed_dir = (
        cfg.checkpoint_root / "adfnet" / "gaze_target_deviation_adf" / "seed7"
    )
    for task in ("all", "easy", "hard"):
        seed_csv = seed_dir / f"loso_metrics_{task}.csv"
        assert seed_csv.exists()
        seed_frame = pd.read_csv(seed_csv)
        assert "n_epochs" in seed_frame.columns
        assert "train_task_mode" in seed_frame.columns
        assert list(seed_frame["fold"].tail(2)) == ["mean", "std"]
        assert set(seed_frame["train_task_mode"].dropna()) == {task}
    assert (seed_dir / "easy" / "fold_01" / "history.csv").exists()
    assert (seed_dir / "hard" / "fold_01" / "history.csv").exists()
    assert "best_train_auc" in all_state.columns
    assert "best_val_loss" in all_state.columns
    assert len(pd.read_csv(cfg.state_dir / "loso_metrics_easy.csv")) == 5
    assert len(pd.read_csv(cfg.state_dir / "loso_metrics_hard.csv")) == 5
    assert len(pd.read_csv(cfg.state_dir / "state_summary.csv")) == 9
    assert len(pd.read_csv(cfg.state_dir / "model_comparison.csv")) == 3
    assert (cfg.state_dir / "state_vs_chance.csv").exists()
    state_vs = pd.read_csv(cfg.state_dir / "state_vs_chance.csv")
    assert {"p_raw", "p_holm", "effect_size", "auc_ci_low", "auc_ci_high"}.issubset(
        state_vs.columns
    )
    assert len(state_vs) == 9
    feat_sig = pd.read_csv(cfg.state_dir / "feature_comparison_significance.csv")
    assert not feat_sig.empty
    assert set(feat_sig["model"]) == {"adfnet_t"}  # only the 2-family backbone has pairs

    identity = pd.read_csv(cfg.identity_dir / "identity_metrics.csv")
    assert len(identity) == 3 * 16
    assert set(identity["model"]) == {"adfnet", "adfnet_t"}
    assert len(pd.read_csv(cfg.identity_dir / "identity_model_comparison.csv")) == 5
    protocol_vs = pd.read_csv(cfg.identity_dir / "identity_protocol_vs_chance.csv")
    assert len(protocol_vs) == 3 * 16
    assert {"p_raw", "p_holm", "effect_size", "mean_accuracy_ci_low"}.issubset(
        protocol_vs.columns
    )
    assert (cfg.identity_dir / "identity_model_comparison_significance.csv").exists()

    run_same_recording_job(cfg, "adfnet_t", "eye_position", 7, force=True, log=silent)
    run_synthetic(cfg, force=True, log=silent)
    aggregate_supple(cfg, log=silent)
    same = pd.read_csv(cfg.supple_dir / "same_recording" / "same_recording_metrics.csv")
    assert len(same) == 1
    assert (cfg.supple_dir / "synthetic" / "synthetic_results.csv").exists()
    assert (cfg.output_root / "main" / "summary.md").exists()
