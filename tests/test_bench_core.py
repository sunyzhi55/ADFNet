"""Core protocol/statistics tests for the unified bench suite (CPU only)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bench.data import make_nested_folds
from bench.aggregate import _filter_primary_state_rows
from bench.config import load_config
from bench.probes import (
    ALL_PROTOCOLS,
    CELL_PROTOCOLS,
    POOLED_PROTOCOLS,
    PROTOCOL_BY_NAME,
    evaluate_all_protocols,
)
from bench.stats import holm_adjust, paired_wilcoxon
from bench.training import aggregate_recording_predictions, binary_metrics, evaluate_prediction_rows


def _recording_table(seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(1, 20):
        sid = f"{s:02d}"
        for task in ("easy", "hard"):
            for state, label in (("alert", 0), ("sleepy", 1)):
                mu = rng.normal(size=8)
                mu[s % 8] += 1.0
                rows.append(
                    {
                        "recording_id": f"{sid}_{task}_{state}",
                        "subject_id": sid,
                        "task_type": task,
                        "label": label,
                        "n_windows": 3,
                        "feature": mu.astype(np.float32),
                    }
                )
    return pd.DataFrame(rows)


def test_protocol_inventory() -> None:
    assert len(POOLED_PROTOCOLS) == 4
    assert len(CELL_PROTOCOLS) == 12
    assert len(ALL_PROTOCOLS) == 16
    assert len(PROTOCOL_BY_NAME) == 16
    for p in POOLED_PROTOCOLS:
        assert (p.n_train_recordings, p.n_test_recordings) == (38, 38)
        assert p.protocol_group == "pooled"
    for p in CELL_PROTOCOLS:
        assert (p.n_train_recordings, p.n_test_recordings) == (19, 19)
    groups = {p.protocol_group for p in CELL_PROTOCOLS}
    assert groups == {"fixed_task_cross_state", "fixed_state_cross_task", "joint_shift"}


def test_all_protocols_evaluate_on_complete_table() -> None:
    df = _recording_table()
    rows = evaluate_all_protocols(df, seed=0)
    assert len(rows) == 16
    for row in rows:
        assert row["n_classes"] == 19
        assert row["chance"] == pytest.approx(1.0 / 19.0)
        assert 0.0 <= row["accuracy"] <= 1.0
        assert 0.0 <= row["balanced_accuracy"] <= 1.0
        assert row["n_train_recordings"] == row["n_test_recordings"]


def test_protocol_direction_counts() -> None:
    rows = {r["protocol"]: r for r in evaluate_all_protocols(_recording_table(), seed=3)}
    assert rows["alert_to_sleepy"]["n_train_recordings"] == 38
    assert rows["easy_to_hard"]["n_train_recordings"] == 38
    for name in (
        "easy_alert__to__easy_sleepy",
        "easy_alert__to__hard_alert",
        "easy_alert__to__hard_sleepy",
    ):
        assert rows[name]["n_train_recordings"] == 19
        assert rows[name]["protocol_group"] != "pooled"


def test_protocol_condition_map_is_exactly_expected() -> None:
    expected = {
        "alert_to_sleepy": ("alert", "sleepy"),
        "sleepy_to_alert": ("sleepy", "alert"),
        "easy_to_hard": ("easy", "hard"),
        "hard_to_easy": ("hard", "easy"),
        # fixed task, cross state (easy and hard separately)
        "easy_alert__to__easy_sleepy": ("easy_alert", "easy_sleepy"),
        "easy_sleepy__to__easy_alert": ("easy_sleepy", "easy_alert"),
        "hard_alert__to__hard_sleepy": ("hard_alert", "hard_sleepy"),
        "hard_sleepy__to__hard_alert": ("hard_sleepy", "hard_alert"),
        # fixed state, cross task (alert and sleepy separately)
        "easy_alert__to__hard_alert": ("easy_alert", "hard_alert"),
        "hard_alert__to__easy_alert": ("hard_alert", "easy_alert"),
        "easy_sleepy__to__hard_sleepy": ("easy_sleepy", "hard_sleepy"),
        "hard_sleepy__to__easy_sleepy": ("hard_sleepy", "easy_sleepy"),
        # both state and task change
        "easy_alert__to__hard_sleepy": ("easy_alert", "hard_sleepy"),
        "hard_sleepy__to__easy_alert": ("hard_sleepy", "easy_alert"),
        "easy_sleepy__to__hard_alert": ("easy_sleepy", "hard_alert"),
        "hard_alert__to__easy_sleepy": ("hard_alert", "easy_sleepy"),
    }
    actual = {p.name: (p.train_condition, p.test_condition) for p in ALL_PROTOCOLS}
    assert actual == expected


def test_aggregate_rejects_legacy_recording_level_auc() -> None:
    frame = pd.DataFrame(
        [
            {"fold": "loso_01", "auc": 0.99, "window_auc": 0.80, "recording_auc": 0.99},
            {"fold": "loso_02", "auc": 0.90, "window_auc": 0.90, "recording_auc": 0.90},
        ]
    )
    warnings: list[str] = []
    out = _filter_primary_state_rows(frame, source="test", warnings=warnings)
    assert list(out["fold"]) == ["loso_02"]
    assert warnings and "legacy" in warnings[0]


def test_config_rejects_bad_monitor_and_supple_model() -> None:
    with pytest.raises(ValueError, match="MONITOR"):
        load_config({"project": "adfnet", "monitor": "acc"})
    with pytest.raises(ValueError, match="logreg/svm"):
        load_config({"project": "contrast", "supple_models": ["logreg"]})


def test_supple_cli_overrides_env_scope(monkeypatch) -> None:
    import bench.cli as cli

    captured: dict = {}

    class _FakeCfg:
        force = False
        supple_seeds = [7]

        def supple_pairs(self):
            return []

    def fake_load_config(overrides):
        captured.update(overrides)
        return _FakeCfg()

    monkeypatch.setattr(cli, "load_config", fake_load_config)
    monkeypatch.setattr(cli, "_run_jobs_parallel", lambda *a, **k: None)
    args = cli.build_parser().parse_args(
        [
            "supple",
            "--only",
            "same_recording",
            "--models",
            "lstm",
            "--families",
            "eye_position",
            "--seeds",
            "7",
        ]
    )
    assert cli._cmd_supple(args) == 0
    assert captured["supple_models"] == ["lstm"]
    assert captured["supple_families"] == ["eye_position"]
    assert captured["supple_seeds"] == [7]


def test_holm_adjust_monotone_and_order_preserving() -> None:
    raw = [0.01, 0.04, 0.03, 0.5]
    adjusted = holm_adjust(raw)
    assert adjusted[0] == pytest.approx(0.04)
    assert adjusted[2] == pytest.approx(0.09)
    assert adjusted[1] == pytest.approx(0.09)
    assert adjusted[3] == pytest.approx(0.5)
    assert all(0.0 <= v <= 1.0 for v in adjusted)


def test_paired_wilcoxon_degenerate_cases() -> None:
    same = paired_wilcoxon([1, 2, 3], [1, 2, 3])
    assert same["p_raw"] == 1.0
    assert same["n_pairs"] == 3
    two = paired_wilcoxon([0.8, 0.7], [0.5, 0.4])
    assert two["p_raw"] == pytest.approx(0.5)


def test_state_metrics_and_recording_aggregation() -> None:
    rows = pd.DataFrame(
        [
            {"recording_id": "01_easy_alert", "subject_id": "01", "task_type": "easy", "label": 0, "prob": 0.1},
            {"recording_id": "01_easy_alert", "subject_id": "01", "task_type": "easy", "label": 0, "prob": 0.2},
            {"recording_id": "01_easy_sleepy", "subject_id": "01", "task_type": "easy", "label": 1, "prob": 0.9},
            {"recording_id": "01_hard_alert", "subject_id": "01", "task_type": "hard", "label": 0, "prob": 0.3},
            {"recording_id": "01_hard_sleepy", "subject_id": "01", "task_type": "hard", "label": 1, "prob": 0.8},
        ]
    )
    rec = aggregate_recording_predictions(rows, threshold=0.5)
    assert len(rec) == 4
    assert list(rec["pred"]) == [0, 1, 0, 1]
    metrics = evaluate_prediction_rows(rows, threshold=0.5)
    assert set(metrics) == {"all", "easy", "hard"}
    assert metrics["all"]["auc"] == pytest.approx(1.0)
    assert metrics["all"]["acc"] == pytest.approx(1.0)
    assert metrics["easy"]["n_test_recordings"] == 2
    assert metrics["all"]["window_auc"] == pytest.approx(1.0)

    simple = binary_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert simple["cm_tn"] == 2 and simple["cm_tp"] == 2
    assert simple["f1"] == pytest.approx(1.0)


def test_primary_state_metric_is_window_level_not_recording_level() -> None:
    """Recording averaging can saturate at 1.0 while window-level AUC is < 1."""
    rows = []
    values = {
        ("a1", 0): [0.05, 0.10, 0.80, 0.30],
        ("a2", 0): [0.02, 0.08, 0.12, 0.15],
        ("s1", 1): [0.70, 0.75, 0.90, 0.65],
        ("s2", 1): [0.60, 0.85, 0.95, 0.80],
    }
    for (rid, label), probs in values.items():
        for i, p in enumerate(probs):
            rows.append(
                {
                    "recording_id": rid,
                    "subject_id": "01",
                    "task_type": "easy",
                    "label": label,
                    "prob": p,
                }
            )
    metrics = evaluate_prediction_rows(pd.DataFrame(rows), eval_tasks=("all",))
    all_m = metrics["all"]
    # Primary metrics are window-level and must not be 1.0 here.
    assert all_m["auc"] == pytest.approx(0.9296875)
    assert all_m["window_auc"] == all_m["auc"]
    assert all_m["recording_auc"] == pytest.approx(1.0)
    assert all_m["recording_acc"] == pytest.approx(1.0)
    assert all_m["acc"] < 1.0
    assert all_m["recording_auc"] > all_m["auc"]


def test_nested_loso_folds_are_disjoint_and_complete() -> None:
    from types import SimpleNamespace

    recs = [SimpleNamespace(subject_id=f"{i:02d}") for i in range(1, 21)]
    folds = make_nested_folds(recs, seed=25, inner_val=2)
    assert len(folds) == 20
    for fold in folds:
        train, inner, test = (
            set(fold.train_subjects),
            set(fold.inner_subjects),
            set(fold.test_subjects),
        )
        assert test == {fold.outer_subject}
        assert len(inner) == 2
        assert not (train & inner)
        assert not (train & test)
        assert not (inner & test)
        assert train | inner | test == {f"{i:02d}" for i in range(1, 21)}


def test_effect_size_and_ci_are_reported() -> None:
    result = paired_wilcoxon([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], bootstrap_ci=True)
    assert result["effect_size"] == pytest.approx(1.0)
    assert result["effect_size_type"] == "rank_biserial"
    assert result["diff"] == pytest.approx(3.0)
    assert result["diff_ci_low"] <= result["diff"] <= result["diff_ci_high"]
    assert result["effect_size_ci_low"] <= result["effect_size"] <= result["effect_size_ci_high"]
    assert result["cohens_dz"] > 0


def test_task_modes_config_and_validation() -> None:
    cfg = load_config({"project": "adfnet", "task_modes": ["all", "easy"]})
    assert cfg.task_modes == ["all", "easy"]
    with pytest.raises(ValueError, match="unknown task modes"):
        load_config({"project": "adfnet", "task_modes": ["all", "invalid"]})
