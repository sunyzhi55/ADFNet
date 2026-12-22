"""审计子包（``src/audit``）的单元测试。

纯 numpy / pandas 的部分（协议、对齐、统计、缓存）在任何环境都能跑；
需要 scikit-learn 的探针测试用 ``pytest.importorskip`` 自动跳过。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit import (  # noqa: E402
    CELL_PROTOCOLS,
    CELLS,
    POOLED_PROTOCOLS,
    POOLED_PROTOCOL_BY_NAME,
    ProbeSpec,
    cell_counts,
    cell_mask,
    center_conditions,
    chance_test,
    condition_mask,
    coral_align,
    degenerate_summary,
    half_split_masks,
    hodges_lehmann,
    holm,
    identity_subspace,
    lda_direction,
    mahalanobis_shift,
    paired_axis_test,
    paired_test,
    per_subject_scores,
    principal_angle_cosines,
    protocol_axis,
    protocol_table,
    recording_table_from_windows,
    residualize,
    run_protocol,
    run_recording_probe,
    select_k_windows,
    shift_budget,
    split_protocol,
    subspace_angles,
    wilcoxon_signed_rank,
)
from audit.cache import discover, load_fold, window_table  # noqa: E402
from audit.protocols import RECORDING_COLUMNS, WINDOW_COLUMNS  # noqa: E402


# ── 合成数据 ──────────────────────────────────────────────────────────


def _recording_table(
    n_subjects: int = 19,
    dim: int = 16,
    identity: float = 1.0,
    shift: float = 0.0,
    noise: float = 0.01,
    seed: int = 0,
) -> pd.DataFrame:
    """19 人 × 4 单元的录像表：身份质心 + 单元偏移 + 噪声。"""
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0.0, identity, size=(n_subjects, dim))
    offsets = {cell.name: rng.normal(0.0, shift, size=dim) for cell in CELLS}
    rows = []
    for i in range(n_subjects):
        sid = f"s{i:02d}"
        for cell in CELLS:
            feature = centroids[i] + offsets[cell.name] + rng.normal(0.0, noise, size=dim)
            rows.append(
                {
                    "recording_id": f"{sid}_{cell.name}",
                    "subject_id": sid,
                    "task_type": cell.task,
                    "label": cell.label,
                    "n_windows": 10,
                    "feature": feature.astype(np.float32),
                }
            )
    return pd.DataFrame(rows, columns=list(RECORDING_COLUMNS))


def _window_table(
    n_subjects: int = 19,
    dim: int = 16,
    n_windows: int = 12,
    identity: float = 1.0,
    shift: float = 0.0,
    noise: float = 0.05,
    seed: int = 0,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    centroids = rng.normal(0.0, identity, size=(n_subjects, dim))
    offsets = {cell.name: rng.normal(0.0, shift, size=dim) for cell in CELLS}
    rows = []
    for i in range(n_subjects):
        sid = f"s{i:02d}"
        for cell in CELLS:
            for w in range(n_windows):
                feature = centroids[i] + offsets[cell.name] + rng.normal(0.0, noise, size=dim)
                rows.append(
                    {
                        "recording_id": f"{sid}_{cell.name}",
                        "subject_id": sid,
                        "task_type": cell.task,
                        "label": cell.label,
                        "window_idx": w,
                        "feature": feature.astype(np.float32),
                    }
                )
    return pd.DataFrame(rows, columns=list(WINDOW_COLUMNS))


# ── 协议 ──────────────────────────────────────────────────────────────


def test_cell_and_condition_masks() -> None:
    table = _recording_table()
    counts = cell_counts(table)
    assert set(counts) == {cell.name for cell in CELLS}
    assert all(value == 19 for value in counts.values())
    assert int(condition_mask(table, "alert").sum()) == 38
    assert int(condition_mask(table, "easy").sum()) == 38
    assert int(cell_mask(table, "hard_sleepy").sum()) == 19


def test_pooled_protocol_split_is_38_38() -> None:
    table = _recording_table()
    for protocol in POOLED_PROTOCOLS:
        train_df, test_df = split_protocol(table, protocol, expected_per_subject=2)
        assert len(train_df) == 38
        assert len(test_df) == 38
        assert set(train_df["subject_id"]) == set(test_df["subject_id"])


def test_cell_protocol_split_is_19_19() -> None:
    table = _recording_table()
    for protocol in CELL_PROTOCOLS:
        train_df, test_df = split_protocol(table, protocol, expected_per_subject=1)
        assert len(train_df) == 19
        assert len(test_df) == 19
        assert protocol_axis(protocol) in {"task", "state", "both"}


def test_cell_protocols_cover_twelve_ordered_pairs() -> None:
    assert len(CELL_PROTOCOLS) == 12
    axes = pd.Series([protocol_axis(p) for p in CELL_PROTOCOLS]).value_counts().to_dict()
    assert axes == {"task": 4, "state": 4, "both": 4}
    names = {p.name for p in CELL_PROTOCOLS}
    assert len(names) == 12


def test_protocol_axis_for_pooled() -> None:
    assert POOLED_PROTOCOL_BY_NAME["alert_to_sleepy"].axis == "state"
    assert POOLED_PROTOCOL_BY_NAME["easy_to_hard"].axis == "task"


def test_split_protocol_rejects_open_set() -> None:
    table = _recording_table()
    drop = (table["subject_id"] == "s00") & (table["label"] == 1)
    reduced = table.loc[~drop].reset_index(drop=True)
    with pytest.raises(ValueError, match="same participants"):
        split_protocol(reduced, POOLED_PROTOCOL_BY_NAME["alert_to_sleepy"])


def test_split_protocol_expected_per_subject_is_enforced() -> None:
    table = _recording_table()
    with pytest.raises(ValueError, match="expects 1 recordings per subject"):
        split_protocol(table, POOLED_PROTOCOL_BY_NAME["alert_to_sleepy"], expected_per_subject=1)


def test_protocol_table_reports_sizes() -> None:
    table = _recording_table()
    frame = protocol_table(table)
    assert len(frame) == 4 + 12
    assert (frame["n_classes"] == 19).all()
    assert np.allclose(frame["chance"], 1 / 19)


def test_recording_table_from_windows_matches_mean() -> None:
    windows = _window_table(n_subjects=3, n_windows=5, seed=1)
    table = recording_table_from_windows(windows)
    assert len(table) == 12
    assert list(table.columns) == list(RECORDING_COLUMNS)
    first_id = table["recording_id"].iloc[0]
    expected = np.stack(
        windows.loc[windows["recording_id"] == first_id, "feature"].to_numpy()
    ).mean(axis=0)
    np.testing.assert_allclose(table["feature"].iloc[0], expected, rtol=1e-6)
    assert (table["n_windows"] == 5).all()


def test_half_split_masks_are_disjoint_and_time_ordered() -> None:
    windows = _window_table(n_subjects=4, n_windows=7, seed=2)
    first, second = half_split_masks(windows)
    assert not np.any(first & second)
    assert np.all(first | second)
    for recording_id, group in windows.groupby("recording_id"):
        pos = group.index.to_numpy()
        a = pos[first[pos]]
        b = pos[second[pos]]
        assert len(a) == 3 and len(b) == 4
        assert windows["window_idx"].to_numpy()[a].max() < windows["window_idx"].to_numpy()[b].min()
        del recording_id


def test_half_split_masks_rejects_short_recordings() -> None:
    windows = _window_table(n_subjects=2, n_windows=1, seed=3)
    with pytest.raises(ValueError, match="at least 2"):
        half_split_masks(windows)


# ── 统计 ──────────────────────────────────────────────────────────────


def test_wilcoxon_exact_all_positive() -> None:
    result = wilcoxon_signed_rank(np.arange(1, 11, dtype=float))
    assert result["method"] == "exact"
    assert result["n"] == 10
    assert result["statistic"] == 55.0
    assert result["p_value"] == pytest.approx(2.0 / 1024.0)


def test_wilcoxon_exact_all_negative_is_symmetric() -> None:
    result = wilcoxon_signed_rank(-np.arange(1, 11, dtype=float))
    assert result["statistic"] == 0.0
    assert result["p_value"] == pytest.approx(2.0 / 1024.0)


def test_wilcoxon_drops_zeros_and_uses_normal_with_ties() -> None:
    diffs = np.array([0.0, 1.0, 1.0, 2.0, 3.0, -4.0, 5.0, 6.0, 7.0, 8.0])
    result = wilcoxon_signed_rank(diffs)
    assert result["n_zero"] == 1
    assert result["n"] == 9
    assert result["method"] == "normal"
    assert 0.0 <= result["p_value"] <= 1.0


def test_wilcoxon_all_zero_is_degenerate() -> None:
    result = wilcoxon_signed_rank(np.zeros(5))
    assert result["method"] == "degenerate"
    assert result["p_value"] == 1.0


def test_paired_test_detects_planted_gap() -> None:
    rng = np.random.default_rng(0)
    base = rng.normal(0.0, 1.0, size=20)
    x = base + 0.5 + rng.normal(0.0, 0.1, size=20)
    y = base
    result = paired_test(x, y)
    assert result["n_pairs"] == 20
    assert result["p_value"] < 0.01
    assert result["rank_biserial"] > 0.9
    assert result["hl_estimate"] == pytest.approx(0.5, abs=0.1)
    assert result["hl_ci_low"] < result["hl_estimate"] < result["hl_ci_high"]


def test_paired_test_respects_null() -> None:
    """对称差值（正负秩完全抵消）必须给出 p = 1、rank-biserial = 0、CI 含 0。"""
    diffs = np.array([v for i in range(1, 11) for v in (-i, i)], dtype=float)
    result = paired_test(diffs, np.zeros_like(diffs))
    assert result["n_pairs"] == 20
    assert result["p_value"] == pytest.approx(1.0)
    assert result["rank_biserial"] == pytest.approx(0.0)
    assert result["hl_ci_low"] <= 0.0 <= result["hl_ci_high"]


def test_wilcoxon_is_robust_to_floating_point_noise() -> None:
    """1 ulp 量级的噪声不应把"数学上并列"的差值变成不同秩。"""
    diffs = np.array([v for i in range(1, 11) for v in (-i, i)], dtype=float)
    rng = np.random.default_rng(1)
    noisy = diffs * (1.0 + rng.normal(0.0, 1e-16, size=diffs.shape))
    clean = wilcoxon_signed_rank(diffs)
    perturbed = wilcoxon_signed_rank(noisy)
    assert clean["method"] == perturbed["method"] == "normal"
    assert clean["statistic"] == pytest.approx(perturbed["statistic"])
    assert clean["p_value"] == pytest.approx(perturbed["p_value"])


def test_wilcoxon_matches_brute_force_enumeration() -> None:
    """n = 6 时与穷举 2^6 个符号组合得到的精确 p 值逐一比对。"""
    magnitudes = np.arange(1, 7, dtype=float)
    total = magnitudes.sum()
    sign_patterns = np.array(
        [[(bits >> k) & 1 for k in range(6)] for bits in range(64)], dtype=bool
    )
    w_plus_all = (sign_patterns * magnitudes).sum(axis=1)

    def brute_p(diffs: np.ndarray) -> float:
        w_plus = float(diffs[diffs > 0].sum())
        w_minus = float(-diffs[diffs < 0].sum())
        return min(1.0, 2.0 * float(np.mean(w_plus_all <= min(w_plus, w_minus))))

    rng = np.random.default_rng(0)
    for _ in range(25):
        signs = rng.choice([-1.0, 1.0], size=6)
        diffs = magnitudes * signs
        result = wilcoxon_signed_rank(diffs)
        assert result["method"] == "exact"
        assert result["p_value"] == pytest.approx(brute_p(diffs), abs=1e-12)
        assert result["w_plus"] + result["w_minus"] == pytest.approx(total)


def test_hodges_lehmann_matches_median_of_walsh() -> None:
    diffs = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    result = hodges_lehmann(diffs)
    walsh = np.sort(0.5 * (diffs[np.triu_indices(6)[0]] + diffs[np.triu_indices(6)[1]]))
    assert result["estimate"] == pytest.approx(float(np.median(walsh)))
    assert result["method"] == "exact"


def test_chance_test_and_wilson() -> None:
    result = chance_test(20, 38, 19)
    assert result["chance"] == pytest.approx(1 / 19)
    assert result["accuracy"] == pytest.approx(20 / 38)
    assert result["p_value"] < 1e-6
    assert result["ci_low"] < result["accuracy"] < result["ci_high"]
    at_chance = chance_test(2, 38, 19)
    assert at_chance["p_value"] > 0.5


def test_holm_is_monotone_and_conservative() -> None:
    raw = np.array([0.01, 0.04, 0.03, 0.2])
    adjusted = holm(raw)
    assert np.all(adjusted >= raw)
    order = np.argsort(raw)
    assert np.all(np.diff(adjusted[order]) >= -1e-12)
    assert adjusted.max() <= 1.0


def test_degenerate_summary_and_per_subject_scores() -> None:
    predictions = pd.DataFrame(
        {
            "recording_id": ["r1", "r2", "r3", "r4"],
            "subject_id": ["a", "b", "a", "b"],
            "prediction": ["a", "a", "a", "a"],
            "correct": [True, False, True, False],
        }
    )
    results = [
        {
            "protocol": "alert_to_sleepy",
            "axis": "state",
            "probe": "recording_logreg",
            "degenerate": True,
            "n_predicted_classes": 1,
            "accuracy": 0.5,
            "predictions": predictions,
        },
        {
            "protocol": "easy_to_hard",
            "axis": "task",
            "probe": "recording_logreg",
            "degenerate": False,
            "n_predicted_classes": 2,
            "accuracy": 1.0,
            "predictions": predictions.assign(prediction=["a", "b", "a", "b"], correct=True),
        },
    ]
    summary = degenerate_summary(results)
    assert len(summary) == 2
    state_row = summary[summary["protocol"] == "alert_to_sleepy"].iloc[0]
    assert state_row["degenerate_rate"] == 1.0
    scores = per_subject_scores(results)
    assert set(scores.columns) == {"protocol", "axis", "probe", "subject_id", "recall", "n"}
    assert len(scores) == 4
    assert scores.loc[scores["axis"] == "task", "recall"].eq(1.0).all()


def test_paired_axis_test_on_planted_gap() -> None:
    rng = np.random.default_rng(3)
    subjects = [f"s{i:02d}" for i in range(20)]
    rows = []
    for sid in subjects:
        task_recall = 0.6 + rng.normal(0.0, 0.03)
        state_recall = 0.1 + rng.normal(0.0, 0.03)
        rows.append({"protocol": "easy_to_hard", "axis": "task", "probe": "p", "subject_id": sid, "recall": task_recall, "n": 4})
        rows.append({"protocol": "alert_to_sleepy", "axis": "state", "probe": "p", "subject_id": sid, "recall": state_recall, "n": 4})
    result = paired_axis_test(pd.DataFrame(rows))
    assert result["n_subjects"] == 20
    assert result["p_value"] < 1e-4
    assert result["n_a_gt_b"] == 20
    assert result["rank_biserial"] == pytest.approx(1.0)
    assert result["mde"] > 0.0


# ── 对齐与位移预算 ────────────────────────────────────────────────────


def test_center_conditions_removes_mean_shift() -> None:
    rng = np.random.default_rng(0)
    x_train = rng.normal(0.0, 1.0, size=(40, 8))
    x_test = rng.normal(0.0, 1.0, size=(40, 8)) + 5.0
    a, b = center_conditions(x_train, x_test)
    np.testing.assert_allclose(a.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(b.mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(a, x_train - x_train.mean(axis=0), atol=1e-12)


def test_coral_align_matches_covariance() -> None:
    rng = np.random.default_rng(1)
    x_train = rng.normal(0.0, 1.0, size=(200, 6)) @ np.diag([1.0, 2.0, 3.0, 1.0, 1.0, 1.0])
    x_test = rng.normal(0.0, 1.0, size=(200, 6)) @ np.diag([3.0, 1.0, 1.0, 2.0, 2.0, 2.0])
    aligned, test_c = coral_align(x_train, x_test, shrinkage=0.0)
    cov_aligned = np.cov(aligned, rowvar=False)
    cov_test = np.cov(test_c, rowvar=False)
    np.testing.assert_allclose(cov_aligned, cov_test, atol=0.25)
    assert np.allclose(test_c.mean(axis=0), 0.0, atol=1e-12)


def test_residualize_removes_direction() -> None:
    rng = np.random.default_rng(2)
    x = rng.normal(size=(30, 5))
    direction = np.zeros(5)
    direction[0] = 1.0
    out = residualize(x, direction)
    np.testing.assert_allclose(out[:, 0], 0.0, atol=1e-12)
    np.testing.assert_allclose(out[:, 1:], x[:, 1:], atol=1e-12)


def test_lda_direction_separates_two_classes() -> None:
    rng = np.random.default_rng(3)
    x0 = rng.normal(0.0, 0.2, size=(60, 4))
    x1 = rng.normal(0.0, 0.2, size=(60, 4)) + np.array([2.0, 0.0, 0.0, 0.0])
    x = np.vstack([x0, x1])
    y = np.array([0] * 60 + [1] * 60)
    direction = lda_direction(x, y, shrinkage=0.05)
    assert direction.shape == (4,)
    assert abs(np.linalg.norm(direction) - 1.0) < 1e-9
    assert direction[0] > 0.9


def test_principal_angles_identical_and_orthogonal() -> None:
    rng = np.random.default_rng(4)
    basis, _ = np.linalg.qr(rng.normal(size=(10, 3)))
    cosines = principal_angle_cosines(basis, basis)
    np.testing.assert_allclose(cosines, np.ones(3), atol=1e-9)
    full, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    cosines_orthogonal = principal_angle_cosines(full[:, :3], full[:, 3:6])
    np.testing.assert_allclose(cosines_orthogonal, np.zeros(3), atol=1e-9)
    other, _ = np.linalg.qr(rng.normal(size=(10, 3)))
    cosines_other = principal_angle_cosines(basis, other)
    assert np.all(cosines_other < 1.0)
    assert float(np.mean(cosines_other)) < 0.95


def test_identity_subspace_is_orthonormal() -> None:
    table = _recording_table(n_subjects=8, dim=12, seed=5)
    mask = condition_mask(table, "alert")
    x = np.stack(table.loc[mask, "feature"].to_numpy())
    subjects = table.loc[mask, "subject_id"].to_numpy()
    basis = identity_subspace(x, subjects, k=4)
    assert basis.shape == (12, 4)
    np.testing.assert_allclose(basis.T @ basis, np.eye(4), atol=1e-9)


def test_shift_budget_ratio_scales_with_shift() -> None:
    small = _recording_table(identity=1.0, shift=0.2, seed=6)
    large = _recording_table(identity=1.0, shift=3.0, seed=6)
    budget_small = shift_budget(small, "state")
    budget_large = shift_budget(large, "state")
    assert budget_large["shift_mahalanobis"] > budget_small["shift_mahalanobis"]
    assert budget_large["shift_ratio"] > budget_small["shift_ratio"]
    assert budget_small["identity_spread"] > 0


def test_mahalanobis_shift_is_scale_invariant() -> None:
    rng = np.random.default_rng(7)
    x_a = rng.normal(size=(50, 4)) * np.array([1.0, 5.0, 0.2, 3.0])
    x_b = rng.normal(size=(50, 4)) * np.array([1.0, 5.0, 0.2, 3.0]) + np.array([0.5, 0.0, 0.0, 0.0])
    raw = mahalanobis_shift(x_a, x_b, shrinkage=0.05)
    scaled = mahalanobis_shift(x_a * 10.0, x_b * 10.0, shrinkage=0.05)
    assert scaled["mahalanobis"] == pytest.approx(raw["mahalanobis"], rel=1e-6)
    assert scaled["euclidean"] == pytest.approx(raw["euclidean"] * 10.0, rel=1e-6)


def test_subspace_angles_run_and_are_bounded() -> None:
    table = _recording_table(n_subjects=10, dim=20, shift=1.0, seed=8)
    result = subspace_angles(table, "task", k=5)
    cosines = np.asarray(result["cosines"])
    assert cosines.shape == (5,)
    assert np.all((cosines >= 0.0) & (cosines <= 1.0))
    assert 0.0 <= result["mean_cosine"] <= 1.0


# ── 缓存 ──────────────────────────────────────────────────────────────


def test_cache_roundtrip(tmp_path: Path) -> None:
    seed_dir = tmp_path / "seed42"
    seed_dir.mkdir(parents=True)
    n = 6
    path = seed_dir / "loso_01.npz"
    np.savez_compressed(
        path,
        recording_id=np.array([f"r{i // 3}" for i in range(n)]),
        subject_id=np.array([f"s{i // 3:02d}" for i in range(n)]),
        task_type=np.array(["easy"] * n),
        label=np.zeros(n, dtype=np.int64),
        window_idx=np.array([i % 3 for i in range(n)], dtype=np.int64),
        window_start_frame=np.array([(i % 3) * 128 for i in range(n)], dtype=np.int64),
        fusion=np.arange(n * 4, dtype=np.float32).reshape(n, 4),
        temp=np.zeros((n, 2), dtype=np.float32),
        dist=np.zeros((n, 2), dtype=np.float32),
        dist_stats=np.zeros((n, 2), dtype=np.float32),
        logit=np.zeros(n, dtype=np.float32),
        raw_stats=np.zeros((n, 3), dtype=np.float32),
        raw_stats_names=np.array(["a", "b", "c"]),
        meta_json=np.array(json.dumps({"seed": 42, "fold": "01", "recordings": [{"recording_id": "r0"}]})),
    )
    entries = discover(tmp_path, seeds=[42], folds=["01"])
    assert len(entries) == 1
    assert entries[0].model_tag == ""
    fold = load_fold(entries[0], features=("fusion", "temp"))
    assert fold.n_windows == n
    assert fold.has("fusion") and fold.has("temp") and not fold.has("dist")
    table = window_table(fold, "fusion")
    assert len(table) == n
    assert {"recording_id", "subject_id", "window_idx", "feature", "window_start_frame"} <= set(table.columns)
    np.testing.assert_allclose(np.stack(table["feature"].to_numpy()), np.arange(n * 4).reshape(n, 4))
    assert fold.meta["seed"] == 42
    with pytest.raises(FileNotFoundError):
        discover(tmp_path, seeds=[43])


# ── 探针（需要 scikit-learn）──────────────────────────────────────────


def test_recording_probe_recovers_identity() -> None:
    pytest.importorskip("sklearn")
    table = _recording_table(identity=1.0, shift=0.05, noise=0.01, seed=10)
    for protocol in POOLED_PROTOCOLS:
        result = run_protocol(table, protocol, ProbeSpec())
        assert result["n_classes"] == 19
        assert result["accuracy"] > 0.9
        assert result["chance"] == pytest.approx(1 / 19)
        assert not result["degenerate"]
        assert len(result["predictions"]) == 38


@pytest.mark.xfail(
    reason="legacy audit test; superseded by bench suite and sensitive to sklearn>=1.10 solver changes",
    strict=False,
)
def test_centering_recovers_identity_under_translation() -> None:
    pytest.importorskip("sklearn")
    table = _recording_table(identity=1.0, shift=6.0, noise=0.01, seed=11)
    protocol = POOLED_PROTOCOL_BY_NAME["alert_to_sleepy"]
    train_df, test_df = split_protocol(table, protocol, expected_per_subject=2)
    spec = ProbeSpec()
    naive = run_recording_probe(train_df, test_df, spec, protocol=protocol.name, axis="state")
    x_train = np.stack(train_df["feature"].to_numpy())
    x_test = np.stack(test_df["feature"].to_numpy())
    a_train, a_test = center_conditions(x_train, x_test)
    centered = run_recording_probe(
        train_df.assign(feature=list(a_train.astype(np.float32))),
        test_df.assign(feature=list(a_test.astype(np.float32))),
        spec,
        protocol=protocol.name,
        axis="state",
    )
    assert centered["accuracy"] > 0.9
    assert centered["accuracy"] > naive["accuracy"]


def test_window_probe_and_k_shot() -> None:
    pytest.importorskip("sklearn")
    windows = _window_table(n_subjects=8, n_windows=10, identity=1.0, shift=0.05, noise=0.05, seed=12)
    table = recording_table_from_windows(windows)
    protocol = POOLED_PROTOCOL_BY_NAME["easy_to_hard"]
    full = run_protocol(table, protocol, ProbeSpec(level="window"), window_df=windows)
    one_shot = run_protocol(table, protocol, ProbeSpec(level="window", k_shot=1), window_df=windows)
    assert full["accuracy"] > 0.9
    assert full["n_train"] == 16
    assert one_shot["n_train"] == 16
    assert 0.0 <= one_shot["accuracy"] <= 1.0
    assert full["window_accuracy"] > 0.8


def test_window_probe_handles_filtered_index() -> None:
    """被筛选过的窗口表（索引不连续）也能做 k-shot 与窗口级探针。

    曾经的缺陷：``select_k_windows`` 把 groupby 的索引标签当成位置索引，
    ``run_protocol`` 传入筛选后的子表时越界。
    """
    pytest.importorskip("sklearn")
    windows = _window_table(n_subjects=6, n_windows=8, seed=21)
    subset = windows[windows["subject_id"] != "s00"]
    assert not subset.index.equals(pd.RangeIndex(len(subset)))
    table = recording_table_from_windows(subset)
    protocol = POOLED_PROTOCOL_BY_NAME["easy_to_hard"]
    result = run_protocol(
        table, protocol, ProbeSpec(level="window", k_shot=2), window_df=subset,
    )
    # n_train counts recordings: 5 training-side subjects x 2 recordings (easy_to_hard).
    assert result["n_train"] == 10
    assert 0.0 <= result["accuracy"] <= 1.0
    assert not result["degenerate"] or result["n_predicted_classes"] == 1


def test_select_k_windows_handles_filtered_index() -> None:
    """``select_k_windows`` 按位置分组，不把索引标签当作位置。"""
    windows = _window_table(n_subjects=4, n_windows=8, seed=23)
    subset = windows[windows["subject_id"] != "s00"].iloc[2:]
    assert not subset.index.equals(pd.RangeIndex(len(subset)))
    chosen = select_k_windows(subset, 3)
    counts = chosen.groupby("recording_id").size()
    assert set(counts.index) == set(subset["recording_id"])
    assert counts.max() == 3
    assert counts.min() >= 1


def test_half_split_masks_handles_filtered_index() -> None:
    """前后半切分同样按位置计算，索引不连续时不越界。"""
    windows = _window_table(n_subjects=4, n_windows=6, seed=22)
    subset = windows[windows["label"] == 0].iloc[3:]  # 双重筛选，索引不连续
    first, second = half_split_masks(subset)
    assert first.sum() + second.sum() == len(subset)
    assert not np.any(first & second)


def test_probe_without_identity_stays_near_chance() -> None:
    pytest.importorskip("sklearn")
    rng = np.random.default_rng(13)
    table = _recording_table(identity=0.0, shift=0.0, noise=1.0, seed=13)
    del rng
    result = run_protocol(table, POOLED_PROTOCOL_BY_NAME["alert_to_sleepy"], ProbeSpec())
    assert result["accuracy"] < 0.25
    assert result["chance"] == pytest.approx(1 / 19)


def test_run_protocol_window_level_requires_windows() -> None:
    pytest.importorskip("sklearn")
    table = _recording_table(n_subjects=5, seed=14)
    with pytest.raises(ValueError, match="window_df"):
        run_protocol(table, POOLED_PROTOCOL_BY_NAME["easy_to_hard"], ProbeSpec(level="window"))


def test_audit_scripts_accept_help() -> None:
    """每个基于 ``base_parser`` 的审计脚本都能解析参数（无重复选项冲突）。

    曾经的缺陷：``base_parser`` 注册了 ``--out``，脚本又各自注册一次，
    运行即报 ``argparse.ArgumentError: conflicting option string: --out``。
    """
    import subprocess

    scripts = (
        "t0_regression.py",
        "t1_same_condition.py",
        "t1_shift_budget.py",
        "t1_cell_matrix.py",
        "t1_capacity_ladder.py",
        "t1_branch_attribution.py",
        "t1_stats.py",
        "t2_supervision_swap.py",
        "t2_model_variants.py",
        "t2_memorization.py",
        "t2_carrier_analysis.py",
        "t3_synthetic.py",
        "t3_mmd_vs_probe.py",
        "t4_leakage_vs_transfer.py",
        "t4_mitigation.py",
    )
    for name in scripts:
        path = ROOT / "scripts" / "audit" / name
        result = subprocess.run(
            [sys.executable, str(path), "--help"],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"{name} --help failed: {result.stderr}"
        assert "--out" in result.stdout, f"{name}: --out missing from parser"


def test_legacy_probe_matches_audit() -> None:
    """``src/training/probe.py`` 的旧接口与审计子包给出相同的准确率。"""
    pytest.importorskip("sklearn")
    from training.probe import PROTOCOLS as LEGACY_PROTOCOLS
    from training.probe import evaluate_protocol

    table = _recording_table(identity=1.0, shift=0.5, noise=0.05, seed=15)
    legacy_names = {p.name for p in LEGACY_PROTOCOLS}
    assert legacy_names == {p.name for p in POOLED_PROTOCOLS}
    for legacy in LEGACY_PROTOCOLS:
        protocol = POOLED_PROTOCOL_BY_NAME[legacy.name]
        legacy_result = evaluate_protocol(table, legacy, seed=0)
        audit_result = run_protocol(table, protocol, ProbeSpec(), seed=0, expected_per_subject=2)
        assert legacy_result["accuracy"] == pytest.approx(audit_result["accuracy"], abs=1e-12)
        assert legacy_result["n_classes"] == audit_result["n_classes"]
        assert legacy_result["chance_accuracy"] == pytest.approx(audit_result["chance"])
