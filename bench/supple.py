"""Supplementary experiments: same-recording control and synthetic validation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from bench.config import BenchConfig
from bench.data import (
    load_recordings,
    make_nested_folds,
    recordings_for_subjects,
    select_folds,
)
from bench.probes import (
    ALL_PROTOCOLS,
    PROTOCOL_GROUPS,
    evaluate_protocol,
    evaluate_protocols_from_window_df,
    fit_window_identity_probe,
    recording_table_from_windows,
)
from bench.stats import holm_adjust, one_sample_wilcoxon, summarize_values
from bench.training import (
    OUTPUT_SCHEMA_VERSION,
    extract_window_features,
    read_json,
    resolve_device,
    state_fold_dir,
    write_json,
)

SAME_PROTOCOL = "same_recording_halfsplit"
SYNTH_GROUP_ORDER: tuple[str, ...] = PROTOCOL_GROUPS + ("overall",)


# ── paths ──────────────────────────────────────────────────────────────


def same_recording_job_dir(cfg: BenchConfig, model_name: str, family: str, seed: int) -> Path:
    return cfg.supple_dir / "same_recording" / "loso" / model_name / family / f"seed{int(seed)}"


def _same_marker(cfg: BenchConfig, model_name: str, family: str, seed: int) -> Path:
    return cfg.marker_root / "same_recording" / f"{model_name}__{family}__seed{int(seed)}.json"


def _same_fold_cache(
    cfg: BenchConfig, model_name: str, family: str, seed: int, fold_name: str
) -> Path:
    return (
        cfg.marker_root
        / f"same_recording_folds_v{OUTPUT_SCHEMA_VERSION}"
        / model_name
        / family
        / f"seed{int(seed)}"
        / f"{fold_name}.csv"
    )


def same_recording_complete(cfg: BenchConfig, model_name: str, family: str, seed: int) -> bool:
    marker = _same_marker(cfg, model_name, family, seed)
    job_dir = same_recording_job_dir(cfg, model_name, family, seed)
    if not marker.exists() or not (job_dir / "same_recording_metrics.csv").exists():
        return False
    try:
        state_marker = (
            cfg.marker_root / "state" / f"{model_name}__{family}__seed{int(seed)}.json"
        )
        if (
            state_marker.exists()
            and state_marker.stat().st_mtime > marker.stat().st_mtime
        ):
            return False
    except OSError:
        return False
    try:
        payload = read_json(marker)
        expected = {
            fold.name
            for fold in select_folds(
                make_nested_folds(
                    load_recordings(cfg), seed=int(seed), inner_val=int(cfg.inner_val)
                ),
                cfg.max_folds,
            )
        }
        return (
            bool(payload.get("complete"))
            and int(payload.get("schema_version", 0)) == OUTPUT_SCHEMA_VERSION
            and set(payload.get("folds", [])) == expected
        )
    except Exception:
        return False


# ── same-recording control ─────────────────────────────────────────────


def _split_windows_by_frame(
    window_df: pd.DataFrame,
    recordings: Sequence,
    *,
    window_size: int,
    stride: int,
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    """Split each recording's windows into non-overlapping early/late halves."""
    frames = {rec.key: int(rec.n_frames) for rec in recordings}
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    method = "gap_frame_half"
    for key, group in window_df.groupby("recording_id", sort=False):
        n_frames = frames.get(str(key))
        if n_frames is None:
            raise KeyError(f"recording {key} not in metadata")
        starts = group["window_idx"].to_numpy(dtype=int) * int(stride)
        ends = starts + int(window_size)
        cut = n_frames // 2
        early = ends <= cut
        late = starts >= cut
        if early.sum() == 0 or late.sum() == 0:
            # Short-recording fallback: only use a split at a real frame gap
            # between two windows.  Never fall back to overlapping windows.
            order = np.argsort(starts, kind="stable")
            early_idx = None
            for split_at in range(1, len(order)):
                if ends[order[split_at - 1]] <= starts[order[split_at]]:
                    early_idx = order[:split_at]
                    late_idx = order[split_at:]
                    break
            if early_idx is None or len(early_idx) == 0 or len(late_idx) == 0:
                raise ValueError(
                    f"recording {key}: only {len(group)} window(s) and no frame-disjoint "
                    "early/late split exists; cannot build a leak-free same-recording control"
                )
            early = np.zeros(len(group), dtype=bool)
            late = np.zeros(len(group), dtype=bool)
            early[early_idx] = True
            late[late_idx] = True
            method = "window_index_gap_fallback"
        train_parts.append(group.loc[early])
        test_parts.append(group.loc[late])
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(test_parts, ignore_index=True),
        method,
    )


def _same_recording_fold(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    fold,
    recordings,
    *,
    device,
) -> list[dict]:
    window_df = extract_window_features(
        cfg, model_name, family, int(seed), fold, recordings, device=device
    )
    probe_recordings = recordings_for_subjects(recordings, fold.probe_subjects)
    early, late, method = _split_windows_by_frame(
        window_df,
        probe_recordings,
        window_size=cfg.window_size,
        stride=cfg.stride,
    )
    cols = ["recording_id", "subject_id", "feature"]
    forward = fit_window_identity_probe(
        early[cols],
        late[cols],
        seed=int(seed),
        C=float(cfg.same_rec_C),
        max_iter=int(cfg.probe_max_iter),
    )
    reverse = fit_window_identity_probe(
        late[cols],
        early[cols],
        seed=int(seed),
        C=float(cfg.same_rec_C),
        max_iter=int(cfg.probe_max_iter),
    )
    return [
        {
            "model": model_name,
            "family": family,
            "seed": int(seed),
            "fold": fold.name,
            "val_subject": fold.outer_subject,
            "protocol": SAME_PROTOCOL,
            "split_method": method,
            "n_train_recordings": int(early["recording_id"].nunique()),
            "n_test_recordings": int(late["recording_id"].nunique()),
            "n_classes": int(len(fold.probe_subjects)),
            "chance": 1.0 / float(len(fold.probe_subjects)),
            "n_train_windows_forward": int(len(early)),
            "n_test_windows_forward": int(len(late)),
            "n_train_windows_reverse": int(len(late)),
            "n_test_windows_reverse": int(len(early)),
            "accuracy_forward": float(forward["accuracy"]),
            "accuracy_reverse": float(reverse["accuracy"]),
            "accuracy": 0.5 * (float(forward["accuracy"]) + float(reverse["accuracy"])),
            "balanced_accuracy": 0.5
            * (float(forward["balanced_accuracy"]) + float(reverse["balanced_accuracy"])),
            "degenerate": bool(forward["degenerate"] or reverse["degenerate"]),
        }
    ]


def run_same_recording_job(
    cfg: BenchConfig,
    model_name: str,
    family: str,
    seed: int,
    *,
    force: bool = False,
    log=print,
) -> Path:
    job_dir = same_recording_job_dir(cfg, model_name, family, seed)
    marker = _same_marker(cfg, model_name, family, seed)
    if not force and same_recording_complete(cfg, model_name, family, seed):
        log(f"[skip] same_recording {model_name}/{family}/seed{seed}: complete")
        return job_dir
    device = resolve_device(cfg)
    recordings = load_recordings(cfg)
    folds = select_folds(
        make_nested_folds(recordings, seed=int(seed), inner_val=int(cfg.inner_val)),
        cfg.max_folds,
    )
    rows: list[dict] = []
    t0 = time.time()
    for fold in folds:
        fold_cache = _same_fold_cache(cfg, model_name, family, seed, fold.name)
        checkpoint_path = state_fold_dir(cfg, model_name, family, seed, fold) / "best.pt"
        cache_is_current = fold_cache.exists() and (
            not checkpoint_path.exists()
            or fold_cache.stat().st_mtime >= checkpoint_path.stat().st_mtime
        )
        if not force and cache_is_current:
            rows.extend(pd.read_csv(fold_cache).to_dict(orient="records"))
            log(f"[resume] same_recording {model_name}/{family}/seed{seed} {fold.name}")
            continue
        fold_start = time.time()
        fold_rows = _same_recording_fold(
            cfg,
            model_name,
            family,
            int(seed),
            fold,
            recordings,
            device=device,
        )
        fold_cache.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(fold_rows).to_csv(fold_cache, index=False)
        rows.extend(fold_rows)
        log(
            f"[same-recording] {model_name}/{family}/seed{seed} {fold.name} "
            f"acc={fold_rows[0]['accuracy']:.4f} ({time.time() - fold_start:.1f}s)"
        )
    if not rows:
        raise RuntimeError("same-recording job produced no rows")
    job_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(job_dir / "same_recording_metrics.csv", index=False)
    write_json(
        marker,
        {
            "complete": True,
            "schema_version": OUTPUT_SCHEMA_VERSION,
            "model": model_name,
            "family": family,
            "seed": int(seed),
            "folds": [f.name for f in folds],
            "elapsed_seconds": round(time.time() - t0, 1),
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
    )
    log(
        f"[done] same_recording {model_name}/{family}/seed{seed}: {len(folds)} folds "
        f"in {time.time() - t0:.1f}s"
    )
    return job_dir


# ── synthetic validation ───────────────────────────────────────────────


def _synthetic_window_table(
    *,
    strength: float,
    seed: int,
    n_subjects: int = 19,
    n_windows: int = 34,
    dim: int = 64,
    noise: float = 1.0,
    shift: float = 1.0,
) -> pd.DataFrame:
    """Simulate 19 identities × 4 cells with a controllable identity code."""
    rng = np.random.default_rng(int(seed))
    identity_codes = rng.normal(0.0, 1.0, size=(n_subjects, dim))
    # Normalize the global condition directions so shift strength is comparable.
    v_state = rng.normal(0.0, 1.0, size=dim)
    v_task = rng.normal(0.0, 1.0, size=dim)
    v_state /= np.linalg.norm(v_state) + 1e-12
    v_task /= np.linalg.norm(v_task) + 1e-12
    rows: list[dict] = []
    for s_idx in range(n_subjects):
        subject = f"{s_idx + 1:02d}"
        for task in ("easy", "hard"):
            for state in ("alert", "sleepy"):
                task_sign = -1.0 if task == "easy" else 1.0
                state_sign = -1.0 if state == "alert" else 1.0
                label = 0 if state == "alert" else 1
                recording_effect = rng.normal(0.0, noise, size=dim)
                mean = (
                    float(strength) * identity_codes[s_idx]
                    + float(shift) * (state_sign * v_state + task_sign * v_task)
                    + recording_effect
                )
                windows = mean[None, :] + float(noise) * rng.normal(
                    0.0, 1.0, size=(n_windows, dim)
                )
                key = f"{subject}_{task}_{state}"
                for w_idx in range(n_windows):
                    rows.append(
                        {
                            "recording_id": key,
                            "subject_id": subject,
                            "task_type": task,
                            "label": label,
                            "window_idx": w_idx,
                            "n_windows": n_windows,
                            "feature": windows[w_idx].astype(np.float32),
                        }
                    )
    return pd.DataFrame(rows)


def _synthetic_summary(results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[dict] = []
    for (strength, group_name), part in results.groupby(
        ["strength", "protocol_group"], sort=True
    ):
        rows.append(
            {
                "strength": float(strength),
                "protocol_group": group_name,
                "n_observations": int(len(part)),
                "n_repeats": int(part["repeat"].nunique()),
                "chance": float(part["chance"].mean()),
                "accuracy_mean": float(part["accuracy"].mean()),
                "accuracy_std": float(part["accuracy"].std(ddof=1))
                if len(part) > 1
                else 0.0,
                "balanced_accuracy_mean": float(part["balanced_accuracy"].mean()),
                "degenerate_rate": float(part["degenerate"].astype(float).mean()),
            }
        )
    # Overall across all 16 protocols.
    for strength, part in results.groupby("strength", sort=True):
        rows.append(
            {
                "strength": float(strength),
                "protocol_group": "overall",
                "n_observations": int(len(part)),
                "n_repeats": int(part["repeat"].nunique()),
                "chance": float(part["chance"].mean()),
                "accuracy_mean": float(part["accuracy"].mean()),
                "accuracy_std": float(part["accuracy"].std(ddof=1))
                if len(part) > 1
                else 0.0,
                "balanced_accuracy_mean": float(part["balanced_accuracy"].mean()),
                "degenerate_rate": float(part["degenerate"].astype(float).mean()),
            }
        )
    summary = pd.DataFrame(rows).sort_values(["strength", "protocol_group"]).reset_index(drop=True)
    zero = results[np.isclose(results["strength"], 0.0)]
    zero_rows: list[dict] = []
    if not zero.empty:
        zero = zero.copy()
        # A raw "accuracy > chance" event is common under the null; use an
        # exact one-sided binomial test per (repeat, protocol) for a proper
        # zero-injection false-positive rate.
        pvals = []
        for row in zero.itertuples(index=False):
            n_test = int(row.n_test_recordings)
            k = int(round(float(row.accuracy) * n_test))
            pvals.append(
                float(
                    binomtest(
                        k, n_test, p=float(row.chance), alternative="greater"
                    ).pvalue
                )
            )
        zero["p_binom"] = pvals
        zero["significant_above_chance"] = zero["p_binom"] < 0.05
        for (group_name,), part in zero.groupby(["protocol_group"], sort=True):
            zero_rows.append(
                {
                    "protocol_group": group_name,
                    "n_observations": int(len(part)),
                    "chance": float(part["chance"].mean()),
                    "accuracy_mean": float(part["accuracy"].mean()),
                    "accuracy_std": float(part["accuracy"].std(ddof=1))
                    if len(part) > 1
                    else 0.0,
                    "above_chance_rate": float(
                        (part["accuracy"] > part["chance"]).astype(float).mean()
                    ),
                    "false_positive_rate": float(
                        part["significant_above_chance"].astype(float).mean()
                    ),
                    "false_positive_rate_above_chance": float(
                        (part["accuracy"] > part["chance"]).astype(float).mean()
                    ),
                }
            )
        zero_rows.append(
            {
                "protocol_group": "overall",
                "n_observations": int(len(zero)),
                "chance": float(zero["chance"].mean()),
                "accuracy_mean": float(zero["accuracy"].mean()),
                "accuracy_std": float(zero["accuracy"].std(ddof=1))
                if len(zero) > 1
                else 0.0,
                "above_chance_rate": float(
                    (zero["accuracy"] > zero["chance"]).astype(float).mean()
                ),
                "false_positive_rate": float(
                    zero["significant_above_chance"].astype(float).mean()
                ),
                "false_positive_rate_above_chance": float(
                    (zero["accuracy"] > zero["chance"]).astype(float).mean()
                ),
            }
        )
    zero_frame = pd.DataFrame(zero_rows).sort_values("protocol_group").reset_index(drop=True)
    return summary, zero_frame


def run_synthetic(cfg: BenchConfig, *, force: bool = False, log=print) -> Path:
    out_dir = cfg.supple_dir / "synthetic"
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / "synthetic_results.csv"
    if results_path.exists() and not force:
        log("[skip] synthetic results already exist")
        return results_path
    t0 = time.time()
    rows: list[dict] = []
    for repeat in range(int(cfg.synth_repeats)):
        base_seed = int(cfg.synth_seed) + 1009 * repeat
        for strength in cfg.synth_strengths:
            windows = _synthetic_window_table(
                strength=float(strength),
                seed=base_seed,
                n_windows=int(cfg.synth_windows),
                noise=float(cfg.synth_noise),
                shift=float(cfg.synth_shift),
            )
            recording_df = recording_table_from_windows(windows)
            protocol_rows = []
            for protocol in ALL_PROTOCOLS:
                try:
                    row = evaluate_protocol(
                        recording_df,
                        protocol,
                        seed=int(cfg.synth_seed) + repeat,
                        C=float(cfg.probe_C),
                        max_iter=int(cfg.probe_max_iter),
                    )
                    protocol_rows.append(row)
                except Exception as exc:  # a malformed simulation should be visible, not silent
                    raise RuntimeError(
                        f"synthetic evaluation failed at repeat={repeat}, strength={strength}, "
                        f"protocol={protocol.name}: {exc}"
                    ) from exc
            for row in protocol_rows:
                rows.append(
                    {
                        "strength": float(strength),
                        "repeat": int(repeat),
                        "sim_seed": base_seed,
                        "protocol": row["protocol"],
                        "protocol_group": row["protocol_group"],
                        "axis": row["axis"],
                        "n_train_recordings": row["n_train_recordings"],
                        "n_test_recordings": row["n_test_recordings"],
                        "n_classes": row["n_classes"],
                        "chance": row["chance"],
                        "accuracy": row["accuracy"],
                        "balanced_accuracy": row["balanced_accuracy"],
                        "degenerate": row["degenerate"],
                    }
                )
        log(f"[synthetic] repeat {repeat + 1}/{cfg.synth_repeats} done")
    results = pd.DataFrame(rows)
    results.to_csv(results_path, index=False)
    summary, zero = _synthetic_summary(results)
    summary.to_csv(out_dir / "synthetic_summary.csv", index=False)
    zero.to_csv(out_dir / "synthetic_zero_fp.csv", index=False)
    write_json(
        out_dir / "run_manifest.json",
        {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_subjects": 19,
            "n_cells": 4,
            "n_windows": int(cfg.synth_windows),
            "dim": 64,
            "strengths": [float(v) for v in cfg.synth_strengths],
            "repeats": int(cfg.synth_repeats),
            "noise": float(cfg.synth_noise),
            "condition_shift": float(cfg.synth_shift),
            "n_protocols": len(ALL_PROTOCOLS),
            "elapsed_seconds": round(time.time() - t0, 1),
        },
    )
    log(
        f"[done] synthetic: {len(results)} rows ({len(cfg.synth_strengths)} strengths × "
        f"{cfg.synth_repeats} repeats × {len(ALL_PROTOCOLS)} protocols) -> {out_dir}"
    )
    return results_path


# ── aggregation ────────────────────────────────────────────────────────


def _concat_local_same(cfg: BenchConfig) -> pd.DataFrame:
    import glob

    paths = sorted(
        glob.glob(
            str(cfg.supple_dir / "same_recording" / "loso" / "*" / "*" / "seed*" / "same_recording_metrics.csv")
        )
    )
    frames = [pd.read_csv(p) for p in paths]
    frames = [f for f in frames if not f.empty]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def aggregate_supple_outputs(cfg: BenchConfig) -> dict:
    same_dir = cfg.supple_dir / "same_recording"
    manifest: dict[str, Any] = {
        "project": cfg.project,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    same = _concat_local_same(cfg)
    if not same.empty:
        same_dir.mkdir(parents=True, exist_ok=True)
        same.to_csv(same_dir / "same_recording_metrics.csv", index=False)
        rows = []
        for (model, family), part in same.groupby(["model", "family"], sort=True):
            acc_fold = (
                part.groupby(["seed", "fold"], as_index=False)["accuracy"]
                .mean()
                .groupby("fold")["accuracy"]
                .mean()
            )
            bacc_fold = (
                part.groupby(["seed", "fold"], as_index=False)["balanced_accuracy"]
                .mean()
                .groupby("fold")["balanced_accuracy"]
                .mean()
            )
            acc_ci = summarize_values(acc_fold.to_list())
            bacc_ci = summarize_values(bacc_fold.to_list())
            rows.append(
                {
                    "model": model,
                    "family": family,
                    "n_seeds": int(part["seed"].nunique()),
                    "n_folds": int(part["fold"].nunique()),
                    "n_observations": int(len(part)),
                    "chance": float(part["chance"].mean()),
                    "accuracy_mean": float(part["accuracy"].mean()),
                    "accuracy_std": float(part["accuracy"].std(ddof=1))
                    if len(part) > 1
                    else 0.0,
                    "accuracy_ci_low": acc_ci["ci_low"],
                    "accuracy_ci_high": acc_ci["ci_high"],
                    "balanced_accuracy_mean": float(part["balanced_accuracy"].mean()),
                    "balanced_accuracy_std": float(part["balanced_accuracy"].std(ddof=1))
                    if len(part) > 1
                    else 0.0,
                    "balanced_accuracy_ci_low": bacc_ci["ci_low"],
                    "balanced_accuracy_ci_high": bacc_ci["ci_high"],
                    "accuracy_seed_std": float(
                        part.groupby("seed")["accuracy"].mean().std(ddof=1)
                    )
                    if part["seed"].nunique() > 1
                    else 0.0,
                }
            )
        summary = pd.DataFrame(rows)
        summary.to_csv(same_dir / "same_recording_summary.csv", index=False)
        test_rows = []
        for (model, family), part in same.groupby(["model", "family"], sort=True):
            per_seed_fold = part.groupby(["seed", "fold"], as_index=False)["accuracy"].mean()
            per_fold = per_seed_fold.groupby("fold")["accuracy"].mean()
            test = one_sample_wilcoxon(
                per_fold.to_numpy(),
                float(part["chance"].mean()),
                alternative="greater",
                bootstrap_ci=True,
            )
            acc_ci = summarize_values(per_fold.to_list())
            test_rows.append(
                {
                    "model": model,
                    "family": family,
                    "n_folds": int(len(per_fold)),
                    "mean_accuracy": test["mean"],
                    "mean_accuracy_ci_low": acc_ci["ci_low"],
                    "mean_accuracy_ci_high": acc_ci["ci_high"],
                    "chance": test["mu"],
                    "diff": test["diff"],
                    "diff_ci_low": test["diff_ci_low"],
                    "diff_ci_high": test["diff_ci_high"],
                    "effect_size": test["effect_size"],
                    "effect_size_type": test["effect_size_type"],
                    "effect_size_ci_low": test["effect_size_ci_low"],
                    "effect_size_ci_high": test["effect_size_ci_high"],
                    "cohens_dz": test["cohens_dz"],
                    "statistic": test["statistic"],
                    "p_raw": test["p_raw"],
                }
            )
        vs = pd.DataFrame(test_rows)
        vs["p_holm"] = np.nan
        for model, idx in vs.groupby("model").groups.items():
            vs.loc[idx, "p_holm"] = holm_adjust(vs.loc[idx, "p_raw"].tolist())
        vs["alpha"] = 0.05
        vs["significant"] = vs["p_holm"] < 0.05
        vs.to_csv(same_dir / "same_recording_vs_chance.csv", index=False)
        write_json(
            same_dir / "run_manifest.json",
            {
                "generated_at": manifest["generated_at"],
                "protocol": SAME_PROTOCOL,
                "n_observations": int(len(same)),
                "models": sorted(same["model"].unique().tolist()),
                "families": sorted(same["family"].unique().tolist()),
            },
        )
        manifest["same_recording_rows"] = int(len(same))
    else:
        manifest["same_recording_rows"] = 0

    results_path = cfg.supple_dir / "synthetic" / "synthetic_results.csv"
    if results_path.exists():
        results = pd.read_csv(results_path)
        summary, zero = _synthetic_summary(results)
        summary.to_csv(cfg.supple_dir / "synthetic" / "synthetic_summary.csv", index=False)
        zero.to_csv(cfg.supple_dir / "synthetic" / "synthetic_zero_fp.csv", index=False)
        manifest["synthetic_rows"] = int(len(results))

    lines = [
        f"# {cfg.project_root.name} supplementary experiments",
        "",
        f"Generated: {manifest['generated_at']}",
        "",
        "## Same-recording control",
        "Half-split within each recording (early windows -> late windows and reverse); "
        "chance = 1/19. This is an upper-bound/control, not a cross-condition result.",
        "",
        "## Synthetic validation",
        "19 identities × 4 cells; 64-d identity code injected at controlled strength; "
        "the same 16 protocols are evaluated. `strength=0` measures false positives above chance.",
        "",
    ]
    if (same_dir / "same_recording_summary.csv").exists():
        lines += [
            "```text",
            pd.read_csv(same_dir / "same_recording_summary.csv").to_string(index=False),
            "```",
        ]
    if (same_dir / "same_recording_vs_chance.csv").exists():
        lines += [
            "",
            "### Same-recording vs chance: p-value, effect size, 95% CI",
            "",
            "```text",
            pd.read_csv(same_dir / "same_recording_vs_chance.csv").to_string(index=False),
            "```",
        ]
    if (cfg.supple_dir / "synthetic" / "synthetic_summary.csv").exists():
        lines += [
            "",
            "```text",
            pd.read_csv(cfg.supple_dir / "synthetic" / "synthetic_summary.csv").to_string(index=False),
            "```",
        ]
    cfg.supple_dir.mkdir(parents=True, exist_ok=True)
    (cfg.supple_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_json(cfg.supple_dir / "run_manifest.json", manifest)
    return manifest
