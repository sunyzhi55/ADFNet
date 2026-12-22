"""Aggregate state/identity results into compact main CSV tables and tests."""

from __future__ import annotations

import glob
import time
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd

from bench.config import BenchConfig
from bench.stats import (
    empty_pairwise_table,
    holm_adjust,
    one_sample_wilcoxon,
    pairwise_from_pivot,
    seed_averaged_fold_table,
    summarize_values,
)
from bench.training import (
    STATE_METRICS,
    fold_rows_only,
    with_summary_rows,
    write_json,
)

IDENTITY_PROTOCOL_GROUPS: tuple[str, ...] = (
    "pooled",
    "fixed_task_cross_state",
    "fixed_state_cross_task",
    "joint_shift",
)
IDENTITY_GROUPS_WITH_OVERALL: tuple[str, ...] = IDENTITY_PROTOCOL_GROUPS + ("overall",)


def _read_csv(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def _concat_local(root: Path, pattern: str) -> pd.DataFrame:
    paths = sorted(glob.glob(str(root / pattern)))
    frames = []
    for path in paths:
        frame = pd.read_csv(path)
        if not frame.empty:
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return fold_rows_only(pd.concat(frames, ignore_index=True))


def _filter_primary_state_rows(
    frame: pd.DataFrame,
    *,
    source: str,
    warnings: list[str],
) -> pd.DataFrame:
    """Reject legacy state tables whose ``auc`` was recording-level.

    New tables always have *both* ``auc`` and ``window_auc`` with identical
    values (window-level primary).  Older outputs (20261220) have a
    recording-level ``auc`` and a different ``window_auc``; mixing them into
    headline summaries would silently report the wrong metric.
    """
    if frame.empty:
        return frame
    required = {"auc", "window_auc", "recording_auc"}
    if not required.issubset(frame.columns):
        missing = sorted(required - set(frame.columns))
        warnings.append(
            f"{source}: legacy state rows missing {missing}; skipped "
            "(retrain with the current code)"
        )
        return frame.iloc[0:0].copy()
    auc = pd.to_numeric(frame["auc"], errors="coerce")
    window_auc = pd.to_numeric(frame["window_auc"], errors="coerce")
    matches = np.isclose(auc.to_numpy(dtype=float), window_auc.to_numpy(dtype=float),
                         rtol=1.0e-9, atol=1.0e-12, equal_nan=True)
    n_bad = int((~matches).sum())
    if n_bad:
        warnings.append(
            f"{source}: skipped {n_bad} legacy row(s) where auc != window_auc "
            "(old recording-level primary metric); retrain with current code"
        )
    out = frame.loc[matches].reset_index(drop=True).copy()
    if "train_task_mode" not in out.columns:
        # Older v2 tables are all-task models; their easy/hard files are
        # evaluation slices, not separately trained easy/hard models.
        out["train_task_mode"] = "all"
    else:
        out["train_task_mode"] = out["train_task_mode"].fillna("all").astype(str)
    return out


def _external_paths(cfg: BenchConfig, relative: str) -> list[tuple[Path, Path]]:
    found = []
    for directory in cfg.external_main_dirs:
        p = Path(directory) / relative
        if p.exists():
            found.append((p, directory))
    return found


def _read_external(
    cfg: BenchConfig,
    relative: str,
    *,
    source_name: str | None = None,
) -> pd.DataFrame:
    frames = []
    for path, directory in _external_paths(cfg, relative):
        frame = pd.read_csv(path)
        if frame.empty:
            continue
        # ``directory`` is ``<project>/outputs/main``; the project directory is
        # two levels up.
        source = source_name or directory.parent.parent.name
        frame = frame.assign(source_project=source)
        frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return fold_rows_only(pd.concat(frames, ignore_index=True))


def _combine_priority(
    local: pd.DataFrame,
    external: pd.DataFrame,
    *,
    key_cols: Sequence[str],
    own_name: str,
) -> pd.DataFrame:
    """Local rows win when the same key appears in the sibling project."""
    frames = []
    if not local.empty:
        frames.append(local.assign(source_project=local.get("source_project", own_name)))
    if not external.empty:
        if "source_project" not in external.columns:
            external = external.assign(source_project="external")
        frames.append(external)
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True, sort=False)
    if key_cols:
        combined = combined.drop_duplicates(subset=list(key_cols), keep="first")
    return combined.reset_index(drop=True)


def _state_summary(
    df: pd.DataFrame,
    group_cols: Sequence[str] = ("model", "family", "train_task_mode"),
) -> pd.DataFrame:
    rows: list[dict] = []
    cols = list(group_cols)
    for keys, group in df.groupby(cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict = dict(zip(cols, keys))
        row["n_seeds"] = int(group["seed"].nunique())
        row["n_folds"] = int(group["fold"].nunique())
        row["n_observations"] = int(len(group))
        row["seeds"] = ",".join(str(v) for v in sorted(group["seed"].unique()))
        for metric in STATE_METRICS:
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
            per_seed = group.assign(_m=values).groupby("seed")["_m"].mean()
            row[f"{metric}_seed_mean"] = float(per_seed.mean())
            row[f"{metric}_seed_std"] = (
                float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0
            )
            fold_values = group.assign(_m=values).groupby("fold")["_m"].mean()
            ci = summarize_values(fold_values.to_list())
            row[f"{metric}_ci_low"] = ci["ci_low"]
            row[f"{metric}_ci_high"] = ci["ci_high"]
        if "source_project" in group.columns:
            row["source_project"] = str(group["source_project"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _state_significance(
    df: pd.DataFrame,
    *,
    comparison: str,
    condition_col: str,
    metrics: Sequence[str] = ("auc", "f1"),
) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    if df.empty:
        return empty_pairwise_table()
    if comparison == "feature":
        for (model, task_mode), group in df.groupby(
            ["model", "train_task_mode"], sort=True
        ):
            for metric in metrics:
                if metric not in group.columns:
                    continue
                pivot = seed_averaged_fold_table(
                    group, condition_cols=[condition_col], metric=metric
                )
                if pivot.shape[1] < 2:
                    continue
                table = pairwise_from_pivot(
                    pivot,
                    comparison="feature",
                    metric=metric,
                    meta={
                        "model": str(model),
                        "family": "all_families",
                        "train_task_mode": str(task_mode),
                        "group": "all_families",
                    },
                )
                tables.append(table)
    elif comparison == "model":
        for task_mode, mode_group in df.groupby("train_task_mode", sort=True):
            for metric in metrics:
                if metric not in mode_group.columns:
                    continue
                pivot = seed_averaged_fold_table(
                    mode_group, condition_cols=[condition_col], metric=metric
                )
                if pivot.shape[1] < 2:
                    continue
                table = pairwise_from_pivot(
                    pivot,
                    comparison="model",
                    metric=metric,
                    meta={
                        "model": "all_models",
                        "family": str(mode_group["family"].iloc[0])
                        if "family" in mode_group
                        else "",
                        "train_task_mode": str(task_mode),
                        "group": "model_comparison",
                    },
                )
                tables.append(table)
    else:
        raise ValueError(f"unknown state comparison: {comparison}")
    if not tables:
        return empty_pairwise_table()
    out = pd.concat(tables, ignore_index=True, sort=False)
    # Re-order columns so identifiers come first.
    first = [
        c
        for c in (
            "comparison",
            "model",
            "family",
            "train_task_mode",
            "group",
            "metric",
            "a",
            "b",
            "mean_a",
            "mean_b",
            "median_diff",
            "diff",
            "n_pairs",
            "statistic",
            "p_raw",
            "p_holm",
            "alpha",
            "significant",
        )
        if c in out.columns
    ]
    rest = [c for c in out.columns if c not in first]
    return out[first + rest]


def _identity_summary(
    df: pd.DataFrame,
    group_cols: Sequence[str],
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    cols = list(group_cols)
    rows: list[dict] = []
    for keys, group in df.groupby(cols, dropna=False, sort=True):
        if not isinstance(keys, tuple):
            keys = (keys,)
        row: dict = dict(zip(cols, keys))
        row["n_observations"] = int(len(group))
        row["n_seeds"] = int(group["seed"].nunique()) if "seed" in group else 0
        row["n_folds"] = int(group["fold"].nunique()) if "fold" in group else 0
        row["chance"] = float(group["chance"].mean()) if "chance" in group else 1.0 / 19.0
        for metric in ("accuracy", "balanced_accuracy"):
            if metric not in group.columns:
                continue
            values = pd.to_numeric(group[metric], errors="coerce")
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_std"] = (
                float(values.std(ddof=1)) if values.notna().sum() > 1 else 0.0
            )
            if "seed" in group.columns:
                per_seed = group.assign(_m=values).groupby("seed")["_m"].mean()
                row[f"{metric}_seed_std"] = (
                    float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0
                )
            fold_values = group.assign(_m=values).groupby("fold")["_m"].mean()
            ci = summarize_values(fold_values.to_list())
            row[f"{metric}_ci_low"] = ci["ci_low"]
            row[f"{metric}_ci_high"] = ci["ci_high"]
        for c in ("n_train_recordings", "n_test_recordings", "n_classes"):
            if c in group.columns:
                row[c] = float(group[c].mean())
        if "source_project" in group.columns:
            row["source_project"] = str(group["source_project"].iloc[0])
        rows.append(row)
    return pd.DataFrame(rows)


def _identity_condition_values(
    df: pd.DataFrame,
    *,
    condition_col: str,
    group: str,
) -> pd.DataFrame:
    """Seed-averaged accuracy per fold for a condition (model/family), optional group."""
    frame = df
    if group != "overall":
        frame = frame[frame["protocol_group"] == group]
    if frame.empty:
        return frame
    # Average over directions within a fold first, then over seeds.
    per_seed_fold = (
        frame.groupby([condition_col, "seed", "fold"], dropna=False, as_index=False)["accuracy"]
        .mean()
    )
    per_fold = (
        per_seed_fold.groupby([condition_col, "fold"], dropna=False, as_index=False)["accuracy"]
        .mean()
    )
    return per_fold.pivot(index="fold", columns=condition_col, values="accuracy")


def _identity_model_significance(
    df: pd.DataFrame,
    *,
    ref_family: str,
    model_list: Sequence[str],
    metrics: Sequence[str] = ("accuracy",),
) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    data = df[df["model"].isin(model_list) & (df["family"] == ref_family)]
    for group in IDENTITY_GROUPS_WITH_OVERALL:
        pivot = _identity_condition_values(data, condition_col="model", group=group)
        if pivot.empty or pivot.shape[1] < 2:
            continue
        table = pairwise_from_pivot(
            pivot,
            comparison="identity_model",
            metric="accuracy",
            meta={
                "model": "all_models",
                "family": ref_family,
                "protocol_group": group,
                "group": "model_comparison",
            },
        )
        tables.append(table)
    if not tables:
        return empty_pairwise_table()
    return pd.concat(tables, ignore_index=True, sort=False)


def _identity_feature_significance(
    df: pd.DataFrame,
    *,
    model_list: Sequence[str],
) -> pd.DataFrame:
    tables: list[pd.DataFrame] = []
    for model in model_list:
        data = df[df["model"] == model]
        if data.empty:
            continue
        for group in IDENTITY_GROUPS_WITH_OVERALL:
            pivot = _identity_condition_values(data, condition_col="family", group=group)
            if pivot.empty or pivot.shape[1] < 2:
                continue
            table = pairwise_from_pivot(
                pivot,
                comparison="identity_feature",
                metric="accuracy",
                meta={
                    "model": model,
                    "family": "all_families",
                    "protocol_group": group,
                    "group": "feature_comparison",
                },
            )
            tables.append(table)
    if not tables:
        return empty_pairwise_table()
    return pd.concat(tables, ignore_index=True, sort=False)


def _identity_vs_chance(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    if df.empty:
        return pd.DataFrame()
    for (model, family, group), part in df.groupby(
        ["model", "family", "protocol_group"], sort=True
    ):
        per_seed_fold = (
            part.groupby(["seed", "fold"], as_index=False)["accuracy"].mean()
        )
        per_fold = per_seed_fold.groupby("fold")["accuracy"].mean()
        test = one_sample_wilcoxon(
            per_fold.to_numpy(),
            float(part["chance"].mean()),
            alternative="greater",
            bootstrap_ci=True,
        )
        acc_ci = summarize_values(per_fold.to_list())
        rows.append(
            {
                "model": model,
                "family": family,
                "protocol_group": group,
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
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for model, idx in out.groupby("model").groups.items():
        out.loc[idx, "p_holm"] = holm_adjust(out.loc[idx, "p_raw"].tolist())
    out["alpha"] = 0.05
    out["significant"] = out["p_holm"] < 0.05
    return out


def _state_vs_chance(df: pd.DataFrame) -> pd.DataFrame:
    """One-sided Wilcoxon test of per-fold seed-averaged state AUROC vs 0.5."""
    if df.empty:
        return pd.DataFrame()
    per_seed_fold = (
        df.groupby(
            ["model", "family", "train_task_mode", "seed", "fold"],
            as_index=False,
        )["auc"]
        .mean()
    )
    per_fold = (
        per_seed_fold.groupby(
            ["model", "family", "train_task_mode", "fold"], as_index=False
        )["auc"]
        .mean()
    )
    rows: list[dict] = []
    for (model, family, task_mode), part in per_fold.groupby(
        ["model", "family", "train_task_mode"], sort=True
    ):
        values = pd.to_numeric(part["auc"], errors="coerce").dropna().to_numpy()
        test = one_sample_wilcoxon(
            values, 0.5, alternative="greater", bootstrap_ci=True
        )
        ci = summarize_values(values.tolist())
        rows.append(
            {
                "model": model,
                "family": family,
                "train_task_mode": task_mode,
                "n_folds": int(len(values)),
                "mean_auc": test["mean"],
                "auc_ci_low": ci["ci_low"],
                "auc_ci_high": ci["ci_high"],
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
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (model, task_mode), idx in out.groupby(
        ["model", "train_task_mode"], sort=True
    ).groups.items():
        out.loc[idx, "p_holm"] = holm_adjust(out.loc[idx, "p_raw"].tolist())
    out["alpha"] = 0.05
    out["significant"] = out["p_holm"] < 0.05
    return out


def _identity_protocol_vs_chance(df: pd.DataFrame) -> pd.DataFrame:
    """Per-protocol identity accuracy vs 1/19 (Holm within model x family)."""
    if df.empty:
        return pd.DataFrame()
    per_seed_fold = (
        df.groupby(
            ["model", "family", "protocol", "protocol_group", "seed", "fold"],
            as_index=False,
        )["accuracy"]
        .mean()
    )
    per_fold = (
        per_seed_fold.groupby(
            ["model", "family", "protocol", "protocol_group", "fold"],
            as_index=False,
        )["accuracy"]
        .mean()
    )
    rows: list[dict] = []
    for (model, family, protocol, group), part in per_fold.groupby(
        ["model", "family", "protocol", "protocol_group"], sort=True
    ):
        values = pd.to_numeric(part["accuracy"], errors="coerce").dropna().to_numpy()
        test = one_sample_wilcoxon(
            values, float(1.0 / 19.0), alternative="greater", bootstrap_ci=True
        )
        ci = summarize_values(values.tolist())
        rows.append(
            {
                "model": model,
                "family": family,
                "protocol": protocol,
                "protocol_group": group,
                "n_folds": int(len(values)),
                "mean_accuracy": test["mean"],
                "mean_accuracy_ci_low": ci["ci_low"],
                "mean_accuracy_ci_high": ci["ci_high"],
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
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for (model, family), idx in out.groupby(["model", "family"], sort=True).groups.items():
        out.loc[idx, "p_holm"] = holm_adjust(out.loc[idx, "p_raw"].tolist())
    out["alpha"] = 0.05
    out["significant"] = out["p_holm"] < 0.05
    return out


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _external_dir_warnings(cfg: BenchConfig) -> list[str]:
    """Warn explicitly when a configured external ``outputs/main`` is missing."""
    messages: list[str] = []
    for directory in cfg.external_main_dirs:
        root = Path(directory)
        if not root.exists():
            messages.append(f"external main dir missing: {root}")
            continue
        if not (root / "state" / "loso_metrics_all.csv").exists():
            messages.append(f"external state table missing: {root / 'state' / 'loso_metrics_all.csv'}")
        if not (root / "identity" / "identity_metrics.csv").exists():
            messages.append(
                f"external identity table missing: {root / 'identity' / 'identity_metrics.csv'}"
            )
    return messages


def _md_table(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_（无数据）_"
    part = df.head(max_rows).copy()
    return "```text\n" + part.to_string(index=False) + "\n```\n"


def _md_selected(
    df: pd.DataFrame, columns: Sequence[str], max_rows: int = 60
) -> str:
    if df is None or df.empty:
        return "_（无数据）_\n"
    cols = [column for column in columns if column in df.columns]
    if not cols:
        return "_（无数据）_\n"
    part = df[cols].head(max_rows).copy()
    for column in part.select_dtypes(include=[np.number]).columns:
        part[column] = part[column].round(4)
    return "```text\n" + part.to_string(index=False) + "\n```\n"


def aggregate_main(cfg: BenchConfig, *, log=print) -> dict:
    """Build all main tables from per-job outputs; safe to re-run."""
    cfg.main_dir.mkdir(parents=True, exist_ok=True)
    state_dir = cfg.state_dir
    identity_dir = cfg.identity_dir
    own_name = cfg.project_root.name
    warnings: list[str] = []
    warnings.extend(_external_dir_warnings(cfg))

    # ── state ──────────────────────────────────────────────────────
    local_state_parts = [
        _concat_local(state_dir, f"loso/*/*/seed*/loso_metrics_{task}.csv")
        for task in ("all", "easy", "hard")
    ]
    local_state_all_rows = pd.concat(
        [part for part in local_state_parts if not part.empty], ignore_index=True
    ) if any(not part.empty for part in local_state_parts) else pd.DataFrame()
    if local_state_all_rows.empty:
        raise FileNotFoundError(
            f"no state results under {state_dir}; run `python -m bench.cli train-state` first"
        )
    local_state_all_rows = _filter_primary_state_rows(
        local_state_all_rows, source="local state", warnings=warnings
    )
    if local_state_all_rows.empty:
        raise ValueError(
            "local state tables are legacy/incompatible (auc != window_auc); "
            "retrain with the current code"
        )
    local_state_all_rows["source_project"] = own_name
    # New task-mode design: all/easy/hard are three independently trained
    # models, each evaluated only on its matching held-out task subset.
    # Older v2 rows lack train_task_mode (treated as all-task) and their
    # easy/hard files were evaluation slices; those rows are ignored here.
    eval_mode = local_state_all_rows["eval_task"].astype(str)
    train_mode = local_state_all_rows["train_task_mode"].astype(str)
    n_mismatch = int((eval_mode != train_mode).sum())
    if n_mismatch:
        warnings.append(
            f"local state: ignored {n_mismatch} row(s) whose eval_task != "
            "train_task_mode (old all-model evaluation slices)"
        )
    local_state_all_rows = local_state_all_rows[
        eval_mode == train_mode
    ].reset_index(drop=True)
    if local_state_all_rows.empty:
        raise ValueError("local state tables contain no all/easy/hard matching-mode rows")

    # Refresh per-seed tables (and their cache-tree copies) so both old schema
    # v2 runs and new runs have the trailing mean/std rows.  Pure post-processing.
    for (model_name, family, seed_value, task_mode), group in local_state_all_rows.groupby(
        ["model", "family", "seed", "train_task_mode"], sort=False
    ):
        part = group.sort_values("fold").reset_index(drop=True)
        if part.empty:
            continue
        summary = with_summary_rows(part)
        seed_name = f"seed{int(seed_value)}"
        mode_file = f"loso_metrics_{task_mode}.csv"
        main_seed_dir = (
            cfg.state_dir / "loso" / str(model_name) / str(family) / seed_name
        )
        main_task_dir = main_seed_dir if task_mode == "all" else main_seed_dir / str(task_mode)
        main_task_dir.mkdir(parents=True, exist_ok=True)
        _write_csv(summary, main_task_dir / mode_file)
        _write_csv(summary, main_seed_dir / mode_file)
        cache_seed_dir = (
            cfg.checkpoint_root / str(model_name) / str(family) / seed_name
        )
        if cache_seed_dir.exists():
            cache_task_dir = (
                cache_seed_dir if task_mode == "all" else cache_seed_dir / str(task_mode)
            )
            cache_task_dir.mkdir(parents=True, exist_ok=True)
            _write_csv(summary, cache_task_dir / mode_file)
            _write_csv(summary, cache_seed_dir / mode_file)

    for task_mode in ("all", "easy", "hard"):
        part = local_state_all_rows[
            local_state_all_rows["train_task_mode"] == task_mode
        ].copy()
        if part.empty:
            # Write a header-only table instead of leaving an old all-model
            # slice file that could be mistaken for an easy/hard-trained model.
            _write_csv(
                local_state_all_rows.iloc[0:0],
                state_dir / f"loso_metrics_{task_mode}.csv",
            )
        else:
            _write_csv(
                with_summary_rows(part),
                state_dir / f"loso_metrics_{task_mode}.csv",
            )
    local_state = local_state_all_rows.copy()
    local_summary = _state_summary(local_state)
    _write_csv(local_summary, state_dir / "state_summary.csv")

    ext_parts = [
        _read_external(cfg, f"state/loso_metrics_{task}.csv")
        for task in ("all", "easy", "hard")
    ]
    ext_state = (
        pd.concat([part for part in ext_parts if not part.empty], ignore_index=True)
        if any(not part.empty for part in ext_parts)
        else pd.DataFrame()
    )
    ext_state = _filter_primary_state_rows(
        ext_state, source="external state", warnings=warnings
    )
    if not ext_state.empty:
        ext_state = ext_state[
            ext_state["eval_task"].astype(str)
            == ext_state["train_task_mode"].astype(str)
        ].reset_index(drop=True)
    combined_state = _combine_priority(
        local_state,
        ext_state,
        key_cols=("model", "family", "seed", "fold", "eval_task", "train_task_mode"),
        own_name=own_name,
    )
    feature_comparison = _state_summary(combined_state)
    _write_csv(feature_comparison, state_dir / "feature_comparison.csv")

    ref_state = combined_state[
        (combined_state["family"] == cfg.ref_family)
        & (combined_state["model"].isin(cfg.model_comparison_models))
    ].copy()
    model_comparison = _state_summary(ref_state)
    _write_csv(model_comparison, state_dir / "model_comparison.csv")

    feat_sig = _state_significance(
        combined_state, comparison="feature", condition_col="family"
    )
    _write_csv(feat_sig, state_dir / "feature_comparison_significance.csv")
    model_sig = _state_significance(
        ref_state, comparison="model", condition_col="model"
    )
    _write_csv(model_sig, state_dir / "model_comparison_significance.csv")
    state_vs_chance = _state_vs_chance(local_state)
    _write_csv(state_vs_chance, state_dir / "state_vs_chance.csv")

    missing_models = sorted(
        set(cfg.model_comparison_models) - set(ref_state["model"].unique())
    )
    if missing_models:
        warnings.append(
            "model comparison missing external/local models: " + ", ".join(missing_models)
        )

    # ── identity ───────────────────────────────────────────────────
    protocols = groups = vs_chance = protocol_vs_chance = pd.DataFrame()
    feature_identity = model_identity = pd.DataFrame()
    id_model_sig = id_feat_sig = pd.DataFrame()
    local_identity = _concat_local(identity_dir, "loso/*/*/seed*/identity_metrics.csv")
    if local_identity.empty:
        warnings.append("no identity probe results found; identity tables skipped")
        identity_outputs: dict[str, str] = {}
    else:
        local_identity["source_project"] = own_name
        _write_csv(local_identity, identity_dir / "identity_metrics.csv")
        protocols = _identity_summary(
            local_identity,
            ["model", "family", "protocol", "protocol_group", "axis"],
        )
        _write_csv(protocols, identity_dir / "identity_protocols.csv")
        groups = _identity_summary(local_identity, ["model", "family", "protocol_group"])
        _write_csv(groups, identity_dir / "identity_groups.csv")
        vs_chance = _identity_vs_chance(local_identity)
        _write_csv(vs_chance, identity_dir / "identity_vs_chance.csv")
        protocol_vs_chance = _identity_protocol_vs_chance(local_identity)
        _write_csv(protocol_vs_chance, identity_dir / "identity_protocol_vs_chance.csv")

        ext_identity = _read_external(cfg, "identity/identity_metrics.csv")
        combined_identity = _combine_priority(
            local_identity,
            ext_identity,
            key_cols=("model", "family", "seed", "fold", "protocol"),
            own_name=own_name,
        )
        feature_identity = _identity_summary(
            combined_identity, ["model", "family", "protocol_group"]
        )
        _write_csv(feature_identity, identity_dir / "identity_feature_comparison.csv")
        model_identity = _identity_summary(
            combined_identity[
                (combined_identity["family"] == cfg.ref_family)
                & (combined_identity["model"].isin(cfg.identity_model_comparison_models))
            ],
            ["model", "protocol_group"],
        )
        # overall (mean over all 16 protocols) row per model
        overall_part = combined_identity[
            (combined_identity["family"] == cfg.ref_family)
            & (combined_identity["model"].isin(cfg.identity_model_comparison_models))
        ]
        if not overall_part.empty:
            overall = _identity_summary(overall_part, ["model"])
            overall["protocol_group"] = "overall"
            model_identity = pd.concat([model_identity, overall], ignore_index=True, sort=False)
        _write_csv(model_identity, identity_dir / "identity_model_comparison.csv")
        id_model_sig = _identity_model_significance(
            combined_identity,
            ref_family=cfg.ref_family,
            model_list=cfg.identity_model_comparison_models,
        )
        _write_csv(id_model_sig, identity_dir / "identity_model_comparison_significance.csv")
        id_feat_sig = _identity_feature_significance(
            combined_identity,
            model_list=sorted(combined_identity["model"].unique()),
        )
        _write_csv(id_feat_sig, identity_dir / "identity_feature_comparison_significance.csv")
        identity_outputs = {
            "identity_metrics": str(identity_dir / "identity_metrics.csv"),
            "identity_protocols": str(identity_dir / "identity_protocols.csv"),
            "identity_groups": str(identity_dir / "identity_groups.csv"),
            "identity_vs_chance": str(identity_dir / "identity_vs_chance.csv"),
            "identity_protocol_vs_chance": str(
                identity_dir / "identity_protocol_vs_chance.csv"
            ),
            "identity_model_comparison": str(identity_dir / "identity_model_comparison.csv"),
            "identity_feature_comparison": str(identity_dir / "identity_feature_comparison.csv"),
        }

    manifest = {
        "project": cfg.project,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "ref_family": cfg.ref_family,
        "local_state_rows": int(len(local_state)),
        "external_state_rows": int(len(ext_state)),
        "warnings": warnings,
        "state_outputs": {
            name: str(state_dir / name)
            for name in (
                "loso_metrics_all.csv",
                "loso_metrics_easy.csv",
                "loso_metrics_hard.csv",
                "state_summary.csv",
                "feature_comparison.csv",
                "feature_comparison_significance.csv",
                "model_comparison.csv",
                "model_comparison_significance.csv",
                "state_vs_chance.csv",
            )
        },
        "identity_outputs": identity_outputs,
    }
    write_json(cfg.main_dir / "run_manifest.json", manifest)

    # Full statistical report in Markdown (CSV tables remain the source of truth).
    state_summary_cols = [
        "model", "family", "train_task_mode", "n_seeds", "n_folds",
        "auc_mean", "auc_std", "auc_ci_low", "auc_ci_high",
        "f1_mean", "f1_std", "f1_ci_low", "f1_ci_high",
        "acc_mean", "acc_std", "acc_ci_low", "acc_ci_high",
        "recording_auc_mean",
    ]
    state_sig_cols = [
        "train_task_mode", "metric", "a", "b", "n_pairs",
        "mean_a", "mean_b", "diff", "diff_ci_low", "diff_ci_high",
        "effect_size", "effect_size_ci_low", "effect_size_ci_high",
        "p_raw", "p_holm", "significant",
    ]
    state_feature_sig_cols = ["model", "family"] + state_sig_cols
    state_vs_cols = [
        "model", "family", "train_task_mode", "n_folds",
        "mean_auc", "auc_ci_low", "auc_ci_high", "chance",
        "diff", "diff_ci_low", "diff_ci_high",
        "effect_size", "effect_size_ci_low", "effect_size_ci_high",
        "p_raw", "p_holm", "significant",
    ]
    identity_group_cols = [
        "model", "family", "protocol_group", "n_seeds", "n_folds",
        "accuracy_mean", "accuracy_std", "accuracy_ci_low", "accuracy_ci_high",
        "balanced_accuracy_mean", "chance",
    ]
    identity_vs_cols = [
        "model", "family", "protocol_group", "n_folds",
        "mean_accuracy", "mean_accuracy_ci_low", "mean_accuracy_ci_high",
        "chance", "diff", "diff_ci_low", "diff_ci_high",
        "effect_size", "effect_size_ci_low", "effect_size_ci_high",
        "p_raw", "p_holm", "significant",
    ]
    identity_protocol_vs_cols = [
        "model", "family", "protocol", "protocol_group", "n_folds",
        "mean_accuracy", "mean_accuracy_ci_low", "mean_accuracy_ci_high",
        "chance", "diff", "diff_ci_low", "diff_ci_high",
        "effect_size", "effect_size_ci_low", "effect_size_ci_high",
        "p_raw", "p_holm", "significant",
    ]
    identity_model_cols = [
        "model", "protocol_group", "n_seeds", "n_folds",
        "accuracy_mean", "accuracy_std", "accuracy_ci_low", "accuracy_ci_high",
        "balanced_accuracy_mean", "chance",
    ]
    identity_sig_cols = [
        "protocol_group", "metric", "a", "b", "n_pairs",
        "mean_a", "mean_b", "diff", "diff_ci_low", "diff_ci_high",
        "effect_size", "effect_size_ci_low", "effect_size_ci_high",
        "p_raw", "p_holm", "significant",
    ]
    identity_feature_sig_cols = ["model"] + identity_sig_cols
    identity_feature_cols = [
        "model", "family", "protocol_group", "n_seeds", "n_folds",
        "accuracy_mean", "accuracy_std", "accuracy_ci_low", "accuracy_ci_high",
        "chance",
    ]
    lines = [
        f"# {own_name} main experiment summary",
        "",
        f"Generated: {manifest['generated_at']}",
        "",
        f"Reference feature family for model comparison: `{cfg.ref_family}`.  ",
        "State models are trained independently for `train_task_mode` = all / easy / hard. "
        "Each mode is evaluated on the matching held-out recordings: all = 4 recordings, "
        "easy = 2 easy recordings, hard = 2 hard recordings. "
        "Identity probes are computed only from the all-task encoder.",
        "",
        "Primary state metric: window-level AUROC (same definition as the original ADFNet "
        "loso_metrics_all.csv); recording_* columns are auxiliary recording-level metrics. "
        "Mean±std are over folds/seeds; 95% CI is a normal-theory CI over fold-level "
        "seed-averaged values. Effect size in pairwise tests is the matched-pairs "
        "rank-biserial correlation; its 95% CI is a percentile bootstrap (1000 resamples). "
        "p-values: two-sided paired Wilcoxon signed-rank, Holm within each comparison family; "
        "vs-chance tests are one-sided (greater).",
        "",
        "## State: model comparison (reference feature family, all task modes)",
        _md_selected(model_comparison, state_summary_cols, max_rows=40),
        "## State: model comparisons — p-value, effect size, 95% CI",
        _md_selected(model_sig, state_sig_cols, max_rows=60),
        "## State: each model × family × task mode vs chance AUROC 0.5",
        _md_selected(state_vs_chance, state_vs_cols, max_rows=60),
        "## State: feature-family comparison",
        _md_selected(feature_comparison, state_summary_cols, max_rows=80),
        "## State: feature-family pairwise tests (top rows by p-value)",
        _md_selected(
            feat_sig.sort_values("p_raw") if not feat_sig.empty else feat_sig,
            state_feature_sig_cols,
            max_rows=80,
        ),
        "## Identity: 4 protocol-group summary",
        _md_selected(groups, identity_group_cols, max_rows=60),
        "## Identity: group accuracy vs chance 1/19 — p-value, effect size, 95% CI",
        _md_selected(vs_chance, identity_vs_cols, max_rows=60),
        "## Identity: per-protocol accuracy vs chance (first 80 rows; full CSV has all 16 protocols)",
        _md_selected(protocol_vs_chance, identity_protocol_vs_cols, max_rows=80),
        "## Identity: model comparison (reference feature family, all protocols)",
        _md_selected(model_identity, identity_model_cols, max_rows=60),
        "## Identity: model pairwise tests (p-value, effect size, 95% CI)",
        _md_selected(id_model_sig, identity_sig_cols, max_rows=80),
        "## Identity: feature-family comparison",
        _md_selected(feature_identity, identity_feature_cols, max_rows=80),
        "## Identity: feature-family pairwise tests (top rows by p-value)",
        _md_selected(
            id_feat_sig.sort_values("p_raw") if not id_feat_sig.empty else id_feat_sig,
            identity_feature_sig_cols,
            max_rows=80,
        ),
        "## Notes",
        "- `loso_metrics_{all,easy,hard}.csv` now correspond to three independently trained "
        "state models (train_task_mode), each evaluated on the matching held-out task subset; "
        "they are not evaluation slices of one model.",
        "- Full tables: `state/state_summary.csv`, `state/state_vs_chance.csv`, "
        "`state/state/**/loso_metrics_*.csv`, `state/*_significance.csv`, "
        "`identity/identity_groups.csv`, `identity/identity_vs_chance.csv`, "
        "`identity/identity_protocol_vs_chance.csv`, `identity/*_significance.csv`.",
        "- `logreg` / `svm` are traditional state baselines only (no identity probe).",
        "- `adfnet_t` is the ADFNet temporal backbone used for feature-family contrast.",
        "- `outputs/Supple/` holds same-recording and synthetic supplementary experiments.",
    ]
    if warnings:
        lines += ["", "Warnings:"] + [f"- {w}" for w in warnings]
    (cfg.main_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(
        f"[aggregate] state rows={len(local_state)}, models in comparison={len(model_comparison)}, "
        f"warnings={len(warnings)}; outputs -> {cfg.main_dir}"
    )
    return manifest


def aggregate_supple(cfg: BenchConfig, *, log=print) -> dict:
    """Aggregate supplementary outputs under ``outputs/Supple``."""
    from bench.supple import aggregate_supple_outputs

    manifest = aggregate_supple_outputs(cfg)
    log(f"[aggregate-supple] outputs -> {cfg.supple_dir}")
    return manifest
