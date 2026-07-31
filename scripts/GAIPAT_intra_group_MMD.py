#!/usr/bin/env python
"""
GAIPAT Intra-group MMD Analysis
================================
Computes per-subject INTRA-group MMD for the public GAIPAT dataset, mirroring
the methodology of ``ADF_intra_inter_group_MMD.py`` (FatigueGuard easy/hard).

Differences from the FatigueGuard script:
  - GAIPAT has no facial landmarks, so only ADF features are analysed
    (no raw-gaze counterpart).
  - Each GAIPAT JSONL file holds exactly 256 frames = ONE window, so each file
    yields a single ADF feature vector (mean/std of the drift channel).
  - ``release`` and ``grasp`` trials are pooled together and treated as one
    dataset; grouping is by subject only.
  - Only INTRA-group MMD is computed (no inter-group): each subject's features
    vs the SAME-state group baseline (leave-one-out across subjects).

States (GAIPAT relabelled):
  - focused    (filename label=1)  ≈ alert
  - distracted (filename label=0)  ≈ fatigue / sleepy

A good feature representation yields LOW intra-group MMD (invariant across
subjects in the same cognitive state).

Output:
  - Per-subject CSV with intra MMD (focused / distracted)
  - Summary CSV with mean +/- std across subjects

Usage:
  python scripts/GAIPAT_intra_group_MMD.py --data-root <gaipat_root>
  python scripts/GAIPAT_intra_group_MMD.py            # uses config gaipat.root
"""

from __future__ import annotations

import sys
import io
import argparse
from pathlib import Path
from collections import defaultdict

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------
_project_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_project_root))
sys.path.insert(0, str(_project_root / "src"))

from data.io import iter_jsonl
from data.gaipat_dataset import discover_gaipat_sequences, compute_gaipat_features


# ===================================================================
# Feature Extraction
# ===================================================================

def window_level_adf(
    seq_records: list[dict],
    window_size: int,
    local_mean_size: int = 16,
    per_sample_norm: bool = True,
) -> np.ndarray | None:
    """Return a single ADF feature vector for one GAIPAT trial.

    Each GAIPAT JSONL = ``window_size`` frames = one window. We take the first
    ``window_size`` valid records, compute the ADF 3-channel features (with the
    same per-sample Min-Max normalisation used in training), and summarise the
    drift channel (ch0) by its mean & std.

    Returns
    -------
    np.ndarray of shape (2,)  — [drift_mean, drift_std], or None if too short.
    """
    records = [r for r in seq_records if r.get("deviation_cm") is not None]
    if len(records) < window_size:
        return None
    adf = compute_gaipat_features(
        records[:window_size],
        local_mean_size=local_mean_size,
        per_sample_norm=per_sample_norm,
    )  # (W, 3)
    drift = adf[:, 0]
    return np.array([drift.mean(), drift.std()], dtype=np.float32)


def extract_features_by_subject(
    sequences,
    window_size: int,
    local_mean_size: int,
    per_sample_norm: bool,
) -> dict[str, dict[str, list[np.ndarray]]]:
    """Extract per-subject ADF feature vectors, grouped by state.

    Returns
    -------
    {state: {subject: [feat_vec, ...]}}
    where state is "focused" or "distracted".
    """
    feats: dict[str, dict[str, list[np.ndarray]]] = {
        "focused": defaultdict(list),
        "distracted": defaultdict(list),
    }
    for seq in sequences:
        records = list(iter_jsonl(seq.path))
        feat = window_level_adf(
            records, window_size, local_mean_size, per_sample_norm,
        )
        if feat is None:
            continue
        # seq.label_name is "focused" (label=1) or "distracted" (label=0)
        state = seq.label_name if seq.label_name in feats else "distracted"
        feats[state][seq.subject_id].append(feat)
    return feats


# ===================================================================
# MMD (RBF kernel, median heuristic) — identical to FatigueGuard script
# ===================================================================

def rbf_kernel(X: np.ndarray, Y: np.ndarray, sigma: float) -> np.ndarray:
    dists = np.sum((X[:, None, :] - Y[None, :, :]) ** 2, axis=-1)
    return np.exp(-dists / (2.0 * sigma ** 2))


def compute_mmd(P: np.ndarray, Q: np.ndarray) -> float:
    """Biased MMD estimate with RBF kernel (median heuristic bandwidth)."""
    P, Q = np.asarray(P, dtype=np.float64), np.asarray(Q, dtype=np.float64)
    if len(P) < 2 or len(Q) < 2:
        return 0.0
    from scipy.spatial.distance import pdist
    combined = np.concatenate([P, Q], axis=0)
    dists = pdist(combined)
    sigma = float(np.median(dists)) if len(dists) > 0 and np.median(dists) > 0 else 1.0

    K_pp = rbf_kernel(P, P, sigma)
    K_qq = rbf_kernel(Q, Q, sigma)
    K_pq = rbf_kernel(P, Q, sigma)

    m, n = len(P), len(Q)
    mmd2 = K_pp.sum() / (m * m) + K_qq.sum() / (n * n) - 2.0 * K_pq.sum() / (m * n)
    return float(np.sqrt(max(mmd2, 0.0)))


# ===================================================================
# Core Analysis: Intra-group MMD
# ===================================================================

def compute_intra_mmd(
    feat_by_subj: dict[str, np.ndarray],
    state_name: str,
) -> pd.DataFrame:
    """Compute per-subject intra-group MMD (leave-one-out within same state).

    Parameters
    ----------
    feat_by_subj : dict[subject -> ADF features (N, 2)] for current state
    state_name   : "focused" or "distracted"

    Returns
    -------
    DataFrame with columns: Subject, State, N_Windows, ADF_Intra_MMD
    """
    subjects = sorted(feat_by_subj.keys())
    rows = []
    for subj in subjects:
        subj_feat = feat_by_subj[subj]
        others = [feat_by_subj[s] for s in subjects if s != subj]
        if not others:
            continue
        others_feat = np.concatenate(others, axis=0)
        intra = compute_mmd(subj_feat, others_feat)
        rows.append({
            "Subject": subj,
            "State": state_name,
            "N_Windows": len(subj_feat),
            "ADF_Intra_MMD": intra,
        })
    return pd.DataFrame(rows)


# ===================================================================
# Main
# ===================================================================

def main():
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

    parser = argparse.ArgumentParser(
        description="GAIPAT Intra-group MMD Analysis")
    parser.add_argument("--data-root", type=str, default="/root/autodl-tmp/shenxy/Data/gaipat/GAIPAT_DATA_0726",
                        help="GAIPAT root dir (contains release/ and grasp/). "
                             "Default: gaipat.root from configs/default.yaml")
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--local-mean-size", type=int, default=16)
    parser.add_argument("--per-sample-norm", action="store_true", default=True,
                        help="Per-sample Min-Max normalisation (default: on)")
    parser.add_argument("--no-norm", dest="per_sample_norm", action="store_false")
    parser.add_argument("--output-dir", type=str, default="gaipat_intra_mmd_results")
    args = parser.parse_args()

    # ---- resolve data root ----
    data_root = args.data_root
    if data_root is None:
        import yaml
        cfg_path = _project_root / "configs" / "default.yaml"
        with open(cfg_path) as f:
            cfg = yaml.safe_load(f)
        data_root = cfg.get("gaipat", {}).get("root")
        if data_root is None:
            print("[ERROR] No --data-root given and gaipat.root missing in config.")
            sys.exit(1)
    data_root = Path(data_root)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---- discover sequences (release + grasp pooled) ----
    print("=" * 70)
    print("  GAIPAT Intra-group MMD Analysis")
    print("=" * 70)
    print(f"Data root: {data_root}")
    all_seqs = discover_gaipat_sequences(data_root)
    if not all_seqs:
        print("[ERROR] No valid GAIPAT sequences found.")
        sys.exit(1)

    subjects = sorted(set(s.subject_id for s in all_seqs))
    n_release = sum(1 for s in all_seqs if s.task_type == "release")
    n_grasp = sum(1 for s in all_seqs if s.task_type == "grasp")
    print(f"Subjects: {len(subjects)}")
    print(f"Total sequences: {len(all_seqs)}  (release={n_release}, grasp={n_grasp})")

    # ---- group sequences by state ----
    seqs_by_state: dict[str, list] = {"focused": [], "distracted": []}
    for s in all_seqs:
        state = s.label_name if s.label_name in seqs_by_state else "distracted"
        seqs_by_state[state].append(s)
    for state, seqs in seqs_by_state.items():
        n_subj = len(set(s.subject_id for s in seqs))
        print(f"  {state:>11s}: {len(seqs)} sequences, {n_subj} subjects")

    # ---- extract features per subject per state ----
    print("\n" + "=" * 70)
    print("  Extracting ADF features (per trial = one 256-frame window)...")
    print("=" * 70)

    feats_by_state = extract_features_by_subject(
        all_seqs, args.window_size, args.local_mean_size, args.per_sample_norm,
    )

    # stack each subject's list of feature vectors into an (N, 2) array
    stacked: dict[str, dict[str, np.ndarray]] = {}
    for state in ["focused", "distracted"]:
        per_subj = feats_by_state[state]
        stacked[state] = {
            subj: np.stack(vecs, axis=0)
            for subj, vecs in per_subj.items() if vecs
        }
        n_win = sum(arr.shape[0] for arr in stacked[state].values())
        print(f"  {state:>11s}: {len(stacked[state])} subjects, {n_win} windows")

    # ---- compute intra-group MMD ----
    print("\n" + "=" * 70)
    print("  Intra-group MMD (leave-one-out, same-state group baseline)")
    print("=" * 70)

    all_results = []
    for state in ["focused", "distracted"]:
        feat_by_subj = stacked[state]
        if len(feat_by_subj) < 2:
            print(f"\n  [skip] {state}: < 2 subjects, cannot do leave-one-out")
            continue

        print(f"\n{'#' * 70}")
        print(f"# State: {state.capitalize()}  (n_subjects={len(feat_by_subj)})")
        print(f"{'#' * 70}")

        df = compute_intra_mmd(feat_by_subj, state_name=state)
        all_results.append(df)

        for _, row in df.iterrows():
            print(f"    {row['Subject']:>10s}  N={row['N_Windows']:>4d}  "
                  f"ADF_intra={row['ADF_Intra_MMD']:.4f}")

    if not all_results:
        print("\n  No valid results. Check data availability.")
        return

    results_df = pd.concat(all_results, ignore_index=True)

    # ---- summary ----
    print(f"\n{'=' * 70}")
    print("  Summary Statistics")
    print(f"{'=' * 70}")

    summary_rows = []
    for state, grp in results_df.groupby("State"):
        row = {
            "State": state,
            "N_Subjects": len(grp),
            "ADF_Intra_Mean": grp["ADF_Intra_MMD"].mean(),
            "ADF_Intra_Std": grp["ADF_Intra_MMD"].std(),
        }
        summary_rows.append(row)
        print(f"\n  {state.capitalize()} (n={len(grp)} subjects):")
        print(f"    ADF — Intra: {row['ADF_Intra_Mean']:.4f} "
              f"+/- {row['ADF_Intra_Std']:.4f}")

    summary_df = pd.DataFrame(summary_rows)

    # ---- save CSVs ----
    results_df.to_csv(output_dir / "gaipat_intra_mmd_per_subject.csv",
                      index=False, float_format="%.6f")
    print(f"\n  [saved] gaipat_intra_mmd_per_subject.csv")

    summary_df.to_csv(output_dir / "gaipat_intra_mmd_summary.csv",
                      index=False, float_format="%.6f")
    print(f"  [saved] gaipat_intra_mmd_summary.csv")

    print("\nDone.")


if __name__ == "__main__":
    main()
