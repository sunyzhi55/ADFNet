# ADFNet: Task-Completion-Driven Cross-Subject Fatigue Detection

ADFNet is a gaze-based framework for cross-subject fatigue detection. It models the fatigue/alert state as the coupling quality between gaze dynamics and the task-target trajectory, and improves cross-subject generalization through two design pillars:

- **Gamma distribution alignment** — an alert reference distribution fitted only from the current training fold, used to quantify how far each window deviates from an alert gaze pattern.
- **Mamba-MLA temporal encoding** — a selective state-space model that encodes the ADF sequence with linear-complexity long-range modeling.


---

## Table of Contents

- [Overview](#overview)
- [Model Architecture](#model-architecture)
- [Core Components](#core-components)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Datasets](#datasets)
- [Configuration](#configuration)
- [Outputs](#outputs)
- [Identity Probe](#identity-probe)
- [Project Structure](#project-structure)
- [Testing](#testing)
- [Citation](#citation)

---

## Overview

Given a stream of per-frame gaze records, ADFNet produces a binary fatigue prediction (alert vs. sleepy) for each sliding window. The pipeline runs in three stages:

1. **ADF extraction** — raw gaze records are converted into a 3-channel Attention Deviation Flow (ADF) sequence: spatial drift, first-order difference, and local sliding mean.
2. **Dual-branch encoding** — a Mamba-MLA temporal branch encodes the ADF sequence, while a distribution-alignment branch encodes how far the window's drift distribution deviates from a fitted alert Gamma reference. The two embeddings are concatenated into a fused representation.
3. **Prediction** — a vigilance head outputs the fatigue logit from the fused representation.

The model is trained end-to-end with subject-isolated cross-validation (LOSO or GroupKFold).

---

## Model Architecture

```mermaid
flowchart LR
    A["ADF sequence<br/>[B, T, 3]"] --> M["Mamba-MLA<br/>temporal encoder"]
    M --> T["temp_feature<br/>[B, mamba_dim]"]
    D["distribution stats<br/>[B, 2]"] --> B["distribution branch"]
    B --> F["dist_feature<br/>[B, dist_out_dim]"]
    T --> C["concatenate"]
    F --> C
    C --> H["vigilance head"]
    H --> O["fatigue logit<br/>[B, 1]"]
```

After dual-branch fusion, the main task head outputs the fatigue prediction. The model is trained with a binary cross-entropy objective on the vigilance logit.

---

## Core Components

- **ADF three-channel features** — spatial drift (gaze–target distance), first-order difference (change rate), and local sliding mean (trend smoothing).
- **Alert Gamma reference distribution** — a Gamma distribution fitted only on the alert samples of the current training fold (no test-subject leakage). It yields two distribution-shift features: mean log-likelihood and Wasserstein-1 distance. In self-calibration mode (`enable_group_prior: false`) each subject instead gets an individual reference fitted from the first frames of their own alert video (see [Calibration & Data-Requirement Experiments](#calibration--data-requirement-experiments)).
- **Mamba-MLA temporal encoder** — a selective state-space model (`mamba-ssm`) with residual connections, LayerNorm, and mean pooling over the time axis.
- **Task-mode filtering** — supports `easy`, `hard`, and `all` task-difficulty modes for training and evaluation.
- **Subject-isolated cross-validation** — LOSO (leave-one-subject-out) and GroupKFold, both physically partitioned by subject.

---

## Installation

ADFNet requires a CUDA-capable Linux environment for the `mamba-ssm` dependency.

```bash
pip install -r requirements.txt
pip install mamba-ssm
```

### Requirements

- Python >= 3.10
- PyTorch >= 2.0
- `mamba-ssm` (CUDA, Linux)
- scipy, scikit-learn, pandas, numpy, pyyaml, tqdm, matplotlib

---

## Quick Start

All entry points support `--task-mode` (`easy` / `hard` / `all`): `train.py`, `run_loso.py`, `run_group_kfold.py`, and `evaluate.py`.

### Train

Leave-One-Subject-Out (LOSO) cross-validation:

```bash
nohup python scripts/run_loso.py --config configs/default.yaml --task-mode easy > result_20261212_easy.out &

CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_loso.py --config configs/default.yaml --task-mode hard > result_20261212_hard.out &

python scripts/run_loso.py --config configs/default.yaml --task-mode hard
```

GroupKFold cross-validation:

```bash
nohup python scripts/run_group_kfold.py --config configs/default.yaml --n-splits 5 --task-mode easy > result_20261212_easy_5fold.out &

CUDA_VISIBLE_DEVICES=1 nohup python scripts/run_group_kfold.py --config configs/default.yaml --n-splits 5 --task-mode hard > result_20261212_hard_5fold.out &
```

Debug a single fold:

```bash
python scripts/run_loso.py --config configs/default.yaml --task-mode all --max-folds 1
```

### Evaluate

Single checkpoint:

```bash
python scripts/evaluate.py \
  --config configs/default.yaml \
  --checkpoint outputs/loso_01_easy/best.pt \
  --data-root /path/to/test_jsonl \
  --task-mode easy
```

Batch evaluation on a held-out test set (recommended):

```bash
python scripts/evaluate.py \
  --config configs/default.yaml \
  --run-dir outputs/<timestamp>_ADFNet_Exp_loso/ \
  --task-mode hard
```

---

## Datasets

ADFNet supports two gaze datasets: **FatigueGuard** (in-house) and **GAIPAT** (public). Both can be used for in-domain experiments and for cross-dataset generalization.

### FatigueGuard

Each trial is a JSONL of per-frame records. Two task formats are supported.

**Easy task** (single target):

```json
{
  "timestamp": 4.16,
  "frame_idx": 100,
  "gaze_screen_tf_calibrate_xy_px": [1268.4, 713.2],
  "gaze_screen_xy_px": [1345, 702],
  "target_xy_px": [1280, 720],
  "deviation_px_before_calibrate": 65.35,
  "deviation_px_after_calibrate": 13.19,
  "confidence": 0.998
}
```

**Hard task** (multiple targets):

```json
{
  "timestamp": 4.16,
  "frame_idx": 100,
  "gaze_screen_tf_calibrate_xy_px": [1268.4, 713.2],
  "target_centers_xy_px": [[1280, 720], [960, 540]],
  "deviation_px_before_calibrate": 67.12,
  "deviation_px_after_calibrate": 13.70,
  "confidence": 0.998
}
```

### GAIPAT

GAIPAT is a public gaze-interaction dataset with `release` and `grasp` tasks. Each trial is a JSONL of 256 frames, with `deviation_cm` (centimeters) as the core feature.

```
<gaipat_root>/
├── release/
│   └── {subject_id}_{task}_{step}_{event}_{block_id}_{label}.jsonl
└── grasp/
    └── ...
```

Label mapping: `0` (distracted) → sleepy, `1` (focused) → alert; labels `2, 3` are discarded.

### Per-sample normalization

Because FatigueGuard (pixels) and GAIPAT (centimeters) use different units, all experiments enable **per-sample min–max normalization** on the raw drift:

```
drift_normalized = (drift - min) / (max - min + eps)  →  [0, 1]
```

Controlled in `configs/default.yaml`:

```yaml
data:
  per_sample_norm: true   # FatigueGuard
gaipat:
  per_sample_norm: true   # GAIPAT
```

### Cross-dataset experiments

Use `--eval-mode` to select the train/test dataset combination:

| `eval_mode` | Train | Test | Description |
|-------------|-------|------|-------------|
| `fatigue` | FatigueGuard | FatigueGuard | In-domain (default) |
| `fatigue_to_gaipat` | FatigueGuard | GAIPAT | Cross-dataset generalization |
| `gaipat` | GAIPAT | GAIPAT | GAIPAT in-domain |
| `gaipat_to_fatigue` | GAIPAT | FatigueGuard | Reverse cross-dataset |

```bash
# FatigueGuard → GAIPAT (train, then auto-evaluate on GAIPAT)
python scripts/run_loso.py --eval-mode fatigue_to_gaipat --task-mode easy \
  --gaipat-dir /path/to/GAIPATData

# GAIPAT → FatigueGuard (evaluate only, loading an existing checkpoint)
python scripts/run_loso.py --eval-mode gaipat_to_fatigue \
  --gaipat-dir /path/to/GAIPATData \
  --checkpoint-dir outputs/<gaipat_run_dir>
```

---

## Configuration

All defaults live in [`configs/default.yaml`](configs/default.yaml). The most important sections:

```yaml
data:
  window_size: 256        # frames per sliding window
  stride: 64              # step between consecutive windows
  local_mean_size: 16     # sliding-window length for the trend channel
  per_sample_norm: true   # min–max normalize drift to [0,1] per sample

distribution:
  feature_window: 256
  reference_samples: 512        # samples drawn from the fitted Gamma reference
  eps: 1.0e-6

model:
  input_dim: 3
  mamba_dim: 128
  mamba_layers: 2
  dist_out_dim: 64
  dist_hidden_dim: 32
  fusion_dim: 192              # temporal (128) + distribution (64)
  dropout: 0.2

training:
  epochs: 1000
  batch_size: 128
  optimizer_name: "AdamW"
  lr: 1.0e-3
  weight_decay: 5.0e-4
  lr_policy: "onecycle"        # peak 5e-3, 25% warm-up, cosine annealing
  threshold: 0.5               # F1 decision threshold
  grad_clip_norm: 5.0
```

### Data splitting

Validation and test subjects are separated in the `split` section:

```yaml
split:
  test_subjects: []        # hold-out test subjects, e.g. ["19", "20"]; [] = none
  explicit_folds: [["01","05","14","19"], ...]  # optional explicit fold partition; null = auto
```

- `test_subjects` are held out entirely from every fold's train/val split and evaluated at the end via `evaluate.py --run-dir`.
- `explicit_folds` lets you pin the per-fold validation subjects for full reproducibility across experiments; set to `null` to let LOSO/GroupKFold generate folds automatically.

### Best-epoch selection

The best epoch is selected by `training.result_selection` (default: `val_f1`, max) across all epochs and written to `final_metrics.csv` — the reported metrics and `best.pt` always correspond to the same epoch.

```yaml
training:
  result_selection:
    monitor: "val_f1"
    mode: "max"
    min_delta: 0.0
```

---

## Outputs

Per fold:

```
outputs/<fold>_<task_mode>/
├── history.csv          # per-epoch training log
├── final_metrics.csv    # metrics at the best epoch
└── best.pt              # checkpoint at the best epoch
```

Aggregated summaries (with trailing `mean`/`std` rows):

```
loso_metrics_<task_mode>.csv
group_kfold_metrics_<task_mode>.csv
```

**Metric fields** — base: `auc`, `acc`, `f1`, `precision`, `recall`; confusion matrix: `cm_tn`, `cm_fp`, `cm_fn`, `cm_tp`. Per-epoch history records each metric with `train_`/`val_` prefixes plus `train_loss` and `val_loss`. `final_metrics.csv` additionally stores `best_epoch`, `selection_monitor`, `selection_mode`, and `selection_value`.

Every run also writes a `hparams.json` capturing the full configuration, seed, git commit, and fold partition for reproducibility.

---

## Identity Probe

`scripts/identity_probe.py` measures how much **subject identity** remains in the
state-recognition representation, and whether that identity information transfers
across recording conditions.

Protocol:

1. Train the state model with the standard LOSO pipeline (`task_mode=all`), then
   **freeze every encoder parameter**.
2. For each recording, average its window-level `fusion_feature` vectors into one
   recording-level feature vector.
3. Use only the 19 training-side subjects of the current LOSO fold; the 20th
   held-out subject is excluded from both probe training and testing. This yields
   76 recordings and a 19-class identity task.
4. Four cross-condition splits, each with 38 training and 38 test recordings:
   `alert -> sleepy`, `sleepy -> alert`, `easy -> hard`, `hard -> easy`.
5. Fit `StandardScaler` on probe-training recordings only, then a class-balanced,
   L2-regularized logistic regression (`C=1`, `max_iter=3000`).
6. Report recording-level identity accuracy, averaged over the four protocols and
   the 20 outer folds within each seed, then averaged over seeds 42–46. Chance is
   `1/19 = 5.26%`.

```bash
# Full pipeline: train missing state models, then run the probe for seeds 42-46
python scripts/identity_probe.py \
  --config configs/default.yaml \
  --seeds 42 43 44 45 46 \
  --output-dir outputs/identity_probe

# Reuse already-trained per-seed LOSO runs (each containing loso_XX_all/best.pt).
# Glob wildcards are allowed; the most recent match is used.
python scripts/identity_probe.py \
  --config configs/default.yaml \
  --seeds 42 43 44 45 46 \
  --run-dir-template "outputs/loso_all_seed{seed}_*" \
  --output-dir outputs/identity_probe

# Optional: produce one all-task LOSO run per seed with run_loso.py, then reuse it
python scripts/run_loso.py --task-mode all --seed 42 --output-dir outputs/loso_all_seed42

# If you only have task-specific main runs (loso_XX_easy / loso_XX_hard), reuse one
# of them with all four recordings. This is a secondary analysis: the state model
# has not seen the other task.
python scripts/identity_probe.py \
  --config configs/default.yaml \
  --seeds 42 \
  --run-dir-template "/path/to/outputs_..._easy" \
  --checkpoint-task-mode easy \
  --output-dir outputs/identity_probe_easy

# Debug: one outer fold, one training epoch
python scripts/identity_probe.py --seeds 42 --max-folds 1 --epochs 1
```

Outputs: `identity_probe_fold_metrics.csv` (seed × fold × protocol),
`identity_probe_seed_summary.csv`, `identity_probe_protocol_summary.csv`, and
`identity_probe_summary.json` (overall mean/std and protocol-level breakdown).

Interpretation: accuracy clearly above `5.26%` means the state representation
retains identity information that transfers across recording conditions; accuracy
near chance means the representation is largely subject-invariant.

---

## Project Structure

```
ADFNet/
├── configs/
│   └── default.yaml              # single configuration file
├── scripts/
│   ├── train.py                  # single-fold debugging
│   ├── run_loso.py               # LOSO cross-validation
│   ├── run_group_kfold.py        # GroupKFold cross-validation
│   ├── run_ablation.py           # ablation launcher (selfcal_* / group_n* presets)
│   ├── identity_probe.py         # recording-level identity probe on frozen features
│   ├── baseline_logreg.py        # logistic-regression baseline on deviation statistics
│   └── evaluate.py               # checkpoint evaluation (single / batch)
├── src/
│   ├── data/
│   │   ├── dataset.py            # ADFWindowDataset, WindowSample
│   │   ├── gaipat_dataset.py     # GaipatWindowDataset
│   │   ├── features.py           # compute_adf_features, sliding_mean
│   │   ├── io.py                 # SequenceInfo, discover_sequences
│   │   └── split.py              # SubjectFold, loso_folds, group_kfold_folds
│   ├── models/
│   │   ├── adfnet.py             # ADFNet main model
│   │   ├── distribution.py       # ReferenceDistribution, DistributionBranch
│   │   ├── heads.py              # VigilanceHead
│   │   └── mamba_encoder.py      # Mamba temporal encoder
│   ├── training/
│   │   ├── losses.py             # ADFNetLoss
│   │   ├── metrics.py            # binary_metrics
│   │   ├── probe.py              # recording-level identity probe utilities
│   │   ├── seed.py               # set_seed
│   │   └── trainer.py            # train_fold, evaluate_checkpoint
│   └── utils/
│       ├── basic.py              # get_optimizer, get_scheduler
│       ├── config.py             # load_config, save_hparams
│       └── logging.py            # setup_logger
├── tests/
│   ├── test_dataset.py
│   ├── test_features.py
│   ├── test_identity_probe.py
│   ├── test_metrics.py
│   └── test_model_forward.py
└── requirements.txt
```

---

## Testing

```bash
pytest                            # run all tests
pytest tests/test_model_forward.py -v
```

Tests that require `mamba-ssm` are auto-skipped (`@pytest.mark.skipif`) on machines without CUDA; run them on a Linux CUDA server for full coverage.

---

## Performance Notes

- Distribution statistics are precomputed and cached at the start of each fold, avoiding recomputation per batch.
- For large-scale runs, tune `training.batch_size`, `num_workers`, `pin_memory`, and `persistent_workers`.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{adfnet,
  title     = {ADFNet: Task-Completion-Driven Cross-Subject Fatigue Detection},
  author    = {Anonymous},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

---

## License

This project is released under the MIT License.
