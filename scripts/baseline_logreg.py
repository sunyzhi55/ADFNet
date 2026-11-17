"""
简单基线：Logistic Regression on gaze-deviation statistics
==========================================================

回应审稿意见 "Missing simple baselines"：用窗口级注视偏差 (drift) 的简单统计量
训练逻辑回归，与 ADFNet 在**完全相同的协议**下对比：

    - 相同窗口切分 (window_size / stride / per_sample_norm，来自 configs/default.yaml)
    - 相同折划分 (LOSO 20 折；KFold 用 split.explicit_folds，与主方法逐折可配对)
    - 相同指标 (auc / acc / f1 / precision / recall + 混淆矩阵, training.metrics.binary_metrics)
    - 相同决策阈值 (training.threshold)

特征（每个 256 帧窗口，drift = ADF 通道 0，即注视-目标偏差）:
    mean_var (默认, 审稿人点名的 mean + variance):
        [mean(drift), var(drift)]
    rich (可选, 证明不是特征太弱):
        [mean, var, median, IQR, skewness, mean|一阶差分|]

调参协议（全部写入 protocol.json 供 rebuttal 引用）:
    - sklearn LogisticRegression, L2, solver=lbfgs, max_iter=2000, class_weight="balanced"
    - C ∈ {0.01, 0.1, 1, 10}，在**训练折内部**用 GroupKFold（按训练被试分组，≤4 折）
      以平均 AUC 为准则选取；每折最终模型用全部训练窗口重新拟合
    - 特征标准化 (z-score) 的 mean/std 只在训练折上拟合，验证折仅应用

用法:
    python scripts/baseline_logreg.py --cv both --task-mode easy hard
    python scripts/baseline_logreg.py --cv loso --task-mode easy --features rich
    python scripts/baseline_logreg.py --config configs/default.yaml --output-base ./outputs/baselines
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import skew
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import ADFWindowDataset
from data.io import discover_sequences, filter_sequences_by_task
from data.split import explicit_folds, group_kfold_folds, loso_folds
from training.metrics import binary_metrics
from training.seed import set_seed
from utils.config import load_config

C_GRID = [0.01, 0.1, 1.0, 10.0]
FEATURE_SETS = {
    "mean_var": ["mean", "var"],
    "rich": ["mean", "var", "median", "iqr", "skew", "mean_abs_diff"],
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Logistic-regression baseline on gaze-deviation statistics")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--cv", default="both", choices=["loso", "kfold", "both"])
    p.add_argument("--task-mode", nargs="+", default=["easy", "hard"], choices=["easy", "hard"])
    p.add_argument("--features", default="mean_var", choices=list(FEATURE_SETS.keys()))
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=None)
    p.add_argument("--output-base", default="./outputs/baselines")
    return p.parse_args()


def dataset_kwargs(cfg: dict) -> dict:
    kwargs = dict(cfg["data"])
    kwargs.pop("root", None)
    kwargs.pop("task_mode", None)
    return kwargs


def window_feature_vector(adf: np.ndarray, feature_set: str) -> np.ndarray:
    drift = np.asarray(adf, dtype=np.float64)[:, 0]
    mean = float(drift.mean())
    var = float(drift.var())
    if feature_set == "mean_var":
        return np.array([mean, var], dtype=np.float64)
    q75, q25 = np.percentile(drift, [75, 25])
    diff = np.asarray(adf, dtype=np.float64)[:, 1]
    return np.array(
        [mean, var, float(np.median(drift)), float(q75 - q25),
         float(skew(drift)), float(np.abs(diff).mean())],
        dtype=np.float64,
    )


def build_matrix(dataset: ADFWindowDataset, feature_set: str):
    X = np.stack([window_feature_vector(s.adf, feature_set) for s in dataset.samples])
    y = np.array([s.label for s in dataset.samples], dtype=int)
    groups = np.array([s.subject_id for s in dataset.samples])
    return X, y, groups


def make_model(C: float) -> LogisticRegression:
    return LogisticRegression(
        C=C, penalty="l2", solver="lbfgs", max_iter=2000, class_weight="balanced",
    )


def select_C(X: np.ndarray, y: np.ndarray, groups: np.ndarray) -> tuple[float, dict]:
    """训练折内部 GroupKFold（按被试分组）网格搜索 C，准则=平均 AUC。

    训练被试数 < 2 的退化情形（正常协议不会出现）回退到窗口级 StratifiedKFold。
    """
    n_subjects = len(np.unique(groups))
    if n_subjects >= 2:
        n_splits = min(4, n_subjects)
        splits = list(GroupKFold(n_splits=n_splits).split(X, y, groups))
    else:
        from sklearn.model_selection import StratifiedKFold
        n_splits = 2
        splits = list(StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=0).split(X, y))
    search: dict = {}
    best_C, best_score = C_GRID[0], -np.inf
    for C in C_GRID:
        scores = []
        for tr_idx, va_idx in splits:
            mu, sd = X[tr_idx].mean(axis=0), X[tr_idx].std(axis=0)
            sd = np.where(sd < 1.0e-12, 1.0, sd)
            model = make_model(C)
            model.fit((X[tr_idx] - mu) / sd, y[tr_idx])
            if len(np.unique(y[va_idx])) < 2:
                continue
            proba = model.predict_proba((X[va_idx] - mu) / sd)[:, 1]
            scores.append(float(roc_auc_score(y[va_idx], proba)))
        mean_auc = float(np.mean(scores)) if scores else float("nan")
        search[f"C={C}"] = mean_auc
        if np.isfinite(mean_auc) and mean_auc > best_score:
            best_score, best_C = mean_auc, C
    return best_C, {"inner_group_kfold_splits": n_splits, "inner_mean_auc_per_C": search}


def run_folds(folds, task_mode: str, cfg: dict, feature_set: str, threshold: float,
              max_folds: int | None) -> list[dict]:
    if max_folds is not None:
        folds = folds[:max_folds]
    d_kwargs = dataset_kwargs(cfg)
    rows: list[dict] = []
    for fold in folds:
        train_ds = ADFWindowDataset(sequences=fold.train, **d_kwargs)
        val_ds = ADFWindowDataset(sequences=fold.val, **d_kwargs)
        if len(train_ds) == 0 or len(val_ds) == 0:
            print(f"[warn] {fold.name}: empty samples, skipped")
            continue
        X_tr, y_tr, g_tr = build_matrix(train_ds, feature_set)
        X_va, y_va, _ = build_matrix(val_ds, feature_set)

        best_C, search_info = select_C(X_tr, y_tr, g_tr)
        mu, sd = X_tr.mean(axis=0), X_tr.std(axis=0)
        sd = np.where(sd < 1.0e-12, 1.0, sd)
        model = make_model(best_C)
        model.fit((X_tr - mu) / sd, y_tr)
        proba = model.predict_proba((X_va - mu) / sd)[:, 1]
        metrics = binary_metrics(y_va.tolist(), proba.tolist(), threshold)

        rows.append({
            "fold": fold.name,
            "val_subjects": ",".join(fold.val_subjects),
            "task_mode": task_mode,
            "method": f"logreg_{feature_set}",
            "C_selected": best_C,
            "n_train_windows": len(train_ds),
            "n_val_windows": len(val_ds),
            **metrics,
        })
        print(f"{fold.name} [{task_mode}] C={best_C} "
              f"auc={metrics['auc']:.4f} acc={metrics['acc']:.4f} f1={metrics['f1']:.4f} "
              f"({search_info['inner_mean_auc_per_C']})")
    return rows


def save_fold_metrics(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        numeric = frame.select_dtypes(include="number")
        mean = {"fold": "mean", **numeric.mean(numeric_only=True).to_dict()}
        std = {"fold": "std", **numeric.std(numeric_only=True).to_dict()}
        frame = pd.concat([frame, pd.DataFrame([mean, std])], ignore_index=True)
    frame.to_csv(output, index=False)


def build_folds(cfg: dict, sequences, cv: str, n_splits: int):
    """与 run_ablation.py 完全一致的折构造逻辑，保证逐折可配对。"""
    split = cfg.get("split", {}) or {}
    if cv == "loso":
        return loso_folds(sequences)
    test_subjects = split.get("test_subjects", []) or []
    explicit = split.get("explicit_folds")
    if explicit:
        return explicit_folds(sequences, explicit, test_subjects)
    return group_kfold_folds(sequences, n_splits=n_splits, seed=cfg["seed"],
                             test_subjects=test_subjects)


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg["seed"])
    threshold = float(cfg["training"].get("threshold", 0.5))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(args.output_base) / f"{timestamp}_logreg_{args.features}"
    run_dir.mkdir(parents=True, exist_ok=True)

    sequences_all = discover_sequences(cfg["data"]["root"])
    all_rows: list[dict] = []
    t0 = time.time()
    for task_mode in args.task_mode:
        sequences = filter_sequences_by_task(list(sequences_all), task_mode)
        if not sequences:
            print(f"[warn] no sequences for task_mode={task_mode}")
            continue
        for cv in (["loso", "kfold"] if args.cv == "both" else [args.cv]):
            folds = build_folds(cfg, sequences, cv, args.n_splits)
            rows = run_folds(folds, task_mode, cfg, args.features, threshold, args.max_folds)
            for r in rows:
                r["cv"] = cv
            all_rows.extend(rows)
            name = "loso_metrics" if cv == "loso" else "group_kfold_metrics"
            save_fold_metrics(rows, run_dir / f"{name}_{task_mode}.csv")

    if all_rows:
        save_fold_metrics(all_rows, run_dir / "logreg_summary.csv")

    protocol = {
        "method": "LogisticRegression (sklearn)",
        "sklearn_version": sklearn.__version__,
        "features": FEATURE_SETS[args.features],
        "feature_source": "ADF channel 0 (gaze-target deviation drift), per window",
        "windowing": {k: cfg["data"].get(k) for k in ("window_size", "stride", "local_mean_size", "per_sample_norm")},
        "model": {"penalty": "l2", "solver": "lbfgs", "max_iter": 2000, "class_weight": "balanced"},
        "C_grid": C_GRID,
        "C_selection": "inner GroupKFold (grouped by training subjects, <=4 splits), criterion = mean AUC",
        "standardization": "z-score, mean/std fitted on training fold only",
        "decision_threshold": threshold,
        "folds": "identical to ADFNet protocol (LOSO; KFold uses split.explicit_folds when present)",
        "seed": cfg["seed"],
        "task_modes": args.task_mode,
        "cv": args.cv,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    (run_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"\nDone in {protocol['elapsed_seconds']}s. Results: {run_dir}")

    summary = pd.DataFrame(all_rows)
    if not summary.empty:
        print("\n=== Summary (mean ± std over folds) ===")
        grouped = summary.groupby(["cv", "task_mode"])
        for (cv, task), group in grouped:
            print(f"{cv}/{task}: " + "  ".join(
                f"{m}={group[m].mean():.4f}±{group[m].std():.4f}"
                for m in ("auc", "acc", "f1", "precision", "recall")
            ))


if __name__ == "__main__":
    main()
