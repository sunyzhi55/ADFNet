"""
λ 敏感性分析 - ADFNet GRL Lambda Analysis (Appendix)
====================================================

三组实验：

  1. 固定 λ 扫描（--mode fixed）：
     全程使用恒定 λ，扫描多个取值，观察疲劳检测性能与身份判别器准确率的变化。
     默认 λ ∈ {0, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0}

  2. 调度策略对比（--mode schedule）：
     固定 max_lambda=1.0，比较不同 λ 调度形状：
       constant  - 全程 λ=1.0
       linear    - 0→1 线性升温
       sigmoid   - S 型曲线（当前默认，slope=10）
       step      - 三段阶梯 (0 → 0.5 → 1.0)

  3. max_lambda 上限搜索（--mode max_lambda）：
     保持 sigmoid 调度不变，扫描 max_lambda 上限值。
     默认 max_lambda ∈ {0.1, 0.3, 0.5, 1.0, 2.0, 5.0}
     讨论"sigmoid 天花板设多高合适"。

指标：沿用现有体系（val_f1, val_auc, val_accuracy 等）+ train_subject_acc + val_subject_acc。
val_subject_acc 通过将 val 被试纳入判别器类别空间来计算（LOSO 下判别器从未训练过
val 被试的类别，因此该指标反映的是身份信息的泛化泄漏程度）。

用法::

    # 固定 λ 扫描（LOSO, easy+hard）
    python scripts/run_lambda_analysis.py --mode fixed

    # 自定义 λ 列表
    python scripts/run_lambda_analysis.py --mode fixed --lambdas 0 0.1 0.5 1.0 3.0

    # 调度策略对比
    python scripts/run_lambda_analysis.py --mode schedule

    # max_lambda 上限搜索（sigmoid 调度）
    python scripts/run_lambda_analysis.py --mode max_lambda

    # 自定义 max_lambda 列表
    python scripts/run_lambda_analysis.py --mode max_lambda --max-lambdas 0.1 0.5 1.0 3.0 10.0

    # 三组全跑
    python scripts/run_lambda_analysis.py --mode all

    # 仅跑 easy + LOSO + 限制 fold 数（快速验证）
    python scripts/run_lambda_analysis.py --mode fixed --task-mode easy --cv loso --max-folds 3

    # 指定 GPU
    python scripts/run_lambda_analysis.py --mode all --device cuda:1
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import ADFWindowDataset
from data.io import discover_sequences, filter_sequences_by_task
from data.split import group_kfold_folds, loso_folds
from training.seed import set_seed
from training.trainer import train_fold
from utils.config import load_config, save_hparams
from utils.logging import setup_logger

# ── 默认固定 λ 扫描值 ──
DEFAULT_LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]

# ── 默认调度策略 ──
DEFAULT_SCHEDULES = ["constant", "linear", "sigmoid", "step"]

# ── 默认 max_lambda 搜索值（sigmoid 调度上限） ──
DEFAULT_MAX_LAMBDAS = [0.1, 0.3, 0.5, 1.0, 2.0, 5.0]


# ══════════════════════════════════════════════════════════════
# 工具函数
# ══════════════════════════════════════════════════════════════

def dataset_kwargs(cfg: dict) -> dict:
    kwargs = dict(cfg["data"])
    kwargs.pop("root", None)
    kwargs.pop("task_mode", None)
    return kwargs


def save_fold_metrics(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        numeric = frame.select_dtypes(include="number")
        mean = {"fold": "mean", **numeric.mean(numeric_only=True).to_dict()}
        std = {"fold": "std", **numeric.std(numeric_only=True).to_dict()}
        frame = pd.concat([frame, pd.DataFrame([mean, std])], ignore_index=True)
    frame.to_csv(output, index=False)


def lambda_label(lambd: float) -> str:
    """把 λ 值转成目录友好的标签。"""
    if lambd == 0.0:
        return "lambda_0"
    if lambd == int(lambd):
        return f"lambda_{int(lambd)}"
    return f"lambda_{lambd:g}"


# ══════════════════════════════════════════════════════════════
# 核心训练流水线
# ══════════════════════════════════════════════════════════════

def run_loso(cfg: dict, sequences, task_mode: str, logger,
             lambda_schedule: str = "sigmoid",
             max_folds: int | None = None) -> list[dict]:
    folds = loso_folds(sequences)
    if max_folds is not None:
        folds = folds[:max_folds]
    logger.info("LOSO: %d folds for task_mode=%s", len(folds), task_mode)
    d_kwargs = dataset_kwargs(cfg)
    rows: list[dict] = []
    for fold in folds:
        train_ds = ADFWindowDataset(sequences=fold.train, **d_kwargs)
        val_ds = ADFWindowDataset(sequences=fold.val, **d_kwargs)
        logger.info("%s: train=%d, val=%d", fold.name, len(train_ds), len(val_ds))
        if len(train_ds) == 0 or len(val_ds) == 0:
            logger.warning("%s has empty samples, skipped", fold.name)
            continue
        metrics = train_fold(
            cfg, train_ds, val_ds,
            fold_name=f"{fold.name}_{task_mode}",
            lambda_schedule=lambda_schedule,
            include_val_subjects=True,
        )
        rows.append({
            "fold": fold.name,
            "val_subjects": ",".join(fold.val_subjects),
            "task_mode": task_mode,
            **metrics,
        })
    return rows


def run_kfold(cfg: dict, sequences, task_mode: str, logger,
              lambda_schedule: str = "sigmoid",
              n_splits: int = 5, max_folds: int | None = None) -> list[dict]:
    folds = group_kfold_folds(sequences, n_splits=n_splits, seed=cfg["seed"])
    if max_folds is not None:
        folds = folds[:max_folds]
    logger.info("GroupKFold(n_splits=%d): %d folds", n_splits, len(folds))
    d_kwargs = dataset_kwargs(cfg)
    rows: list[dict] = []
    for fold in folds:
        train_ds = ADFWindowDataset(sequences=fold.train, **d_kwargs)
        val_ds = ADFWindowDataset(sequences=fold.val, **d_kwargs)
        logger.info("%s: val_subjects=%s  train=%d, val=%d",
                    fold.name, list(fold.val_subjects), len(train_ds), len(val_ds))
        if len(train_ds) == 0 or len(val_ds) == 0:
            logger.warning("%s has empty samples, skipped", fold.name)
            continue
        metrics = train_fold(
            cfg, train_ds, val_ds,
            fold_name=f"{fold.name}_{task_mode}",
            lambda_schedule=lambda_schedule,
            include_val_subjects=True,
        )
        rows.append({
            "fold": fold.name,
            "val_subjects": ",".join(fold.val_subjects),
            "task_mode": task_mode,
            **metrics,
        })
    return rows


# ══════════════════════════════════════════════════════════════
# 实验模式
# ══════════════════════════════════════════════════════════════

def run_fixed_lambda(args, base_cfg: dict, sequences_all: list, logger_root) -> list[dict]:
    """固定 λ 扫描：每个 λ 值用 constant 调度跑完整 CV。"""
    all_results: list[dict] = []
    lambdas = args.lambdas if args.lambdas else DEFAULT_LAMBDAS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for lambd in lambdas:
        label = lambda_label(lambd)
        logger_root.info("=" * 60)
        logger_root.info("Fixed λ = %s", lambd)
        logger_root.info("=" * 60)

        for task_mode in args.task_mode:
            sequences = filter_sequences_by_task(list(sequences_all), task_mode)
            if not sequences:
                logger_root.warning("No sequences for task_mode=%s", task_mode)
                continue

            # ── LOSO ──
            if args.cv in ("loso", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = lambd
                cfg["grl"]["enabled"] = True  # 保持 GRL 开启，λ=0 时等价于无反转
                # λ=0 时仍需判别器存在以记录 subject_acc
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_fixed/{label}/loso_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_fixed_{label}_loso_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"fixed_{label}_loso_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "fixed_lambda", "lambda": lambd,
                           "schedule": "constant", "cv": "loso"},
                )

                rows = run_loso(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule="constant",
                    max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "fixed_lambda"
                    r["lambda_value"] = lambd
                    r["schedule"] = "constant"
                    r["cv"] = "loso"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"loso_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

            # ── KFold ──
            if args.cv in ("kfold", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = lambd
                cfg["grl"]["enabled"] = True
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_fixed/{label}/kfold_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_fixed_{label}_kfold_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"fixed_{label}_kfold_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "fixed_lambda", "lambda": lambd,
                           "schedule": "constant", "cv": "kfold"},
                )

                rows = run_kfold(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule="constant",
                    n_splits=args.n_splits, max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "fixed_lambda"
                    r["lambda_value"] = lambd
                    r["schedule"] = "constant"
                    r["cv"] = "kfold"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"kfold_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

    return all_results


def run_schedule_comparison(args, base_cfg: dict, sequences_all: list, logger_root) -> list[dict]:
    """调度策略对比：固定 max_lambda，比较不同调度形状。"""
    all_results: list[dict] = []
    schedules = args.schedules if args.schedules else DEFAULT_SCHEDULES
    max_lambda = args.max_lambda
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for sched in schedules:
        logger_root.info("=" * 60)
        logger_root.info("Schedule = %s  (max_lambda=%.2f)", sched, max_lambda)
        logger_root.info("=" * 60)

        for task_mode in args.task_mode:
            sequences = filter_sequences_by_task(list(sequences_all), task_mode)
            if not sequences:
                logger_root.warning("No sequences for task_mode=%s", task_mode)
                continue

            # ── LOSO ──
            if args.cv in ("loso", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = max_lambda
                cfg["grl"]["enabled"] = True
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_schedule/{sched}/loso_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_sched_{sched}_loso_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"sched_{sched}_loso_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "schedule_comparison", "schedule": sched,
                           "max_lambda": max_lambda, "cv": "loso"},
                )

                rows = run_loso(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule=sched,
                    max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "schedule_comparison"
                    r["lambda_value"] = max_lambda
                    r["schedule"] = sched
                    r["cv"] = "loso"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"loso_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

            # ── KFold ──
            if args.cv in ("kfold", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = max_lambda
                cfg["grl"]["enabled"] = True
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_schedule/{sched}/kfold_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_sched_{sched}_kfold_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"sched_{sched}_kfold_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "schedule_comparison", "schedule": sched,
                           "max_lambda": max_lambda, "cv": "kfold"},
                )

                rows = run_kfold(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule=sched,
                    n_splits=args.n_splits, max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "schedule_comparison"
                    r["lambda_value"] = max_lambda
                    r["schedule"] = sched
                    r["cv"] = "kfold"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"kfold_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

    return all_results


def run_max_lambda_sweep(args, base_cfg: dict, sequences_all: list, logger_root) -> list[dict]:
    """max_lambda 上限搜索：保持 sigmoid 调度，扫描不同 max_lambda 天花板。"""
    all_results: list[dict] = []
    max_lambdas = args.max_lambdas if args.max_lambdas else DEFAULT_MAX_LAMBDAS
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    for ml in max_lambdas:
        label = lambda_label(ml)
        logger_root.info("=" * 60)
        logger_root.info("Sigmoid schedule  max_lambda = %s", ml)
        logger_root.info("=" * 60)

        for task_mode in args.task_mode:
            sequences = filter_sequences_by_task(list(sequences_all), task_mode)
            if not sequences:
                logger_root.warning("No sequences for task_mode=%s", task_mode)
                continue

            # ── LOSO ──
            if args.cv in ("loso", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = ml
                cfg["grl"]["enabled"] = True
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_max_lambda/{label}/loso_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_max_{label}_loso_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"max_{label}_loso_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "max_lambda_sweep", "max_lambda": ml,
                           "schedule": "sigmoid", "cv": "loso"},
                )

                rows = run_loso(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule="sigmoid",
                    max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "max_lambda_sweep"
                    r["lambda_value"] = ml
                    r["schedule"] = "sigmoid"
                    r["cv"] = "loso"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"loso_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

            # ── KFold ──
            if args.cv in ("kfold", "both"):
                cfg = copy.deepcopy(base_cfg)
                cfg["grl"]["max_lambda"] = ml
                cfg["grl"]["enabled"] = True
                cfg["training"]["output_dir"] = (
                    f"{args.output_base}/{timestamp}_max_lambda/{label}/kfold_{task_mode}"
                )
                cfg["exp_name"] = f"ADFNet_lambda_max_{label}_kfold_{task_mode}"
                Path(cfg["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
                if args.device:
                    cfg["training"]["device"] = args.device
                set_seed(cfg["seed"])

                logger = setup_logger(
                    cfg["training"]["output_dir"],
                    name=f"max_{label}_kfold_{task_mode}",
                )
                save_hparams(
                    cfg, cfg["training"]["output_dir"],
                    script="run_lambda_analysis.py", task_mode=task_mode,
                    timestamp=timestamp,
                    extra={"experiment": "max_lambda_sweep", "max_lambda": ml,
                           "schedule": "sigmoid", "cv": "kfold"},
                )

                rows = run_kfold(
                    cfg, sequences, task_mode, logger,
                    lambda_schedule="sigmoid",
                    n_splits=args.n_splits, max_folds=args.max_folds,
                )
                for r in rows:
                    r["experiment"] = "max_lambda_sweep"
                    r["lambda_value"] = ml
                    r["schedule"] = "sigmoid"
                    r["cv"] = "kfold"
                all_results.extend(rows)

                out = Path(cfg["training"]["output_dir"]) / f"kfold_metrics_{task_mode}.csv"
                save_fold_metrics(rows, out)

    return all_results


# ══════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="ADFNet GRL Lambda Sensitivity Analysis (Appendix)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--mode", choices=["fixed", "schedule", "max_lambda", "all"],
                   default="all",
                   help="fixed: constant λ sweep | schedule: compare schedules | "
                        "max_lambda: sigmoid ceiling sweep | all: run all three")
    p.add_argument("--lambdas", type=float, nargs="+", default=None,
                   help="λ values for fixed mode (default: 0 0.01 0.05 0.1 0.3 0.5 1 2 5)")
    p.add_argument("--schedules", type=str, nargs="+", default=None,
                   choices=["constant", "linear", "sigmoid", "step"],
                   help="Schedules to compare (default: all four)")
    p.add_argument("--max-lambdas", type=float, nargs="+", default=None,
                   help="max_lambda values for max_lambda mode (default: 0.1 0.3 0.5 1 2 5)")
    p.add_argument("--max-lambda", type=float, default=1.0,
                   help="max_lambda for schedule comparison (default: 1.0)")
    p.add_argument("--cv", default="loso", choices=["kfold", "loso", "both"],
                   help="Cross-validation strategy (default: loso)")
    p.add_argument("--task-mode", nargs="+", default=["easy", "hard"],
                   choices=["easy", "hard"],
                   help="Task difficulty (default: easy hard)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output-base", default="./outputs/lambda_analysis")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--max-folds", type=int, default=None,
                   help="Limit number of folds (for quick testing)")
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_cfg = load_config(args.config)
    set_seed(base_cfg["seed"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    Path(args.output_base).mkdir(parents=True, exist_ok=True)
    logger_root = setup_logger(args.output_base, name="lambda_analysis")
    logger_root.info("mode=%s | cv=%s | task_modes=%s | max_folds=%s",
                     args.mode, args.cv, args.task_mode, args.max_folds)

    sequences_all = discover_sequences(base_cfg["data"]["root"])
    logger_root.info("Discovered %d total sequences", len(sequences_all))

    all_results: list[dict] = []
    t_start = time.time()

    if args.mode in ("fixed", "all"):
        results = run_fixed_lambda(args, base_cfg, sequences_all, logger_root)
        all_results.extend(results)

    if args.mode in ("schedule", "all"):
        results = run_schedule_comparison(args, base_cfg, sequences_all, logger_root)
        all_results.extend(results)

    if args.mode in ("max_lambda", "all"):
        results = run_max_lambda_sweep(args, base_cfg, sequences_all, logger_root)
        all_results.extend(results)

    # ── 汇总 ──
    if all_results:
        summary_path = Path(args.output_base) / f"{timestamp}_lambda_analysis_summary.csv"
        save_fold_metrics(all_results, summary_path)
        logger_root.info("Summary saved to %s", summary_path)

        # 按实验分组打印摘要
        df = pd.DataFrame(all_results)
        df = df[df["fold"] != "mean"]  # 排除 mean/std 行（如果有）
        if "experiment" in df.columns and "val_f1" in df.columns:
            print("\n" + "=" * 70)
            print("SUMMARY")
            print("=" * 70)
            group_cols = ["experiment", "schedule", "lambda_value", "task_mode", "cv"]
            existing_cols = [c for c in group_cols if c in df.columns]
            metric_cols = [c for c in ["val_f1", "val_auc", "train_subject_acc", "val_subject_acc"]
                          if c in df.columns]
            if existing_cols and metric_cols:
                summary = df.groupby(existing_cols)[metric_cols].agg(["mean", "std"])
                print(summary.to_string())

    elapsed = time.time() - t_start
    h, m, s = int(elapsed // 3600), int((elapsed % 3600) // 60), int(elapsed % 60)
    logger_root.info("Total time: %dh %dm %ds", h, m, s)


if __name__ == "__main__":
    main()
