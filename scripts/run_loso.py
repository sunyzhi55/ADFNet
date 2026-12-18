"""留一被试（LOSO）训练与评估。

作用
----
主模型与"同一分类器 × 多特征族"都用本脚本训练。参数、输出与命令见
``docs/EXPERIMENTS.md`` §3.2。

新增参数
--------
- ``--feature-family``：从统一特征表读取该族作为输入；不给则用原生 ADF。
- ``--target state|task``：训练标签是状态还是任务难度。
- ``--inner-val-subjects N``：从训练被试中抽 N 人做内层验证用于选轮，留出被试只在
  选定轮评估一次；不给则保持旧行为（在留出被试上选轮）。
- ``--train-subjects-n``、``--train-subjects-rep``：只用随机抽取的 N 名训练被试。
- ``--data-override key=value``：覆盖 ``data`` 段。
- ``--device``、``--output-dir``（给定时不再追加时间戳）。

输出
----
``<output-dir>/loso_XX_<任务>/{best.pt,history.csv,final_metrics.csv}``、
``loso_metrics_<任务>.csv``、``hparams.json``。"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.factory import build_dataset, feature_family  # noqa: E402
from data.gaipat_dataset import GaipatWindowDataset, discover_gaipat_sequences  # noqa: E402
from data.io import discover_sequences, filter_sequences_by_task  # noqa: E402
from data.split import loso_folds  # noqa: E402
from training.seed import set_seed  # noqa: E402
from training.trainer import evaluate_checkpoint, train_fold  # noqa: E402
from utils.config import load_config, save_hparams  # noqa: E402
from utils.logging import setup_logger  # noqa: E402

# ── eval_mode 常量 ──────────────────────────────────────────────
EVAL_FATIGUE = "fatigue"                    # FG train → FG test
EVAL_FATIGUE_TO_GAIPAT = "fatigue_to_gaipat"  # FG train → GAIPAT test
EVAL_GAIPAT = "gaipat"                      # GAIPAT train → GAIPAT test
EVAL_GAIPAT_TO_FATIGUE = "gaipat_to_fatigue"  # GAIPAT train → FG test

EVAL_MODES = [EVAL_FATIGUE, EVAL_FATIGUE_TO_GAIPAT, EVAL_GAIPAT, EVAL_GAIPAT_TO_FATIGUE]


def _parse_kv(values: list[str] | None) -> dict:
    """解析 ``key=value`` 形式的覆盖项（布尔 / 整数 / 字符串）。"""
    result: dict = {}
    for item in values or []:
        if "=" not in item:
            raise ValueError(f"expected key=value, got: {item!r}")
        key, raw = item.split("=", 1)
        key, raw = key.strip(), raw.strip()
        if raw.lower() in ("true", "yes", "1"):
            result[key] = True
        elif raw.lower() in ("false", "no", "0"):
            result[key] = False
        else:
            try:
                result[key] = int(raw)
            except ValueError:
                result[key] = raw
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run subject-wise LOSO training/evaluation for ADFNet")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seed", type=int, default=None,
                        help="Override config seed (useful for multi-seed runs)")
    parser.add_argument("--task-mode", choices=["all", "easy", "hard"], default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--ablation", nargs="+", default=None,
                        help="Ablation overrides (key=value)")
    parser.add_argument("--exp-name", default=None)
    parser.add_argument("--output-dir", default=None,
                        help="exact output directory (no timestamp suffix is appended)")
    parser.add_argument("--device", default=None, help="override training.device, e.g. cuda:1")
    # ── 审计 / 多特征族 ──
    parser.add_argument("--feature-family", default=None,
                        help="adf | gaze | face | ear | blink; default = native ADF")
    parser.add_argument("--target", choices=["state", "task"], default=None,
                        help="training label: state (alert/sleepy) or task (easy/hard)")
    parser.add_argument("--inner-val-subjects", type=int, default=0,
                        help="nested epoch selection with N inner-validation subjects")
    parser.add_argument("--train-subjects-n", type=int, default=None,
                        help="train on a random subset of N training subjects")
    parser.add_argument("--train-subjects-rep", type=int, default=0,
                        help="repetition index for the training-subject subset")
    parser.add_argument("--data-override", nargs="+", default=None,
                        help="override data.* keys (key=value), e.g. window_size=64 stride=32")
    # ── 跨数据集实验 ──
    parser.add_argument("--eval-mode", choices=EVAL_MODES, default=EVAL_FATIGUE,
                        help="fatigue: FG→FG | fatigue_to_gaipat: FG→GAIPAT | "
                             "gaipat: GAIPAT→GAIPAT | gaipat_to_fatigue: GAIPAT→FG")
    parser.add_argument("--gaipat-dir", default=None,
                        help="GAIPAT data root (overrides gaipat.root in config)")
    parser.add_argument("--checkpoint-dir", default=None,
                        help="Skip training; load fold checkpoints from this dir for evaluation")
    return parser.parse_args()


def task_mode_from_args(cfg: dict, task_mode: str | None) -> str:
    return task_mode or cfg.get("data", {}).get("task_mode", "all")


def gaipat_dataset_kwargs(cfg: dict) -> dict:
    gaipat_cfg = cfg.get("gaipat", {})
    return {
        "window_size": gaipat_cfg.get("window_size", 256),
        "local_mean_size": gaipat_cfg.get("local_mean_size", cfg["data"].get("local_mean_size", 16)),
        "per_sample_norm": gaipat_cfg.get("per_sample_norm", True),
    }


def build_gaipat_dataset(cfg: dict, gaipat_dir: str) -> GaipatWindowDataset:
    """构建 GAIPAT 评估数据集。"""
    sequences = discover_gaipat_sequences(gaipat_dir)
    if not sequences:
        raise RuntimeError(f"No valid GAIPAT sequences found under {gaipat_dir}")
    return GaipatWindowDataset(sequences=sequences, **gaipat_dataset_kwargs(cfg))


def save_fold_metrics(rows: list[dict], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    if not frame.empty:
        numeric = frame.select_dtypes(include="number")
        mean = {"fold": "mean", **numeric.mean(numeric_only=True).to_dict()}
        std = {"fold": "std", **numeric.std(numeric_only=True).to_dict()}
        frame = pd.concat([frame, pd.DataFrame([mean, std])], ignore_index=True)
    frame.to_csv(output, index=False)


def pick_inner_val_subjects(sequences, n: int, seed: int, fold_index: int) -> tuple[str, ...]:
    """从训练被试中确定性地抽 ``n`` 人作内层验证（种子 = seed, fold）。"""
    subjects = sorted({seq.subject_id for seq in sequences})
    if n < 1 or n >= len(subjects):
        raise SystemExit(
            f"--inner-val-subjects must be between 1 and {len(subjects) - 1}; got {n}"
        )
    rng = np.random.default_rng([int(seed), int(fold_index)])
    chosen = rng.choice(np.asarray(subjects, dtype=object), size=int(n), replace=False)
    return tuple(sorted(str(subject) for subject in chosen))


def subsample_train_subjects(sequences, n: int, seed: int, rep: int, fold_index: int):
    """从训练被试中抽 ``n`` 人（种子 = seed, rep, fold）。"""
    subjects = sorted({seq.subject_id for seq in sequences})
    if n < 2:
        raise SystemExit("--train-subjects-n must be at least 2")
    if n >= len(subjects):
        return list(sequences)
    rng = np.random.default_rng([int(seed), int(rep), int(fold_index)])
    chosen = set(
        str(subject)
        for subject in rng.choice(np.asarray(subjects, dtype=object), size=int(n), replace=False)
    )
    return [seq for seq in sequences if seq.subject_id in chosen]


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.seed is not None:
        cfg["seed"] = int(args.seed)
    set_seed(cfg["seed"])

    eval_mode = args.eval_mode

    # ── CLI 覆盖 ──
    if args.exp_name:
        cfg["exp_name"] = args.exp_name
    if args.ablation:
        abl = dict(cfg.get("ablation") or {})
        abl.update(_parse_kv(args.ablation))
        cfg["ablation"] = abl
    if args.feature_family:
        cfg.setdefault("data", {})["feature_family"] = args.feature_family
    if args.target:
        cfg.setdefault("data", {})["target"] = args.target
    if args.data_override:
        cfg.setdefault("data", {}).update(_parse_kv(args.data_override))
    if args.device:
        cfg["training"]["device"] = args.device

    gaipat_dir = args.gaipat_dir or cfg.get("gaipat", {}).get("root", "")

    # ── 确定数据源 ──
    train_on_gaipat = eval_mode in (EVAL_GAIPAT, EVAL_GAIPAT_TO_FATIGUE)
    eval_on_gaipat = eval_mode in (EVAL_FATIGUE_TO_GAIPAT, EVAL_GAIPAT)
    is_cross_dataset = eval_mode in (EVAL_FATIGUE_TO_GAIPAT, EVAL_GAIPAT_TO_FATIGUE)

    if train_on_gaipat:
        task_mode = "all"
    else:
        task_mode = task_mode_from_args(cfg, args.task_mode)

    family = feature_family(cfg)
    if family is not None and is_cross_dataset:
        raise SystemExit("feature families do not support cross-dataset evaluation")

    timestamp = str(datetime.now().strftime('%Y%m%d_%H%M%S'))
    if args.output_dir:
        cfg["training"]["output_dir"] = str(args.output_dir)
    else:
        cfg["training"]["output_dir"] = (
            f"{cfg['training']['output_dir']}_{timestamp}_{cfg['exp_name']}/"
        )
    Path(cfg["training"]["output_dir"]).mkdir(exist_ok=True, parents=True)
    cfg["exp_name"] = f"{cfg['exp_name']}_loso_{eval_mode}"

    logger = setup_logger(cfg["training"]["output_dir"], name=cfg["exp_name"])
    logger.info(
        "eval_mode=%s | train_on_gaipat=%s | eval_on_gaipat=%s | task_mode=%s | "
        "feature_family=%s | target=%s | inner_val_subjects=%d | train_subjects_n=%s",
        eval_mode, train_on_gaipat, eval_on_gaipat, task_mode, family,
        cfg["data"].get("target", "state"), args.inner_val_subjects, args.train_subjects_n,
    )

    # ── 准备数据 ──
    if train_on_gaipat:
        sequences = discover_gaipat_sequences(gaipat_dir)
        logger.info("GAIPAT: found %d sequences", len(sequences))
        if not sequences:
            raise SystemExit(f"No GAIPAT sequences found under {gaipat_dir}")
        folds = loso_folds(sequences)
    else:
        sequences = filter_sequences_by_task(discover_sequences(cfg["data"]["root"]), task_mode)
        logger.info("FatigueGuard: found %d sequences for task_mode=%s", len(sequences), task_mode)
        folds = loso_folds(sequences)

    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    # ── 逐折确定训练 / 内层验证被试（写进 hparams 以便复现与审计）──
    fold_plan: list[dict] = []
    for fold_index, fold in enumerate(folds):
        train_sequences = list(fold.train)
        if args.train_subjects_n is not None:
            train_sequences = subsample_train_subjects(
                train_sequences, args.train_subjects_n, cfg["seed"],
                args.train_subjects_rep, fold_index,
            )
        inner_val_subjects: tuple[str, ...] = ()
        if args.inner_val_subjects > 0:
            inner_val_subjects = pick_inner_val_subjects(
                train_sequences, args.inner_val_subjects, cfg["seed"], fold_index,
            )
        fold_plan.append(
            {
                "fold": fold.name,
                "train_subjects": sorted({seq.subject_id for seq in train_sequences}),
                "inner_val_subjects": list(inner_val_subjects),
                "heldout_subjects": list(fold.val_subjects),
            }
        )

    total_subjects = len({seq.subject_id for seq in sequences})
    save_hparams(
        cfg, cfg["training"]["output_dir"],
        script="run_loso.py", task_mode=task_mode, timestamp=timestamp,
        extra={
            "eval_mode": eval_mode,
            "train_on_gaipat": train_on_gaipat,
            "eval_on_gaipat": eval_on_gaipat,
            "feature_family": family,
            "target": cfg["data"].get("target", "state"),
            "selection": "nested" if args.inner_val_subjects > 0 else "heldout",
            "inner_val_subjects": args.inner_val_subjects,
            "train_subjects_n": args.train_subjects_n,
            "train_subjects_rep": args.train_subjects_rep,
            "total_subjects": total_subjects,
            "n_folds": len(folds),
            "max_folds": args.max_folds,
            "val_subjects_per_fold": [list(fold.val_subjects) for fold in folds],
            "fold_plan": fold_plan,
        },
    )
    logger.info("Hyperparameters saved to %s", Path(cfg["training"]["output_dir"]) / "hparams.json")

    # ── 训练 + 同源评估 ──
    rows = []
    skip_training = args.checkpoint_dir is not None
    nested = args.inner_val_subjects > 0

    for fold_index, fold in enumerate(folds):
        fold_output_name = f"{fold.name}_{task_mode}"
        plan = fold_plan[fold_index]

        if skip_training:
            logger.info("%s: skipping training, will load checkpoint from %s",
                        fold.name, args.checkpoint_dir)
            continue

        if train_on_gaipat:
            g_kwargs = gaipat_dataset_kwargs(cfg)
            train_dataset = GaipatWindowDataset(sequences=fold.train, **g_kwargs)
            val_dataset = GaipatWindowDataset(sequences=fold.val, **g_kwargs)
            metrics = train_fold(cfg, train_dataset, val_dataset, fold_output_name)
            rows.append({"fold": fold.name, "val_subjects": ",".join(fold.val_subjects),
                         "task_mode": task_mode, "selection": "heldout", **metrics})
            continue

        inner_val_subjects = set(plan["inner_val_subjects"])
        train_sequences = [
            seq for seq in fold.train
            if seq.subject_id in set(plan["train_subjects"])
            and seq.subject_id not in inner_val_subjects
        ]
        selection_sequences = (
            [seq for seq in fold.train if seq.subject_id in inner_val_subjects]
            if nested
            else list(fold.val)
        )
        if not train_sequences or not selection_sequences:
            logger.warning("%s has empty train/selection split, skipped", fold.name)
            continue

        train_dataset = build_dataset(cfg, train_sequences, task_mode=task_mode)
        selection_dataset = build_dataset(cfg, selection_sequences, task_mode=task_mode)
        logger.info(
            "%s: train=%d windows (%d subjects), selection=%d windows (%d subjects)",
            fold.name, len(train_dataset),
            len({seq.subject_id for seq in train_sequences}),
            len(selection_dataset), len({seq.subject_id for seq in selection_sequences}),
        )
        metrics = train_fold(cfg, train_dataset, selection_dataset, fold_output_name)

        if nested:
            # 留出被试只在选定轮评估一次
            checkpoint = Path(cfg["training"]["output_dir"]) / fold_output_name / "best.pt"
            test_dataset = build_dataset(cfg, fold.val, task_mode=task_mode)
            outer = evaluate_checkpoint(
                cfg, test_dataset, checkpoint, device=cfg["training"]["device"],
            )
            rows.append(
                {
                    "fold": fold.name,
                    "val_subjects": ",".join(fold.val_subjects),
                    "task_mode": task_mode,
                    "selection": "nested",
                    "inner_val_subjects": ",".join(plan["inner_val_subjects"]),
                    "n_train_subjects": len({seq.subject_id for seq in train_sequences}),
                    "best_epoch": metrics.get("best_epoch"),
                    "inner_val_auc": metrics.get("val_auc"),
                    "inner_val_f1": metrics.get("val_f1"),
                    **outer,
                }
            )
            logger.info("%s (nested): held-out %s", fold.name, outer)
        else:
            rows.append({"fold": fold.name, "val_subjects": ",".join(fold.val_subjects),
                         "task_mode": task_mode, "selection": "heldout", **metrics})

    # ── 保存同源训练结果 ──
    if rows:
        output = Path(cfg["training"]["output_dir"]) / f"loso_metrics_{task_mode}.csv"
        save_fold_metrics(rows, output)
        logger.info("LOSO metrics saved to %s", output)

    # ── 跨数据集评估 ──
    if is_cross_dataset:
        cross_rows = _run_cross_eval(
            cfg=cfg,
            folds=folds,
            task_mode=task_mode,
            eval_on_gaipat=eval_on_gaipat,
            gaipat_dir=gaipat_dir,
            output_dir=cfg["training"]["output_dir"],
            checkpoint_dir=args.checkpoint_dir,
            logger=logger,
        )
        if cross_rows:
            target_name = "gaipat" if eval_on_gaipat else "fatigue"
            cross_output = Path(cfg["training"]["output_dir"]) / f"loso_cross_to_{target_name}_{task_mode}.csv"
            save_fold_metrics(cross_rows, cross_output)
            logger.info("Cross-dataset metrics saved to %s", cross_output)


def _run_cross_eval(
    cfg: dict,
    folds: list,
    task_mode: str,
    eval_on_gaipat: bool,
    gaipat_dir: str,
    output_dir: str,
    checkpoint_dir: str | None,
    logger,
) -> list[dict]:
    """用各折 checkpoint 在目标数据集上评估（跨数据集实验）。"""
    if eval_on_gaipat:
        test_dataset = build_gaipat_dataset(cfg, gaipat_dir)
        logger.info("Cross-eval target: GAIPAT (%d windows)", len(test_dataset))
    else:
        target_sequences = filter_sequences_by_task(
            discover_sequences(cfg["data"]["root"]), task_mode
        )
        test_dataset = build_dataset(cfg, target_sequences, task_mode=task_mode)
        logger.info("Cross-eval target: FatigueGuard (%d windows, task_mode=%s)",
                    len(test_dataset), task_mode)

    if len(test_dataset) == 0:
        logger.warning("Cross-eval target dataset is empty, skipped")
        return []

    ckpt_base = Path(checkpoint_dir) if checkpoint_dir else Path(output_dir)
    cross_rows = []
    for fold in folds:
        ckpt_path = ckpt_base / f"{fold.name}_{task_mode}" / "best.pt"
        if not ckpt_path.exists():
            logger.warning("Checkpoint not found: %s", ckpt_path)
            continue
        try:
            metrics = evaluate_checkpoint(cfg, test_dataset, ckpt_path)
            logger.info("Cross-eval %s: %s", fold.name, metrics)
            cross_rows.append({
                "fold": fold.name, "val_subjects": ",".join(fold.val_subjects),
                "task_mode": task_mode,
                "target": "gaipat" if eval_on_gaipat else "fatigue",
                **metrics,
            })
        except Exception as exc:
            logger.warning("Cross-eval %s failed: %s", fold.name, exc)
    return cross_rows


if __name__ == "__main__":
    start_time = time.time()
    main()
    elapsed = time.time() - start_time
    hours, remainder = divmod(int(elapsed), 3600)
    minutes, seconds = divmod(remainder, 60)
    print(f"Total training time: {hours}h {minutes}m {seconds}s")
