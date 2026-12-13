"""录像级身份线性探针实验（recording-level identity probe）
================================================================

回答的问题
----------
状态识别模型（ADFNet）学到的融合表征中，还保留多少**能够跨条件识别同一个人**
的身份信息？做法是冻结状态模型编码器，在其 ``fusion_feature`` 上训练一个
线性身份分类器，只评估"录像级"身份识别准确率。

协议
----
1. 先用既有 LOSO 流程训练状态识别模型（``task_mode=all``，每个外层折用 19 名
   训练侧被试的全部 4 条录像）；训练完成后冻结整个编码器，不再更新任何参数。
2. 对每条录像，提取其所有窗口的编码器特征并在录像内取平均，得到 1 个特征向量。
3. 身份探针只在当前 LOSO 折的 19 名**训练侧**被试上进行（19 类身份分类），
   外层留出的第 20 名被试既不参与探针训练也不参与测试。
4. 四种跨条件划分，每种 38 条录像训练 / 38 条录像测试（19 人 × 2 条录像）：
      alert -> sleepy
      sleepy -> alert
      easy  -> hard
      hard  -> easy
5. 探针 = StandardScaler（只在训练录像上拟合）+ 类别平衡、L2 正则化的
   LogisticRegression（``C=1``，``max_iter=3000``）。
6. 指标 = 录像级身份准确率；先对每个种子内的 20 个外层折 × 4 种协议求平均，
   再对 seeds 42–46 求平均。随机机会水平约为 ``1/19 = 5.26%``。

用法
----
完整流程（缺 checkpoint 时自动训练，已有则复用）::

    python scripts/identity_probe.py \
        --config configs/default.yaml \
        --seeds 42 43 44 45 46 \
        --output-dir outputs/identity_probe

复用已训练好的各 seed LOSO 输出目录（目录内为 ``loso_XX_all/best.pt``）::

    python scripts/identity_probe.py \
        --config configs/default.yaml \
        --seeds 42 43 44 45 46 \
        --run-dir-template "outputs/loso_all_seed{seed}_*" \
        --output-dir outputs/identity_probe

复用任务特定 checkpoint（例如已有主实验的 easy / hard 两个 LOSO 目录）::

    # 用 easy 模型编码全部四类录像；hard 模型同理
    python scripts/identity_probe.py \
        --config configs/default.yaml \
        --seeds 42 \
        --run-dir-template "/path/to/outputs_..._easy" \
        --checkpoint-task-mode easy \
        --output-dir outputs/identity_probe_easy

注意：``all`` 是论文协议的主分析（状态模型见过两个任务）；``easy``/``hard``
只应作为补充分析——该模型训练时没有见过另一个任务，跨任务特征属于域外输入。

调试（只跑第一个外层折、只训练 1 个 epoch）::

    python scripts/identity_probe.py --seeds 42 --max-folds 1 --epochs 1
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import ADFWindowDataset  # noqa: E402
from data.io import discover_sequences, filter_sequences_by_task  # noqa: E402
from data.split import loso_folds  # noqa: E402
from training.probe import (  # noqa: E402
    PROTOCOLS,
    average_recording_features,
    evaluate_protocol,
)
from training.seed import set_seed  # noqa: E402
from training.trainer import (  # noqa: E402
    attach_checkpoint_distribution,
    load_checkpoint_model,
    self_calibration_fraction,
    train_fold,
)
from utils.config import load_config  # noqa: E402

TASK_MODE = "all"  # 探针数据始终使用全部四类录像
FEATURE_KEYS = {
    "fusion": "fusion_feature",
    "temporal": "temp_feature",
    "distribution": "dist_feature",
}


# ══════════════════════════════════════════════════════════════
# 数据与训练
# ══════════════════════════════════════════════════════════════

def dataset_kwargs(cfg: dict) -> dict:
    """构造 ADFWindowDataset 的参数（与 run_loso.py 保持一致）。"""
    kwargs = dict(cfg["data"])
    kwargs.pop("root", None)
    kwargs.pop("task_mode", None)
    fraction = self_calibration_fraction(cfg)
    if fraction is not None:
        kwargs["self_calibration_fraction"] = fraction
    return kwargs


def validate_recordings(sequences) -> list[str]:
    """检查每个被试是否恰好有 4 条录像：easy/hard × alert/sleepy。"""
    by_subject: dict[str, Counter] = {}
    for seq in sequences:
        by_subject.setdefault(seq.subject_id, Counter())[(seq.task_type, seq.label)] += 1

    expected = {("easy", 0), ("easy", 1), ("hard", 0), ("hard", 1)}
    problems: list[str] = []
    for sid, counts in sorted(by_subject.items()):
        if set(counts) != expected or any(n != 1 for n in counts.values()):
            problems.append(f"{sid}: {dict(counts)}")
    if problems:
        raise SystemExit(
            "身份探针要求每位被试恰好 4 条录像 (easy/hard × alert/sleepy)，"
            "以下被试不满足：\n  " + "\n  ".join(problems)
        )
    return sorted(by_subject)


def train_state_models(
    cfg: dict,
    folds,
    run_dir: Path,
    device: str | None,
    retrain: bool,
) -> None:
    """为缺失的外层折训练状态识别模型，checkpoint 写到 ``run_dir/<fold>_all/best.pt``。"""
    run_dir.mkdir(parents=True, exist_ok=True)
    for fold in folds:
        ckpt = run_dir / f"{fold.name}_{TASK_MODE}" / "best.pt"
        if ckpt.exists() and not retrain:
            print(f"  [reuse] {fold.name}: {ckpt}", flush=True)
            continue

        fold_cfg = copy.deepcopy(cfg)
        fold_cfg["training"]["output_dir"] = str(run_dir)
        if device:
            fold_cfg["training"]["device"] = device
        train_ds = ADFWindowDataset(sequences=fold.train, **dataset_kwargs(fold_cfg))
        val_ds = ADFWindowDataset(sequences=fold.val, **dataset_kwargs(fold_cfg))
        if len(train_ds) == 0 or len(val_ds) == 0:
            raise RuntimeError(f"{fold.name}: empty train/val split")
        print(
            f"  [train] {fold.name}: train={len(train_ds)} windows, "
            f"val={len(val_ds)} windows",
            flush=True,
        )
        train_fold(fold_cfg, train_ds, val_ds, f"{fold.name}_{TASK_MODE}")


# ══════════════════════════════════════════════════════════════
# 特征提取与探针
# ══════════════════════════════════════════════════════════════

@torch.no_grad()
def extract_recording_features(
    model,
    dataset: ADFWindowDataset,
    device: torch.device,
    batch_size: int,
    feature_key: str,
    dist_feature_window: int,
) -> pd.DataFrame:
    """提取窗口表征并按录像求平均，返回每条录像一行。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    feature_batches: list[np.ndarray] = []
    recording_ids: list[str] = []
    subject_ids: list[str] = []
    task_types: list[str] = []
    labels: list[int] = []

    for batch in loader:
        adf = batch["adf"].to(device, non_blocking=device.type == "cuda")
        dist_stats = batch.get("dist_stats")
        if dist_stats is not None and dist_stats.numel() > 0:
            dist_stats = dist_stats.to(device, non_blocking=device.type == "cuda")
        else:
            dist_stats = None
        outputs = model(
            adf,
            dist_stats=dist_stats,
            dist_feature_window=dist_feature_window,
        )
        feature = outputs[feature_key]
        if feature is None:
            raise RuntimeError(
                f"feature '{feature_key}' is None for this checkpoint/ablation; "
                "choose another --feature"
            )
        feature_batches.append(feature.float().cpu().numpy())
        recording_ids.extend(batch["path"])
        subject_ids.extend(batch["subject_id"])
        task_types.extend(batch["task_type"])
        labels.extend(batch["label"].reshape(-1).cpu().numpy().astype(int).tolist())

    if not feature_batches:
        raise RuntimeError("dataset produced no windows")
    return average_recording_features(
        np.concatenate(feature_batches, axis=0),
        recording_ids,
        subject_ids,
        task_types,
        labels,
    )


def probe_fold(
    cfg: dict,
    fold,
    checkpoint_path: Path,
    seed: int,
    feature_key: str,
    batch_size: int | None,
    device: str | None,
) -> list[dict]:
    """加载某个外层折的 checkpoint，冻结编码器，跑四种身份探针协议。"""
    model, resolved_device, saved_cfg, checkpoint = load_checkpoint_model(
        cfg, checkpoint_path, device,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    dataset = ADFWindowDataset(sequences=fold.train, **dataset_kwargs(saved_cfg))
    attach_checkpoint_distribution(saved_cfg, dataset, checkpoint, saved_cfg)
    if len(dataset) == 0:
        raise RuntimeError(f"{fold.name}: no windows for probe feature extraction")

    recording_df = extract_recording_features(
        model,
        dataset,
        resolved_device,
        batch_size or int(saved_cfg["training"]["batch_size"]),
        feature_key,
        int(saved_cfg["distribution"]["feature_window"]),
    )

    expected = {str(seq.path) for seq in fold.train}
    actual = set(recording_df["recording_id"])
    missing = sorted(expected - actual)
    if missing:
        raise RuntimeError(
            f"{fold.name}: {len(missing)} recording(s) produced no windows and cannot be "
            f"probed: {missing[:5]}"
        )

    rows: list[dict] = []
    for protocol in PROTOCOLS:
        row = evaluate_protocol(recording_df, protocol, seed=seed)
        rows.append(
            {
                "seed": seed,
                "fold": fold.name,
                "val_subject": ",".join(fold.val_subjects),
                **row,
            }
        )
    return rows


# ══════════════════════════════════════════════════════════════
# 汇总
# ══════════════════════════════════════════════════════════════

def summarize_seed(fold_rows: pd.DataFrame, seed: int, n_folds: int) -> dict:
    seed_df = fold_rows.loc[fold_rows["seed"] == seed]
    accuracies = seed_df["accuracy"].dropna()
    std = float(accuracies.std(ddof=1)) if len(accuracies) > 1 else 0.0
    mean = float(accuracies.mean())
    return {
        "seed": seed,
        "n_folds": int(n_folds),
        "n_protocols": int(len(PROTOCOLS)),
        "n_probe_runs": int(len(accuracies)),
        "mean_accuracy": mean,
        "mean_accuracy_pct": 100.0 * mean,
        "std_accuracy": std,
        "chance_accuracy": float(seed_df["chance_accuracy"].mean()),
    }


def save_summary(
    output_dir: Path,
    fold_df: pd.DataFrame,
    seed_df: pd.DataFrame,
    args: argparse.Namespace,
    n_subjects: int,
    subjects: list[str],
    elapsed: float,
) -> dict:
    protocol_df = (
        fold_df.groupby("protocol")["accuracy"]
        .agg(["mean", "std", "count"])
        .reset_index()
        .rename(columns={"mean": "mean_accuracy", "std": "std_accuracy", "count": "n_runs"})
    )
    protocol_df["mean_accuracy_pct"] = 100.0 * protocol_df["mean_accuracy"]
    overall_mean = float(seed_df["mean_accuracy"].mean())
    overall_std = (
        float(seed_df["mean_accuracy"].std(ddof=1)) if len(seed_df) > 1 else 0.0
    )
    chance = float(fold_df["chance_accuracy"].mean())

    fold_df.to_csv(output_dir / "identity_probe_fold_metrics.csv", index=False)
    seed_df.to_csv(output_dir / "identity_probe_seed_summary.csv", index=False)
    protocol_df.to_csv(output_dir / "identity_probe_protocol_summary.csv", index=False)

    summary = {
        "experiment": "recording-level identity probe on frozen ADFNet features",
        "question": "How much identity information that generalizes across conditions "
                    "remains in the state-recognition representation?",
        "task_mode": TASK_MODE,
        "state_model_task_mode": args.checkpoint_task_mode,
        "probe_recordings": "all four conditions per subject (easy/hard x alert/sleepy)",
        "feature": args.feature,
        "feature_key": FEATURE_KEYS[args.feature],
        "seeds": [int(s) for s in args.seeds],
        "n_subjects_total": int(n_subjects),
        "n_train_subjects_per_fold": int(n_subjects - 1),
        "n_recordings_per_subject": 4,
        "n_recordings_per_fold": int(4 * (n_subjects - 1)),
        "n_train_recordings_per_protocol": int(2 * (n_subjects - 1)),
        "n_test_recordings_per_protocol": int(2 * (n_subjects - 1)),
        "protocols": [
            {
                "name": p.name,
                "train_condition": p.train_condition,
                "test_condition": p.test_condition,
            }
            for p in PROTOCOLS
        ],
        "probe": {
            "scaler": "StandardScaler fitted on probe-training recordings only",
            "classifier": "LogisticRegression(penalty='l2', C=1.0, "
                          "class_weight='balanced', max_iter=3000, solver='lbfgs')",
            "level": "recording (window features averaged within recording)",
        },
        "aggregation": "mean over 20 outer folds x 4 protocols within each seed, "
                       "then mean over seeds",
        "chance_accuracy": chance,
        "chance_accuracy_pct": 100.0 * chance,
        "mean_accuracy": overall_mean,
        "mean_accuracy_pct": 100.0 * overall_mean,
        "std_accuracy_across_seeds": overall_std,
        "std_accuracy_across_seeds_pct": 100.0 * overall_std,
        "per_protocol": {
            row["protocol"]: {
                "mean_accuracy": float(row["mean_accuracy"]),
                "mean_accuracy_pct": float(row["mean_accuracy_pct"]),
                "std_accuracy": float(row["std_accuracy"]) if pd.notna(row["std_accuracy"]) else 0.0,
                "n_runs": int(row["n_runs"]),
            }
            for _, row in protocol_df.iterrows()
        },
        "n_folds": int(fold_df["fold"].nunique()),
        "max_folds": args.max_folds,
        "subjects": subjects,
        "config_path": str(args.config),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "elapsed_seconds": round(elapsed, 1),
    }
    (output_dir / "identity_probe_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


def print_summary(summary: dict, seed_df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("  Recording-level identity probe (frozen ADFNet features)")
    print("=" * 78)
    print(f"  subjects: {summary['n_subjects_total']} "
          f"(LOSO train side: {summary['n_train_subjects_per_fold']} identities/fold)")
    print(f"  seeds:    {summary['seeds']}")
    print(f"  protocols:{', '.join(p['name'] for p in summary['protocols'])}")
    print(f"  chance:   {100 * summary['chance_accuracy']:.2f}%")
    print(f"  mean recording-level identity accuracy: "
          f"{100 * summary['mean_accuracy']:.2f}% "
          f"± {100 * summary['std_accuracy_across_seeds']:.2f}% (across seeds)")
    print("-" * 78)
    for _, row in seed_df.iterrows():
        print(f"  seed {int(row['seed'])}: {100 * row['mean_accuracy']:.2f}% "
              f"± {100 * row['std_accuracy']:.2f}% "
              f"({int(row['n_probe_runs'])} probe runs)")
    print("-" * 78)
    for name, stats in summary["per_protocol"].items():
        print(f"  {name:20s}: {100 * stats['mean_accuracy']:.2f}% "
              f"± {100 * stats['std_accuracy']:.2f}%")
    print("=" * 78 + "\n")


# ══════════════════════════════════════════════════════════════
# 主入口
# ══════════════════════════════════════════════════════════════

def resolve_run_dir(template: str, seed: int) -> Path:
    """解析 per-seed LOSO 目录；支持通配符并取最近修改的一个。"""
    pattern = template.format(seed=seed)
    if any(ch in pattern for ch in "*?["):
        matches = [Path(p) for p in glob.glob(pattern) if Path(p).is_dir()]
        if not matches:
            raise SystemExit(f"no run directory matches: {pattern}")
        matches.sort(key=lambda p: p.stat().st_mtime)
        if len(matches) > 1:
            print(
                f"[warn] {len(matches)} directories match '{pattern}'; "
                f"using most recent: {matches[-1]}",
                flush=True,
            )
        return matches[-1]
    return Path(pattern)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Recording-level identity linear probe on frozen ADFNet features",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46],
                   help="outer training seeds (default: 42 43 44 45 46)")
    p.add_argument("--output-dir", default="./outputs/identity_probe",
                   help="experiment directory (checkpoints + CSV/JSON summaries)")
    p.add_argument("--run-dir-template", default=None,
                   help="probe only: directory that contains the per-fold checkpoints "
                        "as '{fold}_{checkpoint-task-mode}/best.pt'. May contain '{seed}' "
                        "and glob wildcards (most recent match is used), e.g. "
                        "'outputs/loso_all_seed{seed}_*'. When given, state-model training "
                        "is skipped and checkpoints must exist.")
    p.add_argument("--retrain", action="store_true",
                   help="retrain state models even if checkpoints already exist")
    p.add_argument("--max-folds", type=int, default=None,
                   help="only use the first N outer folds (debug)")
    p.add_argument("--epochs", type=int, default=None,
                   help="override training.epochs (debug / faster sweeps)")
    p.add_argument("--device", default=None,
                   help="override training.device, e.g. cuda:0 or cpu")
    p.add_argument("--batch-size", type=int, default=None,
                   help="feature-extraction batch size (default: training.batch_size)")
    p.add_argument("--feature", choices=list(FEATURE_KEYS), default="fusion",
                   help="which frozen representation to probe (default: fusion)")
    p.add_argument("--checkpoint-task-mode", choices=["all", "easy", "hard"], default="all",
                   help="which task-mode checkpoint subdirectory to load. Default 'all' is "
                        "the intended protocol (state model trained on both tasks). 'easy'/"
                        "'hard' reuse a task-specific run and encode all four recordings with "
                        "that model; requires --run-dir-template and is a secondary analysis.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    started = time.time()
    cfg = load_config(args.config)

    test_subjects = (cfg.get("split") or {}).get("test_subjects", []) or []
    if test_subjects:
        raise SystemExit(
            "identity probe requires all subjects in LOSO: set split.test_subjects to []. "
            f"Got {test_subjects}."
        )

    sequences = filter_sequences_by_task(discover_sequences(cfg["data"]["root"]), TASK_MODE)
    if not sequences:
        raise SystemExit(f"No sequences found under {cfg['data']['root']}")
    subjects = validate_recordings(sequences)
    if len(subjects) != 20:
        print(
            f"[warn] expected 20 subjects for the 19-class protocol, found {len(subjects)}; "
            "chance level will follow the actual fold size.",
            flush=True,
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"Identity probe: {len(subjects)} subjects x 4 recordings, seeds={args.seeds}, "
        f"checkpoint_task_mode={args.checkpoint_task_mode}, feature={args.feature}, "
        f"output={output_dir}",
        flush=True,
    )
    if args.checkpoint_task_mode != "all" and not args.run_dir_template:
        raise SystemExit(
            "--checkpoint-task-mode easy|hard reuses an existing task-specific LOSO run; "
            "it requires --run-dir-template. Without it the script only trains the intended "
            "all-task state models."
        )
    if (
        args.run_dir_template
        and "{seed}" not in args.run_dir_template
        and len(args.seeds) > 1
    ):
        raise SystemExit(
            "--run-dir-template does not contain '{seed}' but multiple seeds were given; "
            "this would reuse the same checkpoints for every seed."
        )

    all_rows: list[dict] = []
    seed_rows: list[dict] = []

    for seed in args.seeds:
        seed_cfg = copy.deepcopy(cfg)
        seed_cfg["seed"] = int(seed)
        if args.device:
            seed_cfg["training"]["device"] = args.device
        if args.epochs is not None:
            seed_cfg["training"]["epochs"] = int(args.epochs)
        set_seed(int(seed))

        folds = loso_folds(sequences, test_subjects=())
        if args.max_folds is not None:
            folds = folds[: args.max_folds]
        if not folds:
            raise SystemExit("no LOSO folds selected")

        if args.run_dir_template:
            run_dir = resolve_run_dir(args.run_dir_template, seed)
            print(f"\n[seed {seed}] probing existing checkpoints under {run_dir}", flush=True)
        else:
            run_dir = output_dir / f"seed{seed}"
            print(f"\n[seed {seed}] state models under {run_dir}", flush=True)
            train_state_models(seed_cfg, folds, run_dir, args.device, args.retrain)

        for fold in folds:
            checkpoint_path = (
                run_dir / f"{fold.name}_{args.checkpoint_task_mode}" / "best.pt"
            )
            if not checkpoint_path.exists():
                raise SystemExit(
                    f"checkpoint not found: {checkpoint_path}\n"
                    "Train it first, or run without --run-dir-template so the script "
                    "trains missing all-task folds automatically."
                )
            print(f"  [probe] {fold.name}", flush=True)
            rows = probe_fold(
                seed_cfg,
                fold,
                checkpoint_path,
                seed,
                FEATURE_KEYS[args.feature],
                args.batch_size,
                args.device,
            )
            for row in rows:
                row["checkpoint_task_mode"] = args.checkpoint_task_mode
            all_rows.extend(rows)

        seed_df_partial = pd.DataFrame(all_rows)
        seed_rows.append(summarize_seed(seed_df_partial, seed, len(folds)))
        current = seed_rows[-1]
        print(
            f"  [seed {seed}] mean identity accuracy = "
            f"{100 * current['mean_accuracy']:.2f}% "
            f"(chance {100 * current['chance_accuracy']:.2f}%)",
            flush=True,
        )

    fold_df = pd.DataFrame(all_rows)
    seed_df = pd.DataFrame(seed_rows)
    summary = save_summary(
        output_dir, fold_df, seed_df, args, len(subjects), subjects,
        elapsed=time.time() - started,
    )
    print_summary(summary, seed_df)
    print(f"Results saved to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
