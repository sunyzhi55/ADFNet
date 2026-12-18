"""T4.1 跨任务状态迁移：用 easy-only / hard-only 状态模型评估跨任务状态识别。

作用
----
每个任务（easy / hard）各训练若干个 LOSO 状态模型（只用该任务的录像），
然后在同一留出被试的 **两种任务** 录像上评估：

- within：训练任务与测试任务相同（该任务上的状态识别，作为参照）；
- cross：训练任务与测试任务不同（跨任务迁移）。

输出窗口级与录像级指标，给出“跨任务掉点”的量。

输入
----
若干个 easy / hard 训练目录（由 ``shell/tier4_consequence.sh`` 运行
``run_loso.py --task-mode easy|hard`` 产生），每个目录内含
``loso_XX_easy/best.pt``（或 ``loso_XX_hard/best.pt``）：

- ``--model-run-dir``：可重复，格式 ``<task>:<run_dir>[:<label>]``，
  例如 ``easy:outputs/cross_task_models/easy_seed584201:e584201``。
  label 缺省时由目录名推断；多个运行按模型分别汇总。

输出（``--out``，默认 ``outputs/probe_audit/cross_task``）
----------------------------------------------------------
- ``cross_task_runs.csv``：每个 (模型运行, 模型任务, 评估任务, 折) 一行。
- ``cross_task_summary.csv``：按模型运行 × 模型任务 × 关系（within/cross）汇总。
- ``cross_task_model_means.csv``：每个模型运行四格均值（easy/hard 模型 × within/cross）。
- ``cross_task_by_model_task.csv``：按模型任务 × within/cross 汇总。
- ``cross_task_drop.csv``：每模型 within→cross 的掉点。
- ``cross_task_overall.csv``：全部留出被试预测合并后的窗口级 / 录像级指标。
- ``prediction_windows.csv``、``prediction_recordings.csv``：逐窗口 / 逐录像预测。
- ``summary.json`` / ``report.md``。

运行::

    python scripts/audit/t4_cross_task_transfer.py --config configs/default.yaml \
        --model-run-dir easy:outputs/cross_task_models/easy_seed584201 \
        --model-run-dir easy:outputs/cross_task_models/easy_seed913764 \
        --model-run-dir hard:outputs/cross_task_models/hard_seed718406 \
        --out outputs/probe_audit/cross_task
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import ensure_dir, markdown_table, write_csv, write_json  # noqa: E402

from data.factory import build_dataset  # noqa: E402
from data.io import discover_sequences, filter_sequences_by_task  # noqa: E402
from data.split import loso_folds  # noqa: E402
from training.metrics import binary_metrics  # noqa: E402
from training.trainer import (  # noqa: E402
    attach_checkpoint_distribution,
    attach_checkpoint_scaler,
    load_checkpoint_model,
)
from utils.config import load_config  # noqa: E402


def parse_model_run(value: str) -> tuple[str, Path, str]:
    """解析 ``<task>:<run_dir>[:<label>]``。

    路径中可能含 Windows 盘符的冒号；最后一个冒号之后不含分隔符时才当作 label。
    """
    parts = value.split(":")
    if len(parts) < 2:
        raise SystemExit(f"invalid --model-run-dir (expected <task>:<run_dir>[:<label>]): {value}")
    task = parts[0]
    if task not in ("easy", "hard"):
        raise SystemExit(f"invalid task in --model-run-dir: {task} ({value})")
    tail = parts[-1]
    if "\\" not in tail and "/" not in tail and len(parts) >= 3:
        label = tail
        run_dir = Path(":".join(parts[1:-1]))
    else:
        label = ""
        run_dir = Path(":".join(parts[1:]))
    return task, run_dir, label


def predict_dataset(model, dataset, device, batch_size: int, cfg: dict, gamma_reference):
    """前向一个数据集，返回 (labels, probs, paths)。"""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    labels: list[float] = []
    probs: list[float] = []
    paths: list[str] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            dist_stats = batch.get("dist_stats")
            if dist_stats is not None and dist_stats.numel() > 0:
                dist_stats = dist_stats.to(device, non_blocking=device.type == "cuda")
            else:
                dist_stats = None
            outputs = model(
                batch["adf"].to(device, non_blocking=device.type == "cuda"),
                dist_stats=dist_stats,
                gamma_reference=gamma_reference,
                dist_feature_window=int(cfg["distribution"]["feature_window"]),
            )
            labels.extend(batch["label"].reshape(-1).cpu().numpy().astype(float).tolist())
            probs.extend(torch.sigmoid(outputs["vigilance_logit"]).reshape(-1).cpu().numpy().tolist())
            paths.extend(str(p) for p in batch["path"])
    return np.asarray(labels), np.asarray(probs), paths


def recording_metrics(labels: np.ndarray, probs: np.ndarray, paths: list[str]) -> tuple[dict, pd.DataFrame]:
    """把窗口预测按录像平均，计算录像级指标。"""
    frame = pd.DataFrame({"path": paths, "label": labels, "prob": probs})
    grouped = frame.groupby("path", sort=False).agg(label=("label", "first"), prob=("prob", "mean")).reset_index()
    metrics = binary_metrics(grouped["label"].to_numpy(), grouped["prob"].to_numpy(), threshold=0.5)
    return metrics, grouped


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cross-task state transfer")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model-run-dir", action="append", required=True,
                        help="<task>:<run_dir>[:<label>]; repeat for each trained model")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--out", default="outputs/probe_audit/cross_task")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    sequences = filter_sequences_by_task(discover_sequences(cfg["data"]["root"]), "all")
    if not sequences:
        raise SystemExit(f"No sequences found under {cfg['data']['root']}")
    folds = loso_folds(sequences, test_subjects=())
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    out = ensure_dir(args.out)
    rows: list[dict] = []
    recording_frames: list[pd.DataFrame] = []
    win_frames: list[pd.DataFrame] = []
    model_runs = [parse_model_run(value) for value in args.model_run_dir]

    for model_index, (model_task, run_dir, label) in enumerate(model_runs):
        if not label:
            label = f"{model_task}_{run_dir.name}"
        if not run_dir.exists():
            print(f"[warn] run dir does not exist: {run_dir} (skipped)")
            continue
        processed = 0
        for fold in folds:
            checkpoint_path = run_dir / f"{fold.name}_{model_task}" / "best.pt"
            if not checkpoint_path.exists():
                print(f"[warn] missing checkpoint: {checkpoint_path}")
                continue
            model, device, saved_cfg, checkpoint = load_checkpoint_model(
                cfg, checkpoint_path, args.device,
            )
            for eval_task in ("easy", "hard"):
                eval_sequences = [seq for seq in fold.val if str(seq.task_type).lower() == eval_task]
                if not eval_sequences:
                    continue
                dataset = build_dataset(saved_cfg, eval_sequences, task_mode=eval_task)
                attach_checkpoint_scaler(dataset, checkpoint)
                gamma_reference = attach_checkpoint_distribution(
                    cfg, dataset, checkpoint, saved_cfg,
                )
                labels, probs, paths = predict_dataset(
                    model, dataset, device,
                    int(saved_cfg["training"]["batch_size"]),
                    saved_cfg, gamma_reference,
                )
                window_metrics = binary_metrics(labels, probs, float(saved_cfg["training"]["threshold"]))
                rec_metrics, rec_frame = recording_metrics(labels, probs, paths)
                relation = "within" if eval_task == model_task else "cross"
                rows.append(
                    {
                        "run_label": label,
                        "model_index": model_index,
                        "model_task": model_task,
                        "eval_task": eval_task,
                        "relation": relation,
                        "fold": fold.name,
                        "val_subject": ",".join(fold.val_subjects),
                        "n_windows": int(len(labels)),
                        "n_recordings": int(len(rec_frame)),
                        **{f"window_{key}": value for key, value in window_metrics.items()
                           if key in ("auc", "acc", "f1", "precision", "recall")},
                        **{f"recording_{key}": value for key, value in rec_metrics.items()
                           if key in ("auc", "acc", "f1", "precision", "recall")},
                    }
                )
                rec_frame["run_label"] = label
                rec_frame["model_task"] = model_task
                rec_frame["eval_task"] = eval_task
                rec_frame["relation"] = relation
                recording_frames.append(rec_frame)
                win_frames.append(
                    pd.DataFrame(
                        {"run_label": label, "model_task": model_task,
                         "eval_task": eval_task, "relation": relation,
                         "fold": fold.name, "path": paths,
                         "label": labels, "prob": probs}
                    )
                )
            processed += 1
        print(f"[{label}] model_task={model_task} folds={processed}/{len(folds)}")

    if not rows:
        raise SystemExit(
            "no cross-task results produced: check that --model-run-dir points to run_loso "
            "outputs containing '<fold>_<task>/best.pt' (e.g. outputs/cross_task_models/"
            "easy_seed584201/loso_01_easy/best.pt)"
        )

    runs = pd.DataFrame(rows)
    write_csv(out / "cross_task_runs.csv", runs)
    metrics_cols = [
        f"{level}_{metric}" for level in ("window", "recording")
        for metric in ("acc", "auc", "f1", "precision", "recall")
    ]
    summary = (
        runs.groupby(["run_label", "model_task", "eval_task", "relation"], sort=True)[metrics_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in summary.columns
    ]
    write_csv(out / "cross_task_summary.csv", summary)

    # 每个模型运行的四格均值
    model_means = (
        runs.groupby(["run_label", "model_task", "eval_task", "relation"], sort=True)[
            ["window_acc", "window_auc", "recording_acc", "recording_auc"]
        ]
        .mean()
        .reset_index()
    )
    write_csv(out / "cross_task_model_means.csv", model_means)

    # 按模型任务把 within / cross 两侧的结果合并对比
    by_task = (
        runs.groupby(["model_task", "relation"], sort=True)[
            ["window_acc", "window_auc", "recording_acc", "recording_auc"]
        ]
        .agg(["mean", "std", "count"])
        .reset_index()
    )
    by_task.columns = [
        "_".join(part for part in column if part) if isinstance(column, tuple) else column
        for column in by_task.columns
    ]
    write_csv(out / "cross_task_by_model_task.csv", by_task)

    # 掉点：同模型任务 within → cross 的变化（按 run_label 配对）
    drop_rows: list[dict] = []
    for run_label, group in runs.groupby("run_label", sort=True):
        within = group[group["relation"] == "within"]
        cross = group[group["relation"] == "cross"]
        if within.empty or cross.empty:
            continue
        drop_rows.append(
            {
                "run_label": run_label,
                "model_task": group["model_task"].iloc[0],
                "within_window_acc": float(within["window_acc"].mean()),
                "cross_window_acc": float(cross["window_acc"].mean()),
                "drop_window_acc": float(within["window_acc"].mean() - cross["window_acc"].mean()),
                "within_window_auc": float(within["window_auc"].mean()),
                "cross_window_auc": float(cross["window_auc"].mean()),
                "drop_window_auc": float(within["window_auc"].mean() - cross["window_auc"].mean()),
            }
        )
    drop = pd.DataFrame(drop_rows)
    if not drop.empty:
        write_csv(out / "cross_task_drop.csv", drop)

    # 把各折测试录像的预测合并，计算整体窗口级 / 录像级指标
    overall_rows: list[dict] = []
    if win_frames:
        wins = pd.concat(win_frames, ignore_index=True)
        recs = pd.concat(recording_frames, ignore_index=True)
        for (run_label, model_task, eval_task, relation), group in wins.groupby(
            ["run_label", "model_task", "eval_task", "relation"], sort=True
        ):
            window = binary_metrics(group["label"].to_numpy(), group["prob"].to_numpy(), 0.5)
            rec_group = recs[
                (recs["run_label"] == run_label)
                & (recs["eval_task"] == eval_task)
                & (recs["relation"] == relation)
            ]
            recording = binary_metrics(
                rec_group["label"].to_numpy(), rec_group["prob"].to_numpy(), 0.5
            )
            overall_rows.append(
                {
                    "run_label": run_label,
                    "model_task": model_task,
                    "eval_task": eval_task,
                    "relation": relation,
                    "n_windows": int(len(group)),
                    "n_recordings": int(len(rec_group)),
                    **{f"window_{k}": v for k, v in window.items()
                       if k in ("auc", "acc", "f1", "precision", "recall")},
                    **{f"recording_{k}": v for k, v in recording.items()
                       if k in ("auc", "acc", "f1", "precision", "recall")},
                }
            )
        write_csv(out / "prediction_windows.csv", wins)
        write_csv(out / "prediction_recordings.csv", recs)
    overall = pd.DataFrame(overall_rows)
    if not overall.empty:
        write_csv(out / "cross_task_overall.csv", overall)

    payload = {
        "n_model_runs": len(model_runs),
        "labels": [row["run_label"] for row in drop.to_dict(orient="records")] if not drop.empty else [],
        "by_model_task": by_task.to_dict(orient="records"),
        "drop": drop.to_dict(orient="records") if not drop.empty else [],
    }
    write_json(out / "summary.json", payload)

    lines = [
        "# T4.1 Cross-task state transfer",
        "",
        "easy 模型 only 训练于 easy 任务、hard 模型 only 训练于 hard 任务；",
        "within = 训练任务 = 评估任务；cross = 跨任务评估。",
        "",
        "## 按模型任务汇总（窗口级 / 录像级）",
        "",
        markdown_table(by_task),
        "",
        "## 每个模型运行的掉点",
        "",
        markdown_table(drop) if not drop.empty else "_(no paired within/cross results)_",
        "",
        "## 全部留出被试合并",
        "",
        markdown_table(overall) if not overall.empty else "_(none)_",
    ]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(by_task.to_string(index=False))
    print(f"[done] {out}")


if __name__ == "__main__":
    main()
