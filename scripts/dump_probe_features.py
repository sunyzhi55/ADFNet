"""把冻结模型的窗口级特征写成审计缓存（T0.2）。

作用
----
审计脚本不加载模型，只读本脚本写出的缓存。对每个 (种子, 折) 的 checkpoint，
按 checkpoint 保存的配置构建覆盖全部 80 条录像的数据集，前向所有窗口，把
窗口级表征、元数据与输入统计量写成一个 npz。

输入
----
- ``--run-dir-template``：训练输出目录，内含 ``loso_XX_<task-mode>/best.pt``；
  可含 ``{seed}``、``{family}`` 与通配符（取最新匹配）。
- ``--seeds``：要处理的种子。
- ``--checkpoint-task-mode``：checkpoint 子目录后缀；审计协议用 ``all``。
- ``--config``：用于取 ``data.root`` 与默认设备。

输出
----
``<out>[/<model-tag>]/seed<S>/loso_<XX>.npz``，``N`` 为该折全部 80 条录像的
窗口数：

- 元数据：``recording_id[N]``（jsonl 路径）、``subject_id[N]``、``task_type[N]``、
  ``label[N]``（状态标签，0=alert，1=sleepy）、``window_idx[N]``、
  ``window_start_frame[N]``；
- 表征：``fusion[N,192]``、``temp[N,128]``、``dist[N,64]``、``dist_stats[N,2]``、
  ``logit[N]``（未启用的分支写空数组）；
- 输入统计量：``raw_stats[N,K]`` 与 ``raw_stats_names[K]``；
- ``meta_json``：种子、折、模型标签、特征族、训练目标、该折留出被试
  ``heldout_subjects``、窗口参数、每条录像的窗口数 / 帧数 / 跳帧数。

闭集身份探针只用训练侧被试（19 人）的录像；留出被试的 4 条录像也在缓存里，
审计脚本按 ``heldout_subjects`` 过滤。命令见 ``docs/EXPERIMENTS.md``。
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from audit.windowstats import window_statistics  # noqa: E402
from data.factory import build_dataset, feature_family  # noqa: E402
from data.feature_families.common import read_index, recording_key  # noqa: E402
from data.io import discover_sequences, filter_sequences_by_task  # noqa: E402
from data.split import loso_folds  # noqa: E402
from training.trainer import (  # noqa: E402
    attach_checkpoint_distribution,
    attach_checkpoint_scaler,
    load_checkpoint_model,
)
from utils.config import load_config  # noqa: E402


def resolve_run_dir(template: str, seed: int, family: str | None) -> Path:
    """解析每个种子的运行目录；支持 ``{seed}`` / ``{family}`` 与通配符（取最新）。"""
    pattern = template.format(seed=int(seed), family=family or "")
    if any(ch in pattern for ch in "*?["):
        matches = [Path(p) for p in glob.glob(pattern) if Path(p).is_dir()]
        if not matches:
            raise SystemExit(f"no run directory matches: {pattern}")
        matches.sort(key=lambda p: p.stat().st_mtime)
        if len(matches) > 1:
            print(f"[warn] {len(matches)} directories match '{pattern}'; using {matches[-1]}")
        return matches[-1]
    return Path(pattern)


def _raw_stats(dataset, chunk: int = 64) -> tuple[np.ndarray, list[str]]:
    """每个窗口的未缩放输入统计量 ``[N, K]``。"""
    names: list[str] = []
    parts: list[np.ndarray] = []
    for start in range(0, len(dataset), chunk):
        stop = min(start + chunk, len(dataset))
        windows = np.stack([dataset.raw_window(i) for i in range(start, stop)], axis=0)
        stats, names = window_statistics(windows)
        parts.append(stats)
    return np.concatenate(parts, axis=0), names


def _recording_meta(dataset, sequences, feature_tables: Path, family: str | None) -> list[dict]:
    """录像级元数据：窗口数、帧数（来自特征表 index.json）、跳帧数。"""
    window_counts: dict[str, int] = {}
    for index in range(len(dataset)):
        key, _ = dataset.window_locator(index)
        window_counts[key] = window_counts.get(key, 0) + 1
    frame_info: dict[str, dict] = {}
    for name in filter(None, [family, "adf"]):
        index_path = feature_tables / name / "index.json"
        if not index_path.exists():
            continue
        for row in read_index(index_path).get("recordings", []):
            frame_info.setdefault(str(row["recording_id"]), row)
    rows = []
    for seq in sequences:
        key = recording_key(seq.subject_id, seq.task_type, seq.label)
        info = frame_info.get(key, {})
        rows.append(
            {
                "recording_id": str(seq.path),
                "recording_key": key,
                "subject_id": str(seq.subject_id),
                "task_type": str(seq.task_type).lower(),
                "label": int(seq.label),
                "n_windows": int(window_counts.get(key, 0)),
                "n_frames": info.get("n_frames"),
                "n_frame_gaps": info.get("n_frame_gaps"),
            }
        )
    return rows


@torch.no_grad()
def dump_fold(
    cfg: dict,
    fold,
    checkpoint_path: Path,
    sequences,
    output_path: Path,
    *,
    seed: int,
    model_tag: str,
    device_name: str | None,
    batch_size: int | None,
    feature_tables: Path,
) -> dict:
    """前向一个折的全部窗口并写出缓存；返回写入的 ``meta``。"""
    model, device, saved_cfg, checkpoint = load_checkpoint_model(
        cfg, checkpoint_path, device_name,
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    dump_cfg = copy.deepcopy(saved_cfg)
    dump_cfg.setdefault("data", {})["task_mode"] = "all"
    dump_cfg["data"]["target"] = "state"
    dataset = build_dataset(dump_cfg, sequences, task_mode="all")
    attach_checkpoint_scaler(dataset, checkpoint)
    gamma_reference = attach_checkpoint_distribution(cfg, dataset, checkpoint, saved_cfg)

    loader = DataLoader(
        dataset,
        batch_size=int(batch_size or saved_cfg["training"]["batch_size"]),
        shuffle=False,
        num_workers=0,
    )
    feature_batches: dict[str, list[np.ndarray]] = {
        "fusion": [], "temp": [], "dist": [], "dist_stats": [], "logit": [],
    }
    meta_rows: dict[str, list] = {
        "recording_id": [], "subject_id": [], "task_type": [],
        "label": [], "window_idx": [], "window_start_frame": [],
    }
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
            dist_feature_window=int(saved_cfg["distribution"]["feature_window"]),
        )
        for key, name in (
            ("fusion", "fusion_feature"),
            ("temp", "temp_feature"),
            ("dist", "dist_feature"),
        ):
            value = outputs.get(name)
            if value is not None:
                feature_batches[key].append(value.float().cpu().numpy())
        if dist_stats is not None:
            feature_batches["dist_stats"].append(dist_stats.float().cpu().numpy())
        feature_batches["logit"].append(
            outputs["vigilance_logit"].float().cpu().numpy().reshape(-1)
        )
        meta_rows["recording_id"].extend(str(p) for p in batch["path"])
        meta_rows["subject_id"].extend(str(s) for s in batch["subject_id"])
        meta_rows["task_type"].extend(str(t).lower() for t in batch["task_type"])
        state_label = batch.get("state_label")
        if state_label is None:
            state_label = batch["label"]
        meta_rows["label"].extend(state_label.reshape(-1).cpu().numpy().astype(int).tolist())
        meta_rows["window_idx"].extend(
            np.asarray(batch["window_idx"]).reshape(-1).astype(int).tolist()
        )
        meta_rows["window_start_frame"].extend(
            np.asarray(batch["window_start_frame"]).reshape(-1).astype(int).tolist()
        )

    n_windows = len(meta_rows["recording_id"])
    if n_windows != len(dataset):
        raise RuntimeError(f"{fold.name}: forwarded {n_windows} windows for {len(dataset)} samples")

    arrays: dict[str, np.ndarray] = {
        key: np.asarray(values) for key, values in meta_rows.items()
    }
    for key, parts in feature_batches.items():
        if parts:
            arrays[key] = np.concatenate(parts, axis=0).astype(np.float32)
    if "dist" not in arrays:
        arrays["dist"] = np.zeros((n_windows, 0), dtype=np.float32)
    if "dist_stats" not in arrays:
        arrays["dist_stats"] = np.zeros((n_windows, 0), dtype=np.float32)

    raw_stats, raw_names = _raw_stats(dataset)
    arrays["raw_stats"] = raw_stats
    arrays["raw_stats_names"] = np.asarray(raw_names, dtype=str)

    family = feature_family(saved_cfg)
    meta = {
        "seed": int(seed),
        "fold": fold.name.split("_", 1)[-1],
        "model_tag": model_tag,
        "family": family,
        "target": str((saved_cfg.get("data") or {}).get("target", "state")),
        "checkpoint": str(checkpoint_path),
        "heldout_subjects": [str(s) for s in fold.val_subjects],
        "n_windows": int(n_windows),
        "window_size": int((saved_cfg.get("data") or {}).get("window_size", 256)),
        "stride": int((saved_cfg.get("data") or {}).get("stride", 128)),
        "input_dim": int((saved_cfg.get("model") or {}).get("input_dim", 3)),
        "feature_names": {"raw_stats": raw_names},
        "recordings": _recording_meta(dataset, sequences, feature_tables, family),
        "created_at": datetime.now().isoformat(timespec="seconds"),
    }
    arrays["meta_json"] = np.array(json.dumps(meta, ensure_ascii=False))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    return meta


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dump window-level probe feature caches")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--run-dir-template", required=True,
                        help="directory holding '<fold>_<task-mode>/best.pt'; may contain "
                             "{seed}, {family} and glob wildcards")
    parser.add_argument("--families", nargs="+", default=None,
                        help="expand {family} in --run-dir-template / --model-tag")
    parser.add_argument("--model-tag", default=None,
                        help="cache subdirectory per model (may contain {family})")
    parser.add_argument("--checkpoint-task-mode", choices=["all", "easy", "hard"], default="all",
                        help="checkpoint subdirectory suffix '<fold>_<task-mode>'; the audit "
                             "protocol uses the all-task state model")
    parser.add_argument("--output-dir", default="outputs/probe_cache")
    parser.add_argument("--device", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--feature-tables", default="outputs/feature_tables",
                        help="only used to copy per-recording frame counts into meta_json")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    checkpoint_task_mode = args.checkpoint_task_mode
    sequences = filter_sequences_by_task(discover_sequences(cfg["data"]["root"]), "all")
    if not sequences:
        raise SystemExit(f"No sequences found under {cfg['data']['root']}")
    folds = loso_folds(sequences, test_subjects=())
    if args.max_folds is not None:
        folds = folds[: args.max_folds]

    feature_tables = Path(args.feature_tables)
    output_root = Path(args.output_dir)
    families = args.families or [None]

    started = time.time()
    written = 0
    for family in families:
        for seed in args.seeds:
            run_dir = resolve_run_dir(args.run_dir_template, seed, family)
            model_tag = args.model_tag.format(family=family or "") if args.model_tag else ""
            for fold in folds:
                checkpoint_path = run_dir / f"{fold.name}_{checkpoint_task_mode}" / "best.pt"
                if not checkpoint_path.exists():
                    raise SystemExit(f"checkpoint not found: {checkpoint_path}")
                target_dir = output_root / model_tag if model_tag else output_root
                output_path = target_dir / f"seed{seed}" / f"{fold.name}.npz"
                if output_path.exists() and not args.overwrite:
                    print(f"[skip] {output_path}")
                    continue
                meta = dump_fold(
                    cfg, fold, checkpoint_path, sequences, output_path,
                    seed=seed, model_tag=model_tag, device_name=args.device,
                    batch_size=args.batch_size, feature_tables=feature_tables,
                )
                written += 1
                print(
                    f"[dump] family={family or 'native'} seed={seed} fold={fold.name} "
                    f"windows={meta['n_windows']} -> {output_path}"
                )
    print(f"done: {written} cache files in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
