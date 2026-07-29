#!/usr/bin/env python
"""IDAH 身份解耦 Z_fusion 的 t-SNE 对比可视化
==========================================
加载 LOSO 每个 fold 的最佳 checkpoint，仅提取该 fold 测试被试的 fusion_feature，
合并 20 个 fold 的特征后做 t-SNE，绘制 2-panel 对比图：
  - 左：w/o GRL Reversal（保留判别器但无梯度反转，特征仍编码身份）
  - 右：Full (with IDAH)（完整对抗解耦后的特征）
颜色编码：Subject ID / Fatigue State

用法：
  python scripts/visualize_idah_tsne.py \
      --full-dir /path/to/full_model/outputs_20260724_235124_ADFNet_Exp \
      --no-reversal-dir /path/to/no_grl_reversal_model/outputs_xxx \
      --config configs/default.yaml \
      --task-mode easy

  # 如果只有 full 模型，可以只画单面板：
  python scripts/visualize_idah_tsne.py \
      --full-dir /path/to/full_model \
      --config configs/default.yaml

CUDA_VISIBLE_DEVICES=7 nohup python scripts/visualize_idah_tsne.py \
    --full-dir /data3/wangchangmiao/shenxy/Code/gaze/ADFNet/20260627/outputs_20260709_104240_ADFNet_Exp \
    --no-reversal-dir /data3/wangchangmiao/shenxy/Code/gaze/20260709_Ablation/outputs_20260724_233149_ablation_no_grl_reversal \
    --config configs/default.yaml \
    --task-mode easy > result_tsne_idah_20260727.log &

CUDA_VISIBLE_DEVICES=7 ./run_20260726.sh > result_tsne_0726.out &
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.dataset import ADFWindowDataset
from data.io import discover_sequences, filter_sequences_by_task
from data.split import filter_by_subjects
from training.trainer import make_model, get_ablation
from models.distribution import ReferenceDistribution
from utils.config import load_config


# ═══════════════════════════════════════════════════════════
# 特征提取
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def extract_features_for_subject(
    cfg: dict,
    dataset: ADFWindowDataset,
    checkpoint_path: Path,
) -> np.ndarray:
    """加载 checkpoint，对 dataset 做前向推理，返回 fusion_feature [N, D]。"""
    device = torch.device(
        cfg["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu")
    )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_cfg = checkpoint.get("config", cfg)
    model = make_model(saved_cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    abl = get_ablation(saved_cfg)

    # 重建分布参考
    gamma_reference = None
    if abl["enable_gamma"] and "gamma_reference" in checkpoint:
        gamma_reference = ReferenceDistribution.from_checkpoint(
            checkpoint["gamma_reference"], cfg
        )
        normalizer = checkpoint.get("dist_stats_normalizer", {})
        dataset.attach_distribution_stats(
            gamma_reference,
            cfg["distribution"]["feature_window"],
            normalizer.get("mean"),
            normalizer.get("std"),
        )

    loader = DataLoader(
        dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=0,
    )

    all_features = []
    for batch in loader:
        dist_stats = batch.get("dist_stats")
        if dist_stats is not None and dist_stats.numel() > 0:
            dist_stats = dist_stats.to(device)
        else:
            dist_stats = None

        outputs = model(
            batch["adf"].to(device),
            dist_stats=dist_stats,
            gamma_reference=gamma_reference,
            dist_feature_window=cfg["distribution"]["feature_window"],
            grl_lambda=0.0,  # 推理时 GRL 无意义
        )
        all_features.append(outputs["fusion_feature"].cpu().numpy())

    return np.concatenate(all_features, axis=0)


def collect_loso_features(
    cfg: dict,
    run_dir: Path,
    sequences: list,
    task_mode: str,
    fold_pattern: str = "loso_{sid:02d}_{task}",
    ckpt_name: str = "best.pth",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """遍历 20 个 LOSO fold，每个 fold 只取测试被试数据提取特征。

    Returns:
        features: [N_total, D]
        subject_ids: [N_total] 整数编码
        labels: [N_total] 疲劳标签
    """
    ds_kwargs = dict(cfg["data"])
    ds_kwargs.pop("root", None)
    ds_kwargs.pop("task_mode", None)

    # 获取所有被试 ID
    all_subjects = sorted({seq.subject_id for seq in sequences})
    print(f"[info] Found {len(all_subjects)} subjects: {all_subjects}")

    all_features = []
    all_subject_ids = []
    all_labels = []
    subj2int = {s: i for i, s in enumerate(all_subjects)}

    task_str = task_mode if task_mode != "all" else "easy"  # fallback

    for sid_str in all_subjects:
        # 构建 fold 目录名
        try:
            sid_num = int(sid_str)
        except ValueError:
            sid_num = sid_str

        # 尝试多种命名模式
        fold_candidates = [
            run_dir / f"loso_{sid_num:02d}_{task_str}" if isinstance(sid_num, int) else run_dir / f"loso_{sid_str}_{task_str}",
            run_dir / f"loso_{sid_str}_{task_str}",
            run_dir / f"loso_{sid_num:02d}" if isinstance(sid_num, int) else run_dir / f"loso_{sid_str}",
            run_dir / f"fold_{sid_str}",
        ]

        fold_dir = None
        for candidate in fold_candidates:
            if candidate.exists():
                fold_dir = candidate
                break

        if fold_dir is None:
            print(f"  [WARN] No fold directory found for subject {sid_str}, skipping")
            continue

        # 找 checkpoint
        ckpt_path = fold_dir / ckpt_name
        if not ckpt_path.exists():
            ckpt_path = fold_dir / "best.pt"
        if not ckpt_path.exists():
            print(f"  [WARN] No best.pth/best.pt in {fold_dir}, skipping")
            continue

        # 构建该被试的数据集
        test_seqs = filter_by_subjects(sequences, [sid_str])
        if not test_seqs:
            print(f"  [WARN] No sequences for subject {sid_str}, skipping")
            continue

        dataset = ADFWindowDataset(sequences=test_seqs, **ds_kwargs)
        if len(dataset) == 0:
            print(f"  [WARN] Empty dataset for subject {sid_str}, skipping")
            continue

        # 提取特征
        features = extract_features_for_subject(cfg, dataset, ckpt_path)
        labels = np.array([s.label for s in dataset.samples], dtype=np.int32)

        all_features.append(features)
        all_subject_ids.append(np.full(len(dataset), subj2int[sid_str], dtype=np.int32))
        all_labels.append(labels)

        print(f"  [fold {sid_str}] windows={len(dataset)}, feat_dim={features.shape[1]}, "
              f"alert={int((labels==0).sum())}, fatigue={int((labels==1).sum())}")

    if not all_features:
        raise RuntimeError("No features extracted from any fold!")

    features_all = np.concatenate(all_features, axis=0)
    subject_ids_all = np.concatenate(all_subject_ids, axis=0)
    labels_all = np.concatenate(all_labels, axis=0)

    print(f"\n[summary] Total windows={len(features_all)}, "
          f"subjects={len(np.unique(subject_ids_all))}, "
          f"feat_dim={features_all.shape[1]}")
    return features_all, subject_ids_all, labels_all


# ═══════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════

def run_tsne(features: np.ndarray, perplexity: float = 30.0, seed: int = 42) -> np.ndarray:
    """标准化 + t-SNE 降维。"""
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(features)
    perp = min(perplexity, len(X) - 1)
    tsne = TSNE(
        n_components=2,
        perplexity=perp,
        random_state=seed,
        n_iter=1000,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(X)


def _strip_axes(ax) -> None:
    """去除标题、坐标轴刻度与轴标签；保留图例与四边框。"""
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)


def plot_2panel(
    emb_full: np.ndarray,
    emb_no_reversal: np.ndarray | None,
    subject_ids: np.ndarray,
    labels: np.ndarray,
    output_dir: Path,
    color_by: str = "subject",  # "subject" or "fatigue"
) -> None:
    """绘制 2-panel（或单 panel）t-SNE 图。

    左面板：no_grl_reversal（保留判别器但无梯度反转，特征仍编码身份）
    右面板：full（完整 IDAH，对抗解耦后的特征）
    所有图去除标题与坐标轴刻度/标签，保留图例。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 10,
        "axes.linewidth": 0.8,
    })

    n_panels = 2 if emb_no_reversal is not None else 1
    fig, axes = plt.subplots(1, n_panels, figsize=(5.5 * n_panels, 5), squeeze=False)

    n_subjects = len(np.unique(subject_ids))
    cmap_subj = plt.cm.get_cmap("tab20", n_subjects)

    # (显示标题, 文件名标识, embedding)
    panels: list[tuple[str, str, np.ndarray]] = []
    if emb_no_reversal is not None:
        panels.append(("w/o GRL Reversal", "no_grl_reversal", emb_no_reversal))
    panels.append(("Full (with IDAH)", "full", emb_full))

    def _draw(ax, emb: np.ndarray, s: int) -> None:
        if color_by == "subject":
            for sid in range(n_subjects):
                mask = subject_ids == sid
                ax.scatter(
                    emb[mask, 0], emb[mask, 1],
                    c=[cmap_subj(sid)], s=s, alpha=0.6, label=f"S{sid + 1:02d}",
                )
            if n_subjects <= 20:
                ax.legend(
                    loc="center left", bbox_to_anchor=(1.02, 0.5),
                    fontsize=7, markerscale=1.8, frameon=False, ncol=1,
                )
        else:  # fatigue
            colors = {0: "#2196F3", 1: "#F44336"}
            names = {0: "Alert", 1: "Fatigue"}
            for lab in [0, 1]:
                mask = labels == lab
                ax.scatter(
                    emb[mask, 0], emb[mask, 1],
                    c=colors[lab], s=s, alpha=0.6, label=names[lab],
                )
            ax.legend(fontsize=9, frameon=False, loc="upper right")

    for col, (_title, _key, emb) in enumerate(panels):
        _draw(axes[0, col], emb, s=8)
        _strip_axes(axes[0, col])

    fig.tight_layout()
    suffix = "subject" if color_by == "subject" else "fatigue"
    out_path = output_dir / f"idah_tsne_{suffix}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")

    # 单独保存每个 panel（供 PPT 排版）
    for _title, key, emb in panels:
        fig_s, ax_s = plt.subplots(figsize=(5.5, 5))
        _draw(ax_s, emb, s=10)
        _strip_axes(ax_s)
        fig_s.tight_layout()
        out_s = output_dir / f"idah_tsne_{suffix}_{key}.png"
        fig_s.savefig(out_s, dpi=300, bbox_inches="tight")
        plt.close(fig_s)
        print(f"[saved] {out_s}")


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="IDAH t-SNE: per-fold test-subject Z_fusion features "
                    "(Full model with IDAH vs no-GRL-reversal ablation)"
    )
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--task-mode", choices=["all", "easy", "hard"], default=None)
    p.add_argument("--data-root", default=None)
    p.add_argument(
        "--full-dir", required=True,
        help="完整模型（含 IDAH 对抗解耦）的 LOSO 输出目录",
    )
    p.add_argument(
        "--no-reversal-dir", default=None,
        help="无梯度反转消融（保留判别器但 λ=0）的 LOSO 输出目录；不提供则只画 Full",
    )
    p.add_argument("--ckpt-name", default="best.pth", help="checkpoint 文件名")
    p.add_argument("--output-dir", default="outputs/idah_tsne")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    task_mode = args.task_mode or cfg.get("data", {}).get("task_mode", "all")
    data_root = args.data_root or cfg["data"]["root"]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 构建序列列表
    sequences = filter_sequences_by_task(discover_sequences(data_root), task_mode)
    print(f"[data] root={data_root}, task_mode={task_mode}, sequences={len(sequences)}")

    # ── Full model (with IDAH) ──
    print(f"\n{'='*60}")
    print(f"[Full / with IDAH] Loading from: {args.full_dir}")
    print(f"{'='*60}")
    feat_full, subj_full, lab_full = collect_loso_features(
        cfg, Path(args.full_dir), sequences, task_mode, ckpt_name=args.ckpt_name,
    )

    # ── no-GRL-reversal ablation (optional) ──
    feat_no_reversal = None
    if args.no_reversal_dir:
        print(f"\n{'='*60}")
        print(f"[w/o GRL Reversal] Loading from: {args.no_reversal_dir}")
        print(f"{'='*60}")
        feat_no_reversal, subj_nr, lab_nr = collect_loso_features(
            cfg, Path(args.no_reversal_dir), sequences, task_mode, ckpt_name=args.ckpt_name,
        )
        # 验证对齐
        assert np.array_equal(subj_full, subj_nr), "Subject ordering mismatch!"
        assert np.array_equal(lab_full, lab_nr), "Label ordering mismatch!"

    # ── t-SNE ──
    print(f"\n[viz] Running t-SNE (seed={args.seed}, perplexity={args.perplexity})...")
    emb_full = run_tsne(feat_full, args.perplexity, args.seed)
    emb_no_reversal = (
        run_tsne(feat_no_reversal, args.perplexity, args.seed)
        if feat_no_reversal is not None else None
    )

    # ── 绘图 ──
    print("\n[viz] Plotting (colored by Subject ID)...")
    plot_2panel(emb_full, emb_no_reversal, subj_full, lab_full, output_dir, color_by="subject")

    print("[viz] Plotting (colored by Fatigue State)...")
    plot_2panel(emb_full, emb_no_reversal, subj_full, lab_full, output_dir, color_by="fatigue")

    # ── 定量指标 ──
    print(f"\n{'='*60}")
    print("[probe] Quantitative identity separability:")
    print(f"{'='*60}")
    from scripts.probe_identity_tsne import probe_metrics

    m_full = probe_metrics(feat_full, subj_full)
    print(f"  Full (with IDAH):   kNN_acc={m_full['knn_subject_acc']:.3f} "
          f"(chance={m_full['knn_chance']:.3f}), silhouette={m_full['silhouette']:.3f}")

    if feat_no_reversal is not None:
        m_nr = probe_metrics(feat_no_reversal, subj_nr)
        print(f"  w/o GRL Reversal:   kNN_acc={m_nr['knn_subject_acc']:.3f} "
              f"(chance={m_nr['knn_chance']:.3f}), silhouette={m_nr['silhouette']:.3f}")

    print(f"\nDone. Output: {output_dir}")


if __name__ == "__main__":
    main()
