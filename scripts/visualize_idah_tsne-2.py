#!/usr/bin/env python
"""IDAH 身份解耦 T-SNE 可视化
==========================================
导师验收要求：提供特征空间可视化，证明 IDAH 确实混淆了身份识别器。

方法：
  1. 分别加载 Full / w/o IDAH / w/o GRL reversal 三种模型的 checkpoint
  2. 对同一数据集做前向推理，提取 fusion_feature
  3. t-SNE 降维后按 Subject ID 着色
  4. 预期：Full 模型特征中不同 ID 混合均匀（不可分）；
           w/o IDAH 特征按 ID 聚类分离

附加定量指标：
  - kNN Subject-ID 分类准确率（越低 → 身份解耦越彻底）
  - Silhouette Score（越低 → 身份聚类越弱）

用法：
  python scripts/probe_identity_tsne.py \
      --checkpoints full=outputs/full/best.pt no_idah=outputs/no_grl/best.pt \
      --config configs/default.yaml --task-mode hard

  # 也可指定多个 fold 的 checkpoint 取平均
  python scripts/probe_identity_tsne.py \
      --run-dirs full=outputs/full no_idah=outputs/ablation_no_grl \
      --config configs/default.yaml --task-mode hard

训练完成后，运行T-SNE可视化脚本，生成验收图和定量指标表格。示例命令：
python scripts/probe_identity_tsne.py \
    --checkpoints full=/data3/wangchangmiao/shenxy/Code/gaze/ADFNet/20260627/outputs_20260709_104240_ADFNet_Exp/loso_14_easy/best.pt \
                  no_grl_reversal=/data3/wangchangmiao/shenxy/Code/gaze/20260709_Ablation/outputs_20260724_233149_ablation_no_grl_reversal/loso_02_easy/best.pt \
                  no_idah=/data3/wangchangmiao/shenxy/Code/gaze/Ablation/outputs/ablation/no_grl/loso_easy_20260707_235406_ablation_no_grl/loso_18_easy/best.pt \
    --task-mode easy

CUDA_VISIBLE_DEVICES=6 ./run.sh > result_run_sh_0725.out &

CUDA_VISIBLE_DEVICES=6 python scripts/probe_identity_tsne.py \
    --checkpoints full=/data3/wangchangmiao/shenxy/Code/gaze/ADFNet/20260627/outputs_20260709_104240_ADFNet_Exp/loso_14_easy/best.pt \
                  no_grl_reversal=/data3/wangchangmiao/shenxy/Code/gaze/20260709_Ablation/outputs_20260724_233149_ablation_no_grl_reversal/loso_06_easy/best.pt \
                  no_idah=/data3/wangchangmiao/shenxy/Code/gaze/Ablation/outputs/ablation/no_grl/loso_easy_20260707_235406_ablation_no_grl/loso_18_easy/best.pt \
    --task-mode easy > result_probe_identity_0727.out &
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
from training.trainer import make_model, get_ablation
from models.distribution import ReferenceDistribution
from utils.config import load_config


# ═══════════════════════════════════════════════════════════
# 特征提取
# ═══════════════════════════════════════════════════════════

@torch.no_grad()
def extract_features(
    cfg: dict,
    dataset: ADFWindowDataset,
    checkpoint_path: str | Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """加载 checkpoint 并提取 fusion_feature。

    Returns:
        features: [N, D] 融合特征
        subject_ids: [N] 整数编码的 subject ID
        labels: [N] 疲劳标签 (0/1)
    """
    device = torch.device(cfg["training"].get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_cfg = checkpoint.get("config", cfg)
    model = make_model(saved_cfg).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    abl = get_ablation(saved_cfg)

    # 重建分布参考
    gamma_reference = None
    if abl["enable_gamma"] and "gamma_reference" in checkpoint:
        gamma_reference = ReferenceDistribution.from_checkpoint(checkpoint["gamma_reference"], cfg)
        normalizer = checkpoint.get("dist_stats_normalizer", {})
        dataset.attach_distribution_stats(
            gamma_reference,
            cfg["distribution"]["feature_window"],
            normalizer.get("mean"),
            normalizer.get("std"),
        )

    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=0)

    all_features = []
    all_subject_ids = []
    all_labels = []

    # 构建 subject_id -> int 映射
    subj_set = sorted({s.subject_id for s in dataset.samples})
    subj2int = {s: i for i, s in enumerate(subj_set)}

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
            grl_lambda=0.0,
        )
        all_features.append(outputs["fusion_feature"].cpu().numpy())
        all_labels.append(batch["label"].numpy().reshape(-1))

        # subject_id 可能是 list[str]
        sids = batch["subject_id"]
        if isinstance(sids, (list, tuple)):
            all_subject_ids.extend([subj2int[s] for s in sids])
        else:
            all_subject_ids.extend([subj2int[sids]])

    features = np.concatenate(all_features, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    subject_ids = np.array(all_subject_ids, dtype=np.int32)
    return features, subject_ids, labels


# ═══════════════════════════════════════════════════════════
# 定量探针指标
# ═══════════════════════════════════════════════════════════

def probe_metrics(features: np.ndarray, subject_ids: np.ndarray, k: int = 7) -> dict:
    """计算身份可分性的定量指标。

    - kNN accuracy: 用 kNN 从特征预测 Subject ID 的准确率（越低越解耦）
    - silhouette: 按 Subject ID 分组的轮廓系数（越低越混合）
    """
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler

    X = StandardScaler().fit_transform(features)
    n_subjects = len(np.unique(subject_ids))

    # kNN 5-fold CV accuracy
    n_splits = min(5, min(np.bincount(subject_ids)))
    if n_splits < 2:
        knn_acc = float("nan")
    else:
        knn = KNeighborsClassifier(n_neighbors=min(k, len(X) // n_subjects - 1))
        scores = cross_val_score(knn, X, subject_ids, cv=n_splits, scoring="accuracy")
        knn_acc = scores.mean()

    # Silhouette score（样本量大时抽样加速）
    if len(X) > 5000:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(X), 5000, replace=False)
        sil = silhouette_score(X[idx], subject_ids[idx])
    else:
        sil = silhouette_score(X, subject_ids)

    # 随机基线准确率
    chance = 1.0 / n_subjects

    return {
        "knn_subject_acc": knn_acc,
        "knn_chance": chance,
        "silhouette": sil,
        "n_subjects": n_subjects,
        "n_samples": len(X),
    }


# ═══════════════════════════════════════════════════════════
# 可视化
# ═══════════════════════════════════════════════════════════

def _strip_axes(ax, keep_legend: bool = True) -> None:
    """去除标题、坐标轴刻度与轴标签；保留图例与四边框。"""
    ax.set_title("")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(True)
    if not keep_legend and ax.get_legend() is not None:
        ax.get_legend().remove()


def plot_tsne_by_subject(
    features_dict: dict[str, np.ndarray],
    subject_ids: np.ndarray,
    labels: np.ndarray | None = None,
    output_dir: Path = Path("outputs/probe_identity"),
    perplexity: float = 30.0,
    max_samples: int = 6000,
) -> None:
    """对多个模型的特征做 t-SNE，按 Subject ID / Fatigue 着色，生成对比图。

    输出（全部去除标题与坐标轴刻度/标签，保留图例）：
      - tsne_by_subject_id.png      合并对比（按被试）
      - tsne_by_fatigue_label.png   合并对比（按疲劳）
      - tsne_subject_{model}.png    每个模型单独（按被试），共 n_models 张
      - tsne_fatigue_{model}.png    每个模型单独（按疲劳），共 n_models 张

    Args:
        features_dict: {model_name: features[N,D]}
        subject_ids: [N] 整数 subject ID（所有模型共享同一数据集）
        labels: [N] 疲劳标签（可选，用于第二行着色）
        output_dir: 输出目录
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE
    from sklearn.preprocessing import StandardScaler

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 10,
        "axes.linewidth": 0.8,
    })

    output_dir.mkdir(parents=True, exist_ok=True)
    model_names = list(features_dict.keys())
    n_models = len(model_names)

    # 抽样（大数据集加速 t-SNE）
    n_total = len(subject_ids)
    if n_total > max_samples:
        rng = np.random.default_rng(42)
        idx = rng.choice(n_total, max_samples, replace=False)
    else:
        idx = np.arange(n_total)

    subj_sub = subject_ids[idx]
    lab_sub = labels[idx] if labels is not None else None
    n_subjects = len(np.unique(subj_sub))
    cmap = plt.cm.get_cmap("tab20", n_subjects)

    # ── 预计算每个模型的 t-SNE 嵌入（只算一次，两种着色复用）──
    embeddings: dict[str, np.ndarray] = {}
    for name in model_names:
        feat = StandardScaler().fit_transform(features_dict[name][idx])
        perp = min(perplexity, len(feat) - 1)
        tsne = TSNE(n_components=2, perplexity=perp, random_state=42,
                    n_iter=1000, init="pca", learning_rate="auto")
        embeddings[name] = tsne.fit_transform(feat)

    def _scatter_subject(ax, emb: np.ndarray, s: int = 8) -> None:
        for sid in range(n_subjects):
            mask = subj_sub == sid
            ax.scatter(emb[mask, 0], emb[mask, 1], c=[cmap(sid)], s=s,
                       alpha=0.6, label=f"S{sid + 1:02d}")
        if n_subjects <= 20:
            ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=7,
                      markerscale=1.5, frameon=False, ncol=1)

    def _scatter_fatigue(ax, emb: np.ndarray, s: int = 8) -> None:
        for lab, color, lname in [(0, "#2196F3", "Alert"), (1, "#F44336", "Fatigue")]:
            mask = lab_sub == lab
            ax.scatter(emb[mask, 0], emb[mask, 1], c=color, s=s, alpha=0.6, label=lname)
        ax.legend(fontsize=9, frameon=False, loc="upper right")

    # ── 合并图1：按 Subject ID 着色（核心验收图）──
    fig, axes = plt.subplots(1, n_models, figsize=(5.5 * n_models, 5), squeeze=False)
    for col, name in enumerate(model_names):
        ax = axes[0, col]
        _scatter_subject(ax, embeddings[name])
        _strip_axes(ax)
    fig.tight_layout()
    out_path = output_dir / "tsne_by_subject_id.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")

    # ── 合并图2：按 Fatigue Label 着色（辅助对照）──
    if lab_sub is not None:
        fig2, axes2 = plt.subplots(1, n_models, figsize=(5.5 * n_models, 5), squeeze=False)
        for col, name in enumerate(model_names):
            ax = axes2[0, col]
            _scatter_fatigue(ax, embeddings[name])
            _strip_axes(ax)
        fig2.tight_layout()
        out_path2 = output_dir / "tsne_by_fatigue_label.png"
        fig2.savefig(out_path2, dpi=300, bbox_inches="tight")
        plt.close(fig2)
        print(f"[saved] {out_path2}")

    # ── 单独保存每个模型的 t-SNE 图（供 PPT 排版）──
    for name in model_names:
        safe_name = name.replace(" ", "_").replace("/", "_")
        emb = embeddings[name]

        # (a) 按被试着色
        fig_s, ax_s = plt.subplots(figsize=(5.5, 5))
        _scatter_subject(ax_s, emb, s=10)
        _strip_axes(ax_s)
        fig_s.tight_layout()
        out_s = output_dir / f"tsne_subject_{safe_name}.png"
        fig_s.savefig(out_s, dpi=300, bbox_inches="tight")
        plt.close(fig_s)
        print(f"[saved] {out_s}")

        # (b) 按疲劳着色
        if lab_sub is not None:
            fig_f, ax_f = plt.subplots(figsize=(5.5, 5))
            _scatter_fatigue(ax_f, emb, s=10)
            _strip_axes(ax_f)
            fig_f.tight_layout()
            out_f = output_dir / f"tsne_fatigue_{safe_name}.png"
            fig_f.savefig(out_f, dpi=300, bbox_inches="tight")
            plt.close(fig_f)
            print(f"[saved] {out_f}")


# ═══════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="IDAH Identity-Decoupling Probe Analysis (t-SNE + kNN)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--task-mode", choices=["all", "easy", "hard"], default=None)
    p.add_argument("--data-root", default=None, help="数据根目录（覆盖 config）")
    # 方式1：直接指定 checkpoint 路径（name=path 格式）
    p.add_argument("--checkpoints", nargs="+", default=None,
                   help="name=path 格式，如 full=outputs/full/best.pt no_idah=outputs/no_grl/best.pt")
    # 方式2：指定 run_dir，自动找 */best.pt 取第一个 fold
    p.add_argument("--run-dirs", nargs="+", default=None,
                   help="name=dir 格式，如 full=outputs/full no_idah=outputs/ablation_no_grl")
    p.add_argument("--output-dir", default="outputs/probe_identity")
    p.add_argument("--max-samples", type=int, default=6000, help="t-SNE 最大样本数")
    p.add_argument("--perplexity", type=float, default=30.0)
    p.add_argument("--knn-k", type=int, default=7)
    return p.parse_args()


def resolve_checkpoints(args) -> dict[str, Path]:
    """解析 checkpoint 路径，返回 {name: path}。"""
    ckpts: dict[str, Path] = {}
    if args.checkpoints:
        for item in args.checkpoints:
            name, path = item.split("=", 1)
            p = Path(path)
            if not p.exists():
                raise FileNotFoundError(f"Checkpoint not found: {p}")
            ckpts[name] = p
    elif args.run_dirs:
        for item in args.run_dirs:
            name, dir_path = item.split("=", 1)
            d = Path(dir_path)
            # 找第一个 fold 的 best.pt
            candidates = sorted(d.glob("*/best.pt"))
            if not candidates:
                # 也许 best.pt 直接在目录下
                direct = d / "best.pt"
                if direct.exists():
                    candidates = [direct]
            if not candidates:
                raise FileNotFoundError(f"No best.pt found under {d}")
            ckpts[name] = candidates[0]
            print(f"[info] {name}: using {candidates[0]}")
    else:
        raise SystemExit("Must specify --checkpoints or --run-dirs")
    return ckpts


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    task_mode = args.task_mode or cfg.get("data", {}).get("task_mode", "all")
    data_root = args.data_root or cfg["data"]["root"]

    # 构建数据集（所有模型共享同一数据）
    sequences = filter_sequences_by_task(discover_sequences(data_root), task_mode)
    ds_kwargs = dict(cfg["data"])
    ds_kwargs.pop("root", None)
    ds_kwargs.pop("task_mode", None)
    dataset = ADFWindowDataset(sequences=sequences, **ds_kwargs)
    print(f"[data] task_mode={task_mode}, windows={len(dataset)}, "
          f"subjects={len({s.subject_id for s in dataset.samples})}")

    # 解析 checkpoints
    ckpts = resolve_checkpoints(args)

    # 提取特征 + 计算探针指标
    features_dict: dict[str, np.ndarray] = {}
    subject_ids_ref: np.ndarray | None = None
    labels_ref: np.ndarray | None = None
    metrics_rows = []

    for name, ckpt_path in ckpts.items():
        print(f"\n[probe] Extracting features from: {name} ({ckpt_path})")
        features, subject_ids, labels = extract_features(cfg, dataset, ckpt_path)
        features_dict[name] = features
        if subject_ids_ref is None:
            subject_ids_ref = subject_ids
            labels_ref = labels

        m = probe_metrics(features, subject_ids, k=args.knn_k)
        m["model"] = name
        metrics_rows.append(m)
        print(f"  kNN Subject-ID Acc = {m['knn_subject_acc']:.3f} (chance={m['knn_chance']:.3f})")
        print(f"  Silhouette Score   = {m['silhouette']:.3f}")

    # 打印对比表
    print("\n" + "=" * 60)
    print(f"{'Model':<20} {'kNN Acc':>10} {'Chance':>10} {'Silhouette':>12}")
    print("-" * 60)
    for row in metrics_rows:
        print(f"{row['model']:<20} {row['knn_subject_acc']:>10.3f} {row['knn_chance']:>10.3f} {row['silhouette']:>12.3f}")
    print("=" * 60)
    print("解读：kNN Acc 越接近 Chance、Silhouette 越接近 0 → 身份解耦越彻底")

    # 保存指标 CSV
    import pandas as pd
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(metrics_rows).to_csv(output_dir / "probe_metrics.csv", index=False)
    print(f"\n[saved] {output_dir / 'probe_metrics.csv'}")

    # t-SNE 可视化
    print("\n[viz] Running t-SNE (this may take a minute)...")
    plot_tsne_by_subject(
        features_dict,
        subject_ids_ref,
        labels_ref,
        output_dir=output_dir,
        perplexity=args.perplexity,
        max_samples=args.max_samples,
    )
    print("\nDone. 验收图位于:", output_dir)


if __name__ == "__main__":
    main()
