from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from utils.basic import get_optimizer, get_scheduler

from data.dataset import ADFWindowDataset, collect_alert_distances
from data.gaipat_dataset import GaipatWindowDataset, collect_gaipat_alert_distances
from models.adfnet import ADFNet
from models.distribution import GammaReference, ReferenceDistribution
from training.losses import ADFNetLoss, get_grl_lambda, grl_lambda_schedule
from training.metrics import binary_metrics


class EarlyStopping:
    def __init__(
        self,
        monitor: str = "val_auc",
        mode: str = "max",
        patience: int = 8,
        min_delta: float = 1.0e-4,
        enabled: bool = True,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("early_stopping.mode must be 'max' or 'min'")
        if patience < 1:
            raise ValueError("early_stopping.patience must be >= 1")
        self.monitor = monitor
        self.mode = mode
        self.patience = patience
        self.min_delta = min_delta
        self.enabled = enabled
        self.best: float | None = None
        self.bad_epochs = 0
        self.should_stop = False

    def step(self, metrics: dict[str, float]) -> bool:
        current = metrics.get(self.monitor)
        if current is None:
            raise KeyError(f"Early stopping monitor '{self.monitor}' was not found in epoch metrics")
        if current != current:
            if self.enabled:
                self.bad_epochs += 1
                self.should_stop = self.bad_epochs >= self.patience
            return False

        if self.best is None:
            self.best = current
            self.bad_epochs = 0
            return True

        if self.mode == "max":
            improved = current > self.best + self.min_delta
        else:
            improved = current < self.best - self.min_delta
        if improved:
            self.best = current
            self.bad_epochs = 0
            return True

        if self.enabled:
            self.bad_epochs += 1
            self.should_stop = self.bad_epochs >= self.patience
        return False


class BestEpochTracker:
    def __init__(
        self,
        monitor: str = "val_auc",
        mode: str = "max",
        min_delta: float = 0.0,
    ) -> None:
        if mode not in {"max", "min"}:
            raise ValueError("result_selection.mode must be 'max' or 'min'")
        self.monitor = monitor
        self.mode = mode
        self.min_delta = min_delta
        self.best_value: float | None = None
        self.best_row: dict | None = None
        self.fallback_row: dict | None = None

    def step(self, row: dict) -> bool:
        if self.fallback_row is None:
            self.fallback_row = dict(row)
        current = row.get(self.monitor)
        if current is None:
            raise KeyError(f"Result selection monitor '{self.monitor}' was not found in epoch metrics")
        if current != current:
            return False
        current = float(current)
        if self.best_value is None:
            self.best_value = current
            self.best_row = dict(row)
            return True
        if self.mode == "max":
            improved = current > self.best_value + self.min_delta
        else:
            improved = current < self.best_value - self.min_delta
        if improved:
            self.best_value = current
            self.best_row = dict(row)
            return True
        return False

    def result(self) -> dict:
        return dict(self.best_row or self.fallback_row or {})


def result_selection_from_config(cfg: dict) -> dict:
    early_cfg = cfg["training"].get("early_stopping", {})
    selection_cfg = cfg["training"].get("result_selection", {})
    return {
        "monitor": selection_cfg.get("monitor", early_cfg.get("monitor", "val_auc")),
        "mode": selection_cfg.get("mode", early_cfg.get("mode", "max")),
        "min_delta": selection_cfg.get("min_delta", 0.0),
    }


def selected_metrics_from_row(row: dict, monitor: str, mode: str) -> dict:
    selected = {
        "best_epoch": row.get("epoch"),
        "selection_monitor": monitor,
        "selection_mode": mode,
        "selection_value": row.get(monitor),
    }
    selected.update({k: v for k, v in row.items() if k.startswith(("train_", "val_"))})
    return selected


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def get_ablation(cfg: dict) -> dict:
    """从 config 读取消融配置，缺失键用默认值（全部启用）补全。"""
    from models.adfnet import _parse_ablation
    return _parse_ablation(cfg.get("ablation"))


def self_calibration_fraction(cfg: dict) -> float | None:
    """当消融配置启用 per-subject 自标定时，返回标定帧比例；否则 None。

    运行脚本据此给 ADFWindowDataset 传 self_calibration_fraction，
    使 alert 视频前 B 帧只作标定源、不进入任何窗口。
    """
    abl = get_ablation(cfg)
    if abl["enable_gamma"] and not abl.get("enable_group_prior", True):
        return float(abl.get("group_prior_fraction", 0.1))
    return None


def build_gamma_reference(
    train_dataset,
    cfg: dict,
    seed: int,
    enable_soft_dtw: bool = True,
    reference_distribution: str = "gamma",
    *,
    n_subjects_limit: int | None = None,
    sampling_rep: int = 0,
    enable_mean_log_likelihood: bool = True,
    enable_wasserstein: bool = True,
) -> ReferenceDistribution:
    """构建群体参考分布（group prior）：用训练集所有 alert 样本的 drift 拟合。

    n_subjects_limit 非空时（group prior 人数实验）：从训练被试中随机抽 N 人，
    仅用他们的 alert 数据拟合。抽样种子 = (seed, sampling_rep)，同一 rep 可复现，
    不同 rep 得到不同被试子集（多次抽样取均值用）。
    """
    subject_subset: set[str] | None = None
    if n_subjects_limit is not None:
        all_subjects = sorted({sample.subject_id for sample in train_dataset.samples})
        n = int(n_subjects_limit)
        if n < 1:
            raise ValueError(f"group_prior_n_subjects must be >= 1; got {n}")
        if n < len(all_subjects):
            rng = np.random.default_rng([seed, int(sampling_rep)])
            chosen = rng.choice(np.asarray(all_subjects, dtype=object), size=n, replace=False)
            subject_subset = {str(sid) for sid in chosen}

    if isinstance(train_dataset, GaipatWindowDataset):
        distances = collect_gaipat_alert_distances(train_dataset, subjects=subject_subset)
    else:
        distances = collect_alert_distances(train_dataset, subjects=subject_subset)
    return ReferenceDistribution.fit(
        distances,
        dist_type=reference_distribution,
        reference_sample_count=cfg["distribution"]["reference_samples"],
        eps=cfg["distribution"]["eps"],
        soft_dtw_gamma=cfg["distribution"]["soft_dtw_gamma"],
        soft_dtw_reference_samples=cfg["distribution"].get("soft_dtw_reference_samples", 64),
        seed=seed,
        enable_soft_dtw=enable_soft_dtw,
        enable_mean_log_likelihood=enable_mean_log_likelihood,
        enable_wasserstein=enable_wasserstein,
    )


def fit_reference(
    distances: np.ndarray,
    cfg: dict,
    seed: int,
    *,
    reference_distribution: str = "gamma",
    enable_soft_dtw: bool = True,
    enable_mean_log_likelihood: bool = True,
    enable_wasserstein: bool = True,
) -> ReferenceDistribution:
    return ReferenceDistribution.fit(
        distances,
        dist_type=reference_distribution,
        reference_sample_count=cfg["distribution"]["reference_samples"],
        eps=cfg["distribution"]["eps"],
        soft_dtw_gamma=cfg["distribution"]["soft_dtw_gamma"],
        soft_dtw_reference_samples=cfg["distribution"].get("soft_dtw_reference_samples", 64),
        seed=seed,
        enable_soft_dtw=enable_soft_dtw,
        enable_mean_log_likelihood=enable_mean_log_likelihood,
        enable_wasserstein=enable_wasserstein,
    )


def build_subject_references(
    datasets,
    cfg: dict,
    seed: int,
    *,
    reference_distribution: str = "gamma",
    enable_soft_dtw: bool = True,
    enable_mean_log_likelihood: bool = True,
    enable_wasserstein: bool = True,
) -> dict[str, ReferenceDistribution]:
    """Self-calibration（w/o group prior）：每个被试用自己的标定帧拟合参考分布。

    标定源 = 各被试 alert 视频前 group_prior_fraction 比例的帧（帧级切分，
    由 ADFWindowDataset(self_calibration_fraction=...) 在建集时预留，
    标定帧不进入任何训练/测试窗口）。train 与 val 被试都各自标定，
    因此 LOSO / KFold 下每个被试都有且仅有一个属于自己的参考分布。

    仅支持 FatigueGuard：GAIPAT 每条 trial 只有 256 帧（=1 个窗口），
    帧级切分后无剩余帧可切窗。
    """
    merged: dict[str, np.ndarray] = {}
    for ds in datasets:
        if isinstance(ds, GaipatWindowDataset):
            raise NotImplementedError(
                "self-calibration (enable_group_prior=false) is FatigueGuard-only: "
                "GAIPAT trials are 256 frames (=1 window) and frame-level calibration "
                "would leave no frames for testing"
            )
        calibration = getattr(ds, "calibration_distances", None)
        if not calibration:
            raise ValueError(
                "dataset carries no calibration distances; construct ADFWindowDataset with "
                "self_calibration_fraction=<group_prior_fraction> when enable_group_prior=false"
            )
        merged.update(calibration)
    return {
        sid: fit_reference(
            distances,
            cfg,
            seed,
            reference_distribution=reference_distribution,
            enable_soft_dtw=enable_soft_dtw,
            enable_mean_log_likelihood=enable_mean_log_likelihood,
            enable_wasserstein=enable_wasserstein,
        )
        for sid, distances in sorted(merged.items())
    }


def make_model(cfg: dict, n_subjects: int | None = None) -> ADFNet:
    model_cfg = dict(cfg["model"])
    if n_subjects is not None:
        model_cfg["n_subjects"] = n_subjects
    # 把 ablation 配置透传到 ADFNet
    if "ablation" in cfg:
        model_cfg["ablation"] = cfg["ablation"]
    return ADFNet(**model_cfg)


def build_subject_mapping(train_dataset) -> dict[str, int]:
    """从训练 fold 构造 subject_id -> 整数标签映射（按 id 排序，保证可复现）。"""
    subjects = sorted({sample.subject_id for sample in train_dataset.samples})
    return {sid: idx for idx, sid in enumerate(subjects)}


def grl_cfg(cfg: dict) -> dict:
    defaults = {"enabled": True, "max_lambda": 1.0, "warmup_epochs": 0,
                "loss_weight": 1.0, "schedule_slope": 10.0}
    defaults.update(cfg.get("grl", {}))
    return defaults


def run_epoch(
    epoch: int,
    model: ADFNet,
    loader: DataLoader,
    gamma_reference: GammaReference | None,
    criterion: ADFNetLoss,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    grl_lambda: float,
    dist_feature_window: int,
    threshold: float,
    grad_clip_norm: float | None = None,
) -> tuple[dict[str, float], float]:
    is_train = optimizer is not None
    model.train(is_train)
    labels: list[float] = []
    probs: list[float] = []
    subj_preds: list[int] = []
    subj_targets: list[int] = []
    total_loss = 0.0
    total_adv_ce = 0.0
    steps = 0
    pbar = tqdm(loader, desc=f"Epoch {epoch} [{'Train' if is_train else 'Val'}]", leave=False)
    for batch in pbar:
        use_non_blocking = device.type == "cuda"
        adf = batch["adf"].to(device, non_blocking=use_non_blocking)
        y = batch["label"].to(device, non_blocking=use_non_blocking)
        subject_ids = batch["subject_label"].to(device, non_blocking=use_non_blocking)
        dist_stats = batch.get("dist_stats")
        if dist_stats is not None and dist_stats.numel() > 0:
            dist_stats = dist_stats.to(device, non_blocking=use_non_blocking)
        else:
            dist_stats = None
        with torch.set_grad_enabled(is_train):
            outputs = model(
                adf,
                dist_stats=dist_stats,
                gamma_reference=gamma_reference,
                dist_feature_window=dist_feature_window,
                grl_lambda=grl_lambda,
            )
            losses = criterion(outputs, y, subject_ids)
            if is_train:
                if not torch.isfinite(losses["loss"]):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                optimizer.zero_grad(set_to_none=True)
                losses["loss"].backward()
                if grad_clip_norm is not None and grad_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip_norm)
                optimizer.step()
                if scheduler and isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
                    scheduler.step()
                current_lr = optimizer.param_groups[0]['lr']
                pbar.set_postfix({
                    "loss": f"{losses['loss'].item():.4f}",
                    "adv": f"{float(losses['adv_ce']):.4f}",
                    "λ": f"{grl_lambda:.3f}",
                    "LR": f"{current_lr:.6f}",
                })
        if torch.isfinite(losses["loss"]):
            total_loss += float(losses["loss"].detach().cpu())
            total_adv_ce += float(losses["adv_ce"].detach().cpu())
            steps += 1
        labels.extend(y.detach().cpu().numpy().reshape(-1).tolist())
        probs.extend(torch.sigmoid(outputs["vigilance_logit"]).detach().cpu().numpy().reshape(-1).tolist())
        sid_arr = subject_ids.detach().cpu().numpy().reshape(-1)
        valid = sid_arr >= 0
        if valid.any():
            pred = outputs["subject_logit"].argmax(dim=-1).detach().cpu().numpy().reshape(-1)
            subj_preds.extend(pred[valid].tolist())
            subj_targets.extend(sid_arr[valid].tolist())
    metrics = binary_metrics(labels, probs, threshold)
    metrics["adv_ce"] = total_adv_ce / max(steps, 1)
    metrics["subject_acc"] = (
        float((np.asarray(subj_preds) == np.asarray(subj_targets)).mean())
        if subj_preds else float("nan")
    )
    return metrics, total_loss / max(steps, 1)


def train_fold(
    cfg: dict,
    train_dataset,
    val_dataset,
    fold_name: str = "default",
    lambda_schedule: str = "sigmoid",
    include_val_subjects: bool = False,
) -> dict[str, float]:
    output_dir = Path(cfg["training"]["output_dir"]) / fold_name
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(cfg["training"]["device"])

    abl = get_ablation(cfg)

    # ── 参考分布（仅当分布分支启用且至少一个分布特征开启时构建） ──
    # group prior 模式：单个群体参考分布；self-calibration 模式：每个被试一个参考分布
    gamma_reference: GammaReference | None = None
    subject_references: dict[str, ReferenceDistribution] | None = None
    dist_stats_mean: np.ndarray | None = None
    dist_stats_std: np.ndarray | None = None

    n_dist_feats = (
        int(abl.get("enable_mean_log_likelihood", True))
        + int(abl.get("enable_wasserstein", True))
        + int(abl.get("enable_soft_dtw", True))
    )
    if abl["enable_gamma"] and n_dist_feats > 0:
        dist_kwargs = dict(
            reference_distribution=abl.get("reference_distribution", "gamma"),
            enable_soft_dtw=abl["enable_soft_dtw"],
            enable_mean_log_likelihood=abl.get("enable_mean_log_likelihood", True),
            enable_wasserstein=abl.get("enable_wasserstein", True),
        )
        feature_window = cfg["distribution"]["feature_window"]
        if abl.get("enable_group_prior", True):
            gamma_reference = build_gamma_reference(
                train_dataset, cfg, cfg["seed"],
                n_subjects_limit=abl.get("group_prior_n_subjects"),
                sampling_rep=abl.get("group_prior_rep", 0),
                **dist_kwargs,
            )
            dist_stats_mean, dist_stats_std = train_dataset.attach_distribution_stats(
                gamma_reference, feature_window,
            )
            val_dataset.attach_distribution_stats(
                gamma_reference, feature_window, dist_stats_mean, dist_stats_std,
            )
        else:
            subject_references = build_subject_references(
                [train_dataset, val_dataset], cfg, cfg["seed"], **dist_kwargs,
            )
            dist_stats_mean, dist_stats_std = train_dataset.attach_distribution_stats_per_subject(
                subject_references, feature_window,
            )
            val_dataset.attach_distribution_stats_per_subject(
                subject_references, feature_window, dist_stats_mean, dist_stats_std,
            )

    # ── GRL 对抗目标映射（仅当 GRL 启用时构建） ──
    subject_mapping: dict[str, int] | None = None
    if abl["enable_grl"]:
        if include_val_subjects:
            # 包含 val 被试：使 val_subject_acc 可计算（判别器输出维度覆盖所有被试）
            all_subjects = sorted(
                {s.subject_id for s in train_dataset.samples}
                | {s.subject_id for s in val_dataset.samples}
            )
            subject_mapping = {sid: idx for idx, sid in enumerate(all_subjects)}
        else:
            subject_mapping = build_subject_mapping(train_dataset)
        train_dataset.attach_subject_labels(subject_mapping)
        val_dataset.attach_subject_labels(subject_mapping)
        cfg["model"]["n_subjects"] = len(subject_mapping)
    else:
        # GRL 禁用时对抗项不生效，subject_mapping 保持 None
        cfg["model"]["n_subjects"] = 1  # 占位，模型不会创建判别器

    grl = grl_cfg(cfg)
    # 消融：GRL 整体禁用时强制 λ=0 且 loss_weight=0
    if not abl["enable_grl"]:
        grl["enabled"] = False
        grl["loss_weight"] = 0.0
    # 消融：仅禁用梯度反转（保留判别器作为协作辅助分类器，λ 强制为 0）
    elif not abl.get("enable_grl_reversal", True):
        grl["enabled"] = False  # 使 lambda 调度跳过，始终为 0
        # loss_weight 保持不变：判别器仍参与训练，但梯度不反转

    n_subjects = len(subject_mapping) if subject_mapping else 1
    model = make_model(cfg, n_subjects=n_subjects).to(device)
    criterion = ADFNetLoss(loss_weight=grl["loss_weight"])
    optimizer = get_optimizer(
        cfg["training"]["optimizer_name"],
        model.parameters(),
        lr=cfg["training"]["lr"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=True,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"].get("pin_memory", False) and device.type == "cuda",
        persistent_workers=cfg["training"].get("persistent_workers", False)
        and cfg["training"]["num_workers"] > 0,
    )
    scheduler = get_scheduler(optimizer, cfg, train_loader)
    val_loader = DataLoader(
        val_dataset,
        batch_size=cfg["training"]["batch_size"],
        shuffle=False,
        num_workers=cfg["training"]["num_workers"],
        pin_memory=cfg["training"].get("pin_memory", False) and device.type == "cuda",
        persistent_workers=cfg["training"].get("persistent_workers", False)
        and cfg["training"]["num_workers"] > 0,
    )
    history: list[dict[str, float]] = []
    early_stopping = EarlyStopping(**cfg["training"].get("early_stopping", {}))
    best_epoch = BestEpochTracker(**result_selection_from_config(cfg))
    for epoch in range(cfg["training"]["epochs"]):
        if grl["enabled"]:
            lambd = get_grl_lambda(
                lambda_schedule,
                epoch,
                cfg["training"]["epochs"],
                max_lambda=grl["max_lambda"],
                warmup_epochs=grl["warmup_epochs"],
                slope=grl["schedule_slope"],
            )
        else:
            lambd = 0.0
        train_metrics, train_loss = run_epoch(
            epoch,
            model,
            train_loader,
            gamma_reference,
            criterion,
            device,
            optimizer,
            scheduler,
            lambd,
            cfg["distribution"]["feature_window"],
            cfg["training"]["threshold"],
            cfg["training"].get("grad_clip_norm"),
        )
        val_metrics, val_loss = run_epoch(
            epoch,
            model,
            val_loader,
            gamma_reference,
            criterion,
            device,
            None,
            None,
            lambd,
            cfg["distribution"]["feature_window"],
            cfg["training"]["threshold"],
            None,
        )
        row = {
            "epoch": epoch + 1,
            "grl_lambda": lambd,
            "train_loss": train_loss,
            "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_metrics.items()},
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        if scheduler and not isinstance(scheduler, torch.optim.lr_scheduler.OneCycleLR):
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_loss)
            else:
                scheduler.step()
        monitor_improved = early_stopping.step(row)
        row["result_selection_monitor"] = best_epoch.monitor
        result_improved = best_epoch.step(row)
        row["result_selection_best"] = best_epoch.best_value
        row["result_selection_improved"] = result_improved
        if result_improved:
            checkpoint: dict = {
                "model": model.state_dict(),
                "config": cfg,
                "subject_mapping": subject_mapping,
            }
            if gamma_reference is not None:
                checkpoint["gamma_reference"] = gamma_reference.to_checkpoint()
            if subject_references is not None:
                checkpoint["subject_references"] = {
                    sid: ref.to_checkpoint() for sid, ref in subject_references.items()
                }
            if dist_stats_mean is not None and dist_stats_std is not None:
                checkpoint["dist_stats_normalizer"] = {
                    "mean": dist_stats_mean,
                    "std": dist_stats_std,
                }
            torch.save(checkpoint, output_dir / "best.pt")
        row["early_stop_monitor"] = early_stopping.monitor
        row["early_stop_best"] = early_stopping.best
        row["early_stop_bad_epochs"] = early_stopping.bad_epochs
        row["early_stop_improved"] = monitor_improved
        row["early_stopped"] = early_stopping.should_stop
        history.append(row)
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        if early_stopping.should_stop:
            break
    best = best_epoch.result()
    selected = selected_metrics_from_row(best, best_epoch.monitor, best_epoch.mode)
    pd.DataFrame([selected]).to_csv(output_dir / "final_metrics.csv", index=False)
    return selected


@torch.no_grad()
def evaluate_checkpoint(
    cfg: dict,
    dataset,
    checkpoint_path: str | Path,
) -> dict[str, float]:
    device = resolve_device(cfg["training"]["device"])
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    saved_cfg = checkpoint.get("config", cfg)
    model = make_model(saved_cfg).to(device)
    model.load_state_dict(checkpoint["model"])

    abl = get_ablation(saved_cfg)

    # 重建分布参考（仅当分布分支启用且至少一个分布特征开启时）
    gamma_reference: ReferenceDistribution | None = None
    n_dist_feats = (
        int(abl.get("enable_mean_log_likelihood", True))
        + int(abl.get("enable_wasserstein", True))
        + int(abl.get("enable_soft_dtw", True))
    )
    if abl["enable_gamma"] and n_dist_feats > 0:
        normalizer = checkpoint.get("dist_stats_normalizer", {})
        stats_mean = normalizer.get("mean")
        stats_std = normalizer.get("std")
        feature_window = cfg["distribution"]["feature_window"]
        if "subject_references" in checkpoint:
            # self-calibration checkpoint：每个被试用自己保存的参考分布
            subject_refs = {
                sid: ReferenceDistribution.from_checkpoint(state, cfg)
                for sid, state in checkpoint["subject_references"].items()
            }
            # checkpoint 未见过的被试（如全局 hold-out 测试被试）：现场用自己的标定帧拟合
            calibration = getattr(dataset, "calibration_distances", {}) or {}
            missing = {sample.subject_id for sample in dataset.samples} - set(subject_refs)
            for sid in sorted(missing):
                if sid not in calibration:
                    raise ValueError(
                        f"subject '{sid}' has no saved reference and no calibration frames; "
                        "build the evaluation dataset with self_calibration_fraction set"
                    )
                subject_refs[sid] = fit_reference(
                    calibration[sid], cfg, cfg.get("seed", 42),
                    reference_distribution=abl.get("reference_distribution", "gamma"),
                    enable_soft_dtw=abl["enable_soft_dtw"],
                    enable_mean_log_likelihood=abl.get("enable_mean_log_likelihood", True),
                    enable_wasserstein=abl.get("enable_wasserstein", True),
                )
            dataset.attach_distribution_stats_per_subject(
                subject_refs, feature_window, stats_mean, stats_std,
            )
        else:
            gamma_state = checkpoint["gamma_reference"]
            gamma_reference = ReferenceDistribution.from_checkpoint(gamma_state, cfg)
            dataset.attach_distribution_stats(
                gamma_reference, feature_window, stats_mean, stats_std,
            )

    loader = DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=False)
    labels: list[float] = []
    probs: list[float] = []
    model.eval()
    for batch in tqdm(loader, leave=False):
        dist_stats = batch.get("dist_stats")
        if dist_stats is not None and dist_stats.numel() > 0:
            dist_stats = dist_stats.to(device, non_blocking=device.type == "cuda")
        else:
            dist_stats = None
        outputs = model(
            batch["adf"].to(device, non_blocking=device.type == "cuda"),
            dist_stats=dist_stats,
            gamma_reference=gamma_reference,
            dist_feature_window=cfg["distribution"]["feature_window"],
            grl_lambda=0.0,
        )
        labels.extend(batch["label"].numpy().reshape(-1).tolist())
        probs.extend(torch.sigmoid(outputs["vigilance_logit"]).cpu().numpy().reshape(-1).tolist())
    return binary_metrics(labels, probs, cfg["training"]["threshold"])
