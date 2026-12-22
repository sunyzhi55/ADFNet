from __future__ import annotations

import torch
from torch import nn

from models.distribution import DistributionBranch, GammaReference
from models.heads import VigilanceHead
from models.mamba_encoder import (
    LSTMTemporalEncoder,
    MambaTemporalEncoder,
    TransformerTemporalEncoder,
)


def _parse_ablation(ablation: dict | None) -> dict:
    """将 ablation 配置补全为带默认值的标准字典。"""
    defaults = {
        "enable_gamma": True,
        "enable_diff": True,
        "enable_sliding_mean": True,
        "enable_mean_log_likelihood": True,  # 分布特征：平均对数似然
        "enable_wasserstein": True,          # 分布特征：Wasserstein 距离
        "enable_mamba": True,
        "temporal_encoder": "mamba",  # mamba | lstm | transformer
        "reference_distribution": "gamma",  # gamma | gaussian | lognormal | weibull | rayleigh | kde
    }
    if ablation:
        defaults.update(ablation)
    return defaults


class ADFNet(nn.Module):
    """ADFNet：Gamma 分布分支 + 时序编码器 + vigilance 分类头。

    ``rep_dim`` 为 ``None`` 时保持旧接口（``vigilance_head`` 直接接收
    ``fusion_feature``，state_dict 不新增任何参数）；设为正整数时在
    ``fusion_feature`` 后加一层投影 ``Linear -> LayerNorm -> GELU -> Dropout``，
    ``vigilance_head`` 改接收投影后的 ``representation``。
    """

    def __init__(
        self,
        input_dim: int = 3,
        dist_hidden_dim: int = 32,
        dist_out_dim: int = 16,
        mamba_dim: int = 128,
        mamba_layers: int = 2,
        fusion_dim: int = 144,
        dropout: float = 0.2,
        ablation: dict | None = None,
        rep_dim: int | None = None,
        temporal_encoder: str | None = None,
    ) -> None:
        super().__init__()
        abl = _parse_ablation(ablation)
        # 可选快捷参数：等价于 ablation={"temporal_encoder": ...}，显式参数优先。
        if temporal_encoder is not None:
            enc_type = str(temporal_encoder).strip().lower()
            if enc_type not in ("mamba", "lstm", "transformer"):
                raise ValueError(
                    "temporal_encoder must be one of 'mamba', 'lstm', 'transformer'; "
                    f"got {temporal_encoder!r}"
                )
            abl["temporal_encoder"] = enc_type
        self.ablation = abl

        # ── 分布分支（Gamma 分布对齐流） ──
        # 动态计算实际分布特征维度：两个特征各自可独立消融
        n_dist_feats = (
            int(abl["enable_mean_log_likelihood"])
            + int(abl["enable_wasserstein"])
        )
        if abl["enable_gamma"] and n_dist_feats > 0:
            self.distribution_branch = DistributionBranch(
                input_dim=n_dist_feats,
                hidden_dim=dist_hidden_dim,
                out_dim=dist_out_dim,
                dropout=dropout,
            )
            active_dist_dim = dist_out_dim
        else:
            self.distribution_branch = None
            active_dist_dim = 0

        # ── 时序分支（Mamba-MLA / LSTM / Transformer） ──
        if abl["enable_mamba"]:
            enc_type = str(abl.get("temporal_encoder", "mamba")).strip().lower()
            if enc_type == "lstm":
                self.temporal_encoder = LSTMTemporalEncoder(
                    input_dim=input_dim,
                    mamba_dim=mamba_dim,
                    layers=mamba_layers,
                    dropout=dropout,
                )
            elif enc_type == "transformer":
                self.temporal_encoder = TransformerTemporalEncoder(
                    input_dim=input_dim,
                    mamba_dim=mamba_dim,
                    layers=mamba_layers,
                    dropout=dropout,
                )
            else:
                self.temporal_encoder = MambaTemporalEncoder(
                    input_dim=input_dim,
                    mamba_dim=mamba_dim,
                    layers=mamba_layers,
                    dropout=dropout,
                )
            active_temp_dim = mamba_dim
        else:
            self.temporal_encoder = None
            active_temp_dim = 0

        # ── 融合维度由活跃分支动态决定 ──
        actual_fusion_dim = active_temp_dim + active_dist_dim
        if actual_fusion_dim == 0:
            raise ValueError("At least one branch (temporal or distribution) must be enabled")
        self._actual_fusion_dim = actual_fusion_dim

        # ── 可选统一表示投影（bench 实验套件要求 64 维表示） ──
        # rep_dim=None 时不注册任何子模块/参数，旧 checkpoint 的 state_dict 完全不变。
        if rep_dim is not None:
            rep_dim = int(rep_dim)
            if rep_dim <= 0:
                raise ValueError(f"rep_dim must be a positive integer or None; got {rep_dim}")
            self.representation_proj: nn.Sequential | None = nn.Sequential(
                nn.Linear(actual_fusion_dim, rep_dim),
                nn.LayerNorm(rep_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            head_in_dim = rep_dim
        else:
            self.representation_proj = None
            head_in_dim = actual_fusion_dim
        self.rep_dim = rep_dim

        self.vigilance_head = VigilanceHead(head_in_dim, dropout)

    def forward(
        self,
        adf: torch.Tensor,
        dist_stats: torch.Tensor | None = None,
        gamma_reference: GammaReference | None = None,
        dist_feature_window: int | None = None,
    ) -> dict[str, torch.Tensor]:
        # ── 输入通道消融：被禁用的特征通道置零 ──
        if not self.ablation["enable_diff"] and adf.shape[-1] >= 2:
            adf = adf.clone()
            adf[..., 1] = 0.0
        if not self.ablation["enable_sliding_mean"] and adf.shape[-1] >= 3:
            adf = adf.clone()
            adf[..., 2] = 0.0

        parts: list[torch.Tensor] = []

        # ── 时序分支 ──
        if self.temporal_encoder is not None:
            temp_feature = self.temporal_encoder(adf)
            parts.append(temp_feature)
        else:
            temp_feature = None

        # ── 分布分支 ──
        if self.distribution_branch is not None:
            if dist_stats is None:
                if gamma_reference is None:
                    raise ValueError("dist_stats and gamma_reference cannot both be None")
                dist_stats = gamma_reference.features(adf, feature_window=dist_feature_window)
            dist_feature = self.distribution_branch(dist_stats)
            parts.append(dist_feature)
        else:
            dist_feature = None

        fusion_feature = torch.cat(parts, dim=-1)
        if self.representation_proj is not None:
            representation = self.representation_proj(fusion_feature)
        else:
            # 旧接口：没有投影，representation 与 fusion_feature 是同一个张量。
            representation = fusion_feature
        vigilance_logit = self.vigilance_head(representation)

        return {
            "vigilance_logit": vigilance_logit,
            "fusion_feature": fusion_feature,
            "dist_feature": dist_feature,
            "temp_feature": temp_feature,
            "representation": representation,
        }
