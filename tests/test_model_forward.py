from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


@pytest.mark.skipif(importlib.util.find_spec("mamba_ssm") is None, reason="mamba-ssm 未安装")
def test_adfnet_forward_shapes_and_backward() -> None:
    from models.adfnet import ADFNet
    from training.losses import ADFNetLoss

    model = ADFNet(mamba_dim=16, mamba_layers=1, fusion_dim=32, dist_out_dim=16)
    adf = torch.randn(2, 8, 3)
    dist_stats = torch.randn(2, 2)
    labels = torch.tensor([[0.0], [1.0]])

    outputs = model(adf, dist_stats=dist_stats)
    assert outputs["vigilance_logit"].shape == (2, 1)
    assert outputs["dist_feature"].shape == (2, 16)
    assert outputs["temp_feature"].shape == (2, 16)
    assert outputs["fusion_feature"].shape == (2, 32)

    losses = ADFNetLoss()(outputs, labels)
    assert set(losses) == {"loss", "bce"}
    losses["loss"].backward()


def test_distribution_only_forward_with_gamma_reference() -> None:
    """无 mamba 时仅分布分支：可直接传 gamma_reference 现场计算分布特征。"""
    import numpy as np

    from models.adfnet import ADFNet
    from models.distribution import ReferenceDistribution

    rng = np.random.default_rng(42)
    ref = ReferenceDistribution.fit(
        rng.gamma(2.0, 1.0, size=200).astype(np.float32),
        reference_sample_count=32,
    )
    model = ADFNet(dist_out_dim=16, ablation={"enable_mamba": False})
    adf = torch.rand(2, 8, 3)
    outputs = model(adf, gamma_reference=ref, dist_feature_window=8)
    assert outputs["temp_feature"] is None
    assert outputs["dist_feature"].shape == (2, 16)
    assert outputs["vigilance_logit"].shape == (2, 1)
