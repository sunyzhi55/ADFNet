"""ADFNet 模型改造与 bench 统一适配器测试（无 mamba_ssm 也可运行）。

覆盖：
- ``ADFNet(rep_dim=64)``：fusion_feature 后投影 -> representation，vigilance_head
  输入 64；``rep_dim=None`` 旧接口 state_dict 完全不变、representation==fusion_feature；
- ``build_model("adfnet_t", C=2)`` / ``build_model("adfnet", C=3)`` 的
  ``encode -> [B, 64]``、``forward -> [B]`` logits 与反向传播；
- 完整 ADFNet 缺少 ``context["dist_stats"]`` 时给出清晰错误；
- temporal encoder 解析（overrides > BENCH_ADFNET_ENCODER > 默认 mamba）、默认超参、
  seed 确定性、state_dict 保存/加载。
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
for _path in (str(SRC), str(ROOT)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from bench.models import ADFNetBenchModel, build_model  # noqa: E402
from models.adfnet import ADFNet  # noqa: E402
from models.mamba_encoder import (  # noqa: E402
    LSTMTemporalEncoder,
    TransformerTemporalEncoder,
)

HAS_MAMBA = importlib.util.find_spec("mamba_ssm") is not None

BATCH = 4
SEQ_LEN = 16
TINY = dict(mamba_dim=16, mamba_layers=1, dist_hidden_dim=8, dist_out_dim=8, dropout=0.0)


def _full_model(**overrides) -> ADFNetBenchModel:
    kwargs = dict(TINY)
    kwargs.update(overrides)
    return build_model("adfnet", 3, SEQ_LEN, temporal_encoder="lstm", **kwargs)


def _t_model(**overrides) -> ADFNetBenchModel:
    kwargs = dict(TINY)
    kwargs.update(overrides)
    return build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", **kwargs)


# ══════════════════════════════════════════════════════════════════════
# 1. ADFNet 本体：rep_dim 投影与旧接口兼容
# ══════════════════════════════════════════════════════════════════════

# 改动前 ADFNet（LSTM + 分布分支, rep_dim=None）的完整 state_dict 键序列；
# 用来证明 rep_dim=None 时没有注册任何新参数、旧 checkpoint 可严格加载。
LEGACY_LSTM_STATE_KEYS = [
    "distribution_branch.net.0.weight",
    "distribution_branch.net.0.bias",
    "distribution_branch.net.3.weight",
    "distribution_branch.net.3.bias",
    "temporal_encoder.input_proj.weight",
    "temporal_encoder.input_proj.bias",
    "temporal_encoder.lstm.weight_ih_l0",
    "temporal_encoder.lstm.weight_hh_l0",
    "temporal_encoder.lstm.bias_ih_l0",
    "temporal_encoder.lstm.bias_hh_l0",
    "temporal_encoder.lstm.weight_ih_l1",
    "temporal_encoder.lstm.weight_hh_l1",
    "temporal_encoder.lstm.bias_ih_l1",
    "temporal_encoder.lstm.bias_hh_l1",
    "temporal_encoder.output_norm.weight",
    "temporal_encoder.output_norm.bias",
    "vigilance_head.net.0.weight",
    "vigilance_head.net.0.bias",
    "vigilance_head.net.3.weight",
    "vigilance_head.net.3.bias",
]


def _legacy_model() -> ADFNet:
    return ADFNet(
        temporal_encoder="lstm",
        rep_dim=None,
        mamba_dim=16,
        mamba_layers=2,
        dist_hidden_dim=8,
        dist_out_dim=16,
        fusion_dim=32,
        dropout=0.1,
    )


def test_legacy_rep_dim_none_keeps_old_interface_and_state_dict() -> None:
    model = _legacy_model()
    # 旧接口：无投影模块、rep_dim 为 None、vigilance_head 直接吃 fusion_feature。
    assert model.rep_dim is None
    assert model.representation_proj is None
    assert model.ablation["temporal_encoder"] == "lstm"
    assert model._actual_fusion_dim == 32
    assert model.vigilance_head.net[0].in_features == 32
    assert tuple(model.vigilance_head.net[0].weight.shape) == (32, 32)

    # state_dict 与改动前逐键一致：没有多出 representation_proj.* 参数。
    assert list(model.state_dict().keys()) == LEGACY_LSTM_STATE_KEYS
    assert not any("representation" in key for key in model.state_dict())

    torch.manual_seed(0)
    x = torch.randn(3, 12, 3)
    dist_stats = torch.randn(3, 2)
    model.eval()
    with torch.no_grad():
        out = model(x, dist_stats=dist_stats)

    assert set(out) == {
        "vigilance_logit",
        "fusion_feature",
        "dist_feature",
        "temp_feature",
        "representation",
    }
    # rep_dim=None 时 representation 就是 fusion_feature（同一张量，无投影）。
    assert out["representation"] is out["fusion_feature"]
    assert out["representation"].shape == (3, 32)
    assert out["fusion_feature"].shape == (3, 32)
    assert out["dist_feature"].shape == (3, 16)
    assert out["temp_feature"].shape == (3, 16)
    assert out["vigilance_logit"].shape == (3, 1)
    assert torch.isfinite(out["vigilance_logit"]).all()

    # 模拟旧 checkpoint：用旧式 state_dict 严格加载到新代码构造的同配置模型。
    restored = _legacy_model()
    restored.load_state_dict(model.state_dict(), strict=True)
    restored.eval()
    with torch.no_grad():
        out2 = restored(x, dist_stats=dist_stats)
    assert torch.allclose(out["vigilance_logit"], out2["vigilance_logit"])
    assert torch.allclose(out["fusion_feature"], out2["fusion_feature"])
    assert torch.allclose(out["representation"], out2["representation"])


def test_legacy_ablation_path_and_explicit_temporal_encoder() -> None:
    """旧的 ablation={"temporal_encoder": ...} 路径仍有效；显式参数优先。"""
    model = ADFNet(
        mamba_dim=8,
        mamba_layers=1,
        dist_hidden_dim=4,
        dist_out_dim=8,
        ablation={"temporal_encoder": "transformer"},
        rep_dim=None,
    )
    assert isinstance(model.temporal_encoder, TransformerTemporalEncoder)
    assert model.rep_dim is None

    mixed = ADFNet(
        mamba_dim=8,
        mamba_layers=1,
        dist_hidden_dim=4,
        dist_out_dim=8,
        ablation={"temporal_encoder": "transformer"},
        temporal_encoder="lstm",
        rep_dim=None,
    )
    assert isinstance(mixed.temporal_encoder, LSTMTemporalEncoder)
    assert mixed.ablation["temporal_encoder"] == "lstm"

    with pytest.raises(ValueError, match="temporal_encoder"):
        ADFNet(temporal_encoder="gru")


def test_adfnet_direct_rep_dim_projection_and_backward() -> None:
    torch.manual_seed(0)
    model = ADFNet(
        temporal_encoder="lstm",
        rep_dim=64,
        mamba_dim=16,
        mamba_layers=1,
        dist_hidden_dim=8,
        dist_out_dim=16,
        dropout=0.0,
    )
    assert model.rep_dim == 64
    assert model._actual_fusion_dim == 32

    proj = model.representation_proj
    assert isinstance(proj, nn.Sequential)
    assert isinstance(proj[0], nn.Linear)
    assert (proj[0].in_features, proj[0].out_features) == (32, 64)
    assert isinstance(proj[1], nn.LayerNorm)
    assert tuple(proj[1].normalized_shape) == (64,)
    assert isinstance(proj[2], nn.GELU)
    assert isinstance(proj[3], nn.Dropout)
    # vigilance_head 改吃 64 维 representation。
    assert model.vigilance_head.net[0].in_features == 64
    assert tuple(model.vigilance_head.net[0].weight.shape) == (64, 64)

    state = model.state_dict()
    assert "representation_proj.0.weight" in state
    assert "representation_proj.1.weight" in state
    assert "representation_proj.1.bias" in state
    assert tuple(state["representation_proj.0.weight"].shape) == (64, 32)

    x = torch.randn(2, 8, 3)
    dist_stats = torch.randn(2, 2)
    model.eval()
    with torch.no_grad():
        out = model(x, dist_stats=dist_stats)
        assert out["fusion_feature"].shape == (2, 32)
        assert out["representation"].shape == (2, 64)
        assert out["representation"] is not out["fusion_feature"]
        assert torch.allclose(out["representation"], proj(out["fusion_feature"]), atol=1e-6)
        assert out["vigilance_logit"].shape == (2, 1)

    model.train()
    out = model(x, dist_stats=dist_stats)
    out["vigilance_logit"].sum().backward()
    assert proj[0].weight.grad is not None and torch.isfinite(proj[0].weight.grad).all()
    assert model.vigilance_head.net[0].weight.grad is not None

    with pytest.raises(ValueError, match="rep_dim"):
        ADFNet(temporal_encoder="lstm", rep_dim=0)


# ══════════════════════════════════════════════════════════════════════
# 2. 适配器：adfnet_t / adfnet 前向、encode、反传
# ══════════════════════════════════════════════════════════════════════


@pytest.mark.parametrize("encoder", ["lstm", "transformer"])
def test_adfnet_t_forward_encode_and_backward(encoder: str) -> None:
    torch.manual_seed(0)
    model = build_model(
        "adfnet_t", 2, SEQ_LEN, temporal_encoder=encoder, **TINY
    )
    assert isinstance(model, nn.Module)
    assert isinstance(model, ADFNetBenchModel)
    assert model.model_name == "adfnet_t"
    assert model.requires_distribution is False
    assert model.rep_dim == 64
    assert model.in_channels == 2
    assert model.dist_stats_dim == 0
    assert isinstance(model.net, ADFNet)
    expected_encoder = (
        LSTMTemporalEncoder if encoder == "lstm" else TransformerTemporalEncoder
    )
    assert isinstance(model.net.temporal_encoder, expected_encoder)
    # adfnet_t：无 Gamma 分支，只有时序主干（16 维）+ 投影到 64。
    assert model.net.distribution_branch is None
    assert model.net._actual_fusion_dim == 16
    assert model.net.representation_proj[0].in_features == 16
    assert model.net.representation_proj[0].out_features == 64
    assert model.net.vigilance_head.net[0].in_features == 64
    assert model.net.ablation["enable_gamma"] is False
    assert model.net.ablation["enable_diff"] is True
    assert model.net.ablation["enable_sliding_mean"] is True
    assert model.net.ablation["reference_distribution"] == "gamma"

    x = torch.randn(BATCH, SEQ_LEN, 2)
    rep = model.encode(x)
    assert rep.shape == (BATCH, 64)
    assert rep.shape[-1] == 64
    assert rep.requires_grad
    assert torch.isfinite(rep).all()

    logits = model(x)
    assert logits.shape == (BATCH,)
    assert torch.isfinite(logits).all()

    # eval 下 forward == vigilance_head(encode)，encode == 投影(时序特征)。
    model.eval()
    with torch.no_grad():
        rep_eval = model.encode(x)
        logits_eval = model(x)
        assert torch.allclose(
            logits_eval,
            model.net.vigilance_head(rep_eval).squeeze(-1),
            atol=1e-6,
        )
        assert torch.allclose(
            rep_eval,
            model.net.representation_proj(model.net.temporal_encoder(x)),
            atol=1e-6,
        )

    model.train()
    labels = torch.tensor([0.0, 1.0, 0.0, 1.0])
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    for name, param in model.net.named_parameters():
        assert param.grad is not None, f"no grad for {name}"
        assert torch.isfinite(param.grad).all(), f"non-finite grad for {name}"


def test_adfnet_t_ignores_context() -> None:
    model = _t_model()
    model.eval()
    x = torch.randn(3, SEQ_LEN, 2)
    with torch.no_grad():
        rep = model.encode(x)
        logits = model(x)
        assert torch.equal(model.encode(x, context=None), rep)
        assert torch.equal(model(x, context=None), logits)
        # adfnet_t 完全忽略 context（即使 dist_stats 形状不对 / 为 None）。
        assert torch.equal(model.encode(x, context={"dist_stats": None}), rep)
        assert torch.equal(model.encode(x, context={"dist_stats": torch.randn(3, 2)}), rep)
        assert torch.equal(model(x, context={"dist_stats": torch.randn(3, 2)}), logits)
        assert torch.equal(model.encode(x, context={"whatever": 1}), rep)


@pytest.mark.parametrize("encoder", ["lstm", "transformer"])
def test_adfnet_full_forward_encode_and_backward(encoder: str) -> None:
    torch.manual_seed(0)
    model = build_model(
        "adfnet", 3, SEQ_LEN, temporal_encoder=encoder, **TINY
    )
    net = model.net
    assert model.model_name == "adfnet"
    assert model.requires_distribution is True
    assert model.dist_stats_dim == 2
    assert model.rep_dim == 64
    assert model.in_channels == 3
    assert net.distribution_branch is not None
    assert net.ablation["enable_gamma"] is True
    assert net.ablation["enable_diff"] is True
    assert net.ablation["enable_sliding_mean"] is True
    assert net.ablation["reference_distribution"] == "gamma"
    assert net.ablation["temporal_encoder"] == encoder
    expected_encoder = (
        LSTMTemporalEncoder if encoder == "lstm" else TransformerTemporalEncoder
    )
    assert isinstance(net.temporal_encoder, expected_encoder)
    # 16 (temporal) + 8 (distribution) = 24 -> 64。
    assert net._actual_fusion_dim == 24
    assert net.distribution_branch.net[0].in_features == 2
    assert net.representation_proj[0].in_features == 24
    assert net.representation_proj[0].out_features == 64
    assert net.vigilance_head.net[0].in_features == 64

    x = torch.randn(BATCH, SEQ_LEN, 3)
    dist_stats = torch.randn(BATCH, 2)
    ctx = {"dist_stats": dist_stats}

    rep = model.encode(x, context=ctx)
    assert rep.shape == (BATCH, 64)
    assert rep.shape[-1] == 64
    assert rep.requires_grad

    logits = model(x, context=ctx)
    assert logits.shape == (BATCH,)
    assert torch.isfinite(logits).all()

    labels = torch.tensor([0.0, 1.0, 1.0, 0.0])
    loss = F.binary_cross_entropy_with_logits(logits, labels)
    assert torch.isfinite(loss)
    loss.backward()
    params = dict(net.named_parameters())
    for name in (
        "distribution_branch.net.0.weight",
        "distribution_branch.net.3.weight",
        "temporal_encoder.input_proj.weight",
        "representation_proj.0.weight",
        "vigilance_head.net.0.weight",
        "vigilance_head.net.3.weight",
    ):
        assert params[name].grad is not None, f"no grad for {name}"
        assert torch.isfinite(params[name].grad).all(), f"non-finite grad for {name}"

    model.eval()
    with torch.no_grad():
        out = net(x, dist_stats=dist_stats)
        assert out["temp_feature"].shape == (BATCH, 16)
        assert out["dist_feature"].shape == (BATCH, 8)
        assert out["fusion_feature"].shape == (BATCH, 24)
        assert out["representation"].shape == (BATCH, 64)
        assert out["vigilance_logit"].shape == (BATCH, 1)
        assert torch.allclose(
            out["representation"],
            net.representation_proj(out["fusion_feature"]),
            atol=1e-6,
        )
        rep_eval = model.encode(x, context=ctx)
        logits_eval = model(x, context=ctx)
        assert torch.allclose(rep_eval, out["representation"], atol=1e-6)
        assert torch.allclose(logits_eval, out["vigilance_logit"].squeeze(-1), atol=1e-6)
        # 适配器把 context["dist_stats"] 原样交给 ADFNet 分布分支。
        out_manual = net(
            x,
            dist_stats=torch.as_tensor(ctx["dist_stats"], dtype=x.dtype),
        )
        assert torch.allclose(logits_eval, out_manual["vigilance_logit"].squeeze(-1))


@pytest.mark.parametrize(
    ("bad_context", "match"),
    [
        (None, "context=None"),
        ({}, r"dist_stats"),
        ({"dist_stats": None}, r"dist_stats"),
        ({"dist_stats": torch.zeros(3, 2)}, "shape"),
        ({"dist_stats": torch.zeros(4)}, "shape"),
    ],
)
def test_adfnet_full_requires_dist_stats(bad_context, match: str) -> None:
    model = _full_model()
    model.eval()
    x = torch.randn(BATCH, SEQ_LEN, 3)
    with pytest.raises(ValueError, match=match):
        model(x, context=bad_context)
    with pytest.raises(ValueError, match=match):
        model.encode(x, context=bad_context)


def test_adfnet_full_context_type_and_numpy_stats() -> None:
    import numpy as np

    model = _full_model()
    model.eval()
    x = torch.randn(BATCH, SEQ_LEN, 3)
    with pytest.raises(TypeError, match="mapping"):
        model(x, context=torch.zeros(BATCH, 2))

    stats_np = np.random.default_rng(0).normal(size=(BATCH, 2)).astype(np.float32)
    with torch.no_grad():
        logits_np = model(x, context={"dist_stats": stats_np})
        logits_t = model(x, context={"dist_stats": torch.from_numpy(stats_np)})
    assert logits_np.shape == (BATCH,)
    assert torch.allclose(logits_np, logits_t)


# ══════════════════════════════════════════════════════════════════════
# 3. build_model：默认超参、encoder 解析、校验、seed、state_dict
# ══════════════════════════════════════════════════════════════════════


def test_build_model_defaults_and_overrides() -> None:
    # adfnet_t 默认：mamba_dim=128, mamba_layers=2, rep_dim=64, 无分布分支。
    t_model = build_model("adfnet_t", 5, 256, temporal_encoder="lstm")
    tnet = t_model.net
    assert t_model.rep_dim == 64
    assert t_model.dist_stats_dim == 0
    assert tnet._actual_fusion_dim == 128
    assert tnet.representation_proj[0].in_features == 128
    assert tnet.representation_proj[0].out_features == 64
    assert tnet.temporal_encoder.input_proj.in_features == 5
    assert tnet.temporal_encoder.input_proj.out_features == 128
    assert tnet.temporal_encoder.lstm.hidden_size == 128
    assert tnet.temporal_encoder.lstm.num_layers == 2
    assert tnet.distribution_branch is None
    assert tnet.vigilance_head.net[0].in_features == 64

    # adfnet 默认：temporal 128 + dist 32 = 160 -> 64；dist_hidden_dim=32。
    f_model = build_model("adfnet", 3, 256, temporal_encoder="transformer")
    fnet = f_model.net
    assert f_model.rep_dim == 64
    assert f_model.dist_stats_dim == 2
    assert fnet._actual_fusion_dim == 160
    assert fnet.representation_proj[0].in_features == 160
    assert fnet.representation_proj[0].out_features == 64
    assert fnet.distribution_branch.net[0].in_features == 2
    assert fnet.distribution_branch.net[0].out_features == 32
    assert fnet.distribution_branch.net[3].out_features == 32
    assert isinstance(fnet.temporal_encoder, TransformerTemporalEncoder)
    assert fnet.temporal_encoder.input_proj.out_features == 128
    assert fnet.vigilance_head.net[0].in_features == 64

    # 所有列出的默认超参均可通过 overrides 覆盖。
    overridden = build_model(
        "adfnet",
        3,
        64,
        temporal_encoder="lstm",
        mamba_dim=24,
        mamba_layers=3,
        dist_hidden_dim=12,
        dist_out_dim=6,
        dropout=0.35,
        rep_dim=48,
    )
    onet = overridden.net
    assert overridden.rep_dim == 48
    assert overridden.temporal_encoder == "lstm"
    assert onet._actual_fusion_dim == 30
    assert onet.representation_proj[0].in_features == 30
    assert onet.representation_proj[0].out_features == 48
    assert onet.representation_proj[3].p == pytest.approx(0.35)
    assert onet.vigilance_head.net[0].in_features == 48
    assert onet.distribution_branch.net[0].in_features == 2
    assert onet.distribution_branch.net[0].out_features == 12
    assert onet.distribution_branch.net[3].out_features == 6
    assert onet.temporal_encoder.lstm.hidden_size == 24
    assert onet.temporal_encoder.lstm.num_layers == 3


def test_build_model_uses_env_encoder_and_explicit_override_wins(monkeypatch) -> None:
    monkeypatch.setenv("BENCH_ADFNET_ENCODER", "transformer")
    model = build_model("adfnet_t", 2, SEQ_LEN, mamba_dim=16, mamba_layers=1)
    assert isinstance(model.net.temporal_encoder, TransformerTemporalEncoder)
    assert model.temporal_encoder == "transformer"

    # 显式 overrides["temporal_encoder"] 优先于环境变量。
    model2 = build_model(
        "adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", mamba_dim=16, mamba_layers=1
    )
    assert isinstance(model2.net.temporal_encoder, LSTMTemporalEncoder)

    monkeypatch.setenv("BENCH_ADFNET_ENCODER", "not-an-encoder")
    with pytest.raises(ValueError, match="BENCH_ADFNET_ENCODER"):
        build_model("adfnet_t", 2, SEQ_LEN, mamba_dim=16, mamba_layers=1)


@pytest.mark.skipif(HAS_MAMBA, reason="mamba_ssm 已安装，默认 mamba 可正常构建")
def test_default_encoder_is_mamba_and_raises_without_mamba(monkeypatch) -> None:
    monkeypatch.delenv("BENCH_ADFNET_ENCODER", raising=False)
    with pytest.raises(ImportError, match="mamba"):
        build_model("adfnet", 3, SEQ_LEN)


def test_build_model_validation_errors() -> None:
    with pytest.raises(ValueError, match="Unknown ADFNet bench model"):
        build_model("resnet1d", 3, SEQ_LEN, temporal_encoder="lstm")
    # 完整 ADFNet 只接受 C=3（gaze_target_deviation_adf）。
    with pytest.raises(ValueError, match="in_channels=3"):
        build_model("adfnet", 2, SEQ_LEN, temporal_encoder="lstm")
    with pytest.raises(ValueError, match="in_channels=3"):
        build_model("adfnet", 8, SEQ_LEN, temporal_encoder="lstm")
    with pytest.raises(ValueError, match="in_channels"):
        build_model("adfnet_t", 0, SEQ_LEN, temporal_encoder="lstm")
    with pytest.raises(ValueError, match="seq_len"):
        build_model("adfnet_t", 2, 0, temporal_encoder="lstm")
    with pytest.raises(TypeError, match="Unsupported build_model override"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", banana=1)
    with pytest.raises(ValueError, match="temporal_encoder"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="gru")
    # 固定消融语义不可被错误覆盖。
    with pytest.raises(ValueError, match="enable_gamma"):
        build_model("adfnet", 3, SEQ_LEN, temporal_encoder="lstm", enable_gamma=False)
    with pytest.raises(ValueError, match="enable_gamma"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", enable_gamma=True)
    with pytest.raises(ValueError, match="enable_mamba"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", enable_mamba=False)
    with pytest.raises(ValueError, match="enable_diff"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", enable_diff=False)
    with pytest.raises(ValueError, match="enable_sliding_mean"):
        build_model(
            "adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", enable_sliding_mean=False
        )
    with pytest.raises(ValueError, match="rep_dim"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", rep_dim=None)
    with pytest.raises(ValueError, match="dropout"):
        build_model("adfnet_t", 2, SEQ_LEN, temporal_encoder="lstm", dropout=1.0)


def test_build_model_seed_is_deterministic_and_restores_rng() -> None:
    kw = dict(
        temporal_encoder="lstm",
        mamba_dim=8,
        mamba_layers=1,
        dist_hidden_dim=4,
        dist_out_dim=4,
    )
    a = build_model("adfnet_t", 2, 8, seed=11, **kw)
    b = build_model("adfnet_t", 2, 8, seed=11, **kw)
    c = build_model("adfnet_t", 2, 8, seed=12, **kw)
    sd_a, sd_b, sd_c = a.state_dict(), b.state_dict(), c.state_dict()
    assert list(sd_a) == list(sd_b) == list(sd_c)
    assert all(torch.equal(sd_a[key], sd_b[key]) for key in sd_a)
    assert any(not torch.equal(sd_a[key], sd_c[key]) for key in sd_a)

    # build_model 的确定性初始化不应改变调用方的全局 torch RNG 状态。
    torch.manual_seed(1234)
    expected = torch.randn(3)
    torch.manual_seed(1234)
    build_model("adfnet_t", 2, 8, seed=99, **kw)
    got = torch.randn(3)
    assert torch.equal(expected, got)


def test_adapter_state_dict_roundtrip() -> None:
    model = _full_model()
    state = model.state_dict()
    # 适配器 state_dict 以 net. 为前缀，包含 64 维投影参数。
    assert any(key.startswith("net.") for key in state)
    assert any(key.startswith("net.representation_proj.") for key in state)
    assert tuple(state["net.representation_proj.0.weight"].shape) == (64, 24)

    x = torch.randn(BATCH, SEQ_LEN, 3)
    ctx = {"dist_stats": torch.randn(BATCH, 2)}
    model.eval()
    with torch.no_grad():
        ref_rep = model.encode(x, context=ctx)
        ref_logits = model(x, context=ctx)

    clone = _full_model(seed=987654)
    clone.load_state_dict(state, strict=True)
    clone.eval()
    with torch.no_grad():
        assert torch.allclose(clone.encode(x, context=ctx), ref_rep)
        assert torch.allclose(clone(x, context=ctx), ref_logits)

    # 也支持直接保存/加载 model.net.state_dict()。
    clone2 = _full_model(seed=42)
    clone2.net.load_state_dict(model.net.state_dict(), strict=True)
    clone2.eval()
    with torch.no_grad():
        assert torch.allclose(clone2(x, context=ctx), ref_logits)
