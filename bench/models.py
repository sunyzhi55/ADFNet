"""ADFNet 项目的统一模型适配器（``EXPERIMENT_SUITE_SPEC.md`` §3）。

对外只有一个构造入口::

    model = build_model("adfnet_t", in_channels=2, seq_len=256,
                        temporal_encoder="lstm", seed=0)
    rep = model.encode(x)          # [B, 64]
    logits = model(x)              # [B]

    model = build_model("adfnet", in_channels=3, seq_len=256,
                        temporal_encoder="transformer", seed=0)
    logits = model(x, context={"dist_stats": dist_stats})   # dist_stats [B, 2]
    rep = model.encode(x, context={"dist_stats": dist_stats})  # [B, 64]

两种模型
--------
``adfnet``
    完整 ADFNet：Gamma 分布分支 + 时序编码器 + 64 维投影 + 分类头。
    ``in_channels`` 必须为 3（``gaze_target_deviation_adf`` 的 drift/diff/
    local_mean）。``forward`` / ``encode`` 必须显式传入
    ``context["dist_stats"]``（``[B, 2]``，训练/评估折内预先算好的 Gamma
    平均对数似然与 Wasserstein 距离特征）；本模块不拟合参考分布、不做现场
    Gamma 计算。
``adfnet_t``
    ADFNet 时序主干（``enable_gamma=False``），任意通道数，用于 8 个特征族
    的特征对比与特征身份探针。与完整 ADFNet 共用同一时序编码器配置；
    ``context`` 被完全忽略。

时序编码器
----------
优先取 ``overrides["temporal_encoder"]``；否则取环境变量
``BENCH_ADFNET_ENCODER``；默认 ``"mamba"``。只有真正选择 ``mamba`` 时才会
构造 ``MambaTemporalEncoder`` 并触发 ``mamba_ssm`` 导入；本地无
``mamba_ssm`` 时请显式使用 ``"lstm"`` 或 ``"transformer"``。

底层 ``ADFNet`` 网络保存在 ``model.net``。适配器自身的 ``state_dict()``
键带 ``net.`` 前缀；也可以直接保存/加载 ``model.net.state_dict()``。
``seed`` 只用于确定性地初始化权重（不改变调用方的全局 RNG 状态）。
"""

from __future__ import annotations

import os
import random
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from torch import nn

# ADFNet 项目根 / src 加入 sys.path 后从 src/models 导入（不触发 mamba 导入：
# mamba_ssm 只在构造 MambaTemporalEncoder 时才被 import）。
_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
_SRC_STR = str(_SRC_DIR)
if _SRC_STR not in sys.path:
    sys.path.insert(0, _SRC_STR)

from models.adfnet import ADFNet  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("adfnet", "adfnet_t")
TEMPORAL_ENCODERS: tuple[str, ...] = ("mamba", "lstm", "transformer")

#: §3 规定的默认模型超参（均可通过 ``**overrides`` 覆盖）。
ADFNET_DEFAULTS: dict[str, Any] = {
    "mamba_dim": 128,
    "mamba_layers": 2,
    "dist_hidden_dim": 32,
    "dist_out_dim": 32,
    "dropout": 0.2,
    "rep_dim": 64,
}

# 固定语义的消融开关：除 Gamma 分支外，adfnet 与 adfnet_t 完全相同。
_ABLATION_BASE: dict[str, Any] = {
    "enable_gamma": True,
    "enable_diff": True,
    "enable_sliding_mean": True,
    "enable_mean_log_likelihood": True,
    "enable_wasserstein": True,
    "enable_mamba": True,
    "reference_distribution": "gamma",
}
_ABLATION_FLAGS: tuple[str, ...] = tuple(_ABLATION_BASE)
_MODEL_OVERRIDE_KEYS: frozenset[str] = frozenset({*ADFNET_DEFAULTS, "fusion_dim"})
_TRANSFORMER_MAX_LEN: int = 4096  # 与 mamba_encoder._SinusoidalPositionalEncoding 一致


def _normalize_model_name(name: Any) -> str:
    key = str(name).strip().lower().replace("-", "_")
    if key not in SUPPORTED_MODELS:
        raise ValueError(
            f"Unknown ADFNet bench model {name!r}; supported models: "
            f"{', '.join(SUPPORTED_MODELS)}"
        )
    return key


def _positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer; got bool {value!r}")
    try:
        number = int(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be an integer; got {value!r}") from exc
    if number != value and not (isinstance(value, str) and str(number) == value.strip()):
        # 允许 128.0 / "128" 这类无损转换，拒绝 12.5 这类截断。
        if not (isinstance(value, float) and value.is_integer()):
            raise ValueError(f"{name} must be an integer; got {value!r}")
    if number < 1:
        raise ValueError(f"{name} must be >= 1; got {number}")
    return number


def _resolve_temporal_encoder(
    override: Any, ablation_value: Any = None
) -> str:
    """解析时序编码器：显式 override > 环境变量 > ablation 值 > 默认 mamba。"""
    if override is not None:
        raw: Any = override
        source = "temporal_encoder override"
    else:
        env = os.environ.get("BENCH_ADFNET_ENCODER", "").strip()
        if env:
            raw = env
            source = "BENCH_ADFNET_ENCODER"
        elif ablation_value is not None:
            raw = ablation_value
            source = "ablation['temporal_encoder']"
        else:
            raw = "mamba"
            source = "default"
    encoder = str(raw).strip().lower()
    if encoder not in TEMPORAL_ENCODERS:
        raise ValueError(
            f"Unsupported {source} value {raw!r}; expected one of "
            f"{', '.join(TEMPORAL_ENCODERS)}"
        )
    return encoder


def _resolve_build_args(
    model_name: Any,
    in_channels: Any,
    seq_len: Any,
    overrides: dict[str, Any],
) -> tuple[str, dict[str, Any]]:
    """校验并归一化 ``build_model`` 参数，返回 (model_name, ADFNet 构造 kwargs)。"""
    name = _normalize_model_name(model_name)
    channels = _positive_int("in_channels", in_channels)
    length = _positive_int("seq_len", seq_len)
    if name == "adfnet" and channels != 3:
        raise ValueError(
            "adfnet (full ADFNet) requires in_channels=3 "
            "(gaze_target_deviation_adf: drift/diff/local_mean); "
            f"got in_channels={channels}. Use 'adfnet_t' for other feature families."
        )

    overrides = dict(overrides)
    temporal_raw = overrides.pop("temporal_encoder", None)
    ablation_raw = overrides.pop("ablation", None)
    if ablation_raw is not None and not isinstance(ablation_raw, Mapping):
        raise TypeError(
            "ablation override must be a mapping; got "
            f"{type(ablation_raw).__name__}"
        )
    user_ablation: dict[str, Any] = dict(ablation_raw or {})
    # 直接传 enable_* / reference_distribution 也视为 ablation 覆盖。
    for key in list(overrides):
        if key in _ABLATION_FLAGS or key == "reference_distribution":
            user_ablation[key] = overrides.pop(key)

    temporal_encoder = _resolve_temporal_encoder(
        temporal_raw, user_ablation.get("temporal_encoder")
    )
    user_ablation.pop("temporal_encoder", None)

    unknown = sorted(k for k in overrides if k not in _MODEL_OVERRIDE_KEYS)
    if unknown:
        allowed = ", ".join(sorted(_MODEL_OVERRIDE_KEYS | set(_ABLATION_FLAGS) | {"reference_distribution", "ablation", "temporal_encoder"}))
        raise TypeError(
            f"Unsupported build_model override(s): {', '.join(unknown)}. "
            f"Allowed overrides: {allowed}"
        )

    # 固定消融语义（§3）：adfnet 是完整模型（Gamma 开），adfnet_t 关闭 Gamma。
    canonical: dict[str, Any] = dict(_ABLATION_BASE)
    canonical["enable_gamma"] = name == "adfnet"
    for key, value in user_ablation.items():
        if key not in canonical:
            raise TypeError(
                f"Unsupported ablation override {key!r}; allowed: "
                f"{', '.join(sorted(canonical))}"
            )
        if value != canonical[key]:
            if key == "enable_gamma":
                hint = (
                    "use 'adfnet_t' for the Gamma-free temporal backbone"
                    if name == "adfnet"
                    else "adfnet_t is the Gamma-free temporal backbone"
                )
            else:
                hint = "this setting is fixed by the benchmark protocol"
            raise ValueError(
                f"{name} fixes ablation[{key!r}]={canonical[key]!r}; "
                f"got {value!r} ({hint})"
            )
    ablation = dict(canonical)
    ablation["temporal_encoder"] = temporal_encoder

    if temporal_encoder == "transformer" and length > _TRANSFORMER_MAX_LEN:
        raise ValueError(
            f"transformer temporal encoder supports seq_len <= {_TRANSFORMER_MAX_LEN}; "
            f"got seq_len={length}"
        )

    model_kwargs: dict[str, Any] = dict(ADFNET_DEFAULTS)
    model_kwargs.update(overrides)

    kwargs: dict[str, Any] = {
        "input_dim": channels,
        "ablation": ablation,
        "mamba_dim": _positive_int("mamba_dim", model_kwargs["mamba_dim"]),
        "mamba_layers": _positive_int("mamba_layers", model_kwargs["mamba_layers"]),
        "dist_hidden_dim": _positive_int(
            "dist_hidden_dim", model_kwargs["dist_hidden_dim"]
        ),
        "dist_out_dim": _positive_int("dist_out_dim", model_kwargs["dist_out_dim"]),
    }
    dropout = float(model_kwargs["dropout"])
    if not 0.0 <= dropout < 1.0:
        raise ValueError(f"dropout must be in [0, 1); got {model_kwargs['dropout']!r}")
    kwargs["dropout"] = dropout
    # bench 适配器必须输出固定维度表示；默认 64，允许覆盖为其他正整数，
    # 但不允许 None（None 仅保留给 ADFNet 旧接口）。
    if model_kwargs["rep_dim"] is None:
        raise ValueError(
            "adfnet/adfnet_t bench adapters require a positive rep_dim "
            "(default 64); rep_dim=None is only for the legacy ADFNet API"
        )
    kwargs["rep_dim"] = _positive_int("rep_dim", model_kwargs["rep_dim"])
    if "fusion_dim" in overrides:
        # 旧参数，ADFNet 内部按活跃分支动态计算真实融合维度；仅透传以兼容。
        kwargs["fusion_dim"] = _positive_int("fusion_dim", overrides["fusion_dim"])
    return name, kwargs


def _build_net(seed: Any, kwargs: dict[str, Any]) -> ADFNet:
    """按 ``seed`` 确定性地构造 ADFNet，且恢复调用方原有 RNG 状态。"""
    seed_int = int(seed)
    py_state = random.getstate()
    torch_state = torch.random.get_rng_state()
    cuda_available = torch.cuda.is_available()
    cuda_states = torch.cuda.get_rng_state_all() if cuda_available else None
    try:
        random.seed(seed_int)
        torch.manual_seed(seed_int)
        if cuda_available:
            torch.cuda.manual_seed_all(seed_int)
        return ADFNet(**kwargs)
    finally:
        random.setstate(py_state)
        torch.random.set_rng_state(torch_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


class ADFNetBenchModel(nn.Module):
    """``adfnet`` / ``adfnet_t`` 的统一 bench 适配器。

    通常通过 :func:`build_model` 构造。公开属性：

    - ``model_name``：``"adfnet"`` 或 ``"adfnet_t"``；
    - ``requires_distribution``：``adfnet`` 为 ``True``（调用方必须传
      ``context["dist_stats"]``），``adfnet_t`` 为 ``False``；
    - ``net``：底层 :class:`models.adfnet.ADFNet`；
    - ``rep_dim`` / ``in_channels`` / ``seq_len`` / ``temporal_encoder`` /
      ``dist_stats_dim``：构造后的实际配置。
    """

    def __init__(
        self,
        model_name: str,
        in_channels: int,
        seq_len: int,
        *,
        seed: int = 0,
        **overrides: Any,
    ) -> None:
        super().__init__()
        name, kwargs = _resolve_build_args(model_name, in_channels, seq_len, overrides)
        self.model_name = name
        self.in_channels = int(in_channels)
        self.seq_len = int(seq_len)
        self.seed = int(seed)
        self.temporal_encoder = kwargs["ablation"]["temporal_encoder"]
        self.rep_dim = int(kwargs["rep_dim"])
        self.requires_distribution = name == "adfnet"

        self.net = _build_net(seed, kwargs)

        branch = getattr(self.net, "distribution_branch", None)
        self.dist_stats_dim = int(branch.net[0].in_features) if branch is not None else 0

    # ── 输入/上下文校验 ────────────────────────────────────────────
    def _check_input(self, x: Any) -> None:
        if not isinstance(x, torch.Tensor):
            raise TypeError(
                f"x must be a torch.Tensor [B, T, C]; got {type(x).__name__}"
            )
        if x.ndim != 3:
            raise ValueError(f"x must have shape [B, T, C]; got {tuple(x.shape)}")
        if x.shape[-1] != self.in_channels:
            raise ValueError(
                f"{self.model_name} was built for in_channels={self.in_channels}; "
                f"got x with shape {tuple(x.shape)}"
            )

    def _dist_stats_from_context(
        self, x: torch.Tensor, context: Any
    ) -> torch.Tensor:
        expected = self.dist_stats_dim
        hint = (
            f"{self.model_name} requires context['dist_stats'] of shape "
            f"[B={x.shape[0]}, {expected}] (precomputed Gamma reference features "
            "from the training fold)"
        )
        if context is None:
            raise ValueError(
                f"{hint}; got context=None. Precompute dist_stats for this batch "
                "and pass context={'dist_stats': tensor}."
            )
        if not isinstance(context, Mapping):
            raise TypeError(
                f"{hint}; context must be a dict/mapping, got "
                f"{type(context).__name__}."
            )
        stats = context.get("dist_stats")
        if stats is None:
            raise ValueError(
                f"{hint}; got context['dist_stats']={stats!r}. The adapter does "
                "not fit a reference distribution or compute Gamma features on "
                "the fly."
            )
        if not isinstance(stats, torch.Tensor):
            try:
                stats = torch.as_tensor(stats)
            except Exception as exc:  # noqa: BLE001 - re-raise with clear context
                raise TypeError(
                    f"{hint}; dist_stats could not be converted to a tensor: {exc}"
                ) from exc
        if tuple(stats.shape) != (x.shape[0], expected):
            raise ValueError(
                f"{hint}; got shape {tuple(stats.shape)} for batch size "
                f"{x.shape[0]}."
            )
        return stats.to(device=x.device, dtype=x.dtype)

    def _run_net(self, x: torch.Tensor, context: Any) -> dict[str, torch.Tensor]:
        """校验输入并返回 ADFNet 的完整输出字典。"""
        self._check_input(x)
        if self.requires_distribution:
            dist_stats = self._dist_stats_from_context(x, context)
            return self.net(x, dist_stats=dist_stats)
        # adfnet_t：忽略 context（不读取 dist_stats）。
        return self.net(x)

    # ── 统一接口 ──────────────────────────────────────────────────
    def encode(self, x: torch.Tensor, context: Any = None) -> torch.Tensor:
        """返回窗口表示 ``[B, rep_dim]``（默认 64）。

        ``adfnet`` 必须提供 ``context={"dist_stats": [B, 2]}``；``adfnet_t``
        忽略 ``context``。本方法可导，供探针阶段冻结编码器后提取表示。
        """
        return self._run_net(x, context)["representation"]

    def forward(self, x: torch.Tensor, context: Any = None) -> torch.Tensor:
        """返回 ``[B]`` 个 vigilance logits（BCEWithLogitsLoss 目标形状）。

        ``adfnet`` 必须提供 ``context={"dist_stats": [B, 2]}``；``adfnet_t``
        忽略 ``context``。
        """
        return self._run_net(x, context)["vigilance_logit"].squeeze(-1)

    def extra_repr(self) -> str:
        return (
            f"model_name={self.model_name!r}, in_channels={self.in_channels}, "
            f"seq_len={self.seq_len}, rep_dim={self.rep_dim}, "
            f"temporal_encoder={self.temporal_encoder!r}, "
            f"requires_distribution={self.requires_distribution}"
        )


def build_model(
    name: str,
    in_channels: int,
    seq_len: int,
    *,
    seed: int = 0,
    **overrides: Any,
) -> ADFNetBenchModel:
    """构造 ADFNet 项目的统一 bench 模型（``adfnet`` 或 ``adfnet_t``）。

    Args:
        name: ``"adfnet"``（完整模型，``in_channels`` 必须为 3）或
            ``"adfnet_t"``（时序主干，任意 ``in_channels``）。
        in_channels: 输入特征通道数 ``C``，``x`` 形状 ``[B, T, C]``。
        seq_len: 窗口长度 ``T``（默认协议为 256）；用于构造期校验，不强制
            ``x`` 的 ``T`` 与之一致。
        seed: 权重初始化种子；确定性初始化且不扰动全局 RNG。
        **overrides: 模型超参覆盖：``mamba_dim`` (128)、``mamba_layers`` (2)、
            ``dist_hidden_dim`` (32)、``dist_out_dim`` (32)、``dropout`` (0.2)、
            ``rep_dim`` (64)、``temporal_encoder``（``"mamba"``，回退到环境
            变量 ``BENCH_ADFNET_ENCODER``）；另可传 ``ablation`` /
            ``enable_*`` / ``reference_distribution``，但必须与 §3 的固定
            语义一致（``adfnet`` Gamma 开，``adfnet_t`` Gamma 关等）。

    Returns:
        :class:`ADFNetBenchModel`，含 ``.model_name``、``.requires_distribution``、
        ``.encode(x, context=None)``、``.forward(x, context=None)`` 与 ``.net``。
    """
    return ADFNetBenchModel(name, in_channels, seq_len, seed=seed, **overrides)


__all__ = [
    "ADFNET_DEFAULTS",
    "ADFNetBenchModel",
    "SUPPORTED_MODELS",
    "TEMPORAL_ENCODERS",
    "build_model",
]
