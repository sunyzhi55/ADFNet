"""数据集工厂：按配置选择原生 ADF 数据集或特征表数据集。

``cfg["data"]["feature_family"]`` 为空时返回 ``ADFWindowDataset``（主模型的
原生管线）；否则返回 ``FeatureWindowDataset``，从统一特征表读取该族。

所有训练 / 评估 / 缓存脚本都应通过本工厂构建数据集，避免各处重复
``dataset_kwargs`` 的裁剪逻辑。
"""

from __future__ import annotations

from typing import Sequence

from data.io import SequenceInfo

#: 这些键由工厂处理，不透传给 ``ADFWindowDataset``。
_FACTORY_KEYS: tuple[str, ...] = (
    "root",
    "task_mode",
    "feature_family",
    "feature_table_root",
    "channel_zscore",
    "target",
)


def feature_family(cfg: dict) -> str | None:
    """配置中的特征族；``None`` 表示原生 ADF。"""
    value = (cfg.get("data") or {}).get("feature_family")
    return str(value) if value else None


def build_dataset(
    cfg: dict,
    sequences: Sequence[SequenceInfo],
    *,
    task_mode: str | None = None,
):
    """按配置构建数据集。

    Args:
        cfg: 完整配置。
        sequences: 该折的录像列表。
        task_mode: 覆盖 ``cfg["data"]["task_mode"]``（缓存 / 审计需要 ``all``）。
    """
    data_cfg = dict(cfg.get("data") or {})
    mode = task_mode or data_cfg.get("task_mode", "all")
    target = str(data_cfg.get("target", "state") or "state")
    family = feature_family(cfg)

    if family is None:
        from data.dataset import ADFWindowDataset

        kwargs = {key: value for key, value in data_cfg.items() if key not in _FACTORY_KEYS}
        kwargs["task_mode"] = mode
        kwargs["target"] = target
        from training.trainer import self_calibration_fraction

        fraction = self_calibration_fraction(cfg)
        if fraction is not None:
            kwargs["self_calibration_fraction"] = fraction
        return ADFWindowDataset(sequences=list(sequences), **kwargs)

    from data.feature_dataset import FeatureWindowDataset

    return FeatureWindowDataset(
        sequences=list(sequences),
        table_root=data_cfg.get("feature_table_root", "outputs/feature_tables"),
        family=family,
        window_size=int(data_cfg.get("window_size", 256)),
        stride=int(data_cfg.get("stride", 128)),
        task_mode=mode,
        target=target,
    )


def resolve_input_dim(cfg: dict, dataset) -> int:
    """模型输入通道数：特征表数据集用自己的通道数，否则用配置值。"""
    channels = getattr(dataset, "n_channels", None)
    if channels:
        return int(channels)
    return int((cfg.get("model") or {}).get("input_dim", 3))
