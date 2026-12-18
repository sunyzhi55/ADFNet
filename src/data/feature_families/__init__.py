"""特征族注册表。

每个特征族把一条录像变成 ``[n_frames, C]`` 的逐帧特征表（见 ``common.py``），
所有族对齐到同一条帧轴，因此可以用同一个网络、同一套折做受控对比。

- ``adf`` / ``gaze`` / ``face``：直接读 jsonl 记录；
- ``ear``：读 ``Data/`` 下 MDFG 预处理得到的 npy 数组；
- ``blink``：读 ``Early-Drowsiness-Detection`` 的眨眼事件 CSV。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from . import adf, blink, ear, face, gaze
from .common import FeatureTable, load_table, recording_key, save_table  # noqa: F401

JSONL_FAMILIES: tuple[str, ...] = ("adf", "gaze", "face")
NPY_FAMILIES: tuple[str, ...] = ("ear",)
EVENT_FAMILIES: tuple[str, ...] = ("blink",)
ALL_FAMILIES: tuple[str, ...] = JSONL_FAMILIES + NPY_FAMILIES + EVENT_FAMILIES


@dataclass(frozen=True)
class FamilySpec:
    """一个特征族的构建方式。

    Attributes:
        name: 特征族名。
        source: 数据来源（``jsonl`` / ``mdfg`` / ``blink``）。
        description: 一句话说明特征是什么。
        jsonl_builder: jsonl 族的构建函数 ``build(records, task_type, **kw)``。
        runs_loader: 非 jsonl 族的读取函数，返回 ``{录像键: 行数组或事件表}``。
        table_builder: 非 jsonl 族的构建函数 ``build(runs, frame_index, **kw)``。
    """

    name: str
    source: str
    description: str
    jsonl_builder: Callable[..., FeatureTable] | None = None
    runs_loader: Callable[..., dict] | None = None
    table_builder: Callable[..., dict[str, FeatureTable]] | None = None


FAMILIES: dict[str, FamilySpec] = {
    "adf": FamilySpec(
        name="adf",
        source="jsonl",
        description="ADF 三通道（注视-目标偏差、差分、滑动均值），与主模型逐位一致",
        jsonl_builder=adf.build,
    ),
    "gaze": FamilySpec(
        name="gaze",
        source="jsonl",
        description="原始注视动态（速度、大小、加速度、方向变化），不含任务目标信息",
        jsonl_builder=gaze.build,
    ),
    "face": FamilySpec(
        name="face",
        source="jsonl",
        description="人脸几何（按人脸框归一化的 35 点关键点 + 头姿 + 缺失指示）",
        jsonl_builder=face.build,
    ),
    "ear": FamilySpec(
        name="ear",
        source="mdfg",
        description="EAR 的 db4 三层小波包能量（8 维，log10(1+x)）",
        runs_loader=ear.load_runs,
        table_builder=ear.build,
    ),
    "blink": FamilySpec(
        name="blink",
        source="blink",
        description="眨眼事件按 0.5 s 分箱（起始数、闭眼占比、时长、闭眼 EAR、间隔）",
        runs_loader=blink.load_events,
        table_builder=blink.build,
    ),
}
