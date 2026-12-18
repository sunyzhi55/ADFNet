"""构建统一特征表（T0.1）。

作用
----
把每条录像（20 人 × easy/hard × alert/sleepy，共 80 条）变成一个逐帧特征数组
``[n_frames, C]``，并记录每一行对应的原始视频帧号 ``frame_idx``。所有特征族
对齐到同一条帧轴（jsonl 的行序与 ``frame_idx``），因此各族切出的窗口
（256 帧、步长 128）完全相同，可以交给同一个网络、同一套折做对比。

特征族
------
- ``adf``（C=3）：注视-目标偏差、差分、滑动均值，与主模型输入逐位一致；
- ``gaze``（C=5）：校准后注视点的速度、大小、加速度、方向变化，不含目标信息；
- ``face``（C=73）：按人脸框归一化的 35 点关键点 + pitch/yaw + 关键点缺失指示；
- ``ear``（C=8）：MDFG 预处理的 EAR 小波包能量，``log10(1+x)``；
- ``blink``（C=5，重提原始事件后为 7）：眨眼事件按 0.5 s 分箱。

输入
----
- ``--jsonl-root``：FatigueGuard 的 80 个 jsonl（缺省取 ``configs/default.yaml``
  的 ``data.root``）。jsonl 族直接读它；其余族在有它时对齐到它的帧轴。
- ``--mdfg-dir``：``Data/Datapreprocess_mdfg_easy`` 与 ``Datapreprocess_mdfg_hard``
  （逗号分隔），内含 ``mdfg_{easy,hard}_{features,labels,subjects}.npy``。
- ``--blink-events-dir``：``Early-Drowsiness-Detection/artifacts/blink_events``，
  内含 ``{被试}_{状态}_{难度}_blink_events.csv``。

输出
----
- ``<out>/<family>/<被试>_<任务>_<状态>.npz``：``X[n_frames, C]``（float32）、
  ``frame_idx[n_frames]``（int64）、``feature_names``、``missing_rate``、``source``。
- ``<out>/<family>/index.json``：每条录像的帧数、通道数、缺失率、跳帧次数、来源，
  以及该族的通道名与构建时间。
- ``<out>/_frame_index.npz``：jsonl 帧轴（``{录像键: frame_idx}``），供其余族对齐。

逐族运行；命令见 ``docs/EXPERIMENTS.md`` 的 T0.1。
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.feature_families import ALL_FAMILIES, FAMILIES, JSONL_FAMILIES  # noqa: E402
from data.feature_families.common import (  # noqa: E402
    FeatureTable,
    default_jsonl_root,
    frame_idx_from_records,
    index_summary,
    recording_key,
    save_table,
    write_index,
)
from data.io import discover_sequences, iter_jsonl  # noqa: E402


def _split_dirs(value: str | None) -> list[Path]:
    return [Path(part.strip()) for part in (value or "").split(",") if part.strip()]


def frame_index_path(out: Path, override: str | None) -> Path:
    return Path(override) if override else out / "_frame_index.npz"


def build_frame_index(jsonl_root: Path) -> dict[str, np.ndarray]:
    """扫描全部 jsonl，返回 ``{录像键: frame_idx}``。"""
    sequences = discover_sequences(jsonl_root)
    if not sequences:
        raise SystemExit(f"no jsonl sequences under {jsonl_root}")
    index: dict[str, np.ndarray] = {}
    for info in sequences:
        key = recording_key(info.subject_id, info.task_type, info.label)
        if key in index:
            raise SystemExit(f"duplicate recording key {key} (check file names under {jsonl_root})")
        records = list(iter_jsonl(info.path))
        index[key] = frame_idx_from_records(records)
    return index


def save_frame_index(path: Path, index: dict[str, np.ndarray]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **index)
    return path


def load_frame_index(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key], dtype=np.int64) for key in data.files}


def build_jsonl_family(
    family: str,
    jsonl_root: Path,
    builder_kwargs: dict,
) -> tuple[dict[str, FeatureTable], dict[str, np.ndarray]]:
    """逐条录像读 jsonl 并构建特征表；同时得到帧轴。"""
    spec = FAMILIES[family]
    sequences = discover_sequences(jsonl_root)
    if not sequences:
        raise SystemExit(f"no jsonl sequences under {jsonl_root}")
    tables: dict[str, FeatureTable] = {}
    frame_index: dict[str, np.ndarray] = {}
    for info in sequences:
        key = recording_key(info.subject_id, info.task_type, info.label)
        if key in tables:
            raise SystemExit(f"duplicate recording key {key}")
        records = list(iter_jsonl(info.path))
        if not records:
            raise SystemExit(f"{info.path} has no records")
        table = spec.jsonl_builder(records, info.task_type, **builder_kwargs)
        tables[key] = table
        frame_index[key] = table.frame_idx
    return tables, frame_index


def build_external_family(
    family: str,
    args: argparse.Namespace,
    frame_index: dict[str, np.ndarray] | None,
) -> dict[str, FeatureTable]:
    """从 npy 数组或事件 CSV 构建特征表。"""
    spec = FAMILIES[family]
    if family == "ear":
        directories = _split_dirs(args.mdfg_dir)
        loader_arg: object = directories
    elif family == "blink":
        directories = [Path(args.blink_events_dir)] if args.blink_events_dir else []
        loader_arg = directories[0] if directories else None
    else:  # pragma: no cover - 注册表保证
        raise SystemExit(f"unknown family: {family}")
    if not directories or any(not directory.exists() for directory in directories):
        raise SystemExit(
            f"family '{family}' needs existing input directories; got {directories}"
        )
    runs = spec.runs_loader(loader_arg)
    if not runs:
        raise SystemExit(f"family '{family}': no recordings found in {directories}")
    return spec.table_builder(runs, frame_index)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified per-recording feature tables")
    parser.add_argument("--family", choices=list(ALL_FAMILIES), required=True)
    parser.add_argument("--jsonl-root", default=None,
                        help="FatigueGuard jsonl root (default: data.root in configs/default.yaml)")
    parser.add_argument("--mdfg-dir", default=None, help="comma-separated MDFG array directories (ear)")
    parser.add_argument("--blink-events-dir", default=None, help="blink events directory (blink)")
    parser.add_argument("--out", default="outputs/feature_tables")
    parser.add_argument("--frame-index", default=None, help="path of the shared frame index npz")
    parser.add_argument("--local-mean-size", type=int, default=16, help="adf: sliding mean window")
    parser.add_argument("--n-points", type=int, default=35, help="face: landmark count")
    parser.add_argument("--skip-existing", action="store_true", help="do not overwrite existing tables")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    family = args.family
    spec = FAMILIES[family]
    out = Path(args.out)
    family_dir = out / family
    family_dir.mkdir(parents=True, exist_ok=True)
    index_path = frame_index_path(out, args.frame_index)
    jsonl_root = Path(args.jsonl_root) if args.jsonl_root else None
    if jsonl_root is None:
        default_root = default_jsonl_root(ROOT)
        jsonl_root = Path(default_root) if default_root else None
    started = time.time()

    frame_index: dict[str, np.ndarray] | None = None
    if family in JSONL_FAMILIES:
        if jsonl_root is None:
            raise SystemExit(
                f"family '{family}' requires --jsonl-root (or data.root in configs/default.yaml)"
            )
        builder_kwargs: dict = {}
        if family == "adf":
            builder_kwargs["local_mean_size"] = int(args.local_mean_size)
        if family == "face":
            builder_kwargs["n_points"] = int(args.n_points)
        tables, frame_index = build_jsonl_family(family, jsonl_root, builder_kwargs)
        save_frame_index(index_path, frame_index)
        print(f"[frame-index] {len(frame_index)} recordings -> {index_path}")
    else:
        if index_path.exists():
            frame_index = load_frame_index(index_path)
            print(f"[frame-index] loaded {len(frame_index)} recordings from {index_path}")
        elif jsonl_root is not None:
            frame_index = build_frame_index(jsonl_root)
            save_frame_index(index_path, frame_index)
            print(f"[frame-index] built {len(frame_index)} recordings -> {index_path}")
        else:
            print(
                "[frame-index] not available: tables will use their native frame axis "
                "(build a jsonl family first, or pass --jsonl-root, to align every family)"
            )
        tables = build_external_family(family, args, frame_index)

    written = 0
    for key in sorted(tables):
        target = family_dir / f"{key}.npz"
        if args.skip_existing and target.exists():
            continue
        save_table(target, tables[key])
        written += 1

    rows = index_summary(tables)
    channel_counts = sorted({int(row["n_channels"]) for row in rows})
    first = tables[sorted(tables)[0]]
    write_index(
        family_dir / "index.json",
        rows,
        extra={
            "family": family,
            "source": spec.source,
            "description": spec.description,
            "n_recordings": len(rows),
            "n_channels": channel_counts[0] if len(channel_counts) == 1 else channel_counts,
            "feature_names": first.feature_names,
            "built_at": datetime.now().isoformat(timespec="seconds"),
            "frame_index_aligned": frame_index is not None,
            "elapsed_seconds": round(time.time() - started, 1),
        },
    )

    total_frames = sum(int(row["n_frames"]) for row in rows)
    mean_missing = float(np.mean([row["missing_rate"] for row in rows]))
    recordings_with_gaps = sum(1 for row in rows if int(row["n_frame_gaps"]) > 0)
    print(
        f"[{family}] recordings={len(rows)} written={written} channels={channel_counts} "
        f"frames={total_frames} mean_missing={mean_missing:.4f} "
        f"recordings_with_frame_gaps={recordings_with_gaps} "
        f"elapsed={time.time() - started:.1f}s"
    )
    print(f"[{family}] tables -> {family_dir}")


if __name__ == "__main__":
    main()
