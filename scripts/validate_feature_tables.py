"""校验特征表（T0.1）。

检查项：

1. 每个族是否覆盖同一批录像（默认期望 80 条：20 人 × easy/hard × alert/sleepy）；
2. 各族在同一录像上的帧数（帧轴）是否一致；
3. 由帧数推出的窗口数（256 / 128）是否一致；
4. 是否存在 NaN / Inf；
5. jsonl 帧号是否连续（跳帧会被记录，不算失败）；
6. 可选 ``--check-dataset``：与 ``ADFWindowDataset`` 的逐录像窗口数比对（需要 torch）。

写出 ``<tables>/validation_report.json``；有失败项时退出码为 1。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.feature_families.common import (  # noqa: E402
    gaps_in_frame_idx,
    load_table,
    read_index,
    window_starts,
)


def family_dirs(tables_root: Path) -> list[Path]:
    return sorted(
        path.parent for path in tables_root.glob("*/index.json") if path.is_file()
    )


def summarize_family(
    directory: Path,
    window_size: int,
    stride: int,
) -> tuple[dict, dict[str, dict]]:
    """逐条录像读取特征表，返回 (index.json, {录像键: 摘要})。"""
    index = read_index(directory / "index.json")
    summaries: dict[str, dict] = {}
    for row in index.get("recordings", []):
        key = str(row["recording_id"])
        table = load_table(directory / f"{key}.npz")
        n_frames = table.n_frames
        summaries[key] = {
            "n_frames": int(n_frames),
            "n_channels": int(table.n_channels),
            "n_windows": int(len(window_starts(n_frames, window_size, stride))),
            "n_nonfinite": int(np.sum(~np.isfinite(table.X))),
            "missing_rate": float(table.missing_rate),
            "n_frame_gaps": int(gaps_in_frame_idx(table.frame_idx)),
            "max_abs": float(np.max(np.abs(table.X))) if table.X.size else 0.0,
        }
    return index, summaries


def dataset_window_counts(jsonl_root: Path, window_size: int, stride: int) -> dict[str, int]:
    """用 ``ADFWindowDataset`` 逐录像数窗口（需要 torch）。"""
    from data.dataset import ADFWindowDataset
    from data.feature_families.common import recording_key
    from data.io import discover_sequences

    sequences = discover_sequences(jsonl_root)
    if not sequences:
        raise SystemExit(f"no jsonl sequences under {jsonl_root}")
    dataset = ADFWindowDataset(
        sequences=sequences,
        window_size=window_size,
        stride=stride,
        local_mean_size=16,
        task_mode="all",
        per_sample_norm=False,
    )
    counts: dict[str, int] = {}
    for sample in dataset.samples:
        key = recording_key(sample.subject_id, sample.task_type, sample.label)
        counts[key] = counts.get(key, 0) + 1
    return counts


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate unified feature tables")
    parser.add_argument("--tables", default="outputs/feature_tables")
    parser.add_argument("--jsonl-root", default="/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate", help="needed for --check-dataset")
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--expect-recordings", type=int, default=80)
    parser.add_argument("--check-dataset", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tables_root = Path(args.tables)
    directories = family_dirs(tables_root)
    if not directories:
        raise SystemExit(f"no feature tables under {tables_root} (expected <family>/index.json)")

    families: dict[str, dict[str, dict]] = {}
    indexes: dict[str, dict] = {}
    for directory in directories:
        index, summaries = summarize_family(directory, args.window_size, args.stride)
        families[directory.name] = summaries
        indexes[directory.name] = index
        print(f"[{directory.name}] recordings={len(summaries)}")

    failures: list[str] = []
    warnings: list[str] = []
    reference_name = "adf" if "adf" in families else next(iter(families))
    reference_keys = set(families[reference_name])

    for name, summaries in families.items():
        keys = set(summaries)
        missing = sorted(reference_keys - keys)
        extra = sorted(keys - reference_keys)
        if missing:
            failures.append(f"{name}: missing recordings {missing[:5]}{'...' if len(missing) > 5 else ''}")
        if extra:
            failures.append(f"{name}: unexpected recordings {extra[:5]}")
        if len(keys) != args.expect_recordings:
            failures.append(
                f"{name}: {len(keys)} recordings, expected {args.expect_recordings}"
            )
        nonfinite = sum(item["n_nonfinite"] for item in summaries.values())
        if nonfinite:
            failures.append(f"{name}: {nonfinite} non-finite values")
        channel_counts = sorted({item["n_channels"] for item in summaries.values()})
        if len(channel_counts) > 1:
            failures.append(
                f"{name}: channel count varies across recordings: {channel_counts} "
                "(the trainer needs one width for the whole family; rebuild this family)"
            )
        gapped = sum(1 for item in summaries.values() if item["n_frame_gaps"] > 0)
        if gapped:
            warnings.append(f"{name}: {gapped} recordings have non-contiguous frame_idx")

    frame_mismatch: list[str] = []
    window_mismatch: list[str] = []
    for key in sorted(reference_keys):
        frames = {
            name: families[name][key]["n_frames"]
            for name in families
            if key in families[name]
        }
        windows = {
            name: families[name][key]["n_windows"]
            for name in families
            if key in families[name]
        }
        if len(set(frames.values())) > 1:
            frame_mismatch.append(f"{key}: {frames}")
        if len(set(windows.values())) > 1:
            window_mismatch.append(f"{key}: {windows}")
    if frame_mismatch:
        failures.append(
            f"frame axis differs across families for {len(frame_mismatch)} recordings "
            f"(e.g. {frame_mismatch[0]})"
        )
    if window_mismatch:
        failures.append(
            f"window counts differ across families for {len(window_mismatch)} recordings "
            f"(e.g. {window_mismatch[0]})"
        )

    dataset_check: dict[str, object] = {}
    if args.check_dataset:
        if not args.jsonl_root:
            raise SystemExit("--check-dataset requires --jsonl-root")
        counts = dataset_window_counts(Path(args.jsonl_root), args.window_size, args.stride)
        differences = []
        for key, expected in sorted(counts.items()):
            for name, summaries in families.items():
                if key in summaries and summaries[key]["n_windows"] != expected:
                    differences.append(
                        f"{key}: {name}={summaries[key]['n_windows']} dataset={expected}"
                    )
        dataset_check = {
            "n_recordings": len(counts),
            "n_differences": len(differences),
            "examples": differences[:10],
        }
        if differences:
            failures.append(
                f"window counts differ from ADFWindowDataset for {len(differences)} cases "
                f"(e.g. {differences[0]})"
            )

    report = {
        "tables_root": str(tables_root),
        "window_size": args.window_size,
        "stride": args.stride,
        "reference_family": reference_name,
        "families": {
            name: {
                "n_recordings": len(summaries),
                "n_channels": sorted({item["n_channels"] for item in summaries.values()}),
                "total_frames": int(sum(item["n_frames"] for item in summaries.values())),
                "total_windows": int(sum(item["n_windows"] for item in summaries.values())),
                "mean_missing_rate": float(
                    np.mean([item["missing_rate"] for item in summaries.values()])
                ) if summaries else 0.0,
                "max_abs": float(max((item["max_abs"] for item in summaries.values()), default=0.0)),
                "source": indexes[name].get("source", ""),
            }
            for name, summaries in families.items()
        },
        "dataset_check": dataset_check,
        "warnings": warnings,
        "failures": failures,
    }
    report_path = tables_root / "validation_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print()
    for name, info in report["families"].items():
        print(
            f"  {name:9s} recordings={info['n_recordings']} channels={info['n_channels']} "
            f"frames={info['total_frames']} windows={info['total_windows']} "
            f"missing={info['mean_missing_rate']:.4f}"
        )
    for message in warnings:
        print(f"WARN  {message}")
    for message in failures:
        print(f"FAIL  {message}")
    print(f"report -> {report_path}")
    if failures:
        raise SystemExit(1)
    print("OK")


if __name__ == "__main__":
    main()
