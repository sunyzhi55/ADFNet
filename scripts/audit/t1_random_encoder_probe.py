"""T1.5c 无训练参照（二）：未训练编码器上的身份探针。

作用
----
用未训练的时序编码器（与同一分类器结构相同）前向所有窗口，再跑同一套探针。
通道先做全数据 z-score（不使用标签）。

输入
----
- ``--tables``、``--families``。
- ``--encoder lstm|mamba|transformer``（默认 lstm，CPU 可跑）、``--inits``（随机
  初始化个数）、``--hidden``、``--layers``、``--dropout``。
- ``--window-size``、``--stride``、``--batch-size``、``--device``、
  ``--same-condition-folds``。

输出（``--out``）
----------------
与 ``t1_raw_feature_probe.py`` 相同；``runs.csv`` 的 ``seed`` 列是初始化编号。

判据
----
与 ``t1_raw_feature_probe.py`` 相同。

运行::

    python scripts/audit/t1_random_encoder_probe.py --tables outputs/feature_tables \
        --families adf gaze face ear blink --encoder lstm --inits 3 \
        --out outputs/probe_audit/random_encoder"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import run_pooled, run_same_condition  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import RECORDING_COLUMNS, WINDOW_COLUMNS, recording_table_from_windows  # noqa: E402
from data.feature_families.common import load_table, read_index, window_starts  # noqa: E402
from models.mamba_encoder import (  # noqa: E402
    LSTMTemporalEncoder,
    MambaTemporalEncoder,
    TransformerTemporalEncoder,
)


def build_encoder(name: str, input_dim: int, hidden: int, layers: int, dropout: float):
    if name == "lstm":
        return LSTMTemporalEncoder(input_dim, hidden, layers, dropout)
    if name == "mamba":
        return MambaTemporalEncoder(input_dim, hidden, layers, dropout)
    if name == "transformer":
        return TransformerTemporalEncoder(input_dim, hidden, layers, dropout)
    raise SystemExit(f"unknown encoder: {name}")


@torch.no_grad()
def encode_recording(encoder, X: np.ndarray, starts: np.ndarray, window_size: int, device, batch_size: int) -> np.ndarray:
    parts: list[np.ndarray] = []
    for index in range(0, len(starts), batch_size):
        chunk = starts[index : index + batch_size]
        batch = np.stack([X[int(s) : int(s) + window_size] for s in chunk], axis=0)
        tensor = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32)).to(device)
        parts.append(encoder(tensor).float().cpu().numpy())
    return np.concatenate(parts, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Identity probes on a randomly initialised encoder")
    parser.add_argument("--tables", default="outputs/feature_tables")
    parser.add_argument("--families", nargs="+", default=["adf", "gaze", "face", "ear", "blink"])
    parser.add_argument("--encoder", choices=["lstm", "mamba", "transformer"], default="lstm")
    parser.add_argument("--inits", type=int, default=3)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--same-condition-folds", type=int, default=5)
    parser.add_argument("--out", default="outputs/probe_audit/random_encoder")
    args = parser.parse_args()

    device = torch.device(args.device)
    results: list[dict] = []
    for family in args.families:
        root = Path(args.tables) / family
        if not (root / "index.json").exists():
            print(f"[skip] {family}: no feature tables")
            continue
        index = read_index(root / "index.json")
        tables: dict[str, tuple[np.ndarray, np.ndarray, dict]] = {}
        total = None
        total_sq = None
        count = 0
        for row in index.get("recordings", []):
            key = str(row["recording_id"])
            table = load_table(root / f"{key}.npz")
            starts = window_starts(table.n_frames, args.window_size, args.stride)
            tables[key] = (table.X, starts, row)
            values = table.X.astype(np.float64)
            total = values.sum(axis=0) if total is None else total + values.sum(axis=0)
            total_sq = np.square(values).sum(axis=0) if total_sq is None else total_sq + np.square(values).sum(axis=0)
            count += values.shape[0]
        mean = total / max(count, 1)
        std = np.sqrt(np.maximum(total_sq / max(count, 1) - np.square(mean), 0.0))
        std = np.where(std < 1e-6, 1.0, std)
        input_dim = next(iter(tables.values()))[0].shape[1]

        for init in range(args.inits):
            torch.manual_seed(1000 + init)
            encoder = build_encoder(args.encoder, input_dim, args.hidden, args.layers, args.dropout)
            encoder.to(device).eval()
            window_rows: list[dict] = []
            for key, (X, starts, row) in tables.items():
                scaled = ((X - mean) / std).astype(np.float32)
                features = encode_recording(
                    encoder, scaled, starts, args.window_size, device, args.batch_size,
                )
                for window_idx, vector in enumerate(features):
                    window_rows.append(
                        {
                            "recording_id": key,
                            "subject_id": str(row["subject_id"]),
                            "task_type": str(row["task_type"]).lower(),
                            "label": int(row["label"]),
                            "window_idx": int(window_idx),
                            "feature": vector.astype(np.float32),
                        }
                    )
            windows = pd.DataFrame(window_rows, columns=list(WINDOW_COLUMNS))
            recording_df = recording_table_from_windows(windows)[list(RECORDING_COLUMNS)]
            subjects = sorted(recording_df["subject_id"].astype(str).unique())
            for fold_index, heldout in enumerate(subjects):
                rec = recording_df[recording_df["subject_id"].astype(str) != heldout].reset_index(drop=True)
                for result in run_pooled(rec, ProbeSpec(), seed=0):
                    result.update(
                        {"family": family, "seed": init, "fold": heldout,
                         "model_tag": f"random_{args.encoder}"}
                    )
                    results.append(result)
                if fold_index < args.same_condition_folds:
                    win = windows[windows["subject_id"].astype(str) != heldout].reset_index(drop=True)
                    for result in run_same_condition(win, ProbeSpec(level="window"), seed=0):
                        result.update(
                            {"family": family, "seed": init, "fold": heldout,
                             "model_tag": f"random_{args.encoder}"}
                        )
                        results.append(result)
            print(f"[{family}] init={init} windows={len(windows)}")

    runs = runs_frame(results)
    tables_out: dict[str, pd.DataFrame] = {}
    if not runs.empty:
        tables_out["pooled_summary"] = summarize(
            runs[runs["axis"] != "same_condition"], ["family", "protocol", "axis"]
        )
        tables_out["same_condition_summary"] = summarize(
            runs[runs["axis"] == "same_condition"], ["family", "cell"]
        )
    save_outputs(
        args.out, results, tables=tables_out, title="T1.5c Randomly initialised encoder",
        notes=[
            f"编码器：{args.encoder}（hidden={args.hidden}, layers={args.layers}），随机初始化，未训练。",
            "通道先做全数据 z-score（无标签）。",
            "seed 列是随机初始化编号。",
        ],
    )
    if not runs.empty:
        with pd.option_context("display.width", 220, "display.max_rows", 200):
            print(tables_out["pooled_summary"].to_string(index=False))


if __name__ == "__main__":
    main()
