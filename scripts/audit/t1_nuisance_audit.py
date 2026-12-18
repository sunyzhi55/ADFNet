"""T1.7 混杂 / 会话审计。

作用
----
检验两件事：

1. 状态标签（alert / sleepy）能否只靠非行为量预测；
2. 身份能否只靠非行为量解码。

非行为量指人脸框几何、检测置信度、视线方向向量、校准前后偏差与残差、帧号
间隔、关键点数。它们描述采集条件与检测质量，不是被试的行为。本脚本直接从
jsonl 计算这些量，不依赖特征表。

输入
----
- ``--jsonl-root``：80 个 jsonl（缺省取 ``configs/default.yaml`` 的 ``data.root``）。

输出（``--out``，默认 ``outputs/probe_audit/nuisance``）
------------------------------------------------------
- ``protocol_table.csv``：每条录像一行——帧数、帧号范围、跳帧次数、时长、平均
  置信度、低置信度帧占比、pitch / yaw 均值、人脸框均值、校准前后偏差均值与残差。
- ``nonbehaviour_state_loso.csv``：留一被试、只用非行为量做状态分类的逐折结果
  （窗口级 AUC / ACC，录像级 ACC / AUC）。
- ``within_subject_feature_auc.csv``：每个非行为量在被试内区分 alert / sleepy 的 AUC。
- ``runs.csv`` / ``predictions.csv`` / ``per_identity.csv``：非行为量上的身份探针
  （四种混合协议与同条件前后半）。
- ``identity_pooled_summary.csv`` / ``identity_same_condition_summary.csv``：上述汇总。
- ``summary.json``：仅非行为量的 LOSO 窗口 AUC 均值与 ``confounded`` 标志。
- ``report.md``：一页汇总。

判据
----
- 仅非行为量的 LOSO 窗口 AUC ≥ 0.9：状态标签可由采集条件预测，基准被混杂，
  先修数据管线再谈任何主张。
- 非行为量身份探针在任务轴明显高于机会：任务轴的身份残留来自采集条件或校准，
  不应解释为"任务绑定的个体策略"。

运行::

    python scripts/audit/t1_nuisance_audit.py --out outputs/probe_audit/nuisance
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _common import runs_frame, save_outputs, summarize  # noqa: E402

from audit.pipeline import run_pooled, run_same_condition  # noqa: E402
from audit.probes import ProbeSpec  # noqa: E402
from audit.protocols import (  # noqa: E402
    RECORDING_COLUMNS,
    WINDOW_COLUMNS,
    recording_table_from_windows,
)
from data.feature_families.common import (  # noqa: E402
    default_jsonl_root,
    fill_missing,
    frame_idx_from_records,
    recording_key,
    window_starts,
)
from data.io import discover_sequences, iter_jsonl  # noqa: E402

FEATURE_NAMES: tuple[str, ...] = (
    "bbox_cx",
    "bbox_cy",
    "bbox_w",
    "bbox_h",
    "bbox_aspect",
    "confidence",
    "gaze_x",
    "gaze_y",
    "gaze_z",
    "deviation_before",
    "deviation_after",
    "calib_residual",
    "frame_gap",
    "n_landmarks",
)
BBOX_FIELDS: tuple[str, ...] = ("face_detection_bbox", "RetinaFace_bbox")
LANDMARK_FIELDS: tuple[str, ...] = ("facial_landmark_35", "RetinaFace_landmarks")


def _numbers(value) -> list[float]:
    """把列表或字符串编码的数值列表解析成 ``list[float]``；解析失败返回空列表。"""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            return []
    if not isinstance(value, (list, tuple)):
        return []
    out: list[float] = []
    for item in value:
        try:
            out.append(float(item))
        except (TypeError, ValueError):
            return []
    return out


def _bbox(record: dict) -> tuple[float, float, float, float] | None:
    """人脸框 ``(x1, y1, x2, y2)``；缺失或退化时返回 ``None``。"""
    for field in BBOX_FIELDS:
        numbers = _numbers(record.get(field))
        if len(numbers) >= 4:
            x1, y1, x2, y2 = numbers[:4]
            if x2 > x1 and y2 > y1:
                return x1, y1, x2, y2
    return None


def _landmark_count(record: dict) -> float:
    for field in LANDMARK_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                continue
        if isinstance(value, (list, tuple)) and value:
            return float(len(value))
    return 0.0


def nonbehaviour_frames(records: list[dict]) -> np.ndarray:
    """逐帧非行为量矩阵 ``[n_frames, 14]``；缺失位置为 NaN。"""
    n = len(records)
    X = np.full((n, len(FEATURE_NAMES)), np.nan, dtype=np.float64)
    for position, record in enumerate(records):
        box = _bbox(record)
        if box is not None:
            x1, y1, x2, y2 = box
            X[position, 0] = (x1 + x2) / 2.0
            X[position, 1] = (y1 + y2) / 2.0
            X[position, 2] = x2 - x1
            X[position, 3] = y2 - y1
            X[position, 4] = (x2 - x1) / (y2 - y1)
        try:
            X[position, 5] = float(record.get("confidence"))
        except (TypeError, ValueError):
            pass
        gaze = _numbers(record.get("gaze_xyz"))
        if len(gaze) >= 3:
            X[position, 6:9] = gaze[:3]
        try:
            before = float(record.get("deviation_px_before_calibrate"))
            after = float(record.get("deviation_px_after_calibrate"))
        except (TypeError, ValueError):
            before = after = float("nan")
        X[position, 9] = before
        X[position, 10] = after
        if np.isfinite(before) and np.isfinite(after):
            X[position, 11] = before - after
        X[position, 13] = _landmark_count(record)
    frame_idx = frame_idx_from_records(records)
    if n > 1:
        X[1:, 12] = np.clip(np.diff(frame_idx) - 1, 0, None)
    X[0, 12] = 0.0
    return X


def load_all(jsonl_root: Path, window_size: int, stride: int):
    """读全部 jsonl，返回 (协议表, 录像表, 窗口表)。"""
    sequences = discover_sequences(jsonl_root)
    if not sequences:
        raise SystemExit(f"no jsonl sequences under {jsonl_root}")
    protocol_rows: list[dict] = []
    window_rows: list[dict] = []
    for info in sequences:
        records = list(iter_jsonl(info.path))
        if not records:
            continue
        key = recording_key(info.subject_id, info.task_type, info.label)
        frame_idx = frame_idx_from_records(records)
        X, _missing_rate = fill_missing(nonbehaviour_frames(records))
        for window_idx, start in enumerate(window_starts(len(records), window_size, stride)):
            window_rows.append(
                {
                    "recording_id": key,
                    "subject_id": str(info.subject_id),
                    "task_type": str(info.task_type).lower(),
                    "label": int(info.label),
                    "window_idx": int(window_idx),
                    "feature": X[int(start) : int(start) + window_size].mean(axis=0).astype(np.float32),
                }
            )
        timestamps = np.asarray(
            [float(r.get("timestamp", np.nan)) for r in records], dtype=np.float64
        )
        finite = timestamps[np.isfinite(timestamps)]
        confidence = X[:, 5]
        protocol_rows.append(
            {
                "recording_id": str(info.path),
                "recording_key": key,
                "subject_id": str(info.subject_id),
                "task_type": str(info.task_type).lower(),
                "label": int(info.label),
                "n_frames": len(records),
                "frame_idx_first": int(frame_idx[0]),
                "frame_idx_last": int(frame_idx[-1]),
                "n_frame_gaps": int(np.sum(np.diff(frame_idx) != 1)),
                "duration_sec": float(finite[-1] - finite[0]) if len(finite) > 1 else float("nan"),
                "mean_confidence": float(np.mean(confidence)),
                "frac_low_confidence": float(np.mean(confidence < 0.5)),
                "pitch_mean": float("nan"),
                "yaw_mean": float("nan"),
                "bbox_cx_mean": float(np.mean(X[:, 0])),
                "bbox_cy_mean": float(np.mean(X[:, 1])),
                "bbox_w_mean": float(np.mean(X[:, 2])),
                "bbox_h_mean": float(np.mean(X[:, 3])),
                "deviation_before_mean": float(np.mean(X[:, 9])),
                "deviation_after_mean": float(np.mean(X[:, 10])),
                "calib_residual_mean": float(np.mean(X[:, 11])),
                "n_landmarks_mean": float(np.mean(X[:, 13])),
            }
        )
        pose = np.asarray(
            [_numbers(r.get("pitch_yaw_rad"))[:2] or [np.nan, np.nan] for r in records],
            dtype=np.float64,
        )
        protocol_rows[-1]["pitch_mean"] = float(np.nanmean(pose[:, 0]))
        protocol_rows[-1]["yaw_mean"] = float(np.nanmean(pose[:, 1]))
    if not window_rows:
        raise SystemExit(f"{jsonl_root}: no windows")
    windows = pd.DataFrame(window_rows, columns=list(WINDOW_COLUMNS))
    recording_df = recording_table_from_windows(windows)[list(RECORDING_COLUMNS)]
    return pd.DataFrame(protocol_rows), recording_df, windows


def loso_state_classifier(windows: pd.DataFrame, max_train_windows: int, seed: int) -> pd.DataFrame:
    """留一被试、只用非行为量做状态分类；返回逐折指标。"""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    rows: list[dict] = []
    subjects = sorted(windows["subject_id"].astype(str).unique())
    for heldout in subjects:
        train = windows[windows["subject_id"].astype(str) != heldout]
        test = windows[windows["subject_id"].astype(str) == heldout]
        x_train = np.stack(train["feature"].to_numpy())
        y_train = train["label"].to_numpy().astype(int)
        x_test = np.stack(test["feature"].to_numpy())
        y_test = test["label"].to_numpy().astype(int)
        if max_train_windows and len(train) > max_train_windows:
            rng = np.random.default_rng([seed, len(rows)])
            keep = rng.choice(len(train), size=max_train_windows, replace=False)
            x_train, y_train = x_train[keep], y_train[keep]
        scaler = StandardScaler()
        x_train_s = scaler.fit_transform(x_train)
        x_test_s = scaler.transform(x_test)
        clf = LogisticRegression(C=1.0, max_iter=3000, class_weight="balanced", random_state=seed)
        clf.fit(x_train_s, y_train)
        proba = clf.predict_proba(x_test_s)[:, 1]
        pred = (proba >= 0.5).astype(int)
        recording = (
            pd.DataFrame({"recording_id": test["recording_id"].to_numpy(), "y": y_test, "p": proba})
            .groupby("recording_id", sort=False)
            .mean()
        )
        recording_pred = (recording["p"] >= 0.5).astype(int)
        rows.append(
            {
                "heldout_subject": heldout,
                "n_test_windows": int(len(test)),
                "window_auc": float(roc_auc_score(y_test, proba)) if len(np.unique(y_test)) > 1 else float("nan"),
                "window_acc": float(np.mean(pred == y_test)),
                "recording_acc": float(
                    np.mean(recording_pred.to_numpy() == recording["y"].to_numpy().astype(int))
                ),
                "recording_auc": float(roc_auc_score(recording["y"].astype(int), recording["p"]))
                if recording["y"].nunique() > 1 else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def within_subject_auc(recording_df: pd.DataFrame) -> pd.DataFrame:
    """每个非行为量在被试内区分 alert / sleepy 的 AUC（跨被试取中位数与均值）。"""
    from sklearn.metrics import roc_auc_score

    features = np.stack(recording_df["feature"].to_numpy())
    rows: list[dict] = []
    for column, name in enumerate(FEATURE_NAMES):
        aucs: list[float] = []
        for _subject, group in recording_df.groupby("subject_id", sort=True):
            positions = group.index.to_numpy()
            values = features[positions, column]
            labels = group["label"].to_numpy().astype(int)
            if len(np.unique(labels)) < 2 or np.allclose(values, values[0]):
                continue
            auc = roc_auc_score(labels, values)
            aucs.append(float(max(auc, 1.0 - auc)))
        if not aucs:
            continue
        rows.append(
            {
                "feature": name,
                "n_subjects": len(aucs),
                "median_auc": float(np.median(aucs)),
                "mean_auc": float(np.mean(aucs)),
                "frac_auc_ge_0.9": float(np.mean(np.asarray(aucs) >= 0.9)),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Session / non-behavioural confound audit")
    parser.add_argument("--jsonl-root", default=None,
                        help="default: data.root in configs/default.yaml")
    parser.add_argument("--window-size", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--max-train-windows", type=int, default=0,
                        help="subsample training windows per fold (0 = all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="outputs/probe_audit/nuisance")
    args = parser.parse_args()

    jsonl_root = args.jsonl_root or default_jsonl_root(ROOT)
    if not jsonl_root:
        raise SystemExit("--jsonl-root is required (or data.root in configs/default.yaml)")
    protocol, recording_df, windows = load_all(
        Path(jsonl_root), args.window_size, args.stride,
    )
    print(f"recordings={len(recording_df)} windows={len(windows)}")

    # 1. 仅非行为量的状态分类
    state_rows = loso_state_classifier(windows, args.max_train_windows, args.seed)
    mean_window_auc = float(state_rows["window_auc"].mean())

    # 2. 非行为量上的身份探针
    results: list[dict] = []
    subjects = sorted(recording_df["subject_id"].astype(str).unique())
    for heldout in subjects:
        rec = recording_df[recording_df["subject_id"].astype(str) != heldout].reset_index(drop=True)
        for result in run_pooled(rec, ProbeSpec(), seed=args.seed):
            result.update({"seed": args.seed, "fold": heldout, "model_tag": "nonbehaviour"})
            results.append(result)
        win = windows[windows["subject_id"].astype(str) != heldout].reset_index(drop=True)
        for result in run_same_condition(win, ProbeSpec(level="window"), seed=args.seed):
            result.update({"seed": args.seed, "fold": heldout, "model_tag": "nonbehaviour"})
            results.append(result)

    # 3. 逐特征被试内 AUC
    feature_auc = within_subject_auc(recording_df)

    runs = runs_frame(results)
    tables: dict[str, pd.DataFrame] = {
        "nonbehaviour_state_loso": state_rows,
        "within_subject_feature_auc": feature_auc,
        "protocol_table": protocol,
    }
    if not runs.empty:
        tables["identity_pooled_summary"] = summarize(
            runs[runs["axis"] != "same_condition"], ["protocol", "axis"]
        )
        tables["identity_same_condition_summary"] = summarize(
            runs[runs["axis"] == "same_condition"], ["cell"]
        )

    verdict = (
        "仅非行为量的 LOSO 窗口 AUC ≥ 0.9：状态标签可由采集条件预测，基准被混杂。"
        if mean_window_auc >= 0.9
        else "仅非行为量的 LOSO 窗口 AUC < 0.9：状态标签不能由非行为量单独预测。"
    )
    notes = [
        f"仅非行为量 LOSO 窗口 AUC 均值 = {mean_window_auc:.4f}。{verdict}",
        "非行为量：" + "、".join(FEATURE_NAMES) + "。",
        "身份探针每折留一被试（19 类，机会 1/19）；同条件为每条录像前后半。",
    ]
    save_outputs(
        args.out, results, tables=tables, title="T1.7 Non-behavioural confound audit",
        notes=notes,
        extra_json={
            "nonbehaviour_loso_window_auc_mean": mean_window_auc,
            "nonbehaviour_loso_window_acc_mean": float(state_rows["window_acc"].mean()),
            "nonbehaviour_loso_recording_acc_mean": float(state_rows["recording_acc"].mean()),
            "confounded": bool(mean_window_auc >= 0.9),
        },
    )
    print(state_rows.describe().loc[["mean", "std"]].to_string())
    print(verdict)
    if not feature_auc.empty:
        print(feature_auc.sort_values("median_auc", ascending=False).head(8).to_string(index=False))


if __name__ == "__main__":
    main()
