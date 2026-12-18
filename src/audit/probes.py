"""身份探针族：录像级 / 窗口级、线性 / 非线性、k-shot、C 与 PCA 扫描。

只依赖 numpy / pandas / scikit-learn。所有拟合（标准化器、PCA、分类器）
都只接触探针训练侧；测试侧只做变换与预测。

录像级探针与 ``src/training/probe.py`` 的 ``evaluate_protocol`` 在
``ProbeSpec(kind="logreg", level="recording", C=1.0)`` 下逐位一致，
因此可以与既有产物做回归校验。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd

from .protocols import (
    RECORDING_COLUMNS,
    Protocol,
    protocol_axis,
    split_protocol,
)

PROBE_KINDS: tuple[str, ...] = ("logreg", "svm_rbf", "mlp", "gbdt")
PROBE_LEVELS: tuple[str, ...] = ("recording", "window")


@dataclass(frozen=True)
class ProbeSpec:
    """一个探针口径。

    Attributes:
        kind: 分类器族（``logreg`` / ``svm_rbf`` / ``mlp`` / ``gbdt``）。
        level: ``recording``（录像级特征）或 ``window``（窗口级训练）。
        C: 线性 / SVM 的正则强度；其余分类器忽略。
        pca_dim: 非空时在标准化后做 PCA（仅在训练侧拟合）。
        k_shot: 窗口级训练时每条训练录像取的窗口数；``None`` 表示全部。
        class_weight: 传给支持它的分类器；``None`` 表示不加权。
        seed: 分类器随机种子。
    """

    kind: str = "logreg"
    level: str = "recording"
    C: float = 1.0
    pca_dim: int | None = None
    k_shot: int | None = None
    class_weight: str | None = "balanced"
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in PROBE_KINDS:
            raise ValueError(f"unknown probe kind: {self.kind!r}")
        if self.level not in PROBE_LEVELS:
            raise ValueError(f"unknown probe level: {self.level!r}")
        if self.C <= 0:
            raise ValueError("C must be positive")
        if self.pca_dim is not None and self.pca_dim < 1:
            raise ValueError("pca_dim must be >= 1")
        if self.k_shot is not None:
            if self.level != "window":
                raise ValueError("k_shot only applies to window-level probes")
            if self.k_shot < 1:
                raise ValueError("k_shot must be >= 1")

    @property
    def name(self) -> str:
        parts = [self.level, self.kind]
        if self.pca_dim is not None:
            parts.append(f"pca{self.pca_dim}")
        if self.k_shot is not None:
            parts.append(f"k{self.k_shot}")
        if self.kind in ("logreg", "svm_rbf") and self.C != 1.0:
            parts.append(f"C{self.C:g}")
        return "_".join(parts)


def _require_sklearn():
    try:
        import sklearn  # noqa: F401
    except ImportError as exc:  # pragma: no cover - 环境相关
        raise ImportError(
            "audit.probes requires scikit-learn; install it in the experiment environment"
        ) from exc


def make_classifier(spec: ProbeSpec, seed: int):
    """按口径构造分类器（未拟合）。"""
    _require_sklearn()
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.neural_network import MLPClassifier
    from sklearn.svm import SVC

    if spec.kind == "logreg":
        return LogisticRegression(
            C=spec.C,
            penalty="l2",
            solver="lbfgs",
            max_iter=3000,
            class_weight=spec.class_weight,
            random_state=seed,
        )
    if spec.kind == "svm_rbf":
        return SVC(
            C=spec.C,
            kernel="rbf",
            class_weight=spec.class_weight,
            probability=True,
            random_state=seed,
        )
    if spec.kind == "mlp":
        return MLPClassifier(
            hidden_layer_sizes=(128,),
            max_iter=1000,
            random_state=seed,
        )
    if spec.kind == "gbdt":
        return HistGradientBoostingClassifier(max_iter=200, random_state=seed)
    raise ValueError(f"unknown probe kind: {spec.kind!r}")


def fit_predict(
    x_train: np.ndarray,
    y_train: Sequence,
    x_test: np.ndarray,
    spec: ProbeSpec,
    seed: int | None = None,
) -> dict:
    """标准化（仅训练侧）→ 可选 PCA → 分类器；返回预测与训练侧准确率。"""
    _require_sklearn()
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    seed = spec.seed if seed is None else int(seed)
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    y_train = np.asarray(y_train)
    if x_train.ndim != 2 or x_test.ndim != 2:
        raise ValueError("x_train and x_test must be 2-D")
    if x_train.shape[1] != x_test.shape[1]:
        raise ValueError("train/test feature widths differ")
    if len(x_train) != len(y_train):
        raise ValueError("x_train and y_train length mismatch")

    scaler = StandardScaler()
    xt = scaler.fit_transform(x_train)
    xv = scaler.transform(x_test)
    if spec.pca_dim is not None:
        n_components = min(int(spec.pca_dim), xt.shape[1], xt.shape[0])
        pca = PCA(n_components=n_components, random_state=seed)
        xt = pca.fit_transform(xt)
        xv = pca.transform(xv)

    clf = make_classifier(spec, seed)
    clf.fit(xt, y_train)
    prediction = np.asarray(clf.predict(xv)).astype(str)
    scores = clf.predict_proba(xv) if hasattr(clf, "predict_proba") else None
    train_prediction = np.asarray(clf.predict(xt)).astype(str)
    return {
        "prediction": prediction,
        "scores": None if scores is None else np.asarray(scores, dtype=np.float64),
        "classes": np.asarray(clf.classes_).astype(str),
        "train_accuracy": float(np.mean(train_prediction == y_train.astype(str))),
    }


def _per_identity_recall(y_true: np.ndarray, y_pred: np.ndarray) -> pd.DataFrame:
    frame = pd.DataFrame({"subject_id": y_true, "correct": y_true == y_pred})
    grouped = frame.groupby("subject_id", sort=True)["correct"]
    out = grouped.agg(["mean", "size"]).reset_index()
    out.columns = ["subject_id", "recall", "n"]
    return out


def _summarize(
    *,
    protocol: str,
    axis: str,
    spec: ProbeSpec,
    y_train: np.ndarray,
    y_true: np.ndarray,
    prediction: np.ndarray,
    recording_ids: np.ndarray,
    train_accuracy: float,
    window_accuracy: float | None = None,
    n_train_units: int | None = None,
) -> dict:
    n_classes = int(len(np.unique(y_train)))
    accuracy = float(np.mean(prediction == y_true))
    per_identity = _per_identity_recall(y_true, prediction)
    n_predicted = int(len(np.unique(prediction)))
    result = {
        "protocol": protocol,
        "axis": axis,
        "probe": spec.name,
        "probe_kind": spec.kind,
        "probe_level": spec.level,
        "n_train": int(len(y_train) if n_train_units is None else n_train_units),
        "n_test": int(len(y_true)),
        "n_classes": n_classes,
        "chance": float(1.0 / n_classes),
        "accuracy": accuracy,
        "balanced_accuracy": float(per_identity["recall"].mean()),
        "train_accuracy": float(train_accuracy),
        "n_predicted_classes": n_predicted,
        "degenerate": bool(n_predicted <= 1),
        "predictions": pd.DataFrame(
            {
                "recording_id": recording_ids,
                "subject_id": y_true,
                "prediction": prediction,
                "correct": prediction == y_true,
            }
        ),
        "per_identity": per_identity,
    }
    if window_accuracy is not None:
        result["window_accuracy"] = float(window_accuracy)
    return result


def run_recording_probe(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    spec: ProbeSpec,
    *,
    protocol: str = "",
    axis: str = "",
    seed: int | None = None,
) -> dict:
    """录像级探针：每条录像一个特征向量。"""
    if spec.level != "recording":
        raise ValueError("run_recording_probe requires a recording-level ProbeSpec")
    missing = set(RECORDING_COLUMNS) - set(train_df.columns)
    if missing:
        raise ValueError(f"train table missing columns: {sorted(missing)}")
    x_train = np.stack(train_df["feature"].to_numpy(), axis=0)
    x_test = np.stack(test_df["feature"].to_numpy(), axis=0)
    y_train = train_df["subject_id"].astype(str).to_numpy()
    y_true = test_df["subject_id"].astype(str).to_numpy()
    out = fit_predict(x_train, y_train, x_test, spec, seed=seed)
    return _summarize(
        protocol=protocol,
        axis=axis,
        spec=spec,
        y_train=y_train,
        y_true=y_true,
        prediction=out["prediction"],
        recording_ids=test_df["recording_id"].astype(str).to_numpy(),
        train_accuracy=out["train_accuracy"],
    )


def select_k_windows(window_df: pd.DataFrame, k: int) -> pd.DataFrame:
    """每条录像按时间等距取 ``k`` 个窗口（确定性，不依赖随机数）。

    输入表的索引可以是任意值（例如被筛选过的子集）；分组一律按位置计算。
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    keep: list[int] = []
    for _, idx in window_df.groupby("recording_id", sort=False).indices.items():
        pos = np.asarray(idx, dtype=int)  # 位置索引，与 DataFrame 的 index 标签无关
        order = np.argsort(window_df["window_idx"].to_numpy()[pos], kind="stable")
        pos = pos[order]
        n = len(pos)
        take = min(int(k), n)
        chosen = np.unique(np.round(np.linspace(0, n - 1, take)).astype(int))
        keep.extend(pos[chosen].tolist())
    return window_df.iloc[sorted(keep)].reset_index(drop=True)


def run_window_probe(
    train_windows: pd.DataFrame,
    test_windows: pd.DataFrame,
    spec: ProbeSpec,
    *,
    protocol: str = "",
    axis: str = "",
    seed: int | None = None,
) -> dict:
    """窗口级训练 + 录像级聚合评估。

    训练：每条训练录像的全部窗口（或 ``k_shot`` 个）。
    评估：逐窗口预测；再按录像平均预测概率，取 argmax 作为录像级预测。
    """
    if spec.level != "window":
        raise ValueError("run_window_probe requires a window-level ProbeSpec")
    required = {"recording_id", "subject_id", "window_idx", "feature"}
    for name, frame in (("train", train_windows), ("test", test_windows)):
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{name} window table missing columns: {sorted(missing)}")

    train_used = (
        train_windows
        if spec.k_shot is None
        else select_k_windows(train_windows, spec.k_shot)
    )
    x_train = np.stack(train_used["feature"].to_numpy(), axis=0)
    x_test = np.stack(test_windows["feature"].to_numpy(), axis=0)
    y_train = train_used["subject_id"].astype(str).to_numpy()
    y_test_window = test_windows["subject_id"].astype(str).to_numpy()
    out = fit_predict(x_train, y_train, x_test, spec, seed=seed)
    prediction = out["prediction"]
    window_accuracy = float(np.mean(prediction == y_test_window))

    if out["scores"] is not None:
        scores = pd.DataFrame(out["scores"], columns=out["classes"])
        scores["recording_id"] = test_windows["recording_id"].astype(str).to_numpy()
        mean_scores = scores.groupby("recording_id", sort=False).mean()
        recording_ids = mean_scores.index.to_numpy().astype(str)
        recording_prediction = mean_scores.to_numpy().argmax(axis=1)
        recording_prediction = mean_scores.columns.to_numpy().astype(str)[recording_prediction]
    else:  # 没有概率输出时退化为多数投票
        votes = pd.DataFrame(
            {
                "recording_id": test_windows["recording_id"].astype(str).to_numpy(),
                "prediction": prediction,
            }
        )
        recording_prediction = (
            votes.groupby("recording_id", sort=False)["prediction"]
            .agg(lambda s: s.value_counts().index[0])
            .to_numpy()
            .astype(str)
        )
        recording_ids = (
            votes.groupby("recording_id", sort=False).size().index.to_numpy().astype(str)
        )

    truth = (
        test_windows.assign(recording_id=test_windows["recording_id"].astype(str))
        .groupby("recording_id", sort=False)["subject_id"]
        .first()
    )
    y_true = truth.reindex(recording_ids).astype(str).to_numpy()
    return _summarize(
        protocol=protocol,
        axis=axis,
        spec=spec,
        y_train=y_train,
        y_true=y_true,
        prediction=recording_prediction,
        recording_ids=recording_ids,
        train_accuracy=out["train_accuracy"],
        window_accuracy=window_accuracy,
        n_train_units=int(train_used["recording_id"].nunique()),
    )


def run_protocol(
    recording_df: pd.DataFrame,
    protocol: Protocol,
    spec: ProbeSpec,
    *,
    seed: int | None = None,
    expected_per_subject: int | None = None,
    window_df: pd.DataFrame | None = None,
) -> dict:
    """按协议切分后跑一个探针。窗口级探针需要传入 ``window_df``。"""
    train_df, test_df = split_protocol(
        recording_df, protocol, expected_per_subject=expected_per_subject
    )
    axis = protocol_axis(protocol)
    if spec.level == "recording":
        return run_recording_probe(
            train_df, test_df, spec, protocol=protocol.name, axis=axis, seed=seed
        )
    if window_df is None:
        raise ValueError("window-level probes need window_df")
    train_ids = set(train_df["recording_id"].astype(str))
    test_ids = set(test_df["recording_id"].astype(str))
    train_windows = window_df[window_df["recording_id"].astype(str).isin(train_ids)]
    test_windows = window_df[window_df["recording_id"].astype(str).isin(test_ids)]
    return run_window_probe(
        train_windows, test_windows, spec, protocol=protocol.name, axis=axis, seed=seed
    )


def predictions_long(results: Sequence[dict], extra: dict | None = None) -> pd.DataFrame:
    """把多个探针结果的逐样本预测拼成一张长表，便于落盘与复核。"""
    frames = []
    for result in results:
        frame = result["predictions"].copy()
        frame.insert(0, "probe", result["probe"])
        frame.insert(0, "axis", result["axis"])
        frame.insert(0, "protocol", result["protocol"])
        for key, value in (extra or {}).items():
            frame[key] = value
        frames.append(frame)
    if not frames:
        return pd.DataFrame(
            columns=["protocol", "axis", "probe", "recording_id", "subject_id", "prediction", "correct"]
        )
    return pd.concat(frames, ignore_index=True)


def metrics_frame(results: Sequence[dict], extra: dict | None = None) -> pd.DataFrame:
    """把多个探针结果汇总成一行一条的指标表（不含逐样本预测）。"""
    rows = []
    for result in results:
        row = {
            key: value
            for key, value in result.items()
            if key not in ("predictions", "per_identity")
        }
        for key, value in (extra or {}).items():
            row[key] = value
        rows.append(row)
    return pd.DataFrame(rows)
