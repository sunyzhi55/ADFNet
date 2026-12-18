"""位移预算与对齐变换（纯 numpy）。

作用
----
跨条件身份探针的准确率低，有两种解释：表征里没有身份信息；身份信息存在，但条件
位移远大于身份散布，探针退化为常数预测。本模块给出可比的量与逐步去除位移的变换：

- 条件位移 Δ（条件均值间的 Mahalanobis 距离）；
- 身份散布 S_id（条件内被试质心间的平均欧氏距离）；
- 位移比 R = Δ / S_id；
- 对齐变换：条件均值中心化、CORAL、判别方向残差化；
- 条件内身份子空间在两个条件之间的主角度。

所有协方差都做收缩正则，避免小样本下奇异。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .protocols import STATES, TASKS, condition_mask

ALIGNMENTS: tuple[str, ...] = ("none", "center", "coral", "lda")


# ── 线性代数工具 ──────────────────────────────────────────────────────


def _sym_eigh(matrix: np.ndarray, floor: float = 1e-10) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = 0.5 * (matrix + matrix.T)
    eigvals, eigvecs = np.linalg.eigh(matrix)
    eigvals = np.clip(eigvals, floor, None)
    return eigvals, eigvecs


def sym_sqrt(matrix: np.ndarray) -> np.ndarray:
    """对称正定矩阵的平方根。"""
    eigvals, eigvecs = _sym_eigh(matrix)
    return (eigvecs * np.sqrt(eigvals)) @ eigvecs.T


def sym_inv_sqrt(matrix: np.ndarray) -> np.ndarray:
    """对称正定矩阵的逆平方根。"""
    eigvals, eigvecs = _sym_eigh(matrix)
    return (eigvecs * (1.0 / np.sqrt(eigvals))) @ eigvecs.T


def sym_inverse(matrix: np.ndarray) -> np.ndarray:
    eigvals, eigvecs = _sym_eigh(matrix)
    return (eigvecs * (1.0 / eigvals)) @ eigvecs.T


def regularized_covariance(
    x: np.ndarray,
    shrinkage: float = 0.1,
    *,
    center: bool = True,
) -> np.ndarray:
    """样本协方差 + 向单位阵的线性收缩。"""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError("x must be 2-D")
    n, d = x.shape
    if n < 2:
        raise ValueError("need at least 2 samples for a covariance")
    xc = x - x.mean(axis=0, keepdims=True) if center else x
    cov = (xc.T @ xc) / (n - 1)
    if shrinkage <= 0:
        return cov
    lam = float(shrinkage)
    target = np.eye(d) * (np.trace(cov) / d)
    return (1.0 - lam) * cov + lam * target


# ── 对齐变换 ──────────────────────────────────────────────────────────


def center_conditions(x_train: np.ndarray, x_test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """条件均值中心化：两侧各自减去自己的均值。

    测试侧均值只用条件标签（协议本身已知），不使用任何身份标签；
    这是直推式（transductive）但无标签泄漏的变换。
    """
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    return (
        x_train - x_train.mean(axis=0, keepdims=True),
        x_test - x_test.mean(axis=0, keepdims=True),
    )


def coral_align(
    x_train: np.ndarray,
    x_test: np.ndarray,
    shrinkage: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """CORAL：把训练侧的协方差对齐到测试侧（两侧先各自中心化）。"""
    x_train = np.asarray(x_train, dtype=np.float64)
    x_test = np.asarray(x_test, dtype=np.float64)
    train_c = x_train - x_train.mean(axis=0, keepdims=True)
    test_c = x_test - x_test.mean(axis=0, keepdims=True)
    cov_s = regularized_covariance(train_c, shrinkage, center=False)
    cov_t = regularized_covariance(test_c, shrinkage, center=False)
    transform = sym_inv_sqrt(cov_s) @ sym_sqrt(cov_t)
    return train_c @ transform, test_c


def lda_direction(
    x: np.ndarray,
    y: np.ndarray,
    shrinkage: float = 0.1,
) -> np.ndarray:
    """二类 LDA 判别方向（单位范数）：Σ_w^{-1} (μ1 − μ0)。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y)
    classes = np.unique(y)
    if len(classes) != 2:
        raise ValueError(f"lda_direction needs exactly 2 classes; got {len(classes)}")
    x0 = x[y == classes[0]]
    x1 = x[y == classes[1]]
    if len(x0) < 2 or len(x1) < 2:
        raise ValueError("each class needs at least 2 samples")
    cov = 0.5 * (
        regularized_covariance(x0, shrinkage) + regularized_covariance(x1, shrinkage)
    )
    direction = sym_inverse(cov) @ (x1.mean(axis=0) - x0.mean(axis=0))
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError("degenerate LDA direction")
    return direction / norm


def residualize(x: np.ndarray, direction: np.ndarray) -> np.ndarray:
    """去掉给定方向上的分量（方向须为单位范数）。"""
    x = np.asarray(x, dtype=np.float64)
    direction = np.asarray(direction, dtype=np.float64)
    norm = float(np.linalg.norm(direction))
    if norm <= 0:
        raise ValueError("direction must be non-zero")
    direction = direction / norm
    return x - np.outer(x @ direction, direction)


def apply_alignment(
    name: str,
    x_train: np.ndarray,
    x_test: np.ndarray,
    *,
    lda_fit_x: np.ndarray | None = None,
    lda_fit_y: np.ndarray | None = None,
    shrinkage: float = 0.1,
) -> tuple[np.ndarray, np.ndarray]:
    """按名称应用对齐变换。

    ``lda`` 需要 ``lda_fit_x`` / ``lda_fit_y``：判别方向在"训练侧被试的
    两种条件录像"上拟合（只用条件标签，不用身份标签）。
    """
    if name == "none":
        return np.asarray(x_train, dtype=np.float64), np.asarray(x_test, dtype=np.float64)
    if name == "center":
        return center_conditions(x_train, x_test)
    if name == "coral":
        return coral_align(x_train, x_test, shrinkage)
    if name == "lda":
        if lda_fit_x is None or lda_fit_y is None:
            raise ValueError("lda alignment needs lda_fit_x and lda_fit_y")
        direction = lda_direction(lda_fit_x, lda_fit_y, shrinkage)
        return residualize(x_train, direction), residualize(x_test, direction)
    raise ValueError(f"unknown alignment: {name!r}")


# ── 位移预算 ──────────────────────────────────────────────────────────


def mahalanobis_shift(
    x_a: np.ndarray,
    x_b: np.ndarray,
    shrinkage: float = 0.1,
) -> dict[str, float]:
    """两个条件特征云的均值差：Mahalanobis 距离与欧氏距离。"""
    x_a = np.asarray(x_a, dtype=np.float64)
    x_b = np.asarray(x_b, dtype=np.float64)
    if len(x_a) < 2 or len(x_b) < 2:
        raise ValueError("each condition needs at least 2 samples")
    pooled = 0.5 * (
        regularized_covariance(x_a, shrinkage) + regularized_covariance(x_b, shrinkage)
    )
    diff = x_a.mean(axis=0) - x_b.mean(axis=0)
    quad = float(diff @ sym_inverse(pooled) @ diff)
    return {
        "mahalanobis": float(np.sqrt(max(quad, 0.0))),
        "euclidean": float(np.linalg.norm(diff)),
    }


def subject_centroids(x: np.ndarray, subjects: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每个被试的质心。返回 (质心矩阵 [n_subjects, d], 被试 id)。"""
    x = np.asarray(x, dtype=np.float64)
    subjects = np.asarray(subjects).astype(str)
    ids = np.unique(subjects)
    centroids = np.stack([x[subjects == sid].mean(axis=0) for sid in ids], axis=0)
    return centroids, ids


def identity_spread(x: np.ndarray, subjects: np.ndarray) -> float:
    """身份散布：被试质心两两之间的平均欧氏距离。"""
    centroids, ids = subject_centroids(x, subjects)
    if len(ids) < 2:
        return float("nan")
    diffs = centroids[:, None, :] - centroids[None, :, :]
    dist = np.linalg.norm(diffs, axis=-1)
    iu = np.triu_indices(len(ids), k=1)
    return float(dist[iu].mean())


def identity_subspace(
    x: np.ndarray,
    subjects: np.ndarray,
    k: int = 5,
) -> np.ndarray:
    """条件内身份子空间：被试质心（去均值）的前 k 个主方向，列正交。"""
    centroids, ids = subject_centroids(x, subjects)
    if len(ids) < 2:
        raise ValueError("identity subspace needs at least 2 subjects")
    centered = centroids - centroids.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    k = int(min(k, vt.shape[0]))
    return vt[:k].T


def principal_angle_cosines(basis_a: np.ndarray, basis_b: np.ndarray) -> np.ndarray:
    """两个子空间之间的主角度余弦（降序）。"""
    basis_a = np.asarray(basis_a, dtype=np.float64)
    basis_b = np.asarray(basis_b, dtype=np.float64)
    if basis_a.shape[0] != basis_b.shape[0]:
        raise ValueError("bases must live in the same ambient dimension")
    singular = np.linalg.svd(basis_a.T @ basis_b, compute_uv=False)
    return np.clip(singular, 0.0, 1.0)


def axis_conditions(axis: str) -> tuple[str, str]:
    """轴名 -> 该轴的两个条件。"""
    if axis == "state":
        return STATES
    if axis == "task":
        return TASKS
    raise ValueError(f"unknown axis: {axis!r}")


def shift_budget(
    recording_df: pd.DataFrame,
    axis: str,
    *,
    shrinkage: float = 0.1,
) -> dict[str, float]:
    """一条轴的位移预算：位移、身份散布、位移比。

    身份散布在两个条件内分别计算后取平均；位移用两侧全部录像。
    """
    cond_a, cond_b = axis_conditions(axis)
    mask_a = condition_mask(recording_df, cond_a)
    mask_b = condition_mask(recording_df, cond_b)
    x_a = np.stack(recording_df.loc[mask_a, "feature"].to_numpy(), axis=0)
    x_b = np.stack(recording_df.loc[mask_b, "feature"].to_numpy(), axis=0)
    subjects_a = recording_df.loc[mask_a, "subject_id"].astype(str).to_numpy()
    subjects_b = recording_df.loc[mask_b, "subject_id"].astype(str).to_numpy()
    shift = mahalanobis_shift(x_a, x_b, shrinkage)
    spread_a = identity_spread(x_a, subjects_a)
    spread_b = identity_spread(x_b, subjects_b)
    spread = float(np.nanmean([spread_a, spread_b]))
    return {
        "axis": axis,
        "condition_a": cond_a,
        "condition_b": cond_b,
        "shift_mahalanobis": shift["mahalanobis"],
        "shift_euclidean": shift["euclidean"],
        "identity_spread": spread,
        "identity_spread_a": spread_a,
        "identity_spread_b": spread_b,
        "shift_ratio": float(shift["mahalanobis"] / spread) if spread > 0 else float("nan"),
    }


def subspace_angles(
    recording_df: pd.DataFrame,
    axis: str,
    *,
    k: int = 5,
) -> dict[str, object]:
    """一条轴上，两个条件内身份子空间之间的主角度余弦。"""
    cond_a, cond_b = axis_conditions(axis)
    bases = []
    for cond in (cond_a, cond_b):
        mask = condition_mask(recording_df, cond)
        x = np.stack(recording_df.loc[mask, "feature"].to_numpy(), axis=0)
        subjects = recording_df.loc[mask, "subject_id"].astype(str).to_numpy()
        bases.append(identity_subspace(x, subjects, k))
    cosines = principal_angle_cosines(bases[0], bases[1])
    return {
        "axis": axis,
        "k": int(bases[0].shape[1]),
        "cosines": cosines.tolist(),
        "mean_cosine": float(cosines.mean()),
        "min_cosine": float(cosines.min()),
        "max_cosine": float(cosines.max()),
    }
