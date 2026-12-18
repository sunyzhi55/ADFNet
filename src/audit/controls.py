"""对照任务：生成不含身份信息的标签。

- ``shuffle_identity``：在每个条件单元内随机置换身份标签。置换后身份标签在单元内
  仍然一致（每条录像一个标签），但跨单元不再一致，因此跨条件探针应回到机会水平；
  它同时是随机化检验的零分布生成器。"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .protocols import CELLS, cell_mask


def shuffle_identity(recording_df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """在每个单元内随机置换身份标签，返回新的录像表（行序不变）。"""
    out = recording_df.copy()
    subjects = out["subject_id"].astype(str).to_numpy().copy()
    for cell in CELLS:
        mask = cell_mask(out, cell)
        unique = sorted(set(subjects[mask]))
        if len(unique) < 2:
            continue
        permuted = rng.permutation(np.asarray(unique, dtype=object))
        mapping = {old: str(new) for old, new in zip(unique, permuted)}
        subjects[mask] = np.asarray([mapping[s] for s in subjects[mask]], dtype=object)
    out["subject_id"] = subjects
    return out
