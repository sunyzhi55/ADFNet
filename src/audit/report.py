"""审计产物的落盘与一页报告（纯标准库 + pandas）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(key): _jsonable(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(value) for value in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(path: str | Path, payload: Any) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(_jsonable(payload), handle, indent=2, ensure_ascii=False)
    return target


def write_csv(path: str | Path, frame: pd.DataFrame, *, index: bool = False) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(target, index=index)
    return target


def markdown_table(frame: pd.DataFrame, float_format: str = "{:.4f}") -> str:
    """DataFrame -> Markdown 表格（不依赖 tabulate）。"""
    if frame.empty:
        return "_(empty)_"
    columns = list(frame.columns)
    header = "| " + " | ".join(str(c) for c in columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    lines = [header, rule]
    for _, row in frame.iterrows():
        cells = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                cells.append("nan" if not np.isfinite(value) else float_format.format(value))
            elif isinstance(value, (bool, np.bool_)):
                cells.append("yes" if bool(value) else "no")
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(
    path: str | Path,
    title: str,
    sections: Sequence[tuple[str, Any]],
) -> Path:
    """写一页 Markdown 报告。

    ``sections`` 的每项是 (小标题, 内容)；内容可以是字符串、DataFrame、
    dict（渲染成 ``key: value`` 列表）或 (DataFrame, float_format)。
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for heading, content in sections:
        lines.append(f"## {heading}")
        lines.append("")
        if isinstance(content, tuple) and len(content) == 2 and isinstance(content[0], pd.DataFrame):
            lines.append(markdown_table(content[0], content[1]))
        elif isinstance(content, pd.DataFrame):
            lines.append(markdown_table(content))
        elif isinstance(content, dict):
            for key, value in content.items():
                if isinstance(value, float):
                    text = "nan" if not np.isfinite(value) else f"{value:.4f}"
                else:
                    text = str(value)
                lines.append(f"- **{key}**: {text}")
        else:
            lines.append(str(content))
        lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")
    return target


def flatten_results(results: Iterable[dict], drop: Sequence[str] = ("predictions", "per_identity")) -> pd.DataFrame:
    """探针结果列表 -> 一行一条的指标表。"""
    rows = []
    for result in results:
        rows.append({key: value for key, value in result.items() if key not in drop})
    return pd.DataFrame(rows)
