"""Configuration for the unified FatigueGuard experiment suite.

All runtime knobs can be edited in ``shell/config.sh`` (which exports
``BENCH_*`` variables).  Command-line flags are optional for debugging and
small local smoke runs.  The same module is shipped in both projects; only the
default model lists depend on ``project``.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FAMILIES: tuple[str, ...] = (
    "gaze_target_deviation",
    "gaze_target_deviation_adf",
    "eye_position",
    "eye_motion",
    "gaze_angular",
    "ear",
    "mar",
    "face_landmarks",
)
FAMILY_DIMS: dict[str, int] = {
    "gaze_target_deviation": 1,
    "gaze_target_deviation_adf": 3,
    "eye_position": 2,
    "eye_motion": 3,
    "gaze_angular": 2,
    "ear": 2,
    "mar": 1,
    "face_landmarks": 70,
}

ADFNET_MODELS: tuple[str, ...] = ("adfnet", "adfnet_t")
CONTRAST_MODELS: tuple[str, ...] = (
    "transformer",
    "lstm",
    "timesnet",
    "stafnet",
    "resnet1d",
    "logreg",
    "svm",
)
CONTRAST_DEEP_MODELS: tuple[str, ...] = (
    "transformer",
    "lstm",
    "timesnet",
    "stafnet",
    "resnet1d",
)
ALL_MODELS: tuple[str, ...] = ("adfnet", "adfnet_t") + CONTRAST_MODELS
MODEL_COMPARISON_MODELS: tuple[str, ...] = (
    "adfnet",
    "transformer",
    "lstm",
    "timesnet",
    "stafnet",
    "resnet1d",
    "logreg",
    "svm",
)
IDENTITY_MODEL_COMPARISON_MODELS: tuple[str, ...] = (
    "adfnet",
    "transformer",
    "lstm",
    "timesnet",
    "stafnet",
    "resnet1d",
)


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get("BENCH_" + name.upper(), default)


def _as_list(value: Any, default: Iterable[Any]) -> list[Any]:
    if value is None:
        return list(default)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        for sep in (",", ";"):
            text = text.replace(sep, " ")
        return [part for part in text.split() if part]
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _as_int(value: Any, default: int) -> int:
    if value is None or value == "":
        return int(default)
    return int(value)


def _as_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return float(default)
    return float(value)


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None or value == "":
        return bool(default)
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _split_list(value: Any, default: Iterable[Any]) -> list[str]:
    return [str(item) for item in _as_list(value, default)]


def _auto_data_root(env_name: str, candidates: Iterable[Path]) -> Path:
    raw = os.environ.get("BENCH_" + env_name.upper())
    if raw:
        return Path(raw).expanduser()
    candidates = list(candidates)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def _resolve_device(value: Any) -> str:
    text = str(value or "auto").strip()
    if text.lower() == "auto":
        # torch is imported lazily so config creation stays lightweight.
        try:
            import torch

            return "cuda:0" if torch.cuda.is_available() else "cpu"
        except Exception:  # pragma: no cover - torch is a hard dependency in practice
            return "cpu"
    if text.lower() == "cuda":
        return "cuda:0"
    return text


@dataclass
class BenchConfig:
    project: str
    project_root: Path
    jsonl_root: Path
    eye_root: Path
    output_root: Path
    families: list[str]
    models: list[str]
    task_modes: list[str]
    probe_models: list[str]
    seeds: list[int]
    supple_models: list[str]
    supple_families: list[str]
    supple_seeds: list[int]
    gpu_ids: list[str]
    max_folds: int = 0
    force: bool = False
    eye_offset: str = "auto"
    window_size: int = 256
    stride: int = 128
    inner_val: int = 2
    epochs: int = 200
    patience: int = 50
    batch_size: int = 64
    lr: float = 1.0e-3
    weight_decay: float = 5.0e-4
    grad_clip: float = 5.0
    monitor: str = "val_auc"
    lr_policy: str = "onecycle"
    pct_start: float = 0.1
    threshold: float = 0.5
    device: str = "auto"
    num_workers: int = 0
    ref_family: str = "gaze_target_deviation_adf"
    adfnet_encoder: str = "mamba"
    adfnet_full_families: list[str] = field(
        default_factory=lambda: ["gaze_target_deviation_adf"]
    )
    model_comparison_models: list[str] = field(
        default_factory=lambda: list(MODEL_COMPARISON_MODELS)
    )
    identity_model_comparison_models: list[str] = field(
        default_factory=lambda: list(IDENTITY_MODEL_COMPARISON_MODELS)
    )
    external_main_dirs: list[Path] = field(default_factory=list)
    probe_C: float = 1.0
    probe_max_iter: int = 3000
    dist_feature_window: int = 256
    dist_reference_samples: int = 512
    dist_eps: float = 1.0e-6
    same_rec_C: float = 1.0
    synth_strengths: list[float] = field(
        default_factory=lambda: [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
    )
    synth_repeats: int = 10
    synth_windows: int = 34
    synth_noise: float = 1.0
    synth_shift: float = 1.0
    synth_seed: int = 20261219

    # ── paths ────────────────────────────────────────────────────────
    @property
    def main_dir(self) -> Path:
        return self.output_root / "main"

    @property
    def state_dir(self) -> Path:
        return self.main_dir / "state"

    @property
    def identity_dir(self) -> Path:
        return self.main_dir / "identity"

    @property
    def supple_dir(self) -> Path:
        return self.output_root / "Supple"

    @property
    def cache_root(self) -> Path:
        return self.output_root / "cache"

    @property
    def feature_cache_dir(self) -> Path:
        # bench.features writes ``<cache_dir>/features/manifest.json`` and
        # ``<cache_dir>/features/<family>/*.npz``; passing ``outputs/cache``
        # therefore yields the clean layout ``outputs/cache/features/...``.
        return self.cache_root

    @property
    def checkpoint_root(self) -> Path:
        return self.output_root / "cache" / "checkpoints" / "state"

    @property
    def marker_root(self) -> Path:
        return self.output_root / "cache" / "markers"

    @property
    def log_dir(self) -> Path:
        return self.output_root / "logs"

    @property
    def deep_models(self) -> tuple[str, ...]:
        if self.project == "adfnet":
            return ADFNET_MODELS
        return CONTRAST_DEEP_MODELS

    def state_pairs(
        self,
        models: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
    ) -> list[tuple[str, str]]:
        models = list(self.models if models is None else models)
        families = list(self.families if families is None else families)
        pairs: list[tuple[str, str]] = []
        for model in models:
            if self.project == "adfnet" and model == "adfnet":
                model_families = [
                    f for f in self.adfnet_full_families if f in families or not families
                ]
                if not model_families:
                    model_families = list(self.adfnet_full_families)
            else:
                model_families = families
            for family in model_families:
                pairs.append((model, family))
        # preserve order, drop duplicates
        seen: set[tuple[str, str]] = set()
        unique: list[tuple[str, str]] = []
        for pair in pairs:
            if pair not in seen:
                seen.add(pair)
                unique.append(pair)
        return unique

    def probe_pairs(
        self,
        models: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
    ) -> list[tuple[str, str]]:
        return self.state_pairs(
            self.probe_models if models is None else models,
            self.families if families is None else families,
        )

    def supple_pairs(
        self,
        models: Iterable[str] | None = None,
        families: Iterable[str] | None = None,
    ) -> list[tuple[str, str]]:
        return self.state_pairs(
            self.supple_models if models is None else models,
            self.supple_families if families is None else families,
        )

    def to_env(self) -> dict[str, str]:
        """Serialize configuration to ``BENCH_*`` variables for child jobs."""
        values = asdict(self)
        env: dict[str, str] = {}
        list_fields = {
            "families",
            "models",
            "task_modes",
            "probe_models",
            "seeds",
            "supple_models",
            "supple_families",
            "supple_seeds",
            "gpu_ids",
            "adfnet_full_families",
            "model_comparison_models",
            "identity_model_comparison_models",
            "synth_strengths",
        }
        path_fields = {"project_root", "jsonl_root", "eye_root", "output_root"}
        for key, value in values.items():
            if key == "project_root":
                continue
            if key == "external_main_dirs":
                env["BENCH_EXTERNAL_MAIN_DIRS"] = ";".join(str(p) for p in value)
            elif key in list_fields:
                env["BENCH_" + key.upper()] = " ".join(str(v) for v in value)
            elif key in path_fields:
                env["BENCH_" + key.upper()] = str(value)
            else:
                env["BENCH_" + key.upper()] = str(value)
        return env


def _project_root() -> Path:
    return PROJECT_ROOT


def _default_project() -> str:
    env = os.environ.get("BENCH_PROJECT")
    if env:
        return env.strip().lower()
    return "adfnet" if PROJECT_ROOT.name.lower() == "adfnet" else "contrast"


def load_config(overrides: Mapping[str, Any] | None = None) -> BenchConfig:
    """Build a config from ``BENCH_*`` env vars plus optional overrides."""
    ov = dict(overrides or {})

    def pick(name: str, default: Any = None) -> Any:
        key = name.lower()
        if key in ov:
            return ov[key]
        return _env(name, default)

    project = str(pick("project", _default_project())).lower()
    if project not in ("adfnet", "contrast"):
        raise ValueError(f"unknown project: {project!r}")

    local_data = PROJECT_ROOT.parent / "Data"
    if "jsonl_root" in ov and ov["jsonl_root"]:
        jsonl_default = Path(ov["jsonl_root"]).expanduser()
    else:
        jsonl_default = _auto_data_root(
            "jsonl_root",
            [
                local_data / "20260826_after_tf_calibrate",
                Path("/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20260826_after_tf_calibrate"),
                Path("/bigdisk/shenxy/4080_2/2027ICML/Data/20260826_after_tf_calibrate"),
            ],
        )
    if "eye_root" in ov and ov["eye_root"]:
        eye_default = Path(ov["eye_root"]).expanduser()
    else:
        eye_default = _auto_data_root(
            "eye_root",
            [
                local_data / "20261219_hongmo_eye_metrics_results",
                Path("/bigdisk/shenxy/4080_2/Dataset/l2cs_tf_preprocess/20261219_hongmo_eye_metrics_results"),
                Path("/bigdisk/shenxy/4080_2/2027ICML/Data/20261219_hongmo_eye_metrics_results"),
                jsonl_default.parent / "20261219_hongmo_eye_metrics_results",
            ],
        )
    output_default = Path(
        pick("output_root", str(PROJECT_ROOT / "outputs"))
    ).expanduser()
    families = _split_list(pick("families", None), FAMILIES)
    unknown = [f for f in families if f not in FAMILY_DIMS]
    if unknown:
        raise ValueError(f"unknown feature families: {unknown}; supported={list(FAMILIES)}")

    if project == "adfnet":
        default_models = list(ADFNET_MODELS)
        default_probe = list(ADFNET_MODELS)
        allowed = set(ADFNET_MODELS)
    else:
        default_models = list(CONTRAST_MODELS)
        default_probe = list(CONTRAST_DEEP_MODELS)
        allowed = set(CONTRAST_MODELS)

    models = _split_list(pick("models", None), default_models)
    bad_models = [m for m in models if m not in allowed]
    if bad_models:
        raise ValueError(
            f"model(s) {bad_models} do not belong to project {project!r}; "
            f"supported={sorted(allowed)}"
        )
    probe_models = _split_list(pick("probe_models", None), default_probe)
    bad_probe = [m for m in probe_models if m not in allowed]
    if bad_probe:
        raise ValueError(f"unknown probe models: {bad_probe}")
    for m in probe_models:
        if m in ("logreg", "svm"):
            raise ValueError("logreg/svm are traditional state baselines and do not get identity probes")

    seeds = [int(v) for v in _as_list(pick("seeds", None), [25, 152, 8565])]
    if not seeds:
        raise ValueError("at least one seed is required")
    task_modes = _split_list(pick("task_modes", None), ["all", "easy", "hard"])
    bad_task_modes = [m for m in task_modes if m not in ("all", "easy", "hard")]
    if bad_task_modes:
        raise ValueError(
            f"unknown task modes: {bad_task_modes}; supported=['all', 'easy', 'hard']"
        )
    if not task_modes:
        raise ValueError("at least one task mode is required")
    supple_models = _split_list(pick("supple_models", None), probe_models)
    supple_families = _split_list(pick("supple_families", None), families)
    supple_seeds = [int(v) for v in _as_list(pick("supple_seeds", None), seeds)]
    bad_supple_models = [m for m in supple_models if m not in allowed]
    if bad_supple_models:
        raise ValueError(f"unknown supple models: {bad_supple_models}")
    if any(m in ("logreg", "svm") for m in supple_models):
        raise ValueError(
            "logreg/svm are traditional state baselines and do not support supplementary "
            "same-recording identity probes"
        )
    bad_supple_families = [f for f in supple_families if f not in FAMILY_DIMS]
    if bad_supple_families:
        raise ValueError(f"unknown supple families: {bad_supple_families}")
    if not supple_seeds:
        raise ValueError("at least one supple seed is required")

    external_raw = pick(
        "external_main_dirs",
        str(PROJECT_ROOT.parent / ("Fatigue-Contrast-exp" if project == "adfnet" else "ADFNet") / "outputs" / "main"),
    )
    if isinstance(external_raw, (list, tuple, set)):
        external_dirs = [Path(str(part)).expanduser() for part in external_raw if str(part).strip()]
    else:
        external_dirs = [
            Path(part.strip()).expanduser()
            for part in str(external_raw or "").replace(",", ";").split(";")
            if part.strip()
        ]

    full_families = _split_list(
        pick("adfnet_full_families", None), ["gaze_target_deviation_adf"]
    )
    if project != "adfnet":
        full_families = []

    cfg = BenchConfig(
        project=project,
        project_root=PROJECT_ROOT,
        jsonl_root=jsonl_default,
        eye_root=eye_default,
        output_root=output_default,
        families=families,
        models=models,
        task_modes=task_modes,
        probe_models=probe_models,
        seeds=seeds,
        supple_models=supple_models,
        supple_families=supple_families,
        supple_seeds=supple_seeds,
        gpu_ids=_split_list(pick("gpu_ids", None), []),
        max_folds=_as_int(pick("max_folds", None), 0),
        force=_as_bool(pick("force", None), False),
        eye_offset=str(pick("eye_offset", "auto")),
        window_size=_as_int(pick("window_size", None), 256),
        stride=_as_int(pick("stride", None), 128),
        inner_val=_as_int(pick("inner_val", None), 2),
        epochs=_as_int(pick("epochs", None), 200),
        patience=_as_int(pick("patience", None), 50),
        batch_size=_as_int(pick("batch_size", None), 64),
        lr=_as_float(pick("lr", None), 1.0e-3),
        weight_decay=_as_float(pick("weight_decay", None), 5.0e-4),
        grad_clip=_as_float(pick("grad_clip", None), 5.0),
        monitor=str(pick("monitor", "val_auc")),
        lr_policy=str(pick("lr_policy", "onecycle")),
        pct_start=_as_float(pick("pct_start", None), 0.1),
        threshold=_as_float(pick("threshold", None), 0.5),
        device=_resolve_device(pick("device", "auto")),
        num_workers=_as_int(pick("num_workers", None), 0),
        ref_family=str(pick("ref_family", "gaze_target_deviation_adf")),
        adfnet_encoder=str(pick("adfnet_encoder", "mamba")),
        adfnet_full_families=full_families,
        model_comparison_models=_split_list(
            pick("model_comparison_models", None), MODEL_COMPARISON_MODELS
        ),
        identity_model_comparison_models=_split_list(
            pick("identity_model_comparison_models", None),
            IDENTITY_MODEL_COMPARISON_MODELS,
        ),
        external_main_dirs=external_dirs,
        probe_C=_as_float(pick("probe_c", None), 1.0),
        probe_max_iter=_as_int(pick("probe_max_iter", None), 3000),
        dist_feature_window=_as_int(pick("dist_feature_window", None), 256),
        dist_reference_samples=_as_int(pick("dist_reference_samples", None), 512),
        dist_eps=_as_float(pick("dist_eps", None), 1.0e-6),
        same_rec_C=_as_float(pick("same_rec_c", None), 1.0),
        synth_strengths=[
            float(v)
            for v in _as_list(
                pick("synth_strengths", None), [0.0, 0.05, 0.1, 0.25, 0.5, 1.0]
            )
        ],
        synth_repeats=_as_int(pick("synth_repeats", None), 10),
        synth_windows=_as_int(pick("synth_windows", None), 34),
        synth_noise=_as_float(pick("synth_noise", None), 1.0),
        synth_shift=_as_float(pick("synth_shift", None), 1.0),
        synth_seed=_as_int(pick("synth_seed", None), 20261219),
    )
    if cfg.ref_family not in FAMILY_DIMS:
        raise ValueError(f"unknown ref_family: {cfg.ref_family}")
    if cfg.ref_family not in cfg.families:
        raise ValueError(
            f"REF_FAMILY={cfg.ref_family!r} must be one of FAMILIES={cfg.families}"
        )
    if cfg.monitor not in ("val_auc", "val_f1"):
        raise ValueError(
            f"MONITOR must be 'val_auc' or 'val_f1'; got {cfg.monitor!r}"
        )
    if cfg.inner_val < 1:
        raise ValueError("inner_val must be >= 1")
    return cfg


def with_overrides(cfg: BenchConfig, **overrides: Any) -> BenchConfig:
    return replace(cfg, **overrides)
