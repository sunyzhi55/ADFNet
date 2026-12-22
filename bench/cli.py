"""Command-line entry points for the unified experiment suite."""

from __future__ import annotations

import argparse
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

from bench.aggregate import aggregate_main, aggregate_supple
from bench.config import BenchConfig, load_config


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--jsonl-root", default=None)
    parser.add_argument("--eye-root", default=None)
    parser.add_argument("--max-folds", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--force", action="store_true", default=None)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.cli",
        description="FatigueGuard unified feature/model/identity experiment suite",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_features = sub.add_parser("features", help="build and validate the 8 feature-family cache")
    _add_common(p_features)
    p_features.add_argument("--families", nargs="+", default=None)
    p_features.add_argument("--eye-offset", default=None, choices=["auto", "0", "1"])

    for name, help_text in (
        ("train-state", "train all state classifiers (model × family × seed)"),
        ("probe", "run 16-protocol identity probes from trained state checkpoints"),
    ):
        p = sub.add_parser(name, help=help_text)
        _add_common(p)
        p.add_argument("--models", nargs="+", default=None)
        p.add_argument("--families", nargs="+", default=None)
        p.add_argument("--seeds", nargs="+", type=int, default=None)
        p.add_argument("--gpu-ids", nargs="+", default=None)
        if name == "train-state":
            p.add_argument("--task-modes", nargs="+", default=None)

    p_train_one = sub.add_parser("train-one", help=argparse.SUPPRESS)
    _add_common(p_train_one)
    p_train_one.add_argument("--model", required=True)
    p_train_one.add_argument("--family", required=True)
    p_train_one.add_argument("--seed", required=True, type=int)
    p_train_one.add_argument(
        "--task-mode", choices=["all", "easy", "hard"], default="all"
    )

    p_probe_one = sub.add_parser("probe-one", help=argparse.SUPPRESS)
    _add_common(p_probe_one)
    p_probe_one.add_argument("--model", required=True)
    p_probe_one.add_argument("--family", required=True)
    p_probe_one.add_argument("--seed", required=True, type=int)

    p_agg = sub.add_parser("aggregate", help="aggregate main tables + significance tests")
    _add_common(p_agg)

    p_supple = sub.add_parser("supple", help="run supplementary experiments")
    _add_common(p_supple)
    p_supple.add_argument("--only", choices=["all", "same_recording", "synthetic"], default="all")
    p_supple.add_argument("--models", nargs="+", default=None)
    p_supple.add_argument("--families", nargs="+", default=None)
    p_supple.add_argument("--seeds", nargs="+", type=int, default=None)
    p_supple.add_argument("--gpu-ids", nargs="+", default=None)

    p_same_one = sub.add_parser("same-recording-one", help=argparse.SUPPRESS)
    _add_common(p_same_one)
    p_same_one.add_argument("--model", required=True)
    p_same_one.add_argument("--family", required=True)
    p_same_one.add_argument("--seed", required=True, type=int)

    p_agg_supple = sub.add_parser(
        "aggregate-supple", help="aggregate supplementary tables"
    )
    _add_common(p_agg_supple)
    return parser


def _overrides_from_args(args: argparse.Namespace) -> dict:
    overrides: dict = {}
    for name in ("output_root", "jsonl_root", "eye_root", "max_folds", "epochs", "force"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    for name in ("families", "models", "seeds", "gpu_ids", "task_modes"):
        value = getattr(args, name, None)
        if value is not None:
            overrides[name] = value
    if getattr(args, "eye_offset", None) is not None:
        overrides["eye_offset"] = args.eye_offset
    return overrides


def _cmd_features(args: argparse.Namespace) -> int:
    from bench.features import build_feature_cache, validate_feature_cache

    cfg = load_config(_overrides_from_args(args))
    print(
        f"[features] jsonl={cfg.jsonl_root} eye={cfg.eye_root} "
        f"families={len(cfg.families)} eye_offset={cfg.eye_offset}",
        flush=True,
    )
    manifest = build_feature_cache(
        cfg.jsonl_root,
        cfg.eye_root,
        cfg.feature_cache_dir,
        families=cfg.families,
        eye_offset=cfg.eye_offset,
        force=bool(cfg.force),
    )
    report = validate_feature_cache(cfg.feature_cache_dir, families=cfg.families)
    print(
        f"[features] cache={cfg.feature_cache_dir} families={len(manifest.get('families', manifest))} "
        f"validation_ok={report.get('ok', report)}",
        flush=True,
    )
    return 0


def _run_single_job(
    cfg: BenchConfig,
    job: tuple,
    *,
    kind: str,
    log_dir: Path,
    gpu: str | None,
    force: bool,
    extra_env: dict[str, str] | None = None,
) -> tuple[bool, str]:
    if len(job) == 4:
        model, family, seed, task_mode = job
    else:
        model, family, seed = job
        task_mode = "all"
    env = os.environ.copy()
    env.update(cfg.to_env())
    if force:
        env["BENCH_FORCE"] = "1"
    if extra_env:
        env.update(extra_env)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_suffix = f"__{task_mode}" if kind == "state" and task_mode != "all" else ""
    log_path = log_dir / f"{kind}__{model}__{family}__seed{seed}{log_suffix}.log"
    if kind == "state":
        cmd = [
            sys.executable,
            "-m",
            "bench.cli",
            "train-one",
            "--model",
            model,
            "--family",
            family,
            "--seed",
            str(seed),
            "--task-mode",
            str(task_mode),
        ]
    elif kind == "identity":
        cmd = [
            sys.executable,
            "-m",
            "bench.cli",
            "probe-one",
            "--model",
            model,
            "--family",
            family,
            "--seed",
            str(seed),
        ]
    elif kind == "same_recording":
        cmd = [
            sys.executable,
            "-m",
            "bench.cli",
            "same-recording-one",
            "--model",
            model,
            "--family",
            family,
            "--seed",
            str(seed),
        ]
    else:  # pragma: no cover
        raise ValueError(f"unknown job kind: {kind}")
    with open(log_path, "w", encoding="utf-8") as handle:
        result = subprocess.run(
            cmd,
            cwd=str(cfg.project_root),
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )
    return result.returncode == 0, str(log_path)


def _job_parts(job: tuple) -> tuple[str, str, int, str]:
    if len(job) == 4:
        model, family, seed, task_mode = job
    else:
        model, family, seed = job
        task_mode = "all"
    return str(model), str(family), int(seed), str(task_mode)


def _run_jobs_parallel(
    cfg: BenchConfig,
    jobs: list[tuple],
    *,
    kind: str,
    label: str,
    force: bool = False,
) -> None:
    if not jobs:
        print(f"[{label}] no jobs selected", flush=True)
        return
    log_dir = cfg.log_dir / ("main" if kind in ("state", "identity") else "Supple")
    log_dir.mkdir(parents=True, exist_ok=True)
    gpu_values = [str(g).strip() for g in cfg.gpu_ids if str(g).strip()]
    cpu_mode = (not gpu_values) or any(g.lower() in ("cpu", "none") for g in gpu_values)
    if cpu_mode:
        print(
            f"[{label}] {len(jobs)} job(s), CPU/serial mode "
            f"(set GPU_IDS=(0 1 ...) in shell/config.sh for multi-GPU)",
            flush=True,
        )
        for idx, job in enumerate(jobs, start=1):
            model, family, seed, task_mode = _job_parts(job)
            job_tag = f"{model}/{family}/seed{seed}" + (
                f"/{task_mode}" if kind == "state" and task_mode != "all" else ""
            )
            print(f"[{label}] {idx}/{len(jobs)} start {job_tag}", flush=True)
            ok, log_path = _run_single_job(
                cfg,
                job,
                kind=kind,
                log_dir=log_dir,
                gpu=None,
                force=force,
                extra_env={"CUDA_VISIBLE_DEVICES": "", "BENCH_DEVICE": "cpu"},
            )
            if not ok:
                tail = _tail(log_path)
                raise RuntimeError(f"{label} job failed: {job_tag}; log={log_path}\n{tail}")
            print(f"[{label}] {idx}/{len(jobs)} done {job_tag}", flush=True)
        return
    n_workers = min(len(gpu_values), len(jobs))
    work: queue.Queue = queue.Queue()
    for job in jobs:
        work.put(job)
    lock = threading.Lock()
    state = {"done": 0, "failed": []}
    print(
        f"[{label}] {len(jobs)} job(s), {n_workers} GPU worker(s): {gpu_values[:n_workers]}",
        flush=True,
    )

    def worker(gpu: str) -> None:
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            model, family, seed, task_mode = _job_parts(job)
            job_tag = f"{model}/{family}/seed{seed}" + (
                f"/{task_mode}" if kind == "state" and task_mode != "all" else ""
            )
            with lock:
                print(f"[{label}] start {job_tag} -> GPU {gpu}", flush=True)
            ok, log_path = _run_single_job(
                cfg, job, kind=kind, log_dir=log_dir, gpu=gpu, force=force
            )
            with lock:
                state["done"] += 1
                if ok:
                    print(
                        f"[{label}] {state['done']}/{len(jobs)} done "
                        f"{job_tag}",
                        flush=True,
                    )
                else:
                    state["failed"].append((job, log_path))
                    print(
                        f"[{label}] FAILED {job_tag}; log={log_path}",
                        flush=True,
                    )
            work.task_done()

    threads = [threading.Thread(target=worker, args=(gpu,), daemon=True) for gpu in gpu_values[:n_workers]]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if state["failed"]:
        job, log_path = state["failed"][0]
        raise RuntimeError(
            f"{len(state['failed'])} {label} job(s) failed; first={job}; log={log_path}\n{_tail(log_path)}"
        )


def _tail(path: str, lines: int = 25) -> str:
    try:
        content = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])
    except Exception:
        return ""


def _cmd_train_state(args: argparse.Namespace) -> int:
    cfg = load_config(_overrides_from_args(args))
    pairs = cfg.state_pairs()
    jobs = [
        (model, family, int(seed), task_mode)
        for model, family in pairs
        for seed in cfg.seeds
        for task_mode in cfg.task_modes
    ]
    _run_jobs_parallel(cfg, jobs, kind="state", label="state", force=bool(cfg.force))
    return 0


def _cmd_probe(args: argparse.Namespace) -> int:
    cfg = load_config(_overrides_from_args(args))
    pairs = cfg.probe_pairs()
    jobs = [(model, family, int(seed)) for model, family in pairs for seed in cfg.seeds]
    _run_jobs_parallel(cfg, jobs, kind="identity", label="identity", force=bool(cfg.force))
    return 0


def _cmd_train_one(args: argparse.Namespace) -> int:
    from bench.training import run_state_job

    cfg = load_config(_overrides_from_args(args))
    run_state_job(
        cfg,
        args.model,
        args.family,
        args.seed,
        task_mode=str(getattr(args, "task_mode", "all")),
        force=bool(cfg.force),
    )
    return 0


def _cmd_probe_one(args: argparse.Namespace) -> int:
    from bench.training import run_probe_job

    cfg = load_config(_overrides_from_args(args))
    run_probe_job(cfg, args.model, args.family, args.seed, force=bool(cfg.force))
    return 0


def _cmd_same_one(args: argparse.Namespace) -> int:
    from bench.supple import run_same_recording_job

    cfg = load_config(_overrides_from_args(args))
    run_same_recording_job(cfg, args.model, args.family, args.seed, force=bool(cfg.force))
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    cfg = load_config(_overrides_from_args(args))
    aggregate_main(cfg)
    return 0


def _cmd_supple(args: argparse.Namespace) -> int:
    from bench.supple import run_same_recording_job, run_synthetic

    overrides = _overrides_from_args(args)
    # `supple` has its own model/family/seed scope (BENCH_SUPPLE_*).  The
    # generic CLI flags must override that env-backed scope, not the main
    # experiment's `models/families/seeds`.
    if args.models is not None:
        overrides["supple_models"] = args.models
    if args.families is not None:
        overrides["supple_families"] = args.families
    if args.seeds is not None:
        overrides["supple_seeds"] = args.seeds
    cfg = load_config(overrides)
    if args.only in ("all", "synthetic"):
        run_synthetic(cfg, force=bool(cfg.force))
    if args.only in ("all", "same_recording"):
        pairs = cfg.supple_pairs()
        jobs = [
            (model, family, int(seed))
            for model, family in pairs
            for seed in cfg.supple_seeds
        ]
        _run_jobs_parallel(
            cfg, jobs, kind="same_recording", label="same_recording", force=bool(cfg.force)
        )
    return 0


def _cmd_aggregate_supple(args: argparse.Namespace) -> int:
    cfg = load_config(_overrides_from_args(args))
    aggregate_supple(cfg)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    handlers: dict[str, Callable[[argparse.Namespace], int]] = {
        "features": _cmd_features,
        "train-state": _cmd_train_state,
        "probe": _cmd_probe,
        "train-one": _cmd_train_one,
        "probe-one": _cmd_probe_one,
        "aggregate": _cmd_aggregate,
        "supple": _cmd_supple,
        "same-recording-one": _cmd_same_one,
        "aggregate-supple": _cmd_aggregate_supple,
    }
    return int(handlers[args.command](args))


if __name__ == "__main__":
    raise SystemExit(main())
