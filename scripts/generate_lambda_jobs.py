"""
生成 λ 分析批量 nohup 脚本
============================

根据三组实验配置（固定 λ / 调度对比 / max_lambda 搜索），生成一个 .sh 文件，
每条实验对应一条 nohup 命令，自动轮询分配到多张 GPU 上并行执行。

用法::

    # 生成脚本（默认 4 卡，easy+hard，LOSO）
    python scripts/generate_lambda_jobs.py --gpus 4

    # 自定义 GPU 列表
    python scripts/generate_lambda_jobs.py --gpus 0,1,2,3,4,5,6,7

    # 只生成固定 λ 实验
    python scripts/generate_lambda_jobs.py --mode fixed --gpus 2

    # 只生成 max_lambda 搜索
    python scripts/generate_lambda_jobs.py --mode max_lambda --gpus 4

    # 自定义 λ 列表 + 只跑 easy
    python scripts/generate_lambda_jobs.py --mode fixed --lambdas 0 0.1 0.5 1.0 3.0 --task-mode easy

    # 生成后直接执行
    python scripts/generate_lambda_jobs.py --gpus 4 --run

生成的脚本形如::

    #!/bin/bash
    # Auto-generated lambda analysis jobs
    # GPU 0: fixed_lambda_0.01_easy
    nohup python scripts/run_loso.py --task-mode easy \
        --lambda-schedule constant --grl-max-lambda 0.01 \
        --include-val-subjects \
        --exp-name lambda_fixed_0.01_easy \
        --output-dir ./outputs/lambda_analysis/fixed/lambda_0.01_easy \
        > ./outputs/lambda_analysis/fixed/lambda_0.01_easy.log 2>&1 &
    ...
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# ── 默认实验参数 ──
# DEFAULT_LAMBDAS = [0.0, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0, 2.0, 5.0]
DEFAULT_LAMBDAS = [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]
DEFAULT_SCHEDULES = ["constant", "linear", "sigmoid", "step"]
DEFAULT_MAX_LAMBDAS = [0.1, 0.5, 1.0, 2.0]


def lambda_tag(lambd: float) -> str:
    if lambd == 0.0:
        return "0"
    if lambd == int(lambd):
        return str(int(lambd))
    return f"{lambd:g}"


def build_jobs(args) -> list[dict]:
    """构造所有实验任务列表。"""
    jobs: list[dict] = []
    task_modes = args.task_mode

    # ── 1. 固定 λ 扫描 ──
    if args.mode in ("fixed", "all"):
        lambdas = args.lambdas if args.lambdas else DEFAULT_LAMBDAS
        for lambd in lambdas:
            for tm in task_modes:
                tag = lambda_tag(lambd)
                jobs.append({
                    "name": f"fixed_lambda_{tag}_{tm}",
                    "schedule": "constant",
                    "max_lambda": lambd,
                    "task_mode": tm,
                    "group": "fixed",
                })

    # ── 2. 调度策略对比 ──
    if args.mode in ("schedule", "all"):
        schedules = args.schedules if args.schedules else DEFAULT_SCHEDULES
        for sched in schedules:
            for tm in task_modes:
                jobs.append({
                    "name": f"sched_{sched}_{tm}",
                    "schedule": sched,
                    "max_lambda": args.schedule_max_lambda,
                    "task_mode": tm,
                    "group": "schedule",
                })

    # ── 3. max_lambda 上限搜索 ──
    if args.mode in ("max_lambda", "all"):
        max_lambdas = args.max_lambdas if args.max_lambdas else DEFAULT_MAX_LAMBDAS
        for ml in max_lambdas:
            for tm in task_modes:
                tag = lambda_tag(ml)
                jobs.append({
                    "name": f"maxlambda_{tag}_{tm}",
                    "schedule": "sigmoid",
                    "max_lambda": ml,
                    "task_mode": tm,
                    "group": "max_lambda",
                })

    return jobs


def generate_script(jobs: list[dict], args) -> str:
    """生成 bash 脚本内容。"""
    gpus = args.gpu_list
    n_gpus = len(gpus)
    output_base = args.output_base

    lines = [
        "#!/bin/bash",
        "# ═══════════════════════════════════════════════════════════",
        "# Auto-generated λ analysis jobs",
        f"# Total jobs: {len(jobs)}  |  GPUs: {gpus}",
        f"# Mode: {args.mode}  |  Task modes: {args.task_mode}",
        "# ═══════════════════════════════════════════════════════════",
        "",
        f"mkdir -p {output_base}",
        "",
    ]

    for idx, job in enumerate(jobs):
        gpu = gpus[idx % n_gpus]
        group_dir = f"{output_base}/{job['group']}"
        log_path = f"{group_dir}/{job['name']}.log"
        out_dir = f"{group_dir}/{job['name']}"

        cmd_parts = [
            f"CUDA_VISIBLE_DEVICES={gpu}",
            "nohup python scripts/run_loso.py",
            f"--config {args.config}",
            f"--task-mode {job['task_mode']}",
            f"--lambda-schedule {job['schedule']}",
            f"--grl-max-lambda {job['max_lambda']}",
            "--include-val-subjects",
            f"--exp-name {job['name']}",
            f"--output-dir {out_dir}",
        ]
        if args.max_folds is not None:
            cmd_parts.append(f"--max-folds {args.max_folds}")

        cmd = " \\\n    ".join(cmd_parts)
        lines.append(f"# [{idx+1}/{len(jobs)}] GPU {gpu}: {job['name']}")
        lines.append(f"mkdir -p {group_dir}")
        lines.append(f"{cmd} \\")
        lines.append(f"    > {log_path} 2>&1 &")
        lines.append("")

    lines.append("echo \"All jobs launched. Check logs in {}/\"".format(output_base))
    lines.append("wait")
    lines.append('echo "All jobs finished."')
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate nohup batch script for λ analysis experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--mode", choices=["fixed", "schedule", "max_lambda", "all"],
                   default="all",
                   help="Which experiment group to generate (default: all)")
    p.add_argument("--lambdas", type=float, nargs="+", default=None,
                   help="λ values for fixed mode")
    p.add_argument("--schedules", type=str, nargs="+", default=None,
                   choices=["constant", "linear", "sigmoid", "step"],
                   help="Schedules for schedule mode")
    p.add_argument("--max-lambdas", type=float, nargs="+", default=None,
                   help="max_lambda values for max_lambda mode")
    p.add_argument("--schedule-max-lambda", type=float, default=1.0,
                   help="max_lambda used in schedule comparison (default: 1.0)")
    p.add_argument("--task-mode", nargs="+", default=["easy", "hard"],
                   choices=["easy", "hard"])
    p.add_argument("--gpus", default="0,1,2,3",
                   help="GPU ids, comma-separated (default: 0,1,2,3)")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--output-base", default="./outputs/lambda_analysis")
    p.add_argument("--output-script", default=None,
                   help="Output .sh path (default: {output_base}/run_lambda_jobs.sh)")
    p.add_argument("--max-folds", type=int, default=None,
                   help="Limit folds per job (for quick testing)")
    p.add_argument("--run", action="store_true",
                   help="Generate AND immediately execute the script")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # 解析 GPU 列表
    args.gpu_list = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not args.gpu_list:
        print("Error: no GPUs specified", file=sys.stderr)
        sys.exit(1)

    jobs = build_jobs(args)
    if not jobs:
        print("No jobs generated. Check --mode and parameters.", file=sys.stderr)
        sys.exit(1)

    script_content = generate_script(jobs, args)

    # 输出路径（默认按 mode 区分文件名，避免三组实验互相覆盖）
    script_path = args.output_script or f"{args.output_base}/run_lambda_jobs_{args.mode}.sh"
    Path(script_path).parent.mkdir(parents=True, exist_ok=True)
    Path(script_path).write_text(script_content, encoding="utf-8")
    print(f"Generated {len(jobs)} jobs -> {script_path}")
    print(f"  GPUs: {args.gpu_list}")
    print(f"  Groups: {sorted(set(j['group'] for j in jobs))}")
    print()

    # 打印前几条预览
    preview_lines = script_content.split("\n")
    preview = "\n".join(preview_lines[:min(25, len(preview_lines))])
    print("--- Preview (first 25 lines) ---")
    print(preview)
    if len(preview_lines) > 25:
        print(f"  ... ({len(preview_lines) - 25} more lines)")
    print()

    if args.run:
        print("Executing...")
        subprocess.run(["bash", script_path], cwd=str(ROOT))
    else:
        print(f"To run: bash {script_path}")
        print(f"Or:     cd {ROOT} && bash {script_path}")


if __name__ == "__main__":
    main()
