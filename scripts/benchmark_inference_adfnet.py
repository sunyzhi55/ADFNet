"""
ADFNet 推理时长基准测试

给定一个 JSONL 文件（每行一帧，30fps），计算视频时长，
然后对 ADFNet 测量单窗口推理耗时（默认 100 轮取平均），输出到 CSV。

输入与 benchmark_inference.py 完全一致：相同的 JSONL 读取、ADF 窗口构建、
归一化与测量方式。模型部分仅测试本项目的 ADFNet。

ADFNet 推理路径（与 scripts/evaluate_checkpoint 一致）：
    outputs = model(adf, dist_stats=dist_stats, grl_lambda=0.0)
其中 dist_stats 为分布分支特征（Gamma 对数似然 + Wasserstein + Soft-DTW），
在真实推理中是预计算后传入的。本脚本默认测量「纯网络前向」耗时（dist_stats
预计算，与对比基线测纯网络前向的口径一致）；如需把分布特征计算也计入单次
推理成本，加 --include-dist-feats。

使用方法:
    python benchmark_inference_adfnet.py <jsonl_file> [--device cuda] [--rounds 100] [--window_size 256]
    python benchmark_inference_adfnet.py ./test.jsonl --device cuda --include-dist-feats

输出:
    - 终端打印视频时长 + ADFNet 推理耗时
    - inference_time_adfnet.csv (同目录)
"""
import sys
import csv
import json
import time
import argparse
from pathlib import Path

import numpy as np
import torch

# ---- 把 src/ 加入导入路径，复用项目内的模型与分布模块 ----
PROJECT_ROOT = Path(__file__).parent
SRC_DIR = PROJECT_ROOT / "src"
sys.path.insert(0, str(SRC_DIR))

from models.adfnet import ADFNet                       # noqa: E402
from models.distribution import ReferenceDistribution   # noqa: E402

# ========================================================================== #
#  配置                                                                        #
# ========================================================================== #

OUTPUT_CSV = PROJECT_ROOT / "inference_time_adfnet.csv"
CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"

FPS = 30  # 帧率

# 与 configs/default.yaml 中 model 段一致的架构默认值（无 config 时回退使用）
DEFAULT_MODEL_CFG = {
    "input_dim": 3,
    "dist_feat_dim": 3,
    "dist_hidden_dim": 32,
    "dist_out_dim": 64,
    "mamba_dim": 128,
    "mamba_layers": 2,
    "fusion_dim": 192,
    "n_subjects": 20,
    "dropout": 0.2,
}
DEFAULT_DIST_CFG = {
    "feature_window": 256,
    "reference_samples": 512,
    "soft_dtw_reference_samples": 64,
    "soft_dtw_gamma": 1.0,
    "eps": 1.0e-6,
}


# ========================================================================== #
#  工具函数                                                                    #
# ========================================================================== #

def sliding_mean(values: np.ndarray, window_size: int) -> np.ndarray:
    """滑动窗口局部均值"""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 1:
        raise ValueError("sliding_mean expects a 1-D array")
    if window_size <= 1:
        return values.copy()
    n = len(values)
    cumsum = np.cumsum(np.insert(values, 0, 0.0))
    idx = np.arange(n)
    starts = np.maximum(0, idx - window_size + 1)
    counts = (idx - starts + 1).astype(np.float32)
    out = (cumsum[1:] - cumsum[starts]) / counts
    return out.astype(np.float32)


def compute_adf(drift: np.ndarray, local_mean_size: int = 16) -> np.ndarray:
    """由一维 drift 序列计算 ADF 三通道特征，返回 (T, 3)"""
    drift = np.asarray(drift, dtype=np.float32)
    if drift.size == 0:
        return drift.reshape(0, 3)
    diff = np.diff(drift, prepend=drift[:1]).astype(np.float32)
    local_mean = sliding_mean(drift, local_mean_size)
    return np.stack([drift, diff, local_mean], axis=-1).astype(np.float32)


# ========================================================================== #
#  JSONL 读取                                                                 #
# ========================================================================== #

def load_jsonl(jsonl_path: str, feature_name: str = "deviation_px_before_calibrate"):
    """读取 JSONL 文件，提取 drift 序列

    Args:
        jsonl_path: JSONL 文件路径
        feature_name: 提取的特征字段名

    Returns:
        drift: np.ndarray, shape (T,)
        num_frames: int
    """
    drifts = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            frame = json.loads(line)
            val = frame.get(feature_name, None)
            if val is None:
                # 尝试 GAIPAT 字段
                val = frame.get("deviation_cm", 0.0)
            drifts.append(float(val))

    drift = np.array(drifts, dtype=np.float32)
    return drift, len(drifts)


def build_window(drift: np.ndarray, window_size: int = 256,
                 per_sample_norm: bool = True, local_mean_size: int = 16):
    """从 drift 序列构建一个 ADF 窗口

    Args:
        drift: (T,) 原始 drift 序列
        window_size: 窗口大小
        per_sample_norm: 是否做 Min-Max 归一化
        local_mean_size: sliding mean 窗口

    Returns:
        window_adf: (W, 3) ADF 三通道特征
    """
    # 截取前 window_size 帧（如果不足则补零）
    if len(drift) >= window_size:
        drift = drift[:window_size]
    else:
        drift = np.pad(drift, (0, window_size - len(drift)), mode="constant")

    # per-sample Min-Max normalization
    if per_sample_norm:
        d_min, d_max = drift.min(), drift.max()
        if d_max - d_min > 1e-8:
            drift = (drift - d_min) / (d_max - d_min)
        else:
            drift = np.zeros_like(drift)

    # ADF 3-channel: (W, 3)
    window_adf = compute_adf(drift, local_mean_size)
    return window_adf


# ========================================================================== #
#  配置 / 模型构建                                                             #
# ========================================================================== #

def load_cfg():
    """读取 configs/default.yaml；失败则返回 None（回退到内置默认值）。"""
    try:
        from utils.config import load_config
        if CONFIG_PATH.exists():
            return load_config(str(CONFIG_PATH))
    except Exception as e:
        print(f"  [WARN] 无法加载 {CONFIG_PATH.name}，使用内置默认架构: {e}")
    return None


def build_adfnet(device, cfg=None):
    """构建 ADFNet（与训练配置一致的架构，随机权重）。

    推理耗时只取决于架构（层宽/层数/序列长度），与具体权重无关，
    因此无需加载 checkpoint。
    """
    if cfg is not None:
        model_cfg = dict(cfg.get("model", DEFAULT_MODEL_CFG))
    else:
        model_cfg = dict(DEFAULT_MODEL_CFG)
    model_cfg.pop("fusion_dim", None)  # fusion_dim 由活跃分支动态决定，避免冲突
    model = ADFNet(**model_cfg)
    return model.to(device)


def build_gamma_reference(window_adf: np.ndarray, cfg=None, seed: int = 42):
    """用当前窗口的 drift 拟合一个 Gamma 参考分布（仅用于构造分布分支输入）。"""
    dist_cfg = cfg.get("distribution", DEFAULT_DIST_CFG) if cfg else DEFAULT_DIST_CFG
    drift = np.asarray(window_adf, dtype=np.float32)[:, 0]
    drift = drift[np.isfinite(drift)]
    if drift.size == 0:
        drift = np.array([1.0e-3], dtype=np.float32)
    return ReferenceDistribution.fit(
        drift,
        dist_type="gamma",
        reference_sample_count=dist_cfg.get("reference_samples", 512),
        eps=dist_cfg.get("eps", 1.0e-6),
        soft_dtw_gamma=dist_cfg.get("soft_dtw_gamma", 1.0),
        soft_dtw_reference_samples=dist_cfg.get("soft_dtw_reference_samples", 64),
        seed=seed,
        enable_soft_dtw=True,
    )


def compute_dist_stats(window_adf: np.ndarray, gamma_reference, cfg=None):
    """计算并标准化分布分支特征，返回 (1, D) numpy 数组。

    与 ADFWindowDataset.attach_distribution_stats 的标准化逻辑一致。
    """
    dist_cfg = cfg.get("distribution", DEFAULT_DIST_CFG) if cfg else DEFAULT_DIST_CFG
    feature_window = dist_cfg.get("feature_window", window_adf.shape[0])
    adf_batch = window_adf[np.newaxis, :, :]  # (1, W, 3)
    stats = gamma_reference.features_numpy(adf_batch, feature_window=feature_window)
    stats = np.nan_to_num(stats, nan=0.0, posinf=1.0e6, neginf=-1.0e6).astype(np.float32)
    mean = stats.mean(axis=0, keepdims=True)
    std = stats.std(axis=0, keepdims=True)
    std = np.where(std < 1.0e-6, 1.0, std)
    stats = ((stats - mean) / std).astype(np.float32)
    return stats


# ========================================================================== #
#  推理耗时测量                                                                #
# ========================================================================== #

def benchmark_model(model, forward_fn, device, rounds=100, warmup=10):
    """测量模型推理耗时

    Args:
        model: nn.Module
        forward_fn: callable(model) -> output（输入已闭包固定）
        device: torch.device
        rounds: 测量轮数
        warmup: 预热轮数

    Returns:
        (mean_ms, std_ms)
    """
    model.eval()

    # 预热
    with torch.no_grad():
        for _ in range(warmup):
            _ = forward_fn(model)

    # GPU 同步
    if device.type == "cuda":
        torch.cuda.synchronize()

    timings = []
    with torch.no_grad():
        for _ in range(rounds):
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            _ = forward_fn(model)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            timings.append((t1 - t0) * 1000)  # ms

    timings = np.array(timings)
    return float(timings.mean()), float(timings.std())


# ========================================================================== #
#  主流程                                                                      #
# ========================================================================== #

def main():
    parser = argparse.ArgumentParser(description="ADFNet 推理时长基准测试")
    parser.add_argument("--jsonl_file", type=str, default="./test.jsonl", help="JSONL 数据文件路径")
    parser.add_argument("--device", type=str, default="cpu",
                        help="计算设备 (cpu / cuda)")
    parser.add_argument("--rounds", type=int, default=100,
                        help="测量轮数 (default: 100)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="预热轮数 (default: 10)")
    parser.add_argument("--window_size", type=int, default=256,
                        help="窗口大小 (default: 256)")
    parser.add_argument("--feature_name", type=str,
                        default="deviation_px_before_calibrate",
                        help="JSONL 中的特征字段名")
    parser.add_argument("--output", type=str, default=None,
                        help="输出 CSV 路径 (default: inference_time_adfnet.csv)")
    parser.add_argument("--local_mean_size", type=int, default=16,
                        help="sliding mean 窗口大小 (default: 16)")
    parser.add_argument("--per_sample_norm", action="store_true", default=True,
                        help="是否做 per-sample Min-Max 归一化")
    parser.add_argument("--include-dist-feats", action="store_true", default=False,
                        help="把分布分支特征计算（Gamma/Wasserstein/Soft-DTW）也计入单次推理耗时")
    args = parser.parse_args()

    output_csv = Path(args.output) if args.output else OUTPUT_CSV
    device = torch.device(args.device)
    W = args.window_size

    # ---- 1. 读取 JSONL ----
    print("=" * 72)
    print("  ADFNet 推理时长基准测试")
    print("=" * 72)

    jsonl_path = Path(args.jsonl_file)
    if not jsonl_path.exists():
        print(f"[ERROR] 文件不存在: {jsonl_path}")
        sys.exit(1)

    drift, num_frames = load_jsonl(str(jsonl_path), args.feature_name)
    video_duration_sec = num_frames / FPS

    print(f"\n  JSONL 文件:    {jsonl_path.name}")
    print(f"  总帧数:        {num_frames}")
    print(f"  帧率:          {FPS} fps")
    print(f"  视频时长:      {video_duration_sec:.2f} 秒 "
          f"({video_duration_sec / 60:.2f} 分钟)")
    print(f"  窗口大小:      {W} 帧 ({W / FPS:.2f} 秒)")
    print(f"  可用窗口数:    {max(0, num_frames - W + 1)}")
    print(f"  设备:          {device}")
    print(f"  测量轮数:      {args.rounds} (预热 {args.warmup})")
    print(f"  计入分布特征:  {args.include_dist_feats}")
    print()

    # ---- 2. 构建窗口 ----
    window_adf = build_window(
        drift, window_size=W,
        per_sample_norm=args.per_sample_norm,
        local_mean_size=args.local_mean_size,
    )
    print(f"  ADF 窗口形状:  {window_adf.shape}")

    # ---- 3. 构建模型与输入 ----
    cfg = load_cfg()
    model = build_adfnet(device, cfg)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ADFNet 参数量: {n_params:,}")

    gamma_reference = build_gamma_reference(window_adf, cfg)
    dist_stats_np = compute_dist_stats(window_adf, gamma_reference, cfg)

    adf_tensor = torch.from_numpy(
        window_adf[np.newaxis, :, :]  # (1, W, 3)
    ).float().to(device)
    dist_stats_tensor = torch.from_numpy(dist_stats_np).float().to(device)
    feature_window = (cfg.get("distribution", DEFAULT_DIST_CFG) if cfg
                      else DEFAULT_DIST_CFG).get("feature_window", W)

    # ---- 4. 定义前向函数 ----
    if args.include_dist_feats:
        # 完整单窗口推理：在线计算分布特征 + 网络前向
        def forward_fn(m):
            return m(
                adf_tensor,
                dist_stats=None,
                gamma_reference=gamma_reference,
                dist_feature_window=feature_window,
                grl_lambda=0.0,
            )
        input_note = "(1,W,3)+dist"
    else:
        # 纯网络前向：dist_stats 预计算（与对比基线测纯网络前向口径一致）
        def forward_fn(m):
            return m(
                adf_tensor,
                dist_stats=dist_stats_tensor,
                grl_lambda=0.0,
            )
        input_note = "(1,W,3)"

    # ---- 5. 测量 ----
    print(f"\n{'=' * 72}")
    print(f"  {'Model':<20s} {'Input':<14s} {'Mean (ms)':>10s} {'Std (ms)':>10s} "
          f"{'FPS':>8s}")
    print(f"  {'-' * 64}")

    results = []
    try:
        mean_ms, std_ms = benchmark_model(
            model, forward_fn, device,
            rounds=args.rounds, warmup=args.warmup,
        )
        fps = 1000.0 / mean_ms if mean_ms > 0 else float("inf")
        results.append({
            "Model": "ADFNet",
            "Input": input_note,
            "Mean_ms": f"{mean_ms:.4f}",
            "Std_ms": f"{std_ms:.4f}",
            "FPS": f"{fps:.1f}",
        })
        print(f"  [OK]   {'ADFNet':<20s} {input_note:<14s} "
              f"{mean_ms:>10.4f} {std_ms:>10.4f} {fps:>8.1f}")
    except Exception as e:
        results.append({
            "Model": "ADFNet",
            "Input": input_note,
            "Mean_ms": "ERROR",
            "Std_ms": "ERROR",
            "FPS": str(e)[:40],
        })
        print(f"  [FAIL] {'ADFNet':<20s} | Error: {e}")

    # ---- 6. 汇总 ----
    print(f"\n{'=' * 72}")
    print(f"  汇总")
    print(f"{'=' * 72}")
    header = (f"  {'Model':<20s} {'Input':<14s} "
              f"{'Mean (ms)':>10s} {'Std (ms)':>10s} {'FPS':>8s}")
    print(header)
    print(f"  {'-' * 64}")
    for r in results:
        print(f"  {r['Model']:<20s} {r['Input']:<14s} "
              f"{r['Mean_ms']:>10s} {r['Std_ms']:>10s} {r['FPS']:>8s}")
    print(f"{'=' * 72}")

    # ---- 7. 写入 CSV ----
    with open(output_csv, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f, fieldnames=["Model", "Input", "Mean_ms", "Std_ms", "FPS"]
        )
        writer.writeheader()
        writer.writerows(results)

    print(f"\n[OK] CSV saved to {output_csv}")
    print(f"     视频时长: {video_duration_sec:.2f}s, "
          f"帧数: {num_frames}, 窗口: {W}")


if __name__ == "__main__":
    main()
