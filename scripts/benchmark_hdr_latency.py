"""Reproducible GPU latency & parameter count benchmark for TermalHDR front-end layers.

Measures exact trainable parameter counts and FP32 single-frame (B=1, 512x640) forward
and forward+backward latency using CUDA events with warmup on the local GPU.

Usage:
    python scripts/benchmark_hdr_latency.py --out results/latency_benchmark_gtx1660ti.log
"""

from __future__ import annotations

import argparse
import datetime
import platform
import statistics
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from termalhdr.models.hdr_layer import build_hdr_layer  # noqa: E402


MODELS: List[Tuple[str, str]] = [
    ("v6.0 (LearnableYChromaHDR)", "configs/v60_ychroma_resnet50.yaml"),
    ("v6.1 (LearnableYChromaHDRv61)", "configs/v61_ychroma_resnet50.yaml"),
    ("v5.2.2.1 (8-Bant + SpatialHDRUNet)", "configs/v522_resnet50.yaml"),
]


def _count_params(module: torch.nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    unet = 0
    if getattr(module, "spatial_unet", None) is not None:
        unet = sum(p.numel() for p in module.spatial_unet.parameters())
    return {"total": total, "trainable": trainable, "spatial_unet": unet, "other": total - unet}


def _time_cuda_ms(fn, warmup: int, iters: int) -> List[float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(float(start.elapsed_time(end)))
    return times


def benchmark_model(
    name: str,
    cfg_rel: str,
    device: torch.device,
    height: int,
    width: int,
    warmup: int,
    iters: int,
) -> Dict[str, object]:
    cfg_path = REPO_ROOT / cfg_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    hdr_cfg = cfg["hdr_layer"]
    layer = build_hdr_layer(hdr_cfg).to(device).float()
    pcounts = _count_params(layer)

    torch.manual_seed(42)
    # Realistic 14-bit LWIR synthetic frame (background ~7500 DN + hotspot tail up to ~12000 DN)
    x = torch.randn((1, 1, height, width), device=device, dtype=torch.float32) * 350.0 + 7500.0
    x[:, :, :40, :40] += 3500.0
    x = x.clamp(1000.0, 16000.0)

    layer.eval()
    with torch.no_grad():
        fwd_ms = _time_cuda_ms(lambda: layer(x), warmup=warmup, iters=iters)

    layer.train()
    def _fwd_bwd():
        layer.zero_grad(set_to_none=True)
        out = layer(x)
        loss = out.mean()
        if hasattr(layer, "regularization_loss"):
            loss = loss + layer.regularization_loss()
        loss.backward()

    fwdbwd_ms = _time_cuda_ms(_fwd_bwd, warmup=warmup, iters=iters)

    return {
        "name": name,
        "config": cfg_rel,
        "params": pcounts,
        "fwd_mean": statistics.mean(fwd_ms),
        "fwd_median": statistics.median(fwd_ms),
        "fwd_p95": sorted(fwd_ms)[int(0.95 * len(fwd_ms))],
        "fwdbwd_mean": statistics.mean(fwdbwd_ms),
        "fwdbwd_median": statistics.median(fwdbwd_ms),
        "fwdbwd_p95": sorted(fwdbwd_ms)[int(0.95 * len(fwdbwd_ms))],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark TermalHDR front-end latency & params.")
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--out", type=str, default="results/latency_benchmark_gtx1660ti.log")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for GPU latency benchmark.")

    device = torch.device("cuda:0")
    gpu_name = torch.cuda.get_device_name(0)
    lines: List[str] = [
        "========================================================================",
        "TermalHDR Front-End Parameter & Latency Benchmark (FP32, B=1)",
        "========================================================================",
        f"Timestamp : {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"GPU       : {gpu_name}",
        f"PyTorch   : {torch.__version__} (CUDA {torch.version.cuda})",
        f"Platform  : {platform.platform()}",
        f"Input     : B=1, C=1, H={args.height}, W={args.width}, dtype=float32",
        f"Protocol  : warmup={args.warmup}, timed_iters={args.iters}, CUDA Event sync",
        "------------------------------------------------------------------------",
    ]

    results: Dict[str, Dict[str, object]] = {}
    for name, cfg_rel in MODELS:
        res = benchmark_model(name, cfg_rel, device, args.height, args.width, args.warmup, args.iters)
        results[name] = res
        p = res["params"]
        fps = 1000.0 / float(res["fwd_mean"])
        lines.append(f"Model      : {name} [{cfg_rel}]")
        lines.append(
            f"  Params   : total={p['total']:,} | trainable={p['trainable']:,} "
            f"| spatial_unet={p['spatial_unet']:,} | other={p['other']:,}"
        )
        lines.append(
            f"  Fwd      : mean={res['fwd_mean']:.2f} ms | median={res['fwd_median']:.2f} ms "
            f"| p95={res['fwd_p95']:.2f} ms ({fps:.1f} FPS)"
        )
        lines.append(
            f"  Fwd+Bwd  : mean={res['fwdbwd_mean']:.2f} ms | median={res['fwdbwd_median']:.2f} ms "
            f"| p95={res['fwdbwd_p95']:.2f} ms"
        )
        lines.append("------------------------------------------------------------------------")

    v60 = results["v6.0 (LearnableYChromaHDR)"]
    v61 = results["v6.1 (LearnableYChromaHDRv61)"]
    fwd_red = 100.0 * (1.0 - float(v61["fwd_mean"]) / float(v60["fwd_mean"]))
    fb_red = 100.0 * (1.0 - float(v61["fwdbwd_mean"]) / float(v60["fwdbwd_mean"]))
    lines.append(
        f"Speedup v6.1 vs v6.0 : Fwd -{fwd_red:.1f}% ({v60['fwd_mean']:.2f} -> {v61['fwd_mean']:.2f} ms) "
        f"| Fwd+Bwd -{fb_red:.1f}% ({v60['fwdbwd_mean']:.2f} -> {v61['fwdbwd_mean']:.2f} ms)"
    )
    lines.append("========================================================================")

    out_text = "\n".join(lines) + "\n"
    print(out_text)
    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(out_text, encoding="utf-8")
    print(f"Saved log to: {out_path}")


if __name__ == "__main__":
    main()
