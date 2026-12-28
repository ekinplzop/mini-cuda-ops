#!/usr/bin/env python3
"""Benchmark Phase 2 fused ops: CUDA C++ vs Triton vs PyTorch Eager (with L2 flush + CUDA events)."""

import argparse
import json
import math
import torch
import torch.nn.functional as F

import mini_cuda_ops
from mini_cuda_ops.triton_ops import (
    triton_fused_add_rms_norm,
    triton_fused_rope,
    triton_fused_swiglu,
    triton_rms_norm,
)


def bench_cuda(fn, warmup: int = 20, iters: int = 100):
    flush = torch.empty(96 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        flush.zero_()
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    times.sort()
    return times[len(times) // 2]


def eager_rms_norm(x, w, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w


def eager_add_rms_norm(x, r, w, eps=1e-6):
    s = x + r
    return eager_rms_norm(s, w, eps), s


def eager_rope(q, k, cos_c, sin_c, pos):
    c = cos_c[pos].unsqueeze(1)
    s = sin_c[pos].unsqueeze(1)
    d = q.shape[-1] // 2
    q0, q1 = q[..., :d].float(), q[..., d:].float()
    k0, k1 = k[..., :d].float(), k[..., d:].float()
    qo = torch.cat([q0 * c - q1 * s, q1 * c + q0 * s], dim=-1).half()
    ko = torch.cat([k0 * c - k1 * s, k1 * c + k0 * s], dim=-1).half()
    return qo, ko


def eager_swiglu(g, u):
    return F.silu(g.float()).mul(u.float()).half()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="benchmarks/results/fused_ops.json")
    args = ap.parse_args()

    results = []
    print(f"{'Op':28s} {'Shape':16s} {'Eager us':>10s} {'Triton us':>10s} {'CUDA us':>10s} {'CUDA/Eager':>11s} {'CUDA BW GB/s':>13s}")

    # RMSNorm & Fused Add+RMSNorm at Qwen2.5-7B hidden=3584
    for rows, tag in [(1, "B1_decode"), (8, "B8_decode"), (1024, "S1024_prefill")]:
        h = 3584
        x = torch.randn(rows, h, device="cuda", dtype=torch.float16)
        r = torch.randn(rows, h, device="cuda", dtype=torch.float16)
        w = torch.randn(h, device="cuda", dtype=torch.float16)

        te = bench_cuda(lambda: eager_rms_norm(x, w)) * 1000
        tt = bench_cuda(lambda: triton_rms_norm(x, w)) * 1000
        tc = bench_cuda(lambda: mini_cuda_ops.rms_norm(x, w)) * 1000
        bw = (2 * rows * h + h) * 2 / (tc * 1e3)
        print(f"{'rms_norm':28s} {tag:16s} {te:10.2f} {tt:10.2f} {tc:10.2f} {te/tc:10.2f}x {bw:12.1f}")
        results.append({"op": "rms_norm", "shape": tag, "eager_us": te, "triton_us": tt, "cuda_us": tc, "speedup": te / tc, "cuda_bw_gbs": bw})

        te = bench_cuda(lambda: eager_add_rms_norm(x, r, w)) * 1000
        tt = bench_cuda(lambda: triton_fused_add_rms_norm(x, r, w)) * 1000
        tc = bench_cuda(lambda: mini_cuda_ops.fused_add_rms_norm(x, r, w)) * 1000
        bw = (4 * rows * h + h) * 2 / (tc * 1e3)
        print(f"{'fused_add_rms_norm':28s} {tag:16s} {te:10.2f} {tt:10.2f} {tc:10.2f} {te/tc:10.2f}x {bw:12.1f}")
        results.append({"op": "fused_add_rms_norm", "shape": tag, "eager_us": te, "triton_us": tt, "cuda_us": tc, "speedup": te / tc, "cuda_bw_gbs": bw})

        # SwiGLU at Qwen2.5-7B intermediate=18944
        inter = 18944
        g = torch.randn(rows, inter, device="cuda", dtype=torch.float16)
        u = torch.randn(rows, inter, device="cuda", dtype=torch.float16)
        te = bench_cuda(lambda: eager_swiglu(g, u)) * 1000
        tt = bench_cuda(lambda: triton_fused_swiglu(g, u)) * 1000
        tc = bench_cuda(lambda: mini_cuda_ops.fused_swiglu(g, u)) * 1000
        bw = (3 * rows * inter) * 2 / (tc * 1e3)
        print(f"{'fused_swiglu':28s} {tag:16s} {te:10.2f} {tt:10.2f} {tc:10.2f} {te/tc:10.2f}x {bw:12.1f}")
        results.append({"op": "fused_swiglu", "shape": tag, "eager_us": te, "triton_us": tt, "cuda_us": tc, "speedup": te / tc, "cuda_bw_gbs": bw})

        # RoPE at Qwen2.5-7B (28 Q heads, 4 KV heads, head_dim=128)
        hq, hk, hd = 28, 4, 128
        q = torch.randn(rows, hq, hd, device="cuda", dtype=torch.float16)
        k = torch.randn(rows, hk, hd, device="cuda", dtype=torch.float16)
        cos_c = torch.cos(torch.randn(2048, hd // 2, device="cuda", dtype=torch.float32))
        sin_c = torch.sin(torch.randn(2048, hd // 2, device="cuda", dtype=torch.float32))
        pos = torch.arange(rows, device="cuda", dtype=torch.int32)
        te = bench_cuda(lambda: eager_rope(q, k, cos_c, sin_c, pos)) * 1000
        tt = bench_cuda(lambda: triton_fused_rope(q, k, cos_c, sin_c, pos)) * 1000
        tc = bench_cuda(lambda: mini_cuda_ops.fused_rope(q, k, cos_c, sin_c, pos)) * 1000
        bw = (2 * rows * (hq + hk) * hd) * 2 / (tc * 1e3)
        print(f"{'fused_rope':28s} {tag:16s} {te:10.2f} {tt:10.2f} {tc:10.2f} {te/tc:10.2f}x {bw:12.1f}")
        results.append({"op": "fused_rope", "shape": tag, "eager_us": te, "triton_us": tt, "cuda_us": tc, "speedup": te / tc, "cuda_bw_gbs": bw})

    with open(args.output, "w") as f:
        json.dump({"results": results}, f, indent=2)


if __name__ == "__main__":
    main()
