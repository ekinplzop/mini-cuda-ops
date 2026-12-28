#!/usr/bin/env python3
"""Benchmark Phase 3: FlashAttention-2 (Prefill O(N^2)->O(N)) & GQA Paged Split-KV Decode."""

import argparse
import json
import math
import torch
import torch.nn.functional as F

import mini_cuda_ops
from mini_cuda_ops.triton_ops import triton_flash_attn_v2


def bench_cold(fn, warmup: int = 10, iters: int = 30):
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


def peak_extra_mib(fn) -> float:
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fn()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated()
    del out
    return max(0.0, (peak - base) / (1024 ** 2))


def rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a.float() - b.float()).norm().item() / max(1e-12, b.float().norm().item())


def eager_attn(q, k, v, is_causal=True):
    b, hq, sq, d = q.shape
    _, hk, sk, _ = k.shape
    rep = hq // hk
    kk = k.repeat_interleave(rep, dim=1)
    vv = v.repeat_interleave(rep, dim=1)
    scores = torch.matmul(q, kk.transpose(-2, -1)) * (1.0 / math.sqrt(d))
    if is_causal:
        offset = sk - sq
        qi = torch.arange(sq, device=q.device)[:, None]
        ki = torch.arange(sk, device=q.device)[None, :]
        scores = scores.masked_fill((ki > (qi + offset))[None, None], float("-inf"))
    p = torch.softmax(scores.float(), dim=-1).to(q.dtype)
    return torch.matmul(p, vv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="benchmarks/results/attention_phase3.json")
    args = ap.parse_args()

    hq, hk, d = 28, 4, 128
    prefill_results = []
    print("=== Prefill: FlashAttention-2 (Qwen2.5-7B: B=1, H_q=28, H_kv=4, D=128, Causal) ===")
    print(f"{'Seq':>6s} | {'Eager ms (MiB)':>18s} | {'SDPA ms (TFLOPS, MiB)':>24s} | {'Triton ms (TFLOPS, MiB)':>26s} | {'CUDA ms (TFLOPS, MiB)':>24s} | {'rel_l2':>8s}")

    for seq in (1024, 2048, 4096, 8192, 16384):
        q = torch.randn(1, hq, seq, d, device="cuda", dtype=torch.float16) * 0.5
        k = torch.randn(1, hk, seq, d, device="cuda", dtype=torch.float16) * 0.5
        v = torch.randn(1, hk, seq, d, device="cuda", dtype=torch.float16) * 0.5
        # Causal attention FLOPs ≈ 2 * B * H_q * S^2 * D (Q@K^T + P@V, half masked)
        flops = 2.0 * 1 * hq * seq * seq * d

        eager_ms, eager_mib = None, None
        if seq <= 4096:
            try:
                eager_mib = peak_extra_mib(lambda: eager_attn(q, k, v, True))
                eager_ms = bench_cold(lambda: eager_attn(q, k, v, True), warmup=3, iters=10)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()

        ref = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        sdpa_mib = peak_extra_mib(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
        sdpa_ms = bench_cold(lambda: F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))

        tri_out = triton_flash_attn_v2(q, k, v, is_causal=True)
        tri_mib = peak_extra_mib(lambda: triton_flash_attn_v2(q, k, v, is_causal=True))
        tri_ms = bench_cold(lambda: triton_flash_attn_v2(q, k, v, is_causal=True))

        cuda_out = mini_cuda_ops.flash_attn_v2(q, k, v, is_causal=True)
        cuda_mib = peak_extra_mib(lambda: mini_cuda_ops.flash_attn_v2(q, k, v, is_causal=True))
        cuda_ms = bench_cold(lambda: mini_cuda_ops.flash_attn_v2(q, k, v, is_causal=True))

        err_c = rel_l2(cuda_out, ref)
        err_t = rel_l2(tri_out, ref)
        assert torch.isfinite(cuda_out).all() and err_c < 1e-3, f"CUDA FA2 failed at seq={seq}: {err_c}"
        assert torch.isfinite(tri_out).all() and err_t < 1e-3, f"Triton FA2 failed at seq={seq}: {err_t}"

        sdpa_tf = flops / (sdpa_ms * 1e9)
        tri_tf = flops / (tri_ms * 1e9)
        cuda_tf = flops / (cuda_ms * 1e9)
        e_str = f"{eager_ms:6.2f} ({eager_mib:6.1f}M)" if eager_ms is not None else "   OOM / skipped  "
        print(
            f"{seq:6d} | {e_str:>18s} | "
            f"{sdpa_ms:5.2f} ({sdpa_tf:5.1f}T,{sdpa_mib:5.1f}M) | "
            f"{tri_ms:5.2f} ({tri_tf:5.1f}T,{tri_mib:5.1f}M) | "
            f"{cuda_ms:5.2f} ({cuda_tf:5.1f}T,{cuda_mib:5.1f}M) | {err_c:8.2e}"
        )
        prefill_results.append({
            "seq": seq,
            "eager_ms": eager_ms, "eager_extra_mib": eager_mib,
            "sdpa_ms": sdpa_ms, "sdpa_tflops": sdpa_tf, "sdpa_extra_mib": sdpa_mib,
            "triton_ms": tri_ms, "triton_tflops": tri_tf, "triton_extra_mib": tri_mib, "triton_rel_l2": err_t,
            "cuda_ms": cuda_ms, "cuda_tflops": cuda_tf, "cuda_extra_mib": cuda_mib, "cuda_rel_l2": err_c,
        })

    decode_results = []
    block_size = 16
    print("\n=== Decode: GQA Paged Split-KV FlashDecoding (H_q=28, H_kv=4, D=128, block=16) ===")
    print(f"{'B':>2s} {'Ctx':>6s} | {'SDPA+rep us':>12s} | {'SDPA gqa us':>12s} | {'Paged us':>10s} | {'vs rep':>7s} | {'vs gqa':>7s} | {'Eff BW GB/s':>12s}")
    for b in (1, 4, 8):
        for ctx in (512, 2048, 4096, 8192):
            blocks_per_seq = (ctx + block_size - 1) // block_size
            num_blocks = b * blocks_per_seq
            k_dense = torch.randn(b, hk, ctx, d, device="cuda", dtype=torch.float16) * 0.5
            v_dense = torch.randn(b, hk, ctx, d, device="cuda", dtype=torch.float16) * 0.5
            k_pool = torch.empty(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
            v_pool = torch.empty(num_blocks, hk, block_size, d, device="cuda", dtype=torch.float16)
            perm = torch.randperm(num_blocks, device="cuda", dtype=torch.int32)
            bt = perm.view(b, blocks_per_seq).contiguous()
            # Fill physical pool
            for bi in range(b):
                k_blocks = k_dense[bi].view(hk, blocks_per_seq, block_size, d).transpose(0, 1)
                v_blocks = v_dense[bi].view(hk, blocks_per_seq, block_size, d).transpose(0, 1)
                k_pool[bt[bi]] = k_blocks
                v_pool[bt[bi]] = v_blocks
            ctx_gpu = torch.full((b,), ctx, device="cuda", dtype=torch.int32)
            q = torch.randn(b, hq, d, device="cuda", dtype=torch.float16) * 0.5
            qh = q.unsqueeze(2)
            rep = hq // hk

            ref = F.scaled_dot_product_attention(qh, k_dense, v_dense, enable_gqa=True).squeeze(2)
            out_p = mini_cuda_ops.paged_decode_attn(q, k_pool, v_pool, bt, ctx_gpu)
            err = rel_l2(out_p, ref)
            assert torch.isfinite(out_p).all() and err < 1e-3, f"Paged failed b={b} ctx={ctx}: {err}"

            t_rep = bench_cold(lambda: F.scaled_dot_product_attention(qh, k_dense.repeat_interleave(rep, dim=1), v_dense.repeat_interleave(rep, dim=1))) * 1000.0
            t_gqa = bench_cold(lambda: F.scaled_dot_product_attention(qh, k_dense, v_dense, enable_gqa=True)) * 1000.0
            t_paged = bench_cold(lambda: mini_cuda_ops.paged_decode_attn(q, k_pool, v_pool, bt, ctx_gpu)) * 1000.0
            # Effective KV bytes read + Q read + O write
            bytes_rw = b * (2 * hk * ctx * d + 2 * hq * d) * 2
            bw = bytes_rw / (t_paged * 1e3)
            print(f"{b:2d} {ctx:6d} | {t_rep:12.2f} | {t_gqa:12.2f} | {t_paged:10.2f} | {t_rep/t_paged:6.2f}x | {t_gqa/t_paged:6.2f}x | {bw:11.1f}")
            decode_results.append({
                "batch": b, "ctx_len": ctx,
                "sdpa_repeat_us": t_rep, "sdpa_gqa_us": t_gqa, "paged_us": t_paged,
                "speedup_vs_repeat": t_rep / t_paged, "speedup_vs_gqa": t_gqa / t_paged,
                "effective_bw_gbs": bw, "rel_l2": err,
            })

    with open(args.output, "w") as f:
        json.dump({"prefill": prefill_results, "decode": decode_results}, f, indent=2)
    print(f"\nSaved Phase 3 attention benchmark to {args.output}")


if __name__ == "__main__":
    main()
