"""Triton Fused NeoX half-split RoPE kernel (out-of-place, validated, OOB identity)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_kernel(
    q_in_ptr, k_in_ptr, q_out_ptr, k_out_ptr, cos_ptr, sin_ptr, pos_ptr,
    n_q_heads, n_kv_heads, max_seq,
    head_dim: tl.constexpr, half_d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    pos = tl.load(pos_ptr + tok).to(tl.int64)

    offs = tl.arange(0, BLOCK_D)
    mask = offs < half_d

    if h < n_q_heads:
        off = (tok * n_q_heads + h) * head_dim
        src_base = q_in_ptr + off
        dst_base = q_out_ptr + off
    else:
        kv_h = h - n_q_heads
        off = (tok * n_kv_heads + kv_h) * head_dim
        src_base = k_in_ptr + off
        dst_base = k_out_ptr + off

    x0 = tl.load(src_base + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(src_base + half_d + offs, mask=mask, other=0.0).to(tl.float32)

    valid_pos = (pos >= 0) & (pos < max_seq)
    safe_pos = tl.where(valid_pos, pos, 0)
    cv = tl.load(cos_ptr + safe_pos * half_d + offs, mask=mask & valid_pos, other=1.0).to(tl.float32)
    sv = tl.load(sin_ptr + safe_pos * half_d + offs, mask=mask & valid_pos, other=0.0).to(tl.float32)

    out0 = tl.where(valid_pos, x0 * cv - x1 * sv, x0)
    out1 = tl.where(valid_pos, x1 * cv + x0 * sv, x1)
    tl.store(dst_base + offs, out0.to(tl.float16), mask=mask)
    tl.store(dst_base + half_d + offs, out1.to(tl.float16), mask=mask)


def triton_fused_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
):
    if not all(t.is_cuda for t in (q, k, cos_cache, sin_cache, positions)):
        raise ValueError("triton_fused_rope: all inputs must be CUDA tensors")
    if not (q.device == k.device == cos_cache.device == sin_cache.device == positions.device):
        raise ValueError("triton_fused_rope: device mismatch")
    if q.dtype != torch.float16 or k.dtype != torch.float16:
        raise ValueError("triton_fused_rope: q/k must be float16")
    if cos_cache.dtype != torch.float32 or sin_cache.dtype != torch.float32:
        raise ValueError("triton_fused_rope: cos/sin must be float32")
    if positions.dtype != torch.int32:
        raise ValueError("triton_fused_rope: positions must be int32")
    if not all(t.is_contiguous() for t in (q, k, cos_cache, sin_cache, positions)):
        raise ValueError("triton_fused_rope: all inputs must be contiguous")
    if q.ndim != 3 or k.ndim != 3:
        raise ValueError("triton_fused_rope: q/k must be 3D")
    t, hq, d = q.shape
    hk = k.shape[1]
    if k.shape[0] != t or k.shape[2] != d or d <= 0 or (d % 2) != 0:
        raise ValueError("triton_fused_rope: invalid q/k shape")
    if cos_cache.ndim != 2 or sin_cache.shape != cos_cache.shape:
        raise ValueError("triton_fused_rope: invalid cos/sin shape")
    if cos_cache.shape[1] != d // 2 or positions.numel() < t:
        raise ValueError("triton_fused_rope: cache or positions too short")

    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    if t == 0 or (hq + hk) == 0:
        return q_out, k_out
    half_d = d // 2
    max_seq = cos_cache.shape[0]
    with torch.cuda.device(q.device):
        _fused_rope_kernel[(t, hq + hk)](
            q, k, q_out, k_out, cos_cache, sin_cache, positions,
            hq, hk, max_seq, head_dim=d, half_d=half_d, BLOCK_D=triton.next_power_of_2(half_d),
        )
    return q_out, k_out
