"""Triton Fused NeoX half-split RoPE kernel (out-of-place, bounds-checked)."""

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
    if (pos < 0) or (pos >= max_seq):
        return
    offs = tl.arange(0, BLOCK_D)
    mask = offs < half_d
    cv = tl.load(cos_ptr + pos * half_d + offs, mask=mask, other=1.0).to(tl.float32)
    sv = tl.load(sin_ptr + pos * half_d + offs, mask=mask, other=0.0).to(tl.float32)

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
    tl.store(dst_base + offs, (x0 * cv - x1 * sv).to(tl.float16), mask=mask)
    tl.store(dst_base + half_d + offs, (x1 * cv + x0 * sv).to(tl.float16), mask=mask)


def triton_fused_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    positions: torch.Tensor,
):
    if not (q.is_contiguous() and k.is_contiguous() and cos_cache.is_contiguous() and sin_cache.is_contiguous() and positions.is_contiguous()):
        raise ValueError("triton_fused_rope: all inputs must be contiguous")
    q_out = torch.empty_like(q)
    k_out = torch.empty_like(k)
    t, hq, d = q.shape
    hk = k.shape[1]
    if t == 0:
        return q_out, k_out
    if k.shape[0] != t or k.shape[2] != d or d <= 0 or (d % 2) != 0:
        raise ValueError("triton_fused_rope: invalid q/k shape")
    half_d = d // 2
    max_seq = cos_cache.shape[0]
    _fused_rope_kernel[(t, hq + hk)](
        q, k, q_out, k_out, cos_cache, sin_cache, positions,
        hq, hk, max_seq, head_dim=d, half_d=half_d, BLOCK_D=triton.next_power_of_2(half_d),
    )
    return q_out, k_out
