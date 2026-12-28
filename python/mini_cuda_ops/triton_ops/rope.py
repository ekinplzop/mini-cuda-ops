"""Triton Fused NeoX half-split RoPE kernel."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_rope_kernel(
    q_ptr, k_ptr, cos_ptr, sin_ptr, pos_ptr,
    n_q_heads, n_kv_heads, head_dim: tl.constexpr, half_d: tl.constexpr, BLOCK_D: tl.constexpr,
):
    tok = tl.program_id(0)
    h = tl.program_id(1)
    pos = tl.load(pos_ptr + tok)
    offs = tl.arange(0, BLOCK_D)
    mask = offs < half_d
    cv = tl.load(cos_ptr + pos * half_d + offs, mask=mask, other=1.0).to(tl.float32)
    sv = tl.load(sin_ptr + pos * half_d + offs, mask=mask, other=0.0).to(tl.float32)

    if h < n_q_heads:
        base = q_ptr + (tok * n_q_heads + h) * head_dim
    else:
        kv_h = h - n_q_heads
        base = k_ptr + (tok * n_kv_heads + kv_h) * head_dim

    x0 = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
    x1 = tl.load(base + half_d + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(base + offs, (x0 * cv - x1 * sv).to(tl.float16), mask=mask)
    tl.store(base + half_d + offs, (x1 * cv + x0 * sv).to(tl.float16), mask=mask)


def triton_fused_rope(q: torch.Tensor, k: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor, positions: torch.Tensor):
    q_out = q.clone()
    k_out = k.clone()
    t, hq, d = q.shape
    hk = k.shape[1]
    half_d = d // 2
    _fused_rope_kernel[(t, hq + hk)](
        q_out, k_out, cos_cache, sin_cache, positions,
        hq, hk, head_dim=d, half_d=half_d, BLOCK_D=triton.next_power_of_2(half_d),
    )
    return q_out, k_out
