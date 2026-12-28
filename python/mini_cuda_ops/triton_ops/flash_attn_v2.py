"""Triton FlashAttention-2 forward kernel (GQA + Causal + Online Softmax + Graph-safe)."""

import math
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _flash_attn_v2_fwd_kernel_impl(
    Q, K, V, O,
    stride_qb, stride_qh, stride_qm, stride_qk,
    stride_kb, stride_kh, stride_kn, stride_kk,
    stride_vb, stride_vh, stride_vn, stride_vk,
    stride_ob, stride_oh, stride_om, stride_ok,
    B, H_q, H_kv, S_q, S_k,
    scale_log2,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
):
    start_m = tl.program_id(0).to(tl.int64)
    bh = tl.program_id(1).to(tl.int64)
    b = bh // H_q
    h_q = bh % H_q
    h_kv = h_q // (H_q // H_kv)

    q_offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_mask = q_offs_m < S_q

    q_ptrs = Q + b * stride_qb + h_q * stride_qh + q_offs_m[:, None] * stride_qm + offs_d[None, :] * stride_qk
    q = tl.load(q_ptrs, mask=q_mask[:, None], other=0.0)

    causal_offset = S_k - S_q
    hi = S_k
    if IS_CAUSAL:
        hi = tl.minimum(S_k, (start_m + 1) * BLOCK_M + causal_offset)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + b * stride_kb + h_kv * stride_kh
    v_base = V + b * stride_vb + h_kv * stride_vh

    for start_n in range(0, hi, BLOCK_N):
        k_offs_n = start_n + tl.arange(0, BLOCK_N)
        k_mask = k_offs_n < S_k
        k_ptrs = k_base + k_offs_n[None, :] * stride_kn + offs_d[:, None] * stride_kk
        v_ptrs = v_base + k_offs_n[:, None] * stride_vn + offs_d[None, :] * stride_vk
        k_t = tl.load(k_ptrs, mask=k_mask[None, :], other=0.0)
        v = tl.load(v_ptrs, mask=k_mask[:, None], other=0.0)

        qk = tl.dot(q, k_t) * scale_log2
        if IS_CAUSAL:
            causal_mask = k_offs_n[None, :] <= (q_offs_m[:, None] + causal_offset)
            qk = tl.where(causal_mask & k_mask[None, :], qk, float("-inf"))
        else:
            qk = tl.where(k_mask[None, :], qk, float("-inf"))

        m_ij = tl.max(qk, 1)
        m_new = tl.maximum(m_i, m_ij)
        alpha = tl.where(m_i == float("-inf"), 0.0, tl.math.exp2(m_i - m_new))
        p = tl.where(qk == float("-inf"), 0.0, tl.math.exp2(qk - m_new[:, None]))
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.float16), v)
        m_i = m_new

    inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
    out = (acc * inv_l[:, None]).to(tl.float16)
    o_ptrs = O + b * stride_ob + h_q * stride_oh + q_offs_m[:, None] * stride_om + offs_d[None, :] * stride_ok
    tl.store(o_ptrs, out, mask=q_mask[:, None])


_flash_attn_v2_fwd_kernel = triton.autotune(
    configs=[
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=4, num_stages=2),
        triton.Config({"BLOCK_M": 128, "BLOCK_N": 64}, num_warps=8, num_stages=3),
        triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps=4, num_stages=3),
    ],
    key=["B", "H_q", "S_q", "S_k", "HEAD_DIM", "IS_CAUSAL"],
)(_flash_attn_v2_fwd_kernel_impl)


def triton_flash_attn_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    if not (q.is_cuda and k.is_cuda and v.is_cuda):
        raise ValueError("triton_flash_attn_v2: CUDA tensors required")
    if not (q.device == k.device == v.device):
        raise ValueError(f"triton_flash_attn_v2: device mismatch ({q.device}, {k.device}, {v.device})")
    if q.dtype != torch.float16 or k.dtype != torch.float16 or v.dtype != torch.float16:
        raise ValueError("triton_flash_attn_v2: float16 required")
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous()):
        raise ValueError("triton_flash_attn_v2: contiguous tensors required")
    B, H_q, S_q, D = q.shape
    Bk, H_kv, S_k, Dk = k.shape
    if (Bk, H_kv, S_k, Dk) != v.shape or Bk != B or Dk != D:
        raise ValueError("triton_flash_attn_v2: Q/K/V shape mismatch")
    if H_q % H_kv != 0 or D not in (64, 128):
        raise ValueError(f"triton_flash_attn_v2: unsupported H_q={H_q}, H_kv={H_kv}, D={D}")

    out = torch.empty_like(q)
    if B == 0 or S_q == 0 or S_k == 0:
        return out.zero_()

    scale = (1.0 / math.sqrt(D)) if sm_scale is None else float(sm_scale)
    scale_log2 = scale * 1.44269504088896340736
    with torch.cuda.device(q.device):
        if torch.cuda.is_current_stream_capturing():
            _flash_attn_v2_fwd_kernel_impl[(triton.cdiv(S_q, 64), B * H_q)](
                q, k, v, out,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                B, H_q, H_kv, S_q, S_k,
                scale_log2,
                HEAD_DIM=D,
                BLOCK_M=64,
                BLOCK_N=64,
                num_warps=4,
                num_stages=2,
                IS_CAUSAL=is_causal,
            )
        else:
            grid = lambda meta: (triton.cdiv(S_q, meta["BLOCK_M"]), B * H_q)
            _flash_attn_v2_fwd_kernel[grid](
                q, k, v, out,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                v.stride(0), v.stride(1), v.stride(2), v.stride(3),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                B, H_q, H_kv, S_q, S_k,
                scale_log2,
                HEAD_DIM=D,
                IS_CAUSAL=is_causal,
            )
    return out
