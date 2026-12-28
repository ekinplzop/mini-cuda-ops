"""Triton RMSNorm and Fused Add + RMSNorm kernels."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rms_norm_kernel(x_ptr, w_ptr, out_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    mean_sq = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(out_ptr + row * stride + cols, (x * rstd * w).to(tl.float16), mask=mask)


@triton.jit
def _fused_add_rms_norm_kernel(
    x_ptr, r_ptr, w_ptr, norm_out_ptr, res_out_ptr, stride, N, eps, BLOCK_SIZE: tl.constexpr
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < N
    x = tl.load(x_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(r_ptr + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
    s = x + r
    tl.store(res_out_ptr + row * stride + cols, s.to(tl.float16), mask=mask)
    mean_sq = tl.sum(s * s, axis=0) / N
    rstd = tl.rsqrt(mean_sq + eps)
    tl.store(norm_out_ptr + row * stride + cols, (s * rstd * w).to(tl.float16), mask=mask)


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if not (x.is_contiguous() and weight.is_contiguous()):
        raise ValueError("triton_rms_norm: inputs must be contiguous")
    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    bs = triton.next_power_of_2(hidden)
    _rms_norm_kernel[(rows,)](x, weight, out, hidden, hidden, eps, BLOCK_SIZE=bs, num_warps=4 if bs <= 2048 else 8)
    return out


def triton_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
):
    if not (x.is_contiguous() and residual.is_contiguous() and weight.is_contiguous()):
        raise ValueError("triton_fused_add_rms_norm: inputs must be contiguous")
    norm_out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    if x.numel() == 0:
        return norm_out, res_out
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    bs = triton.next_power_of_2(hidden)
    _fused_add_rms_norm_kernel[(rows,)](
        x, residual, weight, norm_out, res_out, hidden, hidden, eps, BLOCK_SIZE=bs, num_warps=4 if bs <= 2048 else 8
    )
    return norm_out, res_out
