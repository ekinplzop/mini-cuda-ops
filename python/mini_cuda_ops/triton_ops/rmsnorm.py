"""Triton RMSNorm and Fused Add + RMSNorm kernels (validated inputs)."""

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


def _check_rms_inputs(x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor = None) -> None:
    tensors = (x, weight) if residual is None else (x, residual, weight)
    if not all(t.is_cuda for t in tensors):
        raise ValueError("RMSNorm inputs must be CUDA tensors")
    if any(t.device != x.device for t in tensors):
        raise ValueError("RMSNorm device mismatch")
    if not all(t.is_contiguous() for t in tensors):
        raise ValueError("RMSNorm inputs must be contiguous")
    if x.dtype != torch.float16 or weight.dtype != torch.float16:
        raise ValueError("RMSNorm x/weight must be float16")
    if x.ndim < 1 or weight.ndim != 1 or weight.numel() != x.shape[-1]:
        raise ValueError("RMSNorm hidden/weight shape mismatch")
    if residual is not None:
        if residual.dtype != torch.float16 or residual.shape != x.shape:
            raise ValueError("Add+RMSNorm residual shape/dtype mismatch")


def triton_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    _check_rms_inputs(x, weight)
    out = torch.empty_like(x)
    if x.numel() == 0:
        return out
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    bs = triton.next_power_of_2(hidden)
    with torch.cuda.device(x.device):
        _rms_norm_kernel[(rows,)](x, weight, out, hidden, hidden, eps, BLOCK_SIZE=bs, num_warps=4 if bs <= 2048 else 8)
    return out


def triton_fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
):
    _check_rms_inputs(x, weight, residual=residual)
    norm_out = torch.empty_like(x)
    res_out = torch.empty_like(x)
    if x.numel() == 0:
        return norm_out, res_out
    hidden = x.shape[-1]
    rows = x.numel() // hidden
    bs = triton.next_power_of_2(hidden)
    with torch.cuda.device(x.device):
        _fused_add_rms_norm_kernel[(rows,)](
            x, residual, weight, norm_out, res_out, hidden, hidden, eps, BLOCK_SIZE=bs, num_warps=4 if bs <= 2048 else 8
        )
    return norm_out, res_out
