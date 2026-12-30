"""Triton Fused SwiGLU kernel (validated inputs)."""

import torch
import triton
import triton.language as tl


@triton.jit
def _fused_swiglu_kernel(gate_ptr, up_ptr, out_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE).to(tl.int64)
    mask = offs < n_elements
    g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    silu_g = g * tl.sigmoid(g)
    tl.store(out_ptr + offs, (silu_g * u).to(tl.float16), mask=mask)


def triton_fused_swiglu(gate: torch.Tensor, up: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    if not (gate.is_cuda and up.is_cuda):
        raise ValueError("triton_fused_swiglu: inputs must be CUDA tensors")
    if gate.device != up.device:
        raise ValueError("triton_fused_swiglu: device mismatch")
    if gate.dtype != torch.float16 or up.dtype != torch.float16:
        raise ValueError("triton_fused_swiglu: float16 required")
    if not (gate.is_contiguous() and up.is_contiguous()):
        raise ValueError("triton_fused_swiglu: inputs must be contiguous")
    if gate.shape != up.shape:
        raise ValueError("triton_fused_swiglu: shape mismatch")
    out = torch.empty_like(gate)
    n = gate.numel()
    if n == 0:
        return out
    with torch.cuda.device(gate.device):
        _fused_swiglu_kernel[(triton.cdiv(n, block_size),)](gate, up, out, n, BLOCK_SIZE=block_size)
    return out
