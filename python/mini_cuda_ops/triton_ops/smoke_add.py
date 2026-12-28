"""Phase 0 Triton smoke kernel for verifying sm_120 JIT compilation."""

import torch
import triton
import triton.language as tl


@triton.jit
def _smoke_add_kernel(a_ptr, b_ptr, c_ptr, n_elements, BLOCK_SIZE: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    a = tl.load(a_ptr + offsets, mask=mask)
    b = tl.load(b_ptr + offsets, mask=mask)
    tl.store(c_ptr + offsets, a + b, mask=mask)


def triton_smoke_add(a: torch.Tensor, b: torch.Tensor, block_size: int = 1024) -> torch.Tensor:
    if not (a.is_cuda and b.is_cuda):
        raise ValueError("inputs must be CUDA tensors")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError("inputs must be float32")
    if not (a.is_contiguous() and b.is_contiguous()):
        raise ValueError("inputs must be contiguous")

    out = torch.empty_like(a)
    n_elements = a.numel()
    if n_elements == 0:
        return out

    grid = (triton.cdiv(n_elements, block_size),)
    _smoke_add_kernel[grid](a, b, out, n_elements, BLOCK_SIZE=block_size)
    return out
