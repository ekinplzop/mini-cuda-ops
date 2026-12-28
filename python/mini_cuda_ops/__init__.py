"""mini-cuda-ops: CUDA C++ & Triton LLM core kernels targeting RTX 5070 Ti (sm_120)."""

import torch

from . import _C  # noqa: F401


@torch.library.register_fake("mini_cuda_ops::smoke_add")
def _smoke_add_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    torch._check(a.shape == b.shape, lambda: f"shape mismatch: {a.shape} vs {b.shape}")
    torch._check(a.dtype == torch.float32 and b.dtype == torch.float32)
    return torch.empty_like(a)


@torch.library.register_fake("mini_cuda_ops::hgemm")
def _hgemm_fake(a: torch.Tensor, b: torch.Tensor, version: int = 5) -> torch.Tensor:
    torch._check(a.dim() == 2 and b.dim() == 2)
    torch._check(a.size(1) == b.size(0))
    torch._check(a.dtype == b.dtype and a.dtype in (torch.float16, torch.bfloat16))
    torch._check(0 <= version <= 5)
    if a.dtype == torch.bfloat16:
        torch._check(version == 5)
    return a.new_empty((a.size(0), b.size(1)))


def smoke_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.smoke_add(a, b)


def hgemm(a: torch.Tensor, b: torch.Tensor, version: int = 5) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.hgemm(a, b, version)


__all__ = ["smoke_add", "hgemm"]
