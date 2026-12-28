"""mini-cuda-ops: CUDA C++ & Triton LLM core kernels targeting RTX 5070 Ti (sm_120)."""

import torch

from . import _C  # noqa: F401


def smoke_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.smoke_add(a, b)


def hgemm(a: torch.Tensor, b: torch.Tensor, version: int = 5) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.hgemm(a, b, version)


__all__ = ["smoke_add", "hgemm"]
