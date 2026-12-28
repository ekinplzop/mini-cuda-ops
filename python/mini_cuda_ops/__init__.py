"""mini-cuda-ops: CUDA C++ & Triton LLM core kernels targeting RTX 5070 Ti (sm_120)."""

import torch

from . import _C  # noqa: F401  (registers torch.ops.mini_cuda_ops.*)


def smoke_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Vectorized float32 elementwise add via custom CUDA op."""
    return torch.ops.mini_cuda_ops.smoke_add(a, b)


__all__ = ["smoke_add"]
