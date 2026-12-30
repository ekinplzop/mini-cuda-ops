"""mini-cuda-ops: CUDA C++ & Triton LLM core kernels targeting RTX 5070 Ti (sm_120)."""

from typing import Optional, Tuple
import torch

from . import _C  # noqa: F401


@torch.library.register_fake("mini_cuda_ops::smoke_add")
def _smoke_add_fake(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    torch._check(a.shape == b.shape)
    torch._check(a.dtype == torch.float32 and b.dtype == torch.float32)
    return torch.empty_like(a)


@torch.library.register_fake("mini_cuda_ops::hgemm")
def _hgemm_fake(a: torch.Tensor, b: torch.Tensor, version: int = 5) -> torch.Tensor:
    torch._check(a.dim() == 2 and b.dim() == 2 and a.size(1) == b.size(0))
    torch._check(a.dtype == b.dtype and a.dtype in (torch.float16, torch.bfloat16))
    return a.new_empty((a.size(0), b.size(1)))


@torch.library.register_fake("mini_cuda_ops::w4a16_pack")
def _w4a16_pack_fake(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    n, k = weight.shape
    return (
        weight.new_empty((n, k // 8), dtype=torch.int32),
        weight.new_empty((n, k // 128), dtype=torch.float16),
    )


@torch.library.register_fake("mini_cuda_ops::w4a16_dequant")
def _w4a16_dequant_fake(qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return scales.new_empty((qweight.size(0), qweight.size(1) * 8), dtype=torch.float16)


@torch.library.register_fake("mini_cuda_ops::w4a16_gemv")
def _w4a16_gemv_fake(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], qweight.size(0)))


@torch.library.register_fake("mini_cuda_ops::rms_norm")
def _rms_norm_fake(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.register_fake("mini_cuda_ops::fused_add_rms_norm")
def _fused_add_rms_norm_fake(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(x), torch.empty_like(x)


@torch.library.register_fake("mini_cuda_ops::fused_rope")
def _fused_rope_fake(
    q: torch.Tensor, k: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor, positions: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.empty_like(q), torch.empty_like(k)


@torch.library.register_fake("mini_cuda_ops::kv_cache_update")
def _kv_cache_update_fake(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    pos_gpu: torch.Tensor,
) -> None:
    torch._check(k_new.shape == v_new.shape and k_cache.shape == v_cache.shape)
    torch._check(k_cache.ndim == 4 and k_cache.size(0) == 1)
    torch._check(k_new.dtype == torch.float16 and k_cache.dtype == torch.float16)
    torch._check(pos_gpu.dtype == torch.int32 and pos_gpu.numel() == 1)
    if attn_mask is not None:
        torch._check(attn_mask.dtype == torch.float16 and attn_mask.numel() >= k_cache.size(2))
    return None


@torch.library.register_fake("mini_cuda_ops::fused_swiglu")
def _fused_swiglu_fake(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(gate)


def smoke_add(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.smoke_add(a, b)


def hgemm(a: torch.Tensor, b: torch.Tensor, version: int = 5) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.hgemm(a, b, version)


def w4a16_pack(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.mini_cuda_ops.w4a16_pack(weight)


def w4a16_dequant(qweight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.w4a16_dequant(qweight, scales)


def w4a16_gemv(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.w4a16_gemv(x, qweight, scales, bias)


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.rms_norm(x, weight, eps)


def fused_add_rms_norm(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.mini_cuda_ops.fused_add_rms_norm(x, residual, weight, eps)


def fused_rope(
    q: torch.Tensor, k: torch.Tensor, cos_cache: torch.Tensor, sin_cache: torch.Tensor, positions: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.mini_cuda_ops.fused_rope(q, k, cos_cache, sin_cache, positions)


def kv_cache_update(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    attn_mask: Optional[torch.Tensor],
    pos_gpu: torch.Tensor,
) -> None:
    torch.ops.mini_cuda_ops.kv_cache_update(k_new, v_new, k_cache, v_cache, attn_mask, pos_gpu)


def fused_swiglu(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.fused_swiglu(gate, up)




@torch.library.register_fake("mini_cuda_ops::flash_attn_v2")
def _flash_attn_v2_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    return torch.empty_like(q)


@torch.library.register_fake("mini_cuda_ops::paged_kv_cache_update")
def _paged_kv_cache_update_fake(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    pos_gpu: torch.Tensor,
) -> None:
    torch._check(k_new.shape == v_new.shape and k_cache.shape == v_cache.shape)
    torch._check(k_new.ndim == 3 and k_cache.ndim == 4 and block_table.ndim == 2)
    torch._check(k_new.dtype == torch.float16 and k_cache.dtype == torch.float16)
    torch._check(block_table.dtype == torch.int32 and pos_gpu.dtype == torch.int32)
    return None


@torch.library.register_fake("mini_cuda_ops::paged_decode_attn")
def _paged_decode_attn_fake(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    return torch.empty_like(q)


def flash_attn_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    is_causal: bool = True,
    sm_scale: Optional[float] = None,
) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.flash_attn_v2(q, k, v, is_causal, sm_scale)


def paged_kv_cache_update(
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    pos_gpu: torch.Tensor,
) -> None:
    torch.ops.mini_cuda_ops.paged_kv_cache_update(k_new, v_new, k_cache, v_cache, block_table, pos_gpu)


def paged_decode_attn(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_table: torch.Tensor,
    context_lens: torch.Tensor,
    sm_scale: Optional[float] = None,
    num_splits: int = 0,
) -> torch.Tensor:
    return torch.ops.mini_cuda_ops.paged_decode_attn(q, k_cache, v_cache, block_table, context_lens, sm_scale, num_splits)


__all__ = [
    "smoke_add", "hgemm",
    "w4a16_pack", "w4a16_dequant", "w4a16_gemv",
    "rms_norm", "fused_add_rms_norm", "fused_rope", "kv_cache_update", "fused_swiglu",
    "flash_attn_v2", "paged_kv_cache_update", "paged_decode_attn",
]
