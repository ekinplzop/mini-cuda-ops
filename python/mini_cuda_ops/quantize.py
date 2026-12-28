"""Streaming W4A16 quantization helper for Qwen2.5 linear layers."""

from typing import Optional
import torch
import torch.nn as nn

import mini_cuda_ops


class W4A16Linear(nn.Module):
    """Stores group-wise INT4 weights (g=128) packed for w4a16_gemv.

    For M in [1..8] (decode), runs our fused W4A16 GEMV kernel directly.
    For M > 8 (prefill), dequantizes on the fly into FP16 and calls HGEMM/cuBLAS.
    """

    def __init__(
        self,
        weight_fp16: torch.Tensor,
        bias_fp16: Optional[torch.Tensor] = None,
        use_custom_hgemm: bool = False,
    ) -> None:
        super().__init__()
        assert weight_fp16.dtype == torch.float16 and weight_fp16.dim() == 2
        self.out_features, self.in_features = weight_fp16.shape
        assert self.in_features % 128 == 0, f"K={self.in_features} must be multiple of 128"
        target_device = weight_fp16.device if weight_fp16.is_cuda else torch.device("cuda")
        qw, scales = mini_cuda_ops.w4a16_pack(weight_fp16.contiguous().to(device=target_device))
        self.register_buffer("qweight", qw)
        self.register_buffer("scales", scales)
        if bias_fp16 is not None:
            self.register_buffer("bias", bias_fp16.contiguous().to(device=target_device, dtype=torch.float16))
        else:
            self.bias = None
        self.use_custom_hgemm = use_custom_hgemm

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        k = orig_shape[-1]
        m = x.numel() // k
        if m == 0:
            return x.new_empty((*orig_shape[:-1], self.out_features))
        x2d = x.contiguous().view(m, k)
        if 1 <= m <= 8:
            y = mini_cuda_ops.w4a16_gemv(x2d, self.qweight, self.scales, self.bias)
        else:
            w_dq = mini_cuda_ops.w4a16_dequant(self.qweight, self.scales)
            if self.use_custom_hgemm:
                y = mini_cuda_ops.hgemm(x2d, w_dq.t().contiguous(), version=5)
            else:
                y = torch.matmul(x2d, w_dq.t())
            if self.bias is not None:
                y = y + self.bias
        return y.view(*orig_shape[:-1], self.out_features)
