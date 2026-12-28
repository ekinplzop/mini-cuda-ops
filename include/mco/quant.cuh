#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mco {

constexpr int kW4A16GroupSize = 128;

// Packs FP16 weight [N, K] (K % 128 == 0) into interleaved INT4 uint32 [N, K / 8]
// and FP16 scales [N, K / 128]. Asymmetric range-preserving scale for [-8, +7] grid
// (matches mini-infer Q4_0): scale = max(w_max / 7, -w_min / 8), q = clamp(round(w/scale)+8, 0, 15).
void launch_w4a16_pack(const __half* weight,
                       uint32_t* qweight,
                       __half* scales,
                       int N, int K,
                       cudaStream_t stream);

// Dequantizes packed [N, K / 8] + scales [N, K / 128] back into FP16 [N, K].
void launch_w4a16_dequant(const uint32_t* qweight,
                          const __half* scales,
                          __half* out,
                          int N, int K,
                          cudaStream_t stream);

// Computes Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (bias optional, nullable).
// Optimized for M in [1..8] memory-bound decode GEMV/GEMM.
void launch_w4a16_gemv(const __half* x,
                       const uint32_t* qweight,
                       const __half* scales,
                       const __half* bias,
                       __half* y,
                       int M, int N, int K,
                       cudaStream_t stream);

}  // namespace mco
