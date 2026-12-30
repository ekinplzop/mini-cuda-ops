#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mco {

// Out[i] = RMSNorm(X[i]) * weight[i] (row-major [rows, hidden])
void launch_rms_norm(const __half* x,
                     const __half* weight,
                     __half* out,
                     int rows, int hidden,
                     float eps,
                     cudaStream_t stream);

// residual_out[i] = x[i] + residual[i]; norm_out[i] = RMSNorm(residual_out[i]) * weight[i]
void launch_fused_add_rms_norm(const __half* x,
                               const __half* residual,
                               const __half* weight,
                               __half* norm_out,
                               __half* residual_out,
                               int rows, int hidden,
                               float eps,
                               cudaStream_t stream);

// Out-of-place (q_out != q_in) or in-place (q_out == q_in) NeoX half-split RoPE
// for q[num_tokens, num_q_heads, head_dim] and k[num_tokens, num_kv_heads, head_dim].
// cos/sin are FP32 [max_seq, head_dim/2]. Out-of-bounds positions (< 0 or >= max_seq) deterministically copy input to output (identity).
void launch_fused_rope(const __half* q_in,
                       const __half* k_in,
                       __half* q_out,
                       __half* k_out,
                       const float* cos_cache,
                       const float* sin_cache,
                       const int32_t* positions,
                       int num_tokens, int num_q_heads, int num_kv_heads,
                       int head_dim, int max_seq,
                       cudaStream_t stream);

// CUDA-Graph-safe decode helper: writes k_new,v_new [1, H_kv, D] into k_cache,v_cache [1, H_kv, max_seq, D]
// at index pos_gpu[0], and clears attn_mask[pos_gpu[0]] = 0.0h (attn_mask may be nullptr).
// Out-of-bounds pos_gpu[0] (< 0 or >= max_seq) is skipped.
void launch_kv_cache_update(const __half* k_new,
                            const __half* v_new,
                            __half* k_cache,
                            __half* v_cache,
                            __half* attn_mask,
                            const int32_t* pos_gpu,
                            int num_kv_heads, int max_seq, int head_dim,
                            cudaStream_t stream);

// Out[i] = SiLU(gate[i]) * up[i]
void launch_fused_swiglu(const __half* gate,
                         const __half* up,
                         __half* out,
                         int64_t numel,
                         cudaStream_t stream);

}  // namespace mco
