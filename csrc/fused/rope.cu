#include "mco/common.cuh"
#include "mco/fused.cuh"

#include <cstddef>

namespace mco {
namespace {

// Grid: (num_tokens, num_q_heads + num_kv_heads), Block: head_dim / 2 (or multiple)
__global__ void fused_rope_kernel(__half* __restrict__ q,
                                  __half* __restrict__ k,
                                  const float* __restrict__ cos_cache,
                                  const float* __restrict__ sin_cache,
                                  const int32_t* __restrict__ positions,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim) {
    const int tok = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int half_d = head_dim >> 1;
    const int pos = positions[tok];

    const float* c_row = cos_cache + static_cast<size_t>(pos) * half_d;
    const float* s_row = sin_cache + static_cast<size_t>(pos) * half_d;

    __half* target = nullptr;
    if (h_idx < num_q_heads) {
        target = q + (static_cast<size_t>(tok) * num_q_heads + h_idx) * head_dim;
    } else {
        const int kv_h = h_idx - num_q_heads;
        if (kv_h >= num_kv_heads) return;
        target = k + (static_cast<size_t>(tok) * num_kv_heads + kv_h) * head_dim;
    }

    for (int d = threadIdx.x; d < half_d; d += blockDim.x) {
        const float x0 = __half2float(target[d]);
        const float x1 = __half2float(target[d + half_d]);
        const float cv = __ldg(c_row + d);
        const float sv = __ldg(s_row + d);
        target[d] = __float2half_rn(x0 * cv - x1 * sv);
        target[d + half_d] = __float2half_rn(x1 * cv + x0 * sv);
    }
}

__global__ void kv_cache_update_kernel(const __half* __restrict__ k_new,
                                       const __half* __restrict__ v_new,
                                       __half* __restrict__ k_cache,
                                       __half* __restrict__ v_cache,
                                       __half* __restrict__ attn_mask,
                                       const int32_t* __restrict__ pos_gpu,
                                       int num_kv_heads,
                                       int max_seq,
                                       int head_dim) {
    const int pos = pos_gpu[0];
    const int total = num_kv_heads * head_dim;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx == 0 && attn_mask != nullptr) {
        attn_mask[pos] = __float2half(0.0f);
    }
    if (idx < total) {
        const int h = idx / head_dim;
        const int d = idx % head_dim;
        const size_t dst = (static_cast<size_t>(h) * max_seq + pos) * head_dim + d;
        k_cache[dst] = k_new[idx];
        v_cache[dst] = v_new[idx];
    }
}

}  // namespace

void launch_fused_rope(__half* q, __half* k,
                       const float* cos_cache, const float* sin_cache,
                       const int32_t* positions,
                       int num_tokens, int num_q_heads, int num_kv_heads, int head_dim,
                       cudaStream_t stream) {
    if (num_tokens <= 0 || head_dim <= 0) return;
    const int half_d = head_dim >> 1;
    const int threads = (half_d <= 32) ? 32 : ((half_d <= 64) ? 64 : 128);
    dim3 grid(static_cast<unsigned int>(num_tokens),
              static_cast<unsigned int>(num_q_heads + num_kv_heads));
    fused_rope_kernel<<<grid, threads, 0, stream>>>(
        q, k, cos_cache, sin_cache, positions, num_q_heads, num_kv_heads, head_dim);
}

void launch_kv_cache_update(const __half* k_new, const __half* v_new,
                            __half* k_cache, __half* v_cache,
                            __half* attn_mask, const int32_t* pos_gpu,
                            int num_kv_heads, int max_seq, int head_dim,
                            cudaStream_t stream) {
    const int total = num_kv_heads * head_dim;
    if (total <= 0) return;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(ceil_div(total, kBlock));
    kv_cache_update_kernel<<<grid, kBlock, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, attn_mask, pos_gpu, num_kv_heads, max_seq, head_dim);
}

}  // namespace mco
