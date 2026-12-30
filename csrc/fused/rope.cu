#include "mco/common.cuh"
#include "mco/fused.cuh"

#include <cstddef>

namespace mco {
namespace {

// Grid: (num_tokens, num_q_heads + num_kv_heads), Block: head_dim / 2 (or multiple)
// Note: q_in/q_out and k_in/k_out intentionally omit __restrict__ so in-place (q_in == q_out)
// and out-of-place calls are both valid; each thread accesses disjoint (d, d + half_d) pairs.
__global__ void fused_rope_kernel(const __half* q_in,
                                  const __half* k_in,
                                  __half* q_out,
                                  __half* k_out,
                                  const float* __restrict__ cos_cache,
                                  const float* __restrict__ sin_cache,
                                  const int32_t* __restrict__ positions,
                                  int num_q_heads,
                                  int num_kv_heads,
                                  int head_dim,
                                  int max_seq) {
    const int tok = blockIdx.x;
    const int h_idx = blockIdx.y;
    const int half_d = head_dim >> 1;
    const int pos = positions[tok];
    const bool valid_pos = (pos >= 0 && pos < max_seq);

    const __half* src = nullptr;
    __half* dst = nullptr;
    if (h_idx < num_q_heads) {
        const size_t off = (static_cast<size_t>(tok) * num_q_heads + h_idx) * head_dim;
        src = q_in + off;
        dst = q_out + off;
    } else {
        const int kv_h = h_idx - num_q_heads;
        if (kv_h >= num_kv_heads) return;
        const size_t off = (static_cast<size_t>(tok) * num_kv_heads + kv_h) * head_dim;
        src = k_in + off;
        dst = k_out + off;
    }

    if (!valid_pos) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            dst[d] = src[d];
        }
        return;
    }

    const float* c_row = cos_cache + static_cast<size_t>(pos) * half_d;
    const float* s_row = sin_cache + static_cast<size_t>(pos) * half_d;

    for (int d = threadIdx.x; d < half_d; d += blockDim.x) {
        const float x0 = __half2float(src[d]);
        const float x1 = __half2float(src[d + half_d]);
        const float cv = __ldg(c_row + d);
        const float sv = __ldg(s_row + d);
        dst[d] = __float2half_rn(x0 * cv - x1 * sv);
        dst[d + half_d] = __float2half_rn(x1 * cv + x0 * sv);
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
    if (pos < 0 || pos >= max_seq) return;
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

void launch_fused_rope(const __half* q_in, const __half* k_in,
                       __half* q_out, __half* k_out,
                       const float* cos_cache, const float* sin_cache,
                       const int32_t* positions,
                       int num_tokens, int num_q_heads, int num_kv_heads,
                       int head_dim, int max_seq,
                       cudaStream_t stream) {
    if (num_tokens <= 0 || head_dim <= 0 || max_seq <= 0) return;
    const int half_d = head_dim >> 1;
    const int threads = (half_d <= 32) ? 32 : ((half_d <= 64) ? 64 : 128);
    dim3 grid(static_cast<unsigned int>(num_tokens),
              static_cast<unsigned int>(num_q_heads + num_kv_heads));
    fused_rope_kernel<<<grid, threads, 0, stream>>>(
        q_in, k_in, q_out, k_out, cos_cache, sin_cache, positions,
        num_q_heads, num_kv_heads, head_dim, max_seq);
}

void launch_kv_cache_update(const __half* k_new, const __half* v_new,
                            __half* k_cache, __half* v_cache,
                            __half* attn_mask, const int32_t* pos_gpu,
                            int num_kv_heads, int max_seq, int head_dim,
                            cudaStream_t stream) {
    const int total = num_kv_heads * head_dim;
    if (total <= 0 || max_seq <= 0) return;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(ceil_div(total, kBlock));
    kv_cache_update_kernel<<<grid, kBlock, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, attn_mask, pos_gpu, num_kv_heads, max_seq, head_dim);
}

}  // namespace mco
