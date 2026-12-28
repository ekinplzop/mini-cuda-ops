#include "mco/attention.cuh"
#include "mco/common.cuh"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mco {
namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr int kWarps = 8;     // 256 threads/CTA -> double warp-level latency hiding
constexpr int kThreads = kWarps * 32;

__global__ void paged_kv_cache_update_kernel(const __half* __restrict__ k_new,
                                             const __half* __restrict__ v_new,
                                             __half* __restrict__ k_cache,
                                             __half* __restrict__ v_cache,
                                             const int32_t* __restrict__ block_table,
                                             const int32_t* __restrict__ pos_gpu,
                                             int H_kv,
                                             int num_blocks,
                                             int max_blocks_per_seq,
                                             int block_size,
                                             int D) {
    const int b = blockIdx.y;
    const int pos = pos_gpu[b];
    if (pos < 0) return;
    const int logical_blk = pos / block_size;
    if (logical_blk >= max_blocks_per_seq) return;
    const int phys_blk = block_table[static_cast<size_t>(b) * max_blocks_per_seq + logical_blk];
    if (phys_blk < 0 || phys_blk >= num_blocks) return;
    const int slot = pos % block_size;

    const int total = H_kv * D;
    const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const int h = idx / D;
        const int d = idx % D;
        const size_t src = (static_cast<size_t>(b) * H_kv + h) * D + d;
        const size_t dst = (((static_cast<size_t>(phys_blk) * H_kv + h) * block_size) + slot) * D + d;
        k_cache[dst] = k_new[src];
        v_cache[dst] = v_new[src];
    }
}

template <int HEAD_DIM>
__device__ __forceinline__ void load_vec_h2(const __half* ptr, __half2 (&out)[HEAD_DIM / 64]);

template <>
__device__ __forceinline__ void load_vec_h2<128>(const __half* ptr, __half2 (&out)[2]) {
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
    const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
    out[0] = h2[0];
    out[1] = h2[1];
}

template <>
__device__ __forceinline__ void load_vec_h2<64>(const __half* ptr, __half2 (&out)[1]) {
    const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(ptr));
    out[0] = *reinterpret_cast<const __half2*>(&raw);
}

// Compile-time G_STATIC + pre-scaled FP32 Q dot products (zero FP16 overflow on QK-bias outliers)
// + 8 warps/CTA + direct __half write fast path when num_splits == 1.
template <int HEAD_DIM, int G_STATIC>
__global__ void __launch_bounds__(kThreads)
paged_decode_splitkv_kernel(const __half* __restrict__ Q,
                            const __half* __restrict__ K_cache,
                            const __half* __restrict__ V_cache,
                            const int32_t* __restrict__ block_table,
                            const int32_t* __restrict__ context_lens,
                            __half* __restrict__ final_out,
                            float* __restrict__ partial_out,
                            float* __restrict__ partial_lse,
                            int H_q, int H_kv,
                            int num_blocks, int max_blocks_per_seq,
                            int block_size, int block_shift,
                            int num_splits, int g_chunks,
                            float sm_scale) {
    constexpr int E = HEAD_DIM / 32;  // half elements per lane (4 for D=128, 2 for D=64)
    constexpr int H2 = E / 2;         // half2 elements per lane (2 for D=128, 1 for D=64)
    const int split_id = blockIdx.x;
    const int kv_chunk = blockIdx.y;
    const int b = blockIdx.z;

    const int h_kv = kv_chunk / g_chunks;
    const int g_blk = kv_chunk % g_chunks;
    const int g_total = H_q / H_kv;
    const int h_q_base = h_kv * g_total + g_blk * G_STATIC;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int max_cap = max_blocks_per_seq * block_size;
    int ctx_len = context_lens[b];
    if (ctx_len > max_cap) ctx_len = max_cap;

    const int tokens_per_split = (ctx_len > 0) ? static_cast<int>(ceil_div(ctx_len, num_splits)) : 0;
    const int t_start = split_id * tokens_per_split;
    const int t_end = min(ctx_len, t_start + tokens_per_split);

    if (ctx_len <= 0 || t_start >= t_end) {
        if (num_splits == 1) {
            if (warp_id == 0) {
                #pragma unroll
                for (int g = 0; g < G_STATIC; ++g) {
                    const int h_q = h_q_base + g;
                    if (h_q < (h_kv + 1) * g_total) {
                        const size_t h_out_off = (static_cast<size_t>(b) * H_q + h_q) * HEAD_DIM;
                        #pragma unroll
                        for (int e = 0; e < E; ++e) {
                            final_out[h_out_off + lane * E + e] = __float2half_rn(0.0f);
                        }
                    }
                }
            }
        } else if (lane == 0 && warp_id == 0) {
            #pragma unroll
            for (int g = 0; g < G_STATIC; ++g) {
                const int h_q = h_q_base + g;
                if (h_q < (h_kv + 1) * g_total) {
                    const size_t lse_off = (static_cast<size_t>(b) * H_q + h_q) * num_splits + split_id;
                    partial_lse[lse_off] = -INFINITY;
                }
            }
        }
        return;
    }

    const float scale_log2 = sm_scale * kLog2E;
    float q_f[G_STATIC][E];
    float acc[G_STATIC][E];
    float m_w[G_STATIC];
    float l_w[G_STATIC];

    #pragma unroll
    for (int g = 0; g < G_STATIC; ++g) {
        const int h_q = min(h_q_base + g, H_q - 1);
        const size_t q_off = (static_cast<size_t>(b) * H_q + h_q) * HEAD_DIM + lane * E;
        __half2 q_tmp[H2];
        load_vec_h2<HEAD_DIM>(Q + q_off, q_tmp);
        #pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float2 qv = __half22float2(q_tmp[i]);
            q_f[g][i * 2]     = qv.x * scale_log2;
            q_f[g][i * 2 + 1] = qv.y * scale_log2;
        }
        #pragma unroll
        for (int e = 0; e < E; ++e) acc[g][e] = 0.0f;
        m_w[g] = -INFINITY;
        l_w[g] = 0.0f;
    }

    const int32_t* bt_row = block_table + static_cast<size_t>(b) * max_blocks_per_seq;
    const size_t blk_stride = static_cast<size_t>(H_kv) * block_size * HEAD_DIM;
    const size_t head_stride = static_cast<size_t>(block_size) * HEAD_DIM;
    const size_t h_kv_off = static_cast<size_t>(h_kv) * head_stride;
    const int block_mask = block_size - 1;
    const bool pow2_bs = (block_shift >= 0);

    for (int t = t_start + warp_id; t < t_end; t += kWarps) {
        const int logical_blk = pow2_bs ? (t >> block_shift) : (t / block_size);
        const int slot = pow2_bs ? (t & block_mask) : (t % block_size);
        const int phys_blk = __ldg(bt_row + logical_blk);
        if (phys_blk < 0 || phys_blk >= num_blocks) continue;

        const size_t kv_off = static_cast<size_t>(phys_blk) * blk_stride + h_kv_off +
                              static_cast<size_t>(slot) * HEAD_DIM + lane * E;
        __half2 k_h2[H2];
        __half2 v_h2[H2];
        load_vec_h2<HEAD_DIM>(K_cache + kv_off, k_h2);
        load_vec_h2<HEAD_DIM>(V_cache + kv_off, v_h2);

        float k_f[E];
        float v_f[E];
        #pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float2 kf = __half22float2(k_h2[i]);
            k_f[i * 2]     = kf.x;
            k_f[i * 2 + 1] = kf.y;
            const float2 vf = __half22float2(v_h2[i]);
            v_f[i * 2]     = vf.x;
            v_f[i * 2 + 1] = vf.y;
        }

        float dots[G_STATIC];
        #pragma unroll
        for (int g = 0; g < G_STATIC; ++g) {
            float dot = q_f[g][0] * k_f[0];
            #pragma unroll
            for (int e = 1; e < E; ++e) dot = fmaf(q_f[g][e], k_f[e], dot);
            dots[g] = dot;
        }

        #pragma unroll
        for (int g = 0; g < G_STATIC; ++g) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dots[g] += __shfl_xor_sync(0xffffffff, dots[g], offset);
            }
            const float m_new = fmaxf(m_w[g], dots[g]);
            const float alpha = (m_w[g] == -INFINITY) ? 0.0f : exp2f(m_w[g] - m_new);
            const float p = exp2f(dots[g] - m_new);
            l_w[g] = l_w[g] * alpha + p;
            m_w[g] = m_new;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                acc[g][e] = fmaf(p, v_f[e], acc[g][e] * alpha);
            }
        }
    }

    __shared__ float s_m[kWarps];
    __shared__ float s_l[kWarps];
    __shared__ float s_o[kWarps][HEAD_DIM];

    #pragma unroll
    for (int g = 0; g < G_STATIC; ++g) {
        const int h_q = h_q_base + g;
        if (h_q < (h_kv + 1) * g_total) {
            if (lane == 0) {
                s_m[warp_id] = m_w[g];
                s_l[warp_id] = l_w[g];
            }
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                s_o[warp_id][lane * E + e] = acc[g][e];
            }
            __syncthreads();

            if (warp_id == 0) {
                float m_max = -INFINITY;
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) m_max = fmaxf(m_max, s_m[w]);
                float l_sum = 0.0f;
                float w_scale[kWarps];
                #pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    w_scale[w] = (s_m[w] == -INFINITY || m_max == -INFINITY) ? 0.0f : exp2f(s_m[w] - m_max);
                    l_sum += s_l[w] * w_scale[w];
                }
                const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
                if (num_splits == 1) {
                    const size_t h_out_off = (static_cast<size_t>(b) * H_q + h_q) * HEAD_DIM;
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        const int d = lane * E + e;
                        float o_sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < kWarps; ++w) {
                            o_sum = fmaf(s_o[w][d], w_scale[w], o_sum);
                        }
                        final_out[h_out_off + d] = __float2half_rn(o_sum * inv_l);
                    }
                } else {
                    const size_t lse_off = (static_cast<size_t>(b) * H_q + h_q) * num_splits + split_id;
                    const size_t out_off = lse_off * HEAD_DIM;
                    if (lane == 0) {
                        partial_lse[lse_off] = (l_sum > 0.0f) ? (m_max + log2f(l_sum)) : -INFINITY;
                    }
                    #pragma unroll
                    for (int e = 0; e < E; ++e) {
                        const int d = lane * E + e;
                        float o_sum = 0.0f;
                        #pragma unroll
                        for (int w = 0; w < kWarps; ++w) {
                            o_sum = fmaf(s_o[w][d], w_scale[w], o_sum);
                        }
                        partial_out[out_off + d] = o_sum * inv_l;
                    }
                }
            }
            if (g + 1 < G_STATIC) __syncthreads();
        }
    }
}

__global__ void paged_decode_reduce_kernel(const float* __restrict__ partial_out,
                                           const float* __restrict__ partial_lse,
                                           __half* __restrict__ out,
                                           int H_q, int D, int num_splits) {
    const int h_q = blockIdx.x;
    const int b = blockIdx.y;
    const int d = threadIdx.x;
    if (d >= D) return;

    const size_t base = (static_cast<size_t>(b) * H_q + h_q) * num_splits;
    float m_max = -INFINITY;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, partial_lse[base + s]);
    }
    if (m_max == -INFINITY) {
        out[(static_cast<size_t>(b) * H_q + h_q) * D + d] = __float2half_rn(0.0f);
        return;
    }

    float acc = 0.0f;
    float denom = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float lse = partial_lse[base + s];
        if (lse == -INFINITY) continue;
        const float w = exp2f(lse - m_max);
        denom += w;
        acc = fmaf(w, partial_out[(base + s) * D + d], acc);
    }
    const float val = (denom > 0.0f) ? (acc / denom) : 0.0f;
    out[(static_cast<size_t>(b) * H_q + h_q) * D + d] = __float2half_rn(val);
}

template <int HEAD_DIM, int G_STATIC>
void launch_splitkv(const __half* q, const __half* k_cache, const __half* v_cache,
                    const int32_t* block_table, const int32_t* context_lens,
                    __half* final_out, float* partial_out, float* partial_lse,
                    int B, int H_q, int H_kv, int num_blocks, int max_blocks_per_seq,
                    int block_size, int block_shift, int num_splits, float sm_scale,
                    cudaStream_t stream) {
    const int g_total = H_q / H_kv;
    const int g_chunks = static_cast<int>(ceil_div(g_total, G_STATIC));
    dim3 grid(static_cast<unsigned int>(num_splits),
              static_cast<unsigned int>(H_kv * g_chunks),
              static_cast<unsigned int>(B));
    paged_decode_splitkv_kernel<HEAD_DIM, G_STATIC><<<grid, kThreads, 0, stream>>>(
        q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
        H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift,
        num_splits, g_chunks, sm_scale);
}

template <int HEAD_DIM>
void dispatch_g_static(const __half* q, const __half* k_cache, const __half* v_cache,
                       const int32_t* block_table, const int32_t* context_lens,
                       __half* final_out, float* partial_out, float* partial_lse,
                       int B, int H_q, int H_kv, int num_blocks, int max_blocks_per_seq,
                       int block_size, int block_shift, int num_splits, float sm_scale,
                       cudaStream_t stream) {
    const int g_total = H_q / H_kv;
    if (g_total == 1) {
        launch_splitkv<HEAD_DIM, 1>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else if (g_total == 2) {
        launch_splitkv<HEAD_DIM, 2>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else if (g_total == 4) {
        launch_splitkv<HEAD_DIM, 4>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else if (g_total == 6) {
        launch_splitkv<HEAD_DIM, 6>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else if (g_total == 7) {
        launch_splitkv<HEAD_DIM, 7>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else {
        launch_splitkv<HEAD_DIM, 4>(q, k_cache, v_cache, block_table, context_lens, final_out, partial_out, partial_lse,
                                    B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    }
}

int compute_block_shift(int block_size) {
    if (block_size > 0 && (block_size & (block_size - 1)) == 0) {
        int s = 0;
        while ((1 << s) < block_size) ++s;
        return s;
    }
    return -1;
}

}  // namespace

int choose_paged_decode_splits(int B, int H_kv, int max_ctx_len) {
    const int base_ctas = std::max(1, B * H_kv);
    int splits = (210 + base_ctas - 1) / base_ctas;  // 3 CTAs/SM across 70 SMs
    const int max_useful = std::max(1, (max_ctx_len + 63) / 64);
    splits = std::min(splits, max_useful);
    splits = std::max(1, std::min(32, splits));
    return splits;
}

void launch_paged_kv_cache_update(const __half* k_new, const __half* v_new,
                                  __half* k_cache, __half* v_cache,
                                  const int32_t* block_table, const int32_t* pos_gpu,
                                  int B, int H_kv, int num_blocks, int max_blocks_per_seq,
                                  int block_size, int D, cudaStream_t stream) {
    if (B <= 0 || H_kv <= 0 || D <= 0 || block_size <= 0 || max_blocks_per_seq <= 0 || num_blocks <= 0) return;
    constexpr int kBlock = 256;
    dim3 grid(static_cast<unsigned int>(ceil_div(H_kv * D, kBlock)),
              static_cast<unsigned int>(B));
    paged_kv_cache_update_kernel<<<grid, kBlock, 0, stream>>>(
        k_new, v_new, k_cache, v_cache, block_table, pos_gpu,
        H_kv, num_blocks, max_blocks_per_seq, block_size, D);
}

void launch_paged_decode_attn(const __half* q,
                              const __half* k_cache,
                              const __half* v_cache,
                              const int32_t* block_table,
                              const int32_t* context_lens,
                              __half* out,
                              float* partial_out,
                              float* partial_lse,
                              int B, int H_q, int H_kv,
                              int num_blocks, int max_blocks_per_seq,
                              int block_size, int D,
                              int num_splits,
                              float sm_scale,
                              cudaStream_t stream) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || num_splits <= 0) return;
    const int block_shift = compute_block_shift(block_size);
    if (D == 64) {
        dispatch_g_static<64>(q, k_cache, v_cache, block_table, context_lens, out, partial_out, partial_lse,
                              B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    } else if (D == 128) {
        dispatch_g_static<128>(q, k_cache, v_cache, block_table, context_lens, out, partial_out, partial_lse,
                               B, H_q, H_kv, num_blocks, max_blocks_per_seq, block_size, block_shift, num_splits, sm_scale, stream);
    }

    if (num_splits > 1) {
        dim3 reduce_grid(static_cast<unsigned int>(H_q), static_cast<unsigned int>(B));
        paged_decode_reduce_kernel<<<reduce_grid, D, 0, stream>>>(
            partial_out, partial_lse, out, H_q, D, num_splits);
    }
}

}  // namespace mco
