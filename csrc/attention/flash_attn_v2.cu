#include "mco/attention.cuh"
#include "mco/common.cuh"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mco {
namespace {

constexpr float kLog2E = 1.44269504088896340736f;
constexpr int kBr = 64;
constexpr int kBc = 32;
constexpr int kWarps = 4;  // 128 threads/CTA; 1 warp owns 16 Q rows
constexpr int kThreads = kWarps * 32;
constexpr int kMaxDevices = 16;

__device__ __forceinline__ uint32_t smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t dst = smem_u32(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], uint32_t addr) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16(float (&d)[4], const uint32_t (&a)[4],
                                             const uint32_t b0, const uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_f32x2_to_h2(float x, float y) {
    const __half2 h2 = __floats2half2_rn(x, y);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template <int HEAD_DIM, int D_PAD>
__device__ __forceinline__ void load_tile_async(__half* smem,
                                                const __half* gmem_base,
                                                int row_start,
                                                int seq_len,
                                                int rows_to_load) {
    constexpr int kVecPerRow = HEAD_DIM / 8;  // 8 halfs = 16 bytes
    const int total_vecs = rows_to_load * kVecPerRow;
    for (int idx = threadIdx.x; idx < total_vecs; idx += kThreads) {
        const int r = idx / kVecPerRow;
        const int c8 = idx % kVecPerRow;
        const int g_row = row_start + r;
        __half* dst = smem + r * D_PAD + c8 * 8;
        if (g_row < seq_len) {
            const __half* src = gmem_base + static_cast<size_t>(g_row) * HEAD_DIM + c8 * 8;
            cp_async_16(dst, src);
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(kThreads, 2)
flash_attn_v2_kernel(const __half* __restrict__ Q,
                     const __half* __restrict__ K,
                     const __half* __restrict__ V,
                     __half* __restrict__ O,
                     int H_q, int H_kv,
                     int S_q, int S_k,
                     float sm_scale,
                     bool is_causal) {
    constexpr int kDPad = HEAD_DIM + 8;  // 16B aligned, shifts row banks by 4 (conflict-free ldmatrix)
    constexpr int kNTiles = kBc / 8;     // 8 tiles of m16n8 along K sequence
    constexpr int kDTiles = HEAD_DIM / 8;
    constexpr int kKSteps = HEAD_DIM / 16;

    extern __shared__ __half smem[];
    __half* q_smem = smem;
    __half* k_smem = q_smem + kBr * kDPad;
    __half* v_smem = k_smem + kBc * kDPad;

    const int q_blk = blockIdx.x;
    const int h_q = blockIdx.y;
    const int b = blockIdx.z;
    const int h_kv = h_q / (H_q / H_kv);
    const int q_start = q_blk * kBr;

    const size_t q_off = (static_cast<size_t>(b) * H_q + h_q) * static_cast<size_t>(S_q) * HEAD_DIM;
    const size_t kv_off = (static_cast<size_t>(b) * H_kv + h_kv) * static_cast<size_t>(S_k) * HEAD_DIM;
    const __half* q_base = Q + q_off;
    const __half* k_base = K + kv_off;
    const __half* v_base = V + kv_off;
    __half* o_base = O + q_off;

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;  // 0..7
    const int tid = lane & 3;     // 0..3
    const int warp_q_row = warp_id * 16;

    // Load Q tile [kBr, HEAD_DIM] once
    load_tile_async<HEAD_DIM, kDPad>(q_smem, q_base, q_start, S_q, kBr);
    cp_async_commit();

    const int causal_offset = S_k - S_q;
    const int max_k = is_causal ? min(S_k, q_start + kBr + causal_offset) : S_k;
    const int num_kv_blocks = (max_k > 0) ? static_cast<int>(ceil_div(max_k, kBc)) : 0;

    // Zero-extra-SMEM 2-stage overlap prologue: wait Q + K_0, then launch V_0 async
    // so V_0 overlaps with S_0 = Q @ K_0^T + Online Softmax.
    if (num_kv_blocks > 0) {
        load_tile_async<HEAD_DIM, kDPad>(k_smem, k_base, 0, S_k, kBc);
        cp_async_commit();
    }
    cp_async_wait_group<0>();
    __syncthreads();
    if (num_kv_blocks > 0) {
        load_tile_async<HEAD_DIM, kDPad>(v_smem, v_base, 0, S_k, kBc);
        cp_async_commit();
    }

    float o_acc[kDTiles][4];
    #pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }
    float m_i[2] = {-INFINITY, -INFINITY};
    float l_i[2] = {0.0f, 0.0f};

    const int q_row0 = q_start + warp_q_row + group;
    const int q_row1 = q_row0 + 8;

    // Precompute warp lane offsets for ldmatrix
    const int a_row_off = lane & 15;
    const int a_col_off = (lane >> 4) * 8;
    const int b_row_off = (lane & 7) + ((lane >> 4) * 8);
    const int b_col_off = ((lane >> 3) & 1) * 8;
    const float scale_log2 = sm_scale * kLog2E;

    for (int kv_blk = 0; kv_blk < num_kv_blocks; ++kv_blk) {
        const int kv_start = kv_blk * kBc;

        // 1) S = Q @ K^T -> S_acc[8][4] (16 x 64 per warp)
        float s_acc[kNTiles][4];
        #pragma unroll
        for (int nt = 0; nt < kNTiles; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
        }

        #pragma unroll
        for (int ks = 0; ks < kKSteps; ++ks) {
            const int k_d = ks * 16;
            uint32_t a_frag[4];
            ldmatrix_x4(a_frag, smem_u32(q_smem + (warp_q_row + a_row_off) * kDPad + k_d + a_col_off));

            #pragma unroll
            for (int np = 0; np < kNTiles / 2; ++np) {
                uint32_t b_frag[4];
                ldmatrix_x4(b_frag, smem_u32(k_smem + (np * 16 + b_row_off) * kDPad + k_d + b_col_off));
                mma_m16n8k16(s_acc[np * 2],     a_frag, b_frag[0], b_frag[1]);
                mma_m16n8k16(s_acc[np * 2 + 1], a_frag, b_frag[2], b_frag[3]);
            }
        }

        // 2) Apply scale + tail/causal mask + compute block row max
        const bool need_mask = (kv_start + kBc > S_k) ||
                               (is_causal && (kv_start + kBc - 1 > q_start + warp_q_row + causal_offset));
        float m_ij[2] = {-INFINITY, -INFINITY};
        if (!need_mask) {
            #pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                s_acc[nt][0] *= scale_log2;
                s_acc[nt][1] *= scale_log2;
                s_acc[nt][2] *= scale_log2;
                s_acc[nt][3] *= scale_log2;
                m_ij[0] = fmaxf(m_ij[0], fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_ij[1] = fmaxf(m_ij[1], fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        } else {
            const int lim0 = is_causal ? min(S_k - 1, q_row0 + causal_offset) : (S_k - 1);
            const int lim1 = is_causal ? min(S_k - 1, q_row1 + causal_offset) : (S_k - 1);
            #pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int k_col0 = kv_start + nt * 8 + tid * 2;
                const int k_col1 = k_col0 + 1;
                s_acc[nt][0] = (k_col0 <= lim0) ? (s_acc[nt][0] * scale_log2) : -INFINITY;
                s_acc[nt][1] = (k_col1 <= lim0) ? (s_acc[nt][1] * scale_log2) : -INFINITY;
                s_acc[nt][2] = (k_col0 <= lim1) ? (s_acc[nt][2] * scale_log2) : -INFINITY;
                s_acc[nt][3] = (k_col1 <= lim1) ? (s_acc[nt][3] * scale_log2) : -INFINITY;
                m_ij[0] = fmaxf(m_ij[0], fmaxf(s_acc[nt][0], s_acc[nt][1]));
                m_ij[1] = fmaxf(m_ij[1], fmaxf(s_acc[nt][2], s_acc[nt][3]));
            }
        }

        // 4-lane butterfly reduction within each row group
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            m_ij[r] = fmaxf(m_ij[r], __shfl_xor_sync(0xffffffff, m_ij[r], 1));
            m_ij[r] = fmaxf(m_ij[r], __shfl_xor_sync(0xffffffff, m_ij[r], 2));
        }

        const float m_new0 = fmaxf(m_i[0], m_ij[0]);
        const float m_new1 = fmaxf(m_i[1], m_ij[1]);
        const float alpha0 = (m_i[0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(m_i[0] - m_new0);
        const float alpha1 = (m_i[1] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(m_i[1] - m_new1);

        #pragma unroll
        for (int dt = 0; dt < kDTiles; ++dt) {
            o_acc[dt][0] *= alpha0;
            o_acc[dt][1] *= alpha0;
            o_acc[dt][2] *= alpha1;
            o_acc[dt][3] *= alpha1;
        }

        float l_ij0 = 0.0f;
        float l_ij1 = 0.0f;
        uint32_t p_frag[kNTiles / 2][4];
        #pragma unroll
        for (int np = 0; np < kNTiles / 2; ++np) {
            const float p00 = (s_acc[np * 2][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2][0] - m_new0);
            const float p01 = (s_acc[np * 2][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2][1] - m_new0);
            const float p02 = (s_acc[np * 2][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2][2] - m_new1);
            const float p03 = (s_acc[np * 2][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2][3] - m_new1);

            const float p10 = (s_acc[np * 2 + 1][0] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2 + 1][0] - m_new0);
            const float p11 = (s_acc[np * 2 + 1][1] == -INFINITY || m_new0 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2 + 1][1] - m_new0);
            const float p12 = (s_acc[np * 2 + 1][2] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2 + 1][2] - m_new1);
            const float p13 = (s_acc[np * 2 + 1][3] == -INFINITY || m_new1 == -INFINITY) ? 0.0f : exp2f(s_acc[np * 2 + 1][3] - m_new1);

            l_ij0 += (p00 + p01) + (p10 + p11);
            l_ij1 += (p02 + p03) + (p12 + p13);

            p_frag[np][0] = pack_f32x2_to_h2(p00, p01);
            p_frag[np][1] = pack_f32x2_to_h2(p02, p03);
            p_frag[np][2] = pack_f32x2_to_h2(p10, p11);
            p_frag[np][3] = pack_f32x2_to_h2(p12, p13);
        }

        l_ij0 += __shfl_xor_sync(0xffffffff, l_ij0, 1);
        l_ij0 += __shfl_xor_sync(0xffffffff, l_ij0, 2);
        l_ij1 += __shfl_xor_sync(0xffffffff, l_ij1, 1);
        l_ij1 += __shfl_xor_sync(0xffffffff, l_ij1, 2);
        l_i[0] = l_i[0] * alpha0 + l_ij0;
        l_i[1] = l_i[1] * alpha1 + l_ij1;
        m_i[0] = m_new0;
        m_i[1] = m_new1;

        // Wait for V_j while guaranteeing all warps finished reading K_j before overwriting k_smem.
        cp_async_wait_group<0>();
        __syncthreads();
        if (kv_blk + 1 < num_kv_blocks) {
            load_tile_async<HEAD_DIM, kDPad>(k_smem, k_base, (kv_blk + 1) * kBc, S_k, kBc);
            cp_async_commit();
        }

        // 3) O += P @ V (overlapped with async fetch of K_{j+1})
        #pragma unroll
        for (int np = 0; np < kNTiles / 2; ++np) {
            const int v_row = np * 16 + a_row_off;
            #pragma unroll
            for (int dp = 0; dp < kDTiles / 2; ++dp) {
                uint32_t v_frag[4];
                ldmatrix_x4_trans(v_frag, smem_u32(v_smem + v_row * kDPad + dp * 16 + a_col_off));
                mma_m16n8k16(o_acc[dp * 2],     p_frag[np], v_frag[0], v_frag[1]);
                mma_m16n8k16(o_acc[dp * 2 + 1], p_frag[np], v_frag[2], v_frag[3]);
            }
        }

        // Wait for K_{j+1} while guaranteeing all warps finished reading V_j before overwriting v_smem.
        if (kv_blk + 1 < num_kv_blocks) {
            cp_async_wait_group<0>();
            __syncthreads();
            load_tile_async<HEAD_DIM, kDPad>(v_smem, v_base, (kv_blk + 1) * kBc, S_k, kBc);
            cp_async_commit();
        }
    }

    // 4) Final normalization and vectorized FP16 store
    const float inv_l0 = (l_i[0] > 0.0f) ? (1.0f / l_i[0]) : 0.0f;
    const float inv_l1 = (l_i[1] > 0.0f) ? (1.0f / l_i[1]) : 0.0f;
    #pragma unroll
    for (int dt = 0; dt < kDTiles; ++dt) {
        const int col = dt * 8 + tid * 2;
        if (q_row0 < S_q) {
            *reinterpret_cast<__half2*>(o_base + static_cast<size_t>(q_row0) * HEAD_DIM + col) =
                __floats2half2_rn(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (q_row1 < S_q) {
            *reinterpret_cast<__half2*>(o_base + static_cast<size_t>(q_row1) * HEAD_DIM + col) =
                __floats2half2_rn(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
}

template <int HEAD_DIM>
void launch_fa2_impl(const __half* q, const __half* k, const __half* v, __half* o,
                     int B, int H_q, int H_kv, int S_q, int S_k,
                     float sm_scale, bool is_causal, cudaStream_t stream) {
    constexpr int kDPad = HEAD_DIM + 8;
    constexpr size_t kSmemBytes = static_cast<size_t>(kBr + 2 * kBc) * kDPad * sizeof(__half);

    static std::atomic<bool> attr_set[kMaxDevices]{};
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev >= 0 && dev < kMaxDevices && !attr_set[dev].load(std::memory_order_acquire)) {
        cudaError_t err = cudaFuncSetAttribute(
            flash_attn_v2_kernel<HEAD_DIM>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(kSmemBytes));
        if (err == cudaSuccess) {
            attr_set[dev].store(true, std::memory_order_release);
        }
    }

    dim3 grid(static_cast<unsigned int>(ceil_div(S_q, kBr)),
              static_cast<unsigned int>(H_q),
              static_cast<unsigned int>(B));
    flash_attn_v2_kernel<HEAD_DIM><<<grid, kThreads, kSmemBytes, stream>>>(
        q, k, v, o, H_q, H_kv, S_q, S_k, sm_scale, is_causal);
}

}  // namespace

void launch_flash_attn_v2(const __half* q, const __half* k, const __half* v, __half* o,
                          int B, int H_q, int H_kv, int S_q, int S_k, int D,
                          float sm_scale, bool is_causal, cudaStream_t stream) {
    if (B <= 0 || H_q <= 0 || H_kv <= 0 || S_q <= 0 || S_k <= 0) return;
    if (D == 64) {
        launch_fa2_impl<64>(q, k, v, o, B, H_q, H_kv, S_q, S_k, sm_scale, is_causal, stream);
    } else if (D == 128) {
        launch_fa2_impl<128>(q, k, v, o, B, H_q, H_kv, S_q, S_k, sm_scale, is_causal, stream);
    }
}

}  // namespace mco
