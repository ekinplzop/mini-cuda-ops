#include "mco/common.cuh"
#include "mco/hgemm.cuh"

#include <cstdint>

namespace mco {
namespace {

constexpr int kBM = 128;
constexpr int kBN = 128;
constexpr int kBK = 16;
constexpr int kTM = 8;
constexpr int kTN = 8;
constexpr int kThreads = (kBM / kTM) * (kBN / kTN);  // 256
constexpr int kStages = 3;

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// 3-stage cp.async software pipeline with XOR-swizzled shared memory A[BM][BK], B[BK][BN].
__global__ void hgemm_v4_cp_async_kernel(const __half* __restrict__ A,
                                         const __half* __restrict__ B,
                                         __half* __restrict__ C,
                                         int M, int N, int K) {
    __shared__ __align__(16) __half As[kStages][kBM][kBK];
    __shared__ __align__(16) __half Bs[kStages][kBK][kBN];

    const int tid = threadIdx.x;
    const int ty = tid / (kBN / kTN);  // 0..15
    const int tx = tid % (kBN / kTN);  // 0..15

    const int block_row = blockIdx.y * kBM;
    const int block_col = blockIdx.x * kBN;

    const int a_row_l = tid / (kBK / 8);          // 0..127
    const int a_col_vec = tid % (kBK / 8);        // 0..1
    const int a_col_swiz = (a_col_vec ^ (a_row_l & 1)) * 8;

    const int b_row_l = tid / (kBN / 8);          // 0..15
    const int b_col_vec = tid % (kBN / 8);        // 0..15
    const int b_col_swiz = (b_col_vec ^ (b_row_l & 7)) * 8;

    const int gr_a = block_row + a_row_l;
    const int gc_b = block_col + b_col_vec * 8;
    const bool valid_a_row = (gr_a < M);
    const bool valid_b_col = (gc_b + 7 < N);

    const int num_tiles = (K + kBK - 1) / kBK;

    auto issue_stage = [&](int stage, int tile_idx) {
        const int k0 = tile_idx * kBK;
        const int gc_a = k0 + a_col_vec * 8;
        const int gr_b = k0 + b_row_l;
        const bool pred_a = valid_a_row && (gc_a + 7 < K);
        const bool pred_b = (gr_b < K) && valid_b_col;
        cp_async_cg_16b(&As[stage][a_row_l][a_col_swiz],
                        A + (pred_a ? (static_cast<size_t>(gr_a) * K + gc_a) : 0),
                        pred_a);
        cp_async_cg_16b(&Bs[stage][b_row_l][b_col_swiz],
                        B + (pred_b ? (static_cast<size_t>(gr_b) * N + gc_b) : 0),
                        pred_b);
        cp_async_commit();
    };

    float acc[kTM][kTN];
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    // Prologue: pre-fill kStages - 1 stages
    #pragma unroll
    for (int s = 0; s < kStages - 1; ++s) {
        if (s < num_tiles) {
            issue_stage(s, s);
        } else {
            cp_async_commit();
        }
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int read_stage = t % kStages;
        const int prefetch_t = t + (kStages - 1);
        if (prefetch_t < num_tiles) {
            issue_stage(prefetch_t % kStages, prefetch_t);
        } else {
            cp_async_commit();
        }

        cp_async_wait<kStages - 1>();
        __syncthreads();

        // Compute outer products using vectorized B loads from smem and cached A rows.
        __half reg_a_buf[kTM][kBK];
        #pragma unroll
        for (int i = 0; i < kTM; ++i) {
            const int r = ty * kTM + i;
            const int c0 = (0 ^ (r & 1)) * 8;
            const int c1 = (1 ^ (r & 1)) * 8;
            *reinterpret_cast<uint4*>(&reg_a_buf[i][0]) = *reinterpret_cast<const uint4*>(&As[read_stage][r][c0]);
            *reinterpret_cast<uint4*>(&reg_a_buf[i][8]) = *reinterpret_cast<const uint4*>(&As[read_stage][r][c1]);
        }

        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            const int bc = (tx ^ (k & 7)) * 8;
            const uint4 sb = *reinterpret_cast<const uint4*>(&Bs[read_stage][k][bc]);
            const __half* hb = reinterpret_cast<const __half*>(&sb);
            float reg_b[kTN];
            #pragma unroll
            for (int j = 0; j < kTN; ++j) reg_b[j] = __half2float(hb[j]);

            #pragma unroll
            for (int i = 0; i < kTM; ++i) {
                const float ra = __half2float(reg_a_buf[i][k]);
                #pragma unroll
                for (int j = 0; j < kTN; ++j) {
                    acc[i][j] = fmaf(ra, reg_b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    cp_async_wait<0>();

    const int row0 = block_row + ty * kTM;
    const int col0 = block_col + tx * kTN;
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int gr = row0 + i;
        if (gr < M) {
            if (col0 + 7 < N) {
                __half out_h[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) out_h[j] = __float2half_rn(acc[i][j]);
                *reinterpret_cast<uint4*>(C + static_cast<size_t>(gr) * N + col0) = *reinterpret_cast<uint4*>(out_h);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col0 + j < N) C[static_cast<size_t>(gr) * N + col0 + j] = __float2half_rn(acc[i][j]);
                }
            }
        }
    }
}

}  // namespace

void launch_hgemm_v4_cp_async(const __half* A, const __half* B, __half* C,
                              int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 8 != 0) || (N % 8 != 0) ||
        (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B) | reinterpret_cast<uintptr_t>(C)) & 0xF) != 0)) {
        launch_hgemm_v1_smem_tile(A, B, C, M, N, K, stream);
        return;
    }
    dim3 block(kThreads);
    dim3 grid(static_cast<unsigned int>(ceil_div(N, kBN)),
              static_cast<unsigned int>(ceil_div(M, kBM)));
    hgemm_v4_cp_async_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mco
