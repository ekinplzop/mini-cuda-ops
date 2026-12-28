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

// Uses 128-bit (uint4 = 8 halfs) coalesced global loads + 8x8 FP32 register blocking.
// As is deliberately transposed without padding/swizzling so bank conflicts show up in ncu.
__global__ void hgemm_v2_vec4_reg_tile_kernel(const __half* __restrict__ A,
                                              const __half* __restrict__ B,
                                              __half* __restrict__ C,
                                              int M, int N, int K) {
    __shared__ __half As[kBK][kBM];
    __shared__ __half Bs[kBK][kBN];

    const int tid = threadIdx.x;
    const int ty = tid / (kBN / kTN);  // 0..15
    const int tx = tid % (kBN / kTN);  // 0..15

    const int block_row = blockIdx.y * kBM;
    const int block_col = blockIdx.x * kBN;

    // 128x16 / 8 = 256 uint4 chunks -> 1 load per thread for A
    const int a_row_l = tid / (kBK / 8);        // 0..127
    const int a_col_l = (tid % (kBK / 8)) * 8;  // 0 or 8

    // 16x128 / 8 = 256 uint4 chunks -> 1 load per thread for B
    const int b_row_l = tid / (kBN / 8);        // 0..15
    const int b_col_l = (tid % (kBN / 8)) * 8;  // 0, 8, ..., 120

    float acc[kTM][kTN];
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        #pragma unroll
        for (int j = 0; j < kTN; ++j) {
            acc[i][j] = 0.0f;
        }
    }

    const __half zero_h = __float2half(0.0f);
    for (int k0 = 0; k0 < K; k0 += kBK) {
        const int gr_a = block_row + a_row_l;
        const int gc_a = k0 + a_col_l;
        uint4 va = make_uint4(0, 0, 0, 0);
        if (gr_a < M && gc_a + 7 < K) {
            va = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gr_a) * K + gc_a);
        }
        const __half* va_h = reinterpret_cast<const __half*>(&va);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            As[a_col_l + i][a_row_l] = (gr_a < M && gc_a + i < K) ? va_h[i] : zero_h;
        }

        const int gr_b = k0 + b_row_l;
        const int gc_b = block_col + b_col_l;
        uint4 vb = make_uint4(0, 0, 0, 0);
        if (gr_b < K && gc_b + 7 < N) {
            vb = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(gr_b) * N + gc_b);
        }
        *reinterpret_cast<uint4*>(&Bs[b_row_l][b_col_l]) = vb;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            float reg_a[kTM];
            float reg_b[kTN];
            #pragma unroll
            for (int i = 0; i < kTM; ++i) {
                reg_a[i] = __half2float(As[k][ty * kTM + i]);
            }
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                reg_b[j] = __half2float(Bs[k][tx * kTN + j]);
            }
            #pragma unroll
            for (int i = 0; i < kTM; ++i) {
                #pragma unroll
                for (int j = 0; j < kTN; ++j) {
                    acc[i][j] = fmaf(reg_a[i], reg_b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

    const int row0 = block_row + ty * kTM;
    const int col0 = block_col + tx * kTN;
    #pragma unroll
    for (int i = 0; i < kTM; ++i) {
        const int gr = row0 + i;
        if (gr < M) {
            #pragma unroll
            for (int j = 0; j < kTN; ++j) {
                const int gc = col0 + j;
                if (gc < N) {
                    C[static_cast<size_t>(gr) * N + gc] = __float2half_rn(acc[i][j]);
                }
            }
        }
    }
}

}  // namespace

void launch_hgemm_v2_vec4_reg_tile(const __half* A, const __half* B, __half* C,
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
    hgemm_v2_vec4_reg_tile_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mco
