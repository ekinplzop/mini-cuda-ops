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
// Pad stride by 8 halfs (16B = 4 banks) to keep uint4 alignment AND eliminate bank conflicts.
constexpr int kAPad = 8;
constexpr int kBPad = 8;

__global__ void hgemm_v3_swizzle_kernel(const __half* __restrict__ A,
                                        const __half* __restrict__ B,
                                        __half* __restrict__ C,
                                        int M, int N, int K) {
    __shared__ __align__(16) __half As[kBK][kBM + kAPad];
    __shared__ __align__(16) __half Bs[kBK][kBN + kBPad];

    const int tid = threadIdx.x;
    const int ty = tid / (kBN / kTN);  // 0..15
    const int tx = tid % (kBN / kTN);  // 0..15

    const int block_row = blockIdx.y * kBM;
    const int block_col = blockIdx.x * kBN;

    const int a_row_l = tid / (kBK / 8);        // 0..127
    const int a_col_l = (tid % (kBK / 8)) * 8;  // 0 or 8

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

    // Swizzle map for 16B-aligned bank-conflict-free shared access on row loads (8-half chunks).
    auto swiz_col = [](int row, int col_vec) {
        return (col_vec ^ (row & 7)) * 8;
    };

    const int ty_vec = ty;  // 0..15 -> 8-half chunk index
    const int tx_vec = tx;  // 0..15 -> 8-half chunk index

    for (int k0 = 0; k0 < K; k0 += kBK) {
        const int gr_a = block_row + a_row_l;
        const int gc_a = k0 + a_col_l;
        uint4 va = make_uint4(0, 0, 0, 0);
        if (gr_a < M && gc_a + 7 < K) {
            va = *reinterpret_cast<const uint4*>(A + static_cast<size_t>(gr_a) * K + gc_a);
        }
        const __half* va_h = reinterpret_cast<const __half*>(&va);
        // Transpose A into padded As[k][m]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int rk = a_col_l + i;
            As[rk][a_row_l] = va_h[i];
        }

        const int gr_b = k0 + b_row_l;
        const int gc_b = block_col + b_col_l;
        uint4 vb = make_uint4(0, 0, 0, 0);
        if (gr_b < K && gc_b + 7 < N) {
            vb = *reinterpret_cast<const uint4*>(B + static_cast<size_t>(gr_b) * N + gc_b);
        }
        const int b_c = swiz_col(b_row_l, b_col_l >> 3);
        *reinterpret_cast<uint4*>(&Bs[b_row_l][b_c]) = vb;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kBK; ++k) {
            const uint4 sa = *reinterpret_cast<const uint4*>(&As[k][ty_vec * kTM]);
            const uint4 sb = *reinterpret_cast<const uint4*>(&Bs[k][swiz_col(k, tx_vec)]);
            const __half* ha = reinterpret_cast<const __half*>(&sa);
            const __half* hb = reinterpret_cast<const __half*>(&sb);

            float reg_a[kTM];
            float reg_b[kTN];
            #pragma unroll
            for (int i = 0; i < kTM; ++i) reg_a[i] = __half2float(ha[i]);
            #pragma unroll
            for (int j = 0; j < kTN; ++j) reg_b[j] = __half2float(hb[j]);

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
            if (col0 + 7 < N) {
                __half out_h[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    out_h[j] = __float2half_rn(acc[i][j]);
                }
                *reinterpret_cast<uint4*>(C + static_cast<size_t>(gr) * N + col0) = *reinterpret_cast<uint4*>(out_h);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (col0 + j < N) {
                        C[static_cast<size_t>(gr) * N + col0 + j] = __float2half_rn(acc[i][j]);
                    }
                }
            }
        }
    }
}

}  // namespace

void launch_hgemm_v3_swizzle(const __half* A, const __half* B, __half* C,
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
    hgemm_v3_swizzle_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mco
