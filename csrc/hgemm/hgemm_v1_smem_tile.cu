#include "mco/common.cuh"
#include "mco/hgemm.cuh"

namespace mco {
namespace {

constexpr int kTile = 32;

__global__ void hgemm_v1_smem_tile_kernel(const __half* __restrict__ A,
                                          const __half* __restrict__ B,
                                          __half* __restrict__ C,
                                          int M, int N, int K) {
    // Deliberately unpadded [32][32] shared memory baseline for Step 1 of the ladder.
    __shared__ __half As[kTile][kTile];
    __shared__ __half Bs[kTile][kTile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;

    float acc = 0.0f;
    const int num_tiles = (K + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * kTile + tx;
        const int b_row = t * kTile + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : __float2half(0.0f);
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : __float2half(0.0f);
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc += __half2float(As[ty][k]) * __half2float(Bs[k][tx]);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = __float2half_rn(acc);
    }
}

}  // namespace

void launch_hgemm_v1_smem_tile(const __half* A, const __half* B, __half* C,
                               int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(kTile, kTile);
    dim3 grid(static_cast<unsigned int>(ceil_div(N, kTile)),
              static_cast<unsigned int>(ceil_div(M, kTile)));
    hgemm_v1_smem_tile_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mco
