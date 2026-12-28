#include "mco/common.cuh"
#include "mco/hgemm.cuh"

#include <cstddef>

namespace mco {
namespace {

__global__ void hgemm_v0_naive_kernel(const __half* __restrict__ A,
                                      const __half* __restrict__ B,
                                      __half* __restrict__ C,
                                      int M, int N, int K) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= M || col >= N) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __half2float(A[static_cast<size_t>(row) * K + k]) *
               __half2float(B[static_cast<size_t>(k) * N + col]);
    }
    C[static_cast<size_t>(row) * N + col] = __float2half_rn(acc);
}

}  // namespace

void launch_hgemm_v0_naive(const __half* A, const __half* B, __half* C,
                           int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(16, 16);
    dim3 grid(static_cast<unsigned int>(ceil_div(N, 16)),
              static_cast<unsigned int>(ceil_div(M, 16)));
    hgemm_v0_naive_kernel<<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace mco
