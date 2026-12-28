#include "mco/common.cuh"
#include "mco/hgemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstddef>

namespace mco {
namespace {

constexpr int kTile = 32;

template <typename T>
__device__ __forceinline__ float to_float(T x);
template <>
__device__ __forceinline__ float to_float<__half>(__half x) { return __half2float(x); }
template <>
__device__ __forceinline__ float to_float<__nv_bfloat16>(__nv_bfloat16 x) { return __bfloat162float(x); }

template <typename T>
__device__ __forceinline__ T from_float(float x);
template <>
__device__ __forceinline__ __half from_float<__half>(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

template <typename T>
__global__ void hgemm_v1_smem_tile_kernel(const T* __restrict__ A,
                                          const T* __restrict__ B,
                                          T* __restrict__ C,
                                          int M, int N, int K) {
    // Deliberately unpadded [32][32] shared memory baseline for Step 1 of the ladder.
    __shared__ T As[kTile][kTile];
    __shared__ T Bs[kTile][kTile];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * kTile + ty;
    const int col = blockIdx.x * kTile + tx;
    const T zero = from_float<T>(0.0f);

    float acc = 0.0f;
    const int num_tiles = (K + kTile - 1) / kTile;
    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * kTile + tx;
        const int b_row = t * kTile + ty;

        As[ty][tx] = (row < M && a_col < K)
            ? A[static_cast<size_t>(row) * K + a_col] : zero;
        Bs[ty][tx] = (b_row < K && col < N)
            ? B[static_cast<size_t>(b_row) * N + col] : zero;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < kTile; ++k) {
            acc += to_float(As[ty][k]) * to_float(Bs[k][tx]);
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[static_cast<size_t>(row) * N + col] = from_float<T>(acc);
    }
}

template <typename T>
void launch_v1_impl(const T* A, const T* B, T* C, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    dim3 block(kTile, kTile);
    dim3 grid(static_cast<unsigned int>(ceil_div(N, kTile)),
              static_cast<unsigned int>(ceil_div(M, kTile)));
    hgemm_v1_smem_tile_kernel<T><<<grid, block, 0, stream>>>(A, B, C, M, N, K);
}

}  // namespace

void launch_hgemm_v1_smem_tile(const __half* A, const __half* B, __half* C,
                               int M, int N, int K, cudaStream_t stream) {
    launch_v1_impl<__half>(A, B, C, M, N, K, stream);
}

void launch_hgemm_v1_smem_tile_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                                    int M, int N, int K, cudaStream_t stream) {
    launch_v1_impl<__nv_bfloat16>(A, B, C, M, N, K, stream);
}

}  // namespace mco
