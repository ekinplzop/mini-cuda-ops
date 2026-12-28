#include "mco/common.cuh"
#include "mco/kernels.cuh"

#include <cstdint>

namespace mco {
namespace {

__global__ void smoke_add_f32_vec4_kernel(const float4* __restrict__ a,
                                          const float4* __restrict__ b,
                                          float4* __restrict__ c,
                                          int64_t n_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_vec) {
        const float4 va = a[idx];
        const float4 vb = b[idx];
        c[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }
}

__global__ void smoke_add_f32_tail_kernel(const float* __restrict__ a,
                                          const float* __restrict__ b,
                                          float* __restrict__ c,
                                          int64_t start,
                                          int64_t n) {
    const int64_t idx = start + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        c[idx] = a[idx] + b[idx];
    }
}

}  // namespace

void launch_smoke_add_f32(const float* a,
                          const float* b,
                          float* c,
                          int64_t n,
                          cudaStream_t stream) {
    if (n <= 0) {
        return;
    }

    constexpr int kBlockSize = 256;
    const bool aligned16 =
        ((reinterpret_cast<uintptr_t>(a) |
          reinterpret_cast<uintptr_t>(b) |
          reinterpret_cast<uintptr_t>(c)) & 0xF) == 0;

    if (aligned16 && n >= 4) {
        const int64_t n_vec = n / 4;
        const int64_t grid_vec = ceil_div(n_vec, kBlockSize);
        smoke_add_f32_vec4_kernel<<<static_cast<unsigned int>(grid_vec), kBlockSize, 0, stream>>>(
            reinterpret_cast<const float4*>(a),
            reinterpret_cast<const float4*>(b),
            reinterpret_cast<float4*>(c),
            n_vec);

        const int64_t tail_start = n_vec * 4;
        const int64_t tail_n = n - tail_start;
        if (tail_n > 0) {
            smoke_add_f32_tail_kernel<<<1, 32, 0, stream>>>(a, b, c, tail_start, n);
        }
    } else {
        const int64_t grid = ceil_div(n, kBlockSize);
        smoke_add_f32_tail_kernel<<<static_cast<unsigned int>(grid), kBlockSize, 0, stream>>>(
            a, b, c, 0, n);
    }
}

}  // namespace mco
