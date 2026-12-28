#include "mco/common.cuh"
#include "mco/fused.cuh"

#include <cstdint>

namespace mco {
namespace {

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + __expf(-x));
}

__global__ void fused_swiglu_vec8_kernel(const uint4* __restrict__ gate,
                                         const uint4* __restrict__ up,
                                         uint4* __restrict__ out,
                                         int64_t n_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n_vec) {
        const uint4 gp = gate[idx];
        const uint4 up_p = up[idx];
        const __half2* gh = reinterpret_cast<const __half2*>(&gp);
        const __half2* uh = reinterpret_cast<const __half2*>(&up_p);
        uint4 op;
        __half2* oh = reinterpret_cast<__half2*>(&op);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 gf = __half22float2(gh[j]);
            const float2 uf = __half22float2(uh[j]);
            oh[j] = __floats2half2_rn(silu_f32(gf.x) * uf.x, silu_f32(gf.y) * uf.y);
        }
        out[idx] = op;
    }
}

__global__ void fused_swiglu_tail_kernel(const __half* __restrict__ gate,
                                         const __half* __restrict__ up,
                                         __half* __restrict__ out,
                                         int64_t start,
                                         int64_t n) {
    const int64_t idx = start + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        const float g = __half2float(gate[idx]);
        const float u = __half2float(up[idx]);
        out[idx] = __float2half_rn(silu_f32(g) * u);
    }
}

}  // namespace

void launch_fused_swiglu(const __half* gate, const __half* up, __half* out,
                         int64_t numel, cudaStream_t stream) {
    if (numel <= 0) return;
    constexpr int kBlock = 256;
    const bool aligned16 =
        (((reinterpret_cast<uintptr_t>(gate) |
           reinterpret_cast<uintptr_t>(up) |
           reinterpret_cast<uintptr_t>(out)) & 0xF) == 0);
    if (aligned16 && numel >= 8) {
        const int64_t n_vec = numel / 8;
        const int64_t grid_vec = ceil_div(n_vec, kBlock);
        fused_swiglu_vec8_kernel<<<static_cast<unsigned int>(grid_vec), kBlock, 0, stream>>>(
            reinterpret_cast<const uint4*>(gate),
            reinterpret_cast<const uint4*>(up),
            reinterpret_cast<uint4*>(out),
            n_vec);
        const int64_t tail_start = n_vec * 8;
        if (tail_start < numel) {
            fused_swiglu_tail_kernel<<<1, 32, 0, stream>>>(gate, up, out, tail_start, numel);
        }
    } else {
        const int64_t grid = ceil_div(numel, kBlock);
        fused_swiglu_tail_kernel<<<static_cast<unsigned int>(grid), kBlock, 0, stream>>>(
            gate, up, out, 0, numel);
    }
}

}  // namespace mco
