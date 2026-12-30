#include "mco/common.cuh"
#include "mco/quant.cuh"

#include <cmath>
#include <cstddef>
#include <cstdint>

namespace mco {
namespace {

__device__ __forceinline__ uint32_t pack_interleaved_8(const uint32_t q[8]) {
    return (q[0] << 0)  | (q[2] << 4)  | (q[4] << 8)  | (q[6] << 12) |
           (q[1] << 16) | (q[3] << 20) | (q[5] << 24) | (q[7] << 28);
}

// Unpacks 8 interleaved INT4 nibbles to exact (q - 8) in FP16 (multiplied directly by group scale).
__device__ __forceinline__ void unpack_word_dequant(uint32_t w, __half2 (&out)[4]) {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kMagic = 0x64006400u;
    const __half2 bias = __halves2half2(__ushort_as_half(0x6408), __ushort_as_half(0x6408));  // 1024.0 + 8.0
    uint32_t u0 = (w & kMask) | kMagic;
    uint32_t u1 = ((w >> 4) & kMask) | kMagic;
    uint32_t u2 = ((w >> 8) & kMask) | kMagic;
    uint32_t u3 = ((w >> 12) & kMask) | kMagic;
    out[0] = __hsub2(*reinterpret_cast<const __half2*>(&u0), bias);
    out[1] = __hsub2(*reinterpret_cast<const __half2*>(&u1), bias);
    out[2] = __hsub2(*reinterpret_cast<const __half2*>(&u2), bias);
    out[3] = __hsub2(*reinterpret_cast<const __half2*>(&u3), bias);
}

// 1 warp (32 threads) per (row n, group g) where group_size = 128 (4 weights/thread).
__global__ void w4a16_pack_kernel(const __half* __restrict__ weight,
                                  uint32_t* __restrict__ qweight,
                                  __half* __restrict__ scales,
                                  int N, int K) {
    const int64_t num_groups = K / kW4A16GroupSize;
    const int64_t warp_global = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t total_groups = static_cast<int64_t>(N) * num_groups;
    if (warp_global >= total_groups) return;

    const int64_t n = warp_global / num_groups;
    const int64_t g = warp_global % num_groups;
    const size_t k_base = static_cast<size_t>(g) * kW4A16GroupSize;
    const __half* w_row = weight + static_cast<size_t>(n) * K + k_base;

    float vals[4];
    float local_max = 0.0f;
    float local_min = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i] = __half2float(w_row[lane * 4 + i]);
        local_max = fmaxf(local_max, vals[i]);
        local_min = fminf(local_min, vals[i]);
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffff, local_max, offset));
        local_min = fminf(local_min, __shfl_xor_sync(0xffffffff, local_min, offset));
    }
    // Asymmetric range-preserving scale for [-8, +7] grid (matches mini-infer Q4_0).
    // Floor at 1e-7f so __float2half_rn stays strictly positive (above FP16 min subnormal 5.96e-8).
    const float raw_scale = fmaxf(local_max / 7.0f, -local_min / 8.0f);
    const __half scale_h = __float2half_rn(fmaxf(raw_scale, 1.0e-7f));
    const float inv_scale = 1.0f / __half2float(scale_h);

    if (lane == 0) {
        scales[static_cast<size_t>(n) * num_groups + g] = scale_h;
    }

    // Two adjacent lanes (even/odd) jointly hold 8 consecutive weights for 1 uint32_t word.
    uint32_t q[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qi = __float2int_rn(vals[i] * inv_scale) + 8;
        qi = max(0, min(15, qi));
        q[i] = static_cast<uint32_t>(qi);
    }
    // Exchange odd lane's 4 weights with even lane.
    uint32_t q_hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        q_hi[i] = __shfl_down_sync(0xffffffff, q[i], 1);
    }
    if ((lane & 1) == 0) {
        uint32_t q8[8] = {q[0], q[1], q[2], q[3], q_hi[0], q_hi[1], q_hi[2], q_hi[3]};
        const int word_idx = lane >> 1;  // 0..15 within group
        const int k_words = K / 8;
        qweight[static_cast<size_t>(n) * k_words + g * 16 + word_idx] = pack_interleaved_8(q8);
    }
}

// Each thread dequantizes 1 uint4 (4 uint32_t = 32 weights) -> 32 FP16 outputs.
__global__ void w4a16_dequant_kernel(const uint4* __restrict__ qweight,
                                     const __half* __restrict__ scales,
                                     uint4* __restrict__ out,
                                     int N, int K_vec4) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(N) * K_vec4;
    if (idx >= total) return;

    const int n = static_cast<int>(idx / K_vec4);
    const int kv = static_cast<int>(idx % K_vec4);
    const int num_groups = K_vec4 / 4;
    const __half s_h = scales[static_cast<size_t>(n) * num_groups + (kv >> 2)];
    const __half2 s2 = __half2half2(s_h);

    const uint4 qw = __ldg(qweight + idx);
    const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

    uint4* out_ptr = out + static_cast<size_t>(idx) * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        __half2 h[4];
        unpack_word_dequant(words[i], h);
        h[0] = __hmul2(h[0], s2);
        h[1] = __hmul2(h[1], s2);
        h[2] = __hmul2(h[2], s2);
        h[3] = __hmul2(h[3], s2);
        uint4 pack;
        pack.x = *reinterpret_cast<const uint32_t*>(&h[0]);
        pack.y = *reinterpret_cast<const uint32_t*>(&h[1]);
        pack.z = *reinterpret_cast<const uint32_t*>(&h[2]);
        pack.w = *reinterpret_cast<const uint32_t*>(&h[3]);
        out_ptr[i] = pack;
    }
}

}  // namespace

void launch_w4a16_pack(const __half* weight, uint32_t* qweight, __half* scales,
                       int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int64_t total_warps = static_cast<int64_t>(N) * (K / kW4A16GroupSize);
    constexpr int kWarpsPerBlock = 4;
    const int grid = static_cast<int>(ceil_div(total_warps, kWarpsPerBlock));
    w4a16_pack_kernel<<<grid, kWarpsPerBlock * 32, 0, stream>>>(weight, qweight, scales, N, K);
}

void launch_w4a16_dequant(const uint32_t* qweight, const __half* scales, __half* out,
                          int N, int K, cudaStream_t stream) {
    if (N <= 0 || K <= 0) return;
    const int k_vec4 = K / 32;
    const int64_t total = static_cast<int64_t>(N) * k_vec4;
    constexpr int kBlock = 256;
    const int grid = static_cast<int>(ceil_div(total, kBlock));
    w4a16_dequant_kernel<<<grid, kBlock, 0, stream>>>(
        reinterpret_cast<const uint4*>(qweight),
        scales,
        reinterpret_cast<uint4*>(out),
        N, k_vec4);
}

}  // namespace mco
