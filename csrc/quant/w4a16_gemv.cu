#include "mco/common.cuh"
#include "mco/quant.cuh"

#include <cstddef>
#include <cstdint>

namespace mco {
namespace {

// Unpacks 8 interleaved INT4 nibbles to exact (q - 8) / 128.0f in FP16 (compensated by scale * 128.0f in FP32).
__device__ __forceinline__ void unpack_word_gemv_div128(uint32_t w, __half2 (&out)[4]) {
    constexpr uint32_t kMask = 0x000F000Fu;
    constexpr uint32_t kMagic = 0x48004800u;  // 8.0 in both FP16 lanes (1 ULP = 1/128)
    const __half2 bias = __halves2half2(__ushort_as_half(0x4808), __ushort_as_half(0x4808));  // 8.0625
    uint32_t u0 = (w & kMask) | kMagic;
    uint32_t u1 = ((w >> 4) & kMask) | kMagic;
    uint32_t u2 = ((w >> 8) & kMask) | kMagic;
    uint32_t u3 = ((w >> 12) & kMask) | kMagic;
    out[0] = __hsub2(*reinterpret_cast<const __half2*>(&u0), bias);
    out[1] = __hsub2(*reinterpret_cast<const __half2*>(&u1), bias);
    out[2] = __hsub2(*reinterpret_cast<const __half2*>(&u2), bias);
    out[3] = __hsub2(*reinterpret_cast<const __half2*>(&u3), bias);
}

// Fast FP16x2 SIMD GEMV using __hfma2 per 32-element uint4 chunk, then FP32 group scaling.
// Eliminates the SIMT FP32 conversion bottleneck exposed by ncu (SM% > DRAM%).
// Note: weights are unpacked as exact (q - 8) / 128.0f in [-0.0625, +0.0546875] (2^-7 shift)
// and compensated via scale * 128.0f in FP32, keeping even a full 16-term same-sign FP16_MAX microblock
// (16 * 8 / 128 * 65504 = 65504) strictly finite in __half2 without extra instructions or registers.
template <int M_STATIC, int WARPS_PER_ROW>
__global__ void w4a16_gemv_kernel(const __half* __restrict__ X,
                                  const uint4* __restrict__ QW,
                                  const __half* __restrict__ S,
                                  const __half* __restrict__ bias,
                                  __half* __restrict__ Y,
                                  int M, int N, int K) {
    constexpr int kWarpsPerBlock = 4;
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    const int n = (WARPS_PER_ROW == 1)
        ? (static_cast<int>(blockIdx.x) * kWarpsPerBlock + warp_id)
        : static_cast<int>(blockIdx.x);
    if (n >= N) return;

    const int k_vec4 = K / 32;
    const int num_groups = K / kW4A16GroupSize;
    const uint4* qw_row = QW + static_cast<size_t>(n) * k_vec4;
    const __half* s_row = S + static_cast<size_t>(n) * num_groups;

    const int k_start = (WARPS_PER_ROW == 1) ? lane : (warp_id * 32 + lane);
    const int k_stride = WARPS_PER_ROW * 32;

    float acc[M_STATIC];
    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) acc[m] = 0.0f;

    const __half2 zero2 = __float2half2_rn(0.0f);

    #pragma unroll 4
    for (int kv = k_start; kv < k_vec4; kv += k_stride) {
        const uint4 qw = __ldg(qw_row + kv);
        const float scale = __half2float(__ldg(s_row + (kv >> 2))) * 128.0f;
        const uint32_t words[4] = {qw.x, qw.y, qw.z, qw.w};

        __half2 wh[4][4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            unpack_word_gemv_div128(words[i], wh[i]);
        }

        const size_t x_col = static_cast<size_t>(kv) * 32;
        #pragma unroll
        for (int m = 0; m < M_STATIC; ++m) {
            if (m < M) {
                const uint4* x_ptr = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * K + x_col);
                __half2 p0 = zero2;
                __half2 p1 = zero2;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint4 xv = __ldg(x_ptr + i);
                    const __half2* xh = reinterpret_cast<const __half2*>(&xv);
                    p0 = __hfma2(wh[i][0], xh[0], p0);
                    p1 = __hfma2(wh[i][1], xh[1], p1);
                    p0 = __hfma2(wh[i][2], xh[2], p0);
                    p1 = __hfma2(wh[i][3], xh[3], p1);
                }
                const __half2 ps = __hadd2(p0, p1);
                const float2 pf = __half22float2(ps);
                acc[m] = fmaf(pf.x + pf.y, scale, acc[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_STATIC; ++m) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[m] += __shfl_down_sync(0xffffffff, acc[m], offset);
        }
    }

    if constexpr (WARPS_PER_ROW == 1) {
        if (lane == 0) {
            const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) {
                    Y[static_cast<size_t>(m) * N + n] = __float2half_rn(acc[m] + b_val);
                }
            }
        }
    } else {
        __shared__ float smem[kWarpsPerBlock][M_STATIC];
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) smem[warp_id][m] = acc[m];
        }
        __syncthreads();
        if (warp_id == 0 && lane == 0) {
            const float b_val = (bias != nullptr) ? __half2float(__ldg(bias + n)) : 0.0f;
            #pragma unroll
            for (int m = 0; m < M_STATIC; ++m) {
                if (m < M) {
                    float sum = smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m] + b_val;
                    Y[static_cast<size_t>(m) * N + n] = __float2half_rn(sum);
                }
            }
        }
    }
}

template <int M_STATIC>
void dispatch_w4a16_warps(const __half* x, const uint32_t* qw, const __half* s, const __half* b,
                          __half* y, int M, int N, int K, cudaStream_t stream) {
    constexpr int kBlock = 128;  // 4 warps
    // N < 1024: 1 CTA (4 warps) collaborates along K for each output row n = blockIdx.x (WARPS_PER_ROW = 4).
    // N >= 1024: each warp independently computes one output row n = blockIdx.x * 4 + warp_id (WARPS_PER_ROW = 1).
    if (N < 1024) {
        dim3 grid(static_cast<unsigned int>(N));
        w4a16_gemv_kernel<M_STATIC, 4><<<grid, kBlock, 0, stream>>>(
            x, reinterpret_cast<const uint4*>(qw), s, b, y, M, N, K);
    } else {
        dim3 grid(static_cast<unsigned int>(ceil_div(N, 4)));
        w4a16_gemv_kernel<M_STATIC, 1><<<grid, kBlock, 0, stream>>>(
            x, reinterpret_cast<const uint4*>(qw), s, b, y, M, N, K);
    }
}

}  // namespace

void launch_w4a16_gemv(const __half* x, const uint32_t* qweight, const __half* scales,
                       const __half* bias, __half* y, int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (M == 1) dispatch_w4a16_warps<1>(x, qweight, scales, bias, y, M, N, K, stream);
    else if (M <= 2) dispatch_w4a16_warps<2>(x, qweight, scales, bias, y, M, N, K, stream);
    else if (M <= 4) dispatch_w4a16_warps<4>(x, qweight, scales, bias, y, M, N, K, stream);
    else dispatch_w4a16_warps<8>(x, qweight, scales, bias, y, M, N, K, stream);
}

}  // namespace mco
