#include "mco/common.cuh"
#include "mco/fused.cuh"

#include <cstddef>
#include <cstdint>

namespace mco {
namespace {

template <bool FUSE_ADD, bool VEC8>
__global__ void rms_norm_kernel(const __half* __restrict__ x,
                                const __half* __restrict__ residual,
                                const __half* __restrict__ weight,
                                __half* __restrict__ norm_out,
                                __half* __restrict__ residual_out,
                                int hidden,
                                float eps) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const size_t row_off = static_cast<size_t>(row) * hidden;

    float sum_sq = 0.0f;
    if constexpr (VEC8) {
        const int hidden_vec = hidden / 8;
        const uint4* xv = reinterpret_cast<const uint4*>(x + row_off);
        const uint4* rv = FUSE_ADD ? reinterpret_cast<const uint4*>(residual + row_off) : nullptr;
        uint4* r_out_v = FUSE_ADD ? reinterpret_cast<uint4*>(residual_out + row_off) : nullptr;

        for (int i = tid; i < hidden_vec; i += blockDim.x) {
            uint4 x_pack = xv[i];
            __half2* xh = reinterpret_cast<__half2*>(&x_pack);
            if constexpr (FUSE_ADD) {
                uint4 r_pack = rv[i];
                const __half2* rh = reinterpret_cast<const __half2*>(&r_pack);
                uint4 res_pack;
                __half2* resh = reinterpret_cast<__half2*>(&res_pack);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __half22float2(xh[j]);
                    const float2 rf = __half22float2(rh[j]);
                    const float v0 = xf.x + rf.x;
                    const float v1 = xf.y + rf.y;
                    sum_sq = fmaf(v0, v0, sum_sq);
                    sum_sq = fmaf(v1, v1, sum_sq);
                    resh[j] = __floats2half2_rn(v0, v1);
                }
                r_out_v[i] = res_pack;
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 xf = __half22float2(xh[j]);
                    sum_sq = fmaf(xf.x, xf.x, sum_sq);
                    sum_sq = fmaf(xf.y, xf.y, sum_sq);
                }
            }
        }
    } else {
        for (int i = tid; i < hidden; i += blockDim.x) {
            float v = __half2float(x[row_off + i]);
            if constexpr (FUSE_ADD) {
                v += __half2float(residual[row_off + i]);
                residual_out[row_off + i] = __float2half_rn(v);
            }
            sum_sq = fmaf(v, v, sum_sq);
        }
    }

    // Warp + block reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xffffffff, sum_sq, offset);
    }
    __shared__ float smem[32];
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) smem[warp_id] = sum_sq;
    __syncthreads();

    const int num_warps = blockDim.x >> 5;
    float block_sum = (tid < num_warps) ? smem[tid] : 0.0f;
    if (warp_id == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffff, block_sum, offset);
        }
        if (lane == 0) smem[0] = rsqrtf(block_sum / static_cast<float>(hidden) + eps);
    }
    __syncthreads();
    const float inv_rms = smem[0];

    if constexpr (VEC8) {
        const int hidden_vec = hidden / 8;
        const uint4* src_v = reinterpret_cast<const uint4*>((FUSE_ADD ? residual_out : x) + row_off);
        const uint4* wv = reinterpret_cast<const uint4*>(weight);
        uint4* out_v = reinterpret_cast<uint4*>(norm_out + row_off);

        for (int i = tid; i < hidden_vec; i += blockDim.x) {
            const uint4 sp = src_v[i];
            const uint4 wp = __ldg(wv + i);
            const __half2* sh = reinterpret_cast<const __half2*>(&sp);
            const __half2* wh = reinterpret_cast<const __half2*>(&wp);
            uint4 op;
            __half2* oh = reinterpret_cast<__half2*>(&op);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 sf = __half22float2(sh[j]);
                const float2 wf = __half22float2(wh[j]);
                oh[j] = __floats2half2_rn(sf.x * inv_rms * wf.x, sf.y * inv_rms * wf.y);
            }
            out_v[i] = op;
        }
    } else {
        const __half* src = (FUSE_ADD ? residual_out : x) + row_off;
        for (int i = tid; i < hidden; i += blockDim.x) {
            const float v = __half2float(src[i]) * inv_rms * __half2float(weight[i]);
            norm_out[row_off + i] = __float2half_rn(v);
        }
    }
}

int pick_threads(int hidden) {
    if (hidden >= 4096) return 512;
    if (hidden >= 1024) return 256;
    return 128;
}

}  // namespace

void launch_rms_norm(const __half* x, const __half* weight, __half* out,
                     int rows, int hidden, float eps, cudaStream_t stream) {
    if (rows <= 0 || hidden <= 0) return;
    const int threads = pick_threads(hidden);
    const bool vec8 = (hidden % 8 == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(weight) |
           reinterpret_cast<uintptr_t>(out)) & 0xF) == 0);
    if (vec8) {
        rms_norm_kernel<false, true><<<rows, threads, 0, stream>>>(x, nullptr, weight, out, nullptr, hidden, eps);
    } else {
        rms_norm_kernel<false, false><<<rows, threads, 0, stream>>>(x, nullptr, weight, out, nullptr, hidden, eps);
    }
}

void launch_fused_add_rms_norm(const __half* x, const __half* residual, const __half* weight,
                               __half* norm_out, __half* residual_out,
                               int rows, int hidden, float eps, cudaStream_t stream) {
    if (rows <= 0 || hidden <= 0) return;
    const int threads = pick_threads(hidden);
    const bool vec8 = (hidden % 8 == 0) &&
        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(residual) |
           reinterpret_cast<uintptr_t>(weight) | reinterpret_cast<uintptr_t>(norm_out) |
           reinterpret_cast<uintptr_t>(residual_out)) & 0xF) == 0);
    if (vec8) {
        rms_norm_kernel<true, true><<<rows, threads, 0, stream>>>(
            x, residual, weight, norm_out, residual_out, hidden, eps);
    } else {
        rms_norm_kernel<true, false><<<rows, threads, 0, stream>>>(
            x, residual, weight, norm_out, residual_out, hidden, eps);
    }
}

}  // namespace mco
