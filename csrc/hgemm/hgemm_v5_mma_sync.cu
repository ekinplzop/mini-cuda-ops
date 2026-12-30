#include "mco/common.cuh"
#include "mco/hgemm.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <array>
#include <atomic>
#include <cstdint>

namespace mco {
namespace {

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr, bool pred) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(addr));
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16(float (&d)[4],
                                             const uint32_t (&a)[4],
                                             const uint32_t (&b)[2],
                                             const float (&c)[4]);

template <>
__device__ __forceinline__ void mma_m16n8k16<__half>(float (&d)[4],
                                                     const uint32_t (&a)[4],
                                                     const uint32_t (&b)[2],
                                                     const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <>
__device__ __forceinline__ void mma_m16n8k16<__nv_bfloat16>(float (&d)[4],
                                                            const uint32_t (&a)[4],
                                                            const uint32_t (&b)[2],
                                                            const float (&c)[4]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <typename T>
__device__ __forceinline__ uint32_t pack2(float lo, float hi);

template <>
__device__ __forceinline__ uint32_t pack2<__half>(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

template <>
__device__ __forceinline__ uint32_t pack2<__nv_bfloat16>(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

template <typename T>
__device__ __forceinline__ T scalar_from_float(float x);
template <>
__device__ __forceinline__ __half scalar_from_float<__half>(float x) { return __float2half_rn(x); }
template <>
__device__ __forceinline__ __nv_bfloat16 scalar_from_float<__nv_bfloat16>(float x) { return __float2bfloat16_rn(x); }

// Generic high-throughput Tensor Core HGEMM kernel:
//   - L2 Cache CTA Swizzling (GROUP_M = 8)
//   - Multi-stage cp.async.cg.shared.global software pipeline
//   - Bank-conflict-free XOR swizzle for A (BK=32) and B (BN=128 or 256)
//   - ldmatrix.x4 (A) + ldmatrix.x4.trans (B) with register double-buffering across k16
//   - mma.sync.aligned.m16n8k16 FP32 accumulation
//   - Vectorized 32-bit packed (half2 / bf162) epilogue stores
template <typename T, int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES>
__global__ void hgemm_v5_mma_sync_kernel(const T* __restrict__ A,
                                         const T* __restrict__ B,
                                         T* __restrict__ C,
                                         int M, int N, int K) {
    static_assert(BK == 32, "Swizzle math assumes BK == 32 (4 x 16B chunks per row)");
    static_assert(BN % 16 == 0, "ldmatrix.x4.trans loads n16 tiles");

    constexpr int WM = BM / WARPS_M;
    constexpr int WN = BN / WARPS_N;
    constexpr int M_TILES = WM / 16;
    constexpr int N_TILES = WN / 8;
    constexpr int N_PAIRS = N_TILES / 2;
    constexpr int THREADS = WARPS_M * WARPS_N * 32;
    constexpr int A_CHUNKS = BK / 8;  // 4
    constexpr int B_CHUNKS = BN / 8;  // 16 or 32
    constexpr int A_LOADS = (BM * A_CHUNKS) / THREADS;
    constexpr int B_LOADS = (BK * B_CHUNKS) / THREADS;
    constexpr int GROUP_M = 8;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    T* As = reinterpret_cast<T*>(smem_raw);
    T* Bs = As + (STAGES * BM * BK);

    // L2-friendly CTA swizzling in groups of GROUP_M along M.
    const int num_pid_m = (M + BM - 1) / BM;
    const int num_pid_n = (N + BN - 1) / BN;
    const int pid = blockIdx.x;
    const int num_pid_in_group = GROUP_M * num_pid_n;
    const int group_id = pid / num_pid_in_group;
    const int first_pid_m = group_id * GROUP_M;
    const int group_size_m = min(num_pid_m - first_pid_m, GROUP_M);
    const int pid_m = first_pid_m + (pid % group_size_m);
    const int pid_n = (pid % num_pid_in_group) / group_size_m;

    const int block_row = pid_m * BM;
    const int block_col = pid_n * BN;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id / WARPS_N;
    const int warp_n = warp_id % WARPS_N;

    const int m_ld_local = lane_id & 15;
    const int k_ld_local = lane_id >> 4;  // 0 or 1
    const int bk_ld_local = lane_id & 15;
    const int bn_ld_local = lane_id >> 4;  // 0 or 1

    const int group_id_out = lane_id >> 2;
    const int tid_in_group = lane_id & 3;

    auto a_smem_ptr = [&](int stage, int r, int c_vec) -> T* {
        const int c_swiz = c_vec ^ ((r >> 1) & 3);
        return As + (stage * BM + r) * BK + c_swiz * 8;
    };

    auto b_smem_ptr = [&](int stage, int r, int c_vec) -> T* {
        const int c_swiz = c_vec ^ (r & 7);
        return Bs + (stage * BK + r) * BN + c_swiz * 8;
    };

    float acc[M_TILES][N_TILES][4];
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        #pragma unroll
        for (int in = 0; in < N_TILES; ++in) {
            acc[im][in][0] = 0.0f;
            acc[im][in][1] = 0.0f;
            acc[im][in][2] = 0.0f;
            acc[im][in][3] = 0.0f;
        }
    }

    const int num_tiles = (K + BK - 1) / BK;

    // Precompute global load coordinates & predicates
    int a_r[A_LOADS];
    int a_c[A_LOADS];
    bool a_row_valid[A_LOADS];
    #pragma unroll
    for (int l = 0; l < A_LOADS; ++l) {
        const int chunk_idx = tid + l * THREADS;
        a_r[l] = chunk_idx / A_CHUNKS;
        a_c[l] = chunk_idx % A_CHUNKS;
        a_row_valid[l] = (block_row + a_r[l]) < M;
    }

    int b_r[B_LOADS];
    int b_c[B_LOADS];
    bool b_col_valid[B_LOADS];
    #pragma unroll
    for (int l = 0; l < B_LOADS; ++l) {
        const int chunk_idx = tid + l * THREADS;
        b_r[l] = chunk_idx / B_CHUNKS;
        b_c[l] = chunk_idx % B_CHUNKS;
        b_col_valid[l] = (block_col + b_c[l] * 8 + 7) < N;
    }

    auto issue_stage = [&](int stage, int tile_idx) {
        const int k0 = tile_idx * BK;
        #pragma unroll
        for (int l = 0; l < A_LOADS; ++l) {
            const int gc = k0 + a_c[l] * 8;
            const bool pred = a_row_valid[l] && (gc + 7 < K);
            const int gr = block_row + a_r[l];
            cp_async_cg_16b(a_smem_ptr(stage, a_r[l], a_c[l]),
                            A + (pred ? (static_cast<size_t>(gr) * K + gc) : 0),
                            pred);
        }
        #pragma unroll
        for (int l = 0; l < B_LOADS; ++l) {
            const int gr = k0 + b_r[l];
            const bool pred = (gr < K) && b_col_valid[l];
            const int gc = block_col + b_c[l] * 8;
            cp_async_cg_16b(b_smem_ptr(stage, b_r[l], b_c[l]),
                            B + (pred ? (static_cast<size_t>(gr) * N + gc) : 0),
                            pred);
        }
        cp_async_commit();
    };

    // Prologue: fill STAGES - 1 stages
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < num_tiles) {
            issue_stage(s, s);
        } else {
            cp_async_commit();
        }
    }

    uint32_t frag_a[2][M_TILES][4];
    uint32_t frag_b[2][N_PAIRS][4];

    auto load_k_frags = [&](int stage, int k_step, int reg_buf) {
        const int k_chunk = k_step * 2;
        const int k_row = k_step * 16;
        #pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            const int r = warp_m * WM + im * 16 + m_ld_local;
            const int c = k_chunk + k_ld_local;
            ldmatrix_x4(frag_a[reg_buf][im], a_smem_ptr(stage, r, c));
        }
        #pragma unroll
        for (int ip = 0; ip < N_PAIRS; ++ip) {
            const int r = k_row + bk_ld_local;
            const int c = (warp_n * WN + ip * 16) / 8 + bn_ld_local;
            ldmatrix_x4_trans(frag_b[reg_buf][ip], b_smem_ptr(stage, r, c));
        }
    };

    // Wait for stage 0 and preload first k16 fragments
    if (num_tiles > 0) {
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        load_k_frags(0, 0, 0);
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int read_stage = t % STAGES;
        const int prefetch_t = t + (STAGES - 1);
        if (prefetch_t < num_tiles) {
            issue_stage(prefetch_t % STAGES, prefetch_t);
        } else {
            cp_async_commit();
        }

        // Load k=1 fragments while k=0 is in registers, then compute k=0 MMAs
        load_k_frags(read_stage, 1, 1);

        #pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            #pragma unroll
            for (int ip = 0; ip < N_PAIRS; ++ip) {
                const uint32_t b0[2] = {frag_b[0][ip][0], frag_b[0][ip][1]};
                const uint32_t b1[2] = {frag_b[0][ip][2], frag_b[0][ip][3]};
                mma_m16n8k16<T>(acc[im][ip * 2 + 0], frag_a[0][im], b0, acc[im][ip * 2 + 0]);
                mma_m16n8k16<T>(acc[im][ip * 2 + 1], frag_a[0][im], b1, acc[im][ip * 2 + 1]);
            }
        }

        // Before k=1 MMAs, synchronize on next stage and preload next tile's k=0 fragments
        const int next_t = t + 1;
        cp_async_wait<STAGES - 2>();
        __syncthreads();
        if (next_t < num_tiles) {
            load_k_frags(next_t % STAGES, 0, 0);
        }

        #pragma unroll
        for (int im = 0; im < M_TILES; ++im) {
            #pragma unroll
            for (int ip = 0; ip < N_PAIRS; ++ip) {
                const uint32_t b0[2] = {frag_b[1][ip][0], frag_b[1][ip][1]};
                const uint32_t b1[2] = {frag_b[1][ip][2], frag_b[1][ip][3]};
                mma_m16n8k16<T>(acc[im][ip * 2 + 0], frag_a[1][im], b0, acc[im][ip * 2 + 0]);
                mma_m16n8k16<T>(acc[im][ip * 2 + 1], frag_a[1][im], b1, acc[im][ip * 2 + 1]);
            }
        }
    }

    cp_async_wait<0>();

    // Vectorized half2 / bf162 epilogue store
    #pragma unroll
    for (int im = 0; im < M_TILES; ++im) {
        const int r0 = block_row + warp_m * WM + im * 16 + group_id_out;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int in = 0; in < N_TILES; ++in) {
            const int c = block_col + warp_n * WN + in * 8 + tid_in_group * 2;
            if (c + 1 < N) {
                if (r0 < M) {
                    *reinterpret_cast<uint32_t*>(C + static_cast<size_t>(r0) * N + c) =
                        pack2<T>(acc[im][in][0], acc[im][in][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<uint32_t*>(C + static_cast<size_t>(r1) * N + c) =
                        pack2<T>(acc[im][in][2], acc[im][in][3]);
                }
            } else if (c < N) {
                if (r0 < M) C[static_cast<size_t>(r0) * N + c] = scalar_from_float<T>(acc[im][in][0]);
                if (r1 < M) C[static_cast<size_t>(r1) * N + c] = scalar_from_float<T>(acc[im][in][2]);
            }
        }
    }
}

template <typename T, int BM, int BN, int BK, int WARPS_M, int WARPS_N, int STAGES>
void launch_v5_impl(const T* A, const T* B, T* C, int M, int N, int K, cudaStream_t stream) {
    constexpr int smem_bytes = STAGES * (BM * BK + BK * BN) * static_cast<int>(sizeof(T));
    if (smem_bytes > 48 * 1024) {
        static std::array<std::atomic<bool>, 16> attr_set{};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return;
        if (dev >= 0 && dev < static_cast<int>(attr_set.size())) {
            if (!attr_set[dev].load(std::memory_order_acquire)) {
                if (cudaFuncSetAttribute(
                        hgemm_v5_mma_sync_kernel<T, BM, BN, BK, WARPS_M, WARPS_N, STAGES>,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        smem_bytes) != cudaSuccess) {
                    return;
                }
                attr_set[dev].store(true, std::memory_order_release);
            }
        } else {
            if (cudaFuncSetAttribute(
                    hgemm_v5_mma_sync_kernel<T, BM, BN, BK, WARPS_M, WARPS_N, STAGES>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    smem_bytes) != cudaSuccess) {
                return;
            }
        }
    }
    const int64_t grid_m = static_cast<int64_t>(ceil_div(M, BM));
    const int64_t grid_n = static_cast<int64_t>(ceil_div(N, BN));
    const int64_t grid_total = grid_m * grid_n;
    if (grid_total > static_cast<int64_t>(0xFFFFFFFFu)) return;
    dim3 grid(static_cast<unsigned int>(grid_total));
    dim3 block(WARPS_M * WARPS_N * 32);
    hgemm_v5_mma_sync_kernel<T, BM, BN, BK, WARPS_M, WARPS_N, STAGES>
        <<<grid, block, smem_bytes, stream>>>(A, B, C, M, N, K);
}

}  // namespace

void launch_hgemm_v5_mma_sync_fp16_cfg(const __half* A, const __half* B, __half* C,
                                       int M, int N, int K, int cfg, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 8 != 0) || (N % 8 != 0) ||
        (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B) | reinterpret_cast<uintptr_t>(C)) & 0xF) != 0)) {
        launch_hgemm_v1_smem_tile(A, B, C, M, N, K, stream);
        return;
    }

    int chosen = cfg;
    if (chosen == 0) {
        chosen = 1;  // 128x128x32_s3 won tile sweep on RTX 5070 Ti (70 SMs).
    }
    if (chosen == 2) {
        launch_v5_impl<__half, 128, 256, 32, 2, 4, 3>(A, B, C, M, N, K, stream);
    } else if (chosen == 3) {
        launch_v5_impl<__half, 128, 128, 32, 2, 4, 4>(A, B, C, M, N, K, stream);
    } else {
        launch_v5_impl<__half, 128, 128, 32, 2, 4, 3>(A, B, C, M, N, K, stream);
    }
}

void launch_hgemm_v5_mma_sync_fp16(const __half* A, const __half* B, __half* C,
                                   int M, int N, int K, cudaStream_t stream) {
    launch_hgemm_v5_mma_sync_fp16_cfg(A, B, C, M, N, K, 0, stream);
}

void launch_hgemm_v5_mma_sync_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                                   int M, int N, int K, cudaStream_t stream) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if ((K % 8 != 0) || (N % 8 != 0) ||
        (((reinterpret_cast<uintptr_t>(A) | reinterpret_cast<uintptr_t>(B) | reinterpret_cast<uintptr_t>(C)) & 0xF) != 0)) {
        launch_hgemm_v1_smem_tile_bf16(A, B, C, M, N, K, stream);
        return;
    }
    launch_v5_impl<__nv_bfloat16, 128, 128, 32, 2, 4, 3>(A, B, C, M, N, K, stream);
}

}  // namespace mco
