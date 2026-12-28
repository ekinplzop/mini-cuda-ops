#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace mco {

enum class HgemmVersion : int {
    V0_Naive = 0,
    V1_SmemTile = 1,
    V2_Vec4RegTile = 2,
    V3_Swizzle = 3,
    V4_CpAsync = 4,
    V5_MmaSync = 5,
};

inline const char* hgemm_version_name(HgemmVersion v) {
    switch (v) {
        case HgemmVersion::V0_Naive: return "v0_naive";
        case HgemmVersion::V1_SmemTile: return "v1_smem_tile";
        case HgemmVersion::V2_Vec4RegTile: return "v2_vec4_reg_tile";
        case HgemmVersion::V3_Swizzle: return "v3_swizzle";
        case HgemmVersion::V4_CpAsync: return "v4_cp_async";
        case HgemmVersion::V5_MmaSync: return "v5_mma_sync";
    }
    return "unknown";
}

// All kernels compute row-major C[M, N] = A[M, K] @ B[K, N] with FP32 accumulation.
void launch_hgemm_v0_naive(const __half* A, const __half* B, __half* C,
                           int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v1_smem_tile(const __half* A, const __half* B, __half* C,
                               int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v1_smem_tile_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                                    int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v2_vec4_reg_tile(const __half* A, const __half* B, __half* C,
                                   int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v3_swizzle(const __half* A, const __half* B, __half* C,
                             int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v4_cp_async(const __half* A, const __half* B, __half* C,
                              int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v5_mma_sync_fp16(const __half* A, const __half* B, __half* C,
                                   int M, int N, int K, cudaStream_t stream);
void launch_hgemm_v5_mma_sync_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                                   int M, int N, int K, cudaStream_t stream);

// Tile config selector for v5 FP16 tuning (0=auto, 1=128x128x32 s3, 2=128x256x32 s3, 3=128x128x32 s4).
void launch_hgemm_v5_mma_sync_fp16_cfg(const __half* A, const __half* B, __half* C,
                                       int M, int N, int K, int cfg, cudaStream_t stream);

void launch_hgemm_fp16(const __half* A, const __half* B, __half* C,
                       int M, int N, int K, HgemmVersion version, cudaStream_t stream);
void launch_hgemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                       int M, int N, int K, cudaStream_t stream);

}  // namespace mco
