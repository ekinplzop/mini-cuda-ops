#include "mco/hgemm.cuh"

namespace mco {

void launch_hgemm_fp16(const __half* A, const __half* B, __half* C,
                       int M, int N, int K, HgemmVersion version, cudaStream_t stream) {
    switch (version) {
        case HgemmVersion::V0_Naive:
            launch_hgemm_v0_naive(A, B, C, M, N, K, stream);
            break;
        case HgemmVersion::V1_SmemTile:
            launch_hgemm_v1_smem_tile(A, B, C, M, N, K, stream);
            break;
        case HgemmVersion::V2_Vec4RegTile:
            launch_hgemm_v2_vec4_reg_tile(A, B, C, M, N, K, stream);
            break;
        case HgemmVersion::V3_Swizzle:
            launch_hgemm_v3_swizzle(A, B, C, M, N, K, stream);
            break;
        case HgemmVersion::V4_CpAsync:
            launch_hgemm_v4_cp_async(A, B, C, M, N, K, stream);
            break;
        case HgemmVersion::V5_MmaSync:
        default:
            launch_hgemm_v5_mma_sync_fp16(A, B, C, M, N, K, stream);
            break;
    }
}

void launch_hgemm_bf16(const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                       int M, int N, int K, cudaStream_t stream) {
    launch_hgemm_v5_mma_sync_bf16(A, B, C, M, N, K, stream);
}

}  // namespace mco
