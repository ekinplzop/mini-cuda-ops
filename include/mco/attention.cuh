#pragma once

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace mco {

// Simplified FlashAttention-2 (Tensor Core mma.sync.m16n8k16 + Online Softmax).
// Layout: Q/O [B, H_q, S_q, D], K/V [B, H_kv, S_k, D] (FP16, contiguous).
// Supports GQA (H_q % H_kv == 0), causal mask early-skip, D in {64, 128}.
void launch_flash_attn_v2(const __half* q,
                          const __half* k,
                          const __half* v,
                          __half* o,
                          int B, int H_q, int H_kv,
                          int S_q, int S_k, int D,
                          float sm_scale,
                          bool is_causal,
                          cudaStream_t stream);

// Writes k_new, v_new [B, H_kv, D] into paged block pool k_cache, v_cache
// [num_blocks, H_kv, block_size, D] at logical token index pos_gpu[b] mapped
// via block_table [B, max_blocks_per_seq]. CUDA-Graph safe with full bounds guards.
void launch_paged_kv_cache_update(const __half* k_new,
                                  const __half* v_new,
                                  __half* k_cache,
                                  __half* v_cache,
                                  const int32_t* block_table,
                                  const int32_t* pos_gpu,
                                  int B, int H_kv,
                                  int num_blocks, int max_blocks_per_seq,
                                  int block_size, int D,
                                  cudaStream_t stream);

// GQA-grouped Split-KV Paged Decode Attention (FlashDecoding).
// Layout: q/out [B, H_q, D], k_cache/v_cache [num_blocks, H_kv, block_size, D],
// block_table [B, max_blocks_per_seq], context_lens [B],
// partial_out [B, H_q, num_splits, D] (FP32), partial_lse [B, H_q, num_splits] (FP32).
// If num_splits <= 0, the caller should pick an auto split count (see helper below).
int choose_paged_decode_splits(int B, int H_kv, int max_ctx_len);

void launch_paged_decode_attn(const __half* q,
                              const __half* k_cache,
                              const __half* v_cache,
                              const int32_t* block_table,
                              const int32_t* context_lens,
                              __half* out,
                              float* partial_out,
                              float* partial_lse,
                              int B, int H_q, int H_kv,
                              int num_blocks, int max_blocks_per_seq,
                              int block_size, int D,
                              int num_splits,
                              float sm_scale,
                              cudaStream_t stream);

}  // namespace mco
