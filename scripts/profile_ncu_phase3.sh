#!/usr/bin/env bash
set -euo pipefail
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
source /home/admins/venvs/mco/bin/activate
cd /home/admins/workspace/mini-cuda-ops

METRICS="gpu__time_duration.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,l1tex__t_sector_hit_rate.pct,lts__t_sector_hit_rate.pct"

{
  echo "=== Nsight Compute: Phase 3 FlashAttention-2 (seq=4096, H_q=28, H_kv=4, D=128, causal) ==="
  ncu --target-processes all \
      --kernel-name-base demangled \
      --kernel-name regex:"flash_attn_v2_kernel" \
      --launch-count 1 \
      --metrics "$METRICS" \
      python3 -c "
import torch, mini_cuda_ops
q = torch.randn(1, 28, 4096, 128, device='cuda', dtype=torch.float16)
k = torch.randn(1, 4, 4096, 128, device='cuda', dtype=torch.float16)
v = torch.randn(1, 4, 4096, 128, device='cuda', dtype=torch.float16)
mini_cuda_ops.flash_attn_v2(q, k, v, is_causal=True)
torch.cuda.synchronize()
"

  echo ""
  echo "=== Nsight Compute: Phase 3 Paged Split-KV Decode (B=1, ctx=4096, H_q=28, H_kv=4, D=128) ==="
  ncu --target-processes all \
      --kernel-name-base demangled \
      --kernel-name regex:"paged_decode_splitkv_kernel" \
      --launch-count 1 \
      --metrics "$METRICS" \
      python3 -c "
import torch, mini_cuda_ops
b, hq, hk, d, ctx, bs = 1, 28, 4, 128, 4096, 16
nb = ctx // bs
q = torch.randn(b, hq, d, device='cuda', dtype=torch.float16)
kp = torch.randn(nb, hk, bs, d, device='cuda', dtype=torch.float16)
vp = torch.randn(nb, hk, bs, d, device='cuda', dtype=torch.float16)
bt = torch.randperm(nb, device='cuda', dtype=torch.int32).view(b, nb).contiguous()
cl = torch.tensor([ctx], device='cuda', dtype=torch.int32)
mini_cuda_ops.paged_decode_attn(q, kp, vp, bt, cl)
torch.cuda.synchronize()
"
} 2>&1 | tee benchmarks/results/ncu_phase3_summary.txt
