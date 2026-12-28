#!/usr/bin/env bash
set -euo pipefail
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

BIN="./build/bench_w4a16"
OUT="benchmarks/results/ncu_phase2_summary.txt"
mkdir -p benchmarks/results
: > "$OUT"

METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_wait_per_warp_active.pct,\
gpu__time_duration.sum"

for spec in "1 18944 3584 qwen7b_mlp_m1" "1 3584 3584 qwen7b_qo_m1" "1 512 3584 qwen7b_kv_m1"; do
  read -r M N K TAG <<< "$spec"
  echo "=== Profiling w4a16_gemv $TAG (${M}x${N}x${K}) ===" | tee -a "$OUT"
  ncu --metrics "$METRICS" --csv --kernel-name "regex:w4a16_gemv" --launch-skip 1 --launch-count 1 \
    "$BIN" --single --m "$M" --n "$N" --k "$K" --warmup 1 --iters 2 --no-flush 2>&1 | tee -a "$OUT"
done
echo "Saved to $OUT"
