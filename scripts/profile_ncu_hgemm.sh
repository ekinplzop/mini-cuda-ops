#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

BIN="./build/bench_hgemm"
OUT_FILE="benchmarks/results/ncu_hgemm_summary.txt"
mkdir -p benchmarks/results
: > "$OUT_FILE"

METRICS="sm__throughput.avg.pct_of_peak_sustained_elapsed,\
gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,\
smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct,\
smsp__warp_issue_stalled_barrier_per_warp_active.pct,\
smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct,\
smsp__warp_issue_stalled_wait_per_warp_active.pct,\
gpu__time_duration.sum"

for v in v0 v1 v2 v3 v4 v5 cublas; do
  echo "=== Profiling $v (4096x4096x4096 FP16) ===" | tee -a "$OUT_FILE"
  ncu --metrics "$METRICS" --csv --launch-skip 1 --launch-count 1 \
    "$BIN" --single-version "$v" --m 4096 --n 4096 --k 4096 --warmup 1 --iters 1 --no-flush \
    2>&1 | tee -a "$OUT_FILE"
done
echo "Saved to $OUT_FILE"
