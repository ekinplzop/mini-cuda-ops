#!/usr/bin/env bash
set -euo pipefail

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"

BIN="${1:-./build/bench_memcpy_bw}"
if [[ ! -x "$BIN" ]]; then
  echo "ERROR: Benchmark binary not found: $BIN" >&2
  exit 1
fi

set +e
OUT=$(ncu --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --kernel-name "regex:copy_float4|read_only_float4" \
  "$BIN" --iters 3 --warmup 1 2>&1)
RC=$?
set -e

echo "$OUT"

if echo "$OUT" | grep -q "ERR_NVGPUCTRPERM"; then
  cat <<'HINT'

[ACTION REQUIRED] Windows host GPU performance counters are locked.
In Windows 10:
  1. Open NVIDIA Control Panel -> Desktop -> check "Enable Developer Settings".
  2. Go to Developer -> Manage GPU Performance Counters.
  3. Select "Allow access to the GPU performance counters to all users" -> Apply.
  4. Run `wsl --shutdown` in PowerShell, then re-run `bash scripts/profile_ncu.sh`.
HINT
  exit 2
fi

exit "$RC"
