# mini-cuda-ops

CUDA C++ & Triton LLM core kernel and quantization acceleration library targeting **NVIDIA GeForce RTX 5070 Ti (16 GB GDDR7, Blackwell `sm_120`, ~896 GB/s theoretical bandwidth)** under WSL2 Ubuntu 24.04.

Built as Project 2 alongside `mini-infer` (pure C++20 CPU LLM inference engine) to provide GPU-side kernel optimization, hardware-level Nsight Compute (`ncu`) Roofline profiling, and real Qwen2.5 end-to-end CUDA Graph evaluation.

## Roadmap

- **Phase 0**: WSL2 Ubuntu 24.04 + CUDA 12.8 + PyTorch `cu128` + Triton + `ncu` baseline, repo scaffold, STREAM bandwidth benchmark, smoke CUDA/Triton/CUDAGraph gates.
- **Phase 1**: FP16/BF16 Tensor Core HGEMM 6-step ladder (`v0_naive` -> `v5_mma_sync`), cuBLAS parity & `ncu` Roofline attribution.
- **Phase 2**: ✅ W4A16 group-wise quantized GEMV (`630.28 GB/s`, `79.5%` measured ceiling, `82.8%` `ncu` DRAM, `3.34×` vs FP16, outlier-safe `0x5000` shift, range-preserving `Q4_0` scale) + Fused RMSNorm/RoPE/SwiGLU (CUDA + Triton) + PyTorch Custom Op + CUDA Graph (`303–319 tok/s` on `Qwen2.5-1.5B-Instruct`, PPL `+9.14%`).
- **Phase 3**: ✅ FlashAttention-2 (CUDA PTX `mma.sync` 2-stage `cp.async` **`57.2–85.3 TFLOPS`**, up to **`111.2%`** PyTorch SDPA at `seq=8192` / Triton **`52.2–80.0 TFLOPS`**, `O(N)` VRAM `28.0 MiB` at `seq=4096`) + GQA Paged Split-KV FlashDecoding (**`11.18×`** vs `SDPA+repeat` at `B=8, ctx=8192`, **`480.0 GB/s`**, FP32 outlier-safe dots, `splits==1` fast path) + Full-Stack `Qwen2.5-1.5B-Instruct` (**`452.02 tok/s`**, **`5.46×`** vs Eager FP16, **`13.27×`** vs `mini-infer` CPU, PPL **`+8.93%`**) & `Qwen2.5-7B-Instruct` W4A16 (**`146.39 tok/s`** FP16 head `5.52 GiB` gen / **`174.52 tok/s`** W4A16 head **`4.73 GiB`** gen, **`~588 GB/s`** E2E BW, `64/64` greedy match).
- **Phase 4 (Optional)**: Blackwell `sm_120` native FP8 (`e4m3`) comparison & small-batch W4A16 Tensor Core GEMM.

## Quick Commands

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
source ~/venvs/mco/bin/activate

# Build standalone C++/CUDA targets
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build

# Measure effective GDDR7 bandwidth baseline
./build/bench_memcpy_bw --output benchmarks/results/memcpy_bw.json

# Build PyTorch CUDA Extension (editable)
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16 pip install --no-build-isolation -e .

# Verify Phase 0 gates
python3 scripts/verify_env.py
pytest -v tests/test_phase0_smoke.py
bash scripts/profile_ncu.sh
```

## Reproducibility Note

Benchmarks flush L2 cache outside CUDA Events and compare against same-run baselines (`cuBLAS` / `read_only_float4`). Under dynamic GPU boost clocks (especially on WSL2), expect minor `±1–3%` cross-run variance unless clocks are locked on the host (`nvidia-smi -lgc`).
