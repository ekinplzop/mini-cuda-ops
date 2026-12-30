# mini-cuda-ops

[![CUDA Build Check (sm_120)](https://github.com/ekinplzop/mini-cuda-ops/actions/workflows/ci.yml/badge.svg)](https://github.com/ekinplzop/mini-cuda-ops/actions/workflows/ci.yml)

CUDA C++ & Triton LLM core operator and quantized inference acceleration library targeting **NVIDIA GeForce RTX 5070 Ti (16 GB GDDR7, Blackwell `sm_120`, 70 SMs, ~896.06 GB/s theoretical BW)** under WSL2 Ubuntu 24.04.

Built as **Project 2** alongside [`mini-infer`](https://github.com/ekinplzop/mini-infer) (pure C++20 CPU LLM inference engine) to deliver a complete **CPU System + GPU Kernel** portfolio: hand-written PTX Tensor Core kernels, Triton dual implementations, hardware-level Nsight Compute (`ncu`) Roofline profiling, PyTorch `torch.library` Custom Op integration (`FakeTensor` + `opcheck`), and real **Qwen2.5-1.5B / 7B-Instruct** CUDA Graph end-to-end benchmarks.

> All numbers below are verified directly against committed raw JSONs in [`benchmarks/results/`](benchmarks/results/) and `ncu` hardware traces. Full tables and per-step Roofline analyses live in [`docs/roofline_report.md`](docs/roofline_report.md).

---

## Status: Phases 0–3 Sealed

- **GitHub Actions CI**: headless CUDA 12.8 / `sm_120` compilation check green.
- **Local RTX 5070 Ti Verification**: **`148 / 148 pytest`** & `torch.library.opcheck` & `torch.compile(fullgraph=True)` passed.

| Phase / Module | Highlights | Key Verified Metric (RTX 5070 Ti `sm_120`) |
| :--- | :--- | :--- |
| **Phase 0** Baseline | WSL2 + CUDA 12.8 + PyTorch `2.11+cu128` + Triton `3.6` + `ncu` | Cold-L2 `read_only_float4`: **`792.42 GB/s`** (`88.4%` peak) |
| **Phase 1** HGEMM (`v0 → v5`) | 6-step ladder: `cp.async`, XOR swizzle, `ldmatrix.x4`, PTX `mma.sync.m16n8k16`, L2 CTA swizzle | FP16 `4096³`: **`91.91 TFLOPS`** (`92.5%` cuBLAS) · BF16: **`92.41 TFLOPS`** (`97.9%` cuBLAS) · `qwen7b_mlp`: **`93.63 TFLOPS`** (`94.6%`) |
| **Phase 2** W4A16 GEMV | Interleaved INT4 (`g=128`), outlier-safe `0x4800/0x4808` (`/128`) Magic-Bias `__hfma2`, range-preserving `Q4_0` scale | `qwen7b_mlp_m1`: **`612.31 GB/s`** (`77.3%` meas. ceiling, **`3.24×`** vs FP16; prev `/32` `ncu` DRAM `82.8%`) · `1.5b_mlp`: **`3.50×`** |
| **Phase 2** Fused Ops | CUDA C++ & Triton dual impls (`RMSNorm`, `Add+RMSNorm`, out-of-place `RoPE`, `KV Update`, `SwiGLU`) | `fused_rope` `B1`: **`4.42 µs`** (**`21.74×`** vs Eager) · `fused_swiglu` `S1024`: **`6.23×`** (`751.2 GB/s`) |
| **Phase 3** FlashAttention-2 | Hand-written PTX `mma.sync` + `kDPad=+8` bank-conflict-free + **0-extra-SMEM* 2-stage `cp.async` overlap** + Triton FA2 | `seq=4096`: **`81.1 TFLOPS`** (**`101.9%`** SDPA, **`28.0 MiB`** vs Eager `4536.1 MiB`) · `seq=8192`: **`85.3 TFLOPS`** (**`111.2%`** SDPA) |
| **Phase 3** Paged Split-KV | Non-contiguous block pool (`block_size=16`), compile-time `G_STATIC`, FP32 pre-scaled Q dots, `splits==1` fast path | `B=8, ctx=8192`: **`480.0 GB/s` logical KV BW*** (**`11.18×`** vs `SDPA+repeat`) · `B=1, ctx=4096`: **`31.04 µs`** (`0.87×` `SDPA gqa`) |
| **E2E** `Qwen2.5-1.5B` | Full-stack W4A16 + FA2 + Paged Split-KV + CUDA Graph + GPU-side `argmax` | **`452.02 tok/s`** (**`5.46×`** vs Eager FP16, **`13.27×`** vs `mini-infer` CPU, PPL **`+8.93%`** vs `mini-infer` `+8.88%`) |
| **E2E** `Qwen2.5-7B` | Streaming W4A16 on 16 GB VRAM + `last_token_only` prefill `lm_head` | FP16 head: **`146.39 tok/s`** (`5.52 GiB` gen) · W4A16 head: **`174.52 tok/s`** (**`4.73 GiB`** gen, **`~588 GB/s`** est. E2E weight BW*, `64/64` greedy match) |

---

## Key `ncu`-Driven Engineering Highlights

1. **Outlier-Safe Zero-Overhead W4A16 Dequant (`csrc/quant/w4a16_gemv.cu`)**:
   - Initial FP32 unpack hit compute ceiling (`SM 74.53% > DRAM 72.80%`). Switching to interleaved INT4 + Magic-Bias `__hfma2` dropped registers (`46 → 38`), lifted occupancy (`75.34% → 88.74%`), and shifted the bottleneck cleanly to DRAM (`82.80%`).
   - Shifted magic bias from `0x6400/0x6408` to **`0x4800/0x4808`** (`unpack_word_gemv_div128`, exact `(q - 8) / 128.0f`) with FP32 `scale * 128.0f` compensation—keeping even a full 16-term same-sign `FP16_MAX = 65504` microblock (`16 × 8/128 × 65504 = 65504`) strictly finite in `__half2` with **zero extra instructions or registers**.
2. **Range-Preserving `Q4_0` Scale Parity with `mini-infer` (`csrc/quant/w4a16_pack.cu`)**:
   - Replaced symmetric `max(|w|)/7` (which wastes `q=0 (-8)`) with asymmetric `max(w_max / 7, -w_min / 8)` and FP16-safe floor `1e-7f`, dropping `Qwen2.5-1.5B` bilingual PPL delta from `+20.35%` to **`+8.93%`–`+9.14%`** (matching Project 1 `mini-infer` CPU `Q4_0` at `+8.88%`).
3. **Zero-Extra-SMEM\* 2-Stage `cp.async` FlashAttention-2 (`csrc/attention/flash_attn_v2.cu`)**:
   - Uses `kBr=64, kBc=32, kWarps=4` and `+8` half SMEM padding (`34 KiB`) for conflict-free `ldmatrix.x4{.trans}`.
   - Overlaps `V_j` async fetch with `Q @ K_j^T + Online Softmax`, and `K_{j+1}` async fetch with `P_j @ V_j` with strict `cp_async_wait_group<0>() + __syncthreads()` barriers—lifting Tensor Core pipe activity from `27.78% → 37.23% → 42.94%` and **beating PyTorch C++ SDPA at `seq = 1024..8192` (`102.0%–111.2%`)**.
4. **4-Step Paged Split-KV FlashDecoding Ladder (`csrc/attention/paged_decode_attn.cu`)**:
   - `ncu` exposed local-memory spilling from runtime `g_cnt` indexing (`50.88 µs`, `18.93%` DRAM). Moving to compile-time `G_STATIC` templates, `8 warps/CTA`, pre-scaled FP32 Q dot products (immune to QK-bias outliers), `8B/4B` alignment checks, and a `splits == 1` direct-write fast path cut kernel duration to **`24.42 µs`** (`40.23%` DRAM, `0` spill) and reached **`480.0 GB/s` logical KV effective bandwidth** (lower-bound K/V + Q/O byte model, excluding split workspace/page-table/reduction traffic) at `B=8, ctx=8192`.
5. **Production-Grade PyTorch Integration**:
   - `TORCH_LIBRARY` + `@torch.library.register_fake` + `torch.library.opcheck` contracts across all custom ops, 64-bit `size_t` indexing, per-device `std::atomic<bool>` SMEM attribute setup, GPU-side `argmax` buffer (zero per-token D2H syncs), and `last_token_only` generation prefill (`7B` W4A16 `lm_head` gen-only peak VRAM `6.56 → 4.73 GiB`).

---

## Repository Structure

```text
mini-cuda-ops/
├── include/mco/                 # Public CUDA headers (hgemm, quant, fused, attention, bench_timer)
├── csrc/
│   ├── hgemm/                   # 6-step FP16/BF16 Tensor Core HGEMM ladder (v0_naive -> v5_mma_sync)
│   ├── quant/                   # W4A16 group-wise pack/dequant + __hfma2 GEMV
│   ├── fused/                   # RMSNorm, Add+RMSNorm, out-of-place RoPE, KV update, SwiGLU
│   ├── attention/               # PTX FlashAttention-2 + GQA Paged Split-KV FlashDecoding
│   └── bindings/torch_ops.cpp   # PyTorch TORCH_LIBRARY CUDA bindings + bounds/alignment guards
├── python/mini_cuda_ops/
│   ├── __init__.py              # FakeTensor registrations & Python wrappers
│   ├── quantize.py              # W4A16Linear (decode GEMV + prefill dequant/HGEMM v5)
│   ├── triton_ops/              # Triton RMSNorm, RoPE, SwiGLU, Graph-safe FlashAttention-2
│   └── models/qwen2_runner.py   # Streaming Qwen2.5 runner (Eager / W4A16 / CUDA Graph / Paged)
├── benchmarks/                  # Cold-L2 benchmarks + committed JSON & ncu summaries in results/
├── tests/                       # 148 pytest cases covering Phases 0–3, opcheck, outliers, CUDAGraph
├── scripts/                     # WSL2 env setup, verify_env.py, ncu profiling scripts
└── docs/roofline_report.md      # Full hardware tables, ncu traces, and methodology
```

---

## Quick Start & Reproducibility

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
source ~/venvs/mco/bin/activate

# 1. Build standalone C++/CUDA benchmarks
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Build editable PyTorch CUDA Extension
TORCH_CUDA_ARCH_LIST="12.0" MAX_JOBS=16 pip install --no-build-isolation --no-deps -e .

# 3. Verify all 148 unit, parity, outlier, opcheck, and CUDAGraph tests
pytest -v

# 4. Run benchmarks & Nsight Compute profiles
./build/bench_memcpy_bw --output benchmarks/results/memcpy_bw.json
./build/bench_hgemm --output benchmarks/results/hgemm.json
./build/bench_w4a16 --output benchmarks/results/w4a16_gemv.json
python3 benchmarks/bench_fused.py --output benchmarks/results/fused_ops.json
python3 benchmarks/bench_attention.py --output benchmarks/results/attention_phase3.json
bash scripts/profile_ncu_phase3.sh

# 5. End-to-end Qwen2.5 benchmarks (1.5B & 7B W4A16)
python3 benchmarks/bench_e2e_qwen.py --model Qwen/Qwen2.5-1.5B-Instruct --model-dir ~/models/Qwen2.5-1.5B-Instruct
python3 benchmarks/bench_e2e_qwen.py --model Qwen/Qwen2.5-7B-Instruct --model-dir ~/models/Qwen2.5-7B-Instruct --skip-fp16 --quantize-lm-head
```

> **Metric Definitions**: *`0-extra-SMEM`* means no additional double-buffering staging tiles beyond the `34 KiB` Q/K/V shared memory. *`480.0 GB/s` logical KV effective bandwidth* is a lower-bound byte model for K/V + Q/O traffic (excluding split workspace, page-table, and reduction reads/writes); `ncu` hardware DRAM throughput is reported separately as `40.23%` on `B=1, ctx=4096`. *`~588 GB/s` est. E2E weight BW* is estimated as `174.52 tok/s × ~3.37 GB/token` of packed 7B weights.
>
> **Reproducibility Note**: All standalone benchmarks flush a `96 MiB` L2 buffer outside CUDA Events, poison outputs with `0xFF` (`NaN`) before launch, assert `std::isfinite`, and compare against same-run baselines (`cuBLAS` / `SDPA` / `read_only_float4`). Expect minor `±1–3%` cross-run variance under dynamic GPU boost clocks unless clocks are locked (`nvidia-smi -lgc`). GitHub Actions CI (`ci.yml`) enforces headless `nvcc 12.8` `-DCMAKE_CUDA_ARCHITECTURES=120` compilation checks on every push/PR (hosted runners lack GPUs), while the full `146`-case `pytest` & `torch.library.opcheck` suite runs locally on RTX 5070 Ti.
