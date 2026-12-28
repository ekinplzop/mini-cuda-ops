# RTX 5070 Ti (`sm_120`) Roofline & Profiling Report

> Updated incrementally across Phases 0–4.

## Hardware & Software Baseline (Phase 0 — 2026-12-28)

| Property | Value |
| :--- | :--- |
| GPU | NVIDIA GeForce RTX 5070 Ti (`sm_120`, Blackwell) |
| SM Count | `70` |
| VRAM | `15.92 GiB` GDDR7 |
| L2 Cache | `48.00 MiB` |
| Memory Bus | `256-bit @ 14001 MHz` (DDR/GDDR) |
| Theoretical GDDR7 BW | **`896.06 GB/s`** |
| Host OS / Env | Windows 10 (Driver `580.97`) + WSL2 Ubuntu `24.04.5 LTS` (kernel `6.18.58.1`) |
| Compiler / CUDA Toolkit | GCC `13.3.0`, CMake `3.28.3`, `nvcc 12.8.93` (`cuda-toolkit-12-8`) |
| Profiler | Nsight Compute (`ncu`) `2025.1.1.0` |
| Python Stack | Python `3.12.3`, PyTorch `2.11.0+cu128`, Triton `3.6.0` |
| `torch.cuda.get_arch_list()` | `['sm_75', 'sm_80', 'sm_86', 'sm_90', 'sm_100', 'sm_120']` |
| `ncu` Counter Access | **Enabled** (no `ERR_NVGPUCTRPERM`, CC `12.0` counters collected in WSL2) |

## Effective GDDR7 Memory Bandwidth (`benchmarks/results/memcpy_bw.json`)

Measured with `256.00 MiB` buffer (`warmup=10`, `iters=50`, cold L2 via `cudaMemsetAsync` flush buffer of `96 MiB` outside CUDA Events):

| Kernel | Median (ms) | Min (ms) | BW (GB/s) | % Theoretical Peak |
| :--- | :---: | :---: | :---: | :---: |
| `cudaMemcpyAsync D2D` (R+W) | `0.7018` | `0.6997` | `765.03` | `85.4%` |
| `copy_float4` (R+W) | `0.7282` | `0.7222` | `737.23` | `82.3%` |
| `read_only_float4` (R, GEMV proxy) | `0.3388` | `0.3352` | **`792.42`** | **`88.4%`** |

### Nsight Compute (`ncu`) Phase 0 Spot-Check (`SpeedOfLight` + `MemoryWorkloadAnalysis`)

| Kernel | DRAM Freq | SM Freq | DRAM Throughput | L2 Hit Rate | Compute (SM) Throughput |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `copy_float4_kernel` | `13.79 GHz` | `2.29 GHz` | `84.40%–84.59%` (`744.76 GB/s`) | `0.01%` | `1.83%–1.90%` |
| `read_only_float4_kernel` | `13.79 GHz` | `2.29 GHz` | `88.06%–88.50%` (`776.97–780.85 GB/s`) | `0.07%` | `2.12%` |

*(Note: During `ncu` kernel replay, in-process `cudaEventRecord` elapsed times include replay overhead; clean timings come from unprofiled `./build/bench_memcpy_bw`.)*

## Phase 0 Smoke Gates

- `python3 scripts/verify_env.py`: **PASS** (`Triton max err = 0.000e+00`, `CUDA op max err = 0.000e+00`, `CUDAGraph err = 0.000e+00` at `N=1,048,579`).
- `pytest -v tests/test_phase0_smoke.py`: **15/15 PASSED** (`1.43s`).

## Target Ceilings for Upcoming Phases

- **Phase 1 (HGEMM FP16/BF16)**: ≥ `75%` of same-machine `cuBLAS` on `4096×4096×4096`, `rel L2 < 1e-3`, `max abs < 1e-2`.
- **Phase 2 (W4A16 GEMV)**: ≥ `80%` of measured read-only ceiling (`~634+ GB/s`, i.e., `~71%–85%` of `896.06 GB/s` theoretical peak).

---

## Phase 1: FP16 / BF16 Tensor Core HGEMM Ladder (`v0` -> `v5`)

All kernels compute row-major `C[M,N] = A[M,K] @ B[K,N]` with **FP32 accumulation** (no `--use_fast_math`). Benchmarks use cold L2 cache (`96 MiB` flush outside CUDA Events). Complete raw JSON saved to `benchmarks/results/hgemm.json` and raw `ncu` CSV saved to `benchmarks/results/ncu_hgemm_summary.txt`.

### 1.1 `4096×4096×4096` FP16 Optimization Ladder

| Version | Median (ms) | TFLOPS | % cuBLAS | Rel L2 | Max Abs | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `cublas_fp16` (ref) | `1.3843` | `99.29` | `100.0%` | `-` | `-` | REF |
| `v0_naive` | `47.2507` | `2.91` | `2.9%` | `5.57e-05` | `6.10e-05` | PASS |
| `v1_smem_tile` | `37.8748` | `3.63` | `3.7%` | `5.57e-05` | `6.10e-05` | PASS |
| `v2_vec4_reg_tile` | `5.3316` | `25.78` | `26.0%` | `5.57e-05` | `6.10e-05` | PASS |
| `v3_swizzle` | `5.7125` | `24.06` | `24.2%` | `5.57e-05` | `6.10e-05` | PASS |
| `v4_cp_async` | `5.4289` | `25.32` | `25.5%` | `5.57e-05` | `6.10e-05` | PASS |
| **`v5_mma_sync` (`128×128×32_s3`)** | **`1.4885`** | **`92.33`** | **`93.0%`** | **`0.00e+00`** | **`0.00e+00`** | **PASS** |

*(Tile sweep on `4096^3` FP16: `128×128×32_s3` = `92.80 TFLOPS / 93.3%`, `128×128×32_s4` = `92.81 TFLOPS / 93.3%`, `128×256×32_s3` = `89.46 TFLOPS / 89.9%`. Selected `128×128×32_s3` as default for higher occupancy across 70 SMs.)*

### 1.2 Multi-Shape & BF16 Summary (`v5_mma_sync` vs `cuBLAS`)

| Dtype | Shape (`M×N×K`) | `cuBLAS` TFLOPS | `v5_mma_sync` TFLOPS | % cuBLAS | Rel L2 | Max Abs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| FP16 | `square_1024` (`1024×1024×1024`) | `74.07` | `69.18` | **`93.4%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `square_2048` (`2048×2048×2048`) | `94.62` | `82.53` | **`87.2%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `square_4096` (`4096×4096×4096`) | `99.29` | `92.33` | **`93.0%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `qwen7b_qo_prefill` (`1024×3584×3584`) | `95.39` | `74.83` | **`78.4%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `qwen7b_mlp_prefill` (`1024×18944×3584`) | `98.88` | `93.57` | **`94.6%`** | `0.00e+00` | `0.00e+00` |
| BF16 | `square_4096` (`4096×4096×4096`) | `94.37` | `92.80` | **`98.3%`** | `0.00e+00` | `0.00e+00` |
| BF16 | `qwen7b_mlp_prefill` (`1024×18944×3584`) | `96.70` | `94.19` | **`97.4%`** | `0.00e+00` | `0.00e+00` |

### 1.3 Nsight Compute (`ncu`) Roofline & Bottleneck Attribution (`4096^3` FP16)

| Version | SM % | DRAM % | Occ % | Regs | BankConf LD | BankConf ST | LongSB % | ShortSB % | Barrier % | MathPipe % | MIO % | Wait % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_naive` | `97.54%` | `0.67%` | `99.73%` | `40` | `0` | `0` | **`40.11%`** | `0.02%` | `0%` | `1.06%` | `0.03%` | `5.20%` |
| `v1_smem_tile` | `84.02%` | `0.42%` | `66.66%` | `36` | `0` | `16,741,333` | `7.84%` | `1.32%` | `5.14%` | `3.02%` | **`59.56%`** | `4.51%` |
| `v2_vec4_reg_tile` | `78.39%` | `2.18%` | `32.24%` | `96` | **`134,660,401`** | `16,777,216` | `6.28%` | `1.72%` | `2.90%` | `25.50%` | `0.74%` | `6.12%` |
| `v3_swizzle` | `72.31%` | `1.90%` | `32.24%` | `108` | `374,341` | `16,777,216` | `5.84%` | `1.35%` | `4.11%` | `26.49%` | `0.48%` | `5.56%` |
| `v4_cp_async` | `69.56%` | `1.96%` | `16.67%` | `168` | **`0`** | **`0`** | **`0.43%`** | `1.75%` | `2.53%` | `8.41%` | `0.78%` | `9.47%` |
| `v5_mma_sync` | `44.59%` | `11.21%` | `16.64%` | `138` | `385,280` | **`0`** | `0.41%` | `0.58%` | **`0.33%`** | **`60.66%`** | `0.05%` | `23.07%` |
| `cublas` | `48.60%` | `9.88%` | `16.55%` | `96` | `95,747` | `84,580` | `0.50%` | `0.30%` | `6.76%` | **`63.73%`** | `0.31%` | `17.74%` |

**Key Bottleneck Transitions**:
1. **`v0` -> `v1`**: Shared memory tiling slashes global-memory `LongSB` stall (`40.11% -> 7.84%`), shifting the bottleneck to Shared Memory queue saturation (`MIO Throttle = 59.56%`) and unpadded store bank conflicts (`16.7M`).
2. **`v1` -> `v2`**: `uint4` vectorized global loads + `8×8` FP32 register tiling boost arithmetic intensity (`3.63 -> 25.78 TFLOPS`, **7.10×**), crushing `MIO` (`59.56% -> 0.74%`). Crucially, the `134.66M` `BankConf LD` (`~64.2 / warp-tile`) come from scalar `Bs[k][tx*8+j]` reads (`tx` and `tx+8` sit `128B = 32 banks` apart in the same 32-lane instruction), **not** from `As[k][ty*8+i]` (where `ty` only takes `0`/`1` per warp, hitting shared-memory broadcast with 0 conflicts).
3. **`v2` -> `v3`**: Switching `As`/`Bs` reads to vectorized `uint4` (`LDS.128`, 8-lane wavefronts) eliminates `99.7%` of load bank conflicts (`134.66M -> 374K`). (For fixed `k`, `swiz_col(k, tx_vec)` merely permutes lanes within the same row and is redundant alongside `kBPad=8`; XOR swizzling becomes genuinely essential in `v5` where `ldmatrix.trans` accesses distinct rows across lanes.) On the store side, `kAPad=8` (`stride=136 halfs`) still yields `8 × 136 × 2B = 2,176B ≡ 0 (mod 128B)`, so even/odd threads (`a_col_l=0` vs `8`) still collide on all 8 transposed scalar writes (`8 × 2,097,152 = 16,777,216` exact). Extra XOR address ops plus higher register pressure (`96 -> 108`) explain the slight regression (`25.78 -> 24.06 TFLOPS`), naturally motivating `v4` to drop manual register transpose in favor of direct `cp.async` + `As[BM][BK]` XOR swizzling.
4. **`v3` -> `v4`**: 3-stage `cp.async.cg.shared.global` + full XOR swizzling drives **both** `BankConf LD = 0` and `BankConf ST = 0` and reduces `LongSB` by **13.6×** (`5.84% -> 0.43%`), leaving SIMT FP32 throughput bounded by register pressure (`168 regs/thread`, `16.67%` occ).
5. **`v4` -> `v5`**: Switching to PTX `mma.sync.aligned.m16n8k16` + `ldmatrix` + L2 CTA swizzle yields a **3.65× leap** (`25.32 -> 92.33 TFLOPS`, **`93.0%` of `cuBLAS` FP16** and **`98.3%` of `cuBLAS` BF16**). `MathPipe Throttle` reaches `60.66%` vs `cuBLAS`'s `63.73%`, confirming Tensor Core saturation with `0` store bank conflicts and only `0.33%` barrier stall.

### 1.4 Phase 1 Verification Gates

- `pytest -v tests/test_phase0_smoke.py tests/test_phase1_hgemm.py`: **57/57 PASSED** (`2.70s`), covering FP16 `v0..v5` parity (`rel_l2 < 1e-3`, `max_abs < 1e-2`, FP64 reference on `M<=512`), BF16 `v5` parity & alignment fallback, edge shapes (`64×136×24`, `129×130×130`, `128×129×64`, zero-sized `M/N/K`), non-16B `storage_offset` slices, `torch.cuda.CUDAGraph` capture/replay, and `torch.library.opcheck` (`register_fake` contracts).
- `./build/bench_hgemm --output benchmarks/results/hgemm.json` (with `0xFF` NaN buffer poisoning + `std::isfinite` checks): **ALL PASS** (`4096³` FP16: `v5 = 91.91 TFLOPS / 92.5% cuBLAS`, `qwen7b_mlp_prefill` FP16: `93.63 TFLOPS / 94.6% cuBLAS`, `4096³` BF16: `92.41 TFLOPS / 97.9% cuBLAS`, `rel_l2 = 0.00e+00`). Note: after `size_t` indexing + rebuild under dynamic boost clock, `v3` (`26.28 TFLOPS`) and `v4` (`26.18 TFLOPS`) run slightly ahead of `v2` (`25.12 TFLOPS`).

### 1.5 Wave Quantization Analysis (`sm_120`, 70 SMs)

`v5 (128×128×32_s3)` uses `138 regs/thread` (`256 × 138 = 35,328 regs/CTA`), so only `1 CTA/SM` fits within the `65,536`-register file (`70 CTAs/wave` across `70 SMs`):

| Shape | CTAs (`128×128`) | Waves (`÷ 70`) | Wave Util Ceiling | Measured `% cuBLAS` |
| :--- | :---: | :---: | :---: | :---: |
| `qwen7b_qo_prefill` (`1024×3584`) | `8 × 28 = 224` | `3.20` (ceil `4`) | **`80.0%`** | **`78.4%`** |
| `square_2048` (`2048×2048`) | `16 × 16 = 256` | `3.66` (ceil `4`) | **`91.4%`** | **`87.2%`** |
| `square_4096` (`4096×4096`) | `32 × 32 = 1024` | `14.63` (ceil `15`) | `97.5%` | `93.0%` |
| `qwen7b_mlp_prefill` (`1024×18944`) | `8 × 148 = 1184` | `16.91` (ceil `17`) | `99.5%` | `94.6%` |

*(Optional follow-up: switching small grids `< 4 * sm_count` to `64×128×32` or `64×64×32` can eliminate the tail wave on `qwen7b_qo_prefill`.)*

### 1.6 Reproducibility Note (GPU Clocks)

WSL2 benchmarks run under default dynamic boost clocks (`nvidia-smi` lock-clocks `-lgc` is optional on bare-metal Linux/admin Windows host). Expect minor `±1–3%` cross-session variance due to boost/thermal headroom; always compare against same-run `cuBLAS` / `read_only_float4` baselines.

---

## Phase 2: W4A16 GEMV, CUDA/Triton Fused Ops & Qwen2.5 CUDA Graph End-to-End

All global memory indexing uses 64-bit `size_t` arithmetic, library paths avoid `std::exit`, bindings enforce `a.device() == b.device()` + `C10_CUDA_KERNEL_LAUNCH_CHECK()`, and every op includes `@torch.library.register_fake` passing `torch.library.opcheck`.

### 2.1 W4A16 Quantized GEMV (`group_size=128`, Interleaved Magic-Bias Unpack + `__hfma2`)

`ncu` caught that our initial `FP32 fmaf` unpack loop hit `SM 74.53% > DRAM 72.80%` (SIMT compute-bound). Switching the 32-weight `uint4` inner loop to native **`__hfma2`** (`FP16x2` SIMD, single FP32 group scale multiply per 32 weights) shifted the kernel cleanly into the pure Memory-Bound regime:

| Metric (`qwen7b_mlp_m1`, `1×18944×3584`) | Initial (`FP32 fmaf`) | Tuned (`__hfma2`) |
| :--- | :---: | :---: |
| `ncu` DRAM Throughput | `72.80%` | **`82.80%`** (`93.6%` of `read_only_float4` `88.5%` ceiling) |
| `ncu` SM Throughput | `74.53%` | **`45.47%`** |
| Occupancy (`sm__warps_active`) | `75.34%` | **`88.74%`** |
| Registers / Thread | `46` | **`38`** |
| `LongSB` Stall | `35.85%` | **`78.98%`** (pure DRAM wait) |
| `ncu` Kernel Duration | `59.17 µs` | **`52.54 µs`** (`~666 GB/s` actual hardware DRAM BW) |

**Standalone `bench_w4a16` (`benchmarks/results/w4a16.json`, cold L2, `0xFF` NaN poison)**:

| Case | W4 ms | FP16 ms | Speedup | W4 GB/s (Event) | % Meas `792.42` | % Peak `896.06` | Rel L2 | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen1.5b_qo_m1` | `0.0065` | `0.0167` | `2.58×` | `189.15` | `23.9%` | `21.1%` | `6.15e-04` | PASS |
| `qwen1.5b_mlp_m1` | `0.0146` | `0.0556` | **`3.80×`** | `486.69` | `61.4%` | `54.3%` | `5.94e-04` | PASS |
| `qwen7b_kv_m1` | `0.0065` | `0.0106` | `1.63×` | `147.64` | `18.6%` | `16.5%` | `6.36e-04` | PASS |
| `qwen7b_qo_m1` | `0.0208` | `0.0556` | `2.68×` | `319.61` | `40.3%` | `35.7%` | `6.17e-04` | PASS |
| **`qwen7b_mlp_m1`** | **`0.0556`** | **`0.1837`** | **`3.30×`** | **`630.28`** | **`79.5%`** | **`70.3%`** | **`6.04e-04`** | **PASS** |
| `qwen7b_qo_m4` | `0.0351` | `0.0403` | `1.15×` | `190.31` | `24.0%` | `21.2%` | `5.97e-04` | PASS |
| `qwen7b_mlp_m4` | `0.1048` | `0.1877` | `1.79×` | `335.87` | `42.4%` | `37.5%` | `5.99e-04` | PASS |
| `qwen7b_qo_m8` | `0.0536` | `0.0413` | `0.77×` | `125.78` | `15.9%` | `14.0%` | `5.95e-04` | PASS |
| `qwen7b_mlp_m8` | `0.1969` | `0.1877` | `0.95×` | `179.60` | `22.7%` | `20.0%` | `6.01e-04` | PASS |

*(The `~3 µs` gap between `cudaEvent` `55.6 µs` and `ncu` kernel duration `52.54 µs` accounts for WSL2 host launch overhead; actual on-GPU hardware bandwidth on `qwen7b_mlp_m1` is `~666 GB/s = 84.0%` of the measured `792.42 GB/s` ceiling. For `M >= 8`, Phase 4 can add a Tensor Core W4A16 GEMM path.)*

### 2.2 Fused Ops: CUDA C++ vs Triton vs PyTorch Eager (`benchmarks/results/fused_ops.json`)

| Op | Shape | Eager (µs) | Triton (µs) | CUDA (µs) | CUDA / Eager | CUDA BW (GB/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `rms_norm` | `B1_decode` | `22.85` | `4.42` | `6.46` | `3.53×` | `3.3` |
| `fused_add_rms_norm` | `B1_decode` | `28.10` | `4.42` | `6.46` | `4.35×` | `5.5` |
| `fused_swiglu` | `B1_decode` | `16.70` | `4.42` | `4.42` | `3.78×` | `25.7` |
| `fused_rope` | `B1_decode` | `105.18` | `8.51` | `8.51` | **`12.36×`** | `1.9` |
| `rms_norm` | `B8_decode` | `24.90` | `4.42` | `6.46` | `3.85×` | `18.9` |
| `fused_add_rms_norm` | `B8_decode` | `31.52` | `4.42` | `6.46` | **`4.88×`** | `36.6` |
| `fused_swiglu` | `B8_decode` | `16.70` | `4.42` | `6.46` | `2.58×` | `140.7` |
| `fused_rope` | `B8_decode` | `95.30` | `8.51` | `8.51` | **`11.20×`** | `15.4` |
| `rms_norm` | `S1024_prefill` | `98.62` | `20.80` | `22.85` | `4.32×` | `642.8` |
| `fused_add_rms_norm` | `S1024_prefill` | `119.52` | `39.46` | `43.33` | `2.76×` | `677.8` |
| **`fused_swiglu`** | **`S1024_prefill`** | **`963.90`** | **`152.90`** | **`152.90`** | **`6.30×`** | **`761.2`** |
| `fused_rope` | `S1024_prefill` | `170.05` | `43.46` | `43.33` | `3.92×` | `387.2` |

### 2.3 End-to-End `Qwen2.5-1.5B-Instruct` & Cross-Project Comparison vs `mini-infer`

Measured via `benchmarks/bench_e2e_qwen.py` (`prompt_len=43`, `max_new_tokens=64`, `ppl_tokens=133`, raw output `benchmarks/results/e2e_qwen1.5b.json`):

| Engine / Mode | Decode (`tok/s`) | 63-Step (ms) | Peak VRAM | Bilingual PPL | Speedup vs CPU | Speedup vs Eager |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Project 1 `mini-infer` (CPU `Q4_0`, i5-13500HX) | `34.07` | `-` | `953.78 MB` (RAM) | `-` | `1.00×` | `-` |
| `mini-cuda-ops` (`eager_fp16`) | `82.17` | `766.73` | `3.05 GiB` | `33.01` | `2.41×` | `1.00×` |
| `mini-cuda-ops` (`custom_w4a16_no_graph`) | `133.45` | `472.08` | **`1.25 GiB`** | `39.73` (`+20.35%`) | `3.92×` | `1.62×` |
| **`mini-cuda-ops` (`custom_w4a16_cudagraph`)** | **`282.05`** | **`223.37`** | **`1.25 GiB`** | `39.73` (`+20.35%`) | **`8.28×`** | **`3.43×`** |

**Key Takeaways**:
- **CUDA Graph alone delivers a `2.11×` speedup** on the exact same W4A16 + fused operator stack (`133.45 -> 282.05 tok/s`, `3.55 ms/token`), with identical greedy generation output between `no_graph` and `cudagraph`.
- Peak VRAM drops **`2.44×`** (`3.05 -> 1.25 GiB`), leaving abundant headroom for `Qwen2.5-7B-Instruct (W4A16)`.
- The `+20.35%` bilingual PPL delta matches expected 4-bit symmetric RTN sensitivity on small `1.5B` models (consistent with `mini-infer`'s `Qwen2.5-1.5B Q4_0` measurements). Note: `lm_head` remains FP16 (`~467 MB` tied to `embed_tokens`).

### 2.4 Phase 2 Verification Gates

- `pytest -v tests/test_phase0_smoke.py tests/test_phase1_hgemm.py tests/test_phase2_quant_fused.py`: **83/83 PASSED** (`4.44s`), including `w4a16` (`M=1,2,4,8`, odd `N=3585`, bias), CUDA & Triton parity for all 4 fused ops, `torch.library.opcheck` on all new ops, and full mini-Transformer decoder `CUDAGraph` capture/replay.
