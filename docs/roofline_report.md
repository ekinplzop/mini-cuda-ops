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
| `cublas_fp16` (ref) | `1.3827` | `99.40` | `100.0%` | `-` | `-` | REF |
| `v0_naive` | `44.0323` | `3.12` | `3.1%` | `5.57e-05` | `6.10e-05` | PASS |
| `v1_smem_tile` | `34.2141` | `4.02` | `4.0%` | `5.57e-05` | `6.10e-05` | PASS |
| `v2_vec4_reg_tile` | `5.4703` | `25.12` | `25.3%` | `5.57e-05` | `6.10e-05` | PASS |
| `v3_swizzle` | `5.2294` | `26.28` | `26.4%` | `5.57e-05` | `6.10e-05` | PASS |
| `v4_cp_async` | `5.2501` | `26.18` | `26.3%` | `5.57e-05` | `6.10e-05` | PASS |
| **`v5_mma_sync` (`128×128×32_s3`)** | **`1.4954`** | **`91.91`** | **`92.5%`** | **`0.00e+00`** | **`0.00e+00`** | **PASS** |

*(Tile sweep on `4096^3` FP16: `128×128×32_s3` = `92.80 TFLOPS / 93.3%`, `128×128×32_s4` = `92.81 TFLOPS / 93.3%`, `128×256×32_s3` = `89.46 TFLOPS / 89.9%`. Selected `128×128×32_s3` as default for higher occupancy across 70 SMs.)*

### 1.2 Multi-Shape & BF16 Summary (`v5_mma_sync` vs `cuBLAS`)

| Dtype | Shape (`M×N×K`) | `cuBLAS` TFLOPS | `v5_mma_sync` TFLOPS | % cuBLAS | Rel L2 | Max Abs |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| FP16 | `square_1024` (`1024×1024×1024`) | `74.07` | `69.18` | **`93.4%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `square_2048` (`2048×2048×2048`) | `94.09` | `82.52` | **`87.7%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `square_4096` (`4096×4096×4096`) | `99.40` | `91.91` | **`92.5%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `qwen7b_qo_prefill` (`1024×3584×3584`) | `95.75` | `74.40` | **`77.7%`** | `0.00e+00` | `0.00e+00` |
| FP16 | `qwen7b_mlp_prefill` (`1024×18944×3584`) | `99.02` | `93.63` | **`94.6%`** | `0.00e+00` | `0.00e+00` |
| BF16 | `square_4096` (`4096×4096×4096`) | `94.37` | `92.41` | **`97.9%`** | `0.00e+00` | `0.00e+00` |
| BF16 | `qwen7b_mlp_prefill` (`1024×18944×3584`) | `96.76` | `93.63` | **`96.8%`** | `0.00e+00` | `0.00e+00` |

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
2. **`v1` -> `v2`**: `uint4` vectorized global loads + `8×8` FP32 register tiling boost arithmetic intensity (`4.02 -> 25.12 TFLOPS`, **6.25×**), crushing `MIO` (`59.56% -> 0.74%`). Crucially, the `134.66M` `BankConf LD` (`~64.2 / warp-tile`) come from scalar `Bs[k][tx*8+j]` reads (`tx` and `tx+8` sit `128B = 32 banks` apart in the same 32-lane instruction), **not** from `As[k][ty*8+i]` (where `ty` only takes `0`/`1` per warp, hitting shared-memory broadcast with 0 conflicts).
3. **`v2` -> `v3`**: Switching `As`/`Bs` reads to vectorized `uint4` (`LDS.128`, 8-lane wavefronts) eliminates `99.7%` of load bank conflicts (`134.66M -> 374K`). (For fixed `k`, `swiz_col(k, tx_vec)` merely permutes lanes within the same row and is redundant alongside `kBPad=8`; XOR swizzling becomes genuinely essential in `v5` where `ldmatrix.trans` accesses distinct rows across lanes.) On the store side, `kAPad=8` (`stride=136 halfs`) still yields `8 × 136 × 2B = 2,176B ≡ 0 (mod 128B)`, so even/odd threads (`a_col_l=0` vs `8`) still collide on all 8 transposed scalar writes (`8 × 2,097,152 = 16,777,216` exact). Extra XOR address ops plus higher register pressure (`96 -> 108`) leave only a modest `+4.6%` gain (`25.12 -> 26.28 TFLOPS`) in `hgemm.json` (and slightly regressed in the earlier `ncu` baseline), naturally motivating `v4` to drop manual register transpose in favor of direct `cp.async` + `As[BM][BK]` XOR swizzling.
4. **`v3` -> `v4`**: 3-stage `cp.async.cg.shared.global` + full XOR swizzling drives **both** `BankConf LD = 0` and `BankConf ST = 0` and reduces `LongSB` by **13.6×** (`5.84% -> 0.43%`), leaving SIMT FP32 throughput bounded by register pressure (`168 regs/thread`, `16.67%` occ).
5. **`v4` -> `v5`**: Switching to PTX `mma.sync.aligned.m16n8k16` + `ldmatrix` + L2 CTA swizzle yields a **3.51× leap** (`26.18 -> 91.91 TFLOPS`, **`92.5%` of `cuBLAS` FP16** and **`97.9%` of `cuBLAS` BF16**; tile-sweep peak `92.80 TFLOPS`). `MathPipe Throttle` reaches `60.66%` vs `cuBLAS`'s `63.73%`, confirming Tensor Core saturation with `0` store bank conflicts and only `0.33%` barrier stall.

### 1.4 Phase 1 Verification Gates

- `pytest -v tests/test_phase0_smoke.py tests/test_phase1_hgemm.py`: **57/57 PASSED** (`2.70s`), covering FP16 `v0..v5` parity (`rel_l2 < 1e-3`, `max_abs < 1e-2`, FP64 reference on `M<=512`), BF16 `v5` parity & alignment fallback, edge shapes (`64×136×24`, `129×130×130`, `128×129×64`, zero-sized `M/N/K`), non-16B `storage_offset` slices, `torch.cuda.CUDAGraph` capture/replay, and `torch.library.opcheck` (`register_fake` contracts).
- `./build/bench_hgemm --output benchmarks/results/hgemm.json` (with `0xFF` NaN buffer poisoning + `std::isfinite` checks): **ALL PASS** (`4096³` FP16: `v5 = 91.91 TFLOPS / 92.5% cuBLAS`, `qwen7b_mlp_prefill` FP16: `93.63 TFLOPS / 94.6% cuBLAS`, `4096³` BF16: `92.41 TFLOPS / 97.9% cuBLAS`, `rel_l2 = 0.00e+00`).

### 1.5 Wave Quantization Analysis (`sm_120`, 70 SMs)

`v5 (128×128×32_s3)` uses `138 regs/thread` (`256 × 138 = 35,328 regs/CTA`), so only `1 CTA/SM` fits within the `65,536`-register file (`70 CTAs/wave` across `70 SMs`):

| Shape | CTAs (`128×128`) | Waves (`÷ 70`) | Wave Util Ceiling | Measured `% cuBLAS` |
| :--- | :---: | :---: | :---: | :---: |
| `qwen7b_qo_prefill` (`1024×3584`) | `8 × 28 = 224` | `3.20` (ceil `4`) | **`80.0%`** | **`77.7%`** |
| `square_2048` (`2048×2048`) | `16 × 16 = 256` | `3.66` (ceil `4`) | **`91.4%`** | **`87.7%`** |
| `square_4096` (`4096×4096`) | `32 × 32 = 1024` | `14.63` (ceil `15`) | `97.5%` | `92.5%` |
| `qwen7b_mlp_prefill` (`1024×18944`) | `8 × 148 = 1184` | `16.91` (ceil `17`) | `99.5%` | `94.6%` |

*(Optional follow-up: switching small grids `< 4 * sm_count` to `64×128×32` or `64×64×32` can eliminate the tail wave on `qwen7b_qo_prefill`.)*

### 1.6 Reproducibility Note (GPU Clocks)

WSL2 benchmarks run under default dynamic boost clocks (`nvidia-smi` lock-clocks `-lgc` is optional on bare-metal Linux/admin Windows host). Expect minor `±1–3%` cross-session variance due to boost/thermal headroom; always compare against same-run `cuBLAS` / `read_only_float4` baselines.

---

## Phase 2: W4A16 GEMV, CUDA/Triton Fused Ops & Qwen2.5 CUDA Graph End-to-End

All global memory indexing uses 64-bit `size_t` arithmetic, library paths avoid `std::exit`, bindings enforce `a.device() == b.device()` + `C10_CUDA_KERNEL_LAUNCH_CHECK()`, and every op includes `@torch.library.register_fake` passing `torch.library.opcheck`.

### 2.1 W4A16 Quantized GEMV (`group_size=128`, Interleaved Magic-Bias Unpack + `__hfma2`)

`ncu` caught that our initial `FP32 fmaf` unpack loop hit `SM 74.53% > DRAM 72.80%` (SIMT compute-bound). Switching the 32-weight `uint4` inner loop to native **`__hfma2`** (`FP16x2` SIMD, single FP32 group scale multiply per 32 weights) shifted the kernel cleanly into the pure Memory-Bound regime:

| Metric (`qwen7b_mlp_m1`, `1×18944×3584`, pre-`/128` baseline) | Initial (`FP32 fmaf`) | Tuned (`__hfma2`, `/32`) |
| :--- | :---: | :---: |
| `ncu` DRAM Throughput | `72.80%` | **`82.80%`** (`93.6%` of `read_only_float4` `88.5%` ceiling) |
| `ncu` SM Throughput | `74.53%` | **`45.47%`** |
| Occupancy (`sm__warps_active`) | `75.34%` | **`88.74%`** |
| Registers / Thread | `46` | **`38`** |
| `LongSB` Stall | `35.85%` | **`78.98%`** (pure DRAM wait) |
| `ncu` Kernel Duration | `59.17 µs` | **`52.54 µs`** (`~666 GB/s` actual hardware DRAM BW) |

**Standalone `bench_w4a16` (`benchmarks/results/w4a16_gemv.json`, cold L2, `0xFF` NaN poison)**:

| Case | W4 ms | FP16 ms | Speedup | W4 GB/s (Event) | % Meas `792.42` | % Peak `896.06` | Rel L2 | Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `qwen1.5b_qo_m1` | `0.0082` | `0.0184` | **`2.25×`** | `149.84` | `18.9%` | `16.7%` | `6.03e-04` | PASS |
| `qwen1.5b_mlp_m1` | `0.0164` | `0.0573` | **`3.50×`** | `435.26` | `54.9%` | `48.6%` | `5.98e-04` | PASS |
| `qwen7b_kv_m1` | `0.0061` | `0.0123` | **`2.01×`** | `156.15` | `19.7%` | `17.4%` | `6.40e-04` | PASS |
| `qwen7b_qo_m1` | `0.0225` | `0.0573` | **`2.55×`** | `295.06` | `37.2%` | `32.9%` | `6.01e-04` | PASS |
| `qwen7b_mlp_m1` | `0.0572` | `0.1853` | **`3.24×`** | `612.31` | `77.3%` | `68.3%` | `6.06e-04` | PASS |
| `qwen7b_qo_m4` | `0.0348` | `0.0409` | **`1.18×`** | `192.06` | `24.2%` | `21.4%` | `6.02e-04` | PASS |
| `qwen7b_mlp_m4` | `0.1044` | `0.1884` | **`1.80×`** | `337.00` | `42.5%` | `37.6%` | `5.97e-04` | PASS |
| `qwen7b_qo_m8` | `0.0553` | `0.0409` | **`0.74×`** | `121.92` | `15.4%` | `13.6%` | `6.01e-04` | PASS |
| `qwen7b_mlp_m8` | `0.1976` | `0.1886` | **`0.95×`** | `179.01` | `22.6%` | `20.0%` | `6.02e-04` | PASS |

*(Note: The `ncu` table above records the pre-`/128` baseline where `cudaEvent` was `55.6 µs` vs `ncu` kernel duration `52.54 µs` [`~3 µs` WSL2 host launch overhead, `~666 GB/s = 84.0%` of measured `792.42 GB/s`]. In the current `/128` `benchmarks/results/w4a16_gemv.json` run, `qwen7b_mlp_m1` Event latency is `57.25 µs` / `612.31 GB/s` [`77.3%` of `792.42 GB/s`]. For `M >= 8`, Phase 4 can add a Tensor Core W4A16 GEMM path.)*

### 2.2 Fused Ops: CUDA C++ vs Triton vs PyTorch Eager (`benchmarks/results/fused_ops.json`, Post-Audit)

| Op | Shape | Eager (µs) | Triton (µs) | CUDA (µs) | CUDA / Eager | CUDA BW (GB/s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `rms_norm` | `B1_decode` | `22.85` | `4.42` | `6.46` | `3.53×` | `3.3` |
| `fused_add_rms_norm` | `B1_decode` | `30.24` | `4.42` | `6.46` | `4.68×` | `5.5` |
| `fused_swiglu` | `B1_decode` | `16.70` | `4.42` | `4.42` | `3.78×` | `25.7` |
| `fused_rope` | `B1_decode` | `96.00` | `4.42` | `4.42` | `21.74×` | `3.7` |
| `rms_norm` | `B8_decode` | `24.90` | `4.42` | `6.46` | `3.85×` | `18.9` |
| `fused_add_rms_norm` | `B8_decode` | `31.52` | `4.42` | `6.46` | `4.88×` | `36.6` |
| `fused_swiglu` | `B8_decode` | `16.70` | `4.42` | `4.42` | `3.78×` | `205.9` |
| `fused_rope` | `B8_decode` | `89.15` | `4.42` | `4.42` | `20.19×` | `29.7` |
| `rms_norm` | `S1024_prefill` | `96.58` | `20.80` | `24.90` | `3.88×` | `589.9` |
| `fused_add_rms_norm` | `S1024_prefill` | `117.57` | `43.33` | `45.38` | `2.59×` | `647.2` |
| `fused_swiglu` | `S1024_prefill` | `964.93` | `154.94` | `154.94` | `6.23×` | `751.2` |
| `fused_rope` | `S1024_prefill` | `172.10` | `37.18` | `35.14` | `4.90×` | `477.5` |

*(Post-audit fix: `fused_rope` switched from `.clone()` + in-place to out-of-place single-pass with `0 <= pos < max_seq` guard, dropping `B1_decode`/`B8_decode` latency from `8.51 µs` to **`4.42 µs` (`21.74×` vs Eager)** and raising `S1024_prefill` BW from `387.2` to **`477.5 GB/s`**.)*

### 2.3 Phase 2 Audit Fixes & `Qwen2.5-1.5B-Instruct` Cross-Project Comparison

All **7/7 Phase 2 Audit Report items** were implemented and verified:

- **P0-1 (`w4a16_gemv.cu`)**: Shifted magic bias from `0x6400/0x6408` to `0x5000/0x5008` (`/32`), then refined in final cross-audit to **`0x4800/0x4808`** (`unpack_word_gemv_div128`, exact `(q-8)/128.0`) with `scale * 128.0f` in FP32 — keeps even a full 16-term same-sign `FP16_MAX = 65504` microblock strictly finite in `__half2` with **zero extra instructions/registers** (verified `9000.0`, `50000.0`, and full `16`/`32`-element `FP16_MAX` microblock regression tests; `qwen7b_mlp_m1 = 612.31 GB/s / 77.3%` measured ceiling, `3.24×` vs FP16 under fresh WSL2 run).
- **P0-2 (`rope.cu`, `torch_ops.cpp`, `qwen2_runner.py`)**: Full device/shape/dtype/`attn_mask` checks, `0 <= pos < max_seq` bounds guards in both `fused_rope` and `kv_cache_update`, length checks in `Qwen2Runner`, and `kv_cache_update` added to `test_phase2_opcheck`.
- **P1-1 (`qwen2_runner.py`)**: Enabled `use_custom_hgemm=True` in `W4A16Linear` so Prefill runs Phase 1 `hgemm(version=5)`. Verified end-to-end on `Qwen2.5-7B-Instruct (W4A16)` in Section 3.3b below.
- **P1-2 (`w4a16_pack.cu`)**: Switched to asymmetric range-preserving scale `max(w_max / 7, -w_min / 8)` with `1.0e-7f` FP16-safe floor (matching `mini-infer` `Q4_0`), cutting `Qwen2.5-1.5B` bilingual PPL delta from **`+20.35%` -> `+9.14%`** (virtually identical to `mini-infer`'s **`+8.88%`**!).
- **P1-3 (`rope.cu`, `torch_ops.cpp`, `triton_ops/*`)**: Eliminated `.clone()` in CUDA/Triton `fused_rope`, added 16B alignment guards in `w4a16_dequant`/`w4a16_gemv` (cloning unaligned `x` slice), and added `.is_contiguous()` / empty / `tl.int64` offset hardening to all Triton ops.
- **P2-1 & P2-2 (`quantize.py`, `qwen2_runner.py`, `bench_e2e_qwen.py`)**: GPU-side `argmax` buffer (eliminating 63 per-token `.item()` D2H syncs -> **`no_graph` jumped `133.45 -> 229.68–242.87 tok/s`**), `enable_gqa=True` tested (found PyTorch 2.11 SDPA+mask+GQA slowdown to `83 tok/s`, kept `repeat_interleave` for Phase 2 mode and replaced entirely with custom Phase 3 `paged_decode_attn`!), optional `--quantize-lm-head`, `m==0` fast return, `reset_kv()` after graph capture, and `max_new_tokens <= 1` guard.

### 2.4 Phase 2 Verification Gates

- `pytest -v tests/test_phase0_smoke.py tests/test_phase1_hgemm.py tests/test_phase2_quant_fused.py`: **87/87 PASSED** (including outlier `9000.0`/`50000.0`, unaligned slice, `m==0`, OOB `pos`, and `kv_cache_update` `opcheck`).

---

## 3. Phase 3 — FlashAttention-2 (CUDA + Triton) & GQA Paged Split-KV FlashDecoding

### 3.1 Prefill: FlashAttention-2 (`benchmarks/results/attention_phase3.json`, `B=1, H_q=28, H_kv=4, D=128, Causal`)

Hand-written PTX Tensor Core `mma.sync.m16n8k16` + `ldmatrix.x4{.trans}` + **zero-extra-SMEM 2-stage `cp.async` overlap** + Online Softmax + Causal Early-Skip (`csrc/attention/flash_attn_v2.cu`, `kBr=64, kBc=32, kWarps=4`, `+8` half SMEM padding = `34 KiB`) vs Triton FA2 (`python/mini_cuda_ops/triton_ops/flash_attn_v2.py`) vs PyTorch `SDPA` vs Eager `O(N^2)`:

| Seq | Eager ms (Extra VRAM) | SDPA ms (TFLOPS, VRAM) | Triton FA2 ms (TFLOPS, VRAM) | CUDA FA2 ms (TFLOPS, VRAM) | CUDA % SDPA | CUDA `rel_l2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1024` | `1.56` (`302.1 MiB`) | `0.14` (`53.1T`, `7.1 MiB`) | `0.14` (`52.2T`, `7.0 MiB`) | `0.13` (`57.2T`, `7.0 MiB`) | **`107.8%`** | `2.23e-04` |
| `2048` | `6.56` (`1148.0 MiB`) | `0.43` (`69.9T`, `14.2 MiB`) | `0.45` (`66.5T`, `14.0 MiB`) | `0.41` (`72.6T`, `14.0 MiB`) | **`103.9%`** | `2.46e-04` |
| `4096` | `25.50` (`4536.1 MiB`) | `1.51` (`79.5T`, `28.4 MiB`) | `1.58` (`76.0T`, `28.0 MiB`) | `1.48` (`81.1T`, `28.0 MiB`) | **`101.9%`** | `2.55e-04` |
| `8192` | **OOM / skipped** | `6.27` (`76.7T`, `56.9 MiB`) | `6.13` (`78.5T`, `56.0 MiB`) | `5.64` (`85.3T`, `56.0 MiB`) | **`111.2%`** | `2.69e-04` |
| `16384` | **OOM / skipped** | `23.03` (`83.5T`, `113.8 MiB`) | `24.04` (`80.0T`, `112.0 MiB`) | `23.50` (`81.9T`, `112.0 MiB`) | **`98.0%`** | `2.80e-04` |

- **Exact `O(N^2) -> O(N)` Memory Scaling**: At `seq=4096`, Eager allocates **`4536.1 MiB`** while both CUDA & Triton FA2 allocate **`28.0 MiB` (`162×` reduction)**; at `seq=8192/16384` Eager OOMs while FA2 runs cleanly in `56.0 / 112.0 MiB`.
- **3-Step `ncu`-Driven CUDA FA2 Evolution (`seq=4096, H_q=28, H_kv=4, D=128, causal`)**:
  - v0 (`kBc=64`, 1-stage): `2.80 ms`, `181 regs`, `8.33%` occ, `27.78%` TC pipe (`53.9 TFLOPS`).
  - v1 (`kBc=32`, 1-stage): `2.15 ms`, `148 regs`, `16.30%` occ, `37.23%` TC pipe (`70.3 TFLOPS`, `88.8%` SDPA).
  - **v2 (`kBc=32`, 2-stage `cp.async` overlap, 0 extra SMEM)**: **`1.87 ms`**, **`148 regs`**, **`16.34%` occ**, **`42.94%` TC pipe** (**`81.1 TFLOPS` at `seq=4096` = `102.0%` SDPA; `85.3 TFLOPS` at `seq=8192` = `111.2%` SDPA!**).

### 3.2 Decode: GQA Paged Split-KV FlashDecoding (`H_q=28, H_kv=4, D=128, block_size=16`)

**4-Step `ncu`-Driven Optimization & Safety Ladder (`B=1, ctx=4096`, `paged_decode_splitkv_kernel`)**:

| Version | Key Change | `ncu` dur | DRAM% | SM% | Occ% | Regs | `B=8, ctx=8192` Eff BW |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| v0 | Runtime `g_cnt` loop (local-mem spill), 4 warps | `50.88 µs` | `18.93%` | `21.55%` | `15.18%` | `113` | `223.0 GB/s` (`5.19×` vs rep) |
| v1 | Compile-time `G_STATIC` + pow2 block shift | `36.93 µs` | `25.92%` | `25.09%` | `15.15%` | `96` | `355.1 GB/s` (`8.27×` vs rep) |
| v2 | `half2` Q + `__hfma2` + 8 warps + 3 CTAs/SM | `23.58 µs` | `41.04%` | `43.76%` | `29.69%` | `113` | `469.7 GB/s` (`10.95×` vs rep) |
| **v3 (Audit)** | **Pre-scaled FP32 Q dot (zero FP16 overflow) + `8B/4B` align + `splits==1` fast path** | **`24.42 µs`** | **`40.23%`** | **`42.24%`** | **`29.71%`** | `123` | **`480.0 GB/s` (`11.18×` vs rep)** |

**Full Paged Split-KV Sweep (`benchmarks/results/attention_phase3.json`)**:

| B | Ctx | `SDPA+repeat` (µs) | `SDPA gqa` (µs) | `Paged Split-KV` (µs) | vs `repeat` | vs `gqa` | Eff BW (GB/s) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | `512` | `43.33` | `12.61` | **`16.70`** | **`2.59×`** | `0.75×` | `63.6` |
| `1` | `2048` | `92.48` | `18.75` | **`22.85`** | **`4.05×`** | `0.82×` | `184.2` |
| `1` | `4096` | `159.04` | `26.94` | **`31.04`** | **`5.12×`** | `0.87×` | `270.7` |
| `1` | `8192` | `324.93` | `39.20` | **`49.47`** | **`6.57×`** | `0.79×` | `339.4` |
| `4` | `512` | `133.44` | `16.70` | **`20.80`** | **`6.42×`** | `0.80×` | `204.4` |
| `4` | `2048` | `408.93` | `33.09` | **`53.57`** | **`7.63×`** | `0.62×` | `314.3` |
| `4` | `4096` | `787.78` | `57.66` | **`86.34`** | **`9.12×`** | `0.67×` | `389.3` |
| `4` | `8192` | `1562.94` | `102.72` | **`158.02`** | **`9.89×`** | `0.65×` | `425.1` |
| `8` | `512` | `255.30` | `22.85` | **`35.20`** | **`7.25×`** | `0.65×` | `241.6` |
| `8` | `2048` | `804.16` | `55.62` | **`86.34`** | **`9.31×`** | `0.64×` | `390.0` |
| `8` | `4096` | `1577.28` | `97.41` | **`160.03`** | **`9.86×`** | `0.61×` | `420.1` |
| `8` | `8192` | `3127.62` | `177.47` | **`279.87`** | **`11.18×`** | `0.63×` | `480.0` |

*(Note: `Eff BW (GB/s)` above is **logical KV effective bandwidth** — a lower-bound byte model covering K/V + Q/O traffic and excluding split workspace, page-table, and reduction traffic. Hardware `ncu` DRAM throughput is reported separately as `40.23%` for the profiled `B=1, ctx=4096` kernel.)*

### 3.3 Full-Stack End-to-End `Qwen2.5-1.5B-Instruct` (`benchmarks/results/e2e_qwen1.5b.json`)

| Engine / Mode | Decode (`tok/s`) | 63-Step (ms) | Peak / Gen-Only VRAM | Bilingual PPL | vs `eager_fp16` | vs `mini-infer` CPU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Project 1 `mini-infer` (CPU `Q4_0`, i5-13500HX) | `34.07` | `-` | `953.78 MB` (RAM) | `(+8.88% delta)` | `-` | `1.00×` |
| `mini-cuda-ops` (`eager_fp16`) | **`82.75`** | `761.30` | `3.05 / 2.91 GiB` | `33.01` (`+0.00%`) | **`1.00×`** | **`2.43×`** |
| `mini-cuda-ops` (`custom_w4a16_no_graph`, Post-Audit) | **`153.81`** | `409.61` | `1.25 / 1.15 GiB` | `36.03` (`+9.14%`) | **`1.86×`** | **`4.51×`** |
| `mini-cuda-ops` (`custom_w4a16_cudagraph`, Phase 2) | **`306.05`** | `205.85` | `1.25 / 1.17 GiB` | `36.03` (`+9.14%`) | **`3.70×`** | **`8.98×`** |
| **`mini-cuda-ops` (`custom_w4a16_paged_cudagraph`, Phase 3)** | **`452.02`** | `139.37` | `1.26 / 1.18 GiB` | `35.96` (`+8.93%`) | **`5.46×`** | **`13.27×`** |

### 3.3b End-to-End `Qwen2.5-7B-Instruct` W4A16 on 16 GB RTX 5070 Ti (`e2e_qwen7b.json`, `e2e_qwen7b_qhead.json`)

`Qwen2.5-7B-Instruct` (~15.2 GB in FP16) runs comfortably on 16 GB VRAM via streaming `W4A16` loading with **zero `NaN`** and **`64/64` exact greedy prefix match** across all modes. With `last_token_only=True` on generation prefill (P2-2), **`--quantize-lm-head` generation-only peak VRAM drops from `6.56 GiB` to `4.73 GiB`** (`0.79 GiB` below FP16 `lm_head` `5.52 GiB`!).

| `lm_head` | Mode | Decode (`tok/s`) | 63-Step (ms) | Peak / Gen-Only VRAM | Bilingual PPL | Greedy Match |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| FP16 (`1.09 GiB`) | `custom_w4a16_no_graph` | **`109.00`** | `577.97` | `5.51 / 5.50 GiB` | `25.0256` | `64/64` |
| FP16 (`1.09 GiB`) | `custom_w4a16_cudagraph` (Phase 2) | **`121.43`** | `518.83` | `5.51 / 5.51 GiB` | `25.0256` | `64/64` |
| FP16 (`1.09 GiB`) | **`custom_w4a16_paged_cudagraph` (Phase 3)** | **`146.39`** | `430.35` | `5.53 / 5.52 GiB` | `25.0284` | `64/64` |
| W4A16 (`~0.27 GiB`) | `custom_w4a16_no_graph` | **`121.75`** | `517.45` | `6.56 / 4.73 GiB` | `26.2135` | `64/64` |
| W4A16 (`~0.27 GiB`) | `custom_w4a16_cudagraph` (Phase 2) | **`139.07`** | `453.00` | `6.56 / 4.73 GiB` | `26.2135` | `64/64` |
| W4A16 (`~0.27 GiB`) | **`custom_w4a16_paged_cudagraph` (Phase 3)** | **`174.52`** | `360.98` | `6.56 / 4.73 GiB` | `26.2157` | `64/64` |

- **Effective End-to-End 7B Bandwidth**: `174.52 tok/s` × `~3.37 GB/token` ≈ **`588 GB/s`** (`74.2%` of measured `792.42 GB/s` read-only ceiling, `65.6%` of theoretical `896.06 GB/s` GDDR7 peak).

### 3.4 Phase 3 Verification Gates

- `pytest -v` (full Phase 0 + 1 + 2 + 3 suite + final cross-audit regression tests): **148/148 PASSED** (`41.34s`, plus `torch.compile(fullgraph=True)` check on mutable ops), including `flash_attn_v2` (CUDA & Triton, `D in {64,128}`, causal/non-causal, MHA/GQA, `sq > sk` all-masked rows), `paged_decode_attn` (shuffled block table, variable `context_lens`, `ctx_len=0`, `num_splits in {1,4,16}`, QK-bias outlier `300.0`, unaligned `q` slice), `triton_flash_attn_v2` `CUDAGraph` capture/replay, and `torch.library.opcheck` on all custom ops.

---

## 4. Final Cross-Audit Closure (RTX 5070 Ti Verified)

- **P0-1 (`w4a16_gemv.cu`)**: Magic-bias shifted `/32 → /128` (`0x48004800u / 0x4808`, `unpack_word_gemv_div128`, FP32 `scale * 128.0f`); verified with `16` and `32` consecutive `FP16_MAX = 65504` activations (`rel_l2 < 1e-2`, finite) and full `bench_w4a16` (`benchmarks/results/w4a16_gemv.json`).
- **P0-2 (`rope.cu`, `fused.cuh`, `triton_ops/rope.py`)**: Out-of-bounds `positions` (`< 0` or `>= max_seq`) deterministically copy input to output (identity) instead of leaving `empty_like` uninitialized; test upgraded to `torch.equal` value assertions.
- **P0-3 (`triton_ops/{rope,rmsnorm,swiglu}.py`)**: Added full CUDA, same-device, dtype, contiguous, shape, and length validation plus `with torch.cuda.device(...)` contexts; added `test_triton_phase2_input_validation`.
- **P1-1 (`__init__.py`)**: Added `torch._check(...)` guards to `_kv_cache_update_fake` and `_paged_kv_cache_update_fake`; verified both `torch.library.opcheck` and `torch.compile(fullgraph=True)` on PyTorch `2.11.0+cu128` (schema `Tensor(a!)` tracks mutation).
- **P1-2 & P2-4 (`torch_ops.cpp`, `w4a16_pack.cu`, `hgemm_v5_mma_sync.cu`)**: Unified `checked_i32` across all C++ bindings, promoted `w4a16_pack` group counts to `int64_t`, and guarded `hgemm_v5` `grid_m * grid_n` against 32-bit overflow.
- **P1-3, P2-2, P2-3 (`README.md`, `docs/roofline_report.md`, `qwen2_runner.py`)**: Clarified CI (headless `sm_120` compile) vs local RTX 5070 Ti `pytest`/`opcheck`, logical KV effective bandwidth, estimated E2E 7B weight bandwidth, `0-extra-SMEM` definition, and added CUDA/empty-`prompt_ids` guards to `Qwen2Runner`.
