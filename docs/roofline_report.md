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
