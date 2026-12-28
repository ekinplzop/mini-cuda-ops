cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 120 CACHE STRING "Target CUDA architectures" FORCE)
endif()

project(mini_cuda_ops VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(CUDAToolkit REQUIRED)

add_library(mco_core STATIC
    csrc/common/smoke_add.cu
    csrc/hgemm/hgemm_v0_naive.cu
    csrc/hgemm/hgemm_v1_smem_tile.cu
    csrc/hgemm/hgemm_v2_vec4_reg_tile.cu
    csrc/hgemm/hgemm_v3_swizzle.cu
    csrc/hgemm/hgemm_v4_cp_async.cu
    csrc/hgemm/hgemm_v5_mma_sync.cu
    csrc/hgemm/hgemm_dispatch.cu
    csrc/quant/w4a16_pack.cu
    csrc/quant/w4a16_gemv.cu
    csrc/fused/rmsnorm.cu
    csrc/fused/rope.cu
    csrc/fused/swiglu.cu
    csrc/attention/flash_attn_v2.cu
    csrc/attention/paged_decode_attn.cu
)

target_include_directories(mco_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_compile_options(mco_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

target_link_libraries(mco_core PUBLIC CUDA::cudart)

add_executable(bench_memcpy_bw benchmarks/bench_memcpy_bw.cu)
target_link_libraries(bench_memcpy_bw PRIVATE mco_core)
target_compile_options(bench_memcpy_bw PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>)

add_executable(bench_hgemm benchmarks/bench_hgemm.cu)
target_link_libraries(bench_hgemm PRIVATE mco_core CUDA::cublas)
target_compile_options(bench_hgemm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>)

add_executable(bench_w4a16 benchmarks/bench_w4a16.cu)
target_link_libraries(bench_w4a16 PRIVATE mco_core CUDA::cublas)
target_compile_options(bench_w4a16 PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --expt-relaxed-constexpr -Xcompiler=-Wall,-Wextra>)
