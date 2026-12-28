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
)

target_include_directories(mco_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(mco_core PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo --use_fast_math -Xcompiler=-Wall,-Wextra>
    $<$<COMPILE_LANGUAGE:CXX>:-O3 -Wall -Wextra>
)

target_link_libraries(mco_core PUBLIC CUDA::cudart)

add_executable(bench_memcpy_bw
    benchmarks/bench_memcpy_bw.cu
)
target_link_libraries(bench_memcpy_bw PRIVATE mco_core)
target_compile_options(bench_memcpy_bw PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:-O3 -lineinfo -Xcompiler=-Wall,-Wextra>
)
