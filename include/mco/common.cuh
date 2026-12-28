#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>

#define MCO_CUDA_CHECK(expr)                                                          \
    do {                                                                              \
        cudaError_t err__ = (expr);                                                   \
        if (err__ != cudaSuccess) {                                                   \
            std::fprintf(stderr, "[MCO CUDA ERROR] %s:%d: %s (%d) in `%s`\n",         \
                         __FILE__, __LINE__, cudaGetErrorString(err__),               \
                         static_cast<int>(err__), #expr);                             \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

namespace mco {

constexpr inline int64_t ceil_div(int64_t a, int64_t b) {
    return (a + b - 1) / b;
}

struct DeviceInfo {
    std::string name;
    int major = 0;
    int minor = 0;
    int sm_count = 0;
    int l2_cache_bytes = 0;
    size_t total_mem_bytes = 0;
    int mem_clock_khz = 0;
    int mem_bus_width_bits = 0;
    double theoretical_bw_gbs = 0.0;
};

inline DeviceInfo query_device_info(int device = 0) {
    cudaDeviceProp prop{};
    MCO_CUDA_CHECK(cudaGetDeviceProperties(&prop, device));

    int mem_clock_khz = 0;
    int mem_bus_width_bits = 0;
    MCO_CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, device));
    MCO_CUDA_CHECK(cudaDeviceGetAttribute(&mem_bus_width_bits, cudaDevAttrGlobalMemoryBusWidth, device));

    // Peak bandwidth in decimal GB/s (DDR/GDDR transfers twice per clock cycle).
    const double peak_bw_gbs =
        2.0 * (static_cast<double>(mem_clock_khz) * 1.0e3) *
        (static_cast<double>(mem_bus_width_bits) / 8.0) / 1.0e9;

    DeviceInfo info;
    info.name = prop.name;
    info.major = prop.major;
    info.minor = prop.minor;
    info.sm_count = prop.multiProcessorCount;
    info.l2_cache_bytes = prop.l2CacheSize;
    info.total_mem_bytes = prop.totalGlobalMem;
    info.mem_clock_khz = mem_clock_khz;
    info.mem_bus_width_bits = mem_bus_width_bits;
    info.theoretical_bw_gbs = peak_bw_gbs;
    return info;
}

inline void print_device_info(const DeviceInfo& info) {
    std::printf("GPU              : %s (sm_%d%d)\n", info.name.c_str(), info.major, info.minor);
    std::printf("SM Count         : %d\n", info.sm_count);
    std::printf("VRAM             : %.2f GiB\n",
                static_cast<double>(info.total_mem_bytes) / (1024.0 * 1024.0 * 1024.0));
    std::printf("L2 Cache         : %.2f MiB\n",
                static_cast<double>(info.l2_cache_bytes) / (1024.0 * 1024.0));
    std::printf("Memory Bus       : %d-bit @ %.0f MHz (DDR/GDDR)\n",
                info.mem_bus_width_bits, static_cast<double>(info.mem_clock_khz) / 1.0e3);
    std::printf("Theoretical BW   : %.2f GB/s\n", info.theoretical_bw_gbs);
}

}  // namespace mco
