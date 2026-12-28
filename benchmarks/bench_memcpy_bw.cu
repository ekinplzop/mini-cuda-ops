#include "mco/bench_timer.cuh"
#include "mco/common.cuh"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>

namespace {

__global__ void copy_float4_kernel(const float4* __restrict__ src,
                                   float4* __restrict__ dst,
                                   int64_t n_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t i = idx; i < n_vec; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void read_only_float4_kernel(const float4* __restrict__ src,
                                        float* __restrict__ partial_out,
                                        int64_t n_vec) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float acc = 0.0f;
    for (int64_t i = idx; i < n_vec; i += stride) {
        const float4 v = src[i];
        acc += v.x + v.y + v.z + v.w;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xffffffff, acc, offset);
    }
    if ((threadIdx.x & 31) == 0) {
        const int warp_id = static_cast<int>(blockIdx.x) * (blockDim.x / 32) + (threadIdx.x >> 5);
        partial_out[warp_id] = acc;
    }
}

struct Config {
    size_t size_mib = 256;
    int warmup = 10;
    int iters = 50;
    bool flush_l2 = true;
    std::string output_json;
};

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--size-mib") == 0 && i + 1 < argc) {
            cfg.size_mib = static_cast<size_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) {
            cfg.warmup = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
            cfg.iters = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--no-flush") == 0) {
            cfg.flush_l2 = false;
        } else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) {
            cfg.output_json = argv[++i];
        } else if (std::strcmp(argv[i], "--help") == 0) {
            std::printf("Usage: %s [--size-mib N] [--warmup N] [--iters N] [--no-flush] [--output path]\n",
                        argv[0]);
            std::exit(0);
        }
    }
    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    const Config cfg = parse_args(argc, argv);
    const mco::DeviceInfo info = mco::query_device_info(0);
    mco::print_device_info(info);

    const size_t bytes = cfg.size_mib * 1024ull * 1024ull;
    const int64_t n_floats = static_cast<int64_t>(bytes / sizeof(float));
    const int64_t n_vec = n_floats / 4;
    const size_t exact_bytes = static_cast<size_t>(n_vec) * sizeof(float4);

    constexpr int kBlock = 256;
    const int max_blocks = info.sm_count * 8;
    const int grid = static_cast<int>(std::min<int64_t>(max_blocks, mco::ceil_div(n_vec, kBlock)));
    const int total_warps = grid * (kBlock / 32);

    float* d_src = nullptr;
    float* d_dst = nullptr;
    float* d_partial = nullptr;
    MCO_CUDA_CHECK(cudaMalloc(&d_src, exact_bytes));
    MCO_CUDA_CHECK(cudaMalloc(&d_dst, exact_bytes));
    MCO_CUDA_CHECK(cudaMalloc(&d_partial, static_cast<size_t>(total_warps) * sizeof(float)));
    MCO_CUDA_CHECK(cudaMemset(d_src, 0x3C, exact_bytes));
    MCO_CUDA_CHECK(cudaMemset(d_dst, 0, exact_bytes));
    MCO_CUDA_CHECK(cudaMemset(d_partial, 0, static_cast<size_t>(total_warps) * sizeof(float)));

    std::printf("\nBenchmark buffer : %.2f MiB (warmup=%d, iters=%d, flush_l2=%s)\n",
                static_cast<double>(exact_bytes) / (1024.0 * 1024.0),
                cfg.warmup, cfg.iters, cfg.flush_l2 ? "true" : "false");

    const auto r_memcpy = mco::benchmark_kernel(
        [&]() { MCO_CUDA_CHECK(cudaMemcpyAsync(d_dst, d_src, exact_bytes, cudaMemcpyDeviceToDevice, nullptr)); },
        cfg.warmup, cfg.iters, cfg.flush_l2);

    const auto r_copy = mco::benchmark_kernel(
        [&]() {
            copy_float4_kernel<<<grid, kBlock>>>(
                reinterpret_cast<const float4*>(d_src),
                reinterpret_cast<float4*>(d_dst),
                n_vec);
        },
        cfg.warmup, cfg.iters, cfg.flush_l2);

    const auto r_read = mco::benchmark_kernel(
        [&]() {
            read_only_float4_kernel<<<grid, kBlock>>>(
                reinterpret_cast<const float4*>(d_src),
                d_partial,
                n_vec);
        },
        cfg.warmup, cfg.iters, cfg.flush_l2);

    MCO_CUDA_CHECK(cudaGetLastError());

    const double copy_traffic_gb = (2.0 * static_cast<double>(exact_bytes)) / 1.0e9;
    const double read_traffic_gb = static_cast<double>(exact_bytes) / 1.0e9;

    const double bw_memcpy = copy_traffic_gb / (r_memcpy.median_ms * 1.0e-3);
    const double bw_copy = copy_traffic_gb / (r_copy.median_ms * 1.0e-3);
    const double bw_read = read_traffic_gb / (r_read.median_ms * 1.0e-3);

    const auto pct = [&](double bw) {
        return info.theoretical_bw_gbs > 0.0 ? (100.0 * bw / info.theoretical_bw_gbs) : 0.0;
    };

    std::printf("\n%-22s %10s %10s %12s %10s\n", "Kernel", "Median ms", "Min ms", "BW (GB/s)", "% Peak");
    std::printf("%-22s %10.4f %10.4f %12.2f %9.1f%%\n",
                "cudaMemcpyAsync D2D", r_memcpy.median_ms, r_memcpy.min_ms, bw_memcpy, pct(bw_memcpy));
    std::printf("%-22s %10.4f %10.4f %12.2f %9.1f%%\n",
                "copy_float4 (R+W)", r_copy.median_ms, r_copy.min_ms, bw_copy, pct(bw_copy));
    std::printf("%-22s %10.4f %10.4f %12.2f %9.1f%%\n",
                "read_only_float4 (R)", r_read.median_ms, r_read.min_ms, bw_read, pct(bw_read));

    if (!cfg.output_json.empty()) {
        std::ofstream ofs(cfg.output_json);
        if (!ofs) {
            std::fprintf(stderr, "Failed to open output file: %s\n", cfg.output_json.c_str());
            return 1;
        }
        ofs << "{\n"
            << "  \"device\": {\n"
            << "    \"name\": \"" << info.name << "\",\n"
            << "    \"compute_capability\": \"sm_" << info.major << info.minor << "\",\n"
            << "    \"sm_count\": " << info.sm_count << ",\n"
            << "    \"vram_bytes\": " << info.total_mem_bytes << ",\n"
            << "    \"l2_cache_bytes\": " << info.l2_cache_bytes << ",\n"
            << "    \"mem_clock_khz\": " << info.mem_clock_khz << ",\n"
            << "    \"mem_bus_width_bits\": " << info.mem_bus_width_bits << ",\n"
            << "    \"theoretical_bw_gbs\": " << info.theoretical_bw_gbs << "\n"
            << "  },\n"
            << "  \"config\": {\n"
            << "    \"buffer_bytes\": " << exact_bytes << ",\n"
            << "    \"warmup\": " << cfg.warmup << ",\n"
            << "    \"iters\": " << cfg.iters << ",\n"
            << "    \"flush_l2\": " << (cfg.flush_l2 ? "true" : "false") << "\n"
            << "  },\n"
            << "  \"results\": {\n"
            << "    \"cuda_memcpy_d2d\": {\"median_ms\": " << r_memcpy.median_ms
            << ", \"min_ms\": " << r_memcpy.min_ms
            << ", \"p95_ms\": " << r_memcpy.p95_ms
            << ", \"bw_gbs\": " << bw_memcpy
            << ", \"pct_peak\": " << pct(bw_memcpy) << "},\n"
            << "    \"copy_float4\": {\"median_ms\": " << r_copy.median_ms
            << ", \"min_ms\": " << r_copy.min_ms
            << ", \"p95_ms\": " << r_copy.p95_ms
            << ", \"bw_gbs\": " << bw_copy
            << ", \"pct_peak\": " << pct(bw_copy) << "},\n"
            << "    \"read_only_float4\": {\"median_ms\": " << r_read.median_ms
            << ", \"min_ms\": " << r_read.min_ms
            << ", \"p95_ms\": " << r_read.p95_ms
            << ", \"bw_gbs\": " << bw_read
            << ", \"pct_peak\": " << pct(bw_read) << "}\n"
            << "  }\n"
            << "}\n";
    }

    MCO_CUDA_CHECK(cudaFree(d_src));
    MCO_CUDA_CHECK(cudaFree(d_dst));
    MCO_CUDA_CHECK(cudaFree(d_partial));
    return 0;
}
