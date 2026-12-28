#pragma once

#include "mco/common.cuh"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace mco {

struct BenchResult {
    double median_ms = 0.0;
    double min_ms = 0.0;
    double p95_ms = 0.0;
    int warmup = 0;
    int iters = 0;
    bool flushed_l2 = false;
};

template <typename LaunchFn>
inline BenchResult benchmark_kernel(LaunchFn&& fn,
                                    int warmup = 10,
                                    int iters = 50,
                                    bool flush_l2 = true,
                                    cudaStream_t stream = nullptr,
                                    int device = 0) {
    int l2_bytes = 0;
    MCO_CUDA_CHECK(cudaDeviceGetAttribute(&l2_bytes, cudaDevAttrL2CacheSize, device));

    constexpr size_t kMinFlushBytes = 64ull * 1024ull * 1024ull;
    const size_t target_flush_bytes = std::max(kMinFlushBytes, static_cast<size_t>(l2_bytes) * size_t{2});

    void* flush_buf = nullptr;
    if (flush_l2) {
        MCO_CUDA_CHECK(cudaMalloc(&flush_buf, target_flush_bytes));
    }

    cudaEvent_t start{};
    cudaEvent_t stop{};
    MCO_CUDA_CHECK(cudaEventCreate(&start));
    MCO_CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < warmup; ++i) {
        fn();
    }
    MCO_CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> samples;
    samples.reserve(static_cast<size_t>(iters));

    for (int i = 0; i < iters; ++i) {
        if (flush_l2) {
            MCO_CUDA_CHECK(cudaMemsetAsync(flush_buf, i & 0xFF, target_flush_bytes, stream));
        }
        MCO_CUDA_CHECK(cudaEventRecord(start, stream));
        fn();
        MCO_CUDA_CHECK(cudaEventRecord(stop, stream));
        MCO_CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;
        MCO_CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, start, stop));
        samples.push_back(elapsed_ms);
    }

    MCO_CUDA_CHECK(cudaEventDestroy(start));
    MCO_CUDA_CHECK(cudaEventDestroy(stop));
    if (flush_buf != nullptr) {
        MCO_CUDA_CHECK(cudaFree(flush_buf));
    }

    std::sort(samples.begin(), samples.end());
    const size_t n = samples.size();
    BenchResult res;
    res.warmup = warmup;
    res.iters = iters;
    res.flushed_l2 = flush_l2;
    if (n > 0) {
        res.min_ms = samples.front();
        if (n % 2 == 1) {
            res.median_ms = samples[n / 2];
        } else {
            res.median_ms = 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
        }
        const size_t p95_idx = std::min(n - 1, static_cast<size_t>(0.95 * static_cast<double>(n - 1) + 0.5));
        res.p95_ms = samples[p95_idx];
    }
    return res;
}

}  // namespace mco
