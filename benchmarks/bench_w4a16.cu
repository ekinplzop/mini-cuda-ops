#include "mco/bench_timer.cuh"
#include "mco/common.cuh"
#include "mco/quant.cuh"

#include <cublas_v2.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#define MCO_CUBLAS_CHECK(expr)                                                        \
    do {                                                                              \
        cublasStatus_t st__ = (expr);                                                 \
        if (st__ != CUBLAS_STATUS_SUCCESS) {                                          \
            std::fprintf(stderr, "[MCO CUBLAS ERROR] %s:%d: %d\n",                    \
                         __FILE__, __LINE__, static_cast<int>(st__));                 \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

namespace {

struct Case { int M; int N; int K; const char* label; };

struct Err { double rel_l2; double max_abs; };

Err compare(const std::vector<__half>& out, const std::vector<__half>& ref) {
    double ds = 0.0, rs = 0.0, ma = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double o = __half2float(out[i]);
        const double r = __half2float(ref[i]);
        if (!std::isfinite(o) || !std::isfinite(r)) {
            return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        }
        const double d = std::abs(o - r);
        ds += d * d; rs += r * r;
        if (d > ma) ma = d;
    }
    return {rs > 0.0 ? std::sqrt(ds / rs) : std::sqrt(ds), ma};
}

void cublas_linear_fp16(cublasHandle_t h, const __half* X, const __half* W, __half* Y, int M, int N, int K) {
    // Y[M,N] = X[M,K] @ W[N,K]^T  <==>  Col-major Y^T[N,M] = W^T_cm[N,K](OP_T on [K,N]) * X^T[K,M]
    const float alpha = 1.0f, beta = 0.0f;
    MCO_CUBLAS_CHECK(cublasGemmEx(
        h, CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K, &alpha,
        W, CUDA_R_16F, K,
        X, CUDA_R_16F, K,
        &beta,
        Y, CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

}  // namespace

int main(int argc, char** argv) {
    std::string out_json;
    bool single = false;
    int sM = 1, sN = 18944, sK = 3584, wu = 10, it = 50;
    bool flush_l2 = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) out_json = argv[++i];
        else if (std::strcmp(argv[i], "--single") == 0) single = true;
        else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) sM = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) sN = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) sK = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) wu = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) it = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-flush") == 0) flush_l2 = false;
    }

    const mco::DeviceInfo info = mco::query_device_info(0);
    mco::print_device_info(info);
    constexpr double kMeasuredReadCeilingGBs = 792.42;

    cublasHandle_t handle{};
    MCO_CUBLAS_CHECK(cublasCreate(&handle));
    std::mt19937 gen(123);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);

    std::vector<Case> cases;
    if (single) {
        cases.push_back({sM, sN, sK, "single"});
    } else {
        cases = {
            {1, 1536, 1536, "qwen1.5b_qo_m1"},
            {1, 8960, 1536, "qwen1.5b_mlp_m1"},
            {1, 512, 3584, "qwen7b_kv_m1"},
            {1, 3584, 3584, "qwen7b_qo_m1"},
            {1, 18944, 3584, "qwen7b_mlp_m1"},
            {4, 3584, 3584, "qwen7b_qo_m4"},
            {4, 18944, 3584, "qwen7b_mlp_m4"},
            {8, 3584, 3584, "qwen7b_qo_m8"},
            {8, 18944, 3584, "qwen7b_mlp_m8"},
        };
    }

    std::printf("\n%-20s %10s %10s %9s %9s %10s %10s %10s %5s\n",
                "Case", "W4 ms", "FP16 ms", "Speedup", "W4 GB/s", "%Meas792", "%Peak896", "RelL2", "Pass");

    std::ostringstream js;
    js << "{\n  \"device\": \"" << info.name << "\",\n"
       << "  \"theoretical_bw_gbs\": " << info.theoretical_bw_gbs << ",\n"
       << "  \"measured_ro_ceiling_gbs\": " << kMeasuredReadCeilingGBs << ",\n"
       << "  \"results\": [\n";

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const auto& c = cases[ci];
        const int M = c.M, N = c.N, K = c.K;
        std::vector<__half> hX(static_cast<size_t>(M) * K);
        std::vector<__half> hW(static_cast<size_t>(N) * K);
        for (auto& v : hX) v = __float2half_rn(dist(gen));
        for (auto& v : hW) v = __float2half_rn(dist(gen));

        __half *dX = nullptr, *dW = nullptr, *dW_dq = nullptr, *dS = nullptr, *dY = nullptr, *dRef = nullptr;
        uint32_t* dQW = nullptr;
        const size_t qw_words = static_cast<size_t>(N) * (K / 8);
        const size_t s_elems = static_cast<size_t>(N) * (K / mco::kW4A16GroupSize);

        MCO_CUDA_CHECK(cudaMalloc(&dX, hX.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dW, hW.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dW_dq, hW.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dQW, qw_words * sizeof(uint32_t)));
        MCO_CUDA_CHECK(cudaMalloc(&dS, s_elems * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dY, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__half)));

        MCO_CUDA_CHECK(cudaMemcpy(dX, hX.data(), hX.size() * sizeof(__half), cudaMemcpyHostToDevice));
        MCO_CUDA_CHECK(cudaMemcpy(dW, hW.data(), hW.size() * sizeof(__half), cudaMemcpyHostToDevice));

        mco::launch_w4a16_pack(dW, dQW, dS, N, K, nullptr);
        mco::launch_w4a16_dequant(dQW, dS, dW_dq, N, K, nullptr);
        cublas_linear_fp16(handle, dX, dW_dq, dRef, M, N, K);
        MCO_CUDA_CHECK(cudaMemset(dY, 0xFF, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaDeviceSynchronize());

        const auto r_w4 = mco::benchmark_kernel(
            [&]() { mco::launch_w4a16_gemv(dX, dQW, dS, nullptr, dY, M, N, K, nullptr); }, wu, it, flush_l2);
        MCO_CUDA_CHECK(cudaGetLastError());

        std::vector<__half> hY(static_cast<size_t>(M) * N), hRef(static_cast<size_t>(M) * N);
        MCO_CUDA_CHECK(cudaMemcpy(hY.data(), dY, hY.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        MCO_CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        const Err e = compare(hY, hRef);

        const auto r_fp16 = single
            ? mco::BenchResult{0.0, 0.0, 0.0, 0, 0, false}
            : mco::benchmark_kernel([&]() { cublas_linear_fp16(handle, dX, dW_dq, dRef, M, N, K); }, wu, it, flush_l2);

        const double bytes_w4 = static_cast<double>(qw_words * sizeof(uint32_t) + s_elems * sizeof(__half)) +
                                static_cast<double>(M) * (K + N) * sizeof(__half);
        const double bw_w4 = (bytes_w4 / 1.0e9) / (r_w4.median_ms * 1.0e-3);
        const double pct_meas = 100.0 * bw_w4 / kMeasuredReadCeilingGBs;
        const double pct_peak = 100.0 * bw_w4 / info.theoretical_bw_gbs;
        const double speedup = r_fp16.median_ms > 0.0 ? (r_fp16.median_ms / r_w4.median_ms) : 0.0;
        const bool ok = e.rel_l2 < 1.0e-3;

        std::printf("%-20s %10.4f %10.4f %8.2fx %9.2f %8.1f%% %8.1f%% %10.2e %5s\n",
                    c.label, r_w4.median_ms, r_fp16.median_ms, speedup, bw_w4, pct_meas, pct_peak,
                    e.rel_l2, ok ? "PASS" : "FAIL");

        if (ci > 0) js << ",\n";
        js << "    {\"label\": \"" << c.label << "\", \"M\": " << M << ", \"N\": " << N << ", \"K\": " << K
           << ", \"w4_ms\": " << r_w4.median_ms << ", \"fp16_ms\": " << r_fp16.median_ms
           << ", \"speedup_vs_fp16\": " << speedup << ", \"bw_gbs\": " << bw_w4
           << ", \"pct_measured_792\": " << pct_meas << ", \"pct_peak_896\": " << pct_peak
           << ", \"rel_l2\": " << e.rel_l2 << ", \"max_abs\": " << e.max_abs
           << ", \"pass\": " << (ok ? "true" : "false") << "}";

        MCO_CUDA_CHECK(cudaFree(dX)); MCO_CUDA_CHECK(cudaFree(dW)); MCO_CUDA_CHECK(cudaFree(dW_dq));
        MCO_CUDA_CHECK(cudaFree(dQW)); MCO_CUDA_CHECK(cudaFree(dS)); MCO_CUDA_CHECK(cudaFree(dY));
        MCO_CUDA_CHECK(cudaFree(dRef));
    }

    js << "\n  ]\n}\n";
    if (!out_json.empty()) {
        std::ofstream ofs(out_json);
        ofs << js.str();
    }
    MCO_CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
