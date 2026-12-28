#include "mco/bench_timer.cuh"
#include "mco/common.cuh"
#include "mco/hgemm.cuh"

#include <cublas_v2.h>
#include <cuda_bf16.h>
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
            std::fprintf(stderr, "[MCO CUBLAS ERROR] %s:%d: status %d in `%s`\n",     \
                         __FILE__, __LINE__, static_cast<int>(st__), #expr);          \
            std::exit(EXIT_FAILURE);                                                  \
        }                                                                             \
    } while (0)

namespace {

struct Shape { int M; int N; int K; const char* label; };
struct ErrorStats { double rel_l2 = 0.0; double max_abs = 0.0; };

template <typename T> ErrorStats compare_with_ref(const std::vector<T>& out, const std::vector<T>& ref);

template <>
ErrorStats compare_with_ref<__half>(const std::vector<__half>& out, const std::vector<__half>& ref) {
    double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double o = static_cast<double>(__half2float(out[i]));
        const double r = static_cast<double>(__half2float(ref[i]));
        if (!std::isfinite(o) || !std::isfinite(r)) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        const double d = std::abs(o - r);
        diff_sq += d * d; ref_sq += r * r;
        if (d > max_abs) max_abs = d;
    }
    return {ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq), max_abs};
}

template <>
ErrorStats compare_with_ref<__nv_bfloat16>(const std::vector<__nv_bfloat16>& out,
                                           const std::vector<__nv_bfloat16>& ref) {
    double diff_sq = 0.0, ref_sq = 0.0, max_abs = 0.0;
    for (size_t i = 0; i < out.size(); ++i) {
        const double o = static_cast<double>(__bfloat162float(out[i]));
        const double r = static_cast<double>(__bfloat162float(ref[i]));
        if (!std::isfinite(o) || !std::isfinite(r)) return {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::infinity()};
        const double d = std::abs(o - r);
        diff_sq += d * d; ref_sq += r * r;
        if (d > max_abs) max_abs = d;
    }
    return {ref_sq > 0.0 ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq), max_abs};
}

double calc_tflops(int M, int N, int K, double median_ms) {
    return (2.0 * M * N * K) / (median_ms * 1.0e-3) / 1.0e12;
}

void run_cublas_fp16(cublasHandle_t h, const __half* A, const __half* B, __half* C, int M, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    MCO_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                  B, CUDA_R_16F, N, A, CUDA_R_16F, K, &beta,
                                  C, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

void run_cublas_bf16(cublasHandle_t h, const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C,
                     int M, int N, int K) {
    const float alpha = 1.0f, beta = 0.0f;
    MCO_CUBLAS_CHECK(cublasGemmEx(h, CUBLAS_OP_N, CUBLAS_OP_N, N, M, K, &alpha,
                                  B, CUDA_R_16BF, N, A, CUDA_R_16BF, K, &beta,
                                  C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

struct Config {
    std::string single_version;
    int m = 4096, n = 4096, k = 4096;
    int warmup = 5, iters = 20;
    bool flush_l2 = true;
    int v5_cfg = 0;
    bool tune_v5 = false;
    std::string output_json;
};

Config parse_args(int argc, char** argv) {
    Config cfg;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--single-version") == 0 && i + 1 < argc) cfg.single_version = argv[++i];
        else if (std::strcmp(argv[i], "--m") == 0 && i + 1 < argc) cfg.m = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--n") == 0 && i + 1 < argc) cfg.n = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--k") == 0 && i + 1 < argc) cfg.k = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) cfg.warmup = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) cfg.iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--no-flush") == 0) cfg.flush_l2 = false;
        else if (std::strcmp(argv[i], "--v5-cfg") == 0 && i + 1 < argc) cfg.v5_cfg = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--tune-v5") == 0) cfg.tune_v5 = true;
        else if (std::strcmp(argv[i], "--output") == 0 && i + 1 < argc) cfg.output_json = argv[++i];
    }
    return cfg;
}

template <typename T> void fill_random(std::vector<T>& v, std::mt19937& g, float s);
template <> void fill_random<__half>(std::vector<__half>& v, std::mt19937& g, float s) {
    std::uniform_real_distribution<float> d(-s, s); for (auto& x : v) x = __float2half_rn(d(g));
}
template <> void fill_random<__nv_bfloat16>(std::vector<__nv_bfloat16>& v, std::mt19937& g, float s) {
    std::uniform_real_distribution<float> d(-s, s); for (auto& x : v) x = __float2bfloat16_rn(d(g));
}

}  // namespace

int main(int argc, char** argv) {
    const Config cfg = parse_args(argc, argv);
    const mco::DeviceInfo info = mco::query_device_info(0);
    mco::print_device_info(info);

    cublasHandle_t handle{};
    MCO_CUBLAS_CHECK(cublasCreate(&handle));
    std::mt19937 gen(42);

    if (!cfg.single_version.empty()) {
        const int M = cfg.m, N = cfg.n, K = cfg.k;
        const float scale = 0.5f / std::sqrt(static_cast<float>(K) / 16.0f);
        std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
        fill_random(hA, gen, scale); fill_random(hB, gen, scale);
        __half *dA = nullptr, *dB = nullptr, *dC = nullptr;
        MCO_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
        MCO_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));
        auto launch = [&]() {
            if (cfg.single_version == "v0") mco::launch_hgemm_v0_naive(dA, dB, dC, M, N, K, nullptr);
            else if (cfg.single_version == "v1") mco::launch_hgemm_v1_smem_tile(dA, dB, dC, M, N, K, nullptr);
            else if (cfg.single_version == "v2") mco::launch_hgemm_v2_vec4_reg_tile(dA, dB, dC, M, N, K, nullptr);
            else if (cfg.single_version == "v3") mco::launch_hgemm_v3_swizzle(dA, dB, dC, M, N, K, nullptr);
            else if (cfg.single_version == "v4") mco::launch_hgemm_v4_cp_async(dA, dB, dC, M, N, K, nullptr);
            else if (cfg.single_version == "v5") mco::launch_hgemm_v5_mma_sync_fp16_cfg(dA, dB, dC, M, N, K, cfg.v5_cfg, nullptr);
            else if (cfg.single_version == "cublas") run_cublas_fp16(handle, dA, dB, dC, M, N, K);
            else { std::fprintf(stderr, "Unknown version: %s\n", cfg.single_version.c_str()); std::exit(1); }
        };
        const auto res = mco::benchmark_kernel(launch, cfg.warmup, cfg.iters, cfg.flush_l2);
        MCO_CUDA_CHECK(cudaGetLastError());
        std::printf("Single [%s] %dx%dx%d: %.4f ms | %.2f TFLOPS\n",
                    cfg.single_version.c_str(), M, N, K, res.median_ms, calc_tflops(M, N, K, res.median_ms));
        MCO_CUDA_CHECK(cudaFree(dA)); MCO_CUDA_CHECK(cudaFree(dB)); MCO_CUDA_CHECK(cudaFree(dC));
        MCO_CUBLAS_CHECK(cublasDestroy(handle));
        return 0;
    }

    if (cfg.tune_v5) {
        const int M = cfg.m, N = cfg.n, K = cfg.k;
        const float scale = 0.5f / std::sqrt(static_cast<float>(K) / 16.0f);
        std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
        fill_random(hA, gen, scale); fill_random(hB, gen, scale);
        __half *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr;
        MCO_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
        MCO_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));
        run_cublas_fp16(handle, dA, dB, dRef, M, N, K);
        const auto r_cb = mco::benchmark_kernel([&]() { run_cublas_fp16(handle, dA, dB, dRef, M, N, K); }, 10, 30, true);
        const double tf_cb = calc_tflops(M, N, K, r_cb.median_ms);
        std::vector<__half> hRef(static_cast<size_t>(M) * N), hOut(static_cast<size_t>(M) * N);
        MCO_CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        std::printf("\n=== v5 Tile Config Sweep (%dx%dx%d FP16, cuBLAS=%.2f TFLOPS) ===\n", M, N, K, tf_cb);
        const char* names[4] = {"auto", "128x128x32_s3", "128x256x32_s3", "128x128x32_s4"};
        for (int c = 1; c <= 3; ++c) {
            MCO_CUDA_CHECK(cudaMemset(dC, 0xFF, static_cast<size_t>(M) * N * sizeof(__half)));
            const auto r = mco::benchmark_kernel(
                [&]() { mco::launch_hgemm_v5_mma_sync_fp16_cfg(dA, dB, dC, M, N, K, c, nullptr); }, 10, 30, true);
            MCO_CUDA_CHECK(cudaMemcpy(hOut.data(), dC, hOut.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const auto err = compare_with_ref(hOut, hRef);
            const double tf = calc_tflops(M, N, K, r.median_ms);
            std::printf("cfg=%d (%-14s): %.4f ms | %6.2f TFLOPS | %5.1f%% cuBLAS | rel_l2=%.2e max_abs=%.2e\n",
                        c, names[c], r.median_ms, tf, 100.0 * tf / tf_cb, err.rel_l2, err.max_abs);
        }
        MCO_CUDA_CHECK(cudaFree(dA)); MCO_CUDA_CHECK(cudaFree(dB)); MCO_CUDA_CHECK(cudaFree(dC)); MCO_CUDA_CHECK(cudaFree(dRef));
        MCO_CUBLAS_CHECK(cublasDestroy(handle));
        return 0;
    }

    const std::vector<Shape> shapes = {
        {1024, 1024, 1024, "square_1024"},
        {2048, 2048, 2048, "square_2048"},
        {4096, 4096, 4096, "square_4096"},
        {1024, 3584, 3584, "qwen7b_qo_prefill"},
        {1024, 18944, 3584, "qwen7b_mlp_prefill"},
    };

    std::ostringstream json;
    json << "{\n  \"device\": \"" << info.name << "\",\n  \"compute_capability\": \"sm_"
         << info.major << info.minor << "\",\n  \"fp16_results\": [\n";
    bool first_json = true;

    for (const auto& s : shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const float scale = 0.5f / std::sqrt(static_cast<float>(K) / 16.0f);
        std::vector<__half> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
        fill_random(hA, gen, scale); fill_random(hB, gen, scale);
        __half *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr;
        MCO_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__half)));
        MCO_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__half), cudaMemcpyHostToDevice));
        MCO_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__half), cudaMemcpyHostToDevice));

        run_cublas_fp16(handle, dA, dB, dRef, M, N, K);
        MCO_CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__half> hRef(static_cast<size_t>(M) * N), hOut(static_cast<size_t>(M) * N);
        MCO_CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        const auto r_cb = mco::benchmark_kernel([&]() { run_cublas_fp16(handle, dA, dB, dRef, M, N, K); }, 10, 30, true);
        const double tf_cb = calc_tflops(M, N, K, r_cb.median_ms);

        std::printf("\n=== FP16 %s (%dx%dx%d) ===\n", s.label, M, N, K);
        std::printf("%-18s %10s %10s %10s %11s %11s %6s\n", "Version", "Median ms", "TFLOPS", "% cuBLAS", "Rel L2", "Max Abs", "Pass");
        std::printf("%-18s %10.4f %10.2f %9.1f%% %11s %11s %6s\n", "cublas_fp16", r_cb.median_ms, tf_cb, 100.0, "-", "-", "REF");
        if (!first_json) json << ",\n";
        first_json = false;
        json << "    {\"shape\": \"" << s.label << "\", \"M\": " << M << ", \"N\": " << N << ", \"K\": " << K
             << ", \"version\": \"cublas_fp16\", \"median_ms\": " << r_cb.median_ms
             << ", \"tflops\": " << tf_cb << ", \"pct_cublas\": 100.0, \"rel_l2\": 0.0, \"max_abs\": 0.0}";

        std::vector<mco::HgemmVersion> versions;
        if (M == 4096 || (M == 1024 && N == 1024)) {
            versions = {mco::HgemmVersion::V0_Naive, mco::HgemmVersion::V1_SmemTile, mco::HgemmVersion::V2_Vec4RegTile,
                        mco::HgemmVersion::V3_Swizzle, mco::HgemmVersion::V4_CpAsync, mco::HgemmVersion::V5_MmaSync};
        } else {
            versions = {mco::HgemmVersion::V3_Swizzle, mco::HgemmVersion::V4_CpAsync, mco::HgemmVersion::V5_MmaSync};
        }
        for (auto v : versions) {
            const bool is_slow = (v == mco::HgemmVersion::V0_Naive || v == mco::HgemmVersion::V1_SmemTile) && M >= 4096;
            MCO_CUDA_CHECK(cudaMemset(dC, 0xFF, static_cast<size_t>(M) * N * sizeof(__half)));
            const auto r = mco::benchmark_kernel(
                [&]() { mco::launch_hgemm_fp16(dA, dB, dC, M, N, K, v, nullptr); }, is_slow ? 1 : 10, is_slow ? 3 : 30, true);
            MCO_CUDA_CHECK(cudaGetLastError());
            MCO_CUDA_CHECK(cudaMemcpy(hOut.data(), dC, hOut.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            const auto err = compare_with_ref(hOut, hRef);
            const double tf = calc_tflops(M, N, K, r.median_ms);
            const double pct = 100.0 * tf / tf_cb;
            const bool ok = (err.rel_l2 < 1.0e-3) && (err.max_abs < 1.0e-2);
            std::printf("%-18s %10.4f %10.2f %9.1f%% %11.2e %11.2e %6s\n",
                        mco::hgemm_version_name(v), r.median_ms, tf, pct, err.rel_l2, err.max_abs, ok ? "PASS" : "FAIL");
            json << ",\n    {\"shape\": \"" << s.label << "\", \"M\": " << M << ", \"N\": " << N << ", \"K\": " << K
                 << ", \"version\": \"" << mco::hgemm_version_name(v) << "\", \"median_ms\": " << r.median_ms
                 << ", \"tflops\": " << tf << ", \"pct_cublas\": " << pct
                 << ", \"rel_l2\": " << err.rel_l2 << ", \"max_abs\": " << err.max_abs
                 << ", \"pass\": " << (ok ? "true" : "false") << "}";
        }
        MCO_CUDA_CHECK(cudaFree(dA)); MCO_CUDA_CHECK(cudaFree(dB)); MCO_CUDA_CHECK(cudaFree(dC)); MCO_CUDA_CHECK(cudaFree(dRef));
    }

    json << "\n  ],\n  \"bf16_results\": [\n";
    const std::vector<Shape> bf16_shapes = {{4096, 4096, 4096, "square_4096"}, {1024, 18944, 3584, "qwen7b_mlp_prefill"}};
    bool first_bf16 = true;
    for (const auto& s : bf16_shapes) {
        const int M = s.M, N = s.N, K = s.K;
        const float scale = 0.5f / std::sqrt(static_cast<float>(K) / 16.0f);
        std::vector<__nv_bfloat16> hA(static_cast<size_t>(M) * K), hB(static_cast<size_t>(K) * N);
        fill_random(hA, gen, scale); fill_random(hB, gen, scale);
        __nv_bfloat16 *dA = nullptr, *dB = nullptr, *dC = nullptr, *dRef = nullptr;
        MCO_CUDA_CHECK(cudaMalloc(&dA, hA.size() * sizeof(__nv_bfloat16)));
        MCO_CUDA_CHECK(cudaMalloc(&dB, hB.size() * sizeof(__nv_bfloat16)));
        MCO_CUDA_CHECK(cudaMalloc(&dC, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        MCO_CUDA_CHECK(cudaMalloc(&dRef, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        MCO_CUDA_CHECK(cudaMemcpy(dA, hA.data(), hA.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        MCO_CUDA_CHECK(cudaMemcpy(dB, hB.data(), hB.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        run_cublas_bf16(handle, dA, dB, dRef, M, N, K);
        std::vector<__nv_bfloat16> hRef(static_cast<size_t>(M) * N), hOut(static_cast<size_t>(M) * N);
        MCO_CUDA_CHECK(cudaMemcpy(hRef.data(), dRef, hRef.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto r_cb = mco::benchmark_kernel([&]() { run_cublas_bf16(handle, dA, dB, dRef, M, N, K); }, 10, 30, true);
        MCO_CUDA_CHECK(cudaMemset(dC, 0xFF, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        const auto r_v5 = mco::benchmark_kernel([&]() { mco::launch_hgemm_bf16(dA, dB, dC, M, N, K, nullptr); }, 10, 30, true);
        MCO_CUDA_CHECK(cudaGetLastError());
        MCO_CUDA_CHECK(cudaMemcpy(hOut.data(), dC, hOut.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const auto err = compare_with_ref(hOut, hRef);
        const double tf_cb = calc_tflops(M, N, K, r_cb.median_ms), tf_v5 = calc_tflops(M, N, K, r_v5.median_ms);
        const double pct = 100.0 * tf_v5 / tf_cb;
        const bool ok = (err.rel_l2 < 1.0e-2) && (err.max_abs < 5.0e-2);
        std::printf("\n=== BF16 %s (%dx%dx%d) ===\n", s.label, M, N, K);
        std::printf("%-18s %10s %10s %10s %11s %11s %6s\n", "Version", "Median ms", "TFLOPS", "% cuBLAS", "Rel L2", "Max Abs", "Pass");
        std::printf("%-18s %10.4f %10.2f %9.1f%% %11s %11s %6s\n", "cublas_bf16", r_cb.median_ms, tf_cb, 100.0, "-", "-", "REF");
        std::printf("%-18s %10.4f %10.2f %9.1f%% %11.2e %11.2e %6s\n", "v5_mma_sync_bf16", r_v5.median_ms, tf_v5, pct, err.rel_l2, err.max_abs, ok ? "PASS" : "FAIL");
        if (!first_bf16) json << ",\n";
        first_bf16 = false;
        json << "    {\"shape\": \"" << s.label << "\", \"M\": " << M << ", \"N\": " << N << ", \"K\": " << K
             << ", \"cublas_ms\": " << r_cb.median_ms << ", \"cublas_tflops\": " << tf_cb
             << ", \"v5_ms\": " << r_v5.median_ms << ", \"v5_tflops\": " << tf_v5
             << ", \"pct_cublas\": " << pct << ", \"rel_l2\": " << err.rel_l2
             << ", \"max_abs\": " << err.max_abs << ", \"pass\": " << (ok ? "true" : "false") << "}";
        MCO_CUDA_CHECK(cudaFree(dA)); MCO_CUDA_CHECK(cudaFree(dB)); MCO_CUDA_CHECK(cudaFree(dC)); MCO_CUDA_CHECK(cudaFree(dRef));
    }

    json << "\n  ]\n}\n";
    if (!cfg.output_json.empty()) {
        std::ofstream ofs(cfg.output_json);
        ofs << json.str();
    }
    MCO_CUBLAS_CHECK(cublasDestroy(handle));
    return 0;
}
