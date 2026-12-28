#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <limits>

#include "mco/common.cuh"
#include "mco/hgemm.cuh"
#include "mco/kernels.cuh"

namespace {

at::Tensor smoke_add_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "smoke_add: inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "smoke_add: inputs must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "smoke_add: inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "smoke_add: input shapes must match");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "smoke_add: inputs must be contiguous");

    auto out = at::empty_like(a);
    const int64_t n = a.numel();
    if (n > 0) {
        c10::cuda::CUDAGuard device_guard(a.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
        mco::launch_smoke_add_f32(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n, stream);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

at::Tensor hgemm_cuda(const at::Tensor& a, const at::Tensor& b, int64_t version) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "hgemm: inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "hgemm: inputs must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "hgemm: inputs must be 2D matrices");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "hgemm: input dtypes must match");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "hgemm: inputs must be contiguous");
    TORCH_CHECK(a.size(1) == b.size(0), "hgemm: inner dimension K mismatch");
    TORCH_CHECK(version >= 0 && version <= 5, "hgemm: version must be in [0, 5]");
    TORCH_CHECK(a.size(0) <= std::numeric_limits<int>::max() &&
                a.size(1) <= std::numeric_limits<int>::max() &&
                b.size(1) <= std::numeric_limits<int>::max(),
                "hgemm: dimensions exceed int32 limit");

    const int M = static_cast<int>(a.size(0));
    const int K = static_cast<int>(a.size(1));
    const int N = static_cast<int>(b.size(1));
    auto out = at::empty({M, N}, a.options());
    if (M == 0 || N == 0 || K == 0) return out.zero_();

    c10::cuda::CUDAGuard device_guard(a.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();

    if (a.scalar_type() == at::kHalf) {
        mco::launch_hgemm_fp16(
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            M, N, K, static_cast<mco::HgemmVersion>(version), stream);
    } else if (a.scalar_type() == at::kBFloat16) {
        TORCH_CHECK(version == 5, "hgemm: bfloat16 currently supports version=5");
        mco::launch_hgemm_bf16(
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, N, K, stream);
    } else {
        TORCH_CHECK(false, "hgemm: dtype must be float16 or bfloat16");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

TORCH_LIBRARY(mini_cuda_ops, m) {
    m.def("smoke_add(Tensor a, Tensor b) -> Tensor");
    m.def("hgemm(Tensor a, Tensor b, int version=5) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_cuda_ops, CUDA, m) {
    m.impl("smoke_add", &smoke_add_cuda);
    m.impl("hgemm", &hgemm_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "mini-cuda-ops PyTorch C++/CUDA extension";
}
