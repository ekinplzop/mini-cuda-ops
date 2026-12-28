#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "mco/common.cuh"
#include "mco/kernels.cuh"

namespace {

at::Tensor smoke_add_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "smoke_add: inputs must be CUDA tensors");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat,
                "smoke_add: inputs must be float32");
    TORCH_CHECK(a.sizes() == b.sizes(), "smoke_add: input shapes must match");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "smoke_add: inputs must be contiguous");

    auto out = at::empty_like(a);
    const int64_t n = a.numel();
    if (n > 0) {
        c10::cuda::CUDAGuard device_guard(a.device());
        cudaStream_t stream = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
        mco::launch_smoke_add_f32(
            a.data_ptr<float>(),
            b.data_ptr<float>(),
            out.data_ptr<float>(),
            n,
            stream);
        TORCH_CHECK(cudaGetLastError() == cudaSuccess, "smoke_add CUDA launch failed");
    }
    return out;
}

}  // namespace

TORCH_LIBRARY(mini_cuda_ops, m) {
    m.def("smoke_add(Tensor a, Tensor b) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_cuda_ops, CUDA, m) {
    m.impl("smoke_add", &smoke_add_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "mini-cuda-ops PyTorch C++/CUDA extension";
}
