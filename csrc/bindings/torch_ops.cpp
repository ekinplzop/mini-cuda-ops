#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <limits>
#include <optional>
#include <tuple>

#include "mco/common.cuh"
#include "mco/fused.cuh"
#include "mco/hgemm.cuh"
#include "mco/kernels.cuh"
#include "mco/quant.cuh"

namespace {

at::Tensor smoke_add_cuda(const at::Tensor& a, const at::Tensor& b) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "smoke_add: inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "smoke_add: inputs must be on the same CUDA device");
    TORCH_CHECK(a.scalar_type() == at::kFloat && b.scalar_type() == at::kFloat, "smoke_add: float32 required");
    TORCH_CHECK(a.sizes() == b.sizes(), "smoke_add: shape mismatch");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "smoke_add: contiguous required");
    auto out = at::empty_like(a);
    const int64_t n = a.numel();
    if (n > 0) {
        c10::cuda::CUDAGuard guard(a.device());
        cudaStream_t s = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
        mco::launch_smoke_add_f32(a.data_ptr<float>(), b.data_ptr<float>(), out.data_ptr<float>(), n, s);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return out;
}

at::Tensor hgemm_cuda(const at::Tensor& a, const at::Tensor& b, int64_t version) {
    TORCH_CHECK(a.is_cuda() && b.is_cuda(), "hgemm: inputs must be CUDA tensors");
    TORCH_CHECK(a.device() == b.device(), "hgemm: inputs must be on the same CUDA device");
    TORCH_CHECK(a.dim() == 2 && b.dim() == 2, "hgemm: 2D matrices required");
    TORCH_CHECK(a.scalar_type() == b.scalar_type(), "hgemm: dtype mismatch");
    TORCH_CHECK(a.is_contiguous() && b.is_contiguous(), "hgemm: contiguous required");
    TORCH_CHECK(a.size(1) == b.size(0), "hgemm: K mismatch");
    TORCH_CHECK(version >= 0 && version <= 5, "hgemm: version must be in [0, 5]");
    TORCH_CHECK(a.size(0) <= std::numeric_limits<int>::max() &&
                a.size(1) <= std::numeric_limits<int>::max() &&
                b.size(1) <= std::numeric_limits<int>::max(), "hgemm: dim exceeds int32");

    const int M = static_cast<int>(a.size(0)), K = static_cast<int>(a.size(1)), N = static_cast<int>(b.size(1));
    auto out = at::empty({M, N}, a.options());
    if (M == 0 || N == 0 || K == 0) return out.zero_();
    c10::cuda::CUDAGuard guard(a.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(a.get_device()).stream();
    if (a.scalar_type() == at::kHalf) {
        mco::launch_hgemm_fp16(
            reinterpret_cast<const __half*>(a.data_ptr<at::Half>()),
            reinterpret_cast<const __half*>(b.data_ptr<at::Half>()),
            reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
            M, N, K, static_cast<mco::HgemmVersion>(version), s);
    } else if (a.scalar_type() == at::kBFloat16) {
        TORCH_CHECK(version == 5, "hgemm: bfloat16 supports version=5");
        mco::launch_hgemm_bf16(
            reinterpret_cast<const __nv_bfloat16*>(a.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(b.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            M, N, K, s);
    } else {
        TORCH_CHECK(false, "hgemm: float16 or bfloat16 required");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<at::Tensor, at::Tensor> w4a16_pack_cuda(const at::Tensor& weight) {
    TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kHalf, "w4a16_pack: CUDA float16 required");
    TORCH_CHECK(weight.dim() == 2 && weight.is_contiguous(), "w4a16_pack: contiguous 2D required");
    const int64_t N = weight.size(0), K = weight.size(1);
    TORCH_CHECK(K > 0 && (K % mco::kW4A16GroupSize) == 0, "w4a16_pack: K must be positive multiple of 128");
    auto qweight = at::empty({N, K / 8}, weight.options().dtype(at::kInt));
    auto scales = at::empty({N, K / mco::kW4A16GroupSize}, weight.options().dtype(at::kHalf));
    c10::cuda::CUDAGuard guard(weight.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(weight.get_device()).stream();
    mco::launch_w4a16_pack(
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<uint32_t*>(qweight.data_ptr<int32_t>()),
        reinterpret_cast<__half*>(scales.data_ptr<at::Half>()),
        static_cast<int>(N), static_cast<int>(K), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(qweight, scales);
}

at::Tensor w4a16_dequant_cuda(const at::Tensor& qweight, const at::Tensor& scales) {
    TORCH_CHECK(qweight.is_cuda() && scales.is_cuda(), "w4a16_dequant: CUDA required");
    TORCH_CHECK(qweight.device() == scales.device(), "w4a16_dequant: device mismatch");
    TORCH_CHECK(qweight.scalar_type() == at::kInt && scales.scalar_type() == at::kHalf, "w4a16_dequant: dtype mismatch");
    TORCH_CHECK(qweight.is_contiguous() && scales.is_contiguous(), "w4a16_dequant: contiguous required");
    const int64_t N = qweight.size(0), K = qweight.size(1) * 8;
    TORCH_CHECK(K % mco::kW4A16GroupSize == 0 && scales.size(0) == N && scales.size(1) == K / mco::kW4A16GroupSize,
                "w4a16_dequant: shape mismatch");
    auto out = at::empty({N, K}, scales.options());
    c10::cuda::CUDAGuard guard(qweight.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(qweight.get_device()).stream();
    mco::launch_w4a16_dequant(
        reinterpret_cast<const uint32_t*>(qweight.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(N), static_cast<int>(K), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor w4a16_gemv_cuda(const at::Tensor& x, const at::Tensor& qweight, const at::Tensor& scales,
                           const std::optional<at::Tensor>& bias) {
    TORCH_CHECK(x.is_cuda() && qweight.is_cuda() && scales.is_cuda(), "w4a16_gemv: CUDA required");
    TORCH_CHECK(x.device() == qweight.device() && x.device() == scales.device(), "w4a16_gemv: device mismatch");
    TORCH_CHECK(x.scalar_type() == at::kHalf && qweight.scalar_type() == at::kInt && scales.scalar_type() == at::kHalf,
                "w4a16_gemv: dtype mismatch");
    TORCH_CHECK(x.is_contiguous() && qweight.is_contiguous() && scales.is_contiguous(), "w4a16_gemv: contiguous");
    const int64_t K = x.size(-1), N = qweight.size(0);
    const int64_t M = x.numel() / (K > 0 ? K : 1);
    TORCH_CHECK(M >= 1 && M <= 8, "w4a16_gemv: M must be in [1, 8] (use dequant+hgemm for M>8)");
    TORCH_CHECK(K > 0 && K == qweight.size(1) * 8 && (K % mco::kW4A16GroupSize) == 0, "w4a16_gemv: K mismatch");
    TORCH_CHECK(scales.size(0) == N && scales.size(1) == K / mco::kW4A16GroupSize, "w4a16_gemv: scales mismatch");
    const __half* bias_ptr = nullptr;
    if (bias.has_value() && bias.value().defined()) {
        TORCH_CHECK(bias->is_cuda() && bias->device() == x.device() && bias->scalar_type() == at::kHalf &&
                    bias->is_contiguous() && bias->numel() == N, "w4a16_gemv: invalid bias");
        bias_ptr = reinterpret_cast<const __half*>(bias->data_ptr<at::Half>());
    }
    auto out_sizes = x.sizes().vec();
    out_sizes.back() = N;
    auto out = at::empty(out_sizes, x.options());
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    mco::launch_w4a16_gemv(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(qweight.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(M), static_cast<int>(N), static_cast<int>(K), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

at::Tensor rms_norm_cuda(const at::Tensor& x, const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.is_cuda() && weight.is_cuda() && x.device() == weight.device(), "rms_norm: same CUDA device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf, "rms_norm: float16 required");
    TORCH_CHECK(x.is_contiguous() && weight.is_contiguous(), "rms_norm: contiguous required");
    const int64_t hidden = x.size(-1);
    TORCH_CHECK(weight.numel() == hidden, "rms_norm: hidden mismatch");
    auto out = at::empty_like(x);
    if (x.numel() == 0) return out;
    const int rows = static_cast<int>(x.numel() / hidden);
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    mco::launch_rms_norm(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        rows, static_cast<int>(hidden), static_cast<float>(eps), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::tuple<at::Tensor, at::Tensor> fused_add_rms_norm_cuda(const at::Tensor& x, const at::Tensor& residual,
                                                           const at::Tensor& weight, double eps) {
    TORCH_CHECK(x.is_cuda() && residual.is_cuda() && weight.is_cuda(), "fused_add_rms_norm: CUDA required");
    TORCH_CHECK(x.device() == residual.device() && x.device() == weight.device(), "fused_add_rms_norm: device");
    TORCH_CHECK(x.scalar_type() == at::kHalf && residual.scalar_type() == at::kHalf && weight.scalar_type() == at::kHalf,
                "fused_add_rms_norm: float16 required");
    TORCH_CHECK(x.sizes() == residual.sizes() && x.is_contiguous() && residual.is_contiguous() && weight.is_contiguous(),
                "fused_add_rms_norm: shape/contiguous mismatch");
    const int64_t hidden = x.size(-1);
    TORCH_CHECK(weight.numel() == hidden, "fused_add_rms_norm: hidden mismatch");
    auto norm_out = at::empty_like(x);
    auto res_out = at::empty_like(x);
    if (x.numel() == 0) return std::make_tuple(norm_out, res_out);
    const int rows = static_cast<int>(x.numel() / hidden);
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    mco::launch_fused_add_rms_norm(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(residual.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(res_out.data_ptr<at::Half>()),
        rows, static_cast<int>(hidden), static_cast<float>(eps), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(norm_out, res_out);
}

std::tuple<at::Tensor, at::Tensor> fused_rope_cuda(const at::Tensor& q, const at::Tensor& k,
                                                   const at::Tensor& cos_cache, const at::Tensor& sin_cache,
                                                   const at::Tensor& positions) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && cos_cache.is_cuda() && sin_cache.is_cuda() && positions.is_cuda(),
                "fused_rope: all tensors must be CUDA");
    TORCH_CHECK(q.device() == k.device() && q.device() == cos_cache.device() &&
                q.device() == sin_cache.device() && q.device() == positions.device(), "fused_rope: device mismatch");
    TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                cos_cache.scalar_type() == at::kFloat && sin_cache.scalar_type() == at::kFloat &&
                positions.scalar_type() == at::kInt, "fused_rope: dtype mismatch");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && q.is_contiguous() && k.is_contiguous() &&
                cos_cache.is_contiguous() && sin_cache.is_contiguous() && positions.is_contiguous(),
                "fused_rope: shape/contiguous mismatch");
    auto q_out = q.clone();
    auto k_out = k.clone();
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    mco::launch_fused_rope(
        reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_out.data_ptr<at::Half>()),
        cos_cache.data_ptr<float>(), sin_cache.data_ptr<float>(), positions.data_ptr<int32_t>(),
        static_cast<int>(q.size(0)), static_cast<int>(q.size(1)), static_cast<int>(k.size(1)),
        static_cast<int>(q.size(2)), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(q_out, k_out);
}

void kv_cache_update_cuda(const at::Tensor& k_new, const at::Tensor& v_new,
                          at::Tensor& k_cache, at::Tensor& v_cache,
                          const std::optional<at::Tensor>& attn_mask,
                          const at::Tensor& pos_gpu) {
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && pos_gpu.is_cuda(),
                "kv_cache_update: CUDA required");
    TORCH_CHECK(k_new.is_contiguous() && v_new.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(),
                "kv_cache_update: contiguous required");
    TORCH_CHECK(pos_gpu.scalar_type() == at::kInt && pos_gpu.numel() == 1, "kv_cache_update: pos_gpu must be int32[1]");
    __half* mask_ptr = nullptr;
    if (attn_mask.has_value() && attn_mask.value().defined()) {
        mask_ptr = reinterpret_cast<__half*>(attn_mask->data_ptr<at::Half>());
    }
    c10::cuda::CUDAGuard guard(k_new.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(k_new.get_device()).stream();
    mco::launch_kv_cache_update(
        reinterpret_cast<const __half*>(k_new.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_new.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_cache.data_ptr<at::Half>()),
        mask_ptr, pos_gpu.data_ptr<int32_t>(),
        static_cast<int>(k_cache.size(1)), static_cast<int>(k_cache.size(2)), static_cast<int>(k_cache.size(3)), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor fused_swiglu_cuda(const at::Tensor& gate, const at::Tensor& up) {
    TORCH_CHECK(gate.is_cuda() && up.is_cuda() && gate.device() == up.device(), "fused_swiglu: same CUDA device");
    TORCH_CHECK(gate.scalar_type() == at::kHalf && up.scalar_type() == at::kHalf, "fused_swiglu: float16 required");
    TORCH_CHECK(gate.sizes() == up.sizes() && gate.is_contiguous() && up.is_contiguous(), "fused_swiglu: shape");
    auto out = at::empty_like(gate);
    if (gate.numel() == 0) return out;
    c10::cuda::CUDAGuard guard(gate.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(gate.get_device()).stream();
    mco::launch_fused_swiglu(
        reinterpret_cast<const __half*>(gate.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(up.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        gate.numel(), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace

TORCH_LIBRARY(mini_cuda_ops, m) {
    m.def("smoke_add(Tensor a, Tensor b) -> Tensor");
    m.def("hgemm(Tensor a, Tensor b, int version=5) -> Tensor");
    m.def("w4a16_pack(Tensor weight) -> (Tensor, Tensor)");
    m.def("w4a16_dequant(Tensor qweight, Tensor scales) -> Tensor");
    m.def("w4a16_gemv(Tensor x, Tensor qweight, Tensor scales, Tensor? bias=None) -> Tensor");
    m.def("rms_norm(Tensor x, Tensor weight, float eps=1e-6) -> Tensor");
    m.def("fused_add_rms_norm(Tensor x, Tensor residual, Tensor weight, float eps=1e-6) -> (Tensor, Tensor)");
    m.def("fused_rope(Tensor q, Tensor k, Tensor cos_cache, Tensor sin_cache, Tensor positions) -> (Tensor, Tensor)");
    m.def("kv_cache_update(Tensor k_new, Tensor v_new, Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor(c!)? attn_mask, Tensor pos_gpu) -> ()");
    m.def("fused_swiglu(Tensor gate, Tensor up) -> Tensor");
}

TORCH_LIBRARY_IMPL(mini_cuda_ops, CUDA, m) {
    m.impl("smoke_add", &smoke_add_cuda);
    m.impl("hgemm", &hgemm_cuda);
    m.impl("w4a16_pack", &w4a16_pack_cuda);
    m.impl("w4a16_dequant", &w4a16_dequant_cuda);
    m.impl("w4a16_gemv", &w4a16_gemv_cuda);
    m.impl("rms_norm", &rms_norm_cuda);
    m.impl("fused_add_rms_norm", &fused_add_rms_norm_cuda);
    m.impl("fused_rope", &fused_rope_cuda);
    m.impl("kv_cache_update", &kv_cache_update_cuda);
    m.impl("fused_swiglu", &fused_swiglu_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "mini-cuda-ops PyTorch C++/CUDA extension";
}
