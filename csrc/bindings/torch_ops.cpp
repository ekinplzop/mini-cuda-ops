#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>

#include <cstdint>
#include <cmath>
#include <limits>
#include <optional>
#include <tuple>

#include "mco/attention.cuh"
#include "mco/common.cuh"
#include "mco/fused.cuh"
#include "mco/hgemm.cuh"
#include "mco/kernels.cuh"
#include "mco/quant.cuh"

namespace {

inline int checked_i32(int64_t x, const char* name) {
    TORCH_CHECK(x >= 0 && x <= std::numeric_limits<int>::max(), name, " exceeds INT32_MAX");
    return static_cast<int>(x);
}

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

    const int M = checked_i32(a.size(0), "hgemm M");
    const int K = checked_i32(a.size(1), "hgemm K");
    const int N = checked_i32(b.size(1), "hgemm N");
    if (version == 5) {
        const int64_t gm = (static_cast<int64_t>(M) + 127) / 128;
        const int64_t gn = (static_cast<int64_t>(N) + 127) / 128;
        TORCH_CHECK(gm * gn <= static_cast<int64_t>(std::numeric_limits<unsigned int>::max()),
                    "hgemm: grid size exceeds CUDA launch limit");
    }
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
        checked_i32(N, "w4a16_pack N"), checked_i32(K, "w4a16_pack K"), s);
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
    TORCH_CHECK((reinterpret_cast<uintptr_t>(qweight.data_ptr<int32_t>()) & 0xF) == 0,
                "w4a16_dequant: qweight must be 16B aligned");
    auto out = at::empty({N, K}, scales.options());
    c10::cuda::CUDAGuard guard(qweight.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(qweight.get_device()).stream();
    mco::launch_w4a16_dequant(
        reinterpret_cast<const uint32_t*>(qweight.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        checked_i32(N, "w4a16_dequant N"), checked_i32(K, "w4a16_dequant K"), s);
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
    TORCH_CHECK((reinterpret_cast<uintptr_t>(qweight.data_ptr<int32_t>()) & 0xF) == 0,
                "w4a16_gemv: qweight must be 16B aligned");
    at::Tensor x_aligned = ((reinterpret_cast<uintptr_t>(x.data_ptr<at::Half>()) & 0xF) == 0)
        ? x : x.clone(at::MemoryFormat::Contiguous);
    mco::launch_w4a16_gemv(
        reinterpret_cast<const __half*>(x_aligned.data_ptr<at::Half>()),
        reinterpret_cast<const uint32_t*>(qweight.data_ptr<int32_t>()),
        reinterpret_cast<const __half*>(scales.data_ptr<at::Half>()),
        bias_ptr,
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        checked_i32(M, "w4a16_gemv M"), checked_i32(N, "w4a16_gemv N"), checked_i32(K, "w4a16_gemv K"), s);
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
    const int rows = checked_i32(x.numel() / hidden, "rms_norm rows");
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    mco::launch_rms_norm(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        rows, checked_i32(hidden, "rms_norm hidden"), static_cast<float>(eps), s);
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
    const int rows = checked_i32(x.numel() / hidden, "rms_norm rows");
    c10::cuda::CUDAGuard guard(x.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(x.get_device()).stream();
    mco::launch_fused_add_rms_norm(
        reinterpret_cast<const __half*>(x.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(residual.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(weight.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(norm_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(res_out.data_ptr<at::Half>()),
        rows, checked_i32(hidden, "rms_norm hidden"), static_cast<float>(eps), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(norm_out, res_out);
}

std::tuple<at::Tensor, at::Tensor> fused_rope_cuda(const at::Tensor& q, const at::Tensor& k,
                                                   const at::Tensor& cos_cache, const at::Tensor& sin_cache,
                                                   const at::Tensor& positions) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && cos_cache.is_cuda() && sin_cache.is_cuda() && positions.is_cuda(),
                "fused_rope: all tensors must be CUDA");
    TORCH_CHECK(q.device() == k.device() && q.device() == cos_cache.device() &&
                q.device() == sin_cache.device() && q.device() == positions.device(),
                "fused_rope: device mismatch");
    TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf &&
                cos_cache.scalar_type() == at::kFloat && sin_cache.scalar_type() == at::kFloat &&
                positions.scalar_type() == at::kInt,
                "fused_rope: dtype mismatch");
    TORCH_CHECK(q.dim() == 3 && k.dim() == 3 && q.is_contiguous() && k.is_contiguous() &&
                cos_cache.dim() == 2 && sin_cache.dim() == 2 &&
                cos_cache.is_contiguous() && sin_cache.is_contiguous() && positions.is_contiguous(),
                "fused_rope: shape/contiguous mismatch");
    const int64_t num_tokens = q.size(0);
    const int64_t head_dim = q.size(2);
    TORCH_CHECK(k.size(0) == num_tokens && k.size(2) == head_dim, "fused_rope: q/k shape mismatch");
    TORCH_CHECK(head_dim > 0 && (head_dim % 2) == 0, "fused_rope: head_dim must be positive even");
    TORCH_CHECK(cos_cache.sizes() == sin_cache.sizes() && cos_cache.size(1) == head_dim / 2,
                "fused_rope: cos/sin cache shape mismatch");
    TORCH_CHECK(positions.numel() >= num_tokens, "fused_rope: positions too short");

    auto q_out = at::empty_like(q);
    auto k_out = at::empty_like(k);
    if (num_tokens == 0) return std::make_tuple(q_out, k_out);
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    mco::launch_fused_rope(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(q_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_out.data_ptr<at::Half>()),
        cos_cache.data_ptr<float>(), sin_cache.data_ptr<float>(), positions.data_ptr<int32_t>(),
        checked_i32(num_tokens, "fused_rope num_tokens"),
        checked_i32(q.size(1), "fused_rope num_q_heads"),
        checked_i32(k.size(1), "fused_rope num_kv_heads"),
        checked_i32(head_dim, "fused_rope head_dim"),
        checked_i32(cos_cache.size(0), "fused_rope max_seq"), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return std::make_tuple(q_out, k_out);
}

void kv_cache_update_cuda(const at::Tensor& k_new, const at::Tensor& v_new,
                          at::Tensor& k_cache, at::Tensor& v_cache,
                          const std::optional<at::Tensor>& attn_mask,
                          const at::Tensor& pos_gpu) {
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() && pos_gpu.is_cuda(),
                "kv_cache_update: CUDA required");
    TORCH_CHECK(k_new.device() == v_new.device() && k_new.device() == k_cache.device() &&
                k_new.device() == v_cache.device() && k_new.device() == pos_gpu.device(),
                "kv_cache_update: device mismatch");
    TORCH_CHECK(k_new.scalar_type() == at::kHalf && v_new.scalar_type() == at::kHalf &&
                k_cache.scalar_type() == at::kHalf && v_cache.scalar_type() == at::kHalf,
                "kv_cache_update: float16 required");
    TORCH_CHECK(k_new.is_contiguous() && v_new.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous(),
                "kv_cache_update: contiguous required");
    TORCH_CHECK(k_cache.dim() == 4 && k_cache.size(0) == 1 && v_cache.sizes() == k_cache.sizes(),
                "kv_cache_update: k_cache/v_cache must match [1, H_kv, max_seq, D]");
    const int64_t h_kv = k_cache.size(1);
    const int64_t max_seq = k_cache.size(2);
    const int64_t head_dim = k_cache.size(3);
    TORCH_CHECK(k_new.numel() == h_kv * head_dim && v_new.numel() == h_kv * head_dim,
                "kv_cache_update: k_new/v_new numel mismatch");
    TORCH_CHECK(pos_gpu.scalar_type() == at::kInt && pos_gpu.numel() == 1,
                "kv_cache_update: pos_gpu must be int32[1]");

    __half* mask_ptr = nullptr;
    if (attn_mask.has_value() && attn_mask.value().defined()) {
        const auto& m = attn_mask.value();
        TORCH_CHECK(m.is_cuda() && m.device() == k_new.device() && m.scalar_type() == at::kHalf &&
                    m.is_contiguous() && m.numel() >= max_seq,
                    "kv_cache_update: invalid attn_mask");
        mask_ptr = reinterpret_cast<__half*>(m.data_ptr<at::Half>());
    }
    c10::cuda::CUDAGuard guard(k_new.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(k_new.get_device()).stream();
    mco::launch_kv_cache_update(
        reinterpret_cast<const __half*>(k_new.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_new.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_cache.data_ptr<at::Half>()),
        mask_ptr, pos_gpu.data_ptr<int32_t>(),
        checked_i32(h_kv, "kv_cache_update h_kv"),
        checked_i32(max_seq, "kv_cache_update max_seq"),
        checked_i32(head_dim, "kv_cache_update head_dim"), s);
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


at::Tensor flash_attn_v2_cuda(const at::Tensor& q, const at::Tensor& k, const at::Tensor& v,
                              bool is_causal, std::optional<double> sm_scale) {
    TORCH_CHECK(q.is_cuda() && k.is_cuda() && v.is_cuda(), "flash_attn_v2: CUDA required");
    TORCH_CHECK(q.device() == k.device() && q.device() == v.device(), "flash_attn_v2: device mismatch");
    TORCH_CHECK(q.scalar_type() == at::kHalf && k.scalar_type() == at::kHalf && v.scalar_type() == at::kHalf,
                "flash_attn_v2: float16 required");
    TORCH_CHECK(q.is_contiguous() && k.is_contiguous() && v.is_contiguous(), "flash_attn_v2: contiguous required");
    TORCH_CHECK(q.dim() == 4 && k.dim() == 4 && v.dim() == 4, "flash_attn_v2: 4D [B, H, S, D] required");
    const int64_t B = q.size(0), H_q = q.size(1), S_q = q.size(2), D = q.size(3);
    const int64_t H_kv = k.size(1), S_k = k.size(2);
    TORCH_CHECK(k.size(0) == B && k.size(3) == D && v.sizes() == k.sizes(), "flash_attn_v2: Q/K/V shape mismatch");
    TORCH_CHECK(H_kv > 0 && H_q > 0 && (H_q % H_kv) == 0, "flash_attn_v2: H_q must be multiple of H_kv");
    TORCH_CHECK(D == 64 || D == 128, "flash_attn_v2: D must be 64 or 128");
    TORCH_CHECK(B <= std::numeric_limits<int>::max() && H_q <= std::numeric_limits<int>::max() &&
                H_kv <= std::numeric_limits<int>::max() && S_q <= std::numeric_limits<int>::max() &&
                S_k <= std::numeric_limits<int>::max() && D <= std::numeric_limits<int>::max(),
                "flash_attn_v2: dimension exceeds INT32_MAX");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(q.data_ptr<at::Half>()) & 0xF) == 0 &&
                (reinterpret_cast<uintptr_t>(k.data_ptr<at::Half>()) & 0xF) == 0 &&
                (reinterpret_cast<uintptr_t>(v.data_ptr<at::Half>()) & 0xF) == 0,
                "flash_attn_v2: Q/K/V must be 16B aligned");

    auto out = at::empty_like(q);
    if (B == 0 || S_q == 0 || S_k == 0) return out.zero_();
    const float scale = sm_scale.has_value()
        ? static_cast<float>(sm_scale.value())
        : (1.0f / std::sqrt(static_cast<float>(D)));
    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    mco::launch_flash_attn_v2(
        reinterpret_cast<const __half*>(q.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(S_q), static_cast<int>(S_k), static_cast<int>(D),
        scale, is_causal, s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

void paged_kv_cache_update_cuda(const at::Tensor& k_new, const at::Tensor& v_new,
                                at::Tensor& k_cache, at::Tensor& v_cache,
                                const at::Tensor& block_table, const at::Tensor& pos_gpu) {
    TORCH_CHECK(k_new.is_cuda() && v_new.is_cuda() && k_cache.is_cuda() &&
                v_cache.is_cuda() && block_table.is_cuda() && pos_gpu.is_cuda(),
                "paged_kv_cache_update: CUDA required");
    TORCH_CHECK(k_new.device() == v_new.device() && k_new.device() == k_cache.device() &&
                k_new.device() == v_cache.device() && k_new.device() == block_table.device() &&
                k_new.device() == pos_gpu.device(),
                "paged_kv_cache_update: device mismatch");
    TORCH_CHECK(k_new.scalar_type() == at::kHalf && v_new.scalar_type() == at::kHalf &&
                k_cache.scalar_type() == at::kHalf && v_cache.scalar_type() == at::kHalf &&
                block_table.scalar_type() == at::kInt && pos_gpu.scalar_type() == at::kInt,
                "paged_kv_cache_update: dtype mismatch");
    TORCH_CHECK(k_new.is_contiguous() && v_new.is_contiguous() && k_cache.is_contiguous() &&
                v_cache.is_contiguous() && block_table.is_contiguous() && pos_gpu.is_contiguous(),
                "paged_kv_cache_update: contiguous required");
    TORCH_CHECK(k_new.dim() == 3 && v_new.sizes() == k_new.sizes() &&
                k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes() && block_table.dim() == 2,
                "paged_kv_cache_update: shape dim mismatch");
    const int64_t B = k_new.size(0), H_kv = k_new.size(1), D = k_new.size(2);
    const int64_t num_blocks = k_cache.size(0), block_size = k_cache.size(2);
    const int64_t max_blocks_per_seq = block_table.size(1);
    TORCH_CHECK(k_cache.size(1) == H_kv && k_cache.size(3) == D && block_table.size(0) == B &&
                pos_gpu.numel() == B && block_size > 0,
                "paged_kv_cache_update: shape mismatch");
    TORCH_CHECK(B <= std::numeric_limits<int>::max() && H_kv <= std::numeric_limits<int>::max() &&
                num_blocks <= std::numeric_limits<int>::max() && max_blocks_per_seq <= std::numeric_limits<int>::max() &&
                block_size <= std::numeric_limits<int>::max() && D <= std::numeric_limits<int>::max(),
                "paged_kv_cache_update: dimension exceeds INT32_MAX");
    c10::cuda::CUDAGuard guard(k_new.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(k_new.get_device()).stream();
    mco::launch_paged_kv_cache_update(
        reinterpret_cast<const __half*>(k_new.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_new.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(v_cache.data_ptr<at::Half>()),
        block_table.data_ptr<int32_t>(), pos_gpu.data_ptr<int32_t>(),
        static_cast<int>(B), static_cast<int>(H_kv),
        static_cast<int>(num_blocks), static_cast<int>(max_blocks_per_seq),
        static_cast<int>(block_size), static_cast<int>(D), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

at::Tensor paged_decode_attn_cuda(const at::Tensor& q,
                                  const at::Tensor& k_cache,
                                  const at::Tensor& v_cache,
                                  const at::Tensor& block_table,
                                  const at::Tensor& context_lens,
                                  std::optional<double> sm_scale,
                                  int64_t num_splits) {
    TORCH_CHECK(q.is_cuda() && k_cache.is_cuda() && v_cache.is_cuda() &&
                block_table.is_cuda() && context_lens.is_cuda(),
                "paged_decode_attn: CUDA required");
    TORCH_CHECK(q.device() == k_cache.device() && q.device() == v_cache.device() &&
                q.device() == block_table.device() && q.device() == context_lens.device(),
                "paged_decode_attn: device mismatch");
    TORCH_CHECK(q.scalar_type() == at::kHalf && k_cache.scalar_type() == at::kHalf &&
                v_cache.scalar_type() == at::kHalf && block_table.scalar_type() == at::kInt &&
                context_lens.scalar_type() == at::kInt,
                "paged_decode_attn: dtype mismatch");
    TORCH_CHECK(q.is_contiguous() && k_cache.is_contiguous() && v_cache.is_contiguous() &&
                block_table.is_contiguous() && context_lens.is_contiguous(),
                "paged_decode_attn: contiguous required");
    TORCH_CHECK(q.dim() == 3 && k_cache.dim() == 4 && v_cache.sizes() == k_cache.sizes() &&
                block_table.dim() == 2,
                "paged_decode_attn: shape dim mismatch");
    const int64_t B = q.size(0), H_q = q.size(1), D = q.size(2);
    const int64_t num_blocks = k_cache.size(0), H_kv = k_cache.size(1), block_size = k_cache.size(2);
    const int64_t max_blocks_per_seq = block_table.size(1);
    TORCH_CHECK(k_cache.size(3) == D && (D == 64 || D == 128), "paged_decode_attn: D must be 64 or 128");
    TORCH_CHECK(H_kv > 0 && H_q > 0 && (H_q % H_kv) == 0, "paged_decode_attn: H_q % H_kv != 0");
    TORCH_CHECK(block_table.size(0) == B && context_lens.numel() == B && block_size > 0,
                "paged_decode_attn: batch/context_lens mismatch");
    TORCH_CHECK(B <= std::numeric_limits<int>::max() && H_q <= std::numeric_limits<int>::max() &&
                H_kv <= std::numeric_limits<int>::max() && num_blocks <= std::numeric_limits<int>::max() &&
                max_blocks_per_seq <= std::numeric_limits<int>::max() &&
                block_size <= std::numeric_limits<int>::max() && D <= std::numeric_limits<int>::max(),
                "paged_decode_attn: dimension exceeds INT32_MAX");
    const int64_t max_ctx_cap64 = max_blocks_per_seq * block_size;
    TORCH_CHECK(max_ctx_cap64 <= std::numeric_limits<int>::max(),
                "paged_decode_attn: max_blocks_per_seq * block_size overflows int32");

    auto out = at::empty_like(q);
    if (B == 0) return out;
    const uintptr_t align_mask = (D == 128) ? 0x7u : 0x3u;
    TORCH_CHECK((reinterpret_cast<uintptr_t>(k_cache.data_ptr<at::Half>()) & align_mask) == 0 &&
                (reinterpret_cast<uintptr_t>(v_cache.data_ptr<at::Half>()) & align_mask) == 0,
                "paged_decode_attn: K/V cache pointers must be aligned for vectorized loads");
    at::Tensor q_aligned = ((reinterpret_cast<uintptr_t>(q.data_ptr<at::Half>()) & align_mask) == 0)
        ? q
        : q.clone(at::MemoryFormat::Contiguous);

    const int max_ctx_cap = static_cast<int>(max_ctx_cap64);
    const int splits = (num_splits > 0)
        ? static_cast<int>(num_splits)
        : mco::choose_paged_decode_splits(static_cast<int>(B), static_cast<int>(H_kv), max_ctx_cap);
    TORCH_CHECK(splits >= 1 && splits <= 128, "paged_decode_attn: num_splits must be in [1, 128]");

    float* partial_out_ptr = nullptr;
    float* partial_lse_ptr = nullptr;
    at::Tensor partial_out, partial_lse;
    if (splits > 1) {
        auto f32_opts = q.options().dtype(at::kFloat);
        partial_out = at::empty({B, H_q, splits, D}, f32_opts);
        partial_lse = at::empty({B, H_q, splits}, f32_opts);
        partial_out_ptr = partial_out.data_ptr<float>();
        partial_lse_ptr = partial_lse.data_ptr<float>();
    }
    const float scale = sm_scale.has_value()
        ? static_cast<float>(sm_scale.value())
        : (1.0f / std::sqrt(static_cast<float>(D)));

    c10::cuda::CUDAGuard guard(q.device());
    cudaStream_t s = at::cuda::getCurrentCUDAStream(q.get_device()).stream();
    mco::launch_paged_decode_attn(
        reinterpret_cast<const __half*>(q_aligned.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(k_cache.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(v_cache.data_ptr<at::Half>()),
        block_table.data_ptr<int32_t>(), context_lens.data_ptr<int32_t>(),
        reinterpret_cast<__half*>(out.data_ptr<at::Half>()),
        partial_out_ptr, partial_lse_ptr,
        static_cast<int>(B), static_cast<int>(H_q), static_cast<int>(H_kv),
        static_cast<int>(num_blocks), static_cast<int>(max_blocks_per_seq),
        static_cast<int>(block_size), static_cast<int>(D),
        splits, scale, s);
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
    m.def("flash_attn_v2(Tensor q, Tensor k, Tensor v, bool is_causal=True, float? sm_scale=None) -> Tensor");
    m.def("paged_kv_cache_update(Tensor k_new, Tensor v_new, Tensor(a!) k_cache, Tensor(b!) v_cache, Tensor block_table, Tensor pos_gpu) -> ()");
    m.def("paged_decode_attn(Tensor q, Tensor k_cache, Tensor v_cache, Tensor block_table, Tensor context_lens, float? sm_scale=None, int num_splits=0) -> Tensor");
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
    m.impl("flash_attn_v2", &flash_attn_v2_cuda);
    m.impl("paged_kv_cache_update", &paged_kv_cache_update_cuda);
    m.impl("paged_decode_attn", &paged_decode_attn_cuda);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "mini-cuda-ops PyTorch C++/CUDA extension";
}
