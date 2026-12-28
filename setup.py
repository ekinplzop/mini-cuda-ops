import os
from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent.resolve()

nvcc_flags = ["-O3", "-std=c++17", "-lineinfo", "--expt-relaxed-constexpr"]
if "TORCH_CUDA_ARCH_LIST" not in os.environ:
    nvcc_flags.append("-gencode=arch=compute_120,code=sm_120")

setup(
    name="mini-cuda-ops",
    version="0.1.0",
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=[
        CUDAExtension(
            name="mini_cuda_ops._C",
            sources=[
                "csrc/common/smoke_add.cu",
                "csrc/hgemm/hgemm_v0_naive.cu",
                "csrc/hgemm/hgemm_v1_smem_tile.cu",
                "csrc/hgemm/hgemm_v2_vec4_reg_tile.cu",
                "csrc/hgemm/hgemm_v3_swizzle.cu",
                "csrc/hgemm/hgemm_v4_cp_async.cu",
                "csrc/hgemm/hgemm_v5_mma_sync.cu",
                "csrc/hgemm/hgemm_dispatch.cu",
                "csrc/quant/w4a16_pack.cu",
                "csrc/quant/w4a16_gemv.cu",
                "csrc/fused/rmsnorm.cu",
                "csrc/fused/rope.cu",
                "csrc/fused/swiglu.cu",
                "csrc/attention/flash_attn_v2.cu",
                "csrc/attention/paged_decode_attn.cu",
                "csrc/bindings/torch_ops.cpp",
            ],
            include_dirs=[str(ROOT / "include")],
            extra_compile_args={"cxx": ["-O3", "-std=c++17", "-Wall", "-Wextra"], "nvcc": nvcc_flags},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
