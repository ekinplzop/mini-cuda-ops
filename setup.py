import os
from pathlib import Path
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).parent.resolve()

nvcc_flags = [
    "-O3",
    "-std=c++17",
    "-lineinfo",
    "--expt-relaxed-constexpr",
]

# Honor TORCH_CUDA_ARCH_LIST when provided by the caller; otherwise default to sm_120.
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
                "csrc/bindings/torch_ops.cpp",
            ],
            include_dirs=[str(ROOT / "include")],
            extra_compile_args={
                "cxx": ["-O3", "-std=c++17", "-Wall"],
                "nvcc": nvcc_flags,
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
