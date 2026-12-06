# Linux build of fable_attn (flash-attention-rdna2) — adapted from upstream setup.py,
# which hardcodes MSVC flags (Windows PowerShell build). Everything else is identical:
# the sources are the shipped files (the repo already carries the hipified variants for
# reference; on Linux torch's ROCm cpp_extension hipifies the .cu files itself).
import os
import torch
from setuptools import setup, find_packages
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# torch 2.12's include_paths() no longer adds torch/include itself and the conda
# sysconfig include does not reach the hipcc (nvcc-style) command line — without this
# the .cu/.hip TUs cannot find torch/extension.h. One explicit -I covers both.
TORCH_INC = os.path.join(os.path.dirname(torch.__file__), "include")
# hipBLASLt headers live with the ROCm 7.2 userland restored next to the torch build
# (ROCm 10.2 no longer ships hipBLASLt); torch's ATen/hip/HIPContextLight.h needs them.
ROC72_INC = "/opt/rocm-7.2.0/include"

# Shim: clang's cuda_wrappers/complex forces MSVC-style <complex>; HIP's
# __clang_hip_cmath.h lacks a device signbit(long double). Same shim as upstream.
SHIM = os.environ.get("HIPSHIM") or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                 "csrc", "hipshim.h")

setup(
    name="fable_attn",
    version="0.2.0",
    description="Exact FlashAttention on HIP kernels for gfx1030; API 1:1 with flash-attn",
    packages=find_packages(),
    ext_modules=[
        CUDAExtension(
            "fable_attn._C",
            ["csrc/dispatch.cpp", "csrc/stream.cu", "csrc/_fwd_shim.cu",
             "csrc/_bwd_shim.cu", "csrc/_dec_shim.cu"],
            extra_compile_args={
                "cxx": ["-std=c++17", f"-I{TORCH_INC}", f"-I{ROC72_INC}"],
                # --offload-arch is injected by torch from PYTORCH_ROCM_ARCH=gfx1030
                "nvcc": ["-include", SHIM, "-std=c++17", "-O3", "-ffast-math", f"-I{TORCH_INC}", f"-I{ROC72_INC}"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
