#!/bin/sh
# CUDA 13 runtime headers + static runtime for building maglevctl with TensorRT (NVIDIA's pip wheels, not committed):
#   sh tools/fetch_cuda_headers.sh            -> third_party/cuda/nvidia/cu13/{include,lib}
# Not needed if a CUDA 13 toolkit is installed (make CUDA_HOME=/usr/local/cuda).
set -e
cd "$(dirname "$0")/.."
PY=${PY:-python3}
$PY -m pip install --quiet --no-deps --target third_party/cuda "nvidia-cuda-runtime==13.0.*" "nvidia-cuda-crt==13.0.*"
ls third_party/cuda/nvidia/cu13/include/cuda_runtime_api.h third_party/cuda/nvidia/cu13/include/crt/host_defines.h \
   third_party/cuda/nvidia/cu13/lib/libcudart_static.a
