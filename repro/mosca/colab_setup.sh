#!/bin/bash
set -Eeuo pipefail
stage=bootstrap
trap 'printf "colab_setup.sh:%s (%s): %s\n" "$LINENO" "$stage" "$BASH_COMMAND" >&2' ERR
cd "$(dirname "$0")/../.."
: "${MOSCA_STACK:?}" "${MOSCA_CUDA_VERSION:?}" "${CUDA_HOME:?}" "${TORCH_CUDA_ARCH_LIST:?}"
export CC CXX CUDA_HOME TORCH_CUDA_ARCH_LIST MAX_JOBS
unset UV_SYSTEM_PYTHON PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX
stage='Host tools'
if ! command -v "$CXX" >/dev/null || ! command -v ffmpeg >/dev/null || ! command -v unzip >/dev/null || ! test -f /usr/include/glm/glm.hpp; then
    apt-get -o Acquire::Retries=3 -q update
    apt-get -o Acquire::Retries=3 -q install -y --no-install-recommends "gcc-${MOSCA_GCC}" "g++-${MOSCA_GCC}" ffmpeg unzip libglm-dev libgl1 libglib2.0-0
fi
stage='UV and Python 3.10'
if ! command -v uv >/dev/null; then
    "${COLAB_PYTHON:-python3}" -m pip install uv==0.8.22
fi
uv --version
uv python install 3.10
stage='CUDA toolkit'
if [[ ! -x "$CUDA_HOME/bin/nvcc" || ! -f "$CUDA_HOME/.ready" ]]; then
    "${COLAB_PYTHON:-python3}" repro/mosca/cuda_toolkit.py "$MOSCA_CUDA_VERSION" "$CUDA_HOME"
fi
"$CUDA_HOME/bin/nvcc" --version
"$CXX" --version
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
cat > "$scratch/check.cu" <<'CUDA'
#include <cuda_runtime.h>
#include <cmath>
__global__ void check(float* value) { *value = sqrtf(*value); }
CUDA
"$CUDA_HOME/bin/nvcc" -ccbin "$CXX" -arch="sm_${TORCH_CUDA_ARCH_LIST/./}" -std=c++17 -c "$scratch/check.cu" -o "$scratch/check.o"
touch "$CUDA_HOME/.ready"
stage='MoSca'
bash repro/mosca/setup.sh
