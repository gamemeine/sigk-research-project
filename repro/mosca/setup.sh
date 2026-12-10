#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
repro_dir="$root/repro/mosca"
revision=02404d2841b4e0dc2d9074860950bce5da579656
MOSCA_STACK=${MOSCA_STACK:-cu118}
unset UV_SYSTEM_PYTHON PYTHONHOME PYTHONPATH VIRTUAL_ENV CONDA_PREFIX PIP_TARGET PIP_PREFIX
export FORCE_CUDA=1 MAX_JOBS=${MAX_JOBS:-2}
export GS_BACKEND=${GS_BACKEND:-native_add3} JAX_PLATFORMS=cpu
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
if [[ ! -d external/mosca/.git ]]; then
    mkdir -p external
    git init external/mosca
    git -C external/mosca remote add origin https://github.com/JiahuiLei/MoSca.git
fi
cd external/mosca
if ! git cat-file -e "$revision^{commit}" 2>/dev/null; then
    git fetch --depth 1 origin "$revision"
fi
if [[ $(git rev-parse HEAD 2>/dev/null || true) != "$revision" ]]; then
    git checkout --detach "$revision"
fi
git submodule update --init --recursive
for patch in "$repro_dir/mosca.patch" "$repro_dir/evaluation.patch"; do
    if ! git apply --exclude=lib_mosca/camera.py --reverse --check "$patch" 2>/dev/null; then
        git apply --exclude=lib_mosca/camera.py "$patch"
    fi
done
if [[ ! -L lib_mosca/camera.py ]] && [[ $(cat lib_mosca/camera.py) == '../lib_moca/camera.py' ]]; then
    printf '%s\n' 'from lib_moca.camera import MonocularCameras' > lib_mosca/camera.py
fi
if [[ "$MOSCA_STACK" == cu118 ]]; then
    torch_version=2.1.0; vision_version=0.16.0; pyg_version=2.1.0
    cluster=1.6.3+pt21cu118; scatter=2.1.2+pt21cu118; cupy=cupy-cuda11x==12.2.0
elif [[ "$MOSCA_STACK" == cu128 ]]; then
    torch_version=2.7.1; vision_version=0.22.1; pyg_version=2.7.0
    cluster=1.6.3+pt27cu128; scatter=2.1.2+pt27cu128; cupy=cupy-cuda12x==13.6.0
else
    echo "Unknown stack: $MOSCA_STACK" >&2; exit 1
fi
arch=${TORCH_CUDA_ARCH_LIST:-$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' ')}
export TORCH_CUDA_ARCH_LIST="$arch"
env_dir="$PWD/.venv-${MOSCA_STACK}-${arch//./}"
if [[ ! -x "$env_dir/bin/python" ]]; then uv venv --python 3.10 "$env_dir"; fi
if [[ -L .venv ]]; then rm .venv; elif [[ -e .venv ]]; then mv .venv ".venv-previous-$(date +%s)"; fi
ln -s "$(basename "$env_dir")" .venv
python="$env_dir/bin/python"
rm -f "$env_dir/.mosca-ready-v4"
export PATH="$env_dir/bin:$PATH"
printf "MoSca interpreter: %s\n" "$python"
install=(uv pip install --python "$python")
index=https://download.pytorch.org/whl/$MOSCA_STACK
constraint="$env_dir/mosca-constraints.txt"
printf 'torch==%s+%s\ntorchvision==%s+%s\nnumpy==1.26.4\nopencv-python<=4.11.0.86\n' "$torch_version" "$MOSCA_STACK" "$vision_version" "$MOSCA_STACK" > "$constraint"
if ! "$python" -c "import torch, torchvision, numpy; assert torch.__version__ == '$torch_version+$MOSCA_STACK'; assert torchvision.__version__ == '$vision_version+$MOSCA_STACK'; assert numpy.__version__ == '1.26.4'"; then
    "${install[@]}" --index-url "$index" "torch==$torch_version+$MOSCA_STACK" "torchvision==$vision_version+$MOSCA_STACK"
fi
"${install[@]}" --index "$index" --index-strategy unsafe-best-match --constraint "$constraint" -r "$repro_dir/requirements.txt" "$cupy"
if [[ ${MMCV_FULL:-0} != 1 ]] && ! "$python" -c 'import mmcv; assert mmcv.__version__ == "1.7.2"' 2>/dev/null; then
    MMCV_WITH_OPS=0 "${install[@]}" --no-build-isolation --constraint "$constraint" mmcv==1.7.2
fi
"${install[@]}" --no-deps --only-binary :all: --find-links "https://data.pyg.org/whl/torch-${pyg_version}+${MOSCA_STACK}.html" "torch-cluster==$cluster" "torch-scatter==$scatter"
"$python" -c 'import torch; assert torch.cuda.is_available(); x=torch.ones(8,device="cuda"); print(torch.__version__,torch.cuda.get_device_name(),x.sum().item()); torch.cuda.synchronize()'
if ! "$python" -c 'from pytorch3d import _C' 2>/dev/null; then
    if [[ "$MOSCA_STACK" == cu118 ]]; then
        if ! "${install[@]}" --no-deps --only-binary :all: --find-links https://dl.fbaipublicfiles.com/pytorch3d/packaging/wheels/py310_cu118_pyt210/download.html pytorch3d==0.7.5; then
            "${install[@]}" --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.5'
        fi
    else
        "${install[@]}" --no-build-isolation --no-deps 'git+https://github.com/facebookresearch/pytorch3d.git@v0.7.9'
    fi
fi
if [[ ${MMCV_FULL:-0} == 1 ]]; then
    if ! "$python" -c 'import mmcv.ops' 2>/dev/null; then
        uv pip uninstall --python "$python" mmcv || true
        MMCV_WITH_OPS=1 "${install[@]}" --no-build-isolation --no-deps mmcv-full==1.7.2
    fi
fi
"${install[@]}" --constraint "$constraint" pip==24.3.1
"$python" -u "$repro_dir/ensure_native.py" --source "$PWD"
PYTHONPATH="$PWD" "$python" -u "$repro_dir/preflight.py"
bash "$repro_dir/download_weights.sh"
"$python" -m compileall -q mosca_precompute.py mosca_reconstruct.py mosca_evaluate.py
uv pip freeze --python "$python" > "$env_dir/installed.txt"

"$python" -u "$repro_dir/verify_runtime.py" --source "$PWD"
printf "%s\n" "$(git rev-parse HEAD) $MOSCA_STACK $arch" > "$env_dir/.mosca-ready-v4"
echo "MOSCA READY V4"
