#!/bin/bash
set -e

## Downloading the shape-of-motion repo and its submodules
git submodule update --init --recursive

## Apply the training fix to the Shape of Motion submodule
patch="$PWD/repro/shape-of-motion/gsplat-radii.patch"
submodule_dir="repro/shape-of-motion/shape-of-motion"
if ! git -C "$submodule_dir" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$submodule_dir" apply "$patch"
fi

cd "$submodule_dir"

## Python envirionment
uv venv --python 3.10 .venv
source .venv/bin/activate

uv pip install 'torch==2.4.1+cu121' \
  --index https://download.pytorch.org/whl/cu121

uv pip install 'gsplat==1.5.3+pt24cu121' \
  --index https://docs.gsplat.studio/whl/pt24cu121

uv pip install 'nerfview==0.0.3' 'viser>=0.2.1,<0.3' \
  'numpy<2' 'opencv-python-headless<4.12' 'splines==0.3.2' \
  scipy matplotlib roma tyro pyyaml loguru imageio imageio-ffmpeg \
  setuptools 'cupy-cuda12x==13.6.0' 'cuml-cu12==25.12.0' \
  pytorch-msssim tensorboard torchmetrics scikit-learn tqdm \
  torchvision

python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'

## Download pretrained checkpoints
mkdir -p checkpoints

curl -fL https://github.com/vye16/shape-of-motion/releases/download/v0.0.1/paper-windmill.zip \
  -o checkpoints/paper-windmill.zip

unzip -o checkpoints/paper-windmill.zip -d checkpoints
rm checkpoints/paper-windmill.zip
