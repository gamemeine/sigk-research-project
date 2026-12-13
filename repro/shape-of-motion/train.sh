#!/bin/bash

set -e

cd repro/shape-of-motion/shape-of-motion
source .venv/bin/activate

nvrtc_dir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cuda_nvrtc/lib")')
export LD_LIBRARY_PATH="$nvrtc_dir${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Data configuration
DATASET=${DATASET:-iphone}  # iphone | nvidia
VIDEO=${VIDEO:-backpack}

python -u run_training.py \
  --work-dir work_dirs/$VIDEO \
  data:$DATASET \
  --data.data-dir "$PWD/data/$DATASET/$VIDEO"
