#!/bin/bash

cd repro/shape-of-motion/shape-of-motion || exit

source .venv/bin/activate

WORK_DIR=${WORK_DIR:-checkpoints/paper-windmill}

test -f "$WORK_DIR/cfg.yaml" ||
  printf 'use_2dgs: false\n' > "$WORK_DIR/cfg.yaml"

python run_rendering.py --work-dir "$WORK_DIR" --port 8890
