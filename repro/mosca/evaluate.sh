#!/bin/bash
set -Eeuo pipefail

work_dir=$(realpath -e -- "${WORK_DIR:?Set WORK_DIR to the reconstruction directory}")
cd "$(dirname "$0")/../.."
root=$PWD
cd external/mosca
python="$PWD/.venv/bin/python"
test -f .venv/.mosca-ready-v4 || { echo "V4 setup is incomplete." >&2; exit 1; }
export GS_BACKEND=${GS_BACKEND:-native_add3} JAX_PLATFORMS=cpu TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

"$python" -u "$root/repro/mosca/verify_runtime.py" --source "$PWD"
DATASET=${DATASET:-iphone}
VIDEO=${VIDEO:-paper-windmill}

case "$DATASET" in
    iphone|nvidia) ;;
    *) printf 'Unknown evaluation dataset: %s\n' "$DATASET" >&2; exit 1 ;;
esac

"$python" -u mosca_evaluate.py \
    --ws "data/$DATASET/$VIDEO" \
    --cfg "profile/$DATASET/${DATASET}_fit${FIT_VARIANT:+_$FIT_VARIANT}.yaml" \
    --logdir "$work_dir"
