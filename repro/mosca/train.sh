#!/bin/bash
set -Eeuo pipefail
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
    iphone|nvidia) workspace="data/$DATASET/$VIDEO" ;;
    demo) workspace="demo/$VIDEO" ;;
    *) printf 'Unknown dataset: %s\n' "$DATASET" >&2; exit 1 ;;
esac
profile="profile/$DATASET/${DATASET}_fit${FIT_VARIANT:+_$FIT_VARIANT}.yaml"
prep="profile/$DATASET/${DATASET}_prep.yaml"
test -d "$workspace/images"
test -f "$profile"
test -f "$prep"
if [[ ${SKIP_PRECOMPUTE:-0} != 1 || ! -f "$workspace/.precompute-complete" ]]; then
    "$python" -u mosca_precompute.py --ws "$workspace" --cfg "$prep"
    touch "$workspace/.precompute-complete"
fi
"$python" -u mosca_reconstruct.py --ws "$workspace" --cfg "$profile"
