#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
cd external/mosca
if [[ -s weights/raft_models/raft-things.pth && -s weights/spaT_final.pth && -s weights/tapnet/bootstapir_checkpoint_v2.pt ]]; then exit 0; fi
archive_dir=${MOSCA_ARCHIVE_DIR:-$root/.downloads}
mkdir -p "$archive_dir"
archive="$archive_dir/weights.zip"
if ! unzip -tq "$archive" >/dev/null 2>&1; then
    if [[ -s "$archive" ]]; then mv "$archive" "$archive.invalid-$(date +%s)"; fi
    .venv/bin/gdown --continue 15tveiv7ZkvBBAN3qkkB7Zfky9d7vSqLD -O "$archive.part" </dev/null
    unzip -tq "$archive.part"
    mv "$archive.part" "$archive"
fi
unzip -tq "$archive"
unzip -oq "$archive"
test -s weights/raft_models/raft-things.pth
test -s weights/spaT_final.pth
test -s weights/tapnet/bootstapir_checkpoint_v2.pt
