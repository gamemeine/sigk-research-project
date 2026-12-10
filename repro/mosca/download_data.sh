#!/bin/bash
set -Eeuo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
cd external/mosca
scenes=${MOSCA_SCENES:-'[["iphone","paper-windmill"],["nvidia","Balloon1"]]'}
if .venv/bin/python -c 'import json,sys; from pathlib import Path; s=json.loads(sys.argv[1]); sys.exit(not all((Path("data")/d/v/".downloaded").is_file() and (Path("data")/d/v/"images").is_dir() for d,v in s))' "$scenes"; then exit 0; fi
archive_dir=${MOSCA_ARCHIVE_DIR:-$root/.downloads}
mkdir -p "$archive_dir"
archive="$archive_dir/data.zip"
if ! .venv/bin/python -m zipfile -l "$archive" >/dev/null 2>&1; then
    if [[ -s "$archive" ]]; then mv "$archive" "$archive.invalid-$(date +%s)"; fi
    .venv/bin/gdown --continue 1sSvVi5Bid_KQsuguVGuqUVgWPzVdb9jM -O "$archive.part" </dev/null
    .venv/bin/python -m zipfile -l "$archive.part" >/dev/null
    mv "$archive.part" "$archive"
fi
.venv/bin/python "$root/repro/mosca/extract_data.py" "$archive" "$PWD" "$scenes"
