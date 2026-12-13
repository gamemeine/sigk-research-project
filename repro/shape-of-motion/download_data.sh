#!/bin/bash
set -e

cd repro/shape-of-motion/shape-of-motion

while read -r dataset name id; do
    dir="data/$dataset"
    archive="$dir/$name.zip"
    mkdir -p "$dir"
    [[ -f "$archive.extracted" ]] && continue

    if uvx gdown --continue \
        "https://drive.google.com/file/d/$id/view" -O "$archive" </dev/null &&
        unzip -oq "$archive" -d "$dir"; then
        touch "$archive.extracted"
    else
        printf 'Error: %s\n' "$archive" >&2
    fi
done <<'FILES'
nvidia Balloon1 1atIXDSiNRCh7kOaoB4xU2UlerDZ3CouX
nvidia Balloon2 1OxNjxpyDVvedsHPJrsIaryph5kuYJbrN
nvidia Jumping 1vVjxN8E_wKfL98kfmg2_MHlwGSD-U_Im
nvidia Playground 1mvoMFdnPokCp4GEItJsGf3Gjto0Us3Pl
nvidia Skating 1MIEZGVmatl8q-olgz5h75s_GXXhORkyB
nvidia Truck 1lQSTX4qrCY99n3vJKXNsBWAZhp87ogkc
nvidia Umbrella 1_ifq2pQ0ccYjDkmDF9DX0fSkMmG2Vcbp
iphone apple 1QJQnVw_szoy_k5x9k_BAE2BWtf_BXqKn
iphone backpack 1QihG5A7c_bpkse5b0OBdqqFThgX0kDyZ
iphone block 1b9Y-hUm9Cviuq-fl7gG-q7rUK7j0u2Rv
iphone creeper 1inkHp24an1TyWvBekBxu2wRIyLQ0gkhO
iphone handwavy 1frv8miU24Dl7fqblYt7zkwj129ci-68U
iphone haru-sit 1BmuxJXKi6dVaNOjmppuETQsaspAV9Wca
iphone mochi-high-five 1OpgF2ILf43jcN-226wQcxImjcfMAVOwA
iphone paper-windmill 15PirJRqsT5lLjuGdLWALBDFMQanj8FTh
iphone pillow 1Uc2BXpONnWhxKNs6tKMle0MiSVMVZsuB
iphone spin 1055wcQk-ZfVWXa_g-dpQIRQy-kLBL_Lk
iphone sriracha-tree 18sjQQMU6AijyXg4BoucLX82R959BYAzz
iphone teddy 1Mqm4C1Oitv4AsDM2n0Ojbt5pmF_qXVfI
FILES
