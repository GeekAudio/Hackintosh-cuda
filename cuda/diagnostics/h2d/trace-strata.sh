#!/bin/bash
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 || ( $4 != 0.10 && $4 != 0.15 ) ]]; then
    echo 'Usage: ./trace-strata.sh STRATA_CLI_DIR COMPACT_MODEL PLE_GGUF {0.10|0.15} [CUDA_DEVICE]' >&2
    exit 64
fi
source "$(dirname "$0")/common.sh"
if [[ ! -r $2 || ! -r $3 ]]; then
    echo 'Both the Compact model and the PLE GGUF must be readable.' >&2
    exit 66
fi

run() {
    check_strata "$1" full
    temp=$(mktemp -d "${TMPDIR:-/tmp}/strata-h2d.XXXXXX")
    trap 'rm -r -- "$temp"' EXIT
    mkdir "$temp/bin" "$temp/lib"
    cp "$strata_dir/bin/strata-nvk" "$strata_dir/bin/strata-nvk-device" \
       "$strata_dir/bin/strata-q4-lite-sm_86" "$strata_dir/bin/strata-q4-lite-sm_120" "$temp/bin/"
    cp "$kit_dir/lib/libcuda_nvk.dylib" "$kit_dir/lib/libcudart_nvk.dylib" "$temp/lib/"
    export NVK_CUDA_H2D_TRACE="${NVK_CUDA_H2D_TRACE:-errors}"
    printf 'strata test device=%s expert_frac=%s context=2048 generation=8\n' "${5:-0}" "$4"
    "$temp/bin/strata-nvk" --device "${5:-0}" --model "$2" --ple-gguf "$3" \
        --ids 109266 --gen 8 --eos 248046 --max-ctx 2048 --ple-io mmap --expert-frac "$4"
}

log_dir=$(mktemp -d "$PWD/h2d-strata-XXXXXX")
printf 'Log saved to %s/strata.log\n' "${log_dir##*/}"
( run "$@" ) 2>&1 | tee "$log_dir/strata.log"
