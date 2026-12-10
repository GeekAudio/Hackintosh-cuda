#!/bin/bash
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo 'Usage: ./run-strata.sh STRATA_CLI_DIR STRATA_ARGUMENTS...' >&2
    exit 64
fi
source "$(dirname "$0")/common.sh"
strata=$1
shift

run() {
    check_strata "$strata" full
    temp=$(mktemp -d "${TMPDIR:-/tmp}/strata-rtx5060.XXXXXX")
    trap 'rm -r -- "$temp"' EXIT
    mkdir "$temp/bin" "$temp/lib"
    cp "$strata_dir/bin/strata-nvk" "$strata_dir/bin/strata-nvk-device" \
       "$strata_dir/bin/strata-q4-lite-sm_86" "$strata_dir/bin/strata-q4-lite-sm_120" "$temp/bin/"
    cp "$kit_dir/lib/libcuda_nvk.dylib" "$kit_dir/lib/libcudart_nvk.dylib" "$temp/lib/"
    local result=0
    "$temp/bin/strata-nvk" "$@" || result=$?
    printf 'strata test exit=%d\n' "$result"
    return "$result"
}

log_dir=$(mktemp -d "$PWD/strata-5060-retest-XXXXXX")
printf 'Log saved to %s/strata.log\n' "${log_dir##*/}"
( run "$@" ) 2>&1 | tee "$log_dir/strata.log"
