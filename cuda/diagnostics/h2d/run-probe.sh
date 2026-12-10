#!/bin/bash
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 || ( ${2:-smoke} != smoke && ${2:-smoke} != sweep ) ]]; then
    echo 'Usage: ./run-probe.sh STRATA_CLI_DIR [smoke|sweep] [CUDA_DEVICE]' >&2
    exit 64
fi
source "$(dirname "$0")/common.sh"

run() {
    check_strata "$1" renderer
    export NVK_CUDA_H2D_TRACE=all
    local mode=${2:-smoke} device=${3:-0} failed=0 skipped=0 rc host pool
    local pools=(1)
    if [[ $mode == sweep ]]; then
        pools+=(820 1229)
    fi
    for pool in "${pools[@]}"; do
        for host in pinned pageable; do
            rc=0
            "$kit_dir/bin/h2d-copy-probe" "$device" "$host" "$pool" || rc=$?
            case $rc in
                0) ;;
                77) skipped=$((skipped + 1)) ;;
                *) failed=$((failed + 1)) ;;
            esac
        done
    done
    printf 'suite failed=%d skipped=%d\n' "$failed" "$skipped"
    (( failed == 0 ))
}

log_dir=$(mktemp -d "$PWD/h2d-probe-XXXXXX")
printf 'Log saved to %s/probe.log\n' "${log_dir##*/}"
# A subshell preserves errexit within run and prevents environment leakage.
( run "$@" ) 2>&1 | tee "$log_dir/probe.log"
