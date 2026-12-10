#!/bin/bash

kit_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
check_strata() {
    if [[ $(uname -s) != Darwin || $(uname -m) != x86_64 ]]; then
        printf '%s\n' 'This kit requires Intel macOS.' >&2
        return 1
    fi
    strata_dir=$(cd "$1" && pwd -P)
    (cd "$kit_dir" && shasum -a 256 -c SHA256SUMS)
    if [[ $2 == renderer ]]; then
        head -n 1 "$kit_dir/STRATA-SHA256SUMS" |
            (cd "$strata_dir" && shasum -a 256 -c)
    else
        (cd "$strata_dir" && shasum -a 256 -c "$kit_dir/STRATA-SHA256SUMS")
    fi

    unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
    export CUDA_VK_ICD_LIBRARY="$strata_dir/lib/libvulkan_nouveau.dylib"
    # Match Strata's launcher default and respect an explicitly configured range.
    export NVK_CUDA_VA_GUARD_RANGE="${NVK_CUDA_VA_GUARD_RANGE:-0x200000000:0x1000000000}"
    cat "$kit_dir/BUILD-IDENTITY"
    printf 'macOS %s build %s\n' "$(sw_vers -productVersion)" "$(sw_vers -buildVersion)"
}
