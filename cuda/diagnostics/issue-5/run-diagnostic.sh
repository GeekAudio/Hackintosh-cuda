#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd -P)
renderer="$root/renderer/libvulkan_nouveau.dylib"
probe="$root/bin/va_guard_probe"
vector="$root/bin/vector_add"
kernel="$root/kernels/vector_add.sm_120.cubin"
log="$root/diagnostic.log"

export DYLD_LIBRARY_PATH="$root/bin"
export CUDA_VK_ICD_LIBRARY="$renderer"
export GGML_CUDA_PDL=0

run_check() {
    local label=$1
    shift
    printf '\n[%s]\n' "$label"
    set +e
    "$@" 2>&1
    local status=$?
    set -e
    printf '%s exit=%d\n' "$label" "$status"
}

run_expect_line() {
    local label=$1
    local expected=$2
    shift 2
    printf '\n[%s]\n' "$label"
    set +e
    local output
    output=$("$@" 2>&1)
    local status=$?
    set -e
    printf '%s\n' "$output"
    if ((status == 0)) && ! grep -qxF "$expected" <<< "$output"; then
        status=1
    fi
    printf '%s exit=%d expected=%s\n' "$label" "$status" "$expected"
}

{
    printf 'Hackintosh-cuda RTX 5060 Ti VA diagnostic\n'
    printf 'Date: %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
    printf 'macOS: %s\n' "$(sw_vers -productVersion)"
    printf 'Renderer SHA-256: '
    shasum -a 256 "$renderer"
    printf 'Runtime SHA-256: '
    shasum -a 256 "$root/bin/libcuda_nvk.dylib"
    printf '\n[host address map summary]\n'
    vmmap --summary "$$" 2>&1 || true

    run_check "1/6 default 64 GiB guard; failure is expected on issue #5" \
        env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 "$probe"
    run_check "2/6 compact 24 GiB guard for a 16 GiB card" \
        env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x600000000 "$probe"
    run_check "3/6 guard disabled" \
        env NVK_CUDA_VA_GUARD_RANGE=off "$probe"
    run_expect_line "4/6 sm_120 target probe with guard disabled" \
        "CUDA target: sm_120" \
        env NVK_CUDA_VA_GUARD_RANGE=off "$vector" --probe-target
    run_check "5/6 sm_120 vector execution with guard disabled" \
        env NVK_CUDA_VA_GUARD_RANGE=off "$vector" "$kernel"
    run_check "6/6 sm_120 vector execution with compact guard" \
        env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x600000000 \
        "$vector" "$kernel"

    printf '\nDiagnostic completed; attach this file to issue #5\n'
} 2>&1 | tee "$log"
