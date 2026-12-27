#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
valid_version() { [[ $1 =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ || $1 == v0.2.10-va1 ]]; }

root=${HACKINTOSH_CUDA_INFERENCE_HOME:-"$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference"}
[[ $root == /* ]] || fail 'Use an absolute installation directory.'
mode=${1:-install}
case "$mode" in
    install|--check) [[ $# -le 1 || ( $mode == install && $# == 2 ) ]] || fail 'Unexpected arguments.' ;;
    --rollback) [[ $# == 2 ]] && valid_version "$2" || fail 'Usage: install.sh --rollback vX.Y.Z' ;;
    --help)
        printf '%s\n' 'Usage: install.sh [install [extracted-directory] | --check | --rollback vX.Y.Z]'
        exit 0 ;;
    *) fail 'Run install.sh --help for usage.' ;;
esac
[[ $(/usr/bin/uname -s) == Darwin &&
   $(/usr/sbin/sysctl -n hw.cputype 2>/dev/null) == 7 &&
   $(/usr/sbin/sysctl -in sysctl.proc_translated 2>/dev/null || true) != 1 ]] ||
    fail 'This package requires an Intel Mac running macOS.'

verify_files() (
    cd "$1"
    grep -qxF 'profile=local-llm-inference' VERSION
    if [[ -d targets ]]; then
        grep -qxF 'layout=multi-sm-v1' VERSION
    else
        grep -qxF 'target=sm_86' VERSION
    fi
    /usr/bin/shasum -a 256 -c SHA256SUMS >/dev/null
    while IFS=$'\t' read -r path target; do
        [[ $(readlink "$path") == "$target" && -f $path ]]
    done < SYMLINKS
    # New speculative tools are an atomic package feature. Older installed
    # releases remain valid rollback targets when these paths are absent.
    if [[ -x llama-infer-fast ]]; then
        [[ -x get-models.sh && -x bin/speculative/llama-speculative-simple &&
           -x bin/speculative/llama-quantize &&
           -f bin/speculative/libllama-quantize-impl.dylib && -d targets ]] ||
            fail 'The fast inference tools are incomplete.'
        for sm in sm_86 sm_89 sm_120; do
            [[ -f targets/$sm/bin/libggml-cuda-dspark.so ]] ||
                fail "The DSpark backend is missing for $sm."
        done
    fi
    shopt -s nullglob
    binaries=(bin/llama-completion bin/*.dylib bin/*.so)
    if grep -qxF 'qwen3_gguf=1' VERSION; then
        [[ -x qwen3-8b && -x bin/qwen3-gguf ]] || fail 'Missing Qwen3-8B client.'
        binaries+=(bin/qwen3-gguf)
    fi
    if grep -qxF 'qwen3_projection_profile=sm_86' VERSION; then
        for kernel in q4k_mmv qwen3_projection; do
            [[ -s targets/sm_86/cuda/kernels/inference/$kernel.sm_86.cubin ]] ||
                fail "Missing sm_86 inference kernel $kernel."
        done
    fi
    if [[ -d bin/speculative ]]; then
        binaries+=(bin/speculative/llama-cli bin/speculative/*.dylib)
        [[ -x bin/speculative/llama-speculative-simple ]] &&
            binaries+=(bin/speculative/llama-speculative-simple)
        [[ -x bin/speculative/llama-quantize ]] &&
            binaries+=(bin/speculative/llama-quantize)
    fi
    if [[ -d targets ]]; then
        if grep -qxF 'early_cuda_va=1' VERSION; then
            for sm in sm_86 sm_89 sm_120; do
                [[ -f targets/$sm/bin/libnvk-early-va.dylib ]] ||
                    fail "Missing early CUDA loader for $sm."
            done
        fi
        binaries+=(targets/*/bin/vector_add targets/*/bin/*.dylib targets/*/bin/*.so
            targets/*/renderer/libvulkan_nouveau.dylib)
        if [[ -d renderer ]]; then
            binaries+=(renderer/libvulkan_nouveau.dylib)
        fi
    else
        binaries+=(bin/vector_add renderer/libvulkan_nouveau.dylib)
    fi
    if grep -qxF 'flash_attention_profiles=sm_86,sm_89,sm_120' VERSION; then
        [[ -x tools/check-flash-attention.sh && -x tools/ggml_flash_attn_preflight ]] ||
            fail 'The GPU Flash Attention test tools are incomplete.'
        for sm in sm_86 sm_89 sm_120; do
            [[ -f targets/$sm/bin/libggml-cuda-fa.so ]] ||
                fail "The GPU Flash Attention backend is missing for $sm."
        done
        binaries+=(tools/ggml_flash_attn_preflight)
    fi
    for binary in "${binaries[@]}"; do
        [[ -L $binary ]] || /usr/bin/codesign --verify --strict "$binary"
    done
)

verify_gpu() (
    cd /
    unset CUDA_VK_ICD_LIBRARY DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
    if grep -qxF 'early_cuda_va=1' "$1/VERSION"; then
        export NVK_CUDA_VA_GUARD_RANGE="${NVK_CUDA_VA_GUARD_RANGE:-0x200000000:0x1000000000}"
    fi
    devices=$("$1/llama-infer" --list-devices 2>&1) || fail "$devices"
    if [[ -d $1/targets ]]; then
        printf '%s\n' "$devices" | grep -E '^[[:space:]]*CUDA0: NVIDIA ' ||
            fail 'CUDA0 was not available with the selected NVK renderer.'
        source "$1/select-target.sh"
        select_inference_target "$1"
        printf 'Selected CUDA target %s\n' "$INFERENCE_SM"
        export CUDA_VK_ICD_LIBRARY="$INFERENCE_RENDERER"
        kernels="$INFERENCE_PROFILE/cuda/kernels"
        "$INFERENCE_PROFILE/bin/vector_add" "$kernels/vector_add.$INFERENCE_SM.cubin"
        if [[ $INFERENCE_SM == sm_89 ]]; then
            "$INFERENCE_PROFILE/bin/vector_add" --import-only "$kernels/mmq-few.sm_89.cubin" \
                _ZL13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0EEvPKcPK4int4PfiiixiixiixibPKi
        fi
    else
        printf '%s\n' "$devices" | grep -E '^[[:space:]]*CUDA0: NVIDIA GeForce RTX 3080 \(.*\) \(10240 MiB,' ||
            fail 'CUDA0 must be an RTX 3080 10 GB with a working NVK driver for this release.'
        "$1/bin/vector_add" "$1/cuda/kernels/vector_add.sm_86.cubin"
    fi
)

if [[ $mode == --check ]]; then
    verify_files "$root/current"
    verify_gpu "$root/current"
    exit 0
fi

mkdir -p "$root"
lock="$root/.install-lock"
mkdir "$lock" || fail 'Another installation holds the lock.'
stage=''
pending="$lock/current"
trap 'if [[ -n $stage ]]; then rm -rf -- "$stage"; fi; rm -f -- "$pending"; rmdir -- "$lock"' EXIT
if [[ -e $root/current || -L $root/current ]]; then
    [[ -L $root/current ]] && valid_version "$(readlink "$root/current")" ||
        fail 'The existing current path is not a managed version link.'
fi

if [[ $mode == install ]]; then
    source_dir=$(cd "${2:-$(dirname "$0")}" && pwd -P)
    version=$(sed -n 's/^version=//p' "$source_dir/VERSION")
    valid_version "$version" || fail 'Invalid inference package version.'
    verify_files "$source_dir"
    destination="$root/$version"
    if [[ -e $destination || -L $destination ]]; then
        [[ -d $destination && ! -L $destination ]] || fail 'Unexpected version path.'
        cmp -s "$source_dir/SHA256SUMS" "$destination/SHA256SUMS" ||
            fail 'This version already exists with different files.'
        verify_files "$destination"
    else
        stage=$(mktemp -d "$root/.stage.XXXXXXXX")
        /bin/cp -Rp "$source_dir/." "$stage/"
        verify_files "$stage"
        verify_gpu "$stage"
        /bin/mv "$stage" "$destination"
        stage=''
    fi
else
    version=$2
    destination="$root/$version"
    [[ -d $destination && ! -L $destination ]] || fail 'That release is not installed.'
    verify_files "$destination"
fi

verify_gpu "$destination"
ln -s "$version" "$pending"
/bin/mv -hf "$pending" "$root/current"
printf 'Active inference release %s\nRun: "%s/current/llama-infer" --list-devices\n' "$version" "$root"
