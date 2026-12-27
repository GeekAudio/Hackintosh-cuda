#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
root=$(CDPATH='' cd -- "$here/../../.." && pwd -P)
toolchain=${CUDA_LLVM_TOOLCHAIN_BIN:-"$HOME/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
out=${1:-"$here"}
jit=${PTXJIT:-"$root/cuda/build/ptxjit"}
if [ -x "$root/bin/ptxjit" ]; then jit=${PTXJIT:-"$root/bin/ptxjit"}; fi
tmp=$(mktemp -d "${TMPDIR:-/tmp}/nvk-rope.XXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
"${CLANG:-$toolchain/clang}" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    -include __clang_cuda_builtin_vars.h -std=c++17 -O2 -ffp-contract=off \
    -S -emit-llvm "$here/rope.cu" -o "$tmp/rope.ll"
"${LLC:-$toolchain/llc}" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$tmp/rope.ll" -o "$tmp/rope.ptx"
if grep -Eq '^[[:space:]]*\.(extern|callprototype|local)|^[[:space:]]*call([[:space:].]|$)|%SP' "$tmp/rope.ptx"; then
    echo "unexpected device dependency or local stack" >&2
    exit 1
fi
"$jit" "${NVK_CUDA_NVJITLINK:?Set NVK_CUDA_NVJITLINK}" "$tmp/rope.ptx" "$tmp/rope.sm_86.cubin"
python3 "$here/../cublaslt/verify_cubin.py" --entry nvk_cudnn_rope_fwd_v1 --parameter-size 136 \
    --ptx "$tmp/rope.ptx" --cubin "$tmp/rope.sm_86.cubin"
mkdir -p "$out"
cp "$tmp/rope.ptx" "$tmp/rope.sm_86.cubin" "$out/"
shasum -a 256 "$out/rope.ptx" "$out/rope.sm_86.cubin"
