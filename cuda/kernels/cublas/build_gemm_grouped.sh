#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-"$SCRIPT_DIR"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cublas-gemm-grouped.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -std=c++17 \
    -O2 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/gemm_grouped.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=2 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/gemm_grouped.ptx"

if grep -Eq '^[[:space:]]*\.(extern|callprototype|local)|^[[:space:]]*call([[:space:].]|$)|%SP' \
    "$TEMP_DIR/gemm_grouped.ptx"; then
    echo "cuBLAS grouped GEMM PTX contains an external reference, call or local stack" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/gemm_grouped.ptx" \
    "$TEMP_DIR/gemm_grouped.sm_86.cubin"
"$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_grouped --parameter-size 112 \
    --ptx "$TEMP_DIR/gemm_grouped.ptx" --cubin "$TEMP_DIR/gemm_grouped.sm_86.cubin"
mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/gemm_grouped.ptx" "$TEMP_DIR/gemm_grouped.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/gemm_grouped.ptx" "$OUTPUT_DIR/gemm_grouped.sm_86.cubin"
