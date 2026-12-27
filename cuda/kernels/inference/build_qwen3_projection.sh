#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
if [ -x "$REPO_ROOT/bin/ptxjit" ]; then
    PTXJIT=${PTXJIT:-"$REPO_ROOT/bin/ptxjit"}
else
    PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
fi
NVJITLINK=${NVJITLINK:-"$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"}
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-"$SCRIPT_DIR"}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-qwen3-projection.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

"$CLANG" --cuda-device-only --cuda-gpu-arch=sm_86 -nocudainc -nocudalib \
    -include __clang_cuda_builtin_vars.h -I "$SCRIPT_DIR" -std=c++17 \
    -O3 -ffp-contract=off -S -emit-llvm "$SCRIPT_DIR/qwen3_projection.cu" \
    -o "$TEMP_DIR/device.ll"
"$LLC" -march=nvptx64 -mcpu=sm_86 -mattr=+ptx80 -O=3 \
    "$TEMP_DIR/device.ll" -o "$TEMP_DIR/qwen3_projection.ptx"

if grep -Eq '^[[:space:]]*\.(extern|callprototype|local)|^[[:space:]]*call([[:space:].]|$)|%SP' \
    "$TEMP_DIR/qwen3_projection.ptx"; then
    echo "Qwen3 projection PTX contains an external reference, call or local stack" >&2
    exit 1
fi
"$PTXJIT" "$NVJITLINK" "$TEMP_DIR/qwen3_projection.ptx" \
    "$TEMP_DIR/qwen3_projection.sm_86.cubin"
for spec in q6k_4096:32 q6k_12288:32 q8_0_4096:32 qwen3_greedy:16 qwen3_norm_q8:40 qwen3_fa2_q8:32 qwen3_fa4_q8:32 qwen3_kv44:40 qwen3_kv64:40; do
    "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
        --entry "${spec%:*}" --parameter-size "${spec#*:}" \
        --ptx "$TEMP_DIR/qwen3_projection.ptx" --cubin "$TEMP_DIR/qwen3_projection.sm_86.cubin"
done
mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/qwen3_projection.ptx" "$TEMP_DIR/qwen3_projection.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/qwen3_projection.ptx" "$OUTPUT_DIR/qwen3_projection.sm_86.cubin"
