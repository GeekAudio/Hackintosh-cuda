#!/bin/sh
set -eu

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
REPO_ROOT=$(CDPATH='' cd -- "$SCRIPT_DIR/../../.." && pwd -P)
TOOLCHAIN_BIN=${CUDA_LLVM_TOOLCHAIN_BIN:-"${HOME}/Library/Application Support/GeekAudio/CUDA-LLVM-Toolchain/prefix/bin"}
CLANG=${CLANG:-"$TOOLCHAIN_BIN/clang"}
LLC=${LLC:-"$TOOLCHAIN_BIN/llc"}
PTXJIT=${PTXJIT:-"$REPO_ROOT/cuda/build/ptxjit"}
if [ -n "${NVJITLINK:-}" ]; then
    :
elif [ -f "$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12" ]; then
    NVJITLINK="$REPO_ROOT/cuda/build/nvvm-probe/libnvJitLink.so.12"
else
    NVJITLINK="${HOME}/Library/Caches/GeekAudio/NVK-CUDA/nvJitLink-12.9.86/libnvJitLink.so.12"
fi
PYTHON=${PYTHON:-python3}
OUTPUT_DIR=${1:-$SCRIPT_DIR}
TEMP_DIR=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cudnn-pointwise.XXXXXX")
trap 'rm -rf "$TEMP_DIR"' EXIT HUP INT TERM

for executable in "$CLANG" "$LLC" "$PTXJIT"; do
    if [ ! -x "$executable" ]; then
        echo "missing executable: $executable" >&2
        exit 1
    fi
done
if [ ! -f "$NVJITLINK" ]; then
    echo "missing nvJitLink library: $NVJITLINK" >&2
    exit 1
fi

build_once() {
    dir=$1
    mkdir -p "$dir"
    CLANG="$CLANG" LLC="$LLC" \
        "$SCRIPT_DIR/build_pointwise_ptx.sh" "$dir/pointwise_f32.ptx"
    "$SCRIPT_DIR/build_pointwise_cubin.sh" "$PTXJIT" "$NVJITLINK" \
        "$dir/pointwise_f32.sm_86.cubin" "$dir/pointwise_f32.ptx"
    for spec in nvk_cudnn_pointwise_strided_v3:160 \
        nvk_cudnn_pointwise_fp8_identity_v1:152 \
        nvk_cudnn_pointwise_strided_value_v1:160 \
        nvk_cudnn_pointwise_predicate_v1:160 \
        nvk_cudnn_pointwise_softmax_v1:160 \
        nvk_cudnn_rng_bernoulli_v1:80 \
        nvk_cudnn_pointwise_gelu_v1:160 \
        nvk_cudnn_pointwise_gelu_backward_v1:160 \
        nvk_cudnn_pointwise_activation_v1:160; do
        "$PYTHON" "$SCRIPT_DIR/../cublaslt/verify_cubin.py" \
            --entry "${spec%:*}" --parameter-size "${spec#*:}" \
            --ptx "$dir/pointwise_f32.ptx" --cubin "$dir/pointwise_f32.sm_86.cubin"
    done
}

build_once "$TEMP_DIR/first"
build_once "$TEMP_DIR/second"
cmp "$TEMP_DIR/first/pointwise_f32.ptx" "$TEMP_DIR/second/pointwise_f32.ptx"
cmp "$TEMP_DIR/first/pointwise_f32.sm_86.cubin" \
    "$TEMP_DIR/second/pointwise_f32.sm_86.cubin"

mkdir -p "$OUTPUT_DIR"
cp "$TEMP_DIR/first/pointwise_f32.ptx" \
    "$TEMP_DIR/first/pointwise_f32.sm_86.cubin" "$OUTPUT_DIR/"
shasum -a 256 "$OUTPUT_DIR/pointwise_f32.ptx" \
    "$OUTPUT_DIR/pointwise_f32.sm_86.cubin"
