#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ $# -ne 2 ]]; then
    fail "Usage: run-model-diagnostic.sh <extracted-v0.2.9-directory> <model.gguf>"
fi

root=$(cd "$(dirname "$0")" && pwd -P)
base=$(cd "$1" && pwd -P)
model=$(cd "$(dirname "$2")" && pwd -P)/$(basename "$2")
sm=sm_120
profile="$base/targets/$sm"
renderer="$profile/renderer/libvulkan_nouveau.dylib"
backend="$profile/bin/libggml-cuda.so"

[[ -f $model ]] || fail "Model not found: $model"
[[ -x $base/bin/llama-completion ]] || fail "v0.2.9 llama-completion is missing."
[[ -f $renderer ]] || fail "v0.2.9 sm_120 renderer is missing."
[[ -f $backend ]] || fail "v0.2.9 sm_120 CUDA backend is missing."

export CUDA_VK_ICD_LIBRARY="$renderer"
export GGML_BACKEND_PATH="$backend"
export GGML_CUDA_PDL=0
export NVK_CUDA_VA_GUARD_RANGE=off
export DYLD_LIBRARY_PATH="$root/bin:$profile/bin:$base/bin"

"$base/bin/llama-completion" \
    --device CUDA0 \
    -m "$model" \
    -ngl 37 \
    -t 4 \
    -c 256 \
    -b 1 \
    -ub 1 \
    --temp 0 \
    --no-conversation \
    --no-warmup \
    --no-display-prompt \
    -n 20 \
    -p "The capital of France is" 2>&1 |
    tee "$root/model-diagnostic.log"
