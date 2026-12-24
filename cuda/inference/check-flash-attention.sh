#!/bin/bash
set -euo pipefail

root=$(cd "$(dirname "$0")/.." && pwd -P)
renderer_override=${CUDA_VK_ICD_LIBRARY:-}
if [[ -n $renderer_override && ( $renderer_override != /* || ! -f $renderer_override ) ]]; then
    printf 'CUDA_VK_ICD_LIBRARY must name an existing NVK dylib by absolute path.\n' >&2
    exit 1
fi

unset DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES GGML_BACKEND_PATH
export NVK_CUDA_VA_GUARD_RANGE="${NVK_CUDA_VA_GUARD_RANGE:-0x200000000:0x1000000000}"
source "$root/select-target.sh"
select_inference_target "$root" "$renderer_override"
backend="$INFERENCE_PROFILE/bin/libggml-cuda-fa.so"
if [[ ! -f $backend ]]; then
    printf 'The GPU Flash Attention backend is missing for %s.\n' "$INFERENCE_SM" >&2
    exit 1
fi

printf 'Testing GPU Flash Attention on CUDA target %s\n' "$INFERENCE_SM"
export CUDA_VK_ICD_LIBRARY="$INFERENCE_RENDERER"
export DYLD_LIBRARY_PATH="$INFERENCE_PROFILE/bin:$root/bin"
export GGML_CUDA_PDL=0
prepare_inference_backend "$backend"
exec "$root/tools/ggml_flash_attn_preflight" "$GGML_BACKEND_PATH"
