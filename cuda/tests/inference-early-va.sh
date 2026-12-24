#!/bin/bash
set -euo pipefail
scripts=$(cd "$(dirname "$0")/../inference" && pwd -P)
root=$(mktemp -d "${TMPDIR:-/tmp}/test va.XXXXXXXX")
root=$(cd "$root" && pwd -P)
trap 'rm -rf -- "$root"' EXIT
cp "$scripts/"{select-target.sh,llama-infer,llama-infer-fast} "$root/"
mkdir -p "$root/bin/speculative" "$root/tools"
cp "$scripts/check-flash-attention.sh" "$root/tools/"
echo early_cuda_va=1 > "$root/VERSION"
cat > "$root/bin/llama-completion" <<'SH'
#!/bin/bash
set -eu
[[ $NVK_CUDA_VA_GUARD_RANGE == 0x200000000:0x1000000000 ]]
[[ $GGML_BACKEND_PATH == "$EXPECTED/bin/libnvk-early-va.dylib" ]]
[[ $NVK_INFERENCE_BACKEND == "$MODE" ]]
[[ $CUDA_VK_ICD_LIBRARY == "$EXPECTED/renderer/libvulkan_nouveau.dylib" ]]
if [[ $0 == */ggml_flash_attn_preflight ]]; then [[ $1 == "$GGML_BACKEND_PATH" ]]; fi
echo launched
SH
chmod +x "$root/bin/llama-completion"
for bin in bin/speculative/llama-cli bin/speculative/llama-speculative-simple tools/ggml_flash_attn_preflight; do
    cp -p "$root/bin/llama-completion" "$root/$bin"
done
unset NVK_CUDA_VA_GUARD_RANGE LLAMA_ARG_SPEC_TYPE LLAMA_ARG_FLASH_ATTN CUDA_VK_ICD_LIBRARY
cd "$root"
export LOG="$root/probes"
for sm in sm_86 sm_89 sm_120; do
    export EXPECTED="$root/targets/$sm"
    mkdir -p "$EXPECTED/bin" "$EXPECTED/renderer"
    echo bundled > "$EXPECTED/renderer-policy"
    touch "$EXPECTED/renderer/libvulkan_nouveau.dylib" "$EXPECTED/bin/"{libnvk-early-va.dylib,libggml-cuda.so,libggml-cuda-dspark.so,libggml-cuda-fa.so}
    cat > "$EXPECTED/bin/vector_add" <<'SH'
#!/bin/bash
set -eu
[[ $0 == "$EXPECTED/bin/vector_add" ]] || exit 1
echo called >> "$LOG"
if (( $(wc -l < "$LOG") <= ${COLLISIONS:-0} )); then
    echo 'could not reserve CUDA VA range [test)' >&2
    exit 1
fi
if [[ $0 == */sm_89/* ]]; then
    [[ $1 == --probe ]]
    echo 'Compute capability: 8.9'
else
    [[ $1 == --probe-target ]]
    echo "CUDA target: ${EXPECTED##*/}"
fi
SH
    chmod +x "$EXPECTED/bin/vector_add"
    : > "$LOG"
    MODE=libggml-cuda.so COLLISIONS=2 ./llama-infer --list-devices
    [[ $(wc -l < "$LOG") -eq 3 ]]
    MODE=libggml-cuda-fa.so ./llama-infer --flash-attn=on
    MODE=libggml-cuda-fa.so ./tools/check-flash-attention.sh
    MODE=libggml-cuda-dspark.so ./llama-infer --spec-type=draft-dspark
    MODE=libggml-cuda-dspark.so ./llama-infer-fast -md draft.gguf
    : > "$LOG"
    if MODE=libggml-cuda.so COLLISIONS=4 ./llama-infer --list-devices; then exit 1; fi
    [[ $(wc -l < "$LOG") -eq 3 ]]
    rm "$EXPECTED/bin/libnvk-early-va.dylib"
    if MODE=libggml-cuda.so ./llama-infer --list-devices; then exit 1; fi
    echo "PASS $sm backend selection, bounded probe retries and missing loader"
done
