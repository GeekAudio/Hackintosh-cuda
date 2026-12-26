#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
count=${1:-30}
[[ $count =~ ^[1-9][0-9]?$ ]] || { echo 'Usage: bash tools/check-startup.sh [1-99]' >&2; exit 2; }
export NVK_INFERENCE_TRACE=1
unset LLAMA_ARG_SPEC_TYPE LLAMA_ARG_FLASH_ATTN
printf 'macOS %s (%s), %s\n' "$(sw_vers -productVersion)" "$(sw_vers -buildVersion)" "$(uname -m)"
grep -E '^(version|release_commit|early_cuda_va)=' VERSION
failed=0
for mode in normal fa; do
    args=(--list-devices)
    backend=libggml-cuda.so
    if [[ $mode == fa ]]; then args=(-fa on --list-devices); backend=libggml-cuda-fa.so; fi
    ok=0
    for (( i=1; i<=count; i++ )); do
        rc=0
        log=$(./llama-infer "${args[@]}" 2>&1) || rc=$?
        if [[ $rc == 0 && $log == *"CUDA initialized before loading $backend "* &&
              $log == *"CUDA0: NVIDIA"* ]]; then
            ok=$((ok + 1))
            if [[ $ok == 1 || $log == *"retrying the same profile"* ]]; then
                printf '%s\n' "$log"
            fi
        else
            printf 'FAIL %s launch %d exit=%d\n%s\n' "$mode" "$i" "$rc" "$log"
            failed=1
        fi
    done
    printf '%s launches %d/%d\n' "$mode" "$ok" "$count"
done
rc=0
log=$(bash tools/check-flash-attention.sh 2>&1) || rc=$?
printf '%s\n' "$log"
cases=$(grep -c '^PASS F16 GQA Flash Attention ' <<< "$log" || true)
[[ $rc == 0 && $cases == 9 && $log == *"CUDA initialized before loading libggml-cuda-fa.so "* ]] || failed=1
printf 'Flash Attention numerical cases %d/9, exit=%d\n' "$cases" "$rc"
exit "$failed"
