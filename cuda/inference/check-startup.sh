#!/bin/bash
set -euo pipefail
root=${CUDA_STARTUP_TEST_ROOT:-$(cd "$(dirname "$0")/.." && pwd -P)}
cd "$root"
count=${1:-30}
[[ $count =~ ^[1-9][0-9]?$ ]] || { echo 'Usage: bash tools/check-startup.sh [1-99]' >&2; exit 2; }
export NVK_INFERENCE_TRACE=1
unset LLAMA_ARG_SPEC_TYPE LLAMA_ARG_FLASH_ATTN NVK_INFERENCE_PREMAIN_VA NVK_INFERENCE_ENTRY_DRIVER NVK_INFERENCE_ENTRY_RETRY NVK_INFERENCE_ENTRY_READY
printf 'macOS %s (%s), %s\n' "$(sw_vers -productVersion)" "$(sw_vers -buildVersion)" "$(uname -m)"
grep -E '^(version|release_commit|early_cuda_va|inference_va_entry_profile)=' VERSION
entry_profile=$(sed -n 's/^inference_va_entry_profile=//p' VERSION)
failed=0
for mode in normal fa; do
    args=(--list-devices); backend=libggml-cuda.so
    if [[ $mode == fa ]]; then args=(-fa on --list-devices); backend=libggml-cuda-fa.so; fi
    first=0; probe=0; entry=0; both=0; fail_probe=0; fail_entry=0; fail_main=0; fail_other=0
    for (( i=1; i<=count; i++ )); do
        rc=0; log=$(./llama-infer "${args[@]}" 2>&1) || rc=$?
        if [[ $rc == 0 && $log == *"CUDA initialized before loading $backend "* &&
              $log == *"CUDA0: NVIDIA"* ]]; then
            actual_profile=$(sed -n 's/^CUDA selected profile: //p' <<< "$log")
            if ! [[ $actual_profile =~ ^sm_[0-9]+$ ]]; then
                printf 'FAIL %s launch %d: missing or invalid selected profile\n%s\n' "$mode" "$i" "$log"
                fail_other=$((fail_other + 1)); failed=1; continue
            fi
            if [[ ,$entry_profile, == *",$actual_profile,"* && $log != *"CUDA entry VA: reserved before application main"* ]]; then
                printf 'FAIL %s launch %d: expected entry marker missing\n%s\n' "$mode" "$i" "$log"
                fail_other=$((fail_other + 1)); failed=1; continue
            fi
            p=0; e=0
            [[ $log != *"retrying the same profile"* ]] || p=1
            [[ $log != *"conflict, retrying before model"* ]] || e=1
            case "$p$e" in
                00) first=$((first + 1)); kind=first;;
                10) probe=$((probe + 1)); kind=probe_recovered;;
                01) entry=$((entry + 1)); kind=entry_recovered;;
                11) both=$((both + 1)); kind=both_recovered;;
            esac
            printf 'PASS %s launch %d: %s\n' "$mode" "$i" "$kind"
            if [[ $i == 1 || $kind != first ]]; then printf '%s\n' "$log"; fi
        else
            printf 'FAIL %s launch %d exit=%d\n%s\n' "$mode" "$i" "$rc" "$log"
            if [[ $log == *"could not reserve CUDA VA range "* &&
                  $log == *"CUDA VA reservation failed during "*" probe after "* ]]; then
                fail_probe=$((fail_probe + 1))
            elif [[ $log == *"CUDA entry VA: conflict after three entry attempts"* ]]; then
                fail_entry=$((fail_entry + 1))
            elif [[ $log == *"could not reserve CUDA VA range "* &&
                    $log == *"CUDA initialization failed before loading $backend ("* ]]; then
                fail_main=$((fail_main + 1))
            else
                fail_other=$((fail_other + 1))
            fi
            failed=1
        fi
    done
    printf '%s launches %d/%d; first=%d recovered_probe=%d recovered_entry=%d recovered_both=%d fail_probe=%d fail_entry=%d fail_main=%d fail_other=%d\n' "$mode" "$((first+probe+entry+both))" "$count" "$first" "$probe" "$entry" "$both" "$fail_probe" "$fail_entry" "$fail_main" "$fail_other"
done
rc=0
log=$(bash tools/check-flash-attention.sh 2>&1) || rc=$?
printf '%s\n' "$log"
cases=$(grep -c '^PASS F16 GQA Flash Attention ' <<< "$log" || true)
[[ $rc == 0 && $cases == 9 && $log == *"CUDA initialized before loading libggml-cuda-fa.so "* ]] || failed=1
printf 'Flash Attention numerical cases %d/9, exit=%d\n' "$cases" "$rc"
exit "$failed"
