#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd -P)
out=$(mktemp -d "${TMPDIR:-/tmp}/nvk-va-entry.XXXXXXXX")
trap 'rm -rf -- "$out"' EXIT
# Link the actual guard to a throw-away dylib; expose context APIs for the fixture only.
clang -Wall -Wextra -Werror -dynamiclib "$root/cuda/va_guard.c" \
    -install_name @rpath/libcuda_nvk.dylib -o "$out/libcuda_nvk.dylib"
clang++ -std=c++17 -Wall -Wextra -Werror "$root/cuda/tests/inference_va_entry_fixture.cpp" -o "$out/main"
codesign --force --sign - "$out/libcuda_nvk.dylib" "$out/main"
codesign --verify --strict "$out/libcuda_nvk.dylib"
codesign --verify --strict "$out/main"
export NVK_INFERENCE_PREMAIN_VA=1 NVK_INFERENCE_TRACE=1
export NVK_INFERENCE_ENTRY_DRIVER="$out/libcuda_nvk.dylib"
export NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000
unset NVK_INFERENCE_ENTRY_RETRY
for mode in none once always invalid; do
    expected=0
    [[ $mode != always && $mode != invalid ]] || expected=1
    spec=$NVK_CUDA_VA_GUARD_RANGE
    [[ $mode != invalid ]] || spec='invalid'
    status=0
    printf 'unique input\n' | TEST_COLLISION_MODE="$mode" NVK_CUDA_VA_GUARD_RANGE="$spec" \
        "$out/main" 'arg with spaces' > "$out/$mode.stdout" 2> "$out/$mode.stderr" || status=$?
    test "$status" = "$expected"
    retries=$(grep -c 'conflict, retrying before model' "$out/$mode.stderr" || true)
    case "$mode" in
        none) test "$retries" = 0; grep -qx MODEL_ONCE "$out/$mode.stdout";;
        once) test "$retries" = 1; grep -qx MODEL_ONCE "$out/$mode.stdout";;
        always) test "$retries" = 2; test ! -s "$out/$mode.stdout"; grep -q 'conflict after three' "$out/$mode.stderr";;
        invalid) test "$retries" = 0; test ! -s "$out/$mode.stdout";;
    esac
    if [[ "$mode" == none || "$mode" == once ]]; then
        test "$(wc -l < "$out/$mode.stdout" | tr -d ' ')" = 1
    fi
    printf 'PASS %-7s rc=%d exec_retries=%d\n' "$mode" "$status" "$retries"
done
status=0
printf 'unique input\n' | TEST_COLLISION_MODE=none TEST_MODEL_FAILURE=1 \
    "$out/main" 'arg with spaces' > "$out/model.stdout" 2> "$out/model.stderr" || status=$?
test "$status" = 42
grep -qx MODEL_ONCE "$out/model.stdout"
! grep -q 'retrying before model' "$out/model.stderr"
printf 'PASS model error returned once without restarting\n'
