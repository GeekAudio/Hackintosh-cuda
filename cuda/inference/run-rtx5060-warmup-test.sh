#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  run-rtx5060-warmup-test.sh --base-dir <extracted-v0.2.3> --model <Qwen3-8B-Q4_K_M.gguf> [--renderer <NVK-dylib>] [--results-dir <new-directory>] [--batch-boundary] [--dry-run]

Runs the bundled NVK candidate against a private temporary copy of v0.2.3.
No installer is run and no global inference directory is changed.
EOF
}

base_dir=''
model=''
renderer_override=''
results_dir=''
dry_run=0
batch_boundary=0
while (($#)); do
    case "$1" in
        --base-dir) (($# >= 2)) || { usage >&2; exit 2; }; base_dir=$2; shift 2 ;;
        --model) (($# >= 2)) || { usage >&2; exit 2; }; model=$2; shift 2 ;;
        --renderer) (($# >= 2)) || { usage >&2; exit 2; }; renderer_override=$2; shift 2 ;;
        --results-dir) (($# >= 2)) || { usage >&2; exit 2; }; results_dir=$2; shift 2 ;;
        --dry-run) dry_run=1; shift ;;
        --batch-boundary) batch_boundary=1; shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ -n $base_dir && -n $model ]] || { usage >&2; exit 2; }

script_root=$(cd "$(dirname "$0")/.." && pwd -P)
kit_root=$(cd "$script_root" && pwd -P)
base_dir=$(cd "$base_dir" && pwd -P)
model=$(cd "$(dirname "$model")" && printf '%s/%s\n' "$PWD" "$(basename "$model")")
[[ -f $model && -r $model ]] || { printf 'Model is not readable: %s\n' "$model" >&2; exit 1; }
[[ $(/usr/bin/uname -s) == Darwin &&
   $(/usr/sbin/sysctl -n hw.cputype 2>/dev/null) == 7 &&
   $(/usr/sbin/sysctl -in sysctl.proc_translated 2>/dev/null || true) != 1 ]] || {
    printf '%s\n' 'This test kit requires Intel x86_64 macOS.' >&2
    exit 1
}

(
    cd "$kit_root"
    shasum -a 256 -c SHA256SUMS >/dev/null
)
grep -qxF 'version=v0.2.3' "$base_dir/VERSION"
grep -qxF 'layout=multi-sm-v1' "$base_dir/VERSION"
grep -qxF 'targets=sm_86,sm_89,sm_120' "$base_dir/VERSION"
[[ -x $base_dir/targets/sm_120/bin/vector_add && -x $base_dir/llama-infer &&
   -f $base_dir/targets/sm_120/cuda/kernels/vector_add.sm_120.cubin ]] || {
    printf '%s\n' 'The base directory is not an extracted v0.2.3 multi-target package.' >&2
    exit 1
}
verify_payload() (
    cd "$1"
    shasum -a 256 -c SHA256SUMS >/dev/null || exit 1
    while IFS=$'\t' read -r link target; do
        [[ $(readlink "$link") == "$target" && -f $link ]] || exit 1
    done < SYMLINKS
)
expected_manifest=$(sed -n 's/^base_payload_manifest_sha256=//p' "$kit_root/COMPONENTS.txt")
expected_symlinks=$(sed -n 's/^base_symlinks_sha256=//p' "$kit_root/COMPONENTS.txt")
[[ $(shasum -a 256 "$base_dir/SHA256SUMS" | awk '{print $1}') == "$expected_manifest" ]] || {
    printf '%s\n' 'The extracted base payload manifest does not match the verified v0.2.3 package.' >&2
    exit 1
}
[[ $(shasum -a 256 "$base_dir/SYMLINKS" | awk '{print $1}') == "$expected_symlinks" ]] || {
    printf '%s\n' 'The extracted base symlink manifest does not match the verified v0.2.3 package.' >&2
    exit 1
}
verify_payload "$base_dir"

renderer="${renderer_override:-$kit_root/renderer/libvulkan_nouveau.dylib}"
[[ -f $renderer ]] || { printf 'Candidate renderer missing: %s\n' "$renderer" >&2; exit 1; }
renderer_env=$(cd "$(dirname "$renderer")" && printf '%s/%s\n' "$PWD" "$(basename "$renderer")")
renderer_sha=$(shasum -a 256 "$renderer_env" | awk '{print $1}')

if [[ -z $results_dir ]]; then
    results_dir=$(mktemp -d "$PWD/rtx5060-warmup-results.XXXXXXXX")
else
    [[ ! -e $results_dir ]] || { printf 'Results directory already exists: %s\n' "$results_dir" >&2; exit 1; }
    mkdir -p "$(dirname "$results_dir")"
    mkdir "$results_dir"
    results_dir=$(cd "$results_dir" && pwd -P)
fi
cp -p "$kit_root/COMPONENTS.txt" "$results_dir/COMPONENTS.txt"
printf 'renderer_sha256=%s\n' "$renderer_sha" > "$results_dir/RENDERER.txt"
test_root="$results_dir/Hackintosh-cuda-v0.2.3"
mkdir "$test_root"
ditto "$base_dir/." "$test_root"

target_bin="$test_root/targets/sm_120/bin"
for component in libggml-cuda.dylib libcuda_nvk.dylib device_attributes \
                 libcublas_nvk.dylib cublas_gemm_batched_ex vector_add; do
    overlay="$kit_root/targets/sm_120/bin/$component"
    if [[ -f $overlay ]]; then
        cp -p "$overlay" "$target_bin/$component"
    fi
done
vector="$target_bin/vector_add"
failure_image="$kit_root/fixtures/failing-image-0x19003d0.cubin"
failure_entry='_ZL13mul_mat_vec_fI6__halffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSB_iiiSB_iiii'
prompt='For a geography quiz, complete the sentence: The capital of France is Paris, and it is located in the region of ______.'
model_args=(-m "$model" -ngl 37 -t 4 -c 256 -n 20 --temp 0 --no-conversation --offline -lv 4)
case1_args=("${model_args[@]}" -b 1 -ub 1 -p 'The capital of France is')
case2_args=("${model_args[@]}" -b 64 -ub 8 -p "$prompt")
failed=0

run_case() {
    local name=$1
    shift
    local log="$results_dir/$name.log"
    local status
    printf '\n=== %s ===\n' "$name"
    printf 'COMMAND'
    printf ' %q' "$@"
    printf '\nCUDA_VK_ICD_LIBRARY=%q\nDYLD_LIBRARY_PATH=%q\n' \
        "$renderer_env" "$target_bin:$test_root/bin"
    if ((dry_run)); then
        printf 'DRY RUN\n' | tee "$log"
        return 0
    fi
    set +e
    (
        unset DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES GGML_BACKEND_PATH
        unset NVK_CUDA_GEMM_CUBIN NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN
        export DYLD_LIBRARY_PATH="$target_bin:$test_root/bin"
        export CUDA_VK_ICD_LIBRARY="$renderer_env"
        "$@"
    ) >"$log" 2>&1
    status=$?
    set -e
    cat "$log"
    printf 'exit_code=%s\n' "$status" | tee -a "$log"
    if ((status != 0)); then failed=1; fi
}

run_model_case() {
    local name=$1
    shift
    local pattern
    run_case "$name" "$test_root/llama-infer" "$@"
    if ((!dry_run)); then
        for pattern in \
            'offloaded 37/37 layers to GPU' \
            'warming up the model' \
            'common_perf_print:[[:space:]]+eval time =.*[1-9][0-9]* runs'; do
            grep -Eq "$pattern" "$results_dir/$name.log" || failed=1
        done
    fi
}

printf 'Overlay package components\n'
cat "$kit_root/COMPONENTS.txt"
printf '\nRenderer selected for this run\n'
cat "$results_dir/RENDERER.txt"
printf '\nPrivate test copy: %s\n' "$test_root"
printf 'Results: %s\n' "$results_dir"

run_case target-probe "$vector" --probe
if ((!dry_run)); then
    grep -qE '^GPU: NVIDIA GeForce RTX 5060 \(' "$results_dir/target-probe.log" || {
        printf '%s\n' 'The selected device is not an NVIDIA GeForce RTX 5060.' >&2
        exit 1
    }
    grep -qF 'Compute capability: 12.0' "$results_dir/target-probe.log" || {
        printf '%s\n' 'The selected RTX 5060 did not report compute capability 12.0.' >&2
        exit 1
    }
fi
run_case original-mmvf-module-import "$vector" --import-only "$failure_image" "$failure_entry"
if [[ -x $kit_root/targets/sm_120/bin/vector_add ]]; then
    run_case original-mmvf-module-import-memory "$vector" --import-memory-only "$failure_image" "$failure_entry"
fi
run_case sm120-vector-control "$vector" "$test_root/targets/sm_120/cuda/kernels/vector_add.sm_120.cubin"
if [[ -x $kit_root/targets/sm_120/bin/device_attributes ]]; then
    run_case sm120-shared-memory "$target_bin/device_attributes"
    if ((!dry_run)) && ! grep -qF 'PASS sm_120 shared memory' "$results_dir/sm120-shared-memory.log"; then
        failed=1
    fi
fi
if [[ -x $kit_root/targets/sm_120/bin/cublas_gemm_batched_ex ]]; then
    run_case sm120-cublas-batched "$target_bin/cublas_gemm_batched_ex"
fi
run_model_case qwen3-warmup-b1-ub1 "${case1_args[@]}"
run_model_case qwen3-warmup-b64-ub8 "${case2_args[@]}"
if ((batch_boundary)); then
    run_model_case qwen3-warmup-b64-ub16 "${model_args[@]}" -b 64 -ub 16 -p "$prompt"
    run_model_case qwen3-warmup-b64-ub17 "${model_args[@]}" -b 64 -ub 17 -p "$prompt"
fi

verify_payload "$base_dir" || {
    printf '%s\n' 'The original extracted base package changed during the test.' >&2
    exit 1
}
printf '\nPASS base-v0.2.3-checksums-unchanged\n'
printf 'Test logs and private package copy are in %s\n' "$results_dir"
if ((dry_run)); then
    printf '%s\n' 'No CUDA process was started because --dry-run was set.'
    exit 0
fi
exit "$failed"
