#!/bin/bash
set -euo pipefail

SCRIPT_DIR=$(CDPATH='' cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
REPO_ROOT=$(git -C "$SCRIPT_DIR" rev-parse --show-toplevel)
BUILD_DIR="$REPO_ROOT/cuda/build"
OUTPUT_DIR="$REPO_ROOT/cuda/build/out"
ALLOW_DIRTY=0
RENDERER_ARCHIVE=
LARGE_CUBIN_BASE=
LARGE_CUBIN_OVERLAY=
RENDERER_BUILD_DIR=
RENDERER_PROVENANCE=
RENDERER_SOURCE_DIR=
RENDERER_ARCHIVE_SHA256=e59b3183c53c9946fd123613bb06536a4a5c587120cb5383e62db6f1f672e4a1
RENDERER_MEMBER=pkgroot/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
RENDERER_MEMBER_SHA256=90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2
NAK_LICENSE_SHA256=344d0d185be8804581b98d3cabd08fb2361498e587120c9f2d2360b064c4af7a

usage() {
    cat <<'EOF'
Usage: cuda/package-sdk.sh [--build-dir DIR] [--output-dir DIR] [--allow-dirty]
                           [--large-cubin-renderer V0.2.3.zip WARMUP-V4.zip]
                           [--renderer-archive NULLMOTH-3.1.tar.gz]
                           [--renderer-build-dir OUT --renderer-provenance FILE
                            [--renderer-source-dir DRIVER_CHECKOUT]]

Package an already-built x86_64 NVK CUDA compatibility SDK without building
the driver, fetching tools, or running GPU tests. Dirty SDK inputs need the
explicit --allow-dirty option and receive a unique dirty revision suffix.
The optional renderer archive must be the verified NullMoth v3.1 release.
The large-cubin option takes the original Hackintosh-cuda v0.2.3 ZIP and
rtx5060-warmup-test-v4 ZIP. This selects only the compatible NVK renderer
and its source records. Use a single renderer option per SDK.
The self-built renderer form accepts a build/build_nvk.sh output directory
and a local provenance file with exact binary hashes and hardware-test gates.
Use --renderer-source-dir when the renderer was built from a separate checkout.
EOF
}

while (($#)); do
    case "$1" in
        --build-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            BUILD_DIR=$2
            shift 2
            ;;
        --output-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            OUTPUT_DIR=$2
            shift 2
            ;;
        --large-cubin-renderer)
            (($# >= 3)) || { usage >&2; exit 2; }
            if [[ -n $LARGE_CUBIN_BASE || -z $2 || -z $3 ]]; then
                printf 'package-sdk.sh: supply one pair of large-cubin ZIPs\n' >&2
                exit 2
            fi
            LARGE_CUBIN_BASE=$2
            LARGE_CUBIN_OVERLAY=$3
            shift 3
            ;;
        --renderer-archive)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_ARCHIVE ]] || {
                printf 'package-sdk.sh: only one --renderer-archive may be supplied\n' >&2
                exit 2
            }
            RENDERER_ARCHIVE=$2
            shift 2
            ;;
        --renderer-build-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_BUILD_DIR ]] || {
                printf 'package-sdk.sh: only one --renderer-build-dir may be supplied\n' >&2
                exit 2
            }
            RENDERER_BUILD_DIR=$2
            shift 2
            ;;
        --renderer-provenance)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_PROVENANCE ]] || {
                printf 'package-sdk.sh: only one --renderer-provenance may be supplied\n' >&2
                exit 2
            }
            RENDERER_PROVENANCE=$2
            shift 2
            ;;
        --renderer-source-dir)
            (($# >= 2)) || { usage >&2; exit 2; }
            [[ -z $RENDERER_SOURCE_DIR ]] || {
                printf 'package-sdk.sh: only one --renderer-source-dir may be supplied\n' >&2
                exit 2
            }
            RENDERER_SOURCE_DIR=$2
            shift 2
            ;;
        --allow-dirty)
            ALLOW_DIRTY=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            printf 'package-sdk.sh: unknown argument: %s\n' "$1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ -n $LARGE_CUBIN_BASE && ( -n $RENDERER_ARCHIVE || -n $RENDERER_BUILD_DIR ||
                                -n $RENDERER_PROVENANCE || -n $RENDERER_SOURCE_DIR ) ]]; then
    printf 'package-sdk.sh: --large-cubin-renderer conflicts with other renderer options\n' >&2
    exit 2
fi
if [[ -n $RENDERER_ARCHIVE && ( -n $RENDERER_BUILD_DIR || -n $RENDERER_PROVENANCE ) ]]; then
    printf 'package-sdk.sh: upstream archive and self-built renderer options are mutually exclusive\n' >&2
    exit 2
fi
if [[ -n $RENDERER_BUILD_DIR && -z $RENDERER_PROVENANCE ]] ||
   [[ -z $RENDERER_BUILD_DIR && -n $RENDERER_PROVENANCE ]]; then
    printf 'package-sdk.sh: --renderer-build-dir and --renderer-provenance must be supplied together\n' >&2
    exit 2
fi
if [[ -n $RENDERER_SOURCE_DIR && -z $RENDERER_BUILD_DIR ]]; then
    printf 'package-sdk.sh: --renderer-source-dir requires --renderer-build-dir\n' >&2
    exit 2
fi

resolve_directory() {
    local requested=$1
    if [[ $requested != /* ]]; then
        requested="$PWD/$requested"
    fi
    (CDPATH='' cd -- "$requested" && pwd -P)
}

resolve_file() {
    local requested=$1
    local parent
    if [[ $requested != /* ]]; then
        requested="$PWD/$requested"
    fi
    parent=$(CDPATH='' cd -- "$(dirname "$requested")" && pwd -P) || return 1
    printf '%s/%s\n' "$parent" "$(basename "$requested")"
}

fail() {
    printf 'package-sdk.sh: %s\n' "$*" >&2
    exit 1
}

provenance_value() {
    local key=$1
    local file=$2
    local count
    count=$(awk -F= -v wanted="$key" '$1 == wanted { count++ } END { print count + 0 }' "$file")
    [[ $count == 1 ]] || fail "renderer provenance needs exactly one $key entry"
    awk -F= -v wanted="$key" '$1 == wanted { sub(/^[^=]*=/, ""); print }' "$file"
}

BUILD_DIR=$(resolve_directory "$BUILD_DIR") || fail 'build directory does not exist'
mkdir -p "$OUTPUT_DIR"
OUTPUT_DIR=$(resolve_directory "$OUTPUT_DIR") || fail 'cannot resolve output directory'

self_renderer_candidate=
self_renderer_raw_sha256=
self_renderer_sha256=
self_renderer_provenance_sha256=
self_renderer_test_report=
self_renderer_test_report_sha256=
self_renderer_virtual52_cubin=
if [[ -n $RENDERER_BUILD_DIR ]]; then
    RENDERER_BUILD_DIR=$(resolve_directory "$RENDERER_BUILD_DIR") || fail 'renderer build directory does not exist'
    RENDERER_SOURCE_DIR=$(resolve_directory "${RENDERER_SOURCE_DIR:-$REPO_ROOT}") ||
        fail 'renderer source directory does not exist'
    [[ $(git -C "$RENDERER_SOURCE_DIR" rev-parse --show-toplevel) == "$RENDERER_SOURCE_DIR" ]] ||
        fail 'renderer source directory must be the root of its checkout'
    RENDERER_PROVENANCE=$(resolve_file "$RENDERER_PROVENANCE") || fail 'renderer provenance path does not resolve'
    [[ -f $RENDERER_PROVENANCE && ! -L $RENDERER_PROVENANCE ]] ||
        fail "renderer provenance is missing or not a regular file: $RENDERER_PROVENANCE"
    for required_renderer_file in \
        libvulkan_nouveau.dylib source-inputs.txt exports.txt BUILD.txt nvk-rust-crates.txt mesa/docs/license.rst; do
        [[ -f $RENDERER_BUILD_DIR/$required_renderer_file && ! -L $RENDERER_BUILD_DIR/$required_renderer_file ]] ||
            fail "self-built renderer output is missing: $RENDERER_BUILD_DIR/$required_renderer_file"
    done
    renderer_signed_candidate="$RENDERER_BUILD_DIR/signed/libvulkan_nouveau.dylib"
    if [[ -f $renderer_signed_candidate && ! -L $renderer_signed_candidate ]]; then
        self_renderer_candidate=$renderer_signed_candidate
    else
        self_renderer_candidate="$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib"
    fi

    self_renderer_schema=$(provenance_value schema "$RENDERER_PROVENANCE")
    [[ $self_renderer_schema == nvk-self-renderer-v1 ]] || fail "unsupported self-built renderer provenance schema: $self_renderer_schema"
    self_renderer_source_project=$(provenance_value source_project "$RENDERER_PROVENANCE")
    [[ -n $self_renderer_source_project ]] || fail 'renderer provenance source_project is empty'
    source_project_lower=$(tr '[:upper:]' '[:lower:]' <<< "$self_renderer_source_project")
    [[ $source_project_lower != *nullmoth/nvidia-macos-driver* ]] ||
        fail 'self-built renderer provenance must not claim the NullMoth upstream repository'
    self_renderer_source_revision=$(provenance_value source_revision "$RENDERER_PROVENANCE")
    [[ $self_renderer_source_revision =~ ^[0-9a-f]{40}$ ]] || fail 'renderer provenance source_revision must be a full 40-digit git commit'
    self_renderer_source_dirty=$(provenance_value source_dirty "$RENDERER_PROVENANCE")
    [[ $self_renderer_source_dirty == clean ]] || fail 'self-built renderer requires a clean source revision'
    self_renderer_builder_sha256=$(provenance_value build_script_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_builder_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance build_script_sha256 must be 64 hexadecimal digits'
    self_renderer_raw_sha256=$(provenance_value renderer_raw_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_raw_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance renderer_raw_sha256 must be 64 hexadecimal digits'
    self_renderer_sha256=$(provenance_value renderer_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance renderer_sha256 must be 64 hexadecimal digits'
    actual_renderer_raw_sha256=$(shasum -a 256 "$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib" | awk '{print $1}')
    actual_renderer_sha256=$(shasum -a 256 "$self_renderer_candidate" | awk '{print $1}')
    [[ $actual_renderer_raw_sha256 == "$self_renderer_raw_sha256" ]] || fail 'raw renderer SHA-256 does not match renderer provenance'
    [[ $actual_renderer_sha256 == "$self_renderer_sha256" ]] || fail 'packaged renderer SHA-256 does not match renderer provenance'
    build_record_raw_prefix=$(sed -n 's/.*sha256 \([0-9a-f][0-9a-f]*\).*/\1/p' "$RENDERER_BUILD_DIR/BUILD.txt" | head -1)
    [[ ${#build_record_raw_prefix} == 8 && $self_renderer_raw_sha256 == "$build_record_raw_prefix"* ]] ||
        fail 'BUILD.txt raw renderer SHA prefix does not match the raw renderer'

    self_renderer_virtual52_sha256=$(provenance_value virtual52_sha256 "$RENDERER_PROVENANCE")
    [[ $self_renderer_virtual52_sha256 =~ ^[0-9a-f]{64}$ ]] || fail 'renderer provenance virtual52_sha256 must be 64 hexadecimal digits'
    self_renderer_virtual52_relative=$(provenance_value virtual52_cubin "$RENDERER_PROVENANCE")
    [[ $self_renderer_virtual52_relative != /* && $self_renderer_virtual52_relative != *../* &&
       $self_renderer_virtual52_relative != ../* && $self_renderer_virtual52_relative != */.. ]] ||
        fail 'virtual52_cubin must be a relative path inside the provenance directory'
    provenance_directory=$(dirname "$RENDERER_PROVENANCE")
    self_renderer_virtual52_cubin=$(resolve_file "$provenance_directory/$self_renderer_virtual52_relative") ||
        fail 'virtual52 cubin path does not resolve'
    [[ -f $self_renderer_virtual52_cubin && ! -L $self_renderer_virtual52_cubin ]] ||
        fail "raw virtual sm_52 cubin is missing or not a regular file: $self_renderer_virtual52_cubin"
    actual_virtual52_sha256=$(shasum -a 256 "$self_renderer_virtual52_cubin" | awk '{print $1}')
    [[ $actual_virtual52_sha256 == "$self_renderer_virtual52_sha256" ]] || fail 'raw virtual sm_52 cubin SHA-256 does not match renderer provenance'
    [[ $(provenance_value virtual52_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer virtual sm_52 hardware gate did not pass'
    [[ $(provenance_value external_call_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer external-call hardware gate did not pass'
    self_renderer_external_call_values=$(provenance_value external_call_values "$RENDERER_PROVENANCE")
    self_renderer_external_call_pass=${self_renderer_external_call_values%%/*}
    self_renderer_external_call_total=${self_renderer_external_call_values#*/}
    [[ $self_renderer_external_call_pass =~ ^[1-9][0-9]*$ &&
       $self_renderer_external_call_pass == "$self_renderer_external_call_total" ]] ||
        fail 'external_call_values must report a nonzero N/N pass count'
    [[ $(provenance_value numba_sin_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba sin gate did not pass'
    self_renderer_numba_sin_count=$(provenance_value numba_sin_count "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_sin_count =~ ^[1-9][0-9]*$ ]] || fail 'numba_sin_count must be positive'
    self_renderer_numba_sin_error=$(provenance_value numba_sin_max_abs_error "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_sin_error =~ ^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]] || fail 'numba_sin_max_abs_error must be numeric'
    [[ $(provenance_value numba_sin_guard "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba sin guard check did not pass'
    [[ $(provenance_value numba_nextafter_gate "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba nextafter gate did not pass'
    self_renderer_numba_nextafter_count=$(provenance_value numba_nextafter_count "$RENDERER_PROVENANCE")
    [[ $self_renderer_numba_nextafter_count =~ ^[1-9][0-9]*$ ]] || fail 'numba_nextafter_count must be positive'
    [[ $(provenance_value numba_nextafter_bitwise "$RENDERER_PROVENANCE") == PASS ]] || fail 'renderer Numba nextafter bitwise check did not pass'
    self_renderer_test_report_relative=$(provenance_value test_report "$RENDERER_PROVENANCE")
    [[ $self_renderer_test_report_relative != /* && $self_renderer_test_report_relative != *../* && $self_renderer_test_report_relative != ../* ]] ||
        fail 'test_report must be a relative path inside the provenance directory'
    provenance_directory=$(dirname "$RENDERER_PROVENANCE")
    self_renderer_test_report=$(resolve_file "$provenance_directory/$self_renderer_test_report_relative") || fail 'renderer test report path does not resolve'
    [[ -f $self_renderer_test_report && ! -L $self_renderer_test_report ]] ||
        fail "renderer raw hardware test report is missing or not a regular file: $self_renderer_test_report"
    self_renderer_test_report_sha256=$(shasum -a 256 "$self_renderer_test_report" | awk '{print $1}')
    self_renderer_provenance_sha256=$(shasum -a 256 "$RENDERER_PROVENANCE" | awk '{print $1}')
fi

git_commit=$(git -C "$REPO_ROOT" rev-parse HEAD)
[[ $git_commit =~ ^[0-9a-f]{40}$ ]] || fail 'cannot determine the source commit'
git_short=${git_commit:0:12}

# Track the source and packaging inputs for this SDK.
git_input_paths=(
    LICENSE
    cuda/
    licenses/nvk-rust-crates.txt
    dlss/elfhost.c
    dlss/elfhost.h
    dlss/lnxlibc.c
    dlss/lnxlibc.h
    dlss/zstd/
)
dirty_inputs=$(git -C "$REPO_ROOT" status --porcelain=v1 --untracked-files=all \
    --ignore-submodules=all -- "${git_input_paths[@]}")
git_dirty=0
[[ -z $dirty_inputs ]] || git_dirty=1

if ((git_dirty && !ALLOW_DIRTY)); then
    printf 'Dirty SDK inputs:\n%s\n' "$dirty_inputs" >&2
    fail 'SDK inputs are dirty; commit them or pass --allow-dirty for a clearly labeled local snapshot'
fi

if ((git_dirty)); then
    dirty_suffix="$(date -u '+dirty-%Y%m%dT%H%M%SZ')-pid$$"
    revision="$git_short-$dirty_suffix"
    tree_state=dirty
else
    revision=$git_short
    tree_state=clean
fi

if [[ -n $RENDERER_ARCHIVE ]]; then
    revision="${revision}-nvk3.1"
elif [[ -n $LARGE_CUBIN_BASE ]]; then
    revision="${revision}-nvk-large-cubin"
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    revision="${revision}-nvk-self-${self_renderer_sha256:0:8}"
fi

package_name="nvk-cuda-sdk-sm86-macos-x86_64-$revision"
archive_name="$package_name.tar.gz"
archive_path="$OUTPUT_DIR/$archive_name"
checksum_path="$archive_path.sha256"
[[ ! -e $archive_path && ! -L $archive_path ]] || fail "refusing to replace $archive_path"
[[ ! -e $checksum_path && ! -L $checksum_path ]] || fail "refusing to replace $checksum_path"

for tool in clang codesign lipo otool python3 shasum sort tar; do
    command -v "$tool" >/dev/null 2>&1 || fail "required macOS tool is missing: $tool"
done

renderer_archive_listing=
renderer_archive_checksums=
renderer_archive_member_count() {
    awk -v member="$1" '$0 == member { count++ } END { print count + 0 }' \
        <<< "$renderer_archive_listing"
}
renderer_archive_member_sha256() {
    local member=$1
    local relative=${member#pkgroot/}
    local digest
    digest=$(awk -v path="$relative" \
        '$2 == path { count++; value = $1 } END { if (count != 1) exit 1; print value }' \
        <<< "$renderer_archive_checksums") || return 1
    [[ $digest =~ ^[0-9a-f]{64}$ ]] || return 1
    printf '%s\n' "$digest"
}

if [[ -n $RENDERER_ARCHIVE ]]; then
    RENDERER_ARCHIVE=$(resolve_file "$RENDERER_ARCHIVE") || fail 'renderer archive path does not resolve'
    [[ -f $RENDERER_ARCHIVE && ! -L $RENDERER_ARCHIVE ]] ||
        fail "renderer archive is missing or not a regular file: $RENDERER_ARCHIVE"
    actual_archive_sha256=$(shasum -a 256 "$RENDERER_ARCHIVE" | awk '{print $1}')
    [[ $actual_archive_sha256 == "$RENDERER_ARCHIVE_SHA256" ]] ||
        fail "renderer archive SHA-256 mismatch: $actual_archive_sha256"
    renderer_archive_listing=$(tar -tzf "$RENDERER_ARCHIVE") ||
        fail 'cannot list the renderer archive'
    [[ $(renderer_archive_member_count pkgroot/SHA256SUMS) == 1 ]] ||
        fail 'renderer archive must contain exactly one pkgroot/SHA256SUMS'
    renderer_archive_checksums=$(tar -xOzf "$RENDERER_ARCHIVE" pkgroot/SHA256SUMS) ||
        fail 'cannot read upstream renderer checksums'
    renderer_members=(
        "$RENDERER_MEMBER"
        pkgroot/licenses/Mesa-license.rst
        pkgroot/licenses/NOTICE.txt
        pkgroot/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt
    )
    for member in "${renderer_members[@]}"; do
        [[ $(renderer_archive_member_count "$member") == 1 ]] ||
            fail "renderer archive must contain exactly one $member"
        renderer_member_sha=$(renderer_archive_member_sha256 "$member") ||
            fail "upstream checksum manifest has no unique SHA-256 for $member"
        if [[ $member == "$RENDERER_MEMBER" && $renderer_member_sha != "$RENDERER_MEMBER_SHA256" ]]; then
            fail "upstream manifest renderer hash mismatch: $renderer_member_sha"
        fi
    done
    verify_nak_license_sha=$(shasum -a 256 "$REPO_ROOT/licenses/nvk-rust-crates.txt" | awk '{print $1}')
    [[ $verify_nak_license_sha == "$NAK_LICENSE_SHA256" ]] ||
        fail "pinned NullMoth NAK license notice differs from v3.1 source: $verify_nak_license_sha"
fi

required_build_files=(
    libcuda_nvk.dylib
    libcudart_nvk.dylib
    libcublas_nvk.dylib
    libcublasLt_nvk.dylib
    libcudnn_nvk.dylib
    libcufft_nvk.dylib
    libcurand_nvk.dylib
    libcusparse_nvk.dylib
    libcusolver_nvk.dylib
    libnvvm_nvk.dylib
    libnvrtc_nvk.dylib
    libnvJitLink_nvk.dylib
    libcupti_nvk.dylib
    cuda_kernel_trace_gpu
    cupti_runtime_driver_join_gpu
    ptxjit
    cuda_jit_flags_gpu
    driver_link_max_registers_gpu
    nvvm_compile
    nvrtc_compile
    nvjitlink_worker
    nvvm_abi
    nvvm_vector
    driver_link
    driver_library
    driver_module_introspection
    stream_metadata_identity_gpu
    stream_metadata_identity_gpu_ptds
    runtime_library
    driver_proc_address
    driver_copy3d
    driver_copy3d_ptds
    driver_copy2d
    driver_copy2d_ptds
    driver_vmm
    pointer_attributes
    driver_unified_copy
    driver_unified_copy_ptds
    batch_copy
    batch_copy_ptds
    cuda_arrays
    cuda_arrays_ptds
    graph_upload
    graph_upload_ptds
    graph_replay_timing
    context_events
    context_events_ptds
    graph_symbols
    graph_symbols_ptds
    graph_symbol_lifetime
    sparse_arrays
    sparse_arrays_ptds
    mipmapped_arrays
    mipmapped_arrays_ptds
    runtime_graph_dependencies
    nvrtc_compile_run
    nvrtc_extended_abi
    nvrtc_pch_artifact
    nvrtc_flow_callback
    nvrtc_type_name
    nvrtc_lto
    nvjitlink_public
    vector_add
    function_resources
    matmul
    runtime_matmul
    gemm_ex
    cublas_gemm_batched_ex
    cublas_gemm_batched_wide_gpu
    cublas_gemm_grouped_gpu
    cublas_gemm_vector_gpu
    device_local_transfers
    cublas_vector_timing
    cublas_gemm_i8_gpu
    cublas_strsm_batched
    cublas_geqrf_batched_gpu
    cublas_gels_batched_gpu
    cublas_dgemm_double_gpu
    cublas_complex_gemm_gpu
    cublas_vectors
    cublas_vectors_double
    cublas_reductions
    cublas_reductions_double
    cublas_complex_dot_gpu
    cublas_complex_gemv_gpu
    cublas_gemv_strided_batched_gpu
    cublas_trsm_typed_gpu
    cublas_lu_batched_gpu
    cublaslt_matmul
    cublaslt_gemm_i8_gpu
    cublaslt_algo_gpu
    cublaslt_transform_gpu
    cublaslt_gemm_packed_i8_gpu
    cublaslt_fp8_scaled
    blas_handle
    default_stream_handles
    pitched_copy
    pitched_copy3d
    pitched_copy3d_ptds
    pitched_memset
    pitched_memset_ptds
    driver_memset_16_32
    driver_memset_16_32_ptds
    cuda_graph_memset_nodes
    cuda_graph_memcpy_nodes
    pitched_alloc
    device_attributes
    device_pci
    device_flags
    device_va_guard
    device_max_allocation_size
    device_reset
    runtime_capabilities
    occupancy
    ggml_scale_driver
    runtime_vector_add
    cudnn_forward
    cudnn_backward
    cudnn_graph
    cudnn_softmax
    cudnn_activation
    cudnn_metadata
    cudnn_rnn_descriptor
    cudnn_rnn_lstm_f32_cuda
    cudnn_rnn_lstm_training_f32_cuda
    cudnn_reorder_filter_gpu
    cudnn_graph_cuda
    cudnn_rope
    cudnn_rope_dynamic
    cudnn_spatial_transformer_gpu
    cudnn_runtime_error
    cudnn_gnn_agg_simple_cuda
    cudnn_gnn_mha_gat_cuda
    cudnn_gnn_mha_gat_backward_cuda
    cudnn_gnn_mha_gat_v2_cuda
    cudnn_gnn_mha_gat_v2_backward_cuda
    cudnn_attn_f32_gpu_regression
    cudnn_mha_training_f32_gpu_regression
    cudnn_mha_training_projected_f32_gpu_regression
    cudnn_b2b_causal_conv1d_gpu
    cudnn_fft_causal_conv1d_gpu
    cudnn_fft_causal_conv1d_backward_gpu
    cudnn_longfft_causal_conv1d_size_query
    cudnn_longfft_causal_conv1d_gpu
    cudnn_legacy_fusedops_bn_finalize_gpu
    cudnn_rnn_tanh_f32_cuda
    cudnn_rnn_tanh_training_f32_cuda
    cudnn_rnn_dynamic_f32_cuda
    cudnn_gnn_agg_maxmin_cuda
    cudnn_ctc_gpu_regression
    cudnn_causal_conv1d_gpu_regression
    cudnn_causal_conv1d_nwh_gpu_regression
    cudnn_seq_data
    cudnn_error_callback
    cudnn_transform_tensor
    cudnn_transform_tensor_ex
    cudnn_transform_tensor_rank5_gpu
    cudnn_derive_filter_regression
    cudnn_folded_conv_backward_data_probe
    cudnn_conv2d_backward_fft_gpu
    cudnn_im2col
    cudnn_normalization
    cudnn_lrn_reference
    cudnn_divnorm_cpu_oracle
    cudnn_divnorm_gpu
    cudnn_reduce
    cudnn_reduce_half_float
    cudnn_dropout
    cudnn_convolution_bias_activation
    cudnn_pooling
    cudnn_batchnorm
    cudnn_batchnorm_ex
    cudnn_batchnorm_training_mixed_gpu
    cudnn_batchnorm_rank5_gpu
    cudnn_batchnorm_inference_rank5_gpu
    cudnn_activation_rank5_gpu
    cudnn_batchnorm_inference_mixed_gpu
    cudnn_norm
    cudnn_norm_backward
    cudnn_sdpa
    cudnn_matmul_overrides
    cudnn_fp8_decode
    cudnn_sdpa_fp8
    cudnn_sdpa_fp8_composite
    cudnn_diagonal_band
    clang_host_vector_add
    runtime_launch_config
    legacy_argument_sizes
    stream_events
    cuda_graph
    stream_capture_dependencies_cpu
    stream_capture_to_graph_cpu
    stream_capture_to_graph_rtx
    stream_capture_dependencies_resolver
    cuda_graph_clone
    cuda_graph_child
    cuda_graph_mutation
    cuda_graph_node_set_params
    cuda_graph_generic_nodes
    cuda_graph_exec_kernel_params
    cuda_graph_kernel_node_params_gpu
    cuda_graph_kernel_node_params_runtime_gpu
    cuda_graph_exec_event_setters
    cuda_graph_host_nodes_gpu
    cuda_graph_node_enabled
    cuda_profiler_control
    cuda_device_discovery_threads
    cuda_host_function
    cuda_multihost_graph
    generic_address_spaces
    graph_dot
    library_streams
    async_memory
    memory_pools
    graph_memory
    fft
    fft_double
    fft_plan_many
    fft_xt_workarea
    cufft_xt_low_precision
    cufft_xt_size_many
    cufft_library_metadata
    cufft_plan_many64_abi
    cufft_plan_many64_gpu
    cufft_rank3_cpu
    cufft_plan3d_abi
    cufft_plan3d_c2c_gpu
    cufft_plan3d_z2z_gpu
    cufft_plan3d_real_gpu
    cufft_rank3_real_cpu
    cufft_plan3d_real64_gpu
    cufft_plan3d_padded_gpu
    cufft_embedded_complex_gpu
    cufft_rank3_real64_cpu
    cufft_estimate_cpu
    cudnn_op_tensor
    cudnn_tensor_utilities
    curand_philox
    cusparse_spmv
    cusparse_spmm
    cusparse_coo
    cusparse_spsv
    cusparse_legacy_gpu
    cusparse_csrgeam2_gpu
    cusparse_bsrmm_gpu
    cusparse_bsrsv2_gpu
    cusparse_bsrsv2_complex_gpu
    cusparse_bsrsm2_gpu
    cusparse_bsrsv2_oracle_test
    cusparse_legacy_sort_gpu
    cusparse_legacy_csr_sort_gpu
    cusparse_spsm_gpu
    cusparse_sddmm_gpu
    cusparse_spgemm
    cusolver_cholesky
    cusolver_cholesky_batched_gpu
    cusolver_complex_cholesky_gpu
    cusolver_potri
    cusolver_lu
    cusolver_complex_lu_gpu
    cusolver_qr
    cusolver_xgeqrf_generic_gpu
    cusolver_complex_geqrf_gpu
    cusolver_complex_ungqr_gpu
    cusolver_complex_unmqr_gpu
    cusolver_eigen_gpu
    cusolver_eigen_oracle_test
    cusolver_syevj_gpu
    cusolver_gesvda_gpu
    cusolver_sytrs_gpu
    cusolver_gesvdj_gpu
    cusolver_gesvda_oracle_test
    cusolver_orgqr
    cusolver_ormqr
    cusolver_gesvd_gpu
    cusolver_complex_gesvd_gpu
    make_nvfatbin
    make_module_fatbin
    module_fatbin_gpu
    host_register
)
for name in "${required_build_files[@]}"; do
    [[ -f $BUILD_DIR/$name && ! -L $BUILD_DIR/$name ]] || fail "missing built file: $BUILD_DIR/$name"
done

stage=$(mktemp -d "${TMPDIR:-/tmp}/nvk-cuda-sdk-stage.XXXXXX")
temporary_archive="$OUTPUT_DIR/.$archive_name.tmp.$$"
temporary_checksum="$OUTPUT_DIR/.$archive_name.sha256.tmp.$$"
published_archive=

cleanup() {
    rm -rf "$stage"
    rm -f "$temporary_archive" "$temporary_checksum"
    if [[ -n $published_archive && -e $published_archive && ! -e $checksum_path ]]; then
        rm -f "$published_archive"
    fi
}
trap cleanup EXIT

package_root="$stage/$package_name"
if [[ -n $LARGE_CUBIN_BASE ]]; then
    mkdir -p "$package_root"
    python3 "$SCRIPT_DIR/renderer/stage_large_cubin.py" \
        "$LARGE_CUBIN_BASE" "$LARGE_CUBIN_OVERLAY" "$package_root/renderer" \
        > "$stage/renderer-version" || fail 'could not stage the large-cubin renderer'
fi
mkdir -p \
    "$package_root/bin" \
    "$package_root/include" \
    "$package_root/examples" \
    "$package_root/tests" \
    "$package_root/dlss" \
    "$package_root/cuda/kernels/macuda" \
    "$package_root/cuda/kernels/cudnn" \
    "$package_root/cuda/kernels/cufft" \
    "$package_root/cuda/kernels/cusolver" \
    "$package_root/licenses/macuda"

copy_built() {
    local name=$1
    install -m 755 "$BUILD_DIR/$name" "$package_root/bin/$name"
}

copy_source() {
    local source=$1
    local destination=$2
    local mode=${3:-644}
    local source_dir=${4:-$REPO_ROOT}
    [[ -f $source_dir/$source && ! -L $source_dir/$source ]] ||
        fail "missing or non-regular source input: $source"
    mkdir -p "$(dirname "$package_root/$destination")"
    install -m "$mode" "$source_dir/$source" "$package_root/$destination"
}

for name in "${required_build_files[@]}"; do
    copy_built "$name"
done

for link in libcuda libcudart libcublas libcublasLt libcudnn libcufft libcurand libcusparse libcusolver libnvvm libnvrtc libnvJitLink libcupti; do
    ln -s "${link}_nvk.dylib" "$package_root/bin/$link.dylib"
    [[ $(readlink "$package_root/bin/$link.dylib") == "${link}_nvk.dylib" &&
        -e $package_root/bin/$link.dylib ]] || fail "invalid compatibility symlink: $link.dylib"
done

copy_source cuda/cuda_subset.h include/cuda_subset.h
copy_source cuda/cuda_subset.h include/cuda.h
copy_source cuda/include/cuda_runtime.h include/cuda_runtime.h
copy_source cuda/include/cuda_runtime_api.h include/cuda_runtime_api.h
copy_source cuda/include/cuda_profiler_api.h include/cuda_profiler_api.h
for header in cupti.h cupti_activity.h cupti_result.h cupti_version.h; do
    copy_source "cuda/include/$header" "include/$header"
done
copy_source cuda/include/cublas_v2.h include/cublas_v2.h
copy_source cuda/include/cuComplex.h include/cuComplex.h
copy_source cuda/include/library_types.h include/library_types.h
copy_source cuda/include/cusparse.h include/cusparse.h
copy_source cuda/include/cusolver_common.h include/cusolver_common.h
copy_source cuda/include/cusolverDn.h include/cusolverDn.h
copy_source cuda/include/cublasLt.h include/cublasLt.h
copy_source cuda/include/cudnn.h include/cudnn.h
copy_source cuda/include/cudnn_graph.h include/cudnn_graph.h
copy_source cuda/include/cudnn_backend.h include/cudnn_backend.h
copy_source cuda/include/cudnn_gnn_ops.h include/cudnn_gnn_ops.h
copy_source cuda/include/cudnn_gnn_mha_gat.h include/cudnn_gnn_mha_gat.h
copy_source cuda/include/cudnn_gnn_mha_gat_backward.h include/cudnn_gnn_mha_gat_backward.h
copy_source cuda/include/cudnn_gnn_mha_gat_v2.h include/cudnn_gnn_mha_gat_v2.h
copy_source cuda/include/cudnn_gnn_mha_gat_v2_backward.h include/cudnn_gnn_mha_gat_v2_backward.h
copy_source cuda/include/cudnn_attn.h include/cudnn_attn.h
copy_source cuda/include/cudnn_subquadratic_ops.h include/cudnn_subquadratic_ops.h
copy_source cuda/include/cudnn_fft_causal_conv1d.h include/cudnn_fft_causal_conv1d.h
copy_source cuda/include/cudnn_fft_causal_conv1d_backward.h include/cudnn_fft_causal_conv1d_backward.h
copy_source cuda/include/cudnn_longfft_causal_conv1d.h include/cudnn_longfft_causal_conv1d.h
copy_source cuda/include/cufft.h include/cufft.h
copy_source cuda/include/cufftXt.h include/cufftXt.h
copy_source cuda/include/curand.h include/curand.h
copy_source cuda/include/nvvm.h include/nvvm.h
copy_source cuda/include/nvrtc.h include/nvrtc.h
copy_source cuda/include/nvJitLink.h include/nvJitLink.h

copy_source cuda/vector_add.c examples/vector_add.c
copy_source cuda/matmul.c examples/matmul.c
copy_source cuda/runtime_vector_add.cpp examples/runtime_vector_add.cpp
copy_source cuda/tests/runtime_matmul.c tests/runtime_matmul.c
copy_source cuda/tests/gemm_ex.c tests/gemm_ex.c
copy_source cuda/tests/cublas_gemm_batched_ex.c tests/cublas_gemm_batched_ex.c
copy_source cuda/tests/cublas_gemm_batched_wide_gpu.cpp tests/cublas_gemm_batched_wide_gpu.cpp
copy_source cuda/tests/cublas_gemm_grouped_gpu.c tests/cublas_gemm_grouped_gpu.c
copy_source cuda/tests/cublas_gemm_vector_gpu.c tests/cublas_gemm_vector_gpu.c
copy_source cuda/tests/device_local_transfers.c tests/device_local_transfers.c
copy_source cuda/tests/cublas_vector_timing.c tests/cublas_vector_timing.c
copy_source cuda/tests/cublas_gemm_i8_gpu.c tests/cublas_gemm_i8_gpu.c
copy_source cuda/tests/cublas_strsm_batched.c tests/cublas_strsm_batched.c
copy_source cuda/tests/cublas_geqrf_batched_gpu.c tests/cublas_geqrf_batched_gpu.c
copy_source cuda/tests/cublas_geqrf_batched_official_abi.c tests/cublas_geqrf_batched_official_abi.c
copy_source cuda/tests/build_cublas_geqrf_batched_host_fixtures.sh tests/build_cublas_geqrf_batched_host_fixtures.sh 755
copy_source cuda/tests/cublas_gels_batched_gpu.c tests/cublas_gels_batched_gpu.c
copy_source cuda/tests/cublas_gels_batched_official_abi.c tests/cublas_gels_batched_official_abi.c
copy_source cuda/tests/build_cublas_gels_batched_host_fixtures.sh tests/build_cublas_gels_batched_host_fixtures.sh 755
copy_source cuda/tests/cublas_dgemm_double_gpu.c tests/cublas_dgemm_double_gpu.c
copy_source cuda/tests/cublas_dgemm_double_abi.c tests/cublas_dgemm_double_abi.c
copy_source cuda/tests/cublas_complex_gemm_gpu.c tests/cublas_complex_gemm_gpu.c
copy_source cuda/tests/cublas_complex_gemm_abi.c tests/cublas_complex_gemm_abi.c
copy_source cuda/tests/cublas_vectors.c tests/cublas_vectors.c
copy_source cuda/tests/cublas_vectors_double.c tests/cublas_vectors_double.c
copy_source cuda/tests/cublas_reductions.c tests/cublas_reductions.c
copy_source cuda/tests/cublas_reductions_double.c tests/cublas_reductions_double.c
copy_source cuda/tests/cublas_complex_dot_gpu.c tests/cublas_complex_dot_gpu.c
copy_source cuda/tests/cublas_complex_dot_abi.c tests/cublas_complex_dot_abi.c
copy_source cuda/tests/cublas_complex_gemv_gpu.c tests/cublas_complex_gemv_gpu.c
copy_source cuda/tests/cublas_gemv_strided_batched_gpu.c tests/cublas_gemv_strided_batched_gpu.c
copy_source cuda/tests/cublas_trsm_typed_gpu.c tests/cublas_trsm_typed_gpu.c
copy_source cuda/tests/cublas_trsm_typed_abi.c tests/cublas_trsm_typed_abi.c
copy_source cuda/tests/cublas_trsm_typed_oracle.c tests/cublas_trsm_typed_oracle.c
copy_source cuda/tests/cublas_trsm_typed_oracle.h tests/cublas_trsm_typed_oracle.h
copy_source cuda/tests/cublas_lu_batched_gpu.c tests/cublas_lu_batched_gpu.c
copy_source cuda/tests/cublas_lu_batched_official_abi.c tests/cublas_lu_batched_official_abi.c
copy_source cuda/tests/cublas_complex_gemv_abi.c tests/cublas_complex_gemv_abi.c
copy_source cuda/tests/cublaslt_matmul.c tests/cublaslt_matmul.c
copy_source cuda/tests/cublaslt_gemm_i8_gpu.c tests/cublaslt_gemm_i8_gpu.c
copy_source cuda/tests/cublaslt_algo_gpu.c tests/cublaslt_algo_gpu.c
copy_source cuda/tests/cublaslt_transform_gpu.c tests/cublaslt_transform_gpu.c
copy_source cuda/tests/cublaslt_gemm_packed_i8_gpu.c tests/cublaslt_gemm_packed_i8_gpu.c
copy_source cuda/tests/cublaslt_fp8_scaled.cpp tests/cublaslt_fp8_scaled.cpp
for component in blas_handle default_stream_handles pitched_copy pitched_copy3d pitched_memset pitched_alloc device_attributes device_pci device_flags; do
    copy_source "cuda/tests/$component.c" "tests/$component.c"
done
copy_source cuda/tests/runtime_capabilities.c tests/runtime_capabilities.c
copy_source cuda/tests/occupancy.cpp tests/occupancy.cpp
copy_source cuda/tests/occupancy_kernel.cu tests/occupancy_kernel.cu
copy_source cuda/runtime_occupancy.c cuda/runtime_occupancy.c
for component in README.md CMakeLists.txt build-backend.cmake ggml_graph_client.cpp ggml_q4k_preflight.cpp \
    qwen3_gguf.cpp QWEN3-8B.md \
    source.sha256 quantize-registration-abi.txt quantize-split-glue.c.in assemble-quantize-split.py \
    prepare-cuda-max-allocation-adapter.py ggml_cuda_max_allocation_preflight.cpp trace-graph-replay.c; do
    copy_source "cuda/tests/ggml-graph/$component" "tests/ggml-graph/$component"
done
copy_source cuda/tests/ggml-graph/build-operator-probe.sh tests/ggml-graph/build-operator-probe.sh 755
copy_source cuda/tests/ggml-graph/build-qwen3-gguf.sh tests/ggml-graph/build-qwen3-gguf.sh 755
copy_source cuda/tests/ggml-graph/build-quantize-split.sh tests/ggml-graph/build-quantize-split.sh 755
copy_source cuda/tests/ggml-graph/build-cuda-max-allocation-adapter.sh tests/ggml-graph/build-cuda-max-allocation-adapter.sh 755
copy_source cuda/tests/ggml-graph/stage-llama-framework.py tests/ggml-graph/stage-llama-framework.py 755
copy_source cuda/kernels/compile-cu-object.sh bin/compile-cu-object 755
copy_source cuda/tests/verify_host_entries_test.py tests/verify_host_entries_test.py
copy_source cuda/kernels/verify_host_entries.py bin/verify_host_entries.py 755
for component in README.md scale_driver.c scale_ggml_wrapper.cpp scale.sm_86.cubin LICENSE.llama.cpp; do
    copy_source "cuda/tests/llama-scale/$component" "tests/llama-scale/$component"
done
for component in rebuild-scale.sh run_ggml_wrapper.sh; do
    copy_source "cuda/tests/llama-scale/$component" "tests/llama-scale/$component" 755
done
copy_source cuda/tests/function_resources.c tests/function_resources.c
copy_source cuda/tests/cudnn_forward.c tests/cudnn_forward.c
copy_source cuda/tests/cudnn_backward.c tests/cudnn_backward.c
copy_source cuda/tests/cudnn_graph.c tests/cudnn_graph.c
copy_source cuda/tests/cudnn_norm.c tests/cudnn_norm.c
copy_source cuda/tests/cudnn_norm_backward.c tests/cudnn_norm_backward.c
copy_source cuda/tests/cudnn_sdpa.cpp tests/cudnn_sdpa.cpp
copy_source cuda/tests/cudnn_matmul_overrides.cpp tests/cudnn_matmul_overrides.cpp
copy_source cuda/tests/cudnn_fp8_decode.cpp tests/cudnn_fp8_decode.cpp
copy_source cuda/tests/cudnn_sdpa_fp8.cpp tests/cudnn_sdpa_fp8.cpp
copy_source cuda/tests/cudnn_sdpa_fp8_composite.cpp tests/cudnn_sdpa_fp8_composite.cpp
copy_source cuda/tests/cudnn_diagonal_band.cpp tests/cudnn_diagonal_band.cpp
copy_source cuda/tests/cudnn_softmax.c tests/cudnn_softmax.c
copy_source cuda/tests/cudnn_activation.c tests/cudnn_activation.c
copy_source cuda/tests/cudnn_metadata.c tests/cudnn_metadata.c
copy_source cuda/tests/cudnn_rnn_descriptor.c tests/cudnn_rnn_descriptor.c
copy_source cuda/tests/cudnn_graph_cuda.c tests/cudnn_graph_cuda.c
copy_source cuda/tests/cudnn_rope.c tests/cudnn_rope.c
copy_source cuda/tests/cudnn_rope_test.h tests/cudnn_rope_test.h
copy_source cuda/tests/cudnn_rope_dynamic.cpp tests/cudnn_rope_dynamic.cpp
copy_source cuda/cudnn_api_lock.h cuda/cudnn_api_lock.h
copy_source cuda/cudnn_rnn_descriptor.c cuda/cudnn_rnn_descriptor.c
copy_source cuda/cudnn_rnn_execute.c cuda/cudnn_rnn_execute.c
copy_source cuda/cudnn_rnn_backward_execute.c cuda/cudnn_rnn_backward_execute.c
copy_source cuda/cudnn_rnn_tanh_training_internal.h cuda/cudnn_rnn_tanh_training_internal.h
copy_source cuda/cudnn_reorder_internal.h cuda/cudnn_reorder_internal.h
copy_source cuda/tests/cudnn_reorder_filter_gpu.c tests/cudnn_reorder_filter_gpu.c
copy_source cuda/tests/cudnn_reorder_filter_abi.c tests/cudnn_reorder_filter_abi.c
copy_source cuda/tests/cudnn_reorder_filter_no_reorder_oracle.c tests/cudnn_reorder_filter_no_reorder_oracle.c
for file in cudnn_rnn_lstm_f32_cuda.c cudnn_rnn_lstm_f32_official_abi.c \
    cudnn_rnn_lstm_f32_oracle.c cudnn_rnn_lstm_f32_oracle.h \
    cudnn_rnn_lstm_f32_oracle_test.c cudnn_rnn_lstm_f32_test_data.h \
    cudnn_rnn_lstm_training_f32_cuda.c cudnn_rnn_lstm_backward_f32_official_abi.c \
    cudnn_rnn_lstm_backward_f32_oracle.c cudnn_rnn_lstm_backward_f32_oracle.h \
    cudnn_rnn_lstm_backward_f32_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cudnn_spatial_transformer_gpu.c tests/cudnn_spatial_transformer_gpu.c
copy_source cuda/tests/cudnn_spatial_transformer_oracle.c tests/cudnn_spatial_transformer_oracle.c
copy_source cuda/tests/cudnn_spatial_transformer_official_abi.c tests/cudnn_spatial_transformer_official_abi.c
copy_source cuda/tests/cudnn_runtime_error.c tests/cudnn_runtime_error.c
copy_source cuda/cudnn_spatial_transformer.c cuda/cudnn_spatial_transformer.c
copy_source cuda/cudnn_gnn_ops.c cuda/cudnn_gnn_ops.c
copy_source cuda/tests/cudnn_gnn_agg_simple_cuda.c tests/cudnn_gnn_agg_simple_cuda.c
copy_source cuda/tests/cudnn_gnn_agg_simple_cpu_oracle.c tests/cudnn_gnn_agg_simple_cpu_oracle.c
copy_source cuda/tests/cudnn_gnn_agg_simple_official_abi.c tests/cudnn_gnn_agg_simple_official_abi.c
copy_source cuda/cudnn_gnn_mha_gat.c cuda/cudnn_gnn_mha_gat.c
copy_source cuda/cudnn_gnn_mha_gat_backward.c cuda/cudnn_gnn_mha_gat_backward.c
for file in cudnn_gnn_mha_gat_backward_cuda.c cudnn_gnn_mha_gat_backward_local_abi.c \
    cudnn_gnn_mha_gat_backward_official_abi.c cudnn_gnn_mha_gat_backward_oracle.c \
    cudnn_gnn_mha_gat_backward_oracle.h cudnn_gnn_mha_gat_backward_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cudnn_gnn_mha_gat_cuda.c cudnn_gnn_mha_gat_local_abi.c \
    cudnn_gnn_mha_gat_official_abi.c cudnn_gnn_mha_gat_oracle.c \
    cudnn_gnn_mha_gat_oracle.h cudnn_gnn_mha_gat_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cudnn_gnn_mha_gat_cuda.sh tests/run_cudnn_gnn_mha_gat_cuda.sh 755
copy_source cuda/cudnn_gnn_mha_gat_v2.c cuda/cudnn_gnn_mha_gat_v2.c
for file in cudnn_gnn_mha_gat_v2_cuda.c cudnn_gnn_mha_gat_v2_local_abi.c \
    cudnn_gnn_mha_gat_v2_official_abi.c cudnn_gnn_mha_gat_v2_oracle.c \
    cudnn_gnn_mha_gat_v2_oracle.h cudnn_gnn_mha_gat_v2_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/cudnn_gnn_mha_gat_v2_backward.c cuda/cudnn_gnn_mha_gat_v2_backward.c
for file in cudnn_gnn_mha_gat_v2_backward_cuda.c cudnn_gnn_mha_gat_v2_backward_local_abi.c \
    cudnn_gnn_mha_gat_v2_backward_official_abi.c cudnn_gnn_mha_gat_v2_backward_oracle.c \
    cudnn_gnn_mha_gat_v2_backward_oracle.h cudnn_gnn_mha_gat_v2_backward_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/cudnn_attn.c cuda/cudnn_attn.c
copy_source cuda/cudnn_attn_training.c cuda/cudnn_attn_training.c
copy_source cuda/cudnn_attn_training_internal.h cuda/cudnn_attn_training_internal.h
copy_source cuda/kernels/cudnn/mha_training_f32.cu cuda/kernels/cudnn/mha_training_f32.cu
copy_source cuda/kernels/cudnn/mha_training_f32.ptx cuda/kernels/cudnn/mha_training_f32.ptx
copy_source cuda/kernels/cudnn/mha_training_f32.sm_86.cubin cuda/kernels/cudnn/mha_training_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/mha_training_f32_abi.h cuda/kernels/cudnn/mha_training_f32_abi.h
copy_source cuda/kernels/cudnn/build_mha_training_f32_ptx.sh cuda/kernels/cudnn/build_mha_training_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_mha_training_f32_cubin.sh cuda/kernels/cudnn/build_mha_training_f32_cubin.sh 755
for file in cudnn_attn_f32_gpu_regression.c cudnn_attn_f32_oracle.c \
    cudnn_attn_f32_oracle.h cudnn_attn_f32_oracle_test.c cudnn_attn_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cudnn_attn_f32_gpu_regression.sh \
    tests/run_cudnn_attn_f32_gpu_regression.sh 755
copy_source cuda/tests/cudnn_mha_training_f32_gpu_regression.c tests/cudnn_mha_training_f32_gpu_regression.c
copy_source cuda/tests/cudnn_mha_training_f32_oracle.c tests/cudnn_mha_training_f32_oracle.c
copy_source cuda/tests/cudnn_mha_training_f32_oracle.h tests/cudnn_mha_training_f32_oracle.h
copy_source cuda/tests/cudnn_mha_training_f32_oracle_test.c tests/cudnn_mha_training_f32_oracle_test.c
copy_source cuda/tests/run_cudnn_mha_training_f32_gpu_regression.sh tests/run_cudnn_mha_training_f32_gpu_regression.sh 755
copy_source cuda/cudnn_b2b_causal_conv1d_fwd.c cuda/cudnn_b2b_causal_conv1d_fwd.c
copy_source cuda/cudnn_fft_causal_conv1d_fwd.c cuda/cudnn_fft_causal_conv1d_fwd.c
copy_source cuda/cudnn_fft_causal_conv1d_bwd.c cuda/cudnn_fft_causal_conv1d_bwd.c
copy_source cuda/cudnn_longfft_causal_conv1d.c cuda/cudnn_longfft_causal_conv1d.c
copy_source cuda/cudnn_legacy_fusedops.c cuda/cudnn_legacy_fusedops.c
for file in cudnn_b2b_causal_conv1d_gpu.c cudnn_b2b_causal_conv1d_official_abi.c \
    cudnn_b2b_causal_conv1d_cpu_oracle.c cudnn_rnn_tanh_f32_cuda.c \
    cudnn_rnn_tanh_f32_official_abi.c cudnn_rnn_tanh_f32_oracle.c \
    cudnn_rnn_tanh_f32_oracle.h cudnn_rnn_tanh_f32_oracle_test.c \
    cudnn_rnn_tanh_f32_test_data.h; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cudnn_rnn_tanh_training_f32_cuda.c tests/cudnn_rnn_tanh_training_f32_cuda.c
copy_source cuda/tests/cudnn_rnn_dynamic_f32_cuda.c tests/cudnn_rnn_dynamic_f32_cuda.c
copy_source cuda/tests/cudnn_rnn_dynamic_f32_official_abi.c tests/cudnn_rnn_dynamic_f32_official_abi.c
copy_source cuda/tests/run_cudnn_b2b_causal_conv1d_gpu.sh \
    tests/run_cudnn_b2b_causal_conv1d_gpu.sh 755
copy_source cuda/tests/cudnn_fft_causal_conv1d_gpu.c tests/cudnn_fft_causal_conv1d_gpu.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_official_abi.c tests/cudnn_fft_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_cpu_oracle.c tests/cudnn_fft_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_gpu.sh tests/run_cudnn_fft_causal_conv1d_gpu.sh 755
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_gpu.c tests/cudnn_fft_causal_conv1d_backward_gpu.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_official_abi.c tests/cudnn_fft_causal_conv1d_backward_official_abi.c
copy_source cuda/tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c
copy_source cuda/tests/cudnn_legacy_fusedops_bn_finalize_gpu.c tests/cudnn_legacy_fusedops_bn_finalize_gpu.c
copy_source cuda/tests/cudnn_legacy_fusedops_official_abi.c tests/cudnn_legacy_fusedops_official_abi.c
copy_source cuda/tests/cudnn_legacy_fusedops_bn_finalize_oracle.c tests/cudnn_legacy_fusedops_bn_finalize_oracle.c
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh 755
copy_source cuda/tests/cudnn_longfft_causal_conv1d_size_query.c tests/cudnn_longfft_causal_conv1d_size_query.c
copy_source cuda/tests/cudnn_longfft_causal_conv1d_gpu.c tests/cudnn_longfft_causal_conv1d_gpu.c
copy_source cuda/tests/cudnn_longfft_causal_conv1d_official_abi.c tests/cudnn_longfft_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh 755
copy_source cuda/tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh 755
copy_source cuda/tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh 755
copy_source cuda/tests/compile_cudnn_legacy_fusedops_official_abi.sh tests/compile_cudnn_legacy_fusedops_official_abi.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh 755
copy_source cuda/tests/run_cudnn_legacy_fusedops_static_fixtures.sh tests/run_cudnn_legacy_fusedops_static_fixtures.sh 755
copy_source cuda/tests/cudnn_gnn_agg_maxmin_cuda.c tests/cudnn_gnn_agg_maxmin_cuda.c
copy_source cuda/tests/cudnn_gnn_agg_maxmin_oracle.c tests/cudnn_gnn_agg_maxmin_oracle.c
copy_source cuda/tests/cudnn_gnn_agg_maxmin_official_abi.c tests/cudnn_gnn_agg_maxmin_official_abi.c
copy_source cuda/cudnn_ctc.c cuda/cudnn_ctc.c
copy_source cuda/tests/cudnn_ctc_gpu_regression.c tests/cudnn_ctc_gpu_regression.c
copy_source cuda/tests/cudnn_ctc_cpu_oracle.c tests/cudnn_ctc_cpu_oracle.c
copy_source cuda/tests/cudnn_ctc_official_abi.c tests/cudnn_ctc_official_abi.c
copy_source cuda/cudnn_subquadratic_ops.c cuda/cudnn_subquadratic_ops.c
copy_source cuda/tests/cudnn_causal_conv1d_gpu_regression.c tests/cudnn_causal_conv1d_gpu_regression.c
copy_source cuda/tests/cudnn_causal_conv1d_nwh_gpu_regression.c tests/cudnn_causal_conv1d_nwh_gpu_regression.c
copy_source cuda/tests/cudnn_causal_conv1d_nwh_cpu_oracle.c tests/cudnn_causal_conv1d_nwh_cpu_oracle.c
copy_source cuda/tests/cudnn_causal_conv1d_cpu_oracle.c tests/cudnn_causal_conv1d_cpu_oracle.c
copy_source cuda/tests/cudnn_causal_conv1d_official_abi.c tests/cudnn_causal_conv1d_official_abi.c
copy_source cuda/tests/cudnn_causal_conv1d_version_test.c tests/cudnn_causal_conv1d_version_test.c
copy_source cuda/tests/cudnn_seq_data.c tests/cudnn_seq_data.c
copy_source cuda/tests/cudnn_error_callback.c tests/cudnn_error_callback.c
copy_source cuda/tests/cudnn_transform_tensor.c tests/cudnn_transform_tensor.c
copy_source cuda/tests/cudnn_transform_tensor_rank5_gpu.c tests/cudnn_transform_tensor_rank5_gpu.c
copy_source cuda/tests/cudnn_transform_tensor_ex.c tests/cudnn_transform_tensor_ex.c
copy_source cuda/tests/cudnn_derive_filter_regression.c tests/cudnn_derive_filter_regression.c
copy_source cuda/tests/cudnn_conv2d_backward_fft_gpu.c tests/cudnn_conv2d_backward_fft_gpu.c
copy_source cuda/tests/probes/cudnn_folded_conv_backward_data_probe.c tests/probes/cudnn_folded_conv_backward_data_probe.c
copy_source cuda/tests/probes/cudnn_folded_conv_backward_data_official_abi.c tests/probes/cudnn_folded_conv_backward_data_official_abi.c
copy_source cuda/tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c
copy_source cuda/tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py
copy_source cuda/tests/cudnn_im2col.c tests/cudnn_im2col.c
copy_source cuda/tests/cudnn_batchnorm_rank5_gpu.c tests/cudnn_batchnorm_rank5_gpu.c
copy_source cuda/tests/cudnn_activation_rank5_gpu.c tests/cudnn_activation_rank5_gpu.c
copy_source cuda/tests/cudnn_normalization.c tests/cudnn_normalization.c
copy_source cuda/tests/cudnn_lrn_reference.c tests/cudnn_lrn_reference.c
copy_source cuda/tests/cudnn_lrn_abi.c tests/cudnn_lrn_abi.c
copy_source cuda/tests/cudnn_reduce.c tests/cudnn_reduce.c
copy_source cuda/tests/cudnn_reduce_half_float.c tests/cudnn_reduce_half_float.c
copy_source cuda/tests/cudnn_dropout.c tests/cudnn_dropout.c
copy_source cuda/tests/cudnn_convolution_bias_activation.c tests/cudnn_convolution_bias_activation.c
copy_source cuda/runtime_api.c cuda/runtime_api.c
copy_source cuda/runtime_host_register.c cuda/runtime_host_register.c
copy_source cuda/runtime_memory_pool.c cuda/runtime_memory_pool.c
copy_source cuda/runtime_internal.h cuda/runtime_internal.h
copy_source cuda/va_guard.c cuda/va_guard.c
copy_source cuda/va_guard.h cuda/va_guard.h
copy_source cuda/tests/device_va_guard.c tests/device_va_guard.c
copy_source cuda/tests/device_max_allocation_size.c tests/device_max_allocation_size.c
copy_source cuda/tests/host_register.c tests/host_register.c
copy_source cuda/cudnn_api.c cuda/cudnn_api.c
copy_source cuda/cudnn_seq_data.c cuda/cudnn_seq_data.c
copy_source cuda/cudnn_transform_ex.c cuda/cudnn_transform_ex.c
copy_source cuda/cudnn_lrn.c cuda/cudnn_lrn.c
copy_source cuda/cudnn_divisive_normalization.c cuda/cudnn_divisive_normalization.c
copy_source cuda/tests/audit-cudnn-exports.py tests/audit-cudnn-exports.py
for file in cudnn_divnorm_cpu_oracle.c cudnn_divnorm_gpu.c check-cudnn-divnorm-gpu.py cudnn_divnorm_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/compile_cudnn_divnorm_official_abi.sh tests/compile_cudnn_divnorm_official_abi.sh 755
copy_source cuda/cudnn_im2col.c cuda/cudnn_im2col.c
copy_source cuda/cudnn_normalization.c cuda/cudnn_normalization.c
copy_source cuda/cudnn_reduce.c cuda/cudnn_reduce.c
copy_source cuda/cudnn_reduce_internal.h cuda/cudnn_reduce_internal.h
copy_source cuda/cudnn_dropout.c cuda/cudnn_dropout.c
copy_source cuda/tests/cudnn_frontend.cpp tests/cudnn_frontend.cpp
copy_source cuda/tests/cudnn_dynamic_shape.cpp tests/cudnn_dynamic_shape.cpp
copy_source cuda/tests/cudnn_norm_frontend.cpp tests/cudnn_norm_frontend.cpp
copy_source cuda/tests/cudnn_fp8_frontend.cpp tests/cudnn_fp8_frontend.cpp
copy_source cuda/tests/cudnn_norm_backward_frontend.cpp tests/cudnn_norm_backward_frontend.cpp
copy_source cuda/tests/cudnn_test_float16.h tests/cudnn_test_float16.h
copy_source cuda/tests/numba_cuda.py tests/numba_cuda.py
copy_source cuda/tests/numba_jit.py tests/numba_jit.py
copy_source cuda/tests/nvvm_compile.c tests/nvvm_compile.c
copy_source cuda/tests/nvvm_vector.c tests/nvvm_vector.c
copy_source cuda/tests/driver_link.c tests/driver_link.c
copy_source cuda/driver_entrypoints.c cuda/driver_entrypoints.c
copy_source cuda/driver_copy3d.c cuda/driver_copy3d.c
copy_source cuda/tests/driver_proc_address.c tests/driver_proc_address.c
copy_source cuda/tests/driver_library.c tests/driver_library.c
copy_source cuda/tests/driver_module_introspection.c tests/driver_module_introspection.c
copy_source cuda/tests/driver_memset_16_32.c tests/driver_memset_16_32.c
copy_source cuda/tests/cuda_graph_memset_nodes.c tests/cuda_graph_memset_nodes.c
copy_source cuda/tests/cuda_graph_memcpy_nodes.c tests/cuda_graph_memcpy_nodes.c
copy_source cuda/tests/runtime_library.c tests/runtime_library.c
copy_source cuda/tests/driver_copy3d.c tests/driver_copy3d.c
copy_source cuda/tests/driver_copy2d.c tests/driver_copy2d.c
for file in README.md README.zh-CN.md device_globals_probe.ptx driver_device_globals.c runtime_device_globals.cu graph_symbol_lifetime.c; do
    copy_source "cuda/tests/device_globals/$file" "tests/device_globals/$file"
done
for file in build_probe.sh build_driver_probe.sh; do
    copy_source "cuda/tests/device_globals/$file" "tests/device_globals/$file" 755
done
copy_source cuda/tests/driver_vmm.c tests/driver_vmm.c
copy_source cuda/tests/pointer_attributes.c tests/pointer_attributes.c
copy_source cuda/tests/driver_unified_copy.c tests/driver_unified_copy.c
copy_source cuda/tests/batch_copy.c tests/batch_copy.c
copy_source cuda/tests/cuda_arrays.c tests/cuda_arrays.c
copy_source cuda/tests/graph_upload.c tests/graph_upload.c
copy_source cuda/tests/graph_replay_timing.c tests/graph_replay_timing.c
copy_source cuda/tests/context_events.c tests/context_events.c
copy_source cuda/tests/sparse_arrays.c tests/sparse_arrays.c
copy_source cuda/tests/mipmapped_arrays.c tests/mipmapped_arrays.c
copy_source cuda/tests/runtime_graph_dependencies.c tests/runtime_graph_dependencies.c
copy_source cuda/tests/device_reset.c tests/device_reset.c
copy_source cuda/tests/nvrtc_compile_run.c tests/nvrtc_compile_run.c
copy_source cuda/tests/nvrtc_extended_abi.c tests/nvrtc_extended_abi.c
copy_source cuda/tests/nvrtc_pch_artifact.c tests/nvrtc_pch_artifact.c
copy_source cuda/tests/nvrtc_flow_callback.c tests/nvrtc_flow_callback.c
copy_source cuda/tests/nvrtc_type_name.cpp tests/nvrtc_type_name.cpp
copy_source cuda/tests/numba_nvrtc.py tests/numba_nvrtc.py
copy_source cuda/tests/nvrtc_lto.c tests/nvrtc_lto.c
copy_source cuda/tests/nvjitlink_public.c tests/nvjitlink_public.c
copy_source cuda/tests/verify_jit_lto_sample.py tests/verify_jit_lto_sample.py
copy_source cuda/tests/clang_host_stub.cu tests/clang_host_stub.cu
copy_source cuda/tests/runtime_launch_config.c tests/runtime_launch_config.c
copy_source cuda/tests/legacy_argument_sizes.cu tests/legacy_argument_sizes.cu
copy_source cuda/kernels/legacy_argument_sizes.ptx cuda/kernels/legacy_argument_sizes.ptx
copy_source cuda/kernels/legacy_argument_sizes.sm_86.cubin cuda/kernels/legacy_argument_sizes.sm_86.cubin
copy_source cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin
copy_source cuda/kernels/rebuild-legacy-argument-sizes.sh cuda/kernels/rebuild-legacy-argument-sizes.sh 755
copy_source cuda/tests/stream_events.cu tests/stream_events.cu
copy_source cuda/tests/cuda_graph.c tests/cuda_graph.c
copy_source cuda/tests/stream_capture_dependencies_cpu.c tests/stream_capture_dependencies_cpu.c
copy_source cuda/tests/stream_capture_to_graph_cpu.c tests/stream_capture_to_graph_cpu.c
copy_source cuda/tests/stream_capture_to_graph_rtx.c tests/stream_capture_to_graph_rtx.c
copy_source cuda/tests/stream_capture_dependencies_resolver.c tests/stream_capture_dependencies_resolver.c
copy_source cuda/tests/stream_capture_dependencies_subset_abi.c tests/stream_capture_dependencies_subset_abi.c
copy_source cuda/tests/stream_capture_dependencies_official_abi.c tests/stream_capture_dependencies_official_abi.c
copy_source cuda/tests/cuda_graph_clone.c tests/cuda_graph_clone.c
copy_source cuda/tests/cuda_graph_child.c tests/cuda_graph_child.c
copy_source cuda/tests/cuda_graph_mutation.c tests/cuda_graph_mutation.c
copy_source cuda/tests/cuda_graph_node_set_params.c tests/cuda_graph_node_set_params.c
copy_source cuda/tests/cuda_graph_generic_nodes.c tests/cuda_graph_generic_nodes.c
copy_source cuda/tests/cuda_graph_exec_kernel_params.c tests/cuda_graph_exec_kernel_params.c
copy_source cuda/tests/cuda_graph_kernel_node_params_gpu.c tests/cuda_graph_kernel_node_params_gpu.c
copy_source cuda/tests/cuda_graph_kernel_node_params_runtime_gpu.cpp tests/cuda_graph_kernel_node_params_runtime_gpu.cpp
copy_source cuda/tests/cuda_graph_kernel_node_params_runtime_host.c tests/cuda_graph_kernel_node_params_runtime_host.c
copy_source cuda/tests/cuda_graph_runtime_kernel_node_params_official_abi.c tests/cuda_graph_runtime_kernel_node_params_official_abi.c
copy_source cuda/tests/cuda_graph_exec_event_setters.c tests/cuda_graph_exec_event_setters.c
copy_source cuda/tests/cuda_graph_host_nodes_gpu.c tests/cuda_graph_host_nodes_gpu.c
copy_source cuda/tests/cuda_graph_node_enabled.c tests/cuda_graph_node_enabled.c
copy_source cuda/tests/cuda_graph_exec_kernel_params_abi.c tests/cuda_graph_exec_kernel_params_abi.c
copy_source cuda/tests/cuda_graph_exec_event_setters_abi.c tests/cuda_graph_exec_event_setters_abi.c
copy_source cuda/tests/cuda_graph_node_params_abi.c tests/cuda_graph_node_params_abi.c
copy_source cuda/tests/graph_dot.c tests/graph_dot.c
for file in CMakeLists.txt README.md c10_cuda_smoke.cpp pytorch-v2.8.0-darwin.patch; do
    copy_source "cuda/tests/pytorch-c10/$file" "tests/pytorch-c10/$file"
done
for file in README.md device_image_probe.c hardshrink_smoke.cpp hardshrink_backward_smoke.cpp \
    jiterator_smoke.cpp lazy-nvrtc-darwin.patch verify-jiterator.py select-generated-ops.py; do
    copy_source "cuda/tests/pytorch-aten/$file" "tests/pytorch-aten/$file"
done
for script in build-kernel.sh build-host-slice.sh build-jiterator.sh; do
    copy_source "cuda/tests/pytorch-aten/$script" "tests/pytorch-aten/$script" 755
done
for file in README.md CMakeLists.txt link_probe.cpp vector_add.cu stage-toolkit.py \
    nvk-cuda-toolkit.cmake nvk-clang-cuda-rules.cmake pytorch_python_smoke.py \
    pytorch_batchnorm_training.py pytorch_cublas_batched.py pytorch_fp8_sdpa.py pytorch_native_sdpa.py pytorch_graph_upload.py \
    pytorch_sdpa_sweep.py \
    cmake-4.5.1-darwin-cuda.patch pytorch-v2.8.0-darwin-cuda.patch \
    pytorch_tensorbase_abi_probe.cu cutlass-ad7b2f5-darwin-libcxx.patch \
    pytorch-v2.8.0-nvk-sm86-only.patch pytorch-v2.8.0-nvk-bf16-batchnorm.patch \
    pytorch-v2.8.0-nvk-cudnn-seqlen1.patch pytorch-v2.8.0-nvk-fp8-sdpa.patch pytorch-v2.8.0-nvk-scaled-mm.patch \
    pytorch_scaled_mm_fp8.py pytorch_fp8_attention_block.py \
    qwen3_fused.py qwen3_generate.py qwen3_decode_graph.py test_qwen3_fused.py test_qwen3_decode_graph.py \
    pytorch_qwen3_inference.py pytorch_qwen3_pretrained.py pytorch_fft_inference.py; do
    copy_source "cuda/tests/pytorch-toolchain/$file" "tests/pytorch-toolchain/$file"
done
copy_source cuda/tests/pytorch-toolchain/run-probe.sh tests/pytorch-toolchain/run-probe.sh 755
copy_source cuda/cuda_graph.c cuda/cuda_graph.c
copy_source cuda/cuda_graph_internal.h cuda/cuda_graph_internal.h
copy_source cuda/cuda_launch_params_internal.h cuda/cuda_launch_params_internal.h
copy_source cuda/stream_capture_dependencies_internal.h cuda/stream_capture_dependencies_internal.h
copy_source cuda/cuda_user_object.c cuda/cuda_user_object.c
copy_source cuda/cuda_user_object.h cuda/cuda_user_object.h
copy_source cuda/runtime_user_object.c cuda/runtime_user_object.c
copy_source cuda/context_local_storage.c cuda/context_local_storage.c
copy_source cuda/context_local_storage.h cuda/context_local_storage.h
copy_source cuda/driver_state_lock.c cuda/driver_state_lock.c
copy_source cuda/driver_state_lock.h cuda/driver_state_lock.h
copy_source cuda/context_thread_state.c cuda/context_thread_state.c
copy_source cuda/context_thread_state.h cuda/context_thread_state.h
copy_source cuda/stream_metadata_ids.h cuda/stream_metadata_ids.h
copy_source cuda/init_coordinator.h cuda/init_coordinator.h
copy_source cuda/tests/cuda_user_object_host.c tests/cuda_user_object_host.c
copy_source cuda/tests/cuda_graph_user_object_host.c tests/cuda_graph_user_object_host.c
copy_source cuda/tests/cuda_graph_packed_extra_official_abi.c tests/cuda_graph_packed_extra_official_abi.c
copy_source cuda/tests/cuda_graph_kernel_node_params_official_abi.c tests/cuda_graph_kernel_node_params_official_abi.c
copy_source cuda/tests/cuda_graph_add_kernel_runtime_host.c tests/cuda_graph_add_kernel_runtime_host.c
copy_source cuda/tests/cuda_user_object_abi.c tests/cuda_user_object_abi.c
copy_source cuda/tests/cuda_user_object_runtime_abi.c tests/cuda_user_object_runtime_abi.c
copy_source cuda/tests/cuda_user_object_runtime_local_abi.cpp tests/cuda_user_object_runtime_local_abi.cpp
copy_source cuda/tests/context_local_storage_cpu.c tests/context_local_storage_cpu.c
copy_source cuda/tests/cuda_profiler_control.c tests/cuda_profiler_control.c
copy_source cuda/tests/cuda_kernel_trace_gpu.c tests/cuda_kernel_trace_gpu.c
copy_source cuda/tests/cupti_runtime_driver_join_gpu.c tests/cupti_runtime_driver_join_gpu.c
copy_source cuda/tests/cupti_activity_abi.c tests/cupti_activity_abi.c
for source in calibrated_clock.c calibrated_clock.h kernel_trace_queue.c kernel_trace_queue.h \
    kernel_trace_record.h trace_correlation.c trace_correlation.h cupti_activity_bridge.h \
    cupti_activity_scope_abi.h cupti_activity_scope_bridge.c; do
    copy_source "cuda/$source" "cuda/$source"
done
for source in activity_transport activity_api_scope activity_cuda_bridge trace_activity_adapter; do
    copy_source "cuda/cupti/$source.c" "cuda/cupti/$source.c"
    copy_source "cuda/cupti/$source.h" "cuda/cupti/$source.h"
done
copy_source cuda/cupti/public_cupti_exports.list cuda/cupti/public_cupti_exports.list
copy_source cuda/tests/cuda_device_discovery_threads.c tests/cuda_device_discovery_threads.c
copy_source cuda/tests/cuda_host_function.c tests/cuda_host_function.c
copy_source cuda/tests/cuda_multihost_graph.c tests/cuda_multihost_graph.c
copy_source cuda/tests/generic_address_spaces.c tests/generic_address_spaces.c
copy_source cuda/tests/ptx_address_windows.c tests/ptx_address_windows.c
copy_source cuda/tests/init_coordinator_host.c tests/init_coordinator_host.c
copy_source cuda/tests/run_init_coordinator_host.sh tests/run_init_coordinator_host.sh 755
copy_source cuda/tests/context_thread_state_host.c tests/context_thread_state_host.c
copy_source cuda/tests/runtime_context_destroyed_error_host.c tests/runtime_context_destroyed_error_host.c
copy_source cuda/tests/run_context_thread_state_host.sh tests/run_context_thread_state_host.sh 755
copy_source cuda/tests/stream_metadata_ids_cpu.c tests/stream_metadata_ids_cpu.c
copy_source cuda/tests/stream_metadata_local_driver_abi.c tests/stream_metadata_local_driver_abi.c
copy_source cuda/tests/stream_metadata_local_runtime_abi.c tests/stream_metadata_local_runtime_abi.c
copy_source cuda/tests/stream_metadata_cuda129_typedefs.c tests/stream_metadata_cuda129_typedefs.c
copy_source cuda/tests/run_stream_metadata_cpu.sh tests/run_stream_metadata_cpu.sh 755
copy_source cuda/tests/stream_metadata_identity_gpu.c tests/stream_metadata_identity_gpu.c
copy_source cuda/tests/library_streams.c tests/library_streams.c
copy_source cuda/tests/async_memory.cu tests/async_memory.cu
copy_source cuda/tests/memory_pools.c tests/memory_pools.c
copy_source cuda/tests/graph_memory.c tests/graph_memory.c
copy_source cuda/tests/fft.c tests/fft.c
copy_source cuda/tests/fft_double.c tests/fft_double.c
copy_source cuda/tests/fft_plan_many.c tests/fft_plan_many.c
copy_source cuda/tests/fft_xt_workarea.c tests/fft_xt_workarea.c
copy_source cuda/tests/cufft_xt_low_precision.cpp tests/cufft_xt_low_precision.cpp
copy_source cuda/tests/cufft_xt_size_many.cpp tests/cufft_xt_size_many.cpp
copy_source cuda/tests/cufft_library_metadata.c tests/cufft_library_metadata.c
copy_source cuda/cufft_rank3_internal.c cuda/cufft_rank3_internal.c
copy_source cuda/cufft_rank3_internal.h cuda/cufft_rank3_internal.h
copy_source cuda/cufft_estimate_internal.c cuda/cufft_estimate_internal.c
copy_source cuda/cufft_estimate_internal.h cuda/cufft_estimate_internal.h
copy_source cuda/tests/cufft_rank3_cpu.c tests/cufft_rank3_cpu.c
copy_source cuda/tests/cufft_estimate_cpu.c tests/cufft_estimate_cpu.c
copy_source cuda/tests/cufft_plan3d_abi.c tests/cufft_plan3d_abi.c
copy_source cuda/tests/cufft_plan3d_c2c_gpu.c tests/cufft_plan3d_c2c_gpu.c
copy_source cuda/tests/cufft_plan3d_z2z_gpu.c tests/cufft_plan3d_z2z_gpu.c
copy_source cuda/tests/cufft_plan3d_real_gpu.c tests/cufft_plan3d_real_gpu.c
copy_source cuda/tests/cufft_rank3_real_cpu.c tests/cufft_rank3_real_cpu.c
copy_source cuda/tests/cufft_plan3d_real64_gpu.c tests/cufft_plan3d_real64_gpu.c
copy_source cuda/tests/cufft_plan3d_padded_gpu.c tests/cufft_plan3d_padded_gpu.c
copy_source cuda/tests/cufft_embedded_complex_gpu.c tests/cufft_embedded_complex_gpu.c
copy_source cuda/tests/cufft_rank3_real64_cpu.c tests/cufft_rank3_real64_cpu.c
copy_source cuda/tests/cufft_rank3_real64_abi.c tests/cufft_rank3_real64_abi.c
copy_source cuda/tests/cufft_plan_many64_abi.c tests/cufft_plan_many64_abi.c
copy_source cuda/tests/cufft_plan_many64_gpu.c tests/cufft_plan_many64_gpu.c
copy_source cuda/tests/cudnn_op_tensor.c tests/cudnn_op_tensor.c
copy_source cuda/tests/cudnn_tensor_utilities.c tests/cudnn_tensor_utilities.c
copy_source cuda/tests/cusparse_spmv.c tests/cusparse_spmv.c
copy_source cuda/tests/cusparse_spmm.c tests/cusparse_spmm.c
copy_source cuda/tests/cusparse_coo.c tests/cusparse_coo.c
copy_source cuda/tests/cusparse_spsv.c tests/cusparse_spsv.c
copy_source cuda/tests/cusparse_spgemm.c tests/cusparse_spgemm.c
copy_source cuda/tests/cusparse_test_util.h tests/cusparse_test_util.h
copy_source cuda/cusparse_api.c cuda/cusparse_api.c
copy_source cuda/cusparse_internal.h cuda/cusparse_internal.h
copy_source cuda/cusparse_legacy.c cuda/cusparse_legacy.c
copy_source cuda/cusparse_bsrmm.c cuda/cusparse_bsrmm.c
copy_source cuda/cusparse_bsrsv2.c cuda/cusparse_bsrsv2.c
copy_source cuda/cusparse_bsrsm2.c cuda/cusparse_bsrsm2.c
copy_source cuda/cusparse_legacy_sort.c cuda/cusparse_legacy_sort.c
copy_source cuda/tests/cusparse_legacy_sort_gpu.c tests/cusparse_legacy_sort_gpu.c
copy_source cuda/cusparse_spsm.c cuda/cusparse_spsm.c
for file in cusparse_legacy_csr_sort_gpu.c cusparse_legacy_csr_sort_official_abi.c \
    cusparse_legacy_csr_sort_cpu.c cusparse_spsm_gpu.c cusparse_spsm_oracle.c \
    cusparse_spsm_oracle.h cusparse_spsm_oracle_test.c cusparse_spsm_official_abi.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cusparse_legacy_sort_cpu.c tests/cusparse_legacy_sort_cpu.c
copy_source cuda/tests/cusparse_legacy_sort_official_abi.c tests/cusparse_legacy_sort_official_abi.c
copy_source cuda/tests/cusparse_legacy_gpu.c tests/cusparse_legacy_gpu.c
copy_source cuda/tests/cusparse_csrgeam2_gpu.c tests/cusparse_csrgeam2_gpu.c
copy_source cuda/tests/cusparse_csrgeam2_official_abi.c tests/cusparse_csrgeam2_official_abi.c
copy_source cuda/tests/cusparse_csrgeam2_oracle.c tests/cusparse_csrgeam2_oracle.c
copy_source cuda/tests/cusparse_csrgeam2_oracle.h tests/cusparse_csrgeam2_oracle.h
copy_source cuda/tests/cusparse_csrgeam2_oracle_test.c tests/cusparse_csrgeam2_oracle_test.c
copy_source cuda/tests/run_cusparse_csrgeam2_static_fixtures.sh tests/run_cusparse_csrgeam2_static_fixtures.sh 755
copy_source cuda/tests/cusparse_bsrmm_gpu.c tests/cusparse_bsrmm_gpu.c
copy_source cuda/tests/cusparse_bsrmm_official_abi.c tests/cusparse_bsrmm_official_abi.c
copy_source cuda/tests/cusparse_bsrmm_oracle.c tests/cusparse_bsrmm_oracle.c
copy_source cuda/tests/cusparse_bsrmm_oracle.h tests/cusparse_bsrmm_oracle.h
copy_source cuda/tests/cusparse_bsrmm_oracle_test.c tests/cusparse_bsrmm_oracle_test.c
copy_source cuda/tests/cusparse_bsrsv2_gpu.c tests/cusparse_bsrsv2_gpu.c
copy_source cuda/tests/cusparse_bsrsv2_complex_gpu.c tests/cusparse_bsrsv2_complex_gpu.c
copy_source cuda/tests/cusparse_bsrsm2_gpu.c tests/cusparse_bsrsm2_gpu.c
copy_source cuda/tests/cusparse_bsrsm2_official_abi.c tests/cusparse_bsrsm2_official_abi.c
copy_source cuda/tests/cusparse_bsrsm2_oracle.py tests/cusparse_bsrsm2_oracle.py
copy_source cuda/tests/cusparse_bsrsv2_complex_oracle.py tests/cusparse_bsrsv2_complex_oracle.py 755
copy_source cuda/tests/cusparse_bsrsv2_official_abi.c tests/cusparse_bsrsv2_official_abi.c
copy_source cuda/tests/cusparse_bsrsv2_oracle.c tests/cusparse_bsrsv2_oracle.c
copy_source cuda/tests/cusparse_bsrsv2_oracle.h tests/cusparse_bsrsv2_oracle.h
copy_source cuda/tests/cusparse_bsrsv2_oracle_test.c tests/cusparse_bsrsv2_oracle_test.c
copy_source cuda/tests/run_cusparse_bsrsv2_static_fixtures.sh tests/run_cusparse_bsrsv2_static_fixtures.sh 755
copy_source cuda/tests/cusparse_legacy_descriptor_cpu.c tests/cusparse_legacy_descriptor_cpu.c
copy_source cuda/tests/cusparse_legacy_official_abi.c tests/cusparse_legacy_official_abi.c
copy_source cuda/cusparse_sddmm.c cuda/cusparse_sddmm.c
copy_source cuda/tests/cusparse_sddmm_gpu.c tests/cusparse_sddmm_gpu.c
copy_source cuda/tests/cusparse_sddmm_oracle.c tests/cusparse_sddmm_oracle.c
copy_source cuda/tests/cusparse_sddmm_oracle.h tests/cusparse_sddmm_oracle.h
copy_source cuda/tests/cusparse_sddmm_oracle_test.c tests/cusparse_sddmm_oracle_test.c
copy_source cuda/tests/cusparse_sddmm_official_abi.c tests/cusparse_sddmm_official_abi.c
copy_source cuda/tests/cusolver_cholesky.c tests/cusolver_cholesky.c
for file in cusolver_cholesky_batched_gpu.c cusolver_cholesky_batched_official_abi.c \
    cusolver_cholesky_batched_oracle.c cusolver_cholesky_batched_oracle.h \
    cusolver_cholesky_batched_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cusolver_complex_cholesky_gpu.c cusolver_complex_cholesky_official_abi.c \
    cusolver_complex_cholesky_oracle.c cusolver_complex_cholesky_oracle.h \
    cusolver_complex_cholesky_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_cholesky_static_fixtures.sh \
    tests/run_cusolver_complex_cholesky_static_fixtures.sh 755
copy_source cuda/tests/cusolver_potri.c tests/cusolver_potri.c
copy_source cuda/tests/cusolver_lu.c tests/cusolver_lu.c
copy_source cuda/tests/cusolver_complex_lu_gpu.c tests/cusolver_complex_lu_gpu.c
copy_source cuda/tests/cusolver_complex_lu_official_abi.c tests/cusolver_complex_lu_official_abi.c
copy_source cuda/tests/cusolver_complex_lu_oracle.c tests/cusolver_complex_lu_oracle.c
copy_source cuda/tests/cusolver_complex_lu_oracle.h tests/cusolver_complex_lu_oracle.h
copy_source cuda/tests/cusolver_complex_lu_oracle_test.c tests/cusolver_complex_lu_oracle_test.c
for file in cusolver_eigen_gpu.c cusolver_eigen_official_abi.c \
    cusolver_syevj_gpu.c cusolver_syevj_official_abi.c cusolver_syevj_oracle_test.py \
    cusolver_eigen_oracle.c cusolver_eigen_oracle.h \
    cusolver_eigen_oracle_test.c cusolver_eigen_fixture.h; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_eigen_static_fixtures.sh \
    tests/run_cusolver_eigen_static_fixtures.sh 755
for file in cusolver_complex_gesvd_gpu.c cusolver_complex_gesvd_official_abi.c \
    cusolver_complex_gesvd_oracle.py; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_gesvd_static_fixtures.sh \
    tests/run_cusolver_complex_gesvd_static_fixtures.sh 755
for file in cusolver_gesvda_gpu.c cusolver_gesvda_official_abi.c \
    cusolver_gesvda_oracle.c cusolver_gesvda_oracle.h \
    cusolver_gesvda_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_gesvda_static_fixtures.sh \
    tests/run_cusolver_gesvda_static_fixtures.sh 755
copy_source cuda/tests/cusolver_sytrs_gpu.c tests/cusolver_sytrs_gpu.c
copy_source cuda/tests/cusolver_gesvdj_gpu.c tests/cusolver_gesvdj_gpu.c
copy_source cuda/tests/cusolver_gesvdj_official_abi.c tests/cusolver_gesvdj_official_abi.c
copy_source cuda/tests/cusolver_gesvdj_oracle_test.py tests/cusolver_gesvdj_oracle_test.py
copy_source cuda/tests/run_cusolver_gesvdj_static_fixtures.sh tests/run_cusolver_gesvdj_static_fixtures.sh 755
copy_source cuda/tests/cusolver_sytrf_cpu_test.c tests/cusolver_sytrf_cpu_test.c
copy_source cuda/tests/cusolver_sytrf_kernel_oracle.cpp tests/cusolver_sytrf_kernel_oracle.cpp
copy_source cuda/tests/cusolver_sytrf_abi_fixture.c tests/cusolver_sytrf_abi_fixture.c
copy_source cuda/tests/cusolver_qr.c tests/cusolver_qr.c
for file in cusolver_xgeqrf_generic_gpu.c cusolver_xgeqrf_generic_official_abi.c \
    cusolver_xgeqrf_generic_oracle.c cusolver_xgeqrf_generic_oracle.h \
    cusolver_xgeqrf_generic_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
for file in cusolver_complex_geqrf_gpu.c cusolver_complex_geqrf_official_abi.c \
    cusolver_complex_geqrf_oracle.c cusolver_complex_geqrf_oracle.h \
    cusolver_complex_geqrf_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/run_cusolver_complex_geqrf_static_fixtures.sh \
    tests/run_cusolver_complex_geqrf_static_fixtures.sh 755
copy_source cuda/tests/cusolver_gesvd_gpu.c tests/cusolver_gesvd_gpu.c
copy_source cuda/tests/cusolver_gesvd_official_abi.c tests/cusolver_gesvd_official_abi.c
copy_source cuda/tests/cusolver_gesvd_oracle.py tests/cusolver_gesvd_oracle.py 755
copy_source cuda/tests/run_cusolver_gesvd_static_fixtures.sh \
    tests/run_cusolver_gesvd_static_fixtures.sh 755
for file in cusolver_complex_unmqr_gpu.c cusolver_complex_unmqr_official_abi.c \
    cusolver_complex_unmqr_oracle.c cusolver_complex_unmqr_oracle.h \
    cusolver_complex_unmqr_oracle_test.c; do
    copy_source "cuda/tests/$file" "tests/$file"
done
copy_source cuda/tests/cusolver_complex_ungqr_gpu.c tests/cusolver_complex_ungqr_gpu.c
copy_source cuda/tests/cusolver_complex_ungqr_official_abi.c tests/cusolver_complex_ungqr_official_abi.c
copy_source cuda/tests/cusolver_complex_ungqr_oracle.c tests/cusolver_complex_ungqr_oracle.c
copy_source cuda/tests/cusolver_complex_ungqr_oracle.h tests/cusolver_complex_ungqr_oracle.h
copy_source cuda/tests/cusolver_complex_ungqr_oracle_test.c tests/cusolver_complex_ungqr_oracle_test.c
copy_source cuda/tests/run_cusolver_complex_ungqr_static_fixtures.sh tests/run_cusolver_complex_ungqr_static_fixtures.sh 755
copy_source cuda/tests/cusolver_orgqr.c tests/cusolver_orgqr.c
copy_source cuda/tests/cusolver_ormqr.c tests/cusolver_ormqr.c
copy_source cuda/cusolver_api.c cuda/cusolver_api.c
copy_source cuda/cusolver_gesvdj_impl.inc cuda/cusolver_gesvdj_impl.inc
copy_source cuda/tests/clang_host_compat.h tests/clang_host_compat.h
copy_source cuda/tests/make_nvfatbin.c tests/make_nvfatbin.c
copy_source cuda/tests/make_module_fatbin.c tests/make_module_fatbin.c
copy_source cuda/tests/module_fatbin_gpu.c tests/module_fatbin_gpu.c
copy_source cuda/tests/cuda_jit_flags_gpu.c tests/cuda_jit_flags_gpu.c
copy_source cuda/tests/driver_link_max_registers_gpu.c tests/driver_link_max_registers_gpu.c

for component in README.md gemm.cu gemm_abi.h gemm.ptx gemm.sm_86.cubin \
    gemm_device_helpers.h gemm_type_codes.h gemm_batched_ptrarray.cu \
    gemm_batched_ptrarray_abi.h gemm_batched_ptrarray.ptx \
    gemm_batched_ptrarray.sm_86.cubin transform.cu transform_abi.h transform.ptx transform.sm_86.cubin \
    matrix_layout_abi.h matrix_layout_device.h gemm_i8_layout.cu gemm_i8_layout_abi.h \
    gemm_i8_layout.ptx gemm_i8_layout.sm_86.cubin \
    gemm_fp8_abi.h gemm_fp8.cu gemm_fp8.ptx gemm_fp8.sm_86.cubin; do
    copy_source "cuda/kernels/cublaslt/$component" "cuda/kernels/cublaslt/$component"
done
for component in build_ptx.sh build_cubin.sh rebuild.sh build_ptrarray_ptx.sh \
    build_ptrarray_cubin.sh rebuild_ptrarray.sh build_transform.sh build_gemm_i8_layout.sh rebuild-fp8.sh verify_cubin.py; do
    copy_source "cuda/kernels/cublaslt/$component" "cuda/kernels/cublaslt/$component" 755
done

for file in trsm_typed.cu trsm_typed_abi.h trsm_typed.ptx trsm_typed.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_trsm_typed.sh cuda/kernels/cublas/build_trsm_typed.sh 755
for file in lu_batched.cu lu_batched_abi.h lu_batched.ptx lu_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/rebuild_lu_batched.sh cuda/kernels/cublas/rebuild_lu_batched.sh 755
for component in README.md strsm_batched_abi.h strsm_batched.cu \
    strsm_batched.ptx strsm_batched.sm_86.cubin vectors.cu vectors_abi.h \
    vectors.ptx vectors.sm_86.cubin vectors_double.cu vectors_double_abi.h \
    vectors_double.ptx vectors_double.sm_86.cubin reductions.cu reductions_abi.h \
    reductions.ptx reductions.sm_86.cubin gemm_double.cu gemm_double_abi.h \
    gemm_double.ptx gemm_double.sm_86.cubin gemm_complex.cu gemm_complex_abi.h \
    gemm_complex.ptx gemm_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
for component in build_strsm_ptx.sh build_strsm_cubin.sh rebuild_strsm.sh build_vectors.sh build_vectors_double.sh build_reductions.sh build_gemm_double.sh build_gemm_complex.sh; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component" 755
done
for component in gemm_i8.cu gemm_i8_abi.h gemm_i8_device.h gemm_i8.ptx gemm_i8.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/build_gemm_i8.sh cuda/kernels/cublas/build_gemm_i8.sh 755
for component in gemm_grouped.cu gemm_grouped_abi.h gemm_grouped.ptx gemm_grouped.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/build_gemm_grouped.sh cuda/kernels/cublas/build_gemm_grouped.sh 755
for component in gemm_vector.cu gemm_vector_abi.h gemm_vector.ptx gemm_vector.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/build_gemm_vector.sh cuda/kernels/cublas/build_gemm_vector.sh 755
for component in qwen3_norm.cu qwen3_norm.ptx qwen3_norm.sm_86.cubin; do
    copy_source "cuda/kernels/inference/$component" "cuda/kernels/inference/$component"
done
copy_source cuda/kernels/inference/build_qwen3_norm.sh cuda/kernels/inference/build_qwen3_norm.sh 755
for component in gemm_batched_wide.cu gemm_batched_wide_abi.h gemm_batched_wide.ptx gemm_batched_wide.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/build_gemm_batched_wide.sh cuda/kernels/cublas/build_gemm_batched_wide.sh 755
for component in geqrf_batched_abi.h geqrf_batched.cu geqrf_batched.ptx geqrf_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/rebuild_geqrf_batched.sh \
    cuda/kernels/cublas/rebuild_geqrf_batched.sh 755
for component in gels_batched_abi.h gels_batched.cu gels_batched.ptx gels_batched.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$component" "cuda/kernels/cublas/$component"
done
copy_source cuda/kernels/cublas/rebuild_gels_batched.sh \
    cuda/kernels/cublas/rebuild_gels_batched.sh 755

copy_source cuda/kernels/README.md cuda/kernels/README.md
copy_source cuda/kernels/ptxjit.c cuda/kernels/ptxjit.c
copy_source cuda/kernels/nvjitlink_pic.h cuda/kernels/nvjitlink_pic.h
copy_source cuda/kernels/ptx_address_windows.h cuda/kernels/ptx_address_windows.h
copy_source cuda/cubin_elf.h cuda/cubin_elf.h
copy_source cuda/device_target.h cuda/device_target.h
for file in reductions_double_abi.h reductions_double.cu reductions_double.ptx reductions_double.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_reductions_double.sh \
    cuda/kernels/cublas/build_reductions_double.sh 755
for file in reductions_complex_abi.h reductions_complex.cu reductions_complex.ptx reductions_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_reductions_complex.sh \
    cuda/kernels/cublas/build_reductions_complex.sh 755
for file in gemv_complex_abi.h gemv_complex.cu gemv_complex.ptx gemv_complex.sm_86.cubin; do
    copy_source "cuda/kernels/cublas/$file" "cuda/kernels/cublas/$file"
done
copy_source cuda/kernels/cublas/build_gemv_complex.sh cuda/kernels/cublas/build_gemv_complex.sh 755
copy_source cuda/nvrtc_api.c cuda/nvrtc_api.c
copy_source cuda/nvrtc_transport.c cuda/nvrtc_transport.c
copy_source cuda/nvrtc_compile_internal.h cuda/nvrtc_compile_internal.h
copy_source cuda/nvrtc_wire.h cuda/nvrtc_wire.h
copy_source cuda/kernels/nvrtc_compile.c cuda/kernels/nvrtc_compile.c
copy_source cuda/kernels/nvrtc_vendor.c cuda/kernels/nvrtc_vendor.c
copy_source cuda/kernels/nvrtc_vendor.h cuda/kernels/nvrtc_vendor.h
copy_source cuda/nvjitlink_api.c cuda/nvjitlink_api.c
copy_source cuda/nvjitlink_transport.c cuda/nvjitlink_transport.c
copy_source cuda/nvjitlink_internal.h cuda/nvjitlink_internal.h
copy_source cuda/nvjitlink_wire.h cuda/nvjitlink_wire.h
copy_source cuda/kernels/nvjitlink_worker.c cuda/kernels/nvjitlink_worker.c
copy_source cuda/kernels/nvvm_locale.c cuda/kernels/nvvm_locale.c
copy_source cuda/kernels/nvvm_locale.h cuda/kernels/nvvm_locale.h
copy_source cuda/kernels/cache-nvrtc.py bin/cache-nvrtc 755
copy_source cuda/kernels/cache-nvjitlink.sh bin/cache-nvjitlink 755
copy_source cuda/numba-cuda-python bin/numba-cuda-python 755
copy_source cuda/qwen3-infer bin/qwen3-infer 755
copy_source cuda/qwen3-8b bin/qwen3-8b 755
[[ -x $package_root/bin/qwen3-infer ]] || fail 'Qwen3 runner is not executable'
[[ -x $package_root/bin/numba-cuda-python ]] || fail 'Numba runner is not executable'
copy_source cuda/kernels/rebuild-fixture-nvjitlink.sh cuda/kernels/rebuild-fixture-nvjitlink.sh 755
copy_source cuda/kernels/vector_add.cu cuda/kernels/vector_add.cu
copy_source cuda/kernels/vector_add.ptx cuda/kernels/vector_add.ptx
copy_source cuda/kernels/vector_add.clang.ptx cuda/kernels/vector_add.clang.ptx
copy_source cuda/kernels/cusparse/bsrmm_expand.cu cuda/kernels/cusparse/bsrmm_expand.cu
copy_source cuda/kernels/cusparse/bsr_product_abi.h cuda/kernels/cusparse/bsr_product_abi.h
copy_source cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx
copy_source cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrmm.sh cuda/kernels/cusparse/rebuild-bsrmm.sh 755
copy_source cuda/kernels/cusparse/bsrsv2.cu cuda/kernels/cusparse/bsrsv2.cu
copy_source cuda/kernels/cusparse/bsrsv2_abi.h cuda/kernels/cusparse/bsrsv2_abi.h
copy_source cuda/kernels/cusparse/bsrsv2.ptx cuda/kernels/cusparse/bsrsv2.ptx
copy_source cuda/kernels/cusparse/bsrsv2.sm_86.cubin cuda/kernels/cusparse/bsrsv2.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsv2.sh cuda/kernels/cusparse/rebuild-bsrsv2.sh 755
copy_source cuda/kernels/cusparse/bsrsv2_complex.cu cuda/kernels/cusparse/bsrsv2_complex.cu
copy_source cuda/kernels/cusparse/bsrsv2_complex_abi.h cuda/kernels/cusparse/bsrsv2_complex_abi.h
copy_source cuda/kernels/cusparse/bsrsv2_complex.ptx cuda/kernels/cusparse/bsrsv2_complex.ptx
copy_source cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh 755
copy_source cuda/kernels/cusparse/bsrsm2.cu cuda/kernels/cusparse/bsrsm2.cu
copy_source cuda/kernels/cusparse/bsrsm2_abi.h cuda/kernels/cusparse/bsrsm2_abi.h
copy_source cuda/kernels/cusparse/bsrsm2.ptx cuda/kernels/cusparse/bsrsm2.ptx
copy_source cuda/kernels/cusparse/bsrsm2.sm_86.cubin cuda/kernels/cusparse/bsrsm2.sm_86.cubin
copy_source cuda/kernels/cusparse/rebuild-bsrsm2.sh cuda/kernels/cusparse/rebuild-bsrsm2.sh 755
copy_source cuda/kernels/compile-cu-sm86-ptx.sh cuda/kernels/compile-cu-sm86-ptx.sh 755
copy_source cuda/kernels/build-cu-app.sh cuda/kernels/build-cu-app.sh 755
copy_source cuda/kernels/prepare-cu-rdc.py cuda/kernels/prepare-cu-rdc.py
for component in main.cu provider.cu device.cu; do
    copy_source "cuda/tests/cuda-rdc/$component" "tests/cuda-rdc/$component"
done
copy_source cuda/kernels/vector_add.sm_86.cubin cuda/kernels/vector_add.sm_86.cubin
copy_source cuda/kernels/vector_add.sm_89.cubin cuda/kernels/vector_add.sm_89.cubin
copy_source cuda/kernels/generic_address_spaces.ptx cuda/kernels/generic_address_spaces.ptx
copy_source cuda/kernels/generic_address_spaces.sm_86.cubin cuda/kernels/generic_address_spaces.sm_86.cubin
copy_source cuda/kernels/vector_add.sm_86.nvfatbin cuda/kernels/vector_add.sm_86.nvfatbin
copy_source cuda/kernels/runtime_device_globals.sm_86.nvfatbin cuda/kernels/runtime_device_globals.sm_86.nvfatbin
copy_source cuda/kernels/macuda/LICENSE licenses/macuda/LICENSE
copy_source cuda/kernels/macuda/README.md cuda/kernels/macuda/README.md
copy_source cuda/kernels/macuda/gemm.sm_86.cubin cuda/kernels/macuda/gemm.sm_86.cubin
copy_source cuda/kernels/macuda/tinyblas_gemm_f32.cu cuda/kernels/macuda/tinyblas_gemm_f32.cu
copy_source cuda/kernels/cudnn/README.md cuda/kernels/cudnn/README.md
copy_source cuda/kernels/cudnn/build_cubin.sh cuda/kernels/cudnn/build_cubin.sh 755
copy_source cuda/kernels/cudnn/build_ptx.sh cuda/kernels/cudnn/build_ptx.sh 755
copy_source cuda/kernels/cudnn/conv2d_f32.cu cuda/kernels/cudnn/conv2d_f32.cu
copy_source cuda/kernels/cudnn/conv2d_f32.ptx cuda/kernels/cudnn/conv2d_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/conv2d_f32_abi.h cuda/kernels/cudnn/conv2d_f32_abi.h
copy_source cuda/kernels/cudnn/conv2d_device.h cuda/kernels/cudnn/conv2d_device.h
copy_source cuda/kernels/cudnn/conv2d_backward_f32.cu cuda/kernels/cudnn/conv2d_backward_f32.cu
copy_source cuda/kernels/cudnn/conv2d_backward_f32.ptx cuda/kernels/cudnn/conv2d_backward_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.cu cuda/kernels/cudnn/conv2d_backward_fft_f32.cu
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx
copy_source cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh 755
for im2col_file in im2col_f32.cu im2col_f32.ptx im2col_f32.sm_86.cubin im2col_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$im2col_file" "cuda/kernels/cudnn/$im2col_file"
done
for im2col_script in build_im2col_f32_ptx.sh build_im2col_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$im2col_script" "cuda/kernels/cudnn/$im2col_script" 755
done
for spatial_file in spatial_transformer_f32.cu spatial_transformer_f32.ptx spatial_transformer_f32.sm_86.cubin spatial_transformer_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$spatial_file" "cuda/kernels/cudnn/$spatial_file"
done
for file in rnn_lstm_f32.cu rnn_lstm_f32.ptx rnn_lstm_f32.sm_86.cubin rnn_lstm_f32_abi.h \
    rnn_lstm_training_f32_abi.h rnn_lstm_backward_f32.cu rnn_lstm_backward_f32.ptx \
    rnn_lstm_backward_f32.sm_86.cubin rnn_lstm_backward_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_rnn_lstm_f32_ptx.sh build_rnn_lstm_f32_cubin.sh \
    build_rnn_lstm_backward_f32_ptx.sh build_rnn_lstm_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for spatial_script in build_spatial_transformer_f32_ptx.sh build_spatial_transformer_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$spatial_script" "cuda/kernels/cudnn/$spatial_script" 755
done
for gnn_file in gnn_agg_simple_f32.cu gnn_agg_simple_f32.ptx gnn_agg_simple_f32.sm_86.cubin gnn_agg_simple_abi.h \
    gnn_mha_gat_f32.cu gnn_mha_gat_f32.ptx gnn_mha_gat_f32.sm_86.cubin gnn_mha_gat_f32_abi.h \
    gnn_mha_gat_v2_f32.cu gnn_mha_gat_v2_f32.ptx gnn_mha_gat_v2_f32.sm_86.cubin \
    gnn_mha_gat_v2_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$gnn_file" "cuda/kernels/cudnn/$gnn_file"
done
for gnn_script in build_gnn_agg_simple_f32_ptx.sh build_gnn_agg_simple_f32_cubin.sh \
    build_gnn_mha_gat_f32_ptx.sh build_gnn_mha_gat_f32_cubin.sh \
    build_gnn_mha_gat_v2_f32_ptx.sh build_gnn_mha_gat_v2_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$gnn_script" "cuda/kernels/cudnn/$gnn_script" 755
done
for file in gnn_mha_gat_v2_backward_f32.cu gnn_mha_gat_v2_backward_f32_abi.h \
    gnn_mha_gat_v2_backward_f32.ptx gnn_mha_gat_v2_backward_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_gnn_mha_gat_v2_backward_f32_ptx.sh build_gnn_mha_gat_v2_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
for file in gnn_mha_gat_backward_f32.cu gnn_mha_gat_backward_f32_abi.h \
    gnn_mha_gat_backward_f32.ptx gnn_mha_gat_backward_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_gnn_mha_gat_backward_f32_ptx.sh build_gnn_mha_gat_backward_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
for file in multihead_attn_f32.cu multihead_attn_f32_abi.h multihead_attn_f32.ptx multihead_attn_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_multihead_attn_f32_ptx.sh build_multihead_attn_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.cu cuda/kernels/cudnn/fft_causal_conv1d_f32.cu
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx
copy_source cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py 755
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx
copy_source cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx
copy_source cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py 755
copy_source cuda/kernels/cudnn/bn_finalize_f32.cu cuda/kernels/cudnn/bn_finalize_f32.cu
copy_source cuda/kernels/cudnn/bn_finalize_f32_abi.h cuda/kernels/cudnn/bn_finalize_f32_abi.h
copy_source cuda/kernels/cudnn/bn_finalize_f32.ptx cuda/kernels/cudnn/bn_finalize_f32.ptx
copy_source cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh 755
copy_source cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh 755
copy_source cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py 755
copy_source cuda/kernels/cudnn/verify_bn_finalize_f32.sh cuda/kernels/cudnn/verify_bn_finalize_f32.sh 755
for file in divnorm_f32.cu divnorm_f32_abi.h divnorm_f32.ptx divnorm_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_divnorm_f32_ptx.sh build_divnorm_f32_cubin.sh verify_divnorm_f32.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
divnorm_fixture="$REPO_ROOT/cuda/kernels/cudnn/divnorm_f32"
sh "$REPO_ROOT/cuda/kernels/cudnn/verify_divnorm_f32.sh" "$divnorm_fixture.ptx" "$divnorm_fixture.sm_86.cubin"
for file in b2b_causal_conv1d_f32.cu b2b_causal_conv1d_f32_abi.h \
    b2b_causal_conv1d_f32.ptx b2b_causal_conv1d_f32.sm_86.cubin \
    rnn_tanh_f32.cu rnn_tanh_f32_abi.h rnn_tanh_f32.ptx rnn_tanh_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for file in build_b2b_causal_conv1d_f32_ptx.sh build_b2b_causal_conv1d_f32_cubin.sh \
    verify_b2b_causal_conv1d_f32_cubin.py build_rnn_tanh_f32_ptx.sh build_rnn_tanh_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file" 755
done
copy_source cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h
copy_source cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h
copy_source cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py 755
for ctc_file in ctc_f32.cu ctc_f32.ptx ctc_f32.sm_86.cubin ctc_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$ctc_file" "cuda/kernels/cudnn/$ctc_file"
done
for ctc_script in build_ctc_f32_ptx.sh build_ctc_f32_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$ctc_script" "cuda/kernels/cudnn/$ctc_script" 755
done
for file in causal_conv1d_f32.cu causal_conv1d_f32.ptx causal_conv1d_f32.sm_86.cubin causal_conv1d_f32_abi.h \
    causal_conv1d_nwh_f32.cu causal_conv1d_nwh_f32.ptx causal_conv1d_nwh_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_causal_conv1d_f32_ptx.sh build_causal_conv1d_f32_cubin.sh \
    build_causal_conv1d_nwh_f32_ptx.sh build_causal_conv1d_nwh_f32_cubin.sh verify_causal_conv1d_nwh_no_stack.py; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for conv_file in conv3d.cu conv3d.ptx conv3d.sm_86.cubin conv3d_abi.h \
                 conv_bias.cu conv_bias.ptx conv_bias.sm_86.cubin conv_bias_abi.h; do
    copy_source "cuda/kernels/cudnn/$conv_file" "cuda/kernels/cudnn/$conv_file"
done
for rope_file in rope.cu rope.ptx rope.sm_86.cubin rope_abi.h; do
    copy_source "cuda/kernels/cudnn/$rope_file" "cuda/kernels/cudnn/$rope_file"
done
copy_source cuda/kernels/cudnn/build_rope.sh cuda/kernels/cudnn/build_rope.sh 755
for softmax_file in softmax_f32.cu softmax_f32.ptx softmax_f32.sm_86.cubin softmax_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$softmax_file" "cuda/kernels/cudnn/$softmax_file"
done
for softmax_script in build_softmax_ptx.sh build_softmax_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$softmax_script" "cuda/kernels/cudnn/$softmax_script" 755
done
for activation_file in activation_f32.cu activation_f32.ptx activation_f32.sm_86.cubin activation_f32_abi.h activation_rank5_abi.h; do
    copy_source "cuda/kernels/cudnn/$activation_file" "cuda/kernels/cudnn/$activation_file"
done
for activation_script in build_activation_ptx.sh build_activation_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$activation_script" "cuda/kernels/cudnn/$activation_script" 755
done
for norm_file in norm_forward.cu norm_forward.ptx norm_forward.sm_86.cubin norm_forward_abi.h; do
    copy_source "cuda/kernels/cudnn/$norm_file" "cuda/kernels/cudnn/$norm_file"
done
copy_source cuda/kernels/cudnn/rebuild-norm-forward.sh \
    cuda/kernels/cudnn/rebuild-norm-forward.sh 755
for norm_backward_file in norm_backward.cu norm_backward.ptx norm_backward.sm_86.cubin norm_backward_abi.h; do
    copy_source "cuda/kernels/cudnn/$norm_backward_file" "cuda/kernels/cudnn/$norm_backward_file"
done
copy_source cuda/kernels/cudnn/rebuild-norm-backward.sh \
    cuda/kernels/cudnn/rebuild-norm-backward.sh 755
copy_source cuda/kernels/philox4x32.h cuda/kernels/philox4x32.h
for file in op_tensor_f32.cu op_tensor_f32.ptx op_tensor_f32.sm_86.cubin op_tensor_f32_abi.h \
    tensor_fill_f32_abi.h tensor_update_f32_abi.h; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
for script in build_op_tensor_ptx.sh build_op_tensor_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
for sdpa_file in sdpa_forward.cu sdpa_forward.ptx sdpa_forward.sm_86.cubin sdpa_forward_abi.h \
    diagonal_band_mask.cuh diagonal_band_mask_abi.h matmul_override.cuh matmul_override_abi.h; do
    copy_source "cuda/kernels/cudnn/$sdpa_file" "cuda/kernels/cudnn/$sdpa_file"
done
copy_source cuda/kernels/cudnn/rebuild-sdpa-forward.sh \
    cuda/kernels/cudnn/rebuild-sdpa-forward.sh 755
for sdpa_file in sdpa_device.h sdpa_backward.cu sdpa_backward.ptx sdpa_backward.sm_86.cubin sdpa_backward_abi.h; do
    copy_source "cuda/kernels/cudnn/$sdpa_file" "cuda/kernels/cudnn/$sdpa_file"
done
copy_source cuda/kernels/cudnn/rebuild-sdpa-backward.sh \
    cuda/kernels/cudnn/rebuild-sdpa-backward.sh 755
for pointwise_file in pointwise_f32.cu pointwise_f32.ptx pointwise_f32.sm_86.cubin pointwise_abi.h fp8_convert.cuh; do
    copy_source "cuda/kernels/cudnn/$pointwise_file" "cuda/kernels/cudnn/$pointwise_file"
done
for pointwise_script in build_pointwise_ptx.sh build_pointwise_cubin.sh rebuild-pointwise.sh; do
    copy_source "cuda/kernels/cudnn/$pointwise_script" "cuda/kernels/cudnn/$pointwise_script" 755
done
for transform_file in transform_tensor_f32.cu transform_tensor_f32.ptx transform_tensor_f32.sm_86.cubin transform_tensor_abi.h transform_tensor_rank5_abi.h; do
    copy_source "cuda/kernels/cudnn/$transform_file" "cuda/kernels/cudnn/$transform_file"
done
for transform_script in build_transform_tensor_ptx.sh build_transform_tensor_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$transform_script" "cuda/kernels/cudnn/$transform_script" 755
done
for kernel in lrn_f32 reduce_f32 dropout_f32; do
    for suffix in .cu .ptx .sm_86.cubin _abi.h; do
        copy_source "cuda/kernels/cudnn/$kernel$suffix" "cuda/kernels/cudnn/$kernel$suffix"
    done
done
for script in build_lrn_ptx.sh build_lrn_cubin.sh rebuild-reduce-f32.sh build_dropout_ptx.sh build_dropout_cubin.sh; do
    copy_source "cuda/kernels/cudnn/$script" "cuda/kernels/cudnn/$script" 755
done
copy_source cuda/cudnn_pooling.c cuda/cudnn_pooling.c
copy_source cuda/cudnn_pooling_internal.h cuda/cudnn_pooling_internal.h
for pooling_file in pooling_f32_abi.h pooling_f32.cu pooling_f32.ptx pooling_f32.sm_86.cubin \
    resample_f32.ptx resample_f32.sm_86.cubin resample3d_f32.ptx resample3d_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$pooling_file" "cuda/kernels/cudnn/$pooling_file"
done
copy_source cuda/kernels/cudnn/rebuild-pooling-f32.sh \
    cuda/kernels/cudnn/rebuild-pooling-f32.sh 755
copy_source cuda/tests/cudnn_pooling.c tests/cudnn_pooling.c
copy_source cuda/tests/cudnn_batchnorm.c tests/cudnn_batchnorm.c
copy_source cuda/tests/cudnn_batchnorm_ex.c tests/cudnn_batchnorm_ex.c
copy_source cuda/tests/cudnn_batchnorm_training_mixed_gpu.c tests/cudnn_batchnorm_training_mixed_gpu.c
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_gpu.c tests/cudnn_batchnorm_inference_mixed_gpu.c
copy_source cuda/tests/cudnn_batchnorm_inference_rank5_gpu.c tests/cudnn_batchnorm_inference_rank5_gpu.c
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_oracle.h tests/cudnn_batchnorm_inference_mixed_oracle.h
copy_source cuda/tests/cudnn_batchnorm_inference_mixed_oracle_test.c tests/cudnn_batchnorm_inference_mixed_oracle_test.c
copy_source cuda/tests/cudnn_batchnorm_inference_official_abi.c tests/cudnn_batchnorm_inference_official_abi.c
copy_source cuda/tests/run_cudnn_batchnorm_inference_static_fixtures.sh tests/run_cudnn_batchnorm_inference_static_fixtures.sh
for file in batchnorm_inference_f32_abi.h batchnorm_inference_rank5_abi.h batchnorm_inference_f32.cu batchnorm_inference_f32.ptx batchnorm_inference_f32.sm_86.cubin \
    batchnorm_training_f32_abi.h batchnorm_training_f32.cu batchnorm_training_f32.ptx batchnorm_training_f32.sm_86.cubin \
    batchnorm_graph_f32_abi.h batchnorm_graph_f32.cu batchnorm_graph_f32.ptx batchnorm_graph_f32.sm_86.cubin; do
    copy_source "cuda/kernels/cudnn/$file" "cuda/kernels/cudnn/$file"
done
copy_source cuda/kernels/cudnn/rebuild-batchnorm-inference.sh cuda/kernels/cudnn/rebuild-batchnorm-inference.sh 755
copy_source cuda/curand_api.c cuda/curand_api.c
copy_source cuda/tests/curand_philox.c tests/curand_philox.c
for file in curand_philox.cu curand_philox.ptx curand_philox.sm_86.cubin curand_philox_abi.h; do
    copy_source "cuda/kernels/curand/$file" "cuda/kernels/curand/$file"
done
copy_source cuda/kernels/curand/rebuild.sh cuda/kernels/curand/rebuild.sh 755
for fft_file in fft32_abi.h fft64_abi.h fft_embedded_abi.h fft_lowp_abi.h fft_kernels.cu fft_kernels.ptx fft_kernels.sm_86.cubin README.md; do
    copy_source "cuda/kernels/cufft/$fft_file" "cuda/kernels/cufft/$fft_file"
done
for fft_script in build_cubin.sh build_ptx.sh; do
    copy_source "cuda/kernels/cufft/$fft_script" "cuda/kernels/cufft/$fft_script" 755
done
for file in spmv.cu spmv_abi.h spmv.ptx spmv.sm_86.cubin \
    spmm.cu spmm_abi.h spmm.ptx spmm.sm_86.cubin sparse_device.cuh README.md; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spmv.sh cuda/kernels/cusparse/rebuild-spmv.sh 755
for file in coo_abi.h spmv_coo.cu spmv_coo.ptx spmv_coo.sm_86.cubin \
    spmm_coo.cu spmm_coo.ptx spmm_coo.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-coo.sh cuda/kernels/cusparse/rebuild-coo.sh 755
for file in spsv_abi.h spsv.cu spsv.ptx spsv.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spsv.sh cuda/kernels/cusparse/rebuild-spsv.sh 755
for file in legacy_abi.h legacy.cu legacy.ptx legacy.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-legacy.sh cuda/kernels/cusparse/rebuild-legacy.sh 755
for file in legacy_sort_abi.h legacy_sort.cu legacy_sort.ptx legacy_sort.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-legacy-sort.sh cuda/kernels/cusparse/rebuild-legacy-sort.sh 755
for file in sddmm_abi.h sddmm.cu sddmm.ptx sddmm.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-sddmm.sh cuda/kernels/cusparse/rebuild-sddmm.sh 755
for file in spgemm_abi.h spgemm.cu spgemm.ptx spgemm.sm_86.cubin; do
    copy_source "cuda/kernels/cusparse/$file" "cuda/kernels/cusparse/$file"
done
copy_source cuda/kernels/cusparse/rebuild-spgemm.sh cuda/kernels/cusparse/rebuild-spgemm.sh 755
for component in cholesky_abi.h cholesky.cu cholesky.ptx cholesky.sm_86.cubin README.md; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-cholesky.sh \
    cuda/kernels/cusolver/rebuild-cholesky.sh 755
for file in complex_cholesky.cu complex_cholesky.ptx complex_cholesky.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-cholesky.sh \
    cuda/kernels/cusolver/rebuild-complex-cholesky.sh 755
for file in potri_abi.h potri.cu potri.ptx potri.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-potri.sh cuda/kernels/cusolver/rebuild-potri.sh 755
for component in lu_abi.h lu.cu lu.ptx lu.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-lu.sh cuda/kernels/cusolver/rebuild-lu.sh 755
for component in geqrf_abi.h geqrf.cu geqrf.ptx geqrf.sm_86.cubin \
    orgqr_abi.h orgqr.cu orgqr.ptx orgqr.sm_86.cubin \
    ormqr_abi.h ormqr.cu ormqr.ptx ormqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-geqrf.sh \
    cuda/kernels/cusolver/rebuild-geqrf.sh 755
for file in gesvd_abi.h gesvd.cu gesvd.ptx gesvd.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-gesvd.sh \
    cuda/kernels/cusolver/rebuild-gesvd.sh 755
for file in complex_ungqr.cu complex_ungqr.ptx complex_ungqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-ungqr.sh \
    cuda/kernels/cusolver/rebuild-complex-ungqr.sh 755
for file in complex_unmqr_abi.h complex_unmqr.cu complex_unmqr.ptx \
    complex_unmqr.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-unmqr.sh \
    cuda/kernels/cusolver/rebuild-complex-unmqr.sh 755
for component in eigen_abi.h eigen.cu eigen.ptx eigen.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-eigen.sh \
    cuda/kernels/cusolver/rebuild-eigen.sh 755
for component in complex_gesvd_abi.h complex_gesvd.cu complex_gesvd.ptx \
    complex_gesvd.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-complex-gesvd.sh \
    cuda/kernels/cusolver/rebuild-complex-gesvd.sh 755
for component in gesvda_abi.h gesvda.cu gesvda.ptx gesvda.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$component" "cuda/kernels/cusolver/$component"
done
copy_source cuda/kernels/cusolver/rebuild-gesvda.sh \
    cuda/kernels/cusolver/rebuild-gesvda.sh 755
copy_source cuda/kernels/cusolver/sytrf_abi.h cuda/kernels/cusolver/sytrf_abi.h
copy_source cuda/kernels/cusolver/sytrf.cu cuda/kernels/cusolver/sytrf.cu
copy_source cuda/kernels/cusolver/sytrf.ptx cuda/kernels/cusolver/sytrf.ptx
copy_source cuda/kernels/cusolver/sytrf.sm_86.cubin cuda/kernels/cusolver/sytrf.sm_86.cubin
copy_source cuda/kernels/cusolver/sytrs_abi.h cuda/kernels/cusolver/sytrs_abi.h
copy_source cuda/kernels/cusolver/sytrs.cu cuda/kernels/cusolver/sytrs.cu
copy_source cuda/kernels/cusolver/sytrs.ptx cuda/kernels/cusolver/sytrs.ptx
copy_source cuda/kernels/cusolver/sytrs.sm_86.cubin cuda/kernels/cusolver/sytrs.sm_86.cubin
copy_source cuda/kernels/cusolver/sytrf_host.c cuda/kernels/cusolver/sytrf_host.c
copy_source cuda/kernels/cusolver/sytrf_host.h cuda/kernels/cusolver/sytrf_host.h
copy_source cuda/kernels/cusolver/rebuild-sytrf.sh cuda/kernels/cusolver/rebuild-sytrf.sh 755
copy_source cuda/kernels/cusolver/rebuild-sytrs.sh cuda/kernels/cusolver/rebuild-sytrs.sh 755
copy_source cuda/kernels/cusolver/gesvdj.cu cuda/kernels/cusolver/gesvdj.cu
copy_source cuda/kernels/cusolver/gesvdj_abi.h cuda/kernels/cusolver/gesvdj_abi.h
copy_source cuda/kernels/cusolver/gesvdj.ptx cuda/kernels/cusolver/gesvdj.ptx
copy_source cuda/kernels/cusolver/gesvdj.sm_86.cubin cuda/kernels/cusolver/gesvdj.sm_86.cubin
copy_source cuda/kernels/cusolver/rebuild-gesvdj.sh cuda/kernels/cusolver/rebuild-gesvdj.sh 755
for file in complex_geqrf.cu complex_geqrf.ptx complex_geqrf.sm_86.cubin; do
    copy_source "cuda/kernels/cusolver/$file" "cuda/kernels/cusolver/$file"
done
copy_source cuda/kernels/cusolver/rebuild-complex-geqrf.sh \
    cuda/kernels/cusolver/rebuild-complex-geqrf.sh 755
copy_source cuda/kernels/cusolver/rebuild-orgqr.sh \
    cuda/kernels/cusolver/rebuild-orgqr.sh 755
copy_source cuda/kernels/cusolver/rebuild-ormqr.sh \
    cuda/kernels/cusolver/rebuild-ormqr.sh 755
copy_source dlss/elfhost.c dlss/elfhost.c
copy_source dlss/elfhost.h dlss/elfhost.h
copy_source dlss/lnxlibc.c dlss/lnxlibc.c
copy_source dlss/lnxlibc.h dlss/lnxlibc.h
copy_source dlss/zstd/LICENSE licenses/zstd/LICENSE
copy_source LICENSE LICENSE

verify_sha256() {
    local path=$1
    local expected=$2
    local actual
    [[ -f $path && ! -L $path ]] || fail "missing fixture: $path"
    actual=$(shasum -a 256 "$path" | awk '{print $1}')
    [[ $actual == "$expected" ]] || fail "fixture SHA-256 mismatch: $path ($actual)"
}

copy_renderer_member() {
    local member=$1
    local destination=$2
    local mode=$3
    local expected
    local actual
    expected=$(renderer_archive_member_sha256 "$member") ||
        fail "upstream checksum manifest has no unique SHA-256 for $member"
    mkdir -p "$(dirname "$package_root/$destination")"
    tar -xOf "$RENDERER_ARCHIVE" "$member" > "$package_root/$destination" ||
        fail "cannot extract upstream renderer member: $member"
    chmod "$mode" "$package_root/$destination"
    actual=$(shasum -a 256 "$package_root/$destination" | awk '{print $1}')
    [[ $actual == "$expected" ]] || fail "upstream renderer member hash mismatch: $member"
}

include_renderer() {
    local renderer_path="$package_root/renderer/libvulkan_nouveau.dylib"
    local install_name
    local signature_details
    local dependency
    mkdir -p "$package_root/renderer/licenses"
    copy_renderer_member "$RENDERER_MEMBER" renderer/libvulkan_nouveau.dylib 755
    copy_renderer_member pkgroot/licenses/Mesa-license.rst renderer/licenses/Mesa-license.rst 644
    copy_renderer_member pkgroot/licenses/NOTICE.txt renderer/licenses/NOTICE.txt 644
    copy_renderer_member pkgroot/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt \
        renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt 644
    copy_source licenses/nvk-rust-crates.txt renderer/licenses/nvk-rust-crates.txt
    verify_sha256 "$package_root/renderer/licenses/nvk-rust-crates.txt" "$NAK_LICENSE_SHA256"

    [[ $(lipo -archs "$renderer_path") == x86_64 ]] ||
        fail 'upstream renderer is not the required thin x86_64 Mach-O dylib'
    codesign --verify --strict "$renderer_path" >/dev/null 2>&1 ||
        fail 'upstream renderer failed codesign --verify --strict'
    signature_details=$(codesign -dv --verbose=4 "$renderer_path" 2>&1) ||
        fail 'cannot inspect upstream renderer signature'
    grep -Fq 'Signature=adhoc' <<< "$signature_details" ||
        fail 'upstream renderer no longer has its verified ad-hoc signature'
    install_name=$(otool -D "$renderer_path" | sed -n '2s/^[[:space:]]*//p')
    [[ $install_name == '@rpath/libvulkan_nouveau.dylib' ]] ||
        fail "upstream renderer has an unexpected install name: ${install_name:-<none>}"
    while IFS= read -r dependency; do
        [[ $dependency == "$install_name" ]] && continue
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            *) fail "upstream renderer has an unpinned external dependency: $dependency" ;;
        esac
    done < <(otool -L "$renderer_path" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')

    cat > "$package_root/renderer/PROVENANCE.txt" <<'EOF'
NVK renderer provenance

This unmodified x86_64 renderer is from the official NullMoth NVIDIA driver
v3.1 package and source release. The upstream release commit is 900470d:
https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1
Source repository: https://github.com/nullmoth/nvidia-macos-driver
The NVK source/build chain is nvk/nvk-macos.patch,
nvk/nvk-upstream-nak.patch, and build/build_nvk.sh. The upstream v3.1 source
pins Mesa 90a959eb (26.3.0-rc3). Its package NOTICE pins Vulkan-Headers
1.4.367 (9fbc2a782ee3f8a4db64e7d991e23da75e893f44) and the Vulkan-Loader
1.4.367 source (aa6dee8385afe4b2cc0152d086af2184743e16fd). This SDK bundles
the NVK ICD only; it does not bundle that loader.

Official input package: nullmoth-nvidia-3.1.tar.gz
Package SHA-256: e59b3183c53c9946fd123613bb06536a4a5c587120cb5383e62db6f1f672e4a1
Archive member: pkgroot/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
Renderer SHA-256: 90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2
The packaged dylib is byte-for-byte unchanged. Its upstream ad-hoc code
signature is preserved and verified with codesign --verify --strict. Its
only non-self dependencies are Apple system libraries and frameworks.

License and attribution files are preserved under renderer/licenses. Mesa's
license and NullMoth's package notice/license came from the verified package.
The NAK Rust-crate license notice is from the matching v3.1 source tag.
EOF
}

include_self_built_renderer() {
    local renderer_path="$package_root/renderer/libvulkan_nouveau.dylib"
    local raw_renderer="$RENDERER_BUILD_DIR/libvulkan_nouveau.dylib"
    local mesa_base
    local line
    local expected
    local source_path
    local actual
    local source_revision_sha
    local source_dirty_inputs
    local license_revision_sha
    local test_log
    local signature_check_dir
    local signature_check_renderer
    local signature_details
    local install_name
    local dependency

    mkdir -p "$package_root/renderer/licenses" \
        "$package_root/renderer/source" \
        "$package_root/renderer/tests"

    git -C "$RENDERER_SOURCE_DIR" cat-file -e "$self_renderer_source_revision^{commit}" ||
        fail "renderer source revision is absent from this checkout: $self_renderer_source_revision"
    source_dirty_inputs=$(git -C "$RENDERER_SOURCE_DIR" status --porcelain=v1 --untracked-files=all \
        --ignore-submodules=all -- build/build_nvk.sh nvk/ LICENSE licenses/nvk-rust-crates.txt)
    [[ -z $source_dirty_inputs ]] || fail 'renderer provenance says clean, but NVK source inputs are dirty'
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/build/build_nvk.sh" | awk '{print $1}')
    [[ $actual == "$self_renderer_builder_sha256" ]] || fail 'build/build_nvk.sh SHA-256 does not match renderer provenance'
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:build/build_nvk.sh" | shasum -a 256 | awk '{print $1}')
    [[ $source_revision_sha == "$self_renderer_builder_sha256" ]] || fail 'renderer builder does not match the recorded source revision'
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/LICENSE" | awk '{print $1}')
    license_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:LICENSE" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$license_revision_sha" ]] || fail 'NullMoth PolyForm license differs from the recorded source revision'

    IFS= read -r mesa_base < "$RENDERER_BUILD_DIR/source-inputs.txt" || fail 'empty renderer source-inputs.txt'
    [[ $mesa_base =~ ^[0-9a-f]{40}$ ]] || fail 'source-inputs.txt must begin with the full Mesa base commit'
    [[ $(cat "$RENDERER_SOURCE_DIR/nvk/MESA_BASE") == "$mesa_base" ]] || fail 'Mesa base differs from the source-inputs manifest'
    [[ $(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:nvk/MESA_BASE") == "$mesa_base" ]] ||
        fail 'Mesa base does not match the recorded source revision'
    copy_source build/build_nvk.sh renderer/source/build/build_nvk.sh 755 "$RENDERER_SOURCE_DIR"
    copy_source nvk/MESA_BASE renderer/source/nvk/MESA_BASE 644 "$RENDERER_SOURCE_DIR"
    actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/nvk/WARNINGS" | awk '{print $1}')
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:nvk/WARNINGS" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$source_revision_sha" ]] || fail 'NVK warning ceiling differs from the recorded source revision'
    copy_source nvk/WARNINGS renderer/source/nvk/WARNINGS 644 "$RENDERER_SOURCE_DIR"

    local first=1
    while IFS= read -r line || [[ -n $line ]]; do
        if ((first)); then
            first=0
            continue
        fi
        [[ $line =~ ^([0-9a-f]{64})[[:space:]]+([^[:space:]]+)$ ]] ||
            fail "invalid source-inputs entry: $line"
        expected=${BASH_REMATCH[1]}
        source_path=${BASH_REMATCH[2]}
        [[ $source_path == nvk/* && $source_path != *../* && $source_path != */.. ]] ||
            fail "source-inputs path is outside nvk/: $source_path"
        [[ -f $RENDERER_SOURCE_DIR/$source_path && ! -L $RENDERER_SOURCE_DIR/$source_path ]] ||
            fail "renderer source input is missing or not regular: $source_path"
        actual=$(shasum -a 256 "$RENDERER_SOURCE_DIR/$source_path" | awk '{print $1}')
        [[ $actual == "$expected" ]] || fail "source input SHA-256 differs from source-inputs.txt: $source_path"
        source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:$source_path" | shasum -a 256 | awk '{print $1}')
        [[ $source_revision_sha == "$expected" ]] || fail "source input differs from the recorded git revision: $source_path"
        copy_source "$source_path" "renderer/source/$source_path" 644 "$RENDERER_SOURCE_DIR"
    done < "$RENDERER_BUILD_DIR/source-inputs.txt"
    ((first == 0)) || fail 'source-inputs.txt has no Mesa base commit'

    actual=$(shasum -a 256 "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" | awk '{print $1}')
    source_revision_sha=$(git -C "$RENDERER_SOURCE_DIR" show "$self_renderer_source_revision:licenses/nvk-rust-crates.txt" | shasum -a 256 | awk '{print $1}')
    [[ $actual == "$source_revision_sha" ]] || fail 'build NAK Rust-crate license list differs from the recorded source revision'
    cmp -s "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" "$RENDERER_SOURCE_DIR/licenses/nvk-rust-crates.txt" ||
        fail 'build NAK Rust-crate license list differs from the checked-in license list'

    actual=$(shasum -a 256 "$raw_renderer" | awk '{print $1}')
    [[ $actual == "$self_renderer_raw_sha256" ]] || fail 'raw renderer changed after provenance validation'
    actual=$(shasum -a 256 "$self_renderer_candidate" | awk '{print $1}')
    [[ $actual == "$self_renderer_sha256" ]] || fail 'renderer candidate changed after provenance validation'
    [[ $(lipo -archs "$raw_renderer") == x86_64 && $(lipo -archs "$self_renderer_candidate") == x86_64 ]] ||
        fail 'self-built renderer must be a thin x86_64 Mach-O dylib'
    codesign --verify --strict "$self_renderer_candidate" >/dev/null 2>&1 ||
        fail 'self-built renderer candidate failed codesign --verify --strict'
    signature_details=$(codesign -dv --verbose=4 "$self_renderer_candidate" 2>&1) ||
        fail 'cannot inspect self-built renderer signature'
    grep -Fq 'Signature=adhoc' <<< "$signature_details" || fail 'self-built renderer must retain its ad-hoc signature'
    grep -Fq 'Identifier=org.geekaudio.nvk-cuda.renderer' <<< "$signature_details" ||
        fail 'self-built renderer has an unexpected ad-hoc signature identifier'
    signature_check_dir=$(mktemp -d "$stage/renderer-signature-check.XXXXXX")
    signature_check_renderer="$signature_check_dir/libvulkan_nouveau.dylib"
    install -m 755 "$raw_renderer" "$signature_check_renderer"
    codesign --force --sign - --identifier org.geekaudio.nvk-cuda.renderer \
        "$signature_check_renderer" >/dev/null || fail 'cannot reproduce the self-built renderer ad-hoc signature'
    actual=$(shasum -a 256 "$signature_check_renderer" | awk '{print $1}')
    [[ $actual == "$self_renderer_sha256" ]] || fail 'signed renderer is not the reproducible ad-hoc signature of the recorded raw build'
    rm -rf "$signature_check_dir"

    install_name=$(otool -D "$self_renderer_candidate" | sed -n '2s/^[[:space:]]*//p')
    [[ $install_name == '@rpath/libvulkan_nouveau.dylib' ]] ||
        fail "self-built renderer has an unexpected install name: ${install_name:-<none>}"
    while IFS= read -r dependency; do
        [[ $dependency == "$install_name" ]] && continue
        case "$dependency" in
            /usr/lib/*|/System/Library/*) ;;
            *) fail "self-built renderer has an unpinned external dependency: $dependency" ;;
        esac
    done < <(otool -L "$self_renderer_candidate" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')

    install -m 755 "$self_renderer_candidate" "$renderer_path"
    verify_sha256 "$renderer_path" "$self_renderer_sha256"
    install -m 644 "$RENDERER_BUILD_DIR/source-inputs.txt" "$package_root/renderer/source-inputs.txt"
    install -m 644 "$RENDERER_BUILD_DIR/exports.txt" "$package_root/renderer/exports.txt"
    install -m 644 "$RENDERER_BUILD_DIR/BUILD.txt" "$package_root/renderer/BUILD.txt"
    install -m 644 "$RENDERER_BUILD_DIR/nvk-rust-crates.txt" "$package_root/renderer/licenses/nvk-rust-crates.txt"
    install -m 644 "$RENDERER_BUILD_DIR/mesa/docs/license.rst" "$package_root/renderer/licenses/Mesa-license.rst"
    copy_source LICENSE renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt 644 "$RENDERER_SOURCE_DIR"
    install -m 755 "$self_renderer_virtual52_cubin" "$package_root/renderer/tests/virtual52-sm86.cubin"
    install -m 644 "$self_renderer_test_report" "$package_root/renderer/tests/GPU-TESTS.txt"
    verify_sha256 "$package_root/renderer/tests/virtual52-sm86.cubin" "$self_renderer_virtual52_sha256"
    test_log="$package_root/renderer/tests/GPU-TESTS.txt"
    grep -Fqx "source_revision=$self_renderer_source_revision" "$test_log" || fail 'raw GPU report has the wrong renderer source revision'
    grep -Fqx "renderer_raw_sha256=$self_renderer_raw_sha256" "$test_log" || fail 'raw GPU report has the wrong raw renderer hash'
    grep -Fqx "renderer_sha256=$self_renderer_sha256" "$test_log" || fail 'raw GPU report has the wrong signed renderer hash'
    grep -Fqx "virtual52_sha256=$self_renderer_virtual52_sha256" "$test_log" || fail 'raw GPU report has the wrong virtual sm_52 fixture hash'
    grep -Eq '^\$ vector_add (.*\/)?(vendor-vector-raw-sm52\.ptxlinked\.cubin|virtual52-sm86\.cubin)$' "$test_log" ||
        fail 'raw GPU report does not show direct execution of the unmodified virtual sm_52 cubin'
    for count in 1 64 65 4099; do
        grep -Fq "PASS vector_add n=$count block=64 (results and guard words)" "$test_log" ||
            fail "raw GPU report is missing the raw virtual sm_52 vector gate for n=$count"
    done
    grep -Fq '$ nvvm_vector --expect-target sm_52' "$test_log" || fail 'raw GPU report is missing the vendor NVVM sm_52 target gate'
    grep -Fq 'PASS vector_add n=259 block=64 target=sm_52; 259 values and 2 guards verified' "$test_log" ||
        fail 'raw GPU report is missing the vendor NVVM sm_52 numerical gate'
    grep -Fq '$ driver_link --require-external-call' "$test_log" || fail 'raw GPU report is missing the required external-call command'
    grep -Fq "PASS cross-module driver_link_external ($self_renderer_external_call_pass CPU-reference values and guards)" "$test_log" ||
        fail 'raw GPU report external-call results do not match renderer provenance'
    grep -Fq 'PASS external device-function call executed from the linked module' "$test_log" ||
        fail 'raw GPU report does not confirm external device-call execution'
    grep -Fq '$ numba-cuda-python tests/numba_jit.py --libdevice --nextafter' "$test_log" ||
        fail 'raw GPU report is missing the Numba libdevice and nextafter command'
    grep -Fq "PASS upstream @cuda.jit CUDA libdevice sin count=$self_renderer_numba_sin_count guards=2 max_error=$self_renderer_numba_sin_error stream=event-verified" "$test_log" ||
        fail 'raw GPU report Numba sin results do not match renderer provenance'
    grep -Fq "PASS upstream @cuda.jit CUDA libdevice nextafter count=$self_renderer_numba_nextafter_count guards=2 bitwise=exact stream=event-verified" "$test_log" ||
        fail 'raw GPU report Numba nextafter results do not match renderer provenance'

    printf 'renderer/libvulkan_nouveau.dylib\n' > "$package_root/renderer/DEPENDENCIES.txt"
    otool -L "$renderer_path" | sed -n '2,$p' >> "$package_root/renderer/DEPENDENCIES.txt"
    self_renderer_source_inputs_sha256=$(shasum -a 256 "$package_root/renderer/source-inputs.txt" | awk '{print $1}')
    self_renderer_exports_sha256=$(shasum -a 256 "$package_root/renderer/exports.txt" | awk '{print $1}')
    self_renderer_build_record_sha256=$(shasum -a 256 "$package_root/renderer/BUILD.txt" | awk '{print $1}')
    self_renderer_nak_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/nvk-rust-crates.txt" | awk '{print $1}')
    self_renderer_mesa_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/Mesa-license.rst" | awk '{print $1}')
    self_renderer_nullmoth_license_sha256=$(shasum -a 256 "$package_root/renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt" | awk '{print $1}')
    cat > "$package_root/renderer/PROVENANCE.txt" <<EOF
NVK renderer provenance

Renderer class: locally built NVK from a GeekAudio/HighDelay-derived source
checkout; this is not an official prebuilt NullMoth v3.1 renderer.
Source project: $self_renderer_source_project
Source git revision: $self_renderer_source_revision (clean source inputs)
Build script SHA-256: $self_renderer_builder_sha256
Input provenance SHA-256: $self_renderer_provenance_sha256
Source-input manifest SHA-256: $self_renderer_source_inputs_sha256
Build record SHA-256: $self_renderer_build_record_sha256
Export list SHA-256: $self_renderer_exports_sha256
Mesa base commit: $mesa_base
Raw build renderer SHA-256: $self_renderer_raw_sha256
Signed renderer SHA-256: $self_renderer_sha256
The signed renderer is byte-for-byte the deterministic ad-hoc signature of
the raw build with identifier org.geekaudio.nvk-cuda.renderer. The raw build
and packaged signed candidate were verified separately. The packaged renderer
is not modified after the hardware tests.

Runtime dependencies are listed in DEPENDENCIES.txt. Source-input files whose
hashes appear in source-inputs.txt are preserved under source/. The builder,
Mesa base marker, warning ceiling, Mesa license, NullMoth PolyForm license,
and the exact NAK Rust-crate license list are retained with their SHA-256
values: Mesa=$self_renderer_mesa_license_sha256,
NullMoth=$self_renderer_nullmoth_license_sha256, NAK=$self_renderer_nak_license_sha256.

Hardware gates: RTX 3080 / sm_86 on Intel x86_64 macOS.
The unmodified virtual sm_52 nvJitLink cubin SHA-256 is
$self_renderer_virtual52_sha256. It was passed directly to vector_add at four
sizes with guards. Separately, nvvm_vector compiled vendor NVVM IR, confirmed
the original sm_52 PTX target, and passed its 259-value numeric test with guards.
Cross-module external-call result: $self_renderer_external_call_values values.
Stock NVVM Numba libdevice sin: $self_renderer_numba_sin_count results,
maximum absolute error $self_renderer_numba_sin_error, guards passed.
Stock NVVM Numba nextafter: $self_renderer_numba_nextafter_count results,
bitwise exact.
Recorded test commands and results: tests/GPU-TESTS.txt (SHA-256 $self_renderer_test_report_sha256).
The report binds both renderer hashes, source revision, and the exact raw
virtual sm_52 fixture hash. Its input manifest path was
$self_renderer_virtual52_relative; the fixture is preserved as
tests/virtual52-sm86.cubin (physical sm_86, virtual sm_52). It records the
hardware commands and results.
EOF
}

verify_nvptx_fixture() {
    local path=$1
    local kernel=$2
    grep -Fqx '.target sm_86' "$path" || fail "fixture is not targeted at sm_86: $path"
    grep -Eq "^\.version ${3:-7}\.[0-9]+$" "$path" || fail "fixture has no supported PTX version: $path"
    grep -Fq ".visible .entry $kernel(" "$path" || fail "fixture is missing kernel entry $kernel: $path"
}

address_fixture="$REPO_ROOT/cuda/kernels/generic_address_spaces"
verify_sha256 "$address_fixture.ptx" 24d8133c711495bff437c0514b65759672e6d1551c1d78da8f2b2858b98d674e
verify_sha256 "$address_fixture.sm_86.cubin" 0fda2967a7ef1a70d9de9703d613797949f1c6522f4a33156143b42913639852
for entry in generic_local generic_shared; do
    verify_nvptx_fixture "$address_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --scalar-widths 8 \
        --ptx "$address_fixture.ptx" --cubin "$address_fixture.sm_86.cubin" ||
        fail "generic address PTX/cubin ABI verification failed: $entry"
done

eigen_fixture="$REPO_ROOT/cuda/kernels/cusolver/eigen"
verify_sha256 "$eigen_fixture.ptx" 4eef2e3e86305e7cddc976619f0b8833750d077851e9eeae5062216a536a21e6
verify_sha256 "$eigen_fixture.sm_86.cubin" 5154534700aa8f7996e0cf424dabc9b22074e297d39b8d6e97a0ffdaafe30892
for entry in nvk_cusolver_ssyevd nvk_cusolver_dsyevd \
             nvk_cusolver_cheevd nvk_cusolver_zheevd \
             nvk_cusolver_ssyevj nvk_cusolver_dsyevj \
             nvk_cusolver_cheevj nvk_cusolver_zheevj; do
    verify_nvptx_fixture "$eigen_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$eigen_fixture.ptx" --cubin "$eigen_fixture.sm_86.cubin" ||
        fail "cuSOLVER eigen PTX/cubin ABI verification failed: $entry"
done

verify_cusolver_image() {
    local fixture="$REPO_ROOT/cuda/kernels/cusolver/$1"
    local parameter_size=$2
    verify_sha256 "$fixture.ptx" "$3"
    verify_sha256 "$fixture.sm_86.cubin" "$4"
    shift 4
    local entry
    for entry in "$@"; do
        verify_nvptx_fixture "$fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "$parameter_size" \
            --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
            fail "cuSOLVER PTX/cubin ABI verification failed: $entry"
    done
}

verify_cusolver_image gesvd 88 \
    7a1afd376b3cd3d6f7c7b87db088ac19b3d7ad05151b904552c9321f725dd86a \
    781003129185218ee1618efa300e859d27fc5c60a4061e2f5fbca5a15b3229ff \
    nvk_cusolver_sgesvd nvk_cusolver_dgesvd
verify_cusolver_image complex_gesvd 88 \
    e48aed6759c0c0efe1c7320ed065c82fa6d275a73094d146d3dca35bb4a78453 \
    9d45720a38fd0d08663fbcecc73c6f5706e297d5b5818ad9011f36b9dcbb1049 \
    nvk_cusolver_cgesvd nvk_cusolver_zgesvd
verify_cusolver_image gesvda 136 \
    8c92c5e4a2164b4cbd2ba0a4e451734410a5eadfb7b451b2de49470e24e1c478 \
    18406c852a83a248817da266797cc738ab0d75dedf885842c18c4db20bbfc30c \
    nvk_cusolver_sgesvda_f32 nvk_cusolver_sgesvda_f64 \
    nvk_cusolver_sgesvda_c32 nvk_cusolver_sgesvda_c64
verify_cusolver_image sytrf 40 \
    3f7174f66367701cba6f96abce3e822f82b60a572e647dcc1f369e849afd224e \
    f3eb752a3760eaa5e60ee1900403d3cc0637ddc3e5f836543895ed50245bdd3e \
    nvk_cusolver_ssytrf nvk_cusolver_dsytrf nvk_cusolver_csytrf nvk_cusolver_zsytrf
verify_cusolver_image sytrs 56 \
    ceb0ecbbd0a9cba377cdcf45cc22f3f4705328b03611e58b00a19e1cd69790c2 \
    f4315ef6467dfd4e3b30fce8bf8d7662b0173e359caa12be2f069dfd2ddc9e1d \
    nvk_cusolver_ssytrs nvk_cusolver_dsytrs nvk_cusolver_csytrs nvk_cusolver_zsytrs
verify_cusolver_image gesvdj 160 \
    b5193c2e6473463f283f05ca10f5e6e439cefddcb23ef477a959ad11e7d3abc2 \
    271da16d2bfc986887478d761c2ee5f2eb26ed512a9b0ea22ea5c3dae60dcacf \
    nvk_cusolver_sgesvdj_compute nvk_cusolver_dgesvdj_compute nvk_cusolver_cgesvdj_compute nvk_cusolver_zgesvdj_compute \
    nvk_cusolver_sgesvdj_finish nvk_cusolver_dgesvdj_finish nvk_cusolver_cgesvdj_finish nvk_cusolver_zgesvdj_finish

verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" \
    4c2b8926166d29acd648e3cc6ea9bff06a26d94edc2c400baec8db0fb80474e6
verify_sha256 "$REPO_ROOT/cuda/kernels/vector_add.sm_86.nvfatbin" \
    343cbe0dbc4ce0e84d7cad4952cc3cf20882d16915feb4410c56a1cd678b096a
verify_sha256 "$REPO_ROOT/cuda/kernels/runtime_device_globals.sm_86.nvfatbin" \
    e188b2d7123cfd392e1e8644563b02fa1cdaad5280d37b7bdef5e04be7b950ea
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/vector_add.clang.ptx" vector_add
verify_sha256 "$REPO_ROOT/cuda/tests/llama-scale/LICENSE.llama.cpp" \
    94f29bbed6a22c35b992c5c6ebf0e7c92f13b836b90f36f461c9cf2f0f1d010d
verify_sha256 "$REPO_ROOT/cuda/tests/llama-scale/scale.sm_86.cubin" \
    357a202a6c39136e39a60dddbd587899a8c4e0f106af56ff5ec3d3b48e0b57ec

vectors_fixture="$REPO_ROOT/cuda/kernels/cublas/vectors"
verify_sha256 "$vectors_fixture.ptx" 5423e6cb131132b4f425a90b9c9cee3d02803f1de6ab5d0f108541bbbdfbde56
verify_sha256 "$vectors_fixture.sm_86.cubin" 5dadd362d4770d6a96393d7fc5e8817e2e4363a0931eef38893448539f4102de
for fixture in vector_f32_host:40 vector_f32_device:40 gemv_f32_host:56 gemv_f32_device:64; do
    kernel="nvk_cublas_${fixture%:*}"
    parameter_size=${fixture#*:}
    verify_nvptx_fixture "$vectors_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "$parameter_size" \
        --ptx "$vectors_fixture.ptx" --cubin "$vectors_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
vectors_double_fixture="$REPO_ROOT/cuda/kernels/cublas/vectors_double"
verify_sha256 "$vectors_double_fixture.ptx" 6faf695c4654a5d23539b1c944a365291290d11d40b54cd981276fa32f50615a
verify_sha256 "$vectors_double_fixture.sm_86.cubin" edbbea430671f45e80862baab61fbd2ed889a9e82ac367dcd541d61325dbe81d
for fixture in vector_f64_host:40 vector_f64_device:40 gemv_f64_host:64 gemv_f64_device:64; do
    kernel="nvk_cublas_${fixture%:*}"
    verify_nvptx_fixture "$vectors_double_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$vectors_double_fixture.ptx" --cubin "$vectors_double_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
reductions_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions"
verify_sha256 "$reductions_fixture.ptx" cf677e5b29bdc8029e0c5c5ac3ea687f863d3d253aa0d218a06ff5c49f445e5f
verify_sha256 "$reductions_fixture.sm_86.cubin" d72dde1a96049a17921486c5830f60104e64f625336e95bf2ca88afb5dedccfa
for fixture in partial:56 final:40; do
    kernel="nvk_cublas_reduce_f32_${fixture%:*}"
    verify_nvptx_fixture "$reductions_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$reductions_fixture.ptx" --cubin "$reductions_fixture.sm_86.cubin" ||
        fail "cuBLAS $kernel PTX/cubin ABI verification failed"
done
reductions_double_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions_double"
verify_sha256 "$reductions_double_fixture.ptx" 547699c135362383adddc57f20ec5cf3d1130f8f5ddf2ced1e9c47449f6f6040
verify_sha256 "$reductions_double_fixture.sm_86.cubin" 270e7898d9f8b0fcb60be9db1ebfb2d81995a15237d52b667c1577672626f07c
for fixture in partial:56 final:40; do
    kernel="nvk_cublas_reduce_f64_${fixture%:*}"
    verify_nvptx_fixture "$reductions_double_fixture.ptx" "$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size "${fixture#*:}" \
        --ptx "$reductions_double_fixture.ptx" --cubin "$reductions_double_fixture.sm_86.cubin" ||
        fail "cuBLAS FP64 reduction PTX/cubin ABI verification failed: $kernel"
done
lt_transform_fixture="$REPO_ROOT/cuda/kernels/cublaslt/transform"
verify_nvptx_fixture "$lt_transform_fixture.ptx" nvk_cublaslt_transform
verify_sha256 "$lt_transform_fixture.ptx" \
    e76c597c0bb4d1c7fd396f63381f218c17b2f968a3c0f2708498ec2032ed0424
verify_sha256 "$lt_transform_fixture.sm_86.cubin" \
    15bfb514f0b19355bdc4aefb14460d24dd8f36b6c5c96c5b93f78dd65e1624d4
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_transform --parameter-size 168 \
    --ptx "$lt_transform_fixture.ptx" --cubin "$lt_transform_fixture.sm_86.cubin" ||
    fail 'cuBLASLt matrix transform PTX/cubin ABI verification failed'
lt_fp8_fixture="$REPO_ROOT/cuda/kernels/cublaslt/gemm_fp8"
verify_nvptx_fixture "$lt_fp8_fixture.ptx" nvk_cublaslt_gemm_fp8
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_fp8.cu" 2cb955f6706349466eecf193f2750112ca11c2d2ec6879b91a5360f1d6ceec50
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_fp8_abi.h" 89521caa7244d032e2f374cb9662e5144b2db85f046a5f569a6e793181b5f722
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_fp8.ptx" 08f2be72cc11b1d898ab2d1f0920ac4fe01613dfcb2970c1709d431d0a332d07
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_fp8.sm_86.cubin" c0f589468d834b25d4e5d7d7165ee3affaf87de1f2b65fca809cca870d72c320
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/rebuild-fp8.sh" 7d06bf09ab584dd8d5f94952f643b85ba18bd0f81b04f0dba277ed9daa872f9f
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_type_codes.h" 6b25d756ba2b42995bc6755e952ebb293e31be5392eff2485ef98accceba1f22
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm_fp8 --parameter-size 200 \
    --ptx "$lt_fp8_fixture.ptx" --cubin "$lt_fp8_fixture.sm_86.cubin"
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm_fp8_bias --parameter-size 224 \
    --ptx "$lt_fp8_fixture.ptx" --cubin "$lt_fp8_fixture.sm_86.cubin" ||
    fail 'cuBLASLt scaled FP8 GEMM PTX/cubin ABI verification failed'
lt_packed_i8_fixture="$REPO_ROOT/cuda/kernels/cublaslt/gemm_i8_layout"
verify_nvptx_fixture "$lt_packed_i8_fixture.ptx" nvk_cublaslt_gemm_i8_layout
verify_sha256 "$lt_packed_i8_fixture.ptx" \
    f5077c76d7de5c1e2d17a6630c45b613b4fb39698f0a6ba6a40e1c0b4aa51ebb
verify_sha256 "$lt_packed_i8_fixture.sm_86.cubin" \
    ede1b3a3fc09ed79bd22ece79ad6670038a659345e30f27d23c9b07aaf3bbcb4
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm_i8_layout --parameter-size 216 \
    --ptx "$lt_packed_i8_fixture.ptx" --cubin "$lt_packed_i8_fixture.sm_86.cubin" ||
    fail 'cuBLASLt INT8 layout GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" nvk_cublaslt_gemm 8
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" \
    d952865e1cc42adac72829600a765f046cbc4b0ac86c481780496eeae69f686c
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm.sm_86.cubin" \
    d0b993883fef318d4c2bf6f404d0b53a42dba005f270623b9b3453f0f0288a9b
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm --parameter-size 192 \
    --ptx "$REPO_ROOT/cuda/kernels/cublaslt/gemm.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublaslt/gemm.sm_86.cubin" ||
    fail 'cuBLASLt GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    nvk_cublas_gemm_batched_ptrarray 8
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    1a28f6664b92dd0ee48129ae9be9e9b3352c3224de0f3f77335dc19d9e346ba9
verify_sha256 "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin" \
    8c42f287994f42e695d0be09a8df64782cc711539e46cb79c5ff6a7be2dfd277
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_batched_ptrarray --parameter-size 80 \
    --ptx "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin" ||
    fail 'batched GEMM PTX/cubin ABI verification failed'
wide_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_batched_wide"
verify_sha256 "$wide_batched_fixture.ptx" 91fbdf6f17bf81277bd1ec454789240bebcbf6e4cb49310691eecd9c43832cc3
verify_sha256 "$wide_batched_fixture.sm_86.cubin" 101ff692b89d83d83a4f99e48979d101b4654c79b991e5c1630114787d015cfc
for layout in batched strided; do
    case "$layout" in batched) size=144 ;; strided) size=168 ;; esac
    for precision in f32 f32_half_scale f16 i32 f64 c32 c64; do
        entry="nvk_cublas_gemm_${layout}_$precision"
        verify_nvptx_fixture "$wide_batched_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "$size" \
            --ptx "$wide_batched_fixture.ptx" --cubin "$wide_batched_fixture.sm_86.cubin" ||
            fail "cuBLAS wide GEMM PTX/cubin ABI verification failed for $entry"
    done
done
gemm_i8_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_i8"
verify_nvptx_fixture "$gemm_i8_fixture.ptx" nvk_cublas_gemm_i8
verify_sha256 "$gemm_i8_fixture.ptx" \
    8c0eb0defbfe1da44beab16fa244d8452561cc0888a368c3c9ea83bde173e0d8
verify_sha256 "$gemm_i8_fixture.sm_86.cubin" \
    9d19261d8a2570b794124740bb8ac399a14034e773eaf43a3458784f69038629
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_i8 --parameter-size 88 \
    --ptx "$gemm_i8_fixture.ptx" --cubin "$gemm_i8_fixture.sm_86.cubin" ||
    fail 'cuBLAS integer GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$gemm_i8_fixture.ptx" nvk_cublaslt_gemm_i8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublaslt_gemm_i8 --parameter-size 184 \
    --ptx "$gemm_i8_fixture.ptx" --cubin "$gemm_i8_fixture.sm_86.cubin" ||
    fail 'cuBLASLt integer GEMM PTX/cubin ABI verification failed'
verify_sha256 "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.ptx" \
    2387fa354d2d1d25bf1b39b4ee7e469d5994726f0e68d156c60f77bdccb80260
trsm_fixture="$REPO_ROOT/cuda/kernels/cublas/trsm_typed"
verify_sha256 "$trsm_fixture.ptx" 04a81d7db7f4908162b764bd6d751e975ccb2c074b6c04950f02f1a040c44107
verify_sha256 "$trsm_fixture.sm_86.cubin" 4ae2037544eb49d48edc375c9a14f7dd6f98f4a3ff322765fa43754e524afe84
for precision in s32 d64 c32 z64; do
    entry="nvk_cublas_trsm_$precision"
    verify_nvptx_fixture "$trsm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$trsm_fixture.ptx" --cubin "$trsm_fixture.sm_86.cubin" ||
        fail "cuBLAS TRSM ABI verification failed: $entry"
done

lu_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/lu_batched"
verify_sha256 "$lu_batched_fixture.ptx" 364c4827f94b228d1a1590a676967152db22c0a7e93d016fb555c23712dea51d
verify_sha256 "$lu_batched_fixture.sm_86.cubin" 719442836c75a2b573ad380129808f70de3b367634ec1fbf8e8bf8ec67514d21
for precision in s d c z; do
    for operation in getrf getrs; do
        entry="nvk_cublas_${precision}${operation}_batched"
        verify_nvptx_fixture "$lu_batched_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 56 \
            --ptx "$lu_batched_fixture.ptx" --cubin "$lu_batched_fixture.sm_86.cubin" ||
            fail "cuBLAS batched LU ABI verification failed: $entry"
    done
done
gels_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/gels_batched"
verify_sha256 "$gels_batched_fixture.ptx" \
    5584f7958e13b7e9062cc081691697a28c926ef564cbc74bb550a4b95bfbd5f9
verify_sha256 "$gels_batched_fixture.sm_86.cubin" \
    b14157024505be8cb2ab7863050593187aab120f204e28174f2d61ca90ab67ee
for precision in s d c z; do
    entry="nvk_cublas_${precision}gels_batched"
    verify_nvptx_fixture "$gels_batched_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 48 \
        --ptx "$gels_batched_fixture.ptx" \
        --cubin "$gels_batched_fixture.sm_86.cubin" ||
        fail "cuBLAS batched GELS PTX/cubin ABI verification failed: $entry"
done

verify_sha256 "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.sm_86.cubin" \
    2aca4deea4baf720783b3cde332bc72a03bd24c84473833d63cc3155a82dcf07
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_strsm_batched --parameter-size 56 \
    --ptx "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.sm_86.cubin" ||
    fail 'batched STRSM PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_strsm_batched_v2 --parameter-size 64 \
    --ptx "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cublas/strsm_batched.sm_86.cubin" ||
    fail 'batched STRSM device scalar PTX/cubin ABI verification failed'
geqrf_batched_fixture="$REPO_ROOT/cuda/kernels/cublas/geqrf_batched"
verify_sha256 "$geqrf_batched_fixture.ptx" \
    0cdd920907ecf51a3fe651dfcd33f839090ba515600e8ea1ac29c28435e12ee7
verify_sha256 "$geqrf_batched_fixture.sm_86.cubin" \
    ab6862a43dde304a8cf60b2a373399899686b6c6b68af89eebeadc3965688f2c
for precision in s d c z; do
    entry="nvk_cublas_${precision}geqrf_batched"
    verify_nvptx_fixture "$geqrf_batched_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 32 \
        --ptx "$geqrf_batched_fixture.ptx" \
        --cubin "$geqrf_batched_fixture.sm_86.cubin" ||
        fail "cuBLAS batched GEQRF PTX/cubin ABI verification failed: $entry"
done
double_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_double"
verify_sha256 "$double_gemm_fixture.ptx" 1cc55e691cff9e3583684c48651f9b42738799b9ee4cbdee828bd6213f37b9ae
verify_sha256 "$double_gemm_fixture.sm_86.cubin" 2a7c28c3731907e0867af72312c62b4cbe691b890e9629d96d1af41851e9907e
verify_nvptx_fixture "$double_gemm_fixture.ptx" nvk_cublas_gemm_f64
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_f64 --parameter-size 144 \
    --ptx "$double_gemm_fixture.ptx" --cubin "$double_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS FP64 GEMM PTX/cubin ABI verification failed'

grouped_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_grouped"
verify_sha256 "$grouped_gemm_fixture.ptx" f6bc322b0f2a692c2a42364c943d29eac51acb82c4768601808a800276e9caf3
verify_sha256 "$grouped_gemm_fixture.sm_86.cubin" 8b3dcbe142078ca3f5548c4f6f5489009cba0721fc1df35f2a0122f24c9dbe8d
verify_nvptx_fixture "$grouped_gemm_fixture.ptx" nvk_cublas_gemm_grouped 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_grouped --parameter-size 112 \
    --ptx "$grouped_gemm_fixture.ptx" --cubin "$grouped_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS grouped GEMM PTX/cubin ABI verification failed'

qwen_norm_fixture="$REPO_ROOT/cuda/kernels/inference/qwen3_norm"
verify_sha256 "$qwen_norm_fixture.ptx" dd7122ee02198e463225d82b5fe701ad04aaa24fe8ca60bd9d433412a17d998e
verify_sha256 "$qwen_norm_fixture.sm_86.cubin" 7e127ec2e7be48d2833bb7120a579fc2ae47a598b44a0ac5b7dee6847d9c62dd
verify_nvptx_fixture "$qwen_norm_fixture.ptx" nvk_qwen3_norm_v1 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_qwen3_norm_v1 --parameter-size 88 \
    --ptx "$qwen_norm_fixture.ptx" --cubin "$qwen_norm_fixture.sm_86.cubin" ||
    fail 'Qwen3 inference PTX/cubin ABI verification failed'

verify_nvptx_fixture "$qwen_norm_fixture.ptx" nvk_qwen3_decode_kv_v1 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_qwen3_decode_kv_v1 --parameter-size 120 \
    --ptx "$qwen_norm_fixture.ptx" --cubin "$qwen_norm_fixture.sm_86.cubin" ||
    fail 'Qwen3 decode KV PTX/cubin ABI verification failed'

vector_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_vector"
verify_sha256 "$vector_gemm_fixture.ptx" b06bc45e86262f2c42b036eadedb62264bed7fc1ef52a0df6e8b70baf6a3dca4
verify_sha256 "$vector_gemm_fixture.sm_86.cubin" c0612096d90257ed971f18eefee62aad42e43a25efc4d46d6ad19fe42c8cd23e
verify_nvptx_fixture "$vector_gemm_fixture.ptx" nvk_cublas_gemm_vector_v1 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_vector_v1 --parameter-size 56 \
    --ptx "$vector_gemm_fixture.ptx" --cubin "$vector_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS vector GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$vector_gemm_fixture.ptx" nvk_cublas_gemm_prefill_v1 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_prefill_v1 --parameter-size 40 \
    --ptx "$vector_gemm_fixture.ptx" --cubin "$vector_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS prefill GEMM PTX/cubin ABI verification failed'
verify_nvptx_fixture "$vector_gemm_fixture.ptx" nvk_cublas_gemm_prefill_256_v1 8
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cublas_gemm_prefill_256_v1 --parameter-size 40 \
    --ptx "$vector_gemm_fixture.ptx" --cubin "$vector_gemm_fixture.sm_86.cubin" ||
    fail 'cuBLAS 256-thread prefill GEMM PTX/cubin ABI verification failed'

complex_dot_fixture="$REPO_ROOT/cuda/kernels/cublas/reductions_complex"
verify_sha256 "$complex_dot_fixture.ptx" fe60c01c0e3c9a8deb281077280beacad05b0d5fe6dea2b86081cd1ac844813b
verify_sha256 "$complex_dot_fixture.sm_86.cubin" 1319d11262b6df2a8c340e94992ad0f67530c23c4b5bf3930e2bb2a04bc6b92d
for precision in c32 c64; do
    for spec in partial:48 final:32; do
        entry="nvk_cublas_reduce_${precision}_${spec%%:*}"
        verify_nvptx_fixture "$complex_dot_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec##*:}" \
            --ptx "$complex_dot_fixture.ptx" --cubin "$complex_dot_fixture.sm_86.cubin" ||
            fail "cuBLAS complex dot PTX/cubin ABI verification failed: $entry"
    done
done
complex_gemv_fixture="$REPO_ROOT/cuda/kernels/cublas/gemv_complex"
verify_sha256 "$complex_gemv_fixture.ptx" 6713f9dfdd05780f56da72a5da924a98b01d85147723f17943c77cb3bab66776
verify_sha256 "$complex_gemv_fixture.sm_86.cubin" f835bb032ced9867bfc087803ccdda76aaae7c7f44eea56d0f67f3264761992e
for spec in c32:88 c64:104; do
    entry="nvk_cublas_gemv_${spec%%:*}"
    verify_nvptx_fixture "$complex_gemv_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$complex_gemv_fixture.ptx" --cubin "$complex_gemv_fixture.sm_86.cubin" ||
        fail "cuBLAS complex GEMV PTX/cubin ABI verification failed: $entry"
done
complex_gemm_fixture="$REPO_ROOT/cuda/kernels/cublas/gemm_complex"
verify_sha256 "$complex_gemm_fixture.ptx" dae1c53d3bec7d30c6c307871dd1187f99e68ca32f921f48639cc3a53e0ecb73
verify_sha256 "$complex_gemm_fixture.sm_86.cubin" 10cf4e4e69da82ed8be277112a64273261e68424a660a2e327d626495704c901
for kernel in c32:144 c64:160; do
    entry="nvk_cublas_gemm_${kernel%%:*}"
    verify_nvptx_fixture "$complex_gemm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${kernel#*:}" \
        --ptx "$complex_gemm_fixture.ptx" --cubin "$complex_gemm_fixture.sm_86.cubin" ||
        fail "cuBLAS complex GEMM PTX/cubin ABI verification failed: $entry"
done

conv_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv2d_f32"
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx" \
    f3b695fb230758181fef3984ab7647d4efe63d5f493d1edeb9bc823e9aac3519
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin" \
    23ec71f9e58e16f9bc76e8d733aa6b761de7d592ad120c77cd6f932c152fdcd7
sh "$REPO_ROOT/cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh" --verify ||
    fail 'cuDNN backward FFT PTX/cubin ABI verification failed'

conv_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv2d_backward_f32"
verify_sha256 "$conv_fixture.ptx" ddc2ebb52da6176afecd7cd6a28119d28f71fbca5ba2b862100d93153e3c938f
verify_sha256 "$conv_fixture.sm_86.cubin" 35dedbe6d75a17faa6406f81b950ed94d95b99e650e172ef5e4cd8b569ddf310
verify_sha256 "$conv_backward_fixture.ptx" 4f6700197cf2a1f5f55b192409e08ff1f1c0207be9a6e8bce4fdce719c1e0bf9
verify_sha256 "$conv_backward_fixture.sm_86.cubin" a5f22c6041ac5e629f762989bbd145d7e6f13f336d147ca86650430f0ce35bf4
for fixture in "$conv_fixture" "$conv_backward_fixture"; do
    entry="nvk_cudnn_${fixture##*/}_v2"
    verify_nvptx_fixture "$fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 104 --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
        fail 'cuDNN convolution PTX/cubin ABI verification failed'
    for format in f32 f16 bf16 f16_f32 bf16_f32; do
        entry="nvk_cudnn_${fixture##*/}"
        entry="${entry%_f32}_${format}_v3"
        verify_nvptx_fixture "$fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 152 --ptx "$fixture.ptx" --cubin "$fixture.sm_86.cubin" ||
            fail "cuDNN convolution $entry PTX/cubin ABI verification failed"
    done
done
conv3d_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv3d"
verify_sha256 "$conv3d_fixture.ptx" cae8a3963489873c69d63e2c84cc5be71ae95bf5cd81115c75a8e3e5e739101f
verify_sha256 "$conv3d_fixture.sm_86.cubin" b4d480ae64adf1490aba5cd5f18b50f89457347fb56ca9d65b59f71d2bfb0f39
for direction in fwd dx dw; do
    for format in f32 f16 bf16 f16_f32 bf16_f32; do
        entry="nvk_cudnn_conv3d_${direction}_${format}"
        verify_nvptx_fixture "$conv3d_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 200 --ptx "$conv3d_fixture.ptx" \
            --cubin "$conv3d_fixture.sm_86.cubin" ||
            fail "cuDNN convolution $entry PTX/cubin ABI verification failed"
    done
done
conv_bias_fixture="$REPO_ROOT/cuda/kernels/cudnn/conv_bias"
verify_nvptx_fixture "$conv_bias_fixture.ptx" nvk_cudnn_conv_bias_backward
verify_sha256 "$conv_bias_fixture.ptx" 7d9705ea9ff8f030b74ac422b42bf450d14856b3ec18cf55d6074f225576c11e
verify_sha256 "$conv_bias_fixture.sm_86.cubin" 14811b3f421f030fd2aba4e24f117aa78429f189996cc4378a8cbf0b62b21ee5
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_conv_bias_backward --parameter-size 72 \
    --ptx "$conv_bias_fixture.ptx" --cubin "$conv_bias_fixture.sm_86.cubin" ||
    fail 'cuDNN bias gradient PTX/cubin ABI verification failed'
rope_fixture="$REPO_ROOT/cuda/kernels/cudnn/rope"
verify_nvptx_fixture "$rope_fixture.ptx" nvk_cudnn_rope_fwd_v1 8
verify_sha256 "$rope_fixture.ptx" e4ecb28a65b136314bc925870829aae2eec675b92503383d71b9f481821a7e79
verify_sha256 "$rope_fixture.sm_86.cubin" 850fbfad3ef0c2ebad37e54230234efcf4129fd72bd6f98fcc6cef9314fc4db9
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rope_fwd_v1 --parameter-size 136 \
    --ptx "$rope_fixture.ptx" --cubin "$rope_fixture.sm_86.cubin" ||
    fail 'cuDNN RoPE PTX/cubin ABI verification failed'

softmax_fixture="$REPO_ROOT/cuda/kernels/cudnn/softmax_f32"
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_softmax_v2
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_graph_softmax_fwd_v1
verify_nvptx_fixture "$softmax_fixture.ptx" nvk_cudnn_graph_softmax_sink_fwd_v1
verify_sha256 "$softmax_fixture.ptx" 56bfa5842e3d8324b5b115e50e6718f2fe2efde60da5e6af52dd106573a10d97
verify_sha256 "$softmax_fixture.sm_86.cubin" b8f59378c4055f3fe52ad97d617303f42a0add4a952dfe8b63bd946c182cd966
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_softmax_v2 --parameter-size 160 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN softmax PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_graph_softmax_fwd_v1 --parameter-size 232 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN graph softmax PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_graph_softmax_sink_fwd_v1 --parameter-size 248 \
    --ptx "$softmax_fixture.ptx" --cubin "$softmax_fixture.sm_86.cubin" ||
    fail 'cuDNN graph softmax sink PTX/cubin ABI verification failed'
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    nvk_cudnn_pooling_f32
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    6debfb44b1691acccd480a7616d1a34a6ffd4c53d78fd59fd61d803af6809a1f
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.sm_86.cubin" \
    311fd815a36e1d714c63f1e89d753188c1071c24b0b816e0a74975aa80c9f277
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pooling_f32 --parameter-size 168 \
    --ptx "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cudnn/pooling_f32.sm_86.cubin" ||
    fail 'cuDNN pooling PTX/cubin ABI verification failed'
resample_fixture="$REPO_ROOT/cuda/kernels/cudnn/resample_f32"
verify_nvptx_fixture "$resample_fixture.ptx" nvk_cudnn_resample_f32
verify_sha256 "$resample_fixture.ptx" 36639fef9949810d6ffa2a6bf084609aadb13a33165008556c1e1739ca6a4514
verify_sha256 "$resample_fixture.sm_86.cubin" 53cd33af949b17aa1eb7640a52602bb1bdca8804c35eec4c207877e3073c5394
for format in f32 f16 bf16; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_resample_$format" --parameter-size 200 \
        --ptx "$resample_fixture.ptx" --cubin "$resample_fixture.sm_86.cubin" ||
        fail "cuDNN Resample $format PTX/cubin ABI verification failed"
done

resample3d_fixture="$REPO_ROOT/cuda/kernels/cudnn/resample3d_f32"
verify_nvptx_fixture "$resample3d_fixture.ptx" nvk_cudnn_resample3d_f32
verify_sha256 "$resample3d_fixture.ptx" 9b9b15f4760ef5322da47cbf24f3ae1b80d66a33182ff12ff61298b946c77976
verify_sha256 "$resample3d_fixture.sm_86.cubin" dab7c1839aa32d098421bdfe63618ac707f6b45bdcea25a4810f5bcaaa1270fd
for format in f32 f16 bf16; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_resample3d_$format" --parameter-size 240 \
        --ptx "$resample3d_fixture.ptx" --cubin "$resample3d_fixture.sm_86.cubin" ||
        fail "cuDNN volumetric Resample $format PTX/cubin ABI verification failed"
done

bn_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_inference_f32"
verify_sha256 "$bn_fixture.ptx" b7817d32fc7673244647eadd479464a2a86d0aad97c79938aa23c2b73e775f00
verify_sha256 "$bn_fixture.sm_86.cubin" 7b7f9b7a09cf8ebbeeaed84e1858f2892bae46b344e5a7a0c4f8c4029256d93a
for bn_entry in nvk_cudnn_batchnorm_inference_f32 \
                nvk_cudnn_batchnorm_inference_f16_v1 \
                nvk_cudnn_batchnorm_inference_bf16_v1; do
    verify_nvptx_fixture "$bn_fixture.ptx" "$bn_entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$bn_entry" --parameter-size 128 \
        --ptx "$bn_fixture.ptx" --cubin "$bn_fixture.sm_86.cubin" ||
        fail "cuDNN BatchNorm inference PTX/cubin ABI verification failed: $bn_entry"
done
for bn_entry in nvk_cudnn_batchnorm_inference_f32_v2 \
                nvk_cudnn_batchnorm_inference_f16_v2 \
                nvk_cudnn_batchnorm_inference_bf16_v2; do
    verify_nvptx_fixture "$bn_fixture.ptx" "$bn_entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$bn_entry" --parameter-size 144 \
        --ptx "$bn_fixture.ptx" --cubin "$bn_fixture.sm_86.cubin" ||
        fail "cuDNN BatchNorm rank-5 inference PTX/cubin ABI verification failed: $bn_entry"
done

bn_training_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_training_f32"
verify_sha256 "$bn_training_fixture.ptx" ea15f63eb22e5d692a4dfc09407c92df423dcd7a422819b490bc869d6f86bda6
verify_sha256 "$bn_training_fixture.sm_86.cubin" 60211d002760aacfe6907203af6a5d58b7ef2aa803ba165fb8acae4e67047573
for bn_training_entry in nvk_cudnn_batchnorm_training_f32_v4 \
                         nvk_cudnn_batchnorm_training_f16_v1 \
                         nvk_cudnn_batchnorm_training_bf16_v1; do
    verify_nvptx_fixture "$bn_training_fixture.ptx" "$bn_training_entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$bn_training_entry" --parameter-size 280 \
        --ptx "$bn_training_fixture.ptx" --cubin "$bn_training_fixture.sm_86.cubin" ||
        fail "cuDNN batchnorm training PTX/cubin ABI verification failed: $bn_training_entry"
done
bn_graph_fixture="$REPO_ROOT/cuda/kernels/cudnn/batchnorm_graph_f32"
verify_nvptx_fixture "$bn_graph_fixture.ptx" nvk_cudnn_batchnorm_graph_f32
verify_sha256 "$bn_graph_fixture.ptx" 6815da8006e0cebb2f49d8dca4d1b3bc236d5541aca6c34d5d090b202231745e
verify_sha256 "$bn_graph_fixture.sm_86.cubin" 6f5745e4d944e1819bf959f3d9eb97cef58c95aab9a3ce476ad178d1899aa15b
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_batchnorm_graph_f32 --parameter-size 128 \
    --ptx "$bn_graph_fixture.ptx" --cubin "$bn_graph_fixture.sm_86.cubin" ||
    fail 'cuDNN batchnorm graph PTX/cubin ABI verification failed'

norm_fixture="$REPO_ROOT/cuda/kernels/cudnn/norm_forward"
verify_nvptx_fixture "$norm_fixture.ptx" nvk_cudnn_norm_forward
verify_sha256 "$norm_fixture.ptx" \
    088ee7bd4b6a0218d22778275be003dc031dc993607f870d4b1ba4d9320ee3b6
verify_sha256 "$norm_fixture.sm_86.cubin" \
    a29a9cb87a0edf44d442610d9bdd2b1fec33bad8840224de32080ca77f52e656
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_forward --parameter-size 352 \
    --ptx "$norm_fixture.ptx" --cubin "$norm_fixture.sm_86.cubin" ||
    fail 'cuDNN norm forward PTX/cubin ABI verification failed'

norm_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/norm_backward"
verify_nvptx_fixture "$norm_backward_fixture.ptx" nvk_cudnn_norm_backward_data 7
verify_nvptx_fixture "$norm_backward_fixture.ptx" nvk_cudnn_norm_backward_affine 7
grep -Fqx '.version 7.1' "$norm_backward_fixture.ptx" ||
    fail 'cuDNN norm backward PTX fixture version changed'
verify_sha256 "$norm_backward_fixture.cu" \
    c1addf38de42816d8bd0245dd777528ebf4dfcf0f8a0ef6db73ebf204d8fe966
verify_sha256 "$norm_backward_fixture.ptx" \
    2839aa84d5775486f76bcfd6c083943091292d6a57c5cf6ed66591f01773a133
verify_sha256 "$norm_backward_fixture.sm_86.cubin" \
    347ced9a1bbcfcb3d6681ce026e117cf34bc3171c93fedf4172c152e3ee710ff
verify_sha256 "${norm_backward_fixture}_abi.h" \
    4e08d4c1b1f5614a1cc55fb8405afdf302c76ad0091b9f9ae71d2832f5f8ee56
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-norm-backward.sh" \
    5a47cc34aec7fd345e83f8a0759548996485b5513293b9562fbc20a2088cfbc4
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_backward_data --parameter-size 456 \
    --ptx "$norm_backward_fixture.ptx" --cubin "$norm_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN norm backward data PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_norm_backward_affine --parameter-size 456 \
    --ptx "$norm_backward_fixture.ptx" --cubin "$norm_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN norm backward affine PTX/cubin ABI verification failed'

sdpa_fixture="$REPO_ROOT/cuda/kernels/cudnn/sdpa_forward"
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_bias_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_sink_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_paged_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_forward_fp8_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_composite_v1
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_paged_cache_load
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_paged_cache_load_fp8
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_sdpa_diagonal_band_mask
verify_nvptx_fixture "$sdpa_fixture.ptx" nvk_cudnn_matmul_override_v1
grep -Fqx '.version 7.1' "$sdpa_fixture.ptx" ||
    fail 'cuDNN SDPA PTX fixture version changed'
verify_sha256 "${sdpa_fixture}.cu" \
    1c336b0ea96a39db0e7fd5b29a97690550b4b6d90fdd5b7ca4f956f6b06e5a20
verify_sha256 "${sdpa_fixture}.ptx" \
    9ab1a763440bf52dcba02a9d8667293fab888107a8723160a0ec3507258bd89d
verify_sha256 "${sdpa_fixture}.sm_86.cubin" \
    be3663a8ab3488707a3a8a487375360ab0ccdb4cdf1c365706ef5c24cfcf59b7
verify_sha256 "${sdpa_fixture}_abi.h" \
    965cdfff82756e79bb326a8827b0e85ab67f7e3a801e276064f221d155cb0a8d
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-sdpa-forward.sh" \
    7f7a84bd1b69547b815a1b4c492cd3016758909d7cfc6ba11d685124b75f8060
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_composite_v1 --parameter-size 632 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN composite attention PTX/cubin ABI verification failed'
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/diagonal_band_mask_abi.h" 407af04fd3c20809fecea30ba3e7d4ac0f5b25b2ca0117419ab89838dda4ee5c
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/diagonal_band_mask.cuh" d274a505ab337f72e12c3316505b00633f0ebb9d2f4ce83ac6bd31e637db3c20
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/matmul_override_abi.h" 2f264df8e2ea7dc77a51079ab790d523b54f8656db3de6f3cff69839a79ca114
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/matmul_override.cuh" ecc861bf10971526922924b276c858707933a6f0c209afbb5a327fafb106faad
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward --parameter-size 576 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_bias_v1 --parameter-size 624 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA bias forward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_sink_v1 --parameter-size 640 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA sink forward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_paged_v1 --parameter-size 704 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN paged SDPA forward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_forward_fp8_v1 --parameter-size 712 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN scaled FP8 SDPA forward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_paged_cache_load --parameter-size 152 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN paged cache load PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_paged_cache_load_fp8 --parameter-size 152 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN paged FP8 cache load PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_diagonal_band_mask --parameter-size 192 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN diagonal band mask PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_matmul_override_v1 --parameter-size 280 \
    --ptx "$sdpa_fixture.ptx" --cubin "$sdpa_fixture.sm_86.cubin" ||
    fail 'cuDNN runtime matmul dimension PTX/cubin ABI verification failed'


sdpa_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/sdpa_backward"
grep -Fqx '.version 7.1' "$sdpa_backward_fixture.ptx" ||
    fail 'cuDNN SDPA backward PTX fixture version changed'
verify_sha256 "$REPO_ROOT/cuda/kernels/philox4x32.h" \
    6fcf360b96937075c35ba4cfb7f5267b0d0807822e18d34009e33d5d52c1bab6
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/sdpa_device.h" \
    a9f5367c823c37858c5c3c15abf5e3ebe4969447b9ce06229548a8b41ddf1634
verify_sha256 "${sdpa_backward_fixture}.cu" \
    dd0922806d9843b14b76b04a428f6a5b0013aed27ab2175362d085f749e0a3fa
verify_sha256 "${sdpa_backward_fixture}.ptx" \
    f7d56ac4c8b5008e4056f116e5aa7c0707d5000b5cdb370be95632658495c445
verify_sha256 "${sdpa_backward_fixture}.sm_86.cubin" \
    2eb6f98d9e3fbe72b6909f0a95fcc6ecd9e9ab98ed576f27b12bfb6352b267c1
verify_sha256 "${sdpa_backward_fixture}_abi.h" \
    b32bc59a650ec0200b7bf9f3a7a691a8e8afe6c9f1204b8658fd9721b092a067
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-sdpa-backward.sh" \
    cc1074f6071dc3aece2415a35792821a93fa4ab536a20f6e346a96ec378d7487
for gradient in q k v; do
    entry="nvk_cudnn_sdpa_backward_$gradient"
    verify_nvptx_fixture "$sdpa_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 832 \
        --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
        fail "cuDNN SDPA backward PTX/cubin ABI verification failed: $entry"
done
for gradient in q_bias k_bias v_bias dbias; do
    entry="nvk_cudnn_sdpa_backward_${gradient}_v1"
    verify_nvptx_fixture "$sdpa_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 952 \
        --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
        fail "cuDNN SDPA bias backward PTX/cubin ABI verification failed: $entry"
done
verify_nvptx_fixture "$sdpa_backward_fixture.ptx" nvk_cudnn_sdpa_backward_dsink_v1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_sdpa_backward_dsink_v1 --parameter-size 992 \
    --ptx "$sdpa_backward_fixture.ptx" --cubin "$sdpa_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN SDPA sink backward PTX/cubin ABI verification failed'

verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    nvk_cudnn_activation_v3 7
verify_nvptx_fixture "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    nvk_cudnn_activation_v4 7
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    5c4d924d7e87065baae84bae90d105ce8ffd11f18d7d6646f14f679ff15436d2
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.sm_86.cubin" \
    5d8d1b0b1778213bc5f4eb1092b6510c0c0cb5d901acf84b8f87fd5cffff9976
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_activation_v3 --parameter-size 144 \
    --ptx "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.sm_86.cubin" ||
    fail 'cuDNN activation PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_activation_v4 --parameter-size 160 \
    --ptx "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.ptx" \
    --cubin "$REPO_ROOT/cuda/kernels/cudnn/activation_f32.sm_86.cubin" ||
    fail 'cuDNN rank-5 activation PTX/cubin ABI verification failed'

transform_fixture="$REPO_ROOT/cuda/kernels/cudnn/transform_tensor_f32"
verify_nvptx_fixture "$transform_fixture.ptx" nvk_cudnn_transform_tensor_v1
verify_nvptx_fixture "$transform_fixture.ptx" nvk_cudnn_transform_tensor_v2
verify_nvptx_fixture "$transform_fixture.ptx" nvk_cudnn_transform_tensor_nd_v1
verify_sha256 "$transform_fixture.ptx" c51a500712b4d8d6a6ff87df860006a4b7ed3a7bd06913225bd585f2e0e7753c
verify_sha256 "$transform_fixture.sm_86.cubin" 65197b372905aebe7f94fd052badd117ccfd0a68cbdd19277c02b766681be580
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_transform_tensor_v1 --parameter-size 80 \
    --ptx "$transform_fixture.ptx" --cubin "$transform_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor transform PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_transform_tensor_v2 --parameter-size 96 \
    --ptx "$transform_fixture.ptx" --cubin "$transform_fixture.sm_86.cubin" ||
    fail 'cuDNN rank-5 tensor transform PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_transform_tensor_nd_v1 --parameter-size 136 \
    --ptx "$transform_fixture.ptx" --cubin "$transform_fixture.sm_86.cubin" ||
    fail 'cuDNN ND tensor transform PTX/cubin ABI verification failed'

im2col_fixture="$REPO_ROOT/cuda/kernels/cudnn/im2col_f32"
verify_nvptx_fixture "$im2col_fixture.ptx" nvk_cudnn_im2col_f32_v1
verify_sha256 "$im2col_fixture.ptx" d142329369582575e6d7597f8f0a82cbdc6038273bb8ef3987aa06d3315513e9
verify_sha256 "$im2col_fixture.sm_86.cubin" 5100a0df2864dd2ecdac33694d8c4e3459ca1be98d87ec3501d2e4105d52a046
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_im2col_f32_v1 --parameter-size 96 \
    --ptx "$im2col_fixture.ptx" --cubin "$im2col_fixture.sm_86.cubin" ||
    fail 'cuDNN im2col PTX/cubin ABI verification failed'

spatial_fixture="$REPO_ROOT/cuda/kernels/cudnn/spatial_transformer_f32"
verify_sha256 "$spatial_fixture.ptx" ea307e016964b7b5cb74ec77b6199ec82a6da224dfbb274e1d18e3c7483212a3
verify_sha256 "$spatial_fixture.sm_86.cubin" 46333d9a4c92ca483a4c943d7877e8d6d210191fcff9db7a7e3c45ef304bd22c
for spec in grid_forward:32 grid_backward:32 sampler_forward:80 sampler_backward_init:120 sampler_backward:120; do
    entry="nvk_cudnn_st_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$spatial_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$spatial_fixture.ptx" --cubin "$spatial_fixture.sm_86.cubin" ||
        fail "cuDNN spatial transformer PTX/cubin ABI verification failed: $entry"
done

gnn_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_agg_simple_f32"
verify_sha256 "$gnn_fixture.ptx" 11de869e470ada94f8df762c2f1fd319925e638486758803b1208e18a84f55a2
verify_sha256 "$gnn_fixture.sm_86.cubin" addea5e299b902fa1c29a3becdb19b9f976a4c996c420b8c1bd8be5a48217f94
for direction in forward backward; do
    entry="nvk_cudnn_gnn_agg_simple_${direction}_f32_v1"
    verify_nvptx_fixture "$gnn_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 144 \
        --ptx "$gnn_fixture.ptx" --cubin "$gnn_fixture.sm_86.cubin" ||
        fail "cuDNN GNN PTX/cubin ABI verification failed: $entry"
done

ctc_fixture="$REPO_ROOT/cuda/kernels/cudnn/ctc_f32"
verify_sha256 "$ctc_fixture.ptx" a7c42f1060ffdfe2f3e2d36915d9f8afacb05f2353379a8ea60a7d47e1b58f06
verify_sha256 "$ctc_fixture.sm_86.cubin" a560a8faaa173e7c45e47298c97bbba39580e195c9e3e9493acf55a990137894
for spec in preprocess:32 loss:96; do
    entry="nvk_cudnn_ctc_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$ctc_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$ctc_fixture.ptx" --cubin "$ctc_fixture.sm_86.cubin" ||
        fail "cuDNN CTC PTX/cubin ABI verification failed: $entry"
done

causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/causal_conv1d_f32"
verify_sha256 "$causal_fixture.ptx" 7f064ae0d86e653ea3127f40e120bc3c5b9e87c9d3e79d751f099aace32c90ec
verify_sha256 "$causal_fixture.sm_86.cubin" 9c649ca3b57e79fdbdffb8ae02f08f029875f703d5a6d252295cb3b8cfe19142
for kernel in forward backward_dx backward_dweight backward_dbias; do
    entry="nvk_cudnn_causal_conv1d_${kernel}_f32_v1"
    verify_nvptx_fixture "$causal_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 88 \
        --ptx "$causal_fixture.ptx" --cubin "$causal_fixture.sm_86.cubin" ||
        fail "cuDNN causal convolution PTX/cubin ABI verification failed: $entry"
done

nwh_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/causal_conv1d_nwh_f32"
verify_sha256 "$nwh_causal_fixture.ptx" d277bbbd8a7a2f3ef3bf9f2fa60b5037e4d1eb75f145df95645400df25745a96
verify_sha256 "$nwh_causal_fixture.sm_86.cubin" c76b9bdf8503396684cd6d77e23d07bea7a50114ba6f46d542f07f18f4c830b9
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_causal_conv1d_nwh_no_stack.py" \
    --ptx "$nwh_causal_fixture.ptx" --cubin "$nwh_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN causal NWH convolution PTX/cubin verification failed'

rnn_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_lstm_f32"
rnn_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_lstm_backward_f32"
verify_sha256 "$rnn_fixture.ptx" deab2b1124472f03af6866fb2192f4989c3dc99a5202bb68bd28efba59896da7
verify_sha256 "$rnn_fixture.sm_86.cubin" a8d9de73120ac1d426124df87e8cc742e0a66881dd6225c134f8a3dfcf6e5016
verify_sha256 "$rnn_backward_fixture.ptx" 30b6fb831c87cd3720b5f43297c3a4f00035e44303d5f87111ade33c1b43c284
verify_sha256 "$rnn_backward_fixture.sm_86.cubin" 2d73e66474bb5fce3cdc2e65493221279418f2d5a409dabe61865d91db11e763
if grep -Eq '(^|[[:space:]])\.local([[:space:]]|$)|%SP([^[:alnum:]_]|$)' \
        "$rnn_fixture.ptx" "$rnn_backward_fixture.ptx"; then
    fail 'cuDNN RNN LSTM PTX has unsupported local stack storage'
fi
for spec in init_f32_v1:80 step_f32_v2:128 init_reserve_f32_v1:72; do
    entry="nvk_cudnn_rnn_lstm_${spec%%:*}"
    verify_nvptx_fixture "$rnn_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$rnn_fixture.ptx" --cubin "$rnn_fixture.sm_86.cubin" ||
        fail "cuDNN RNN LSTM PTX/cubin ABI verification failed: $entry"
done

for spec in init:56 gate:88 recurrent:64 input:56 finish:72 wgrad:88; do
    entry="nvk_cudnn_rnn_lstm_backward_${spec%%:*}_f32_v1"
    verify_nvptx_fixture "$rnn_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$rnn_backward_fixture.ptx" --cubin "$rnn_backward_fixture.sm_86.cubin" ||
        fail "cuDNN RNN LSTM backward PTX/cubin ABI verification failed: $entry"
done

fft_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/fft_causal_conv1d_f32"
verify_sha256 "$fft_causal_fixture.ptx" f3d5e7583943aabe13f6fd28c7c74c4fcbd793a66e79037d8042faad94c70c10
verify_sha256 "$fft_causal_fixture.sm_86.cubin" be81f343f3639ad16fc4a67aa53ef918ef7825136fc7126f9961c9972ae9582a
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py" \
    --ptx "$fft_causal_fixture.ptx" --cubin "$fft_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN FFT causal Conv1d ABI verification failed'

fft_causal_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/fft_causal_conv1d_backward_f32"
verify_sha256 "$fft_causal_backward_fixture.ptx" 1a025eb5b1c666333738d5d980d62c32a0da53163b213298b9a74ecec97b816e
verify_sha256 "$fft_causal_backward_fixture.sm_86.cubin" c360916eaaa1f2d53b4ad1dd57562e94366fac366125dc315497579e0e0de2a5
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py" \
    --ptx "$fft_causal_backward_fixture.ptx" --cubin "$fft_causal_backward_fixture.sm_86.cubin" ||
    fail 'cuDNN FFT causal Conv1d backward ABI verification failed'

longfft_causal_fixture="$REPO_ROOT/cuda/kernels/cudnn/longfft_causal_conv1d_f32"
verify_sha256 "$longfft_causal_fixture.ptx" 5cbaaf39f4405eadd4f45714a056af82a8bfe4edc3533b152b2d8d5fc737ae21
verify_sha256 "$longfft_causal_fixture.sm_86.cubin" dd23e446ab93ad9b94a3a146083e4ad8c2214d8f9b45d1d73da3aec694d50bca
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py" \
    --ptx "$longfft_causal_fixture.ptx" --cubin "$longfft_causal_fixture.sm_86.cubin" ||
    fail 'cuDNN LongFFT causal Conv1d ABI verification failed'

sh "$REPO_ROOT/cuda/kernels/cudnn/verify_bn_finalize_f32.sh" ||
    fail 'cuDNN FusedOps BN finalize PTX/cubin ABI verification failed'

b2b_fixture="$REPO_ROOT/cuda/kernels/cudnn/b2b_causal_conv1d_f32"
verify_sha256 "$b2b_fixture.ptx" 029b38dd55366dcd04dc7968f6aecd2ae059a86cdf48ae6cfd99920457275576
verify_sha256 "$b2b_fixture.sm_86.cubin" b09d8d98f1f138ad3fa539b2b249711e683f213b7c40ef9f617e8691a39bbb81
for precision in f32 f64 16bit; do
    entry="nvk_cudnn_b2b_causal_conv1d_forward_${precision}_v1"
    verify_nvptx_fixture "$b2b_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 72 \
        --ptx "$b2b_fixture.ptx" --cubin "$b2b_fixture.sm_86.cubin" ||
        fail "cuDNN B2B causal Conv1d ABI verification failed: $entry"
done
for precision in f32 f64; do
    for pass in prepare_gradients propagate_mixer input_gradient parameter_gradients; do
        entry="nvk_cudnn_b2b_${pass}_${precision}"
        verify_nvptx_fixture "$b2b_fixture.ptx" "$entry"
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size 120 \
            --ptx "$b2b_fixture.ptx" --cubin "$b2b_fixture.sm_86.cubin" ||
            fail "cuDNN B2B causal Conv1d ABI verification failed: $entry"
    done
done

tanh_fixture="$REPO_ROOT/cuda/kernels/cudnn/rnn_tanh_f32"
verify_sha256 "$tanh_fixture.ptx" 73ff84758985ab1a5a334b272623d66d5db6c2e98f3b4a4a1a852e8d32d25cfb
verify_sha256 "$tanh_fixture.sm_86.cubin" 1c5bb13b346a3f5f5b7c5a0403ae77f66226b9598de50314e59ee98ab93ee4a8
python3 "$REPO_ROOT/cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py" \
    --ptx "$tanh_fixture.ptx" --cubin "$tanh_fixture.sm_86.cubin" ||
    fail 'cuDNN TANH RNN PTX/cubin ABI verification failed'

gat_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_f32"
verify_sha256 "$gat_fixture.ptx" d2869cc136df21e8387c948695c2c213040b706c194f010b8224a1473fbb49a3
verify_sha256 "$gat_fixture.sm_86.cubin" 62565bc6f7c7081a028c5455846f3b154333f0a7e7b045cc23ac9d6e4226a4d7
for pass in scores output; do
    entry="nvk_cudnn_gnn_mha_gat_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 136 \
        --ptx "$gat_fixture.ptx" --cubin "$gat_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GAT PTX/cubin ABI verification failed: $entry"
done

gat_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_backward_f32"
verify_sha256 "$gat_backward_fixture.ptx" ee6ce1adf669cb5dcb1493ff44f570784bb16fd67a14c4a87d2636ae44a9f796
verify_sha256 "$gat_backward_fixture.sm_86.cubin" c5be3d4e1623db6099eb63ccfd5e2ecd3202d76b05cb94404bc74763821fb07f
for pass in zero scores features reduce_source reduce_weights; do
    entry="nvk_cudnn_gnn_mha_gat_backward_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 248 \
        --ptx "$gat_backward_fixture.ptx" --cubin "$gat_backward_fixture.sm_86.cubin" ||
        fail "cuDNN GAT backward PTX/cubin ABI verification failed: $entry"
done

gat_v2_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_v2_f32"
verify_sha256 "$gat_v2_fixture.ptx" 9bd461446c36f699348b6c2b0a6d834f636177ca7362175fdc108d51b8e9a86c
verify_sha256 "$gat_v2_fixture.sm_86.cubin" d4437a15ca256f8193fac11c54d4548db43d894805a5c058426e4f69863f359e
for pass in scores output; do
    entry="nvk_cudnn_gnn_mha_gat_v2_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_v2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 144 \
        --ptx "$gat_v2_fixture.ptx" --cubin "$gat_v2_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GATv2 PTX/cubin ABI verification failed: $entry"
done

gat_v2_backward_fixture="$REPO_ROOT/cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32"
verify_sha256 "$gat_v2_backward_fixture.ptx" 2eea68873ee6bc80d5047483e21ab8467528689f5e1dea8640db0009511f394d
verify_sha256 "$gat_v2_backward_fixture.sm_86.cubin" e5c3a7dfc7633d27cfa6b3d4cb31146868a5c8a6f2927c91ef8d9de1a07fbb43
for pass in zero scores features reduce_source reduce_weights; do
    entry="nvk_cudnn_gnn_mha_gat_v2_backward_${pass}_f32_v1"
    verify_nvptx_fixture "$gat_v2_backward_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 248 \
        --ptx "$gat_v2_backward_fixture.ptx" --cubin "$gat_v2_backward_fixture.sm_86.cubin" ||
        fail "cuDNN GNN GATv2 backward ABI verification failed: $entry"
done

mha_training_fixture="$REPO_ROOT/cuda/kernels/cudnn/mha_training_f32"
verify_sha256 "$mha_training_fixture.ptx" 2a16123cd3524fbfb710155af921f9611ce0878563728b4d934d40dac1aba00a
verify_sha256 "$mha_training_fixture.sm_86.cubin" ac2673070d054f29b359250f430dd3d90402c913929b5807a648dc87ad0ecb0b
for pass in project_kv forward output bwd_query bwd_kv bwd_reduce_q bwd_reduce_k bwd_reduce_v bwd_weights; do
    entry="nvk_cudnn_mha_train_${pass}_v2"
    verify_nvptx_fixture "$mha_training_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 320 \
        --ptx "$mha_training_fixture.ptx" --cubin "$mha_training_fixture.sm_86.cubin" ||
        fail "cuDNN legacy MHA training ABI verification failed: $entry"
done

attn_fixture="$REPO_ROOT/cuda/kernels/cudnn/multihead_attn_f32"
verify_sha256 "$attn_fixture.ptx" bd6d9cea331baf83ad403725573c51be3c637cff3c2fe83d466cb933df73360a
verify_sha256 "$attn_fixture.sm_86.cubin" 639dd4d669b1ba3fe47d5db058228314424eea38717ac63c0bf9b1d01a4d4c5b
verify_nvptx_fixture "$attn_fixture.ptx" nvk_cudnn_attn_f32_forward_v1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_attn_f32_forward_v1 --parameter-size 344 \
    --ptx "$attn_fixture.ptx" --cubin "$attn_fixture.sm_86.cubin" ||
    fail 'cuDNN legacy MHA PTX/cubin ABI verification failed'

lrn_fixture="$REPO_ROOT/cuda/kernels/cudnn/lrn_f32"
verify_sha256 "$lrn_fixture.ptx" ea7a195e1c86a5e381c86a8271e59d0542067d657eb95880626af101055d1c9d
verify_sha256 "$lrn_fixture.sm_86.cubin" 2c61e72057ba2cb6a5eca89ae1583263e16cfdbdeab656abf65a80f4388ffa13
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_lrn_f32 --parameter-size 144 \
    --ptx "$lrn_fixture.ptx" --cubin "$lrn_fixture.sm_86.cubin" ||
    fail 'cuDNN LRN PTX/cubin ABI verification failed'

reduce_fixture="$REPO_ROOT/cuda/kernels/cudnn/reduce_f32"
verify_sha256 "$reduce_fixture.ptx" 6042dd5172f57807c130e3164cf97d7774bd2fce25809b855d69940f57a95328
verify_sha256 "$reduce_fixture.sm_86.cubin" 520a320c4adb61fa0748121dadf9a4521c03ae5c53d879e9265786153e2fea32
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_reduce_f32_v3 --parameter-size 160 \
    --ptx "$reduce_fixture.ptx" --cubin "$reduce_fixture.sm_86.cubin" ||
    fail 'cuDNN reduce PTX/cubin ABI verification failed'

dropout_fixture="$REPO_ROOT/cuda/kernels/cudnn/dropout_f32"
verify_sha256 "$dropout_fixture.ptx" 3b75d8639f8b79ebe0842e1eb677a9be650aec9df066c9a9e62cfe6faa22ed44
verify_sha256 "$dropout_fixture.sm_86.cubin" 2dc9b676786d59818195973070b679ceb57a090ba1a518fcbdcf73cc2e1432c4
for phase in forward backward; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cudnn_dropout_${phase}_f32_v1" --parameter-size 136 \
        --ptx "$dropout_fixture.ptx" --cubin "$dropout_fixture.sm_86.cubin" ||
        fail "cuDNN dropout $phase PTX/cubin ABI verification failed"
done

pointwise_fixture="$REPO_ROOT/cuda/kernels/cudnn/pointwise_f32"
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_f32
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_strided_v3
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_fp8_identity_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_strided_value_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_predicate_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_softmax_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_rng_bernoulli_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_gelu_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_gelu_backward_v1
verify_nvptx_fixture "$pointwise_fixture.ptx" nvk_cudnn_pointwise_activation_v1
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/rebuild-pointwise.sh" e71cb29a71e5713722072fe556321ad5c74d79a81bc8c9756f4ca8cce37e3831
verify_sha256 "$pointwise_fixture.cu" ce5795bb3f764cf102ec852749eafdc58991100f44691bdf87204ab36a639999
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/fp8_convert.cuh" d5d1221bf5fafd9bf0973a988727aeba7bd9132ee291581425cc3b122ffd4584
verify_sha256 "$REPO_ROOT/cuda/kernels/cudnn/pointwise_abi.h" 83c6c0948a83ea1bb4eb790e9d7896faecb88d048bd8426bd3bcab7ad9b32547
verify_sha256 "$pointwise_fixture.ptx" 1368922e095f513b8062c6ad2281c07258b1e706596ee667f1dde84462ce9f22
verify_sha256 "$pointwise_fixture.sm_86.cubin" f8389f162b19cf17f3a79b309e7a96690d05ee6ba34d9d4309846b907b4d120e
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_strided_v3 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN strided pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_fp8_identity_v1 --parameter-size 152 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN FP8 pointwise identity PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_strided_value_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN by-value strided pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_predicate_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN packed predicate pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_softmax_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN safe softmax pointwise PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_rng_bernoulli_v1 --parameter-size 80 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN Bernoulli RNG PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_gelu_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN GELU PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_gelu_backward_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN GELU backward PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_pointwise_activation_v1 --parameter-size 160 \
    --ptx "$pointwise_fixture.ptx" --cubin "$pointwise_fixture.sm_86.cubin" ||
    fail 'cuDNN activation PTX/cubin ABI verification failed'
spmv_fixture="$REPO_ROOT/cuda/kernels/cusparse/spmv"
verify_nvptx_fixture "$spmv_fixture.ptx" nvk_cusparse_spmv
verify_sha256 "$spmv_fixture.ptx" 82712766492255a9ad974ef8c3ef6f86de72e2a50dd08f456492166fd2560181
verify_sha256 "$spmv_fixture.sm_86.cubin" 95d369700143d66d436ac73fde4ffd018883c96a16bb08c3cad95846c92f76a1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spmv --parameter-size 120 \
    --ptx "$spmv_fixture.ptx" --cubin "$spmv_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpMV PTX/cubin ABI verification failed'
spmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/spmm"
verify_nvptx_fixture "$spmm_fixture.ptx" nvk_cusparse_spmm
verify_sha256 "$spmm_fixture.ptx" a130fa4d72a3e7ef32c708115b364d1bdecb4eee6231e60a367541ad6d2dcc20
verify_sha256 "$spmm_fixture.sm_86.cubin" dec283fdfa5ddf156369651ee1601ab8f32bc5e0b85f0852c42476b912d69ed2
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spmm --parameter-size 200 \
    --ptx "$spmm_fixture.ptx" --cubin "$spmm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpMM PTX/cubin ABI verification failed'
coo_fixtures="$REPO_ROOT/cuda/kernels/cusparse"
verify_sha256 "$coo_fixtures/spmv_coo.ptx" c585bd205948000eea0a1bd071853b59e18aa1d7622cd111e7231105ba5cefdc
verify_sha256 "$coo_fixtures/spmv_coo.sm_86.cubin" ead4233fe420e1f10ff7c3bfe082b3e1412875fcee17721926d456ceb5da958f
verify_sha256 "$coo_fixtures/spmm_coo.ptx" 3d9f3ce6adb87323fce28530a1149372a1507f412629bf496f1df165da03995e
verify_sha256 "$coo_fixtures/spmm_coo.sm_86.cubin" 245eee96350975fd4f75a28b9661025f4466c2fd4809e3b67ef046866ae43ade
for fixture in spmv_coo:120 spmm_coo:200; do
    kernel=${fixture%:*}
    parameter_size=${fixture#*:}
    verify_nvptx_fixture "$coo_fixtures/$kernel.ptx" "nvk_cusparse_$kernel"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_$kernel" --parameter-size "$parameter_size" \
        --ptx "$coo_fixtures/$kernel.ptx" --cubin "$coo_fixtures/$kernel.sm_86.cubin" ||
        fail "cuSPARSE $kernel PTX/cubin ABI verification failed"
done
spsv_fixture="$REPO_ROOT/cuda/kernels/cusparse/spsv"
verify_sha256 "$spsv_fixture.ptx" 7a028a7b8a38b4aeaba9e51b3e8d9875cdce73b7e07ea24c99caaab60bdda138
verify_sha256 "$spsv_fixture.sm_86.cubin" b7bccbf61155b93c1637bfbb26214f273e97bfb213cd31392619ce9d7f05a5b7
for mode in host device; do
    verify_nvptx_fixture "$spsv_fixture.ptx" "nvk_cusparse_spsv_$mode"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusparse_spsv_$mode" --parameter-size 96 \
        --ptx "$spsv_fixture.ptx" --cubin "$spsv_fixture.sm_86.cubin" ||
        fail "cuSPARSE SpSV $mode PTX/cubin ABI verification failed"
done
legacy_sparse_fixture="$REPO_ROOT/cuda/kernels/cusparse/legacy"
verify_sha256 "$legacy_sparse_fixture.ptx" 1c69d03de0fd819dfb60bed5bf6c02960ded16e28b4216a0222982e27655d7b8
verify_sha256 "$legacy_sparse_fixture.sm_86.cubin" fe23967bd6519a0be6b91def9fdddacc5af09a696eb630f610a9681ca0bd0d24
for spec in identity_permutation:16 xcoo2csr:32 csrgeam2_count:64 csrgeam2_scan:32 \
    scsrgeam2:152 dcsrgeam2:152 ccsrgeam2:152 zcsrgeam2:152; do
    entry="nvk_cusparse_${spec%%:*}"
    verify_nvptx_fixture "$legacy_sparse_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$legacy_sparse_fixture.ptx" --cubin "$legacy_sparse_fixture.sm_86.cubin" ||
        fail "cuSPARSE legacy PTX/cubin ABI verification failed: $entry"
done

bsrmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrmm_expand.sm_86"
verify_sha256 "$bsrmm_fixture.ptx" 3e0b3241eea13e7862c623ca4bdb1d2752fe1dcc681f38b2ff6fdfa27f3a33c0
verify_sha256 "$bsrmm_fixture.cubin" b8eb7ee736fdcfbf6fafdd902f96a6e87e143ff7387c765a2739c90f870faacd
for spec in validate_row_offsets:8,8,4,4,4 expand_row_offsets:8,8,8,4,4,4,4 \
    expand_values_f32:8,8,8,8,8,8,8,4,4,4,4,4,4 \
    expand_values_f64:8,8,8,8,8,8,8,4,4,4,4,4,4; do
    entry="nvk_cusparse_bsrmm_${spec%:*}"
    verify_nvptx_fixture "$bsrmm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --scalar-widths "${spec#*:}" \
        --ptx "$bsrmm_fixture.ptx" --cubin "$bsrmm_fixture.cubin" ||
        fail "cuSPARSE BSRMM ABI verification failed: $entry"
done

for precision in f32 f64 c32 c64; do
    entry="nvk_cusparse_bsr_product_$precision"
    verify_nvptx_fixture "$bsrmm_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 128 \
        --ptx "$bsrmm_fixture.ptx" --cubin "$bsrmm_fixture.cubin" ||
        fail "cuSPARSE direct BSR product ABI verification failed: $entry"
done

bsrsv2_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsv2"
verify_sha256 "$bsrsv2_fixture.ptx" 0e5576e68aa3b6a9d130fce91441c2ba47bffcf60c0735ff3c216ecdce6167b7
verify_sha256 "$bsrsv2_fixture.sm_86.cubin" 8f488edd138ee61adb6823048a799eddff279cdfb99d1dbaa6611aed2f928a7b
for spec in analysis solve_f32 solve_f64; do
    entry="nvk_cusparse_bsrsv2_$spec"
    verify_nvptx_fixture "$bsrsv2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 112 \
        --ptx "$bsrsv2_fixture.ptx" --cubin "$bsrsv2_fixture.sm_86.cubin" ||
        fail "cuSPARSE BSRsv2 ABI verification failed: $entry"
done

bsrsv2_complex_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsv2_complex"
verify_sha256 "$bsrsv2_complex_fixture.ptx" 0e6fbe2053ee124f96ba7caf21e5b0857df1e25b7527ac96e6a61e609690d445
verify_sha256 "$bsrsv2_complex_fixture.sm_86.cubin" bf6db424bcce0290f2e008b85deaa256b5fb24b5f7257c617bbd8e99a2b84a49
for spec in c32 c64; do
    entry="nvk_cusparse_bsrsv2_solve_$spec"
    verify_nvptx_fixture "$bsrsv2_complex_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 120 \
        --ptx "$bsrsv2_complex_fixture.ptx" \
        --cubin "$bsrsv2_complex_fixture.sm_86.cubin" ||
        fail "cuSPARSE complex BSRsv2 ABI verification failed: $entry"
done

bsrsm2_fixture="$REPO_ROOT/cuda/kernels/cusparse/bsrsm2"
verify_sha256 "$bsrsm2_fixture.ptx" 45f4c72e2189b244b774d6f1259b283b440a4f96a58b8359ab547982cb66371e
verify_sha256 "$bsrsm2_fixture.sm_86.cubin" e63f91abe3a37d8283e77060d762bd5ade0cab41eca2872e3bcacd167cd6a413
for spec in analysis solve_f32 solve_f64 solve_c32 solve_c64; do
    entry="nvk_cusparse_bsrsm2_$spec"
    verify_nvptx_fixture "$bsrsm2_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 136 \
        --ptx "$bsrsm2_fixture.ptx" --cubin "$bsrsm2_fixture.sm_86.cubin" ||
        fail "cuSPARSE BSRSM2 ABI verification failed: $entry"
done

sddmm_fixture="$REPO_ROOT/cuda/kernels/cusparse/sddmm"
verify_sha256 "$sddmm_fixture.ptx" 9bee11716b5bcef9d9311b0dd893b57306811274545288e786b12973fcc6047b
verify_sha256 "$sddmm_fixture.sm_86.cubin" dfdaf983d1722852a058f35b444b7f8b00f072cc4480b790a1530045a9bbe91c
verify_nvptx_fixture "$sddmm_fixture.ptx" nvk_cusparse_sddmm
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_sddmm --parameter-size 176 \
    --ptx "$sddmm_fixture.ptx" --cubin "$sddmm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SDDMM PTX/cubin ABI verification failed'

sort_fixture="$REPO_ROOT/cuda/kernels/cusparse/legacy_sort"
verify_sha256 "$sort_fixture.ptx" 5da06a383e72f7b4be0164543100b9a32a3012bbdc2158343806571963061fff
verify_sha256 "$sort_fixture.sm_86.cubin" 672c056d1c09380ea85d697e99376f10ce734ec061ed5cb4bd0f0c5a7f4c0367
for entry in nvk_cusparse_coosort_merge_pass nvk_cusparse_csrsort_merge_pass; do
    verify_nvptx_fixture "$sort_fixture.ptx" "$entry"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 64 \
        --ptx "$sort_fixture.ptx" --cubin "$sort_fixture.sm_86.cubin" ||
        fail "cuSPARSE sort PTX/cubin ABI verification failed: $entry"
done

spgemm_fixture="$REPO_ROOT/cuda/kernels/cusparse/spgemm"
verify_nvptx_fixture "$spgemm_fixture.ptx" nvk_cusparse_spgemm
verify_sha256 "$spgemm_fixture.ptx" bb42286117c0a9f57c5e9a47d59aaa457ea9cb2dcaea4129812f7259e49270f5
verify_sha256 "$spgemm_fixture.sm_86.cubin" 1982dac03f46013e6f501909e58c8099a3e8cb5f1cd6f1102943b3a59be605dd
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cusparse_spgemm --parameter-size 248 \
    --ptx "$spgemm_fixture.ptx" --cubin "$spgemm_fixture.sm_86.cubin" ||
    fail 'cuSPARSE SpGEMM PTX/cubin ABI verification failed'
cusolver_fixture="$REPO_ROOT/cuda/kernels/cusolver/cholesky"
verify_sha256 "$cusolver_fixture.ptx" d5c7fcd8018b9f369da5843fd820e3411c200d8ec84d1fec5d165a0ddb71b8c3
verify_sha256 "$cusolver_fixture.sm_86.cubin" 6ef51139b2c4e659f12924073fdb658db1d13d1bf45661c0448b29d37d3393d4
for precision in s d; do
    verify_nvptx_fixture "$cusolver_fixture.ptx" "nvk_cusolver_${precision}potrf" 8
    verify_nvptx_fixture "$cusolver_fixture.ptx" "nvk_cusolver_${precision}potrs" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}potrf" --parameter-size 32 \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}potrf PTX/cubin ABI verification failed"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}potrs" --parameter-size 48 \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}potrs PTX/cubin ABI verification failed"
done
for spec in spotrf:32 dpotrf:32 spotrs:48 dpotrs:48; do
    entry="nvk_cusolver_${spec%%:*}_batched"
    verify_nvptx_fixture "$cusolver_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size "${spec##*:}" \
        --ptx "$cusolver_fixture.ptx" --cubin "$cusolver_fixture.sm_86.cubin" ||
        fail "cuSOLVER batched Cholesky PTX/cubin ABI verification failed: $entry"
done
complex_cholesky_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_cholesky"
verify_sha256 "$complex_cholesky_fixture.ptx" 5e509a57de2115fc94c0cd2788c4ae99ab3ecf99017c2b98d7f7ed9ff48eb358
verify_sha256 "$complex_cholesky_fixture.sm_86.cubin" 6aaf5a0f570ab2500d5c289629eafe56408565446066eb32e13d8e11e023febe
for precision in c z; do
    for spec in potrf:32 potrs:48 potrf_batched:32 potrs_batched:48; do
        entry="nvk_cusolver_${precision}${spec%%:*}"
        verify_nvptx_fixture "$complex_cholesky_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec##*:}" \
            --ptx "$complex_cholesky_fixture.ptx" --cubin "$complex_cholesky_fixture.sm_86.cubin" ||
            fail "cuSOLVER complex Cholesky PTX/cubin ABI verification failed: $entry"
    done
done
lu_fixture="$REPO_ROOT/cuda/kernels/cusolver/lu"
verify_sha256 "$lu_fixture.ptx" 81e20c4396d571f74433f9574596a6967e445bdaaa64a38d01b521bebd6fca77
verify_sha256 "$lu_fixture.sm_86.cubin" 9f6cc925f2c1fc965b8bc0c6dffd6de35da97a5d62359b60f10ae2a4ba92f201
for precision in s d c z; do
    verify_nvptx_fixture "$lu_fixture.ptx" "nvk_cusolver_${precision}getrf" 8
    verify_nvptx_fixture "$lu_fixture.ptx" "nvk_cusolver_${precision}getrs" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}getrf" --parameter-size 40 \
        --ptx "$lu_fixture.ptx" --cubin "$lu_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}getrf PTX/cubin ABI verification failed"
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}getrs" --parameter-size 56 \
        --ptx "$lu_fixture.ptx" --cubin "$lu_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}getrs PTX/cubin ABI verification failed"
done
geqrf_fixture="$REPO_ROOT/cuda/kernels/cusolver/geqrf"
verify_sha256 "$geqrf_fixture.ptx" 47d087f972c9895a307a169f9c2607831941c20b98c415c160d4835bc0fb43b6
verify_sha256 "$geqrf_fixture.sm_86.cubin" 2c1ca7cc969b1486521c95a7062b153242f974c63d4535675eda67c3391ec862
for precision in s d; do
    verify_nvptx_fixture "$geqrf_fixture.ptx" "nvk_cusolver_${precision}geqrf" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "nvk_cusolver_${precision}geqrf" --parameter-size 40 \
        --ptx "$geqrf_fixture.ptx" --cubin "$geqrf_fixture.sm_86.cubin" ||
        fail "cuSOLVER ${precision}geqrf PTX/cubin ABI verification failed"
done
potri_fixture="$REPO_ROOT/cuda/kernels/cusolver/potri"
verify_sha256 "$potri_fixture.ptx" e81f06889b72350086def77c9a20b692bc43b3caa218f4255b6b62a6c9e72365
verify_sha256 "$potri_fixture.sm_86.cubin" 16150014cf103b8ec8bd8e92deebcb4a737652866b2e69e5a73e824fc88bc08d
for precision in s d; do
    kernel="nvk_cusolver_${precision}potri"
    verify_nvptx_fixture "$potri_fixture.ptx" "$kernel" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size 40 \
        --ptx "$potri_fixture.ptx" --cubin "$potri_fixture.sm_86.cubin" ||
        fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
done
complex_unmqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_unmqr"
verify_sha256 "$complex_unmqr_fixture.ptx" f84c4225dcf70b083e243178e8672156d5f7440b024a8014ed5698f8a3ad7eb3
verify_sha256 "$complex_unmqr_fixture.sm_86.cubin" 0efb530814300b4918771f61b4a220e09af7523b22f28538a46b3b5fe87c959d
for entry in nvk_cusolver_cunmqr nvk_cusolver_zunmqr; do
    verify_nvptx_fixture "$complex_unmqr_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 64 \
        --ptx "$complex_unmqr_fixture.ptx" --cubin "$complex_unmqr_fixture.sm_86.cubin" ||
        fail "cuSOLVER complex UNMQR ABI verification failed: $entry"
done

complex_qr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_geqrf"
verify_sha256 "$complex_qr_fixture.ptx" c0d8a61be52141e75edd3813540e5a7899c90f0b5afc16a18ca8d2a6ecfa0ddd
verify_sha256 "$complex_qr_fixture.sm_86.cubin" c67260a95a373bf6608c22ee9d472a5773aa3d51cbd4b934ef4f93e9c36041f3
for precision in c z; do
    entry="nvk_cusolver_${precision}geqrf"
    verify_nvptx_fixture "$complex_qr_fixture.ptx" "$entry" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 40 \
        --ptx "$complex_qr_fixture.ptx" --cubin "$complex_qr_fixture.sm_86.cubin" ||
        fail "cuSOLVER complex QR PTX/cubin ABI verification failed: $entry"
done
ungqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/complex_ungqr"
verify_sha256 "$ungqr_fixture.ptx" 92517a0e7e6c291a3ae9f9f49150cc494fd90eb3087e01e6c5d75039c80b5178
verify_sha256 "$ungqr_fixture.sm_86.cubin" 804091c608b9413e223d21ca638b1cb455ee758444772a2844bfc1c5c98d6414
for precision in c z; do
    for spec in ungqr_copy:32 ungqr:48; do
        entry="nvk_cusolver_${precision}${spec%:*}"
        verify_nvptx_fixture "$ungqr_fixture.ptx" "$entry" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$entry" --parameter-size "${spec#*:}" \
            --ptx "$ungqr_fixture.ptx" --cubin "$ungqr_fixture.sm_86.cubin" ||
            fail "cuSOLVER complex UNGQR ABI verification failed: $entry"
    done
done

orgqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/orgqr"
verify_sha256 "$orgqr_fixture.ptx" 9de16ae400717442b31b422ce179405796f907a969cba1e6d7ed0a122796a4d7
verify_sha256 "$orgqr_fixture.sm_86.cubin" a57c8ff49be594df0143531a9071d5f55da8158e920b95e35f66811f06de1125
for precision in s d; do
    for fixture in orgqr_copy:32 orgqr:48; do
        kernel="nvk_cusolver_${precision}${fixture%:*}"
        verify_nvptx_fixture "$orgqr_fixture.ptx" "$kernel" 8
        python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
            --entry "$kernel" --parameter-size "${fixture#*:}" \
            --ptx "$orgqr_fixture.ptx" --cubin "$orgqr_fixture.sm_86.cubin" ||
            fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
    done
done
ormqr_fixture="$REPO_ROOT/cuda/kernels/cusolver/ormqr"
verify_sha256 "$ormqr_fixture.ptx" d7a85fee7f931eccdc957fb765ee6137bfe4d7f8ca2ace5c00579b40ac985f74
verify_sha256 "$ormqr_fixture.sm_86.cubin" 407d5786a7ec63ab1601948216c1b67b5648221696ef7c9daf3acb3fee1066ab
for precision in s d; do
    kernel="nvk_cusolver_${precision}ormqr"
    verify_nvptx_fixture "$ormqr_fixture.ptx" "$kernel" 8
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$kernel" --parameter-size 64 \
        --ptx "$ormqr_fixture.ptx" --cubin "$ormqr_fixture.sm_86.cubin" ||
        fail "cuSOLVER $kernel PTX/cubin ABI verification failed"
done
curand_fixture="$REPO_ROOT/cuda/kernels/curand/curand_philox"
verify_nvptx_fixture "$curand_fixture.ptx" nvk_curand_philox_generate
verify_sha256 "$curand_fixture.ptx" 8c82ea7ae9842f5d3708de86f83937d6d2b03b7432ad0592eeb44d16eaa97abc
verify_sha256 "$curand_fixture.sm_86.cubin" 655a6a3675fcfdb107d280fd7dff5183244776a80aa53192d3ce1351c0e0b6b1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_curand_philox_generate --parameter-size 48 \
    --ptx "$curand_fixture.ptx" --cubin "$curand_fixture.sm_86.cubin" ||
    fail 'cuRAND Philox PTX/cubin ABI verification failed'

fft_fixture="$REPO_ROOT/cuda/kernels/cufft/fft_kernels"
for kernel in nvk_cufft_radix2_stage nvk_cufft_radix2_stage_z \
    nvk_cufft_transpose nvk_cufft_transpose_z nvk_cufft_permute3d \
    nvk_cufft_permute3d_z nvk_cufft_expand_hermitian3d \
    nvk_cufft_expand_hermitian3d_z; do
    verify_nvptx_fixture "$fft_fixture.ptx" "$kernel"
done
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_permute3d \
    --scalar-widths 8,8,4,4,4,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 permutation PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_permute3d_z \
    --scalar-widths 8,8,4,4,4,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 FP64 permutation PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_expand_hermitian3d \
    --scalar-widths 8,8,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 Hermitian expansion PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_expand_hermitian3d_z \
    --scalar-widths 8,8,4,4,4,4 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT rank-3 FP64 Hermitian expansion PTX/cubin ABI verification failed'
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cufft_copy_embedded --parameter-size 72 \
    --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
    fail 'cuFFT embedded transfer PTX/cubin ABI verification failed'
for entry in nvk_cufft_gather_lowp nvk_cufft_scatter_lowp; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --parameter-size 128 \
        --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
        fail 'cuFFT low-precision transfer PTX/cubin ABI verification failed'
done
for entry in nvk_cufft_bluestein nvk_cufft_bluestein_z; do
    python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
        --entry "$entry" --scalar-widths 8,8,8,4,4,4,4,4 \
        --ptx "$fft_fixture.ptx" --cubin "$fft_fixture.sm_86.cubin" ||
        fail 'cuFFT Bluestein PTX/cubin ABI verification failed'
done
verify_sha256 "$REPO_ROOT/cuda/kernels/cufft/fft_lowp_abi.h" 288d656f62de613bcb07379680f20e2117e5d34b1618156d8faae6a6a0ec4e0c
verify_sha256 "$fft_fixture.cu" 30820ba43faf9cdb7b0dd8a3e1ebc33faa39df01ad01b09f008972ed32fb6eff
verify_sha256 "$fft_fixture.ptx" 77a1d04750d14ce3811d7f8edd9b2b66e5ec9eda532358aa4a2840d378e8a0eb
verify_sha256 "$fft_fixture.sm_86.cubin" 82300a59995f99f858a4514c30ca6a1bf4890cdeecac7022e944861c0a81d93a
op_tensor_fixture="$REPO_ROOT/cuda/kernels/cudnn/op_tensor_f32"
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_op_tensor_f32
verify_sha256 "$op_tensor_fixture.ptx" 8a0f0f8e31b81f658f22dea4ef4f5841d48a0faa44cca22d4f69ca5da9e5bb8a
verify_sha256 "$op_tensor_fixture.sm_86.cubin" 5cf658017ab4ee75ea0fb74e2292456ffde021ac9e4b3cb5e445b94770f00d53
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_op_tensor_f32 --parameter-size 136 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN OpTensor PTX/cubin ABI verification failed'
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_tensor_update_f32
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_tensor_update_f32 --parameter-size 96 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor update PTX/cubin ABI verification failed'
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_tensor_fill_f32
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_tensor_fill_f32 --parameter-size 64 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN tensor fill PTX/cubin ABI verification failed'
verify_nvptx_fixture "$op_tensor_fixture.ptx" nvk_cudnn_tensor_fill_u16_v1
python3 "$REPO_ROOT/cuda/kernels/cublaslt/verify_cubin.py" \
    --entry nvk_cudnn_tensor_fill_u16_v1 --parameter-size 64 \
    --ptx "$op_tensor_fixture.ptx" --cubin "$op_tensor_fixture.sm_86.cubin" ||
    fail 'cuDNN raw 16-bit tensor fill PTX/cubin ABI verification failed'

if [[ -n $RENDERER_ARCHIVE ]]; then
    include_renderer
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    include_self_built_renderer
fi

cat > "$package_root/VERSION" <<EOF
package=NVK CUDA compatibility SDK
source_commit=$git_commit
sdk_inputs=$tree_state
architecture=x86_64
target_gpu=RTX 3080 sm_86
cusparse_abi=12.5.10.65
cusolver_abi=11.7.5.82
EOF
if [[ -n $RENDERER_ARCHIVE ]]; then
    cat >> "$package_root/VERSION" <<EOF
renderer=NullMoth-NVK-3.1
renderer_sha256=$RENDERER_MEMBER_SHA256
renderer_default=SDK-bundled
EOF
elif [[ -n $LARGE_CUBIN_BASE ]]; then
    cat "$stage/renderer-version" >> "$package_root/VERSION"
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    cat >> "$package_root/VERSION" <<EOF
renderer=self-built-NVK
renderer_source_project=$self_renderer_source_project
renderer_source_revision=$self_renderer_source_revision
renderer_sha256=$self_renderer_sha256
renderer_default=SDK-bundled
EOF
else
    cat >> "$package_root/VERSION" <<'EOF'
renderer=system
renderer_default=system-path
EOF
fi

copy_source cuda/experiments/SDK-REGRESSION.txt experiments/SDK-REGRESSION.txt
copy_source cuda/experiments/SDK-REGRESSION.zh-CN.txt experiments/SDK-REGRESSION.zh-CN.txt
copy_source cuda/experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md
copy_source cuda/tests/cuda_large_section_renderer_regression.py tests/cuda_large_section_renderer_regression.py
copy_source cuda/tests/sdk_renderer.py tests/sdk_renderer.py
copy_source cuda/renderer/nvk-large-cubin-sections.patch cuda/renderer/nvk-large-cubin-sections.patch
copy_source cuda/renderer/README.md cuda/renderer/README.md
cat > "$package_root/README.txt" <<'EOF'
Hackintosh-cuda development SDK

For local GGUF inference, use the inference release and installation guide:
https://github.com/GeekAudio/Hackintosh-cuda/releases/latest
https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/inference/README.md

This development SDK is for compatibility and regression checks. Training,
fine-tuning, and framework experiments are outside the inference support scope.
Experimental test instructions are in experiments/SDK-REGRESSION.txt.
Run its commands from the SDK root. For Hugging Face Qwen3 weights, see
experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md.
After configuring the CUDA PyTorch environment described there, run
bin/qwen3-infer --model "$MODEL_DIR" --prompt "What is a GPU?"
The sm_86 FP16 client expects local Qwen3-0.6B weights and Transformers 4.53.3.
Use --compare-graph for a first request including capture and upload, followed
by paired graph and eager timings with exact token checks.
Use --no-graph for the previous fused path, or --compare to compare eager fusion modes.
For Qwen3-8B IQ4_XS and Q4_K_L, see tests/ggml-graph/QWEN3-8B.md.
The bin/qwen3-8b launcher uses the separate b12921 GGUF client and CUDA plugin.
The experiment index is at:
https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/README.md

Verify file integrity with:

  shasum -a 256 -c SHA256SUMS

简体中文

此包为 Hackintosh-cuda 开发 SDK。运行本地 GGUF 推理时，请使用推理正式发布包和安装指南：
https://github.com/GeekAudio/Hackintosh-cuda/releases/latest
https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/inference/README.md#简体中文

开发 SDK 用于兼容性及回归验证。训练、微调和框架实验不在推理支持范围内。
实验测试步骤见 experiments/SDK-REGRESSION.zh-CN.txt，命令从解压后的 SDK 根目录运行。
Hugging Face Qwen3 权重的验证步骤见 experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md。
按该指南准备好 CUDA 版 PyTorch 环境后，运行
bin/qwen3-infer --model "$MODEL_DIR" --prompt "什么是显卡？"
此 sm_86 FP16 客户端需要本地 Qwen3-0.6B 权重和 Transformers 4.53.3。
使用 --compare-graph 可测量含建图和上传的首请求速度，随后交替对比图重放与
直接执行的速度，并逐个核对 token ID。
使用 --no-graph 可恢复上一版融合路径，--compare 可对比直接执行时融合前后的表现。
Qwen3-8B 的 IQ4_XS 和 Q4_K_L 用法见 tests/ggml-graph/QWEN3-8B.md。
bin/qwen3-8b 启动器需要独立的 b12921 GGUF 客户端和 CUDA 插件。
完整实验目录：
https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/README.md#简体中文

使用以下命令核对包内文件：

  shasum -a 256 -c SHA256SUMS
EOF

printf '\n' >> "$package_root/experiments/SDK-REGRESSION.txt"
if [[ -n $RENDERER_ARCHIVE ]]; then
    cat >> "$package_root/experiments/SDK-REGRESSION.txt" <<'EOF'
Optional bundled NullMoth 3.1 renderer and relocation type 58

This package includes the official NullMoth v3.1 NVK renderer at
renderer/libvulkan_nouveau.dylib. With no explicit path or
CUDA_VK_ICD_LIBRARY override, the SDK selects that bundled renderer before the
system ICD. To select it explicitly for this test process, set:

  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  CUDA_VK_ICD_LIBRARY="$PWD/renderer/libvulkan_nouveau.dylib" \
    ./bin/driver_link --require-external-call

On RTX 3080 / sm_86, the recorded installed ICD (SHA-256
3e9b18a02908c1c0a15a6753506a11c6f717558a0199c18ac6effc0e14f7b0c8) linked
this test's module but rejected its R_CUDA_ABS47_34 type-58 relocation at
import with CUDA_ERROR_INVALID_IMAGE. The bundled v3.1 renderer imported the
same linked module and passed all 67 CPU-reference values and guard checks. This proves
the tested external-call path only, not support for every CUDA cubin or CUDA
API. The environment setting affects only that process; this SDK package does
not install or replace the machine's system renderer. See
renderer/PROVENANCE.txt and renderer/licenses/ for the renderer source and
license records.

With NVIDIA's stock NVVM 12.9.86, official CUDA 12.9.86 libdevice, and Numba
0.59.1, the strict GPU test above passed on RTX 3080 / sm_86: all 259 sin
results had maximum absolute error 1.11e-16 with both guard values correct;
all 26 nextafter values matched bit for bit.

EOF
elif [[ -n $RENDERER_BUILD_DIR ]]; then
    cat >> "$package_root/experiments/SDK-REGRESSION.txt" <<EOF
Self-built NVK renderer and hardware evidence

This package contains a renderer built from $self_renderer_source_project at
source revision $self_renderer_source_revision. It is a self-built fork binary,
not an official prebuilt NullMoth renderer. The packaged signed renderer SHA-256
is $self_renderer_sha256; the raw build SHA-256 is $self_renderer_raw_sha256.
Its runtime dependencies, exact build source inputs, builder script, Mesa base,
and Mesa/NullMoth/NAK licenses are kept under renderer/. The signed dylib was
reproduced from the raw build with the declared ad-hoc code-signing identity.

On RTX 3080 / sm_86, the recorded raw virtual sm_52 cubin was passed directly
to vector_add at four sizes with guards. Separately, nvvm_vector compiled
vendor NVVM IR, confirmed the original sm_52 target, and passed its 259-value
numerical test with guards. The cross-module external-call gate passed
$self_renderer_external_call_values CPU-reference values. Stock NVVM Numba libdevice sin passed
$self_renderer_numba_sin_count values with maximum absolute error
$self_renderer_numba_sin_error and guards intact; nextafter passed
$self_renderer_numba_nextafter_count values bit-for-bit. The original commands
and output are in renderer/tests/GPU-TESTS.txt; its SHA-256 is
$self_renderer_test_report_sha256.

Select this renderer explicitly for an individual process:

  CUDA_VK_ICD_LIBRARY="\$PWD/renderer/libvulkan_nouveau.dylib" \\
    ./bin/driver_link --require-external-call

Recheck the bundled raw virtual sm_52 image and vendor NVVM target with your
external NVIDIA libraries:

  CUDA_VK_ICD_LIBRARY="\$PWD/renderer/libvulkan_nouveau.dylib" \\
  NVK_CUDA_LIBNVVM=/path/to/libnvvm.so \\
  NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \\
    ./bin/nvvm_vector --expect-target sm_52
  CUDA_VK_ICD_LIBRARY="\$PWD/renderer/libvulkan_nouveau.dylib" \\
    ./bin/vector_add ./renderer/tests/virtual52-sm86.cubin

The SDK does not replace or install a machine-wide renderer. The test evidence
proves only the listed hardware cases and does not establish support for every
CUDA binary or API.

EOF
else
    cat >> "$package_root/experiments/SDK-REGRESSION.txt" <<'EOF'
This system-only variant falls back to the installed ICD when no explicit path
or CUDA_VK_ICD_LIBRARY override is set. Type-58 external-call support depends
on the renderer selected by that process. A separately packaged SDK can bundle
either the official NullMoth 3.1 renderer or a source-identified self-built
renderer.

For sm_86, the SDK's PTX linker emits position-independent calls by default.
Run bin/driver_link --require-pic-call with NVK_CUDA_NVJITLINK set. Prebuilt
application cubins with type-58 relocations still need a matching NVK renderer
or a rebuild with the SDK linker.

EOF
fi

cat >> "$package_root/experiments/SDK-REGRESSION.txt" <<'EOF'

Build and licensing

This archive contains built libraries, matching headers, examples, tests,
fixtures, and checksums. It does not contain the driver source or CUDA compiler
toolchain. The root LICENSE governs this repository component.
licenses/macuda/LICENSE covers the separately identified macuda GEMM fixture.
licenses/zstd/LICENSE covers the Zstandard decoder used for CUDA fatbins.
See cuda/kernels/README.md and cuda/kernels/macuda/README.md for fixture
provenance and source details. tests/clang_host_stub.cu and
tests/clang_host_compat.h are the Clang host-launch source. tests/make_nvfatbin.c
and dlss/ contain the small helper's source; the NVIDIA fatbin and Clang PTX
fixtures are under cuda/kernels/. tests/legacy_argument_sizes.cu exercises the
legacy cudaSetupArgument/cudaLaunch path with 1, 2, 3 and 5-byte parameters.
cuda/kernels/rebuild-legacy-argument-sizes.sh can regenerate its sm_86 cubin
and fatbin from the checked-in PTX with compatible NVIDIA nvJitLink and nvFatbin
libraries.

Verify file integrity with:

  shasum -a 256 -c SHA256SUMS
EOF

for name in "${required_build_files[@]}"; do
    case "$name" in
        libcuda_nvk.dylib) component=libcuda ;;
        lib*_nvk.dylib) component=${name#lib}; component=${component%_nvk.dylib} ;;
        *) component=$name ;;
    esac
    codesign --force --sign - --identifier "org.geekaudio.nvk-cuda.$component" \
        "$package_root/bin/$name" >/dev/null
done

for name in "${required_build_files[@]}"; do
    path="$package_root/bin/$name"
    lipo "$path" -verify_arch x86_64 >/dev/null || fail "$name is not an x86_64 Mach-O file"
    codesign --verify --strict "$path" >/dev/null || fail "signature verification failed: $name"
    install_name=$(otool -D "$path" 2>/dev/null | sed -n '2s/^[[:space:]]*//p' || true)
    case "$name" in
        lib*_nvk.dylib)
            [[ $install_name == "@rpath/$name" ]] ||
                fail "$name has an unexpected install_name: ${install_name:-<none>}"
            ;;
    esac
    dependency_list=$(otool -L "$path" |
        sed -n '2,$s/^[[:space:]]*\([^ ]*\) .*/\1/p' |
        awk -v own="$install_name" '$1 != own { print $1 }')
    if printf '%s\n' "$dependency_list" | grep -q '@rpath/'; then
        otool -l "$path" | grep -q '@loader_path' ||
            fail "$name has @rpath dependencies but no relocatable @loader_path runpath"
    fi

    while IFS= read -r dependency; do
        case "$dependency" in
            /usr/lib/*|/System/Library/*)
                ;;
            @rpath/*)
                dependency_name=${dependency##*/}
                [[ -e $package_root/bin/$dependency_name ]] ||
                    fail "$name refers to an unbundled dylib: $dependency"
                ;;
            *)
                fail "$name has a non-portable dependency: $dependency"
                ;;
        esac
    done < <(otool -L "$path" | sed -n '2,$s/^[[:space:]]*\(.*\) (compatibility version.*$/\1/p')
done

(
    cd "$package_root"
    find . -type f ! -name SHA256SUMS -print | LC_ALL=C sort |
        while IFS= read -r relative_file; do
            shasum -a 256 "${relative_file#./}"
        done
) > "$package_root/SHA256SUMS"

(
    cd "$package_root"
    shasum -a 256 -c SHA256SUMS
) >/dev/null || fail 'staged content checksum verification failed'

COPYFILE_DISABLE=1 tar --no-xattrs --no-mac-metadata \
    -czf "$temporary_archive" -C "$stage" "$package_name"
tar -tzf "$temporary_archive" > "$stage/archive-files.txt" || fail 'cannot read generated archive'
if grep -E '(^|/)\._|(^|/)\.DS_Store$' "$stage/archive-files.txt" >/dev/null; then
    fail 'archive contains AppleDouble or Finder metadata'
fi
if ! grep -q "^$package_name/SHA256SUMS$" "$stage/archive-files.txt"; then
    fail 'archive is missing SHA256SUMS'
fi
for relative_file in \
    bin/compile-cu-object \
    bin/verify_host_entries.py \
    bin/libnvvm_nvk.dylib \
    bin/libnvvm.dylib \
    bin/libnvrtc_nvk.dylib \
    bin/libnvrtc.dylib \
    bin/libnvJitLink_nvk.dylib \
    bin/libnvJitLink.dylib \
    bin/libcupti_nvk.dylib \
    bin/libcupti.dylib \
    bin/cuda_kernel_trace_gpu \
    bin/cupti_runtime_driver_join_gpu \
    bin/nvvm_compile \
    bin/nvrtc_compile \
    bin/nvjitlink_worker \
    bin/nvrtc_compile_run \
    bin/nvrtc_extended_abi \
    bin/nvrtc_pch_artifact \
    bin/nvrtc_flow_callback \
    bin/nvrtc_type_name \
    bin/nvrtc_lto \
    bin/nvjitlink_public \
    bin/cache-nvrtc \
    bin/cache-nvjitlink \
    bin/nvvm_abi \
    bin/nvvm_vector \
    bin/driver_link \
    bin/driver_proc_address \
    bin/driver_library \
    bin/driver_module_introspection \
    bin/stream_metadata_identity_gpu \
    bin/stream_metadata_identity_gpu_ptds \
    bin/runtime_library \
    bin/driver_copy3d \
    bin/driver_copy3d_ptds \
    bin/driver_copy2d \
    bin/driver_copy2d_ptds \
    bin/driver_vmm \
    bin/pointer_attributes \
    bin/driver_unified_copy \
    bin/driver_unified_copy_ptds \
    bin/batch_copy \
    bin/batch_copy_ptds \
    bin/cuda_arrays \
    bin/cuda_arrays_ptds \
    bin/graph_upload \
    bin/graph_upload_ptds \
    bin/graph_replay_timing \
    bin/context_events \
    bin/context_events_ptds \
    bin/graph_symbols \
    bin/graph_symbols_ptds \
    bin/graph_symbol_lifetime \
    bin/sparse_arrays \
    bin/sparse_arrays_ptds \
    bin/mipmapped_arrays \
    bin/mipmapped_arrays_ptds \
    bin/runtime_graph_dependencies \
    bin/cuda_graph \
    bin/stream_capture_dependencies_cpu \
    bin/stream_capture_to_graph_cpu \
    bin/stream_capture_to_graph_rtx \
    bin/stream_capture_dependencies_resolver \
    bin/cuda_graph_clone \
    bin/cuda_graph_child \
    bin/cuda_graph_mutation \
    bin/cuda_graph_node_set_params \
    bin/cuda_graph_generic_nodes \
    bin/cuda_graph_exec_kernel_params \
    bin/cuda_graph_kernel_node_params_gpu \
    bin/cuda_graph_kernel_node_params_runtime_gpu \
    bin/cuda_graph_exec_event_setters \
    bin/cuda_graph_host_nodes_gpu \
    bin/cuda_graph_node_enabled \
    bin/cuda_profiler_control \
    bin/cuda_device_discovery_threads \
    bin/cuda_host_function \
    bin/cuda_multihost_graph \
    bin/generic_address_spaces \
    bin/graph_dot \
    bin/memory_pools \
    tests/memory_pools.c \
    bin/graph_memory \
    tests/graph_memory.c \
    bin/cudnn_batchnorm \
    bin/cudnn_norm \
    bin/cudnn_norm_backward \
    bin/cudnn_sdpa \
    bin/cudnn_matmul_overrides \
    bin/cudnn_fp8_decode \
    bin/cudnn_sdpa_fp8 \
    bin/cudnn_sdpa_fp8_composite \
    bin/cudnn_diagonal_band \
    bin/cudnn_pooling \
    bin/libcublasLt_nvk.dylib \
    bin/libcublasLt.dylib \
    bin/cublaslt_matmul \
    bin/cublaslt_gemm_i8_gpu \
    bin/cublaslt_algo_gpu \
    bin/cublaslt_transform_gpu \
    bin/cublaslt_fp8_scaled \
    bin/cublaslt_gemm_packed_i8_gpu \
    bin/cublas_gemm_batched_ex \
    bin/cublas_gemm_batched_wide_gpu \
    bin/cublas_gemm_grouped_gpu \
    bin/cublas_gemm_vector_gpu \
    bin/device_local_transfers \
    bin/cublas_vector_timing \
    bin/cublas_gemm_i8_gpu \
    bin/cublas_strsm_batched \
    bin/cublas_geqrf_batched_gpu \
    bin/cublas_gels_batched_gpu \
    bin/cublas_dgemm_double_gpu \
    bin/cublas_complex_gemm_gpu \
    bin/ggml_scale_driver \
    tests/llama-scale/scale.sm_86.cubin \
    tests/llama-scale/LICENSE.llama.cpp \
    tests/cublaslt_matmul.c \
    tests/cublaslt_gemm_i8_gpu.c \
    tests/cublaslt_algo_gpu.c \
    tests/cublaslt_transform_gpu.c \
    tests/cublaslt_fp8_scaled.cpp \
    tests/cublaslt_gemm_packed_i8_gpu.c \
    tests/cublas_gemm_batched_ex.c \
    tests/cublas_gemm_batched_wide_gpu.cpp \
    tests/cublas_gemm_grouped_gpu.c \
    tests/cublas_gemm_vector_gpu.c \
    tests/device_local_transfers.c \
    tests/cublas_vector_timing.c \
    tests/cublas_gemm_i8_gpu.c \
    tests/cublas_strsm_batched.c \
    tests/cublas_geqrf_batched_gpu.c \
    tests/cublas_geqrf_batched_official_abi.c \
    tests/build_cublas_geqrf_batched_host_fixtures.sh \
    tests/cublas_gels_batched_gpu.c \
    tests/cublas_gels_batched_official_abi.c \
    tests/build_cublas_gels_batched_host_fixtures.sh \
    tests/cublas_dgemm_double_gpu.c \
    tests/cublas_complex_gemm_gpu.c \
    cuda/kernels/cublas/gemm_double.sm_86.cubin \
    cuda/kernels/cublas/gemm_grouped_abi.h \
    cuda/kernels/cublas/gemm_grouped.cu \
    cuda/kernels/cublas/gemm_grouped.ptx \
    cuda/kernels/cublas/gemm_grouped.sm_86.cubin \
    cuda/kernels/cublas/build_gemm_grouped.sh \
    cuda/kernels/cublas/gemm_vector_abi.h \
    cuda/kernels/cublas/gemm_vector.cu \
    cuda/kernels/cublas/gemm_vector.ptx \
    cuda/kernels/cublas/gemm_vector.sm_86.cubin \
    cuda/kernels/cublas/build_gemm_vector.sh \
    cuda/kernels/cublas/gemm_batched_wide_abi.h \
    cuda/kernels/cublas/gemm_batched_wide.cu \
    cuda/kernels/cublas/gemm_batched_wide.ptx \
    cuda/kernels/cublas/gemm_batched_wide.sm_86.cubin \
    cuda/kernels/cublas/build_gemm_batched_wide.sh \
    cuda/kernels/cublas/gemm_i8.sm_86.cubin \
    cuda/kernels/cublas/gemm_complex.sm_86.cubin \
    bin/cublas_vectors \
    bin/cublas_reductions \
    bin/cublas_reductions_double \
    bin/cublas_complex_dot_gpu \
    bin/cublas_complex_gemv_gpu \
    bin/cublas_gemv_strided_batched_gpu \
    bin/cublas_trsm_typed_gpu \
    bin/cublas_lu_batched_gpu \
    tests/cublas_complex_gemv_gpu.c \
    tests/cublas_gemv_strided_batched_gpu.c \
    tests/cublas_trsm_typed_gpu.c \
    tests/cublas_trsm_typed_abi.c \
    tests/cublas_trsm_typed_oracle.c \
    tests/cublas_trsm_typed_oracle.h \
    tests/cublas_lu_batched_gpu.c \
    tests/cublas_lu_batched_official_abi.c \
    cuda/kernels/cublas/geqrf_batched_abi.h \
    cuda/kernels/cublas/geqrf_batched.cu \
    cuda/kernels/cublas/geqrf_batched.ptx \
    cuda/kernels/cublas/geqrf_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_geqrf_batched.sh \
    cuda/kernels/cublas/gels_batched_abi.h \
    cuda/kernels/cublas/gels_batched.cu \
    cuda/kernels/cublas/gels_batched.ptx \
    cuda/kernels/cublas/gels_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_gels_batched.sh \
    tests/cublas_complex_gemv_abi.c \
    cuda/kernels/cublas/gemv_complex.cu \
    cuda/kernels/cublas/gemv_complex_abi.h \
    cuda/kernels/cublas/gemv_complex.ptx \
    cuda/kernels/cublas/gemv_complex.sm_86.cubin \
    cuda/kernels/cublas/build_gemv_complex.sh \
    tests/cublas_complex_dot_gpu.c \
    tests/cublas_complex_dot_abi.c \
    cuda/kernels/cublas/reductions_complex_abi.h \
    cuda/kernels/cublas/reductions_complex.cu \
    cuda/kernels/cublas/reductions_complex.ptx \
    cuda/kernels/cublas/reductions_complex.sm_86.cubin \
    cuda/kernels/cublas/build_reductions_complex.sh \
    tests/cublas_vectors.c \
    tests/cublas_reductions.c \
    tests/cublas_reductions_double.c \
    cuda/kernels/cublas/vectors.cu \
    cuda/kernels/cublas/vectors_abi.h \
    cuda/kernels/cublas/vectors.ptx \
    cuda/kernels/cublas/vectors.sm_86.cubin \
    cuda/kernels/cublas/build_vectors.sh \
    bin/cublas_vectors_double \
    tests/cublas_vectors_double.c \
    cuda/kernels/cublas/vectors_double_abi.h \
    cuda/kernels/cublas/vectors_double.cu \
    cuda/kernels/cublas/vectors_double.ptx \
    cuda/kernels/cublas/vectors_double.sm_86.cubin \
    cuda/kernels/cublas/build_vectors_double.sh \
    cuda/kernels/cublas/reductions_abi.h \
    cuda/kernels/cublas/reductions_double_abi.h \
    cuda/kernels/cublas/reductions_double.cu \
    cuda/kernels/cublas/reductions_double.ptx \
    cuda/kernels/cublas/reductions_double.sm_86.cubin \
    cuda/kernels/cublas/build_reductions_double.sh \
    cuda/kernels/cublas/reductions.cu \
    cuda/kernels/cublas/reductions.ptx \
    cuda/kernels/cublas/reductions.sm_86.cubin \
    cuda/kernels/cublas/build_reductions.sh \
    include/cublasLt.h \
    bin/libcusparse_nvk.dylib \
    bin/cusparse_spmv \
    bin/cusparse_spmm \
    include/cusparse.h \
    include/library_types.h \
    tests/cusparse_spmv.c \
    tests/cusparse_spmm.c \
    tests/cusparse_test_util.h \
    bin/cusparse_coo \
    tests/cusparse_coo.c \
    cuda/kernels/cusparse/coo_abi.h \
    cuda/kernels/cusparse/spmv_coo.cu \
    cuda/kernels/cusparse/spmv_coo.ptx \
    cuda/kernels/cusparse/spmv_coo.sm_86.cubin \
    cuda/kernels/cusparse/spmm_coo.cu \
    cuda/kernels/cusparse/spmm_coo.ptx \
    cuda/kernels/cusparse/spmm_coo.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-coo.sh \
    bin/cusparse_spsv \
    bin/cusparse_legacy_gpu \
    bin/cusparse_csrgeam2_gpu \
    bin/cusparse_bsrmm_gpu \
    bin/cusparse_bsrsv2_gpu \
    bin/cusparse_bsrsv2_complex_gpu \
    bin/cusparse_bsrsm2_gpu \
    bin/cusparse_bsrsv2_oracle_test \
    bin/cusparse_legacy_sort_gpu \
    bin/cusparse_legacy_csr_sort_gpu \
    bin/cusparse_spsm_gpu \
    bin/cusparse_sddmm_gpu \
    tests/cusparse_legacy_gpu.c \
    tests/cusparse_csrgeam2_gpu.c \
    tests/cusparse_csrgeam2_official_abi.c \
    tests/cusparse_csrgeam2_oracle.c \
    tests/cusparse_csrgeam2_oracle.h \
    tests/cusparse_csrgeam2_oracle_test.c \
    tests/run_cusparse_csrgeam2_static_fixtures.sh \
    tests/cusparse_bsrmm_gpu.c \
    tests/cusparse_bsrmm_official_abi.c \
    tests/cusparse_bsrmm_oracle.c \
    tests/cusparse_bsrmm_oracle.h \
    tests/cusparse_bsrmm_oracle_test.c \
    tests/cusparse_bsrsv2_gpu.c \
    tests/cusparse_bsrsv2_complex_gpu.c \
    tests/cusparse_bsrsm2_gpu.c \
    tests/cusparse_bsrsm2_official_abi.c \
    tests/cusparse_bsrsm2_oracle.py \
    tests/cusparse_bsrsv2_complex_oracle.py \
    tests/cusparse_bsrsv2_official_abi.c \
    tests/cusparse_bsrsv2_oracle.c \
    tests/cusparse_bsrsv2_oracle.h \
    tests/cusparse_bsrsv2_oracle_test.c \
    tests/run_cusparse_bsrsv2_static_fixtures.sh \
    tests/cusparse_legacy_sort_gpu.c \
    tests/cusparse_legacy_csr_sort_gpu.c \
    tests/cusparse_legacy_csr_sort_official_abi.c \
    tests/cusparse_legacy_csr_sort_cpu.c \
    tests/cusparse_spsm_gpu.c \
    tests/cusparse_spsm_official_abi.c \
    tests/cusparse_spsm_oracle.c \
    tests/cusparse_spsm_oracle.h \
    tests/cusparse_spsm_oracle_test.c \
    cuda/cusparse_spsm.c \
    cuda/cusparse_bsrmm.c \
    cuda/cusparse_bsrsv2.c \
    cuda/cusparse_bsrsm2.c \
    cuda/kernels/cusparse/legacy_sort.sm_86.cubin \
    cuda/kernels/cusparse/legacy.sm_86.cubin \
    cuda/kernels/cusparse/bsrmm_expand.cu \
    cuda/kernels/cusparse/bsr_product_abi.h \
    cuda/kernels/cusparse/bsrmm_expand.sm_86.ptx \
    cuda/kernels/cusparse/bsrmm_expand.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrmm.sh \
    cuda/kernels/cusparse/bsrsv2.cu \
    cuda/kernels/cusparse/bsrsv2_abi.h \
    cuda/kernels/cusparse/bsrsv2.ptx \
    cuda/kernels/cusparse/bsrsv2.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsv2.sh \
    cuda/kernels/cusparse/bsrsv2_complex.cu \
    cuda/kernels/cusparse/bsrsv2_complex_abi.h \
    cuda/kernels/cusparse/bsrsv2_complex.ptx \
    cuda/kernels/cusparse/bsrsv2_complex.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsv2-complex.sh \
    cuda/kernels/cusparse/bsrsm2.cu \
    cuda/kernels/cusparse/bsrsm2_abi.h \
    cuda/kernels/cusparse/bsrsm2.ptx \
    cuda/kernels/cusparse/bsrsm2.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-bsrsm2.sh \
    tests/cusparse_sddmm_gpu.c \
    cuda/kernels/cusparse/sddmm.sm_86.cubin \
    tests/cusparse_spsv.c \
    cuda/kernels/cusparse/spsv_abi.h \
    cuda/kernels/cusparse/spsv.cu \
    cuda/kernels/cusparse/spsv.ptx \
    cuda/kernels/cusparse/spsv.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-spsv.sh \
    bin/cusparse_spgemm \
    tests/cusparse_spgemm.c \
    cuda/kernels/cusparse/spgemm_abi.h \
    cuda/kernels/cusparse/spgemm.cu \
    cuda/kernels/cusparse/spgemm.ptx \
    cuda/kernels/cusparse/spgemm.sm_86.cubin \
    cuda/kernels/cusparse/rebuild-spgemm.sh \
    cuda/cusparse_api.c \
    cuda/kernels/cusparse/spmv.cu \
    cuda/kernels/cusparse/spmv_abi.h \
    cuda/kernels/cusparse/spmv.ptx \
    cuda/kernels/cusparse/spmv.sm_86.cubin \
    cuda/kernels/cusparse/spmm.cu \
    cuda/kernels/cusparse/spmm_abi.h \
    cuda/kernels/cusparse/spmm.ptx \
    cuda/kernels/cusparse/spmm.sm_86.cubin \
    cuda/kernels/cusparse/sparse_device.cuh \
    cuda/kernels/cusparse/README.md \
    cuda/kernels/cusparse/rebuild-spmv.sh \
    bin/libcurand_nvk.dylib \
    bin/libcurand.dylib \
    bin/curand_philox \
    include/curand.h \
    tests/curand_philox.c \
    cuda/curand_api.c \
    cuda/kernels/curand/curand_philox.cu \
    cuda/kernels/curand/curand_philox.ptx \
    cuda/kernels/curand/curand_philox.sm_86.cubin \
    cuda/kernels/curand/curand_philox_abi.h \
    cuda/kernels/curand/rebuild.sh \
    bin/pitched_copy3d \
    bin/pitched_copy3d_ptds \
    tests/pitched_copy3d.c \
    bin/pitched_memset \
    bin/pitched_memset_ptds \
    bin/driver_memset_16_32 \
    bin/driver_memset_16_32_ptds \
    bin/cuda_graph_memset_nodes \
    bin/cuda_graph_memcpy_nodes \
    tests/pitched_memset.c \
    bin/libcusolver_nvk.dylib \
    bin/libcusolver.dylib \
    bin/cusolver_cholesky \
    bin/cusolver_cholesky_batched_gpu \
    bin/cusolver_complex_cholesky_gpu \
    bin/cusolver_potri \
    bin/cusolver_lu \
    bin/cusolver_complex_lu_gpu \
    bin/cusolver_qr \
    bin/cusolver_xgeqrf_generic_gpu \
    bin/cusolver_complex_geqrf_gpu \
    bin/cusolver_complex_ungqr_gpu \
    bin/cusolver_complex_unmqr_gpu \
    bin/cusolver_complex_gesvd_gpu \
    bin/cusolver_gesvda_gpu \
    bin/cusolver_sytrs_gpu \
    bin/cusolver_gesvdj_gpu \
    bin/cusolver_gesvda_oracle_test \
    bin/cusolver_orgqr \
    bin/cusolver_ormqr \
    bin/cusolver_gesvd_gpu \
    include/cusolver_common.h \
    include/cusolverDn.h \
    tests/cusolver_cholesky.c \
    tests/cusolver_cholesky_batched_gpu.c \
    tests/cusolver_complex_cholesky_gpu.c \
    tests/cusolver_complex_cholesky_official_abi.c \
    tests/cusolver_complex_cholesky_oracle.c \
    tests/cusolver_complex_cholesky_oracle.h \
    tests/cusolver_complex_cholesky_oracle_test.c \
    tests/run_cusolver_complex_cholesky_static_fixtures.sh \
    tests/cusolver_potri.c \
    tests/cusolver_lu.c \
    tests/cusolver_complex_lu_gpu.c \
    tests/cusolver_complex_lu_official_abi.c \
    tests/cusolver_complex_lu_oracle.c \
    tests/cusolver_complex_lu_oracle.h \
    tests/cusolver_complex_lu_oracle_test.c \
    tests/cusolver_qr.c \
    tests/cusolver_xgeqrf_generic_gpu.c \
    tests/cusolver_xgeqrf_generic_official_abi.c \
    tests/cusolver_xgeqrf_generic_oracle.c \
    tests/cusolver_xgeqrf_generic_oracle.h \
    tests/cusolver_xgeqrf_generic_oracle_test.c \
    tests/cusolver_complex_geqrf_gpu.c \
    tests/cusolver_complex_ungqr_gpu.c \
    tests/cusolver_complex_ungqr_official_abi.c \
    tests/cusolver_complex_ungqr_oracle.c \
    tests/cusolver_complex_ungqr_oracle.h \
    tests/cusolver_complex_ungqr_oracle_test.c \
    tests/run_cusolver_complex_ungqr_static_fixtures.sh \
    tests/cusolver_complex_unmqr_gpu.c \
    tests/cusolver_complex_unmqr_official_abi.c \
    tests/cusolver_complex_unmqr_oracle.c \
    tests/cusolver_complex_unmqr_oracle.h \
    tests/cusolver_complex_unmqr_oracle_test.c \
    tests/cusolver_complex_gesvd_gpu.c \
    tests/cusolver_complex_gesvd_official_abi.c \
    tests/cusolver_complex_gesvd_oracle.py \
    tests/run_cusolver_complex_gesvd_static_fixtures.sh \
    tests/run_cusolver_complex_geqrf_static_fixtures.sh \
    tests/cusolver_complex_geqrf_official_abi.c \
    tests/cusolver_complex_geqrf_oracle.c \
    tests/cusolver_complex_geqrf_oracle.h \
    tests/cusolver_complex_geqrf_oracle_test.c \
    tests/cusolver_gesvda_gpu.c \
    tests/cusolver_sytrs_gpu.c \
    tests/cusolver_gesvdj_gpu.c \
    tests/cusolver_gesvdj_official_abi.c \
    tests/cusolver_gesvdj_oracle_test.py \
    tests/run_cusolver_gesvdj_static_fixtures.sh \
    tests/cusolver_sytrf_cpu_test.c \
    tests/cusolver_sytrf_kernel_oracle.cpp \
    tests/cusolver_sytrf_abi_fixture.c \
    tests/cusolver_gesvda_official_abi.c \
    tests/cusolver_gesvda_oracle.c \
    tests/cusolver_gesvda_oracle.h \
    tests/cusolver_gesvda_oracle_test.c \
    tests/run_cusolver_gesvda_static_fixtures.sh \
    tests/cusolver_orgqr.c \
    tests/cusolver_ormqr.c \
    tests/cusolver_gesvd_gpu.c \
    tests/cusolver_gesvd_official_abi.c \
    tests/cusolver_gesvd_oracle.py \
    tests/run_cusolver_gesvd_static_fixtures.sh \
    cuda/cusolver_api.c \
    cuda/cusolver_gesvdj_impl.inc \
    cuda/kernels/cusolver/cholesky.cu \
    cuda/kernels/cusolver/cholesky_abi.h \
    cuda/kernels/cusolver/cholesky.ptx \
    cuda/kernels/cusolver/cholesky.sm_86.cubin \
    cuda/kernels/cusolver/README.md \
    cuda/kernels/cusolver/rebuild-cholesky.sh \
    cuda/kernels/cusolver/complex_cholesky.cu \
    cuda/kernels/cusolver/complex_cholesky.ptx \
    cuda/kernels/cusolver/complex_cholesky.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-cholesky.sh \
    cuda/kernels/cusolver/potri_abi.h \
    cuda/kernels/cusolver/potri.cu \
    cuda/kernels/cusolver/potri.ptx \
    cuda/kernels/cusolver/potri.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-potri.sh \
    cuda/kernels/cusolver/lu.cu \
    cuda/kernels/cusolver/lu_abi.h \
    cuda/kernels/cusolver/lu.ptx \
    cuda/kernels/cusolver/lu.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-lu.sh \
    cuda/kernels/cusolver/geqrf_abi.h \
    cuda/kernels/cusolver/geqrf.cu \
    cuda/kernels/cusolver/geqrf.ptx \
    cuda/kernels/cusolver/geqrf.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-geqrf.sh \
    cuda/kernels/cusolver/complex_geqrf.cu \
    cuda/kernels/cusolver/complex_geqrf.ptx \
    cuda/kernels/cusolver/complex_geqrf.sm_86.cubin \
    cuda/kernels/cusolver/complex_ungqr.cu \
    cuda/kernels/cusolver/complex_ungqr.ptx \
    cuda/kernels/cusolver/complex_ungqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-ungqr.sh \
    cuda/kernels/cusolver/complex_unmqr_abi.h \
    cuda/kernels/cusolver/complex_unmqr.cu \
    cuda/kernels/cusolver/complex_unmqr.ptx \
    cuda/kernels/cusolver/complex_unmqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-unmqr.sh \
    cuda/kernels/cusolver/eigen_abi.h \
    cuda/kernels/cusolver/eigen.cu \
    cuda/kernels/cusolver/eigen.ptx \
    cuda/kernels/cusolver/eigen.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-eigen.sh \
    cuda/kernels/cusolver/complex_gesvd_abi.h \
    cuda/kernels/cusolver/complex_gesvd.cu \
    cuda/kernels/cusolver/complex_gesvd.ptx \
    cuda/kernels/cusolver/complex_gesvd.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-complex-gesvd.sh \
    cuda/kernels/cusolver/gesvda_abi.h \
    cuda/kernels/cusolver/gesvda.cu \
    cuda/kernels/cusolver/gesvda.ptx \
    cuda/kernels/cusolver/gesvda.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-gesvda.sh \
    cuda/kernels/cusolver/sytrf_abi.h \
    cuda/kernels/cusolver/sytrf.cu \
    cuda/kernels/cusolver/sytrf.ptx \
    cuda/kernels/cusolver/sytrf.sm_86.cubin \
    cuda/kernels/cusolver/sytrs_abi.h \
    cuda/kernels/cusolver/sytrs.cu \
    cuda/kernels/cusolver/sytrs.ptx \
    cuda/kernels/cusolver/sytrs.sm_86.cubin \
    cuda/kernels/cusolver/sytrf_host.c \
    cuda/kernels/cusolver/sytrf_host.h \
    cuda/kernels/cusolver/rebuild-sytrf.sh \
    cuda/kernels/cusolver/rebuild-sytrs.sh \
    cuda/kernels/cusolver/gesvdj.cu \
    cuda/kernels/cusolver/gesvdj_abi.h \
    cuda/kernels/cusolver/gesvdj.ptx \
    cuda/kernels/cusolver/gesvdj.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-gesvdj.sh \
    cuda/kernels/cusolver/rebuild-complex-geqrf.sh \
    cuda/kernels/cusolver/orgqr_abi.h \
    cuda/kernels/cusolver/orgqr.cu \
    cuda/kernels/cusolver/orgqr.ptx \
    cuda/kernels/cusolver/orgqr.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-orgqr.sh \
    cuda/kernels/cusolver/ormqr_abi.h \
    cuda/kernels/cusolver/ormqr.cu \
    cuda/kernels/cusolver/ormqr.ptx \
    cuda/kernels/cusolver/ormqr.sm_86.cubin \
    cuda/kernels/cusolver/gesvd_abi.h \
    cuda/kernels/cusolver/gesvd.cu \
    cuda/kernels/cusolver/gesvd.ptx \
    cuda/kernels/cusolver/gesvd.sm_86.cubin \
    cuda/kernels/cusolver/rebuild-ormqr.sh \
    include/cublas_v2.h \
    cuda/kernels/cublaslt/README.md \
    cuda/kernels/cublaslt/gemm.cu \
    cuda/kernels/cublaslt/gemm_abi.h \
    cuda/kernels/cublaslt/gemm.ptx \
    cuda/kernels/cublaslt/gemm.sm_86.cubin \
    cuda/kernels/cublaslt/gemm_batched_ptrarray_abi.h \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.cu \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.ptx \
    cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_86.cubin \
    cuda/kernels/cublaslt/gemm_batched_ptrarray_abi.h \
    cuda/kernels/cublaslt/gemm_device_helpers.h \
    cuda/kernels/cublaslt/gemm_fp8.cu \
    cuda/kernels/cublaslt/gemm_fp8_abi.h \
    cuda/kernels/cublaslt/gemm_fp8.ptx \
    cuda/kernels/cublaslt/gemm_fp8.sm_86.cubin \
    cuda/kernels/cublaslt/rebuild-fp8.sh \
    cuda/kernels/cublaslt/gemm_type_codes.h \
    cuda/kernels/cublaslt/build_ptrarray_ptx.sh \
    cuda/kernels/cublaslt/build_ptrarray_cubin.sh \
    cuda/kernels/cublaslt/rebuild_ptrarray.sh \
    cuda/kernels/cublaslt/verify_cubin.py \
    cuda/kernels/cublas/README.md \
    cuda/kernels/cublas/strsm_batched_abi.h \
    cuda/kernels/cublas/strsm_batched.cu \
    cuda/kernels/cublas/strsm_batched.ptx \
    cuda/kernels/cublas/strsm_batched.sm_86.cubin \
    cuda/kernels/cublas/trsm_typed.cu \
    cuda/kernels/cublas/trsm_typed_abi.h \
    cuda/kernels/cublas/trsm_typed.ptx \
    cuda/kernels/cublas/trsm_typed.sm_86.cubin \
    cuda/kernels/cublas/build_trsm_typed.sh \
    cuda/kernels/cublas/lu_batched.cu \
    cuda/kernels/cublas/lu_batched_abi.h \
    cuda/kernels/cublas/lu_batched.ptx \
    cuda/kernels/cublas/lu_batched.sm_86.cubin \
    cuda/kernels/cublas/rebuild_lu_batched.sh \
    cuda/kernels/cublas/build_strsm_ptx.sh \
    cuda/kernels/cublas/build_strsm_cubin.sh \
    cuda/kernels/cublas/rebuild_strsm.sh \
    bin/cudnn_backward \
    bin/cudnn_graph \
    bin/cudnn_softmax \
    bin/cudnn_activation \
    bin/cudnn_metadata \
    bin/cudnn_rnn_descriptor \
    bin/cudnn_rnn_lstm_f32_cuda \
    bin/cudnn_rnn_lstm_training_f32_cuda \
    bin/cudnn_reorder_filter_gpu \
    bin/cudnn_graph_cuda \
    bin/cudnn_rope \
    bin/cudnn_rope_dynamic \
    bin/cudnn_spatial_transformer_gpu \
    bin/cudnn_runtime_error \
    bin/cudnn_gnn_agg_simple_cuda \
    bin/cudnn_gnn_mha_gat_cuda \
    bin/cudnn_gnn_mha_gat_backward_cuda \
    bin/cudnn_gnn_mha_gat_v2_cuda \
    bin/cudnn_gnn_mha_gat_v2_backward_cuda \
    bin/cudnn_attn_f32_gpu_regression \
    bin/cudnn_mha_training_f32_gpu_regression \
    bin/cudnn_mha_training_projected_f32_gpu_regression \
    bin/cudnn_b2b_causal_conv1d_gpu \
    bin/cudnn_fft_causal_conv1d_gpu \
    bin/cudnn_fft_causal_conv1d_backward_gpu \
    bin/cudnn_longfft_causal_conv1d_size_query \
    bin/cudnn_longfft_causal_conv1d_gpu \
    bin/cudnn_legacy_fusedops_bn_finalize_gpu \
    bin/cudnn_rnn_tanh_f32_cuda \
    bin/cudnn_rnn_tanh_training_f32_cuda \
    bin/cudnn_rnn_dynamic_f32_cuda \
    bin/cudnn_gnn_agg_maxmin_cuda \
    bin/cudnn_ctc_gpu_regression \
    bin/cudnn_causal_conv1d_gpu_regression \
    bin/cudnn_causal_conv1d_nwh_gpu_regression \
    bin/cudnn_seq_data \
    bin/cudnn_error_callback \
    bin/cudnn_transform_tensor \
    bin/cudnn_transform_tensor_ex \
    bin/cudnn_transform_tensor_rank5_gpu \
    bin/cudnn_derive_filter_regression \
    bin/cudnn_folded_conv_backward_data_probe \
    bin/cudnn_conv2d_backward_fft_gpu \
    bin/cudnn_im2col \
    bin/cudnn_normalization \
    bin/cudnn_lrn_reference \
    bin/cudnn_divnorm_cpu_oracle \
    bin/cudnn_divnorm_gpu \
    bin/cudnn_reduce \
    bin/cudnn_reduce_half_float \
    bin/cudnn_dropout \
    bin/cudnn_batchnorm_ex \
    bin/cudnn_batchnorm_training_mixed_gpu \
    bin/cudnn_batchnorm_rank5_gpu \
    bin/cudnn_batchnorm_inference_rank5_gpu \
    bin/cudnn_activation_rank5_gpu \
    bin/cudnn_batchnorm_inference_mixed_gpu \
    bin/cudnn_convolution_bias_activation \
    include/cudnn_graph.h \
    include/cudnn_backend.h \
    include/nvvm.h \
    include/nvrtc.h \
    include/nvJitLink.h \
    bin/numba-cuda-python \
    bin/qwen3-infer \
    bin/qwen3-8b \
    tests/ggml-graph/qwen3_gguf.cpp \
    tests/ggml-graph/build-qwen3-gguf.sh \
    tests/ggml-graph/QWEN3-8B.md \
    cuda/kernels/inference/build_qwen3_norm.sh \
    cuda/kernels/inference/qwen3_norm.cu \
    cuda/kernels/inference/qwen3_norm.ptx \
    cuda/kernels/inference/qwen3_norm.sm_86.cubin \
    tests/numba_jit.py \
    tests/numba_nvrtc.py \
    tests/nvrtc_lto.c \
    tests/nvjitlink_public.c \
    tests/verify_jit_lto_sample.py \
    tests/nvvm_compile.c \
    tests/nvvm_vector.c \
    tests/driver_link.c \
    cuda/driver_entrypoints.c \
    cuda/driver_copy3d.c \
    tests/driver_proc_address.c \
    tests/driver_library.c \
    tests/driver_module_introspection.c \
    tests/driver_memset_16_32.c \
    tests/cuda_graph_memset_nodes.c \
    tests/cuda_graph_memcpy_nodes.c \
    tests/runtime_library.c \
    tests/driver_copy3d.c \
    tests/driver_copy2d.c \
    tests/device_globals/README.md \
    tests/device_globals/README.zh-CN.md \
    tests/device_globals/device_globals_probe.ptx \
    tests/device_globals/driver_device_globals.c \
    tests/device_globals/runtime_device_globals.cu \
    tests/device_globals/graph_symbol_lifetime.c \
    tests/device_globals/build_probe.sh \
    tests/device_globals/build_driver_probe.sh \
    tests/driver_vmm.c \
    tests/pointer_attributes.c \
    tests/driver_unified_copy.c \
    tests/batch_copy.c \
    tests/cuda_arrays.c \
    tests/graph_upload.c \
    tests/graph_replay_timing.c \
    tests/context_events.c \
    tests/sparse_arrays.c \
    tests/mipmapped_arrays.c \
    tests/runtime_graph_dependencies.c \
    tests/cuda_graph.c \
    tests/stream_capture_dependencies_cpu.c \
    tests/stream_capture_to_graph_cpu.c \
    tests/stream_capture_to_graph_rtx.c \
    tests/stream_capture_dependencies_resolver.c \
    tests/stream_capture_dependencies_subset_abi.c \
    tests/stream_capture_dependencies_official_abi.c \
    tests/cuda_graph_clone.c \
    tests/cuda_graph_mutation.c \
    tests/cuda_graph_node_set_params.c \
    tests/cuda_graph_generic_nodes.c \
    tests/cuda_graph_exec_kernel_params.c \
    tests/cuda_graph_kernel_node_params_gpu.c \
    tests/cuda_graph_kernel_node_params_runtime_gpu.cpp \
    tests/cuda_graph_kernel_node_params_runtime_host.c \
    tests/cuda_graph_runtime_kernel_node_params_official_abi.c \
    tests/cuda_graph_exec_event_setters.c \
    tests/cuda_graph_host_nodes_gpu.c \
    tests/cuda_graph_node_enabled.c \
    tests/cuda_graph_exec_kernel_params_abi.c \
    tests/cuda_graph_exec_event_setters_abi.c \
    tests/cuda_graph_node_params_abi.c \
    tests/graph_dot.c \
    cuda/cuda_graph.c \
    cuda/cuda_graph_internal.h \
    cuda/cuda_launch_params_internal.h \
    cuda/stream_capture_dependencies_internal.h \
    include/cuda_profiler_api.h \
    include/cupti.h \
    include/cupti_activity.h \
    include/cupti_result.h \
    include/cupti_version.h \
    tests/cuda_kernel_trace_gpu.c \
    tests/cupti_runtime_driver_join_gpu.c \
    tests/cupti_activity_abi.c \
    cuda/cupti_activity_bridge.h \
    cuda/kernel_trace_record.h \
    cuda/cuda_user_object.c \
    cuda/cuda_user_object.h \
    cuda/runtime_user_object.c \
    cuda/context_local_storage.c \
    cuda/context_local_storage.h \
    cuda/driver_state_lock.c \
    cuda/driver_state_lock.h \
    cuda/context_thread_state.c \
    cuda/context_thread_state.h \
    cuda/stream_metadata_ids.h \
    cuda/init_coordinator.h \
    tests/cuda_user_object_host.c \
    tests/cuda_graph_user_object_host.c \
    tests/cuda_graph_packed_extra_official_abi.c \
    tests/cuda_graph_kernel_node_params_official_abi.c \
    tests/cuda_graph_add_kernel_runtime_host.c \
    tests/cuda_user_object_abi.c \
    tests/cuda_user_object_runtime_abi.c \
    tests/cuda_user_object_runtime_local_abi.cpp \
    tests/context_local_storage_cpu.c \
    tests/cuda_profiler_control.c \
    tests/cuda_device_discovery_threads.c \
    tests/cuda_host_function.c \
    tests/cuda_multihost_graph.c \
    tests/generic_address_spaces.c \
    tests/ptx_address_windows.c \
    cuda/kernels/generic_address_spaces.ptx \
    cuda/kernels/generic_address_spaces.sm_86.cubin \
    tests/init_coordinator_host.c \
    tests/run_init_coordinator_host.sh \
    tests/context_thread_state_host.c \
    tests/runtime_context_destroyed_error_host.c \
    tests/run_context_thread_state_host.sh \
    tests/stream_metadata_ids_cpu.c \
    tests/stream_metadata_local_driver_abi.c \
    tests/stream_metadata_local_runtime_abi.c \
    tests/stream_metadata_cuda129_typedefs.c \
    tests/run_stream_metadata_cpu.sh \
    tests/stream_metadata_identity_gpu.c \
    cuda/nvrtc_api.c \
    cuda/nvrtc_transport.c \
    cuda/nvrtc_compile_internal.h \
    cuda/nvrtc_wire.h \
    cuda/kernels/nvrtc_compile.c \
    cuda/kernels/nvrtc_vendor.c \
    cuda/kernels/nvrtc_vendor.h \
    cuda/nvjitlink_api.c \
    cuda/nvjitlink_transport.c \
    cuda/nvjitlink_internal.h \
    cuda/nvjitlink_wire.h \
    cuda/kernels/nvjitlink_worker.c \
    cuda/kernels/nvvm_locale.c \
    cuda/kernels/nvvm_locale.h \
    tests/nvrtc_compile_run.c \
    tests/nvrtc_extended_abi.c \
    tests/nvrtc_pch_artifact.c \
    tests/nvrtc_flow_callback.c \
    tests/nvrtc_type_name.cpp \
    tests/cudnn_graph.c \
    tests/cudnn_norm.c \
    tests/cudnn_norm_backward.c \
    tests/cudnn_sdpa.cpp \
    tests/cudnn_matmul_overrides.cpp \
    tests/cudnn_fp8_decode.cpp \
    tests/cudnn_sdpa_fp8.cpp \
    tests/cudnn_sdpa_fp8_composite.cpp \
    tests/cudnn_diagonal_band.cpp \
    tests/cudnn_softmax.c \
    tests/cudnn_activation.c \
    tests/cudnn_metadata.c \
    tests/cudnn_rnn_descriptor.c \
    cuda/cudnn_api_lock.h \
    tests/cudnn_rnn_lstm_f32_cuda.c \
    tests/cudnn_rnn_lstm_training_f32_cuda.c \
    tests/cudnn_reorder_filter_gpu.c \
    cuda/kernels/cudnn/rnn_lstm_f32.sm_86.cubin \
    cuda/kernels/cudnn/rnn_lstm_backward_f32.sm_86.cubin \
    tests/cudnn_graph_cuda.c \
    tests/cudnn_rope.c \
    tests/cudnn_rope_dynamic.cpp \
    tests/cudnn_rope_test.h \
    tests/cudnn_spatial_transformer_gpu.c \
    tests/cudnn_runtime_error.c \
    tests/cudnn_gnn_agg_simple_cuda.c \
    tests/cudnn_gnn_mha_gat_cuda.c \
    tests/cudnn_gnn_mha_gat_backward_cuda.c \
    tests/cudnn_gnn_mha_gat_backward_local_abi.c \
    tests/cudnn_gnn_mha_gat_backward_official_abi.c \
    tests/cudnn_gnn_mha_gat_backward_oracle.c \
    tests/cudnn_gnn_mha_gat_backward_oracle.h \
    tests/cudnn_gnn_mha_gat_backward_oracle_test.c \
    include/cudnn_gnn_mha_gat_backward.h \
    cuda/cudnn_gnn_mha_gat_backward.c \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32_abi.h \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_gnn_mha_gat_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_backward_f32_cubin.sh \
    tests/cudnn_gnn_mha_gat_v2_cuda.c \
    tests/cudnn_gnn_mha_gat_v2_local_abi.c \
    tests/cudnn_gnn_mha_gat_v2_official_abi.c \
    tests/cudnn_gnn_mha_gat_v2_oracle.c \
    tests/cudnn_gnn_mha_gat_v2_oracle.h \
    tests/cudnn_gnn_mha_gat_v2_oracle_test.c \
    include/cudnn_gnn_mha_gat_v2.h \
    cuda/cudnn_gnn_mha_gat_v2.c \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_v2_f32_abi.h \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_f32_cubin.sh \
    tests/cudnn_gnn_mha_gat_v2_backward_cuda.c \
    tests/cudnn_gnn_mha_gat_v2_backward_local_abi.c \
    tests/cudnn_gnn_mha_gat_v2_backward_official_abi.c \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle.c \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle.h \
    tests/cudnn_gnn_mha_gat_v2_backward_oracle_test.c \
    include/cudnn_gnn_mha_gat_v2_backward.h \
    cuda/cudnn_gnn_mha_gat_v2_backward.c \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.cu \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.ptx \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_v2_backward_f32_abi.h \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_gnn_mha_gat_v2_backward_f32_cubin.sh \
    include/cudnn_attn.h \
    cuda/cudnn_attn.c \
    tests/cudnn_attn_f32_gpu_regression.c \
    tests/cudnn_attn_f32_oracle.c \
    tests/cudnn_attn_f32_oracle.h \
    tests/cudnn_attn_f32_oracle_test.c \
    tests/cudnn_attn_official_abi.c \
    tests/run_cudnn_attn_f32_gpu_regression.sh \
    cuda/cudnn_attn_training.c \
    cuda/cudnn_attn_training_internal.h \
    cuda/kernels/cudnn/mha_training_f32.cu \
    cuda/kernels/cudnn/mha_training_f32.ptx \
    cuda/kernels/cudnn/mha_training_f32.sm_86.cubin \
    cuda/kernels/cudnn/mha_training_f32_abi.h \
    cuda/kernels/cudnn/build_mha_training_f32_ptx.sh \
    cuda/kernels/cudnn/build_mha_training_f32_cubin.sh \
    tests/cudnn_mha_training_f32_gpu_regression.c \
    tests/cudnn_mha_training_f32_oracle.c \
    tests/cudnn_mha_training_f32_oracle.h \
    tests/cudnn_mha_training_f32_oracle_test.c \
    tests/run_cudnn_mha_training_f32_gpu_regression.sh \
    tests/cudnn_b2b_causal_conv1d_gpu.c \
    tests/cudnn_fft_causal_conv1d_gpu.c \
    tests/cudnn_fft_causal_conv1d_official_abi.c \
    tests/cudnn_fft_causal_conv1d_cpu_oracle.c \
    tests/run_cudnn_fft_causal_conv1d_gpu.sh \
    tests/cudnn_fft_causal_conv1d_backward_gpu.c \
    tests/cudnn_longfft_causal_conv1d_size_query.c \
    tests/cudnn_longfft_causal_conv1d_gpu.c \
    tests/cudnn_longfft_causal_conv1d_official_abi.c \
    tests/cudnn_long_fft_causal_conv1d_cpu_oracle.c \
    tests/compile_cudnn_longfft_causal_conv1d_official_abi.sh \
    tests/run_cudnn_long_fft_causal_conv1d_cpu_oracle.sh \
    tests/cudnn_fft_causal_conv1d_backward_official_abi.c \
    tests/cudnn_fft_causal_conv1d_backward_cpu_oracle.c \
    tests/cudnn_legacy_fusedops_bn_finalize_gpu.c \
    tests/cudnn_legacy_fusedops_official_abi.c \
    tests/cudnn_legacy_fusedops_bn_finalize_oracle.c \
    tests/run_cudnn_fft_causal_conv1d_backward_gpu.sh \
    tests/run_cudnn_fft_causal_conv1d_backward_cpu_oracle.sh \
    tests/compile_cudnn_legacy_fusedops_official_abi.sh \
    tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh \
    tests/run_cudnn_legacy_fusedops_bn_finalize_oracle.sh \
    tests/run_cudnn_legacy_fusedops_static_fixtures.sh \
    tests/cudnn_b2b_causal_conv1d_official_abi.c \
    tests/cudnn_b2b_causal_conv1d_cpu_oracle.c \
    tests/run_cudnn_b2b_causal_conv1d_gpu.sh \
    tests/cudnn_rnn_tanh_f32_cuda.c \
    tests/cudnn_rnn_tanh_f32_official_abi.c \
    tests/cudnn_rnn_tanh_f32_oracle.c \
    tests/cudnn_rnn_tanh_f32_oracle.h \
    tests/cudnn_rnn_tanh_f32_oracle_test.c \
    tests/cudnn_rnn_tanh_f32_test_data.h \
    tests/cudnn_rnn_tanh_training_f32_cuda.c \
    tests/cudnn_rnn_dynamic_f32_cuda.c \
    tests/cudnn_rnn_dynamic_f32_official_abi.c \
    cuda/cudnn_b2b_causal_conv1d_fwd.c \
    cuda/cudnn_fft_causal_conv1d_fwd.c \
    cuda/cudnn_fft_causal_conv1d_bwd.c \
    cuda/cudnn_longfft_causal_conv1d.c \
    cuda/cudnn_rnn_tanh_training_internal.h \
    cuda/cudnn_legacy_fusedops.c \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/b2b_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/fft_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/fft_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_fft_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_fft_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_fft_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.cu \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32_abi.h \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.ptx \
    cuda/kernels/cudnn/fft_causal_conv1d_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.cu \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32_abi.h \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.ptx \
    cuda/kernels/cudnn/longfft_causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_longfft_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_longfft_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/bn_finalize_f32.cu \
    cuda/kernels/cudnn/bn_finalize_f32_abi.h \
    cuda/kernels/cudnn/bn_finalize_f32.ptx \
    cuda/kernels/cudnn/bn_finalize_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_ptx.sh \
    cuda/kernels/cudnn/build_fft_causal_conv1d_backward_f32_cubin.sh \
    cuda/kernels/cudnn/build_bn_finalize_f32_ptx.sh \
    cuda/kernels/cudnn/build_bn_finalize_f32_cubin.sh \
    cuda/kernels/cudnn/verify_fft_causal_conv1d_backward_f32_cubin.py \
    cuda/kernels/cudnn/verify_bn_finalize_f32.sh \
    cuda/kernels/cudnn/build_b2b_causal_conv1d_f32_ptx.sh \
    cuda/kernels/cudnn/build_b2b_causal_conv1d_f32_cubin.sh \
    cuda/kernels/cudnn/verify_b2b_causal_conv1d_f32_cubin.py \
    cuda/kernels/cudnn/rnn_tanh_f32.cu \
    cuda/kernels/cudnn/rnn_tanh_f32_abi.h \
    cuda/kernels/cudnn/rnn_tanh_f32.ptx \
    cuda/kernels/cudnn/rnn_tanh_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_rnn_tanh_f32_ptx.sh \
    cuda/kernels/cudnn/build_rnn_tanh_f32_cubin.sh \
    cuda/kernels/cudnn/rnn_tanh_training_f32_abi.h \
    cuda/kernels/cudnn/rnn_dynamic_tanh_f32_abi.h \
    cuda/kernels/cudnn/verify_rnn_tanh_f32_cubin.py \
    cuda/kernels/cudnn/multihead_attn_f32.cu \
    cuda/kernels/cudnn/multihead_attn_f32_abi.h \
    cuda/kernels/cudnn/multihead_attn_f32.ptx \
    cuda/kernels/cudnn/multihead_attn_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_multihead_attn_f32_ptx.sh \
    cuda/kernels/cudnn/build_multihead_attn_f32_cubin.sh \
    tests/cudnn_gnn_agg_maxmin_cuda.c \
    include/cudnn_gnn_ops.h \
    cuda/kernels/cudnn/gnn_agg_simple_f32.sm_86.cubin \
    cuda/kernels/cudnn/gnn_mha_gat_f32.sm_86.cubin \
    tests/cudnn_ctc_gpu_regression.c \
    tests/cudnn_causal_conv1d_gpu_regression.c \
    tests/cudnn_causal_conv1d_nwh_gpu_regression.c \
    cuda/kernels/cudnn/causal_conv1d_nwh_f32.sm_86.cubin \
    include/cudnn_subquadratic_ops.h \
    include/cudnn_fft_causal_conv1d.h \
    include/cudnn_fft_causal_conv1d_backward.h \
    include/cudnn_longfft_causal_conv1d.h \
    cuda/kernels/cudnn/causal_conv1d_f32.sm_86.cubin \
    cuda/kernels/cudnn/ctc_f32.sm_86.cubin \
    cuda/kernels/cudnn/spatial_transformer_f32.sm_86.cubin \
    tests/cudnn_seq_data.c \
    tests/cudnn_error_callback.c \
    tests/cudnn_transform_tensor.c \
    tests/cudnn_transform_tensor_ex.c \
    tests/cudnn_transform_tensor_rank5_gpu.c \
    tests/cudnn_derive_filter_regression.c \
    tests/cudnn_conv2d_backward_fft_gpu.c \
    tests/probes/cudnn_folded_conv_backward_data_probe.c \
    tests/probes/cudnn_folded_conv_backward_data_official_abi.c \
    tests/probes/cudnn_backward_data_polyphase_cpu_oracle.c \
    tests/probes/cudnn_backward_data_polyphase_cpu_oracle.py \
    tests/cudnn_im2col.c \
    tests/cudnn_normalization.c \
    tests/cudnn_lrn_reference.c \
    cuda/cudnn_divisive_normalization.c \
    cuda/kernels/cudnn/divnorm_f32.cu \
    cuda/kernels/cudnn/divnorm_f32_abi.h \
    cuda/kernels/cudnn/divnorm_f32.ptx \
    cuda/kernels/cudnn/divnorm_f32.sm_86.cubin \
    cuda/kernels/cudnn/build_divnorm_f32_ptx.sh \
    cuda/kernels/cudnn/build_divnorm_f32_cubin.sh \
    cuda/kernels/cudnn/verify_divnorm_f32.sh \
    tests/cudnn_divnorm_cpu_oracle.c \
    tests/cudnn_divnorm_gpu.c \
    tests/check-cudnn-divnorm-gpu.py \
    tests/cudnn_divnorm_official_abi.c \
    tests/compile_cudnn_divnorm_official_abi.sh \
    tests/audit-cudnn-exports.py \
    tests/cudnn_reduce.c \
    tests/cudnn_reduce_half_float.c \
    cuda/cudnn_reduce_internal.h \
    tests/cudnn_dropout.c \
    tests/cudnn_convolution_bias_activation.c \
    cuda/kernels/cudnn/transform_tensor_f32.sm_86.cubin \
    cuda/kernels/cudnn/transform_tensor_rank5_abi.h \
    cuda/kernels/cudnn/im2col_f32.sm_86.cubin \
    cuda/kernels/cudnn/lrn_f32.sm_86.cubin \
    cuda/kernels/cudnn/reduce_f32.sm_86.cubin \
    cuda/kernels/cudnn/dropout_f32.sm_86.cubin \
    cuda/cudnn_pooling.c \
    cuda/cudnn_pooling_internal.h \
    tests/cudnn_batchnorm.c \
    tests/cudnn_batchnorm_ex.c \
    tests/cudnn_batchnorm_training_mixed_gpu.c \
    tests/cudnn_batchnorm_rank5_gpu.c \
    tests/cudnn_batchnorm_inference_mixed_gpu.c \
    tests/cudnn_batchnorm_inference_rank5_gpu.c \
    tests/cudnn_activation_rank5_gpu.c \
    tests/cudnn_batchnorm_inference_mixed_oracle.h \
    tests/cudnn_batchnorm_inference_mixed_oracle_test.c \
    tests/cudnn_batchnorm_inference_official_abi.c \
    tests/run_cudnn_batchnorm_inference_static_fixtures.sh \
    cuda/kernels/cudnn/batchnorm_inference_f32.cu \
    cuda/kernels/cudnn/batchnorm_inference_f32.ptx \
    cuda/kernels/cudnn/batchnorm_inference_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_inference_f32_abi.h \
    cuda/kernels/cudnn/batchnorm_inference_rank5_abi.h \
    cuda/kernels/cudnn/batchnorm_training_f32.cu \
    cuda/kernels/cudnn/batchnorm_training_f32.ptx \
    cuda/kernels/cudnn/batchnorm_training_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_training_f32_abi.h \
    cuda/kernels/cudnn/batchnorm_graph_f32.cu \
    cuda/kernels/cudnn/batchnorm_graph_f32.ptx \
    cuda/kernels/cudnn/batchnorm_graph_f32.sm_86.cubin \
    cuda/kernels/cudnn/batchnorm_graph_f32_abi.h \
    cuda/kernels/cudnn/rebuild-batchnorm-inference.sh \
    cuda/kernels/cudnn/norm_forward.cu \
    cuda/kernels/cudnn/norm_forward.ptx \
    cuda/kernels/cudnn/norm_forward.sm_86.cubin \
    cuda/kernels/cudnn/norm_forward_abi.h \
    cuda/kernels/cudnn/rebuild-norm-forward.sh \
    cuda/kernels/cudnn/norm_backward.cu \
    cuda/kernels/cudnn/norm_backward.ptx \
    cuda/kernels/cudnn/norm_backward.sm_86.cubin \
    cuda/kernels/cudnn/norm_backward_abi.h \
    bin/fft_double \
    bin/fft_plan_many \
    bin/fft_xt_workarea \
    bin/cufft_xt_low_precision \
    bin/cufft_xt_size_many \
    bin/cufft_library_metadata \
    bin/cufft_plan_many64_abi \
    bin/cufft_plan_many64_gpu \
    bin/cufft_rank3_cpu \
    bin/cufft_plan3d_abi \
    bin/cufft_plan3d_c2c_gpu \
    bin/cufft_plan3d_z2z_gpu \
    bin/cufft_plan3d_real_gpu \
    bin/cufft_rank3_real_cpu \
    bin/cufft_plan3d_real64_gpu \
    bin/cufft_plan3d_padded_gpu \
    bin/cufft_embedded_complex_gpu \
    bin/cufft_rank3_real64_cpu \
    bin/cufft_estimate_cpu \
    tests/fft_double.c \
    tests/fft_plan_many.c \
    tests/fft_xt_workarea.c \
    tests/cufft_xt_low_precision.cpp \
    tests/cufft_xt_size_many.cpp \
    tests/cufft_library_metadata.c \
    cuda/cufft_rank3_internal.c \
    cuda/cufft_rank3_internal.h \
    cuda/cufft_estimate_internal.c \
    cuda/cufft_estimate_internal.h \
    tests/cufft_rank3_cpu.c \
    tests/cufft_estimate_cpu.c \
    tests/cufft_plan3d_abi.c \
    tests/cufft_plan3d_c2c_gpu.c \
    tests/cufft_plan3d_z2z_gpu.c \
    tests/cufft_plan3d_real_gpu.c \
    tests/cufft_rank3_real_cpu.c \
    tests/cufft_plan3d_real64_gpu.c \
    tests/cufft_plan3d_padded_gpu.c \
    tests/cufft_embedded_complex_gpu.c \
    tests/cufft_rank3_real64_cpu.c \
    tests/cufft_rank3_real64_abi.c \
    tests/cufft_plan_many64_abi.c \
    tests/cufft_plan_many64_gpu.c \
    include/cufftXt.h \
    cuda/kernels/cufft/fft64_abi.h \
    cuda/kernels/cufft/fft_embedded_abi.h \
    cuda/kernels/cufft/fft_lowp_abi.h \
    bin/cudnn_op_tensor \
    bin/cudnn_tensor_utilities \
    tests/cudnn_op_tensor.c \
    tests/cudnn_tensor_utilities.c \
    cuda/kernels/cudnn/op_tensor_f32.cu \
    cuda/kernels/cudnn/op_tensor_f32.ptx \
    cuda/kernels/cudnn/op_tensor_f32.sm_86.cubin \
    cuda/kernels/cudnn/op_tensor_f32_abi.h \
    cuda/kernels/cudnn/tensor_fill_f32_abi.h \
    cuda/kernels/cudnn/tensor_update_f32_abi.h \
    cuda/kernels/cudnn/build_op_tensor_ptx.sh \
    cuda/kernels/cudnn/build_op_tensor_cubin.sh \
    cuda/kernels/cudnn/sdpa_forward.cu \
    cuda/kernels/cudnn/sdpa_forward.ptx \
    cuda/kernels/cudnn/sdpa_forward.sm_86.cubin \
    cuda/kernels/cudnn/sdpa_forward_abi.h \
    cuda/kernels/cudnn/diagonal_band_mask.cuh \
    cuda/kernels/cudnn/diagonal_band_mask_abi.h \
    cuda/kernels/cudnn/matmul_override.cuh \
    cuda/kernels/cudnn/matmul_override_abi.h \
    cuda/kernels/cudnn/rebuild-sdpa-forward.sh \
    cuda/kernels/philox4x32.h \
    cuda/kernels/cudnn/sdpa_device.h \
    cuda/kernels/cudnn/sdpa_backward.cu \
    cuda/kernels/cudnn/sdpa_backward.ptx \
    cuda/kernels/cudnn/sdpa_backward.sm_86.cubin \
    cuda/kernels/cudnn/sdpa_backward_abi.h \
    cuda/kernels/cudnn/rebuild-sdpa-backward.sh \
    cuda/kernels/cudnn/rebuild-norm-backward.sh \
    tests/cudnn_pooling.c \
    cuda/cudnn_api.c \
    tests/pytorch-aten/README.md \
    tests/pytorch-aten/device_image_probe.c \
    tests/pytorch-aten/hardshrink_smoke.cpp \
    tests/pytorch-aten/hardshrink_backward_smoke.cpp \
    tests/pytorch-aten/select-generated-ops.py \
    tests/pytorch-aten/build-kernel.sh \
    tests/pytorch-aten/build-host-slice.sh \
    tests/pytorch-aten/build-jiterator.sh \
    tests/pytorch-aten/jiterator_smoke.cpp \
    tests/pytorch-toolchain/README.md \
    tests/pytorch-toolchain/CMakeLists.txt \
    tests/pytorch-toolchain/run-probe.sh \
    tests/pytorch-toolchain/link_probe.cpp \
    tests/pytorch-toolchain/vector_add.cu \
    tests/pytorch-toolchain/stage-toolkit.py \
    tests/pytorch-toolchain/nvk-cuda-toolkit.cmake \
    tests/pytorch-toolchain/nvk-clang-cuda-rules.cmake \
    tests/pytorch-toolchain/pytorch_python_smoke.py \
    tests/pytorch-toolchain/pytorch_batchnorm_training.py \
    tests/pytorch-toolchain/pytorch_native_sdpa.py \
    tests/pytorch-toolchain/pytorch_graph_upload.py \
    tests/pytorch-toolchain/pytorch_sdpa_sweep.py \
    tests/pytorch-toolchain/pytorch_fp8_sdpa.py \
    tests/pytorch-toolchain/pytorch_fp8_attention_block.py \
    experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md \
    tests/cuda_large_section_renderer_regression.py \
    tests/sdk_renderer.py \
    cuda/renderer/nvk-large-cubin-sections.patch \
    cuda/renderer/README.md \
    tests/pytorch-toolchain/pytorch_qwen3_inference.py \
    tests/pytorch-toolchain/pytorch_fft_inference.py \
    tests/pytorch-toolchain/pytorch_qwen3_pretrained.py \
    tests/pytorch-toolchain/qwen3_fused.py \
    tests/pytorch-toolchain/qwen3_generate.py \
    tests/pytorch-toolchain/qwen3_decode_graph.py \
    tests/pytorch-toolchain/test_qwen3_decode_graph.py \
    tests/pytorch-toolchain/test_qwen3_fused.py \
    tests/pytorch-toolchain/pytorch_scaled_mm_fp8.py \
    tests/pytorch-toolchain/pytorch_cublas_batched.py \
    tests/pytorch-toolchain/cmake-4.5.1-darwin-cuda.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-darwin-cuda.patch \
    tests/pytorch-toolchain/pytorch_tensorbase_abi_probe.cu \
    tests/pytorch-toolchain/cutlass-ad7b2f5-darwin-libcxx.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-sm86-only.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-scaled-mm.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-cudnn-seqlen1.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-fp8-sdpa.patch \
    tests/pytorch-toolchain/pytorch-v2.8.0-nvk-bf16-batchnorm.patch \
    tests/pytorch-aten/lazy-nvrtc-darwin.patch \
    tests/pytorch-aten/verify-jiterator.py \
    tests/cudnn_frontend.cpp \
    tests/cudnn_norm_frontend.cpp \
    tests/cudnn_fp8_frontend.cpp \
    tests/cudnn_norm_backward_frontend.cpp \
    tests/cudnn_test_float16.h \
    tests/numba_cuda.py \
    cuda/kernels/cudnn/pointwise_f32.sm_86.cubin \
    cuda/kernels/cudnn/pointwise_abi.h \
    cuda/kernels/cudnn/fp8_convert.cuh \
    cuda/kernels/cudnn/rebuild-pointwise.sh \
    cuda/kernels/cudnn/pooling_f32_abi.h \
    cuda/kernels/cudnn/conv2d_device.h \
    cuda/kernels/cudnn/conv3d_abi.h \
    cuda/kernels/cudnn/conv3d.cu \
    cuda/kernels/cudnn/conv3d.ptx \
    cuda/kernels/cudnn/conv3d.sm_86.cubin \
    cuda/kernels/cudnn/conv_bias_abi.h \
    cuda/kernels/cudnn/conv_bias.cu \
    cuda/kernels/cudnn/conv_bias.ptx \
    cuda/kernels/cudnn/conv_bias.sm_86.cubin \
    cuda/kernels/cudnn/pooling_f32.cu \
    cuda/kernels/cudnn/pooling_f32.ptx \
    cuda/kernels/cudnn/pooling_f32.sm_86.cubin \
    cuda/kernels/cudnn/resample_f32.ptx \
    cuda/kernels/cudnn/resample_f32.sm_86.cubin \
    cuda/kernels/cudnn/resample3d_f32.ptx \
    cuda/kernels/cudnn/resample3d_f32.sm_86.cubin \
    cuda/kernels/cudnn/rebuild-pooling-f32.sh \
    bin/clang_host_vector_add \
    bin/runtime_launch_config \
    bin/legacy_argument_sizes \
    bin/device_flags \
    bin/device_va_guard \
    bin/device_max_allocation_size \
    bin/device_reset \
    tests/device_reset.c \
    bin/runtime_capabilities \
    bin/occupancy \
    bin/host_register \
    tests/runtime_launch_config.c \
    tests/legacy_argument_sizes.cu \
    cuda/kernels/legacy_argument_sizes.ptx \
    cuda/kernels/legacy_argument_sizes.sm_86.cubin \
    cuda/kernels/legacy_argument_sizes.sm_86.nvfatbin \
    cuda/kernels/rebuild-legacy-argument-sizes.sh \
    tests/device_flags.c \
    tests/device_max_allocation_size.c \
    tests/runtime_capabilities.c \
    tests/occupancy.cpp \
    tests/occupancy_kernel.cu \
    cuda/runtime_occupancy.c \
    tests/host_register.c \
    cuda/runtime_api.c \
    cuda/runtime_host_register.c \
    cuda/runtime_memory_pool.c \
    cuda/runtime_internal.h \
    bin/make_nvfatbin \
    bin/make_module_fatbin \
    bin/module_fatbin_gpu \
    tests/make_module_fatbin.c \
    tests/module_fatbin_gpu.c \
    bin/cuda_jit_flags_gpu \
    tests/cuda_jit_flags_gpu.c \
    bin/driver_link_max_registers_gpu \
    tests/driver_link_max_registers_gpu.c \
    licenses/zstd/LICENSE \
    tests/clang_host_stub.cu \
    tests/clang_host_compat.h \
    tests/cudnn_backward.c \
    cuda/kernels/vector_add.clang.ptx \
    cuda/kernels/vector_add.sm_86.nvfatbin \
    cuda/kernels/runtime_device_globals.sm_86.nvfatbin \
    cuda/kernels/build-cu-app.sh \
    cuda/kernels/prepare-cu-rdc.py \
    tests/cuda-rdc/main.cu \
    tests/cuda-rdc/provider.cu \
    tests/cuda-rdc/device.cu \
    cuda/kernels/rebuild-fixture-nvjitlink.sh \
    cuda/kernels/ptxjit.c \
    cuda/kernels/nvjitlink_pic.h \
    cuda/kernels/ptx_address_windows.h \
    cuda/cubin_elf.h \
    cuda/device_target.h \
    dlss/elfhost.c \
    dlss/elfhost.h \
    dlss/lnxlibc.c \
    dlss/lnxlibc.h \
    cuda/kernels/cudnn/conv2d_backward_f32.cu \
    cuda/kernels/cudnn/conv2d_backward_f32.ptx \
    cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.cu \
    cuda/kernels/cudnn/conv2d_backward_fft_f32_abi.h \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.ptx \
    cuda/kernels/cudnn/conv2d_backward_fft_f32.sm_86.cubin \
    cuda/kernels/cudnn/rebuild-conv2d-backward-fft-f32.sh \
    cuda/kernels/cudnn/rope.cu \
    cuda/kernels/cudnn/rope.ptx \
    cuda/kernels/cudnn/rope.sm_86.cubin \
    cuda/kernels/cudnn/rope_abi.h \
    cuda/kernels/cudnn/build_rope.sh \
    cuda/kernels/cudnn/softmax_f32.cu \
    cuda/kernels/cudnn/softmax_f32.ptx \
    cuda/kernels/cudnn/softmax_f32.sm_86.cubin \
    cuda/kernels/cudnn/softmax_f32_abi.h \
    cuda/kernels/cudnn/build_softmax_ptx.sh \
    cuda/kernels/cudnn/build_softmax_cubin.sh \
    cuda/kernels/cudnn/activation_f32.cu \
    cuda/kernels/cudnn/activation_f32.ptx \
    cuda/kernels/cudnn/activation_f32.sm_86.cubin \
    cuda/kernels/cudnn/activation_f32_abi.h \
    cuda/kernels/cudnn/activation_rank5_abi.h \
    cuda/kernels/cudnn/build_activation_ptx.sh \
    cuda/kernels/cudnn/build_activation_cubin.sh; do
    if ! grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt"; then
        fail "archive is missing required SDK input: $relative_file"
    fi
done

if [[ -n $LARGE_CUBIN_BASE ]]; then
    for relative_file in \
        renderer/libvulkan_nouveau.dylib \
        renderer/PROVENANCE.txt \
        renderer/DEPENDENCIES.txt \
        renderer/source-inputs.txt \
        renderer/licenses/Mesa-license.rst \
        renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt \
        renderer/licenses/nvk-rust-crates.txt \
        renderer/source/build/build_nvk.sh \
        renderer/source/nvk/dlss/patch_dlss_cache.py \
        renderer/source/nvk-large-cubin-sections.patch; do
        grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt" ||
            fail "archive is missing large-cubin renderer input: $relative_file"
    done
fi

if [[ -n $RENDERER_BUILD_DIR ]]; then
    for relative_file in \
        renderer/libvulkan_nouveau.dylib \
        renderer/PROVENANCE.txt \
        renderer/DEPENDENCIES.txt \
        renderer/BUILD.txt \
        renderer/exports.txt \
        renderer/source-inputs.txt \
        renderer/tests/GPU-TESTS.txt \
        renderer/tests/virtual52-sm86.cubin \
        renderer/licenses/Mesa-license.rst \
        renderer/licenses/NullMoth-LICENSE-PolyForm-Noncommercial-1.0.0.txt \
        renderer/licenses/nvk-rust-crates.txt \
        renderer/source/build/build_nvk.sh \
        renderer/source/nvk/MESA_BASE; do
        if ! grep -Fqx "$package_name/$relative_file" "$stage/archive-files.txt"; then
            fail "self-built renderer archive is missing required provenance: $relative_file"
        fi
    done
fi

shasum -a 256 "$temporary_archive" | sed "s|$temporary_archive|$archive_name|" > "$temporary_checksum"
mv "$temporary_archive" "$archive_path"
published_archive=$archive_path
mv "$temporary_checksum" "$checksum_path"
published_archive=

printf 'Created %s\n' "$archive_path"
printf 'SHA-256 %s\n' "$(awk '{print $1}' "$checksum_path")"
