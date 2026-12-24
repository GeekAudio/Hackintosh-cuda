#!/bin/bash

select_inference_target() {
    local root=$1 renderer_override=${2:-} sm profile renderer policy probe probe_flag expected failures='' attempt
    for sm in sm_75 sm_86 sm_89 sm_120; do
        profile="$root/targets/$sm"
        [[ -d $profile ]] || continue
        policy=$(cat "$profile/renderer-policy") || return 1
        case "$policy" in
            bundled)
                renderer="$profile/renderer/libvulkan_nouveau.dylib"
                [[ -f $renderer ]] || renderer="$root/renderer/libvulkan_nouveau.dylib" ;;
            system) renderer=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib ;;
            *) printf 'Invalid NVK renderer policy for %s\n' "$sm" >&2; return 1 ;;
        esac
        renderer=${renderer_override:-$renderer}
        if [[ ! -f $renderer ]]; then
            failures="$failures${sm}: renderer missing at $renderer"$'\n'
            continue
        fi
        probe_flag=--probe-target
        expected="CUDA target: $sm"
        if [[ $sm == sm_89 ]]; then
            # The hardware-verified Ada probe reports capability with --probe.
            probe_flag=--probe
            expected='Compute capability: 8.9'
        fi
        # Each vector probe is a separate process. Retry only a fixed-VA
        # collision, on the same profile, before any model can run.
        for attempt in 1 2 3; do
            if probe=$(
                unset DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH DYLD_INSERT_LIBRARIES
                CUDA_VK_ICD_LIBRARY="$renderer" "$profile/bin/vector_add" "$probe_flag" 2>&1
            ) && grep -qxF "$expected" <<< "$probe"; then
                INFERENCE_SM=$sm
                INFERENCE_PROFILE=$profile
                INFERENCE_RENDERER=$renderer
                return 0
            fi
            [[ $probe == *'could not reserve CUDA VA range '* ]] || break
            if [[ $attempt == 3 ]]; then
                printf 'CUDA VA reservation failed during %s probe after %s attempts.\n%s\n' \
                    "$sm" "$attempt" "$probe" >&2
                return 1
            fi
            printf 'CUDA VA conflict probing %s, retrying the same profile (%s/3).\n' \
                "$sm" "$((attempt + 1))" >&2
        done
        failures="$failures${sm}: $probe"$'\n'
    done
    printf 'No compatible CUDA target with a working NVK renderer was found.\n%s' "$failures" >&2
    return 1
}

# Older archives built by the historical packaging scripts have no loader.
# A package declaring early initialization must never silently bypass it.
prepare_inference_backend() {
    local backend=$1 loader="$INFERENCE_PROFILE/bin/libnvk-early-va.dylib"
    unset NVK_INFERENCE_BACKEND
    if [[ -f $loader ]] || grep -qxF 'early_cuda_va=1' "$INFERENCE_PROFILE/../../VERSION" 2>/dev/null; then
        [[ -f $loader ]] || { printf 'Missing early CUDA loader: %s\n' "$loader" >&2; return 1; }
        [[ -f $backend ]] || { printf 'Missing CUDA backend: %s\n' "$backend" >&2; return 1; }
        export NVK_INFERENCE_BACKEND="${backend##*/}"
        export GGML_BACKEND_PATH="$loader"
    else
        export GGML_BACKEND_PATH="$backend"
    fi
}
