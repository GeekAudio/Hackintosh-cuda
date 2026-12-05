#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[[ $# == 3 ]] ||
    fail 'Usage: package-v026.sh <v0.2.5 ZIP> <build-input-directory> <output-directory>'
base_zip=$1
inputs=$(cd "$2" && pwd -P)
# Inputs contain a libggml-cuda.dylib for each SM, built with GGML_CUDA_FA=ON
# and NVK_CUDA_FA_COMPAT_TILE=ON, and the b12921 llama-speculative-simple (with
# patches/llama-b12921-speculative-batch.patch), llama-quantize and
# libllama-quantize-impl.dylib under speculative/.
base_sha=5f5defb562eb3357e1d76b64af1c58f40e01817f3fe1bb8187f5312cb8a9c5b0
[[ $(sha256 "$base_zip") == "$base_sha" ]] || fail 'Unexpected v0.2.5 ZIP digest.'

mkdir -p "$3"
out=$(cd "$3" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
revision=$(git -C "$repo" rev-parse HEAD)
name=Hackintosh-cuda-v0.2.6
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.5" "$payload"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)

sign_binary() {
    local binary=$1 path
    while IFS= read -r path; do
        install_name_tool -delete_rpath "$path" "$binary"
    done < <(otool -l "$binary" | awk '$1 == "path" && $2 ~ /^\// {
        sub(/^[[:space:]]*path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print
    }')
    otool -L "$binary" | awk 'NR > 1 && $1 !~ /^(@rpath\/|@loader_path\/|\/usr\/lib\/|\/System\/Library\/)/ {
        print "Unexpected Mach-O dependency:", $1 > "/dev/stderr"; bad=1
    } END { exit bad }'
    lipo "$binary" -verify_arch x86_64
    codesign --force --sign - "$binary"
    codesign --verify --strict "$binary"
}

spec="$payload/bin/speculative"
for tool in llama-speculative-simple llama-quantize libllama-quantize-impl.dylib; do
    cp -p "$inputs/speculative/$tool" "$spec/"
    sign_binary "$spec/$tool"
done
DYLD_LIBRARY_PATH="$spec" "$spec/llama-speculative-simple" --version 2>&1 |
    grep -F 'build 12921, commit 08dc1cea'
DYLD_LIBRARY_PATH="$spec" "$spec/llama-quantize" --help > "$stage/quantize-help" 2>&1 ||
    grep -q 'usage:' "$stage/quantize-help"

tile_patch="$repo/cuda/tests/ggml-graph/fa-compat-tile-fallback.patch"
cp -p "$tile_patch" "$payload/tools/nvk-fa-tile-fallback.patch"
for sm in sm_86 sm_89 sm_120; do
    target="$payload/targets/$sm"
    bin="$target/bin"
    source="$inputs/$sm/libggml-cuda.dylib"
    diff -u <(otool -L "$bin/libggml-cuda.dylib" | awk 'NR > 1 {print $1}') \
        <(otool -L "$source" | awk 'NR > 1 {print $1}') ||
        fail "DSpark backend changed runtime dependencies for $sm."
    cp -p "$source" "$bin/libggml-cuda-dspark.dylib"
    sign_binary "$bin/libggml-cuda-dspark.dylib"
    ln -s libggml-cuda-dspark.dylib "$bin/libggml-cuda-dspark.so"
    python3 "$scripts/verify-backend.py" "$bin/libggml-cuda.dylib" "${sm#sm_}"
    python3 "$scripts/verify-backend.py" "$bin/libggml-cuda-dspark.so" "${sm#sm_}"

    renderer="$target/renderer/libvulkan_nouveau.dylib"
    [[ -f $renderer ]] || renderer="$payload/renderer/libvulkan_nouveau.dylib"
    {
        sed -E '/^(backend_sha256|renderer_sha256|renderer_patch_sha256|batched_gemm_cubin_sha256)=/d' "$target/VERSION"
        printf 'renderer_path=%s\nrenderer_sha256=%s\n' "${renderer#"$payload/"}" "$(sha256 "$renderer")"
        if [[ -f $target/renderer/nullmoth-v32-cuda.patch ]]; then
            printf 'renderer_patch_sha256=%s\n' "$(sha256 "$target/renderer/nullmoth-v32-cuda.patch")"
        fi
        printf 'backend_sha256=%s\n' "$(sha256 "$bin/libggml-cuda.dylib")"
        printf 'dspark_backend_path=targets/%s/bin/libggml-cuda-dspark.so\n' "$sm"
        printf 'dspark_backend_sha256=%s\ndspark_flash_attention=enabled\n' \
            "$(sha256 "$bin/libggml-cuda-dspark.so")"
        printf 'dspark_backend_source_commit=%s\n' "$revision"
        printf 'dspark_backend_patch_sha256=%s\n' "$(sha256 "$payload/tools/nvk-fa-tile-fallback.patch")"
        for component in cuda cudart cublas cublasLt; do
            printf '%s_sha256=%s\n' "$component" "$(sha256 "$bin/lib${component}_nvk.dylib")"
        done
        printf 'batched_gemm_cubin_sha256=%s\n' \
            "$(sha256 "$target/cuda/kernels/cublaslt/gemm_batched_ptrarray.$sm.cubin")"
    } > "$target/COMPONENTS.txt"
done

cp -p "$scripts/"{install.sh,llama-infer,llama-infer-fast,get-models.sh,select-target.sh,README.md} "$payload/"
cp -p "$scripts/patches/llama-b12921-speculative-batch.patch" "$payload/tools/"
chmod 755 "$payload/"{install.sh,llama-infer,llama-infer-fast,get-models.sh,select-target.sh}
{
    printf 'version=v0.2.6\n'
    sed -E '/^(version|base_release|base_archive_sha256|release_commit|renderer_sha256|sm(86|89|120)_components)=/d' "$payload/VERSION"
    printf 'base_release=v0.2.5\nbase_archive_sha256=%s\nrelease_commit=%s\n' "$base_sha" "$revision"
    printf 'renderer_sha256=%s\n' "$(sha256 "$payload/renderer/libvulkan_nouveau.dylib")"
    printf 'sm86_components=targets/sm_86/COMPONENTS.txt\n'
    printf 'sm89_components=targets/sm_89/COMPONENTS.txt\n'
    printf 'sm120_components=targets/sm_120/COMPONENTS.txt\n'
    printf 'llama_speculative_sha256=%s\n' "$(sha256 "$spec/llama-speculative-simple")"
    printf 'llama_speculative_patch_sha256=%s\n' "$(sha256 "$payload/tools/llama-b12921-speculative-batch.patch")"
    printf 'llama_quantize_sha256=%s\n' "$(sha256 "$spec/llama-quantize")"
    printf 'llama_quantize_impl_sha256=%s\n' "$(sha256 "$spec/libllama-quantize-impl.dylib")"
} > "$stage/VERSION"
mv "$stage/VERSION" "$payload/VERSION"

(
    cd "$payload"
    find . \( -name '.DS_Store' -o -name '._*' \) -delete
    find . -type l | LC_ALL=C sort | while IFS= read -r link; do
        destination=$(readlink "$link")
        [[ $destination != */* && -f $link ]] || fail "Invalid package symlink: $link"
        printf '%s\t%s\n' "${link#./}" "$destination"
    done > SYMLINKS
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort | while IFS= read -r file; do
        shasum -a 256 "${file#./}"
    done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
(cd "$stage" && zip -q -r -y -X "$name.zip" "$name")
unzip -tq "$stage/$name.zip" >/dev/null
mv "$stage/$name.zip" "$archive"
printf '%s\n' "$archive"
