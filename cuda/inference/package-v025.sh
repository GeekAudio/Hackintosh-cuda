#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[[ $# == 3 ]] ||
    fail 'Usage: package-v025.sh <v0.2.4 ZIP> <validated-input-directory> <output-directory>'
base_zip=$1
inputs=$(cd "$2" && pwd -P)
# sm_86 and sm_120 hold the rebuilt CUDA components for their profiles.
# renderer holds the patched NullMoth NVK plus the Mesa and Rust licences.
# speculative holds the pinned llama.cpp build's bin directory contents.
base_sha=e5deb1fc06a7575a86bccdcbb2dbff0d32563853a0ddb95e048cdb672dfc98d4
[[ $(sha256 "$base_zip") == "$base_sha" ]] || fail 'Unexpected v0.2.4 ZIP digest.'

mkdir -p "$3"
out=$(cd "$3" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
revision=$(git -C "$repo" rev-parse HEAD)
name=Hackintosh-cuda-v0.2.5
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.4" "$payload"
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

replace_library() {
    local source=$1 destination=$2
    diff -u <(otool -L "$destination" | awk 'NR > 1 { print $1 }') \
        <(otool -L "$source" | awk 'NR > 1 { print $1 }') ||
        fail "Runtime dependencies changed: $destination"
    cp -p "$source" "$destination"
    sign_binary "$destination"
}

for sm in sm_86 sm_120; do
    profile="$payload/targets/$sm"
    for library in libcuda_nvk.dylib libcudart_nvk.dylib libcublas_nvk.dylib libcublasLt_nvk.dylib; do
        replace_library "$inputs/$sm/$library" "$profile/bin/$library"
    done
    cp -p "$repo/cuda/kernels/cublaslt/gemm_batched_ptrarray.$sm.cubin" "$profile/cuda/kernels/cublaslt/"
    mkdir -p "$profile/renderer/licenses"
    cp -p "$inputs/renderer/libvulkan_nouveau.dylib" "$profile/renderer/"
    sign_binary "$profile/renderer/libvulkan_nouveau.dylib"
    cp -p "$inputs/renderer/"{nvk-rust-crates.txt,Mesa-license.rst} "$profile/renderer/licenses/"
    cp -p "$scripts/patches/nullmoth-v32-cuda.patch" "$profile/renderer/"
    printf 'bundled\n' > "$profile/renderer-policy"
    {
        printf 'source_commit=%s\ntarget=%s\n' "$revision" "$sm"
        printf 'llama_tools_commit=08dc1cea\nllama_build_number=12921\n'
        printf 'cuda_graphs=enabled\n'
        printf 'renderer_source_revision=f9e3dd03c05ad4c8d42bf33bed1134653d3529b2\n'
        printf 'renderer_mesa_revision=90a959ebba9dbb36f2ea5176091c15d6ebdd0af0\n'
        printf 'renderer_patch_sha256=%s\n' "$(sha256 "$profile/renderer/nullmoth-v32-cuda.patch")"
        printf 'renderer_sha256=%s\n' "$(sha256 "$profile/renderer/libvulkan_nouveau.dylib")"
        printf 'batched_gemm_cubin_sha256=%s\n' \
            "$(sha256 "$profile/cuda/kernels/cublaslt/gemm_batched_ptrarray.$sm.cubin")"
    } > "$profile/COMPONENTS.txt"
done
profile="$payload/targets/sm_120"
replace_library "$inputs/sm_120/libggml-cuda.dylib" "$profile/bin/libggml-cuda.dylib"
for probe in gemm_ex cublaslt_matmul cublas_gemm_batched_ex; do
    cp -p "$inputs/sm_120/$probe" "$profile/bin/"
    sign_binary "$profile/bin/$probe"
done
cp -p "$profile/renderer/LICENSE.txt" "$payload/targets/sm_86/renderer/"
{
    printf 'flash_attention=enabled\n'
    printf 'backend_sha256=%s\n' "$(sha256 "$profile/bin/libggml-cuda.dylib")"
} >> "$profile/COMPONENTS.txt"
printf 'backend_base_release=v0.2.4\n' >> "$payload/targets/sm_86/COMPONENTS.txt"
for sm in sm_86 sm_120; do
    target="$payload/targets/$sm"
    cp "$target/COMPONENTS.txt" "$target/VERSION"
    python3 "$repo/cuda/extract-cubin.py" "$target/cuda/kernels/cublaslt/gemm_batched_ptrarray.$sm.cubin" \
        --sm "$sm" --entry nvk_cublas_gemm_batched_ptrarray_tiled
done

# llama-cli has a different dependency graph from the existing completion tool.
# Keep the CLI with its own build of the matching b12921 host libraries.
spec="$payload/bin/speculative"
mkdir "$spec"
cp -pP "$inputs/speculative/llama-cli" "$inputs/speculative/"*.dylib "$spec/"
for binary in "$spec/llama-cli" "$spec"/*.dylib; do
    [[ -L $binary ]] || sign_binary "$binary"
done
DYLD_LIBRARY_PATH="$spec" "$spec/llama-cli" --version 2>&1 |
    grep -F 'build 12921, commit 08dc1cea'

cp -p "$scripts/"{install.sh,llama-infer,select-target.sh,README.md} "$payload/"
chmod 755 "$payload/"{install.sh,llama-infer}
{
    printf 'version=v0.2.5\n'
    sed -E '/^(version|base_release|base_archive_sha256|release_commit|sm120_input_sha256)=/d' "$payload/VERSION"
    printf 'base_release=v0.2.4\nbase_archive_sha256=%s\nrelease_commit=%s\n' "$base_sha" "$revision"
    printf 'sm86_components=targets/sm_86/COMPONENTS.txt\n'
} > "$stage/VERSION"
mv "$stage/VERSION" "$payload/VERSION"

for sm in sm_86 sm_89 sm_120; do
    target="$payload/targets/$sm"
    python3 "$scripts/verify-backend.py" "$target/bin/libggml-cuda.dylib" "${sm#sm_}"
    for cubin in "$target"/cuda/kernels/vector_add."$sm".cubin \
        "$target"/cuda/kernels/macuda/gemm."$sm".cubin \
        "$target"/cuda/kernels/cublaslt/gemm*."$sm".cubin; do
        python3 "$repo/cuda/extract-cubin.py" "$cubin" --sm "$sm" >/dev/null
    done
done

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
