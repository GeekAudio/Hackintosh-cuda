#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[[ $# == 3 ]] ||
    fail 'Usage: package-v0210.sh <v0.2.9 ZIP> <build-input directory> <output directory>'
# Inputs: sm_86/, sm_89/, sm_120/ each contain libggml-cuda-fa.dylib
# built from the pinned b12921 source, plus ggml_flash_attn_preflight.
base_zip=$1
inputs=$(cd "$2" && pwd -P)
base_sha=75a24e59f3864a894971133dbcd879db5d853df99789fb3bcb8b174c67493074
[[ $(sha256 "$base_zip") == "$base_sha" ]] || fail 'Unexpected v0.2.9 ZIP digest.'

scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
revision=$(git -C "$repo" rev-parse HEAD)
name=Hackintosh-cuda-v0.2.10
mkdir -p "$3"
out=$(cd "$3" && pwd -P)
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.9" "$payload"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)

patch_path=tools/nvk-fa-vector.patch
cp -p "$repo/cuda/tests/ggml-graph/fa-compat-tile-fallback.patch" "$payload/$patch_path"
patch_sha=$(sha256 "$payload/$patch_path")
for sm in sm_86 sm_89 sm_120; do
    target="$payload/targets/$sm"
    loader="$target/bin/libnvk-early-va.dylib"
    bash "$scripts/build-early-va.sh" "$target/bin" "$loader"
    companion="$target/bin/libggml-cuda-dspark.dylib"
    backend="$inputs/$sm/libggml-cuda-fa.dylib"
    diff -u <(otool -L "$companion" | awk 'NR > 1 {print $1}') \
        <(otool -L "$backend" | awk 'NR > 1 {print $1}') ||
        fail "The Flash Attention backend changed Mach-O dependencies for $sm."
    codesign --verify --strict "$backend"
    lipo "$backend" -verify_arch x86_64
    python3 "$scripts/verify-backend.py" "$backend" "${sm#sm_}"
    cp -p "$backend" "$companion"
    ln -sfn libggml-cuda-dspark.dylib "$target/bin/libggml-cuda-fa.so"
    {
        sed -E '/^dspark_backend_(sha256|source_commit|patch_sha256)=|^flash_attention_(backend_path|kernel|patch_path)=/d' "$target/COMPONENTS.txt"
        printf 'dspark_backend_sha256=%s\n' "$(sha256 "$companion")"
        printf 'dspark_backend_source_commit=%s\n' "$revision"
        printf 'dspark_backend_patch_sha256=%s\n' "$patch_sha"
        printf 'flash_attention_backend_path=targets/%s/bin/libggml-cuda-fa.so\n' "$sm"
        printf 'flash_attention_kernel=f16-128-vector\nflash_attention_patch_path=%s\n' "$patch_path"
        printf 'early_cuda_va=1\nearly_cuda_va_sha256=%s\n' "$(sha256 "$loader")"
    } > "$stage/COMPONENTS.txt"
    mv "$stage/COMPONENTS.txt" "$target/COMPONENTS.txt"
done

preflight="$payload/tools/ggml_flash_attn_preflight"
cp -p "$inputs/ggml_flash_attn_preflight" "$preflight"
lipo "$preflight" -verify_arch x86_64
while IFS= read -r path; do
    install_name_tool -delete_rpath "$path" "$preflight"
done < <(otool -l "$preflight" | awk '$1 == "path" && $2 ~ /^\// {
    sub(/^[[:space:]]*path /, ""); sub(/ \(offset [0-9]+\)$/, ""); print
}')
codesign --force --sign - "$preflight"
codesign --verify --strict "$preflight"
cp -p "$scripts/check-flash-attention.sh" "$payload/tools/"
cp -p "$scripts/"{install.sh,llama-infer,llama-infer-fast,select-target.sh,README.md} "$payload/"
{
    sed -E '/^(version|base_release|base_archive_sha256|release_commit)=/d' "$payload/VERSION"
    printf 'version=v0.2.10\nbase_release=v0.2.9\nbase_archive_sha256=%s\n' "$base_sha"
    printf 'release_commit=%s\nflash_attention_profiles=sm_86,sm_89,sm_120\n' "$revision"
    printf 'early_cuda_va=1\n'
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
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort |
        while IFS= read -r file; do shasum -a 256 "${file#./}"; done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
ditto -c -k --keepParent "$payload" "$stage/$name.zip"
unzip -tq "$stage/$name.zip"
mv "$stage/$name.zip" "$archive"
shasum -a 256 "$archive"
