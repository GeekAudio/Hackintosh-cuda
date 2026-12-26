#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[[ $# == 3 ]] ||
    fail 'Usage: package-v029.sh <v0.2.8 ZIP> <rebuilt sm_86 Flash Attention backend> <output directory>'
base_zip=$1
backend=$2
base_sha=de847ebc87c5fed34c7cabee1fd5d72abbb62dfe074e304312a451a724fd38a1
[[ $(sha256 "$base_zip") == "$base_sha" ]] || fail 'Unexpected v0.2.8 ZIP digest.'

scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
revision=$(git -C "$repo" rev-parse HEAD)
name=Hackintosh-cuda-v0.2.9
mkdir -p "$3"
out=$(cd "$3" && pwd -P)
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.8" "$payload"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)

target="$payload/targets/sm_86"
companion="$target/bin/libggml-cuda-dspark.dylib"
diff -u <(otool -L "$companion" | awk 'NR > 1 {print $1}') \
    <(otool -L "$backend" | awk 'NR > 1 {print $1}') ||
    fail 'The sm_86 Flash Attention backend changed Mach-O dependencies.'
codesign --verify --strict "$backend"
lipo "$backend" -verify_arch x86_64
python3 "$scripts/verify-backend.py" "$backend" 86
cp -p "$backend" "$companion"
ln -s libggml-cuda-dspark.dylib "$target/bin/libggml-cuda-fa.so"

# Keep the old patch for the reused Ada and Blackwell companion builds.
patch="$payload/tools/nvk-fa-sm86-vector.patch"
cp -p "$repo/cuda/tests/ggml-graph/fa-compat-tile-fallback.patch" "$patch"
{
    sed -E '/^dspark_backend_(sha256|source_commit|patch_sha256)=/d' "$target/COMPONENTS.txt"
    printf 'dspark_backend_sha256=%s\n' "$(sha256 "$companion")"
    printf 'dspark_backend_source_commit=%s\n' "$revision"
    printf 'dspark_backend_patch_sha256=%s\n' "$(sha256 "$patch")"
    printf 'flash_attention_backend_path=targets/sm_86/bin/libggml-cuda-fa.so\n'
    printf 'flash_attention_kernel=f16-128-vector\n'
} > "$stage/COMPONENTS.txt"
mv "$stage/COMPONENTS.txt" "$target/COMPONENTS.txt"

cp -p "$scripts/"{llama-infer,llama-infer-fast,select-target.sh,README.md} "$payload/"
{
    sed -E '/^(version|base_release|base_archive_sha256|release_commit)=/d' "$payload/VERSION"
    printf 'version=v0.2.9\nbase_release=v0.2.8\nbase_archive_sha256=%s\n' "$base_sha"
    printf 'release_commit=%s\n' "$revision"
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
