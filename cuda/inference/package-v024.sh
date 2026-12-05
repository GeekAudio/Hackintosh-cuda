#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
sha256() { shasum -a 256 "$1" | awk '{print $1}'; }

[[ $# == 3 ]] ||
    fail 'Usage: package-v024.sh <v0.2.3 ZIP> <RTX 5060 v5 ZIP> <output-directory>'
base_zip=$1
blackwell_zip=$2
base_sha=b797e4ca3791624e2741943ccbe45d50da3d0792bc080b4417bf391030203c9d
blackwell_sha=8eaf71752d40c8729e1bad42b599d78de8b533bd540a021453e56ef5128990f5
[[ $(sha256 "$base_zip") == "$base_sha" ]] || fail 'Unexpected v0.2.3 ZIP digest.'
[[ $(sha256 "$blackwell_zip") == "$blackwell_sha" ]] || fail 'Unexpected Blackwell input ZIP digest.'

mkdir -p "$3"
out=$(cd "$3" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
revision=$(git -C "$repo" rev-parse HEAD)
name=Hackintosh-cuda-v0.2.4
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
ditto -x -k "$blackwell_zip" "$stage"
payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.3" "$payload"
blackwell="$stage/Hackintosh-cuda-RTX5060-warmup-test-v0.2.3-v5"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$blackwell" && shasum -a 256 -c SHA256SUMS >/dev/null)
grep -qxF 'renderer_patch=none' "$blackwell/COMPONENTS.txt"

profile="$payload/targets/sm_120"
for library in libcuda_nvk.dylib libcublas_nvk.dylib libggml-cuda.dylib; do
    source="$blackwell/targets/sm_120/bin/$library"
    destination="$profile/bin/$library"
    diff -u <(otool -L "$destination" | tail -n +2) <(otool -L "$source" | tail -n +2) ||
        fail "Blackwell runtime dependencies changed: $library"
    cp -p "$source" "$destination"
done
mkdir -p "$profile/renderer"
cp -p "$blackwell/renderer/"{libvulkan_nouveau.dylib,LICENSE.txt} "$profile/renderer/"
cp -p "$blackwell/COMPONENTS.txt" "$profile/COMPONENTS.txt"
printf 'bundled\n' > "$profile/renderer-policy"
grep -E '^(driver_source_revision|cublas_source_revision|backend_source_revision|renderer_source_revision|renderer_overlay_sha256)=' \
    "$profile/COMPONENTS.txt" >> "$profile/VERSION"

cp -p "$scripts/"{install.sh,llama-infer,select-target.sh,README.md} "$payload/"
chmod 755 "$payload/"{install.sh,llama-infer}
{
    printf 'version=v0.2.4\n'
    sed -E '/^(version|base_release|base_archive_sha256|release_commit|sm120_backend_commit|sm120_quantize_cubin_sha256)=/d' "$payload/VERSION"
    printf 'base_release=v0.2.3\nbase_archive_sha256=%s\n' "$base_sha"
    printf 'sm120_components=targets/sm_120/COMPONENTS.txt\nsm120_input_sha256=%s\n' "$blackwell_sha"
    printf 'release_commit=%s\n' "$revision"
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
for binary in "$profile"/bin/*.dylib "$profile"/renderer/*.dylib; do
    [[ -L $binary ]] && continue
    lipo "$binary" -verify_arch x86_64 >/dev/null
    codesign --verify --strict "$binary"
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
