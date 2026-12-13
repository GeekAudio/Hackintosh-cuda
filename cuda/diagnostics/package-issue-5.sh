#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ $# -ne 3 ]]; then
    fail "Usage: package-issue-5.sh <v0.2.9.zip> <issue-5-build-directory> <output-directory>"
fi

base_zip=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
build=$(cd "$2" && pwd -P)
output=$(mkdir -p "$3" && cd "$3" && pwd -P)
source_dir=$(cd "$(dirname "$0")" && pwd -P)
expected_zip_sha=75a24e59f3864a894971133dbcd879db5d853df99789fb3bcb8b174c67493074
name=Hackintosh-cuda-RTX5060Ti-VA-diagnostic-v1
archive="$output/$name.zip"

[[ -f $base_zip ]] || fail "Base release not found: $base_zip"
[[ $(shasum -a 256 "$base_zip" | awk '{print $1}') == "$expected_zip_sha" ]] ||
    fail "The base ZIP is not the published v0.2.9 archive."
for file in libcuda_nvk.dylib libcudart_nvk.dylib va_guard_probe; do
    [[ -f $build/$file ]] || fail "Build output is missing: $file"
done

stage=$(mktemp -d "$output/.issue5-stage.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
package="$stage/$name"
mkdir -p "$package/bin" "$package/kernels" "$package/renderer/licenses"

prefix=Hackintosh-cuda-v0.2.9/targets/sm_120
for relative in \
    bin/vector_add \
    renderer/libvulkan_nouveau.dylib \
    renderer/licenses/Mesa-license.rst \
    renderer/licenses/nvk-rust-crates.txt \
    renderer/LICENSE.txt
do
    unzip -p "$base_zip" "$prefix/$relative" > "$package/$relative"
done
unzip -p "$base_zip" "$prefix/cuda/kernels/vector_add.sm_120.cubin" \
    > "$package/kernels/vector_add.sm_120.cubin"

cp "$build/libcuda_nvk.dylib" "$build/libcudart_nvk.dylib" \
    "$build/va_guard_probe" "$package/bin/"
cp "$source_dir/issue-5/README.md" \
    "$source_dir/issue-5/run-diagnostic.sh" \
    "$source_dir/issue-5/run-model-diagnostic.sh" "$package/"
chmod 755 "$package/bin/vector_add" "$package/bin/va_guard_probe" \
    "$package/run-diagnostic.sh" "$package/run-model-diagnostic.sh"

cat > "$package/VERSION" <<'EOF'
format=rtx5060ti-va-diagnostic-v1
base_release=v0.2.9
target=sm_120
runtime_source=codex/rtx5060ti-va-diagnostic
EOF

(
    cd "$package"
    find . -type f ! -name SHA256SUMS -print0 |
        sort -z |
        xargs -0 shasum -a 256 > SHA256SUMS
)
rm -f "$archive"
(
    cd "$stage"
    zip -qry "$archive" "$name"
)

(
    cd "$output"
    shasum -a 256 "$name.zip" > "$name.zip.sha256"
)
unzip -tq "$archive"
printf 'Created %s\n' "$archive"
