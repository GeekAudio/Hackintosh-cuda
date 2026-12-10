#!/bin/bash
set -euo pipefail
if [[ $# != 1 || $1 != *.zip ]]; then
    echo 'Usage: ./package.sh OUTPUT.zip' >&2
    exit 64
fi
output=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
if [[ -e $output ]]; then
    echo 'Choose a new ZIP path.' >&2
    exit 73
fi

here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
build=build/h2d-trace
make -C "$repo/cuda" -j4 OUT="$build" KERNEL_SM=86 CFLAGS="-O2 -arch x86_64" \
    "$build/libcudart_nvk.dylib"

stage=$(mktemp -d "${TMPDIR:-/tmp}/cuda-h2d-kit.XXXXXX")
trap 'rm -r -- "$stage"' EXIT
kit="$stage/RTX-5060-H2D-Diagnostics"
mkdir -p "$kit/bin" "$kit/lib"
cp "$repo/cuda/$build/libcuda_nvk.dylib" "$repo/cuda/$build/libcudart_nvk.dylib" "$kit/lib/"
cp "$here/"{common.sh,run-probe.sh,trace-strata.sh,README.md,STRATA-SHA256SUMS} "$kit/"
cp "$repo/LICENSE" "$repo/NOTICE" "$kit/"
cp "$repo/dlss/zstd/LICENSE" "$kit/ZSTD-LICENSE"
clang -arch x86_64 -O2 -std=c11 -Wall -Wextra -Werror \
    -I"$repo/cuda" -I"$repo/cuda/include" "$here/probe.c" \
    -L"$kit/lib" -lcudart_nvk -lcuda_nvk -Wl,-rpath,@loader_path/../lib \
    -o "$kit/bin/h2d-copy-probe"

for binary in "$kit/bin/h2d-copy-probe" "$kit"/lib/*.dylib; do
    codesign --force --sign - "$binary"
    codesign --verify --strict "$binary"
done
{
    printf 'strata_release=v0.2.29-nvk.6\n'
    printf 'cuda_sdk_base=e5f3871ecd5511c216c2d2a65db3c907e4b60d4e\n'
    printf 'diagnostics_source_commit=%s\n' "$(git -C "$repo" rev-parse HEAD)"
} > "$kit/BUILD-IDENTITY"
(
    cd "$kit"
    shasum -a 256 BUILD-IDENTITY LICENSE NOTICE ZSTD-LICENSE README.md STRATA-SHA256SUMS \
        common.sh run-probe.sh trace-strata.sh bin/h2d-copy-probe lib/*.dylib > SHA256SUMS
)
ditto -c -k --norsrc --keepParent "$kit" "$output"
unzip -tq "$output"
shasum -a 256 "$output"
