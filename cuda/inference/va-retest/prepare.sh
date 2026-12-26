#!/bin/bash
# Make an independent test copy from the unmodified public inference ZIP.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 1 ]] || fail 'Usage: bash prepare.sh /path/to/Hackintosh-cuda-v0.2.10.zip'
kit=$(cd "$(dirname "$0")" && pwd -P)
archive=$1
base=Hackintosh-cuda-v0.2.10
destination="$PWD/$base-va1"
[[ -f $archive ]] || fail "Missing file: $archive"
[[ ! -e $destination && ! -L $destination ]] || fail "Use an empty test directory. Already exists: $destination"
checksum=5fc6f638ccbf6394c9016ce42a0bb8f6fefd6d9fd84d669bb60c90c33ab4c914
[[ $(shasum -a 256 < "$archive" | awk '{print $1}') == "$checksum" ]] ||
    fail 'Expected the original Hackintosh-cuda-v0.2.10.zip from GeekAudio.'
(cd "$kit" && shasum -a 256 -c SHA256SUMS >/dev/null)
codesign --verify --strict "$kit/libnvk-early-va.dylib"
export COPYFILE_DISABLE=1
stage=$(mktemp -d "$PWD/.va-retest.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$archive" "$stage"
payload="$stage/$base"
(
    cd "$payload"
    shasum -a 256 -c SHA256SUMS >/dev/null
    while IFS=$'\t' read -r path target; do
        [[ $(readlink "$path") == "$target" && -f $path ]] || fail "Bad link: $path"
    done < SYMLINKS
    cp -p "$kit/"{llama-infer,llama-infer-fast,select-target.sh,install.sh,README.md} .
    cp -p "$kit/"{check-flash-attention.sh,check-startup.sh} tools/
    chmod 755 llama-infer llama-infer-fast install.sh tools/{check-startup,check-flash-attention}.sh
    loader_sha=$(shasum -a 256 "$kit/libnvk-early-va.dylib" | awk '{print $1}')
    for sm in sm_86 sm_89 sm_120; do
        profile="targets/$sm"
        cp -p "$kit/libnvk-early-va.dylib" "$profile/bin/"
        printf 'early_cuda_va=1\nearly_cuda_va_sha256=%s\n' "$loader_sha" >> "$profile/COMPONENTS.txt"
    done
    sha=$(cat "$kit/SOURCE_COMMIT")
    [[ $sha =~ ^[0-9a-f]{40}$ ]] || fail 'Invalid source revision.'
    sed -E '/^(version|base_release|base_archive_sha256|release_commit)=/d' VERSION > VERSION.new
    printf 'version=v0.2.10-va1\nbase_release=v0.2.10\nbase_archive_sha256=%s\nrelease_commit=%s\nearly_cuda_va=1\n' \
        "$checksum" "$sha" >> VERSION.new
    mv VERSION.new VERSION
    find . \( -name '._*' -o -name '.DS_Store' \) -delete
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort |
        while IFS= read -r file; do shasum -a 256 "${file#./}"; done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
mv "$payload" "$destination"
printf 'Ready to test in %s\n' "$destination"
