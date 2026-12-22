#!/bin/bash
set -euo pipefail
[[ $# == 2 ]] || { echo "Usage: $0 <original v0.2.10 ZIP> <output directory>" >&2; exit 2; }
scripts=$(cd "$(dirname "$0")" && pwd -P)
revision=$(git -C "$scripts" rev-parse HEAD)
[[ -z $(git -C "$scripts" status --porcelain -- .) ]] || { echo 'Commit inference sources first.' >&2; exit 1; }
[[ $(shasum -a 256 < "$1" | awk '{print $1}') == 5fc6f638ccbf6394c9016ce42a0bb8f6fefd6d9fd84d669bb60c90c33ab4c914 ]] ||
    { echo 'Unexpected v0.2.10 ZIP digest.' >&2; exit 1; }
mkdir -p "$2"
out=$(cd "$2" && pwd -P)
name=Hackintosh-cuda-issue6-va1
[[ ! -e $out/$name.zip ]] || { echo 'Output already exists.' >&2; exit 1; }
export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.kit.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
kit="$stage/$name"
mkdir "$kit"
cp -p "$scripts/"{early-va.c,build-early-va.sh,install.sh,select-target.sh,llama-infer,llama-infer-fast,check-flash-attention.sh,README.md} "$kit/"
cp -p "$scripts/va-retest/"{prepare.sh,check-startup.sh} "$kit/"
printf '%s\n' "$revision" > "$kit/SOURCE_COMMIT"
for sm in sm_86 sm_89 sm_120; do
    mkdir "$stage/$sm"
    unzip -p "$1" "Hackintosh-cuda-v0.2.10/targets/$sm/bin/libcuda_nvk.dylib" > "$stage/$sm/libcuda_nvk.dylib"
    codesign --verify --strict "$stage/$sm/libcuda_nvk.dylib"
    bash "$kit/build-early-va.sh" "$stage/$sm" "$stage/$sm/libnvk-early-va.dylib"
    cmp "$stage/sm_86/libnvk-early-va.dylib" "$stage/$sm/libnvk-early-va.dylib"
done
cp -p "$stage/sm_86/libnvk-early-va.dylib" "$kit/"
(
    cd "$kit"
    files=(*)
    shasum -a 256 "${files[@]}" > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
    cd ..
    zip -qrX "$name.zip" "$name"
    unzip -tq "$name.zip"
)
mv "$stage/$name.zip" "$out/"
(cd "$out" && shasum -a 256 "$name.zip")
