#!/bin/bash
# Intel macOS. Build the standalone release from the unchanged v0.2.10 ZIP
# and the public, hardware-tested VA2 overlay. See va2/README.md for URLs.
set -euo pipefail
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 3 ]] || fail 'Usage: package-v0211.sh BASE.zip VA2.zip existing-output-directory'
absolute() { printf '%s/%s\n' "$(cd "$(dirname "$1")" && pwd -P)" "$(basename "$1")"; }
base=$(absolute "$1"); overlay=$(absolute "$2"); out=$(cd "$3" && pwd -P)
src=$(cd "$(dirname "$0")" && pwd -P); tag=v0.2.11; name=Hackintosh-cuda-$tag
[[ ! -e $out/$name.zip ]] || fail "Output exists: $out/$name.zip"
[[ $(shasum -a 256 < "$base" | awk '{print $1}') == 5fc6f638ccbf6394c9016ce42a0bb8f6fefd6d9fd84d669bb60c90c33ab4c914 ]] || fail 'Wrong base ZIP'
[[ $(shasum -a 256 < "$overlay" | awk '{print $1}') == 5a2a4f67d26ff1cf1a3ec5941d519fe6ddb70c5242fc5458340d35af2e9c3c22 ]] || fail 'Wrong VA2 ZIP'
commit=$(git -C "$src" rev-parse HEAD)
git -C "$src" diff --quiet HEAD -- . || fail 'Commit release sources before packaging.'
stage=$(mktemp -d "$out/.v0211.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
export COPYFILE_DISABLE=1; cd "$stage"
unzip -q "$overlay"
bash Hackintosh-cuda-issue6-va2-sm86/prepare.sh "$base"
mv Hackintosh-cuda-v0.2.10-va2-sm86 "$name"
cd "$name"
cp "$src"/{README.md,llama-infer,select-target.sh} .
cp "$src/check-startup.sh" tools/
chmod +x llama-infer tools/check-startup.sh
sed -E '/^(version|release_commit)=/d' VERSION > "$stage/version"
printf 'version=%s\nrelease_commit=%s\n' "$tag" "$commit" >> "$stage/version"
mv "$stage/version" VERSION
find . -type f ! -name SHA256SUMS | LC_ALL=C sort |
    while IFS= read -r file; do shasum -a 256 "${file#./}"; done > SHA256SUMS
shasum -a 256 -c SHA256SUMS >/dev/null
while IFS=$'\t' read -r link target; do
    [[ $(readlink "$link") == "$target" && -f $link ]] || fail "Bad link: $link"
done < SYMLINKS
cd "$stage"; zip -q -r -y "$name.zip" "$name"; unzip -tq "$name.zip" >/dev/null
mv "$name.zip" "$out/$name.zip"
shasum -a 256 "$out/$name.zip"
