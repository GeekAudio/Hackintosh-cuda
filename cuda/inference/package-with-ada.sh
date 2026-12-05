#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 4 || $# == 5 ]] ||
    fail 'Usage: package-with-ada.sh <v0.2.1 ZIP> <RTX 4060 Ti v3 ZIP> <vX.Y.Z> <output-directory> [generic-address v1 ZIP]'
base_zip=$1
ada_zip=$2
version=$3
renderer_zip=${5:-}
[[ $version =~ ^v[0-9]+\.[0-9]+\.[0-9]+$ ]] || fail 'Invalid release version.'
mkdir -p "$4"
out=$(cd "$4" && pwd -P)
scripts=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$scripts/../.." && pwd -P)
name="Hackintosh-cuda-$version"
archive="$out/$name.zip"
[[ ! -e $archive ]] || fail "Archive already exists: $archive"

# Pin the publicly downloaded packages whose components have hardware evidence.
base_sha=41f040f22de7fb5a02f9fb5617025a4cf110d0db0d075d73c0bcb21a23f6a84d
ada_sha=b43e27e98f9010a8cc4449ffa4250c6b4686c5bd98b8d014aae821f457c1399e
renderer_zip_sha=d8e3703890689bcd7269b626f25c979b0cddcd0a340a084d9052b92569de2ad2
renderer_sha=3dfd0bf187e2167aa761d577fa3bd156433dd6d47458bf36819befc4da3732e0
renderer_source_revision=f5001efa96be0dd217041b00ed87c246c5f45405
renderer_parent_revision=2b605526359473bad345db7384421a18c6124c94
highdelay_base=ba557f12bf1d53748a5167f1bdc46b970c906e74
highdelay_fix=569910c8ab87d1199ecdc3c9665b0332737fc5d8
renderer=libvulkan_nouveau.dylib
check_zip() {
    [[ $(shasum -a 256 "$1" | cut -d ' ' -f1) == "$2" ]] || fail "Unexpected ZIP digest: $1"
}
check_zip "$base_zip" "$base_sha"
check_zip "$ada_zip" "$ada_sha"
if [[ -n $renderer_zip ]]; then
    check_zip "$renderer_zip" "$renderer_zip_sha"
fi

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
ditto -x -k "$ada_zip" "$stage"
if [[ -n $renderer_zip ]]; then
    renderer_input_stage="$stage/generic-renderer-input"
    mkdir -p "$renderer_input_stage"
    ditto -x -k "$renderer_zip" "$renderer_input_stage"
    generic_renderer="$renderer_input_stage/Hackintosh-cuda-RTX4060Ti-generic-test-v1"
    [[ -d $generic_renderer ]] || fail 'Generic-address ZIP has an unexpected layout.'
    (
        cd "$generic_renderer"
        shasum -a 256 -c SHA256SUMS >/dev/null || fail 'Generic-address ZIP internal checksums do not match.'
        grep -qxF "renderer_source=$renderer_source_revision" VERSION || fail 'Unexpected renderer source revision.'
        grep -qxF "renderer_parent=$renderer_parent_revision" VERSION || fail 'Unexpected renderer parent revision.'
        grep -qxF "renderer_sha256=$renderer_sha" VERSION || fail 'Unexpected renderer digest in VERSION.'
        grep -qxF "highdelay_base=$highdelay_base" VERSION || fail 'Unexpected HighDelay base revision.'
        grep -qxF "highdelay_fix=$highdelay_fix" VERSION || fail 'Unexpected HighDelay fix revision.'
    ) || fail 'Generic-address ZIP provenance or internal checksums do not match.'
    [[ -f $generic_renderer/renderer/$renderer ]] || fail 'Generic-address ZIP is missing the NVK renderer.'
    [[ $(shasum -a 256 "$generic_renderer/renderer/$renderer" | cut -d ' ' -f1) == "$renderer_sha" ]] ||
        fail 'Generic-address NVK renderer digest does not match its pinned provenance.'
    for file in source/BUILD.txt source/source-inputs.txt source/v3-ad106-window.patch source/highdelay-ad106-window.patch; do
        [[ -f $generic_renderer/$file ]] || fail "Generic-address ZIP is missing provenance input: $file"
    done
fi

payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.1" "$payload"
ada="$stage/Hackintosh-cuda-RTX4060Ti-test-v3"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$ada" && shasum -a 256 -c SHA256SUMS >/dev/null)
for file in "$payload"/bin/*; do
    cmp -s "$file" "$ada/bin/${file##*/}" || fail "Ada host ABI input differs: ${file##*/}"
done

# Ampere and Ada use the same packaged NVK. Blackwell keeps its system NVK policy.
cmp -s "$ada/renderer/$renderer" "$payload/targets/sm_86/renderer/$renderer" ||
    fail 'Ada and Ampere must use the same bundled NVK.'
mv "$payload/targets/sm_86/renderer" "$payload/renderer"

profile="$payload/targets/sm_89"
mkdir -p "$profile/bin" "$profile/cuda/kernels"
cp -Pp "$ada/bin/"{libcuda,libcudart,libcublas,libcublasLt}{,_nvk}.dylib \
    "$ada/bin/"libggml-cuda.{dylib,so} "$ada/bin/vector_add" "$profile/bin/"
cp -Rp "$ada/kernels/"{cublas,cublaslt,macuda} "$profile/cuda/kernels/"
cp -p "$ada/kernels/"{vector_add,mmq-few}.sm_89.cubin "$profile/cuda/kernels/"
printf 'bundled\n' > "$profile/renderer-policy"
cp -p "$ada/VERSION" "$profile/VERSION"

if [[ -n $renderer_zip ]]; then
    renderer_source_dir="$payload/renderer/source"
    patch_dir="$renderer_source_dir/nvk/dlss/patches"
    mkdir -p "$patch_dir"
    cp -p "$generic_renderer/source/v3-ad106-window.patch" \
        "$patch_dir/nvk-ad106-generic-windows.patch"
    cp -p "$generic_renderer/source/highdelay-ad106-window.patch" \
        "$patch_dir/highdelay-ad106-window.patch"
    /usr/bin/patch -p1 --fuzz=0 --no-backup-if-mismatch -d "$renderer_source_dir" \
        < "$patch_dir/nvk-ad106-generic-windows.patch" >/dev/null ||
        fail 'The generic-address patch does not apply to the packaged NVK source inputs.'
    cp -p "$generic_renderer/source/BUILD.txt" "$payload/renderer/BUILD.txt"
    cp -p "$generic_renderer/source/source-inputs.txt" "$payload/renderer/source-inputs.txt"
    (
        cd "$renderer_source_dir"
        while read -r digest path; do
            [[ $digest =~ ^[0-9a-f]{64}$ ]] || continue
            [[ -f $path ]] || fail "Missing renderer source input: $path"
            [[ $(shasum -a 256 "$path" | cut -d ' ' -f1) == "$digest" ]] ||
                fail "Renderer source input digest mismatch: $path"
        done < "$payload/renderer/source-inputs.txt"
    ) || fail 'Generic-address renderer source manifest verification failed.'
    cp -p "$generic_renderer/renderer/$renderer" "$payload/renderer/$renderer"
    [[ $(shasum -a 256 "$payload/renderer/$renderer" | cut -d ' ' -f1) == "$renderer_sha" ]] ||
        fail 'Packaged shared NVK renderer changed while staging.'
    nm -gU "$payload/renderer/$renderer" | awk '{print $3}' | LC_ALL=C sort > "$payload/renderer/exports.txt"
    {
        printf 'renderer/libvulkan_nouveau.dylib\n'
        otool -L "$payload/renderer/$renderer" | sed -n '2,$p'
    } > "$payload/renderer/DEPENDENCIES.txt"
    {
        printf 'NVK renderer provenance\n\n'
        printf 'Renderer class: locally built NVK with the generic-address window fix.\n'
        printf 'Renderer source revision: %s\n' "$renderer_source_revision"
        printf 'Renderer source parent: %s\n' "$renderer_parent_revision"
        printf 'HighDelay baseline: %s\n' "$highdelay_base"
        printf 'HighDelay fix: %s\n' "$highdelay_fix"
        printf 'Patched renderer SHA-256: %s\n' "$renderer_sha"
        printf 'Build record: BUILD.txt\n'
        printf 'Source-input manifest SHA-256: %s\n' "$(shasum -a 256 "$payload/renderer/source-inputs.txt" | cut -d ' ' -f1)"
        printf 'Applied source patch: source/nvk/dlss/patches/nvk-ad106-generic-windows.patch\n'
        printf 'Related HighDelay patch: source/nvk/dlss/patches/highdelay-ad106-window.patch\n'
        printf 'Runtime dependency list: DEPENDENCIES.txt\n'
        printf 'License files are preserved under licenses/.\n'
    } > "$payload/renderer/PROVENANCE.txt"
fi

entry=_ZL13mul_mat_q_fewIL9ggml_type12ELi1ELi1ELb0EEvPKcPK4int4PfiiixiixiixibPKi
python3 "$repo/cuda/extract-cubin.py" "$profile/cuda/kernels/mmq-few.sm_89.cubin" \
    --sm sm_89 --entry "$entry" >/dev/null
for sm in sm_86 sm_89 sm_120; do
    target="$payload/targets/$sm"
    python3 "$scripts/verify-backend.py" "$target/bin/libggml-cuda.dylib" "${sm#sm_}"
    for cubin in "$target"/cuda/kernels/vector_add."$sm".cubin \
        "$target"/cuda/kernels/macuda/gemm."$sm".cubin \
        "$target"/cuda/kernels/cublaslt/gemm*."$sm".cubin; do
        python3 "$repo/cuda/extract-cubin.py" "$cubin" --sm "$sm" >/dev/null
    done
done

cp -p "$scripts/"{install.sh,llama-infer,select-target.sh,README.md} "$payload/"
chmod 755 "$payload/"{install.sh,llama-infer}
{
    printf 'version=%s\nlayout=multi-sm-v1\ntargets=sm_86,sm_89,sm_120\n' "$version"
    sed -E '/^(version|layout|targets|base_release|release_commit)=/d' "$payload/VERSION"
    printf 'base_release=v0.2.1\nbase_archive_sha256=%s\n' "$base_sha"
    printf 'sm89_release=rtx4060ti-test-v3\nsm89_archive_sha256=%s\n' "$ada_sha"
    printf 'release_commit=%s\n' "$(git -C "$repo" rev-parse HEAD)"
} > "$stage/VERSION"
mv "$stage/VERSION" "$payload/VERSION"
if [[ -n $renderer_zip ]]; then
    set_renderer_provenance() {
        local version_file=$1
        local temp="$version_file.tmp"
        awk -F= -v source="$renderer_source_revision" -v parent="$renderer_parent_revision" -v digest="$renderer_sha" '
            /^renderer_source_revision=/ { print "renderer_source_revision=" source; seen_source=1; next }
            /^renderer_parent=/ { print "renderer_parent=" parent; seen_parent=1; next }
            /^renderer_sha256=/ { print "renderer_sha256=" digest; seen_digest=1; next }
            { print }
            END {
                if (!seen_source) print "renderer_source_revision=" source
                if (!seen_parent) print "renderer_parent=" parent
                if (!seen_digest) print "renderer_sha256=" digest
            }
        ' "$version_file" > "$temp"
        mv "$temp" "$version_file"
    }
    set_renderer_provenance "$payload/VERSION"
    set_renderer_provenance "$payload/targets/sm_86/VERSION"
    set_renderer_provenance "$payload/targets/sm_89/VERSION"
    [[ $(cat "$payload/targets/sm_120/renderer-policy") == system ]] ||
        fail 'Blackwell renderer policy changed unexpectedly.'
fi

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
