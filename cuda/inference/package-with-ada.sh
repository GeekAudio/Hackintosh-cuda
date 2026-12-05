#!/bin/bash
set -euo pipefail

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $# == 4 ]] ||
    fail 'Usage: package-with-ada.sh <v0.2.1 ZIP> <RTX 4060 Ti v3 ZIP> <vX.Y.Z> <output-directory>'
base_zip=$1
ada_zip=$2
version=$3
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
check_zip() {
    [[ $(shasum -a 256 "$1" | cut -d ' ' -f1) == "$2" ]] || fail "Unexpected ZIP digest: $1"
}
check_zip "$base_zip" "$base_sha"
check_zip "$ada_zip" "$ada_sha"

export COPYFILE_DISABLE=1
stage=$(mktemp -d "$out/.inference-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
ditto -x -k "$base_zip" "$stage"
ditto -x -k "$ada_zip" "$stage"

payload="$stage/$name"
mv "$stage/Hackintosh-cuda-v0.2.1" "$payload"
ada="$stage/Hackintosh-cuda-RTX4060Ti-test-v3"
(cd "$payload" && shasum -a 256 -c SHA256SUMS >/dev/null)
(cd "$ada" && shasum -a 256 -c SHA256SUMS >/dev/null)
for file in "$payload"/bin/*; do
    cmp -s "$file" "$ada/bin/${file##*/}" || fail "Ada host ABI input differs: ${file##*/}"
done

# Ampere and Ada use the same packaged NVK. Blackwell keeps its system NVK policy.
renderer=libvulkan_nouveau.dylib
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
