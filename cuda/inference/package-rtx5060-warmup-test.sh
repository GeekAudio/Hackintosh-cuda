#!/bin/bash
set -euo pipefail

usage() {
    cat <<'EOF'
Usage:
  package-rtx5060-warmup-test.sh \
    --base-zip Hackintosh-cuda-v0.2.3.zip \
    --renderer libvulkan_nouveau.dylib \
    --renderer-revision <source-revision> \
    --renderer-patch <short-patch-description> \
    --output-dir <directory> \
    [--renderer-license LICENSE.txt] \
    [--backend libggml-cuda.dylib \
     --backend-revision <source-revision> \
     --backend-note <short-build-description>] \
    [--driver libcuda_nvk.dylib --driver-revision <source-revision>] \
    [--cublas libcublas_nvk.dylib --cublas-revision <source-revision>] \
    [--kit-revision 3|4|5]

Creates an overlay test ZIP for a temporary copy of the base release.
Supplying a Driver API dylib adds the shared-memory regression probe.
Use --kit-revision 3 with the Softmax shared-memory backend.
Use --kit-revision 4 with the Softmax backend and the FP16 cuBLAS overlay.
Use --kit-revision 5 for the NullMoth-compatible Driver API overlay.
Pass --renderer-patch none for an unmodified upstream renderer.
EOF
}

base_zip=''
renderer=''
renderer_revision=''
renderer_patch=''
renderer_license=''
output_dir=''
backend=''
backend_revision='not-supplied'
backend_note='not-supplied'
driver=''
driver_revision=''
cublas=''
cublas_revision=''
kit_revision=''

while (($#)); do
    case "$1" in
        --base-zip) (($# >= 2)) || { usage >&2; exit 2; }; base_zip=$2; shift 2 ;;
        --renderer) (($# >= 2)) || { usage >&2; exit 2; }; renderer=$2; shift 2 ;;
        --renderer-revision) (($# >= 2)) || { usage >&2; exit 2; }; renderer_revision=$2; shift 2 ;;
        --renderer-patch) (($# >= 2)) || { usage >&2; exit 2; }; renderer_patch=$2; shift 2 ;;
        --renderer-license) (($# >= 2)) || { usage >&2; exit 2; }; renderer_license=$2; shift 2 ;;
        --output-dir) (($# >= 2)) || { usage >&2; exit 2; }; output_dir=$2; shift 2 ;;
        --backend) (($# >= 2)) || { usage >&2; exit 2; }; backend=$2; shift 2 ;;
        --backend-revision) (($# >= 2)) || { usage >&2; exit 2; }; backend_revision=$2; shift 2 ;;
        --backend-note) (($# >= 2)) || { usage >&2; exit 2; }; backend_note=$2; shift 2 ;;
        --driver) (($# >= 2)) || { usage >&2; exit 2; }; driver=$2; shift 2 ;;
        --driver-revision) (($# >= 2)) || { usage >&2; exit 2; }; driver_revision=$2; shift 2 ;;
        --cublas) (($# >= 2)) || { usage >&2; exit 2; }; cublas=$2; shift 2 ;;
        --cublas-revision) (($# >= 2)) || { usage >&2; exit 2; }; cublas_revision=$2; shift 2 ;;
        --kit-revision) (($# >= 2)) || { usage >&2; exit 2; }; kit_revision=$2; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

[[ -n $base_zip && -n $renderer && -n $renderer_revision && -n $renderer_patch &&
   -n $output_dir ]] || { usage >&2; exit 2; }
if [[ -n $backend && $backend_revision == not-supplied ]]; then
    printf '%s\n' 'Pass --backend-revision when supplying --backend.' >&2
    exit 2
fi
if [[ -n $backend && $backend_note == not-supplied ]]; then
    printf '%s\n' 'Pass --backend-note when supplying --backend.' >&2
    exit 2
fi
if [[ -z $backend && $backend_revision != not-supplied ]]; then
    printf '%s\n' '--backend-revision requires --backend.' >&2
    exit 2
fi
if [[ -z $backend && $backend_note != not-supplied ]]; then
    printf '%s\n' '--backend-note requires --backend.' >&2
    exit 2
fi
if [[ ( -n $driver && -z $driver_revision ) || ( -z $driver && -n $driver_revision ) ]]; then
    printf '%s\n' 'Pass --driver and --driver-revision together.' >&2
    exit 2
fi
if [[ -n $kit_revision && ( $kit_revision != 3 && $kit_revision != 4 && $kit_revision != 5 ) ]]; then
    printf '%s\n' '--kit-revision must be 3, 4, or 5.' >&2
    exit 2
fi
if [[ -n $kit_revision && ( -z $driver || -z $backend ) ]]; then
    printf '%s\n' '--kit-revision requires both a Driver API dylib and a backend.' >&2
    exit 2
fi
if [[ ( -n $cublas || -n $cublas_revision ) && $kit_revision != 4 && $kit_revision != 5 ]] ||
   [[ ( $kit_revision == 4 || $kit_revision == 5 ) && ( -z $cublas || -z $cublas_revision ) ]]; then
    printf '%s\n' '--kit-revision 4 and 5 require --cublas and --cublas-revision.' >&2
    exit 2
fi

for value in "$renderer_revision" "$renderer_patch" "$backend_revision" "$backend_note" "$driver_revision" "$cublas_revision"; do
    [[ $value != *$'\n'* && $value != *$'\r'* ]] || {
        printf '%s\n' 'Provenance values must be single-line text.' >&2
        exit 2
    }
done

base_zip=$(cd "$(dirname "$base_zip")" && printf '%s/%s\n' "$PWD" "$(basename "$base_zip")")
renderer=$(cd "$(dirname "$renderer")" && printf '%s/%s\n' "$PWD" "$(basename "$renderer")")
if [[ -n $backend ]]; then
    backend=$(cd "$(dirname "$backend")" && printf '%s/%s\n' "$PWD" "$(basename "$backend")")
fi
[[ -f $base_zip && -f $renderer ]] || {
    printf '%s\n' 'One or more input files are missing.' >&2
    exit 1
}
[[ -z $renderer_license || -f $renderer_license ]] || {
    printf 'Renderer license not found: %s\n' "$renderer_license" >&2
    exit 1
}
[[ -z $backend || -f $backend ]] || {
    printf 'Backend dylib not found: %s\n' "$backend" >&2
    exit 1
}

base_sha_expected=b797e4ca3791624e2741943ccbe45d50da3d0792bc080b4417bf391030203c9d
base_sha_actual=$(shasum -a 256 "$base_zip" | awk '{print $1}')
[[ $base_sha_actual == "$base_sha_expected" ]] || {
    printf 'Expected the verified v0.2.3 archive SHA-256 %s, got %s\n' \
        "$base_sha_expected" "$base_sha_actual" >&2
    exit 1
}
lipo "$renderer" -verify_arch x86_64 >/dev/null
if [[ -n $backend ]]; then
    lipo "$backend" -verify_arch x86_64 >/dev/null
fi
if [[ -n $cublas ]]; then
    lipo "$cublas" -verify_arch x86_64 >/dev/null
    codesign --verify --strict "$cublas" >/dev/null
fi

mkdir -p "$output_dir"
output_dir=$(cd "$output_dir" && pwd -P)
kit_suffix=''
kit_format=rtx5060-warmup-overlay-v1
if [[ -n $driver ]]; then
    lipo "$driver" -verify_arch x86_64 >/dev/null
    codesign --verify --strict "$driver" >/dev/null
    kit_suffix=-v${kit_revision:-2}
    kit_format=rtx5060-warmup-overlay$kit_suffix
fi
kit_name=Hackintosh-cuda-RTX5060-warmup-test-v0.2.3$kit_suffix
archive_name=Hackintosh-cuda-v0.2.3-RTX5060-warmup-test$kit_suffix.zip
[[ ! -e $output_dir/$archive_name && ! -e $output_dir/$archive_name.sha256 ]] || {
    printf 'Output already exists in %s\n' "$output_dir" >&2
    exit 1
}

stage=$(mktemp -d "$output_dir/.rtx5060-warmup-stage.XXXXXXXX")
trap 'rm -rf -- "$stage"' EXIT
base_root="$stage/base/Hackintosh-cuda-v0.2.3"
kit_root="$stage/$kit_name"
mkdir -p "$stage/base" "$kit_root/renderer" "$kit_root/fixtures" "$kit_root/scripts"
unzip -tq "$base_zip" >/dev/null
unzip -q "$base_zip" -d "$stage/base"
[[ -d $base_root && -f $base_root/VERSION ]] || {
    printf '%s\n' 'The base ZIP has an unexpected top-level layout.' >&2
    exit 1
}
grep -qxF 'version=v0.2.3' "$base_root/VERSION"
grep -qxF 'layout=multi-sm-v1' "$base_root/VERSION"
grep -qxF 'targets=sm_86,sm_89,sm_120' "$base_root/VERSION"
(
    cd "$base_root"
    shasum -a 256 -c SHA256SUMS >/dev/null
    while IFS=$'\t' read -r link target; do
        [[ $(readlink "$link") == "$target" && -f $link ]]
    done < SYMLINKS
)

fixture_sha=$(python3 - "$base_zip" "$kit_root/fixtures" "$kit_revision" <<'PY'
import hashlib
import pathlib
import sys
import zipfile

archive_path = pathlib.Path(sys.argv[1])
destination = pathlib.Path(sys.argv[2])
with zipfile.ZipFile(archive_path) as archive:
    member = "Hackintosh-cuda-v0.2.3/targets/sm_120/bin/libggml-cuda.dylib"
    backend = archive.read(member)
offset = 0x19003D0
size = 10003928
expected = "bc8f1f9713eb1b27631ec4d5b5481a066fc14ae9a828884c72c9e4586ffa6d45"
if sys.argv[3] in {"4", "5"}:
    # Include the six program headers following the legacy section-only fixture.
    size = 10004264
    expected = "50f43840c69ff9e50f7dc007f29fa703bf9587c13773e29407ff37286e163971"
image = backend[offset:offset + size]
if len(image) != size or hashlib.sha256(image).hexdigest() != expected:
    raise SystemExit("The v0.2.3 backend no longer contains the verified RTX 5060 cubin at offset 0x19003d0")
(destination / "failing-image-0x19003d0.cubin").write_bytes(image)
print(expected)
PY
)

cp -p "$renderer" "$kit_root/renderer/libvulkan_nouveau.dylib"
if [[ -n $renderer_license ]]; then
    cp -p "$renderer_license" "$kit_root/renderer/LICENSE.txt"
fi
renderer_input_sha=$(shasum -a 256 "$renderer" | awk '{print $1}')
if ! codesign --verify --strict "$kit_root/renderer/libvulkan_nouveau.dylib" >/dev/null 2>&1; then
    codesign --force --sign - "$kit_root/renderer/libvulkan_nouveau.dylib" >/dev/null
fi
codesign --verify --strict "$kit_root/renderer/libvulkan_nouveau.dylib" >/dev/null
renderer_package_sha=$(shasum -a 256 "$kit_root/renderer/libvulkan_nouveau.dylib" | awk '{print $1}')

backend_input_sha=not-supplied
backend_package_sha=not-supplied
overlay_bin="$kit_root/targets/sm_120/bin"
if [[ -n $backend ]]; then
    mkdir -p "$overlay_bin"
    cp -p "$backend" "$overlay_bin/libggml-cuda.dylib"
    backend_input_sha=$(shasum -a 256 "$backend" | awk '{print $1}')
    if ! codesign --verify --strict "$kit_root/targets/sm_120/bin/libggml-cuda.dylib" >/dev/null 2>&1; then
        codesign --force --sign - "$kit_root/targets/sm_120/bin/libggml-cuda.dylib" >/dev/null
    fi
    codesign --verify --strict "$kit_root/targets/sm_120/bin/libggml-cuda.dylib" >/dev/null
    backend_package_sha=$(shasum -a 256 "$kit_root/targets/sm_120/bin/libggml-cuda.dylib" | awk '{print $1}')
fi

if [[ -n $driver ]]; then
    cuda_source=$(cd "$(dirname "$0")/.." && pwd -P)
    mkdir -p "$overlay_bin"
    cp -p "$driver" "$overlay_bin/libcuda_nvk.dylib"
    xcrun clang -arch x86_64 -std=c11 -O2 -Wall -Wextra -Werror \
        -I"$cuda_source/include" "$cuda_source/tests/device_attributes.c" \
        -L"$overlay_bin" -lcuda_nvk -L"$base_root/targets/sm_120/bin" -lcudart_nvk \
        '-Wl,-rpath,@loader_path' -o "$overlay_bin/device_attributes"
fi
if [[ -n $cublas ]]; then
    cp -p "$cublas" "$overlay_bin/libcublas_nvk.dylib"
    xcrun clang -arch x86_64 -std=c11 -O2 -Wall -Wextra -Werror \
        -I"$cuda_source/include" "$cuda_source/tests/cublas_gemm_batched_ex.c" \
        -L"$overlay_bin" -lcublas_nvk -L"$base_root/targets/sm_120/bin" -lcudart_nvk \
        '-Wl,-rpath,@loader_path' -o "$overlay_bin/cublas_gemm_batched_ex"
    xcrun clang -arch x86_64 -std=c11 -O2 -Wall -Wextra -Werror \
        -I"$cuda_source/include" "$cuda_source/vector_add.c" \
        -L"$overlay_bin" -lcuda_nvk '-Wl,-rpath,@loader_path' -o "$overlay_bin/vector_add"
fi

cp -p "$(dirname "$0")/run-rtx5060-warmup-test.sh" "$kit_root/scripts/"
cp -p "$(dirname "$0")/RTX5060-WARMUP-TEST.md" "$kit_root/README.md"
mkdir -p "$kit_root/source"
if [[ $renderer_patch != none ]]; then
    patch_file="$(dirname "$0")/patches/nvk-large-cubin-sections.patch"
    [[ -f $patch_file ]] || {
        printf 'Source patch not found: %s\n' "$patch_file" >&2
        exit 1
    }
    cp -p "$patch_file" "$kit_root/source/"
fi
if [[ $kit_revision == 3 || $kit_revision == 4 || $kit_revision == 5 ]]; then
    cp -p "$(dirname "$0")/../tests/ggml-graph/sm120-softmax-shared-memory.patch" "$kit_root/source/"
fi
chmod 755 "$kit_root/scripts/run-rtx5060-warmup-test.sh"

base_source_commit=$(sed -n 's/^source_commit=//p' "$base_root/VERSION")
base_payload_manifest_sha=$(shasum -a 256 "$base_root/SHA256SUMS" | awk '{print $1}')
base_symlinks_sha=$(shasum -a 256 "$base_root/SYMLINKS" | awk '{print $1}')
[[ $base_payload_manifest_sha == 43924cb4d5dca1d8bf1c1180be7e4ec2ab295a2b2012a3f54eec5cf483bbd5ef ]] || {
    printf '%s\n' 'The extracted v0.2.3 payload manifest is not the verified public manifest.' >&2
    exit 1
}
[[ $base_symlinks_sha == 120e38fe9e1ff52747eda6a646277a8efe53a7b8c569761e47be36176967e03f ]] || {
    printf '%s\n' 'The extracted v0.2.3 symlink manifest is not the verified public manifest.' >&2
    exit 1
}
{
    printf 'format=%s\n' "$kit_format"
    printf 'base_release=https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3\n'
    printf 'base_archive=Hackintosh-cuda-v0.2.3.zip\n'
    printf 'base_archive_sha256=%s\n' "$base_sha_actual"
    printf 'base_source_commit=%s\n' "$base_source_commit"
    printf 'base_payload_manifest_sha256=%s\n' "$base_payload_manifest_sha"
    printf 'base_symlinks_sha256=%s\n' "$base_symlinks_sha"
    printf 'renderer_source_revision=%s\n' "$renderer_revision"
    printf 'renderer_patch=%s\n' "$renderer_patch"
    printf 'renderer_input_sha256=%s\n' "$renderer_input_sha"
    printf 'renderer_overlay_sha256=%s\n' "$renderer_package_sha"
    printf 'backend=sm_120\n'
    printf 'backend_source_revision=%s\n' "$backend_revision"
    printf 'backend_note=%s\n' "$backend_note"
    printf 'backend_input_sha256=%s\n' "$backend_input_sha"
    printf 'backend_overlay_sha256=%s\n' "$backend_package_sha"
    if [[ -n $driver ]]; then
        printf 'driver_source_revision=%s\n' "$driver_revision"
        printf 'driver_overlay_sha256=%s\n' "$(shasum -a 256 "$overlay_bin/libcuda_nvk.dylib" | awk '{print $1}')"
    fi
    if [[ -n $cublas ]]; then
        printf 'cublas_source_revision=%s\n' "$cublas_revision"
        printf 'cublas_overlay_sha256=%s\n' "$(shasum -a 256 "$overlay_bin/libcublas_nvk.dylib" | awk '{print $1}')"
    fi
    printf 'fixture_source=base-sm_120-backend-offset-0x19003d0-size-%s\n' \
        "$(stat -f '%z' "$kit_root/fixtures/failing-image-0x19003d0.cubin")"
    printf 'fixture_sha256=%s\n' "$fixture_sha"
    if [[ $renderer_patch != none ]]; then
        printf 'renderer_source_patch_sha256=%s\n' "$(shasum -a 256 "$kit_root/source/nvk-large-cubin-sections.patch" | awk '{print $1}')"
    fi
    printf 'hardware_validation=not-performed-by-package-builder\n'
} > "$kit_root/COMPONENTS.txt"

(
    cd "$kit_root"
    find . \( -name '.DS_Store' -o -name '._*' \) -delete
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort > "$stage/manifest-files"
    while IFS= read -r file; do
        shasum -a 256 "${file#./}"
    done < "$stage/manifest-files" > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
(
    cd "$stage"
    zip -q -r -X "$output_dir/$archive_name" "$kit_name"
)
unzip -tq "$output_dir/$archive_name" >/dev/null
(
    cd "$output_dir"
    shasum -a 256 "$archive_name" > "$archive_name.sha256"
)
printf 'Overlay test package: %s\n' "$output_dir/$archive_name"
printf 'SHA-256: %s\n' "$(awk '{print $1}' "$output_dir/$archive_name.sha256")"
