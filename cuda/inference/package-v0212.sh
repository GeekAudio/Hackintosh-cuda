#!/bin/bash
# Reuse the v0.2.11 native ggml plugins and renderers. Rebuild each CUDA stack
# from this checkout. LLAMA_CPP points to the pinned b12921 header tree.
set -euo pipefail
fail() { echo "$*" >&2; exit 1; }
[[ $# == 2 ]] || fail "Usage: package-v0212.sh v0.2.11.zip OUTPUT_DIR"
src=$(cd "$(dirname "$0")" && pwd -P)
cuda=$(cd "$src/.." && pwd -P)
base=$(cd "$(dirname "$1")" && pwd -P)/$(basename "$1")
out=$(cd "$2" && pwd -P)
sha() { shasum -a 256 < "$1" | awk '{print $1}'; }
digest=b8062fac9aceec7822b59363b88e39e90ceaa58854e122bafc669c794abd6006
[[ $(sha "$base") == "$digest" ]] || fail "Expected v0.2.11"
[[ -f ${NVK_CUDA_NVJITLINK:?Set NVK_CUDA_NVJITLINK} && -d ${LLAMA_CPP:?Set LLAMA_CPP} ]] || fail "Missing build input"
commit=$(git -C "$cuda" rev-parse HEAD)
git -C "$cuda" diff --quiet HEAD -- . || fail "Commit CUDA sources before packaging"
tag=v0.2.12
name=Hackintosh-cuda-$tag
[[ ! -e $out/$name.zip && ! -e $out/$name.zip.sha256 ]] || fail "Archive already exists"
export COPYFILE_DISABLE=1 PYTHONDONTWRITEBYTECODE=1
work=$(mktemp -d "$out/.v0212.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
unzip -q "$base" -d "$work"
root="$work/$name"
mv "$work/Hackintosh-cuda-v0.2.11" "$root"
(cd "$root" && shasum -a 256 -c SHA256SUMS >/dev/null)
cp "$src"/{README.md,install.sh,llama-infer,llama-infer-fast,select-target.sh,qwen3-8b} "$root/"
chmod 755 "$root"/{install.sh,llama-infer,llama-infer-fast,qwen3-8b}
for sm in 86 89 120; do
    profile="$root/targets/sm_$sm"
    output="build/v0212/sm_$sm"
    dir="$cuda/$output"
    make -C "$cuda" -j4 OUT="$output" KERNEL_SM="$sm" "$output/libcublas_nvk.dylib" \
        "$output/libcublasLt_nvk.dylib" "$output/ptxjit"
    for lib in cuda cudart cublas cublasLt; do
        file="lib${lib}_nvk.dylib"
        install -m 755 "$dir/$file" "$profile/bin/$file"
        codesign --force --sign - --identifier "org.geekaudio.inference.sm$sm.$lib" "$profile/bin/$file"
    done
    for image in cublas/gemm_vector cublas/gemm_batched_wide cublaslt/gemm_batched_ptrarray cublaslt/gemm; do
        target="$profile/cuda/kernels/$image.sm_$sm.cubin"
        mkdir -p "$(dirname "$target")"
        "$dir/ptxjit" --arch="sm_$sm" "$NVK_CUDA_NVJITLINK" "$cuda/kernels/$image.ptx" "$target"
        python3 - "$cuda/kernels/$image.ptx" "$target" "$sm" "$cuda/kernels/cublaslt" <<'PY'
import re, sys
from pathlib import Path
sys.path.insert(0, sys.argv[4])
from verify_cubin import verify_cubin
src = Path(sys.argv[1]).read_text()
entries = re.findall(r'\.visible\s+\.entry\s+(\w+)\(\s*\.param\s+\.align\s+8\s+\.b8\s+\w+\[(\d+)\]', src)
if not entries or len(entries) != src.count('.visible .entry'):
    raise SystemExit('Unverified device entry')
for entry, size in entries:
    verify_cubin(sys.argv[2], entry, int(size), sm=int(sys.argv[3]))
PY
    done
    for backend in libggml-cuda libggml-cuda-dspark; do
        python3 "$src/verify-backend.py" "$profile/bin/$backend.dylib" "$sm"
    done
    python3 - "$profile" "$commit" <<'PY'
import hashlib, pathlib, subprocess, sys
p = pathlib.Path(sys.argv[1])
manifest = p/'COMPONENTS.txt'
d = dict(line.split('=',1) for line in manifest.read_text().splitlines() if '=' in line)
def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()
def symbols(option, path):
    return set(subprocess.check_output(['nm',option,str(path)],text=True).splitlines())
d.setdefault('backend_source_commit', d['source_commit'])
d['source_commit'] = d['cuda_runtime_source_commit'] = sys.argv[2]
provided = set()
for lib in ('cuda','cudart','cublas','cublasLt'):
    file = p/'bin'/('lib'+lib+'_nvk.dylib')
    provided |= symbols('-gUj',file)
    d[lib+'_sha256'] = digest(file)
    d[lib+'_source_commit'] = sys.argv[2]
if '_nvkCudaReserveInferenceVA' not in provided:
    raise SystemExit('missing VA entry API')
for file in (p/'bin').glob('*.dylib'):
    if file.is_symlink(): continue
    subprocess.run(['codesign','--verify','--strict',file],check=True)
    subprocess.run(['lipo',file,'-verify_arch','x86_64'],check=True)
    missing = {s for s in symbols('-uj',file) if s.startswith(('_cu','_nvkCu','___cuda'))} - provided
    if missing:
        raise SystemExit(f'{file.name} unresolved CUDA symbols: {sorted(missing)}')
for name,image in [('batched_gemm','cublaslt/gemm_batched_ptrarray'),('lt_gemm','cublaslt/gemm'),
                   ('vector_prefill','cublas/gemm_vector'),('wide_gemm','cublas/gemm_batched_wide')]:
    d[name+'_cubin_sha256'] = digest(p/'cuda/kernels'/(image+'.'+p.name+'.cubin'))
d['inference_va_entry']='1'
d['inference_va_entry_source_commit']=sys.argv[2]
d['cuda_graphs']='enabled'
manifest.write_text(''.join(f'{k}={v}\n' for k,v in d.items()))
PY
done
NVK_QWEN_INFERENCE_ENTRY=1 sh "$cuda/tests/ggml-graph/build-qwen3-gguf.sh" \
    "$root/targets/sm_86" "$root" "$LLAMA_CPP" "$root/bin/qwen3-gguf"
(
    cd "$root"
    sed -E '/^(base_release|base_archive_sha256|version|release_commit|inference_va_entry_profile|sm89_runtime_source_commit|source_commit)=/d' VERSION > "$work/base-version"
    cat "$work/base-version" > VERSION
    printf 'version=%s\nrelease_commit=%s\nsource_commit=%s\nbase_release=v0.2.11\nbase_archive_sha256=%s\n' \
        "$tag" "$commit" "$commit" "$digest" >> VERSION
    printf 'sm89_runtime_source_commit=%s\nqwen3_gguf=1\ninference_va_entry_profile=sm_86,sm_89,sm_120\n' "$commit" >> VERSION
    cp "$src/check-startup.sh" tools/
    chmod 755 tools/check-startup.sh
    while IFS=$'\t' read -r file destination; do
        [[ $(readlink "$file") == "$destination" && -f $file ]] || fail "Bad symlink: $file"
    done < SYMLINKS
    find . -type f ! -name SHA256SUMS | LC_ALL=C sort |
        while IFS= read -r file; do shasum -a 256 "${file#./}"; done > SHA256SUMS
    shasum -a 256 -c SHA256SUMS >/dev/null
)
(cd "$work" && zip -q -r -y "$name.zip" "$name" -x '*/.DS_Store' '*/._*' && unzip -tq "$name.zip")
mv "$work/$name.zip" "$out/"
(cd "$out" && shasum -a 256 "$name.zip" | tee "$name.zip.sha256")
