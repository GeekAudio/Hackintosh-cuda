#!/bin/sh
# Exact reference data comes from the locally supplied b12921 sm_86 plugin.
set -eu
if [ "$#" != 2 ]; then
    echo "Usage: $0 CUDA_LIBRARY_DIR libggml-cuda-fa.so" >&2
    exit 2
fi
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
cuda=$(CDPATH='' cd -- "$src/../.." && pwd -P)
lib=$(CDPATH='' cd -- "$1" && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/qwen3-projection.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
python3 - "$2" "$tmp" <<'PY'
import hashlib
import pathlib
import re
import struct
import subprocess
import sys

known = {
    'd8aa6a0d84a0f0ced87aac51b382035e2eb12d09a290966df271ee588f2b2af1': 'mmvq',
    '0e92893a653ed3d7fcab08f4defda2e58dc3b4ff6347d30be370a5ee7a34087a': 'norm',
    '4dfa8c71bed4990798ea55b0569e66d0bf181aeeb1680e2afd36b79cb9b18fec': 'quant',
    'aeac62d8f75132cc791b24b17996534506857c7fa343e79933841cfe35771e71': 'combine',
    'e00c7d9b601a2c2f1993c87a39100cba5d46fb35263116644ef02bf72346cb79': 'arg',
}
data = pathlib.Path(sys.argv[1]).read_bytes()
layout = subprocess.check_output(['otool', '-l', sys.argv[1]], text=True)
size, offset = re.search(
    r'sectname __nv_fatbin\s+segname __NV_CUDA\s+addr \S+\s+size (0x[\da-fA-F]+)\s+offset (\d+)',
    layout).groups()
pos = int(offset)
end = pos + int(size, 16)
while pos + 16 <= end <= len(data):
    limit = pos + 16 + struct.unpack_from('<Q', data, pos + 8)[0]
    entry = pos + 16
    while entry + 16 <= limit <= end:
        _, _, header, length = struct.unpack_from('<HHIQ', data, entry)
        if header < 16 or entry + header + length > limit:
            raise SystemExit('Malformed fatbin entry')
        image = data[entry + header:entry + header + length]
        name = known.pop(hashlib.sha256(image).hexdigest(), None)
        if name:
            pathlib.Path(sys.argv[2], name + '.cubin').write_bytes(image)
        entry += header + length
    pos = (limit + 7) & ~7
if known:
    raise SystemExit('Missing reference images: ' + ', '.join(known.values()))
PY
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$cuda/include" \
    "$src/qwen3_projection.cpp" -L"$lib" -lcuda_nvk "-Wl,-rpath,$lib" -o "$tmp/check"
export NVK_CUDA_REQUIRE_DEVICE_LOCAL=1 NVK_CUDA_TRACE_GRAPH_UPLOAD=1
export NVK_CUDA_VA_GUARD_RANGE="${NVK_CUDA_VA_GUARD_RANGE:-0x200000000:0x1000000000}"
cd "$tmp"
if ! ./check "$cuda/kernels/inference/q4k_mmv.sm_86.cubin" \
             "$cuda/kernels/inference/qwen3_projection.sm_86.cubin" 2>check.log; then
    tail -30 check.log >&2
    exit 1
fi
# Exact counts also guard the alias and unsupported shape fallbacks.
for pair in q6k_4096:2 q6k_12288:1 q8_0_4096:1 qwen3_kv44:1 qwen3_kv64:1 \
            qwen3_norm_q8:1 qwen3_fa2_q8:1 qwen3_fa4_q8:1 qwen3_greedy:1; do
    count=$(grep -c "^nvk-cuda graph prepare: ${pair%:*}$" check.log || :)
    if [ "$count" != "${pair#*:}" ]; then
        echo "Unexpected dispatch count for $pair ($count)" >&2
        exit 1
    fi
done
echo 'PASS specialization and fallback dispatch counts'
