#!/bin/sh
# Differential check for a matched CUDA build and the native b12921 sm_86 FA plugin.
set -eu
if [ "$#" != 2 ]; then
    echo "Usage: $0 CUDA_LIBRARY_DIR libggml-cuda-fa.so" >&2
    exit 2
fi
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
cuda=$(CDPATH='' cd -- "$src/../.." && pwd -P)
lib=$(CDPATH='' cd -- "$1" && pwd -P)
tmp=$(mktemp -d "${TMPDIR:-/tmp}/q4k-check.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT HUP INT TERM
python3 - "$2" "$tmp/reference.cubin" <<'PY'
import hashlib
import pathlib
import re
import struct
import subprocess
import sys

image = pathlib.Path(sys.argv[1]).read_bytes()
layout = subprocess.check_output(['otool', '-l', sys.argv[1]], text=True)
size, offset = re.search(
    r'sectname __nv_fatbin\s+segname __NV_CUDA\s+addr \S+\s+size (0x[\da-fA-F]+)\s+offset (\d+)',
    layout).groups()
pos = int(offset)
end = pos + int(size, 16)
expected = 'd8aa6a0d84a0f0ced87aac51b382035e2eb12d09a290966df271ee588f2b2af1'
while pos + 16 <= end <= len(image):
    limit = pos + 16 + struct.unpack_from('<Q', image, pos + 8)[0]
    entry = pos + 16
    while entry + 16 <= limit <= end:
        _, _, header, length = struct.unpack_from('<HHIQ', image, entry)
        if header < 16 or entry + header + length > limit:
            raise SystemExit('Malformed fatbin entry')
        data = image[entry + header:entry + header + length]
        if hashlib.sha256(data).hexdigest() == expected:
            pathlib.Path(sys.argv[2]).write_bytes(data)
            sys.exit(0)
        entry += header + length
    pos = (limit + 7) & ~7
raise SystemExit('Missing the pinned sm_86 MMVQ image')
PY
clang++ -std=c++17 -O2 -Wall -Wextra -Werror -I"$cuda/include" \
    "$src/q4k_mmv.cpp" -L"$lib" -lcuda_nvk "-Wl,-rpath,$lib" -o "$tmp/check"
export NVK_CUDA_REQUIRE_DEVICE_LOCAL=1 NVK_CUDA_TRACE_GRAPH_UPLOAD=1
export NVK_CUDA_VA_GUARD_RANGE="${NVK_CUDA_VA_GUARD_RANGE:-0x200000000:0x1000000000}"
if ! "$tmp/check" "$tmp/reference.cubin" "$cuda/kernels/inference/q4k_mmv.sm_86.cubin" 2>"$tmp/log"; then
    tail -20 "$tmp/log" >&2
    exit 1
fi
# 32 launches per shape. The sixth shape only uses the original entry.
for pair in 4096:96 12288:32 gate:32; do
    count=$(grep -c "^nvk-cuda graph prepare: q4k_${pair%:*}$" "$tmp/log" || :)
    if [ "$count" != "${pair#*:}" ]; then
        echo "Unexpected dispatch count for $pair ($count)" >&2
        exit 1
    fi
done
echo "PASS Q4_K dispatch, fallback and exact FP32 rows"
