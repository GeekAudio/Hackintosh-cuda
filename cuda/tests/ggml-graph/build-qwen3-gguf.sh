#!/bin/sh
# Build only the host client. Use the matching b12921 headers and runtime.
set -eu
if [ "$#" -ne 4 ]; then
    echo 'usage: build-qwen3-gguf.sh SDK_ROOT INFERENCE_ROOT LLAMA_CPP_ROOT OUTPUT' >&2
    exit 2
fi
sdk=$1
runtime=$2
llama=$3
out=$4
src=$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd -P)
grep -qx 'llama_build_number=12921' "$runtime/VERSION"
grep -qx 'llama_tools_commit=08dc1cea' "$runtime/VERSION"
test -f "$runtime/targets/sm_86/bin/libggml-cuda-fa.so"
test -f "$sdk/bin/libcuda_nvk.dylib"
test -f "$llama/include/llama.h"
(
    cd "$llama"
    shasum -a 256 -c - <<'SUMS'
c959c06ffe64453f92101420bcd152dae5874a7751232b84679bb637322580a0  include/llama.h
d114067f9099c4a0e2bbc0625c676d4894d9cf0ea27168ee072c7de0e71bb51d  ggml/include/ggml-alloc.h
ba99cd56a2e69cd242e5874bcc7bee2a3806109e6ae5008c043407287e380859  ggml/include/ggml-backend.h
316279e004cdeb8e6ef78599acb602bf79a8abdf897fed9fd1914808c1518c6e  ggml/include/ggml-cpu.h
3586de1bc8a934b5c72339e2b6937b0641e8f149b512231e666f67de0736eea2  ggml/include/ggml-opt.h
115de251eb57d796ae73dd7f7bb1ab6551b8002dafc40a74bad1eab33c4f56fc  ggml/include/ggml.h
108cb431b4e2c04e1ff1f1f21a8588a019da7d1f24ceca610d0d1ff0e24769fa  ggml/include/gguf.h
SUMS
)
set --
if [ "${NVK_QWEN_INFERENCE_ENTRY:-0}" = 1 ]; then
    set -- -DNVK_QWEN_INFERENCE_ENTRY -I"$src/../../inference" -I"$src/../../include"
fi
clang++ -O2 -std=c++17 -Wall -Wextra -Werror "$@" \
    -I"$sdk/include" -I"$llama/include" -I"$llama/ggml/include" "$src/qwen3_gguf.cpp" \
    -L"$runtime/bin" -L"$sdk/bin" -lllama -lggml -lggml-base -lcuda_nvk \
    -Wl,-rpath,@loader_path -o "$out"
codesign --force --sign - --identifier org.geekaudio.nvk-cuda.qwen3-gguf "$out"
codesign --verify --strict "$out"
