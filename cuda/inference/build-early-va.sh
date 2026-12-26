#!/bin/bash
# Build with the same CUDA driver ABI and deployment target as the bundle.
set -euo pipefail
scripts=$(cd "$(dirname "$0")" && pwd -P)
[[ $# == 2 ]] || { echo "Usage: $0 <profile bin directory> <output dylib>" >&2; exit 2; }
clang -arch x86_64 -mmacosx-version-min=26.0 -std=c11 -O2 -Wall -Wextra -Werror \
    -dynamiclib "$scripts/early-va.c" -L"$1" -lcuda_nvk \
    -Wl,-rpath,@loader_path -Wl,-install_name,@rpath/libnvk-early-va.dylib -o "$2"
codesign --force --sign - "$2"
codesign --verify --strict "$2"
lipo "$2" -verify_arch x86_64
otool -L "$2" | grep -F '@rpath/libcuda_nvk.dylib ' >/dev/null
if otool -L "$2" | grep -q 'libggml-cuda'; then
    echo 'The loader must not link the large CUDA backend directly.' >&2
    exit 1
fi
