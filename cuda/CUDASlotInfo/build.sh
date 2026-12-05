#!/bin/bash
set -eu
cd "$(dirname "$0")"
sdk=$(xcrun --sdk macosx --show-sdk-path)
headers="$sdk/System/Library/Frameworks/Kernel.framework/Headers"
out=build/CUDASlotInfo.kext/Contents
mkdir -p "$out/MacOS"
plutil -lint Info.plist
identifier=$(plutil -extract CFBundleIdentifier raw Info.plist)
version=$(plutil -extract CFBundleVersion raw Info.plist)
cat > build/module.c <<EOF
#include <mach/mach_types.h>
extern kern_return_t _start(kmod_info_t *, void *);
extern kern_return_t _stop(kmod_info_t *, void *);
KMOD_EXPLICIT_DECL($identifier, "$version", _start, _stop)
__private_extern__ kmod_start_func_t *_realmain = 0;
__private_extern__ kmod_stop_func_t *_antimain = 0;
__private_extern__ int _kext_apple_cc = __APPLE_CC__;
EOF
kernel=(-arch x86_64 -mmacosx-version-min=26.5 -isysroot "$sdk" -isystem "$headers"
        -mkernel -DKERNEL -DKERNEL_PRIVATE -fno-builtin -O2 -Wall -Wextra -Werror)
xcrun clang "${kernel[@]}" -c build/module.c -o build/module.o
xcrun clang++ "${kernel[@]}" -std=c++17 -fapple-kext -fno-rtti -fno-exceptions \
    -c CUDASlotInfo.cpp -o build/service.o
xcrun clang++ -arch x86_64 -mmacosx-version-min=26.5 -isysroot "$sdk" -nostdlib \
    -Wl,-kext -lkmod -lkmodc++ build/module.o build/service.o -o "$out/MacOS/CUDASlotInfo"
cp Info.plist "$out/Info.plist"
xcrun clang -arch x86_64 -mmacosx-version-min=26.0 -fobjc-arc -O2 -Wall -Wextra -Werror \
    -framework Foundation -framework IOKit sync.m -o build/cuda-slot-sync
codesign -s - -f build/cuda-slot-sync
if [[ $(id -u) -ne 0 ]]; then
    ./User/make-agent.command build/org.geekaudio.CUDASlotInfo.plist
fi
