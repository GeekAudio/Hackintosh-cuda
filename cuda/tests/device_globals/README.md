# Device global symbol regression

[简体中文](README.zh-CN.md)

## Run the packaged graph tests

Use an Intel macOS SDK with the NVK module-global bridge, such as the large-cubin build. From the SDK root, run these prebuilt clients without a compiler.

```sh
./bin/graph_symbols
./bin/graph_symbols_ptds
./bin/graph_symbol_lifetime ./cuda/kernels/runtime_device_globals.sm_86.nvfatbin
```

The first two programs test compiler-registered writable and constant symbols with both default-stream ABIs. Graph copies use byte offsets and sizes. Use CUDA-allocated pinned host memory or a device pointer. Keep the registration and memory alive through the last launch. Graph edits affect future instantiations. Executable edits affect subsequent launches of that executable.

The last program deliberately unregisters the module. A stale copy must fail before earlier nodes write anything, even if re-registration reuses the device address. Rebind the graph's symbol nodes and instantiate it again. The client also resolves a registered kernel with `cudaGetFuncBySymbol`, checks the Driver module and launches through `cuLaunchKernel`.

In a checkout, use `make -C cuda test-graph-symbols` with the compatible renderer selected. The checked-in fatbin comes from `runtime_device_globals.cu` using LLVM 21, CUDA 12.9 headers, nvJitLink 12.9.86 and nvFatbin 12.9.82. To reproduce it, set `NVK_SAVE_COMPILE_TEMPS` to an empty directory and add `-O2` to the compile command below. Compare the resulting `device.fatbin` with `cuda/kernels/runtime_device_globals.sm_86.nvfatbin`.

## Build the Driver probes

`device_globals_probe.ptx` is a minimal native `sm_86` module with an
initialized writable `.global`, an initialized `.const`, and a kernel that
reads and updates them. From the unpacked SDK directory, build its cubin with the SDK's `ptxjit`
helper and an x86-64 CUDA 12.9 `libnvJitLink.so.12`:

```sh
PTXJIT=/path/to/sdk/bin/ptxjit \
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./tests/device_globals/build_probe.sh /tmp/device_globals.sm_86.cubin
```

The build checks the PTX-to-cubin path only. Loading the cubin and observing
its device globals requires an NVIDIA GPU and a renderer with module-global
relocation support.

`driver_device_globals.c` imports that cubin directly through the existing
Driver API, resolves `device_globals_probe`, and launches it twice. The kernel
reports the writable and constant initial values, then increments the
writable value. Build the host probe against the SDK and run it with the cubin:

```sh
CUDA_SDK_BIN=/path/to/sdk/bin
./tests/device_globals/build_driver_probe.sh \
  "$CUDA_SDK_BIN" /tmp/driver_device_globals
/tmp/driver_device_globals /tmp/device_globals.sm_86.cubin
```

The RTX 3080 returned `{7, 5, 8}` on the first launch and `{8, 5, 9}` on
the second. This isolates module import, global/constant use, and persistent
device mutation from the CUDA Runtime symbol APIs.

On a renderer with `nvmtl_nvk_cuda_module_global_v1`, append `--address-api`
to the Driver probe. This tests lookup by name before function resolution,
address and size queries, partial writes, copies from constant memory, and
cleanup when the module unloads.

Use `--library-address-api` to run the same checks through CUDA 12
`cuLibraryLoadData`, `cuLibraryGetGlobal`, and `cuLibraryUnload`.

`runtime_device_globals.cu` checks compiler-generated host registration,
symbol addresses and sizes, synchronous and asynchronous copies with nonzero
offsets, stream ordering, and kernel access. Configure the CUDA 12.9 headers,
LLVM and linking tools as described in the [SDK compiler guide](../../README.md).
Build and run the Runtime probe against the same SDK and renderer:

```sh
"$CUDA_SDK_BIN/compile-cu-object" -c ./tests/device_globals/runtime_device_globals.cu \
  -o /tmp/runtime_device_globals.o
clang++ /tmp/runtime_device_globals.o -L"$CUDA_SDK_BIN" -lcudart_nvk \
  -Wl,-rpath,"$CUDA_SDK_BIN" -o /tmp/runtime_device_globals
/tmp/runtime_device_globals
```

To test the per-thread default stream ABI, add
`-D__CUDA_API_PER_THREAD_DEFAULT_STREAM` to the CUDA compile command. A
successful run in either mode prints:

```text
PASS device globals: symbol addresses, sizes, sync/async copies, and kernel access
```
