# 设备全局符号回归测试

[English](README.md)

## 运行包内的图测试

请使用支持 NVK 模块全局变量接口的 Intel macOS SDK，例如内置大模块支持的版本。进入 SDK 根目录后运行以下预编译程序，无需编译器。

```sh
./bin/graph_symbols
./bin/graph_symbols_ptds
./bin/graph_symbol_lifetime ./cuda/kernels/runtime_device_globals.sm_86.nvfatbin
```

前两个程序分别使用两种默认流 ABI，检查由编译器注册的可写全局变量和常量。图复制的偏移和大小均以字节为单位。另一端应使用 CUDA 分配的页锁定主机内存或设备指针。符号注册和相关内存须保留到最后一次执行完成。修改原图会影响后续实例化，修改可执行图只影响该实例后续的启动。

最后一个程序会主动注销模块。即使重新注册后复用了设备地址，旧图也应在前序节点写入前返回错误。要再次使用，请重新绑定原图的符号节点并重新实例化。程序还通过 `cudaGetFuncBySymbol` 解析注册的内核，核对 Driver 模块并用 `cuLaunchKernel` 启动。

在源码仓库中选定兼容渲染器后运行 `make -C cuda test-graph-symbols`。仓库中的 fatbin 由 `runtime_device_globals.cu` 使用 LLVM 21、CUDA 12.9 头文件、nvJitLink 12.9.86 和 nvFatbin 12.9.82 生成。复现时，将 `NVK_SAVE_COMPILE_TEMPS` 设为空目录，在下方编译命令中加入 `-O2`，然后对比生成的 `device.fatbin` 和 `cuda/kernels/runtime_device_globals.sm_86.nvfatbin`。

## 构建 Driver 探针

`device_globals_probe.ptx` 是最小的原生 `sm_86` 模块，含已初始化的可写
`.global`、已初始化的 `.const`，以及读取和更新这些值的内核。
从解压后的 SDK 目录，用 SDK 的 `ptxjit` 和 x86-64 CUDA 12.9
的 `libnvJitLink.so.12` 生成 cubin。

```sh
PTXJIT=/path/to/sdk/bin/ptxjit \
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./tests/device_globals/build_probe.sh /tmp/device_globals.sm_86.cubin
```

构建只验证 PTX 到 cubin 的转换。加载 cubin 并观察设备全局值需要 NVIDIA 显卡，
以及支持模块全局符号重定位的渲染器。

`driver_device_globals.c` 通过 Driver API 直接导入 cubin，解析
`device_globals_probe` 并启动两次。内核报告可写值和常量的初值，再将可写值加一。
按下面的命令链接 SDK、构建主机探针并运行。

```sh
CUDA_SDK_BIN=/path/to/sdk/bin
./tests/device_globals/build_driver_probe.sh \
  "$CUDA_SDK_BIN" /tmp/driver_device_globals
/tmp/driver_device_globals /tmp/device_globals.sm_86.cubin
```

RTX 3080 首次启动返回 `{7, 5, 8}`，第二次返回 `{8, 5, 9}`。
由此可单独检查模块导入、全局变量和常量读取，以及设备值能否跨启动保留，
无需调用 CUDA Runtime 的符号接口。

若渲染器提供 `nvmtl_nvk_cuda_module_global_v1`，为 Driver 探针加上
`--address-api`，测试函数解析前按名称查询、地址和大小查询、部分写入、常量内存拷贝及卸载清理。
使用 `--library-address-api` 可通过 CUDA 12 的
`cuLibraryLoadData`、`cuLibraryGetGlobal` 和 `cuLibraryUnload` 执行相同检查。

`runtime_device_globals.cu` 验证编译器生成的主机注册、符号地址和大小、
带非零偏移的同步及异步拷贝、流顺序和内核访问。按
[SDK 编译指南](../../README.zh-CN.md)配置 CUDA 12.9 头文件、LLVM 和链接工具，
然后使用相同的 SDK 和渲染器构建并运行 Runtime 探针。

```sh
"$CUDA_SDK_BIN/compile-cu-object" -c ./tests/device_globals/runtime_device_globals.cu \
  -o /tmp/runtime_device_globals.o
clang++ /tmp/runtime_device_globals.o -L"$CUDA_SDK_BIN" -lcudart_nvk \
  -Wl,-rpath,"$CUDA_SDK_BIN" -o /tmp/runtime_device_globals
/tmp/runtime_device_globals
```

检查每线程默认流 ABI 时，将 `-D__CUDA_API_PER_THREAD_DEFAULT_STREAM`
加入 CUDA 编译命令。两种模式成功时均会打印以下结果。

```text
PASS device globals: symbol addresses, sizes, sync/async copies, and kernel access
```
