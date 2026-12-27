<a id="nvk-backed-cuda-compatibility-sdk-for-intel-macos"></a>
# Intel macOS 的 NVK CUDA SDK 历史指南

[English](SDK-GUIDE.md)

存档开发参考。 范围请见 [实验索引](README.md)。

该项目将LLM级本地推理列为优先事项，包括GPU卸载、正确性和推理通过量，见[推理释放指南](../inference/README.md)和[支持的配置](../INFERENCE-COMPATIBILITY.md),训练和微调不在发布支持范围范围之内，其来源和测试仍然是实验性的。

这个实验 SDK 允许本地 x86-64 macOS 程序调用一个 CUDA - 兼容的 C API , 并在安装的 NVK 驱动器上运行兼容的 NVIDIA `sm_86` cubins。 它用苹果 Clang 建立主机库。 它不是 NVIDIA CUDA 工具包，头文件中的 API 符号并不意味着支持完整 CUDA API。

API范围、硬件证据和现行验证限额见[COMPATIBILITY 时间](SDK-API-VALIDATION.md)。

测试镜像盖 CUDA 图节点除去和可执行儿童替换，实数和复数的Cholesky,以及 PyTorch CUDA 汇编和 cuDNN 发现 cuDNN 9.28.1 兼容库涵盖选定的遗留和后端 C 操作。 PyTorch 2.8 Python 扩展初始化 RTX 3080 执行 CUDA 矢量算术、 元素自动分析、 跨流事件测试、 图回放、 经典 cuBLAS 选择了两个主机线索的矩阵产品和梯度，实数和复数的 LU 解决方案和梯度 SVD 路径和 FP32 cuDNN 进化训练。 使用兼容矩阵检查框架覆盖范围。

<a id="requirements"></a>
## 环境要求

- 运行 macOS 的 Intel x86-64 电脑，已安装 Xcode 命令行工具。
- HighDelay/GeekAudio NVK 驱动及兼容的 NVIDIA 显卡。实测显卡为 RTX 3080 / GA102 `sm_86`。
- 构建时需要 Khronos Vulkan-Headers。默认路径为 `~/Vulkan-Headers/include`，也可通过 `VULKAN_HEADERS` 指定其他目录。
- 包内测试使用预编译的 `sm_86` 设备镜像，运行这些镜像无需安装 CUDA Toolkit。

SDK 在调用进程中优先加载包内的 `renderer/libvulkan_nouveau.dylib`。如果包内没有该文件，则使用 `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`。将 `CUDA_VK_ICD_LIBRARY` 设为动态库的绝对路径，可以覆盖自动选择。Vulkan 实现须能识别 NVIDIA 设备，并支持缓冲区设备地址和 `VK_NVX_binary_import`。

查询 CUDA 模块全局变量地址和按符号复制数据，需要 NVK 提供模块全局变量接口。内置大模块支持的 SDK 包含该接口。自行构建时，可在 HighDelay/nvidia-macos-driver-nvk 的 `ba557f12bf1d53748a5167f1bdc46b970c906e74` 版本上应用[渲染器补丁](../renderer/nvk-module-globals.patch)，然后使用构建出的渲染器运行[设备全局变量回归测试](../tests/device_globals/README.zh-CN.md)。

针对 sm_86，SDK 编译工具会把通用地址与局部内存、线程块共享内存之间的 [PTX `cvta` 转换](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvta) 编译为使用 NVK 地址窗口基址的加减运算。即使实测的系统渲染器未初始化 CUDA 窗口常量，也能正确访问这两类内存。工具不会改写现有 cubin。依赖这些常量的旧镜像需要从 PTX 重新构建。模块全局变量仍需独立的渲染器支持。

运行 `make -C cuda test-generic-address-spaces` 检查内置 cubin。设置 `NVK_CUDA_NVJITLINK` 后，运行 `make -C cuda test-ptx-address-spaces test-nvjitlink-public`，验证 PTX 运行时编译、内存和文件输入的跨模块链接。前两项地址测试各检查 128 个逆序读取的共享内存数值，以及传给另一个设备函数的 128 个局部指针。

<a id="build-and-run"></a>
## 构建和运行

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

默认构建目录为 `cuda/build`，也可通过 `OUT=...` 修改。`probe` 报告检测到的设备。`test` 需要可用的 NVK 驱动和 GPU，会检查向量运算、GEMM、Runtime 启动参数、函数资源、cuBLAS、cuBLASLt、cuDNN、异步内存操作、cuFFT、cuSOLVER、cubin、fatbin 和 PTX 加载，以及 Clang 生成的主机启动代码。各计算库默认从 SDK 的相对路径加载预编译内核。如需从其他目录加载，可设置 `NVK_CUDA_GEMM_CUBIN`、`NVK_CUBLASLT_GEMM_CUBIN`、`NVK_CUDNN_CUBIN`、`NVK_CUFFT_CUBIN`、`NVK_CUSOLVER_CUBIN`（Cholesky）或 `NVK_CUSOLVER_LU_CUBIN`。

<a id="bundle-nvk-for-precompiled-pytorch-modules"></a>
### 为预编译的 PyTorch 模块打包 NVK

在 Intel Mac 上使用 `sm_86` SDK 时，请准备原始 [v0.2.3 压缩包](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.3/Hackintosh-cuda-v0.2.3.zip) 和 [warmup v4 压缩包](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/rtx5060-warmup-test-v4/Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip)。完成 SDK 构建后，在仓库根目录执行以下命令。

```sh
bash cuda/package-sdk.sh --large-cubin-renderer \
  Hackintosh-cuda-v0.2.3.zip Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip
```

该离线选项会校验两个 ZIP，保留 v4 NVK 库的原始签名，并用基础版本和节表补丁还原构建输入。CUDA 库和 GPU 内核来自本次 SDK 构建。生成的归档以 `-nvk-large-cubin.tar.gz` 结尾。省略渲染器选项时，SDK 继续使用系统 NVK。

解压 SDK，进入根目录运行 `python3 tests/sdk_renderer.py`。测试会核对实际加载的库路径，导入含 5,282 个节的模块，并检查 GPU 计算结果、地址空间与上下文事件。已配置 clang 和 `NVK_CUDA_NVJITLINK` 时，可加上 `--external-call --module-globals` 检查跨模块调用与设备符号。PyTorch 和模型的独立准备步骤见 [Qwen3 推理指南](QWEN3-HF-PRETRAINED-ACCEPTANCE.md)。

<a id="api-coverage"></a>
## API 覆盖范围

CUPTI启动活动可通过`libcupti_nvk.dylib`和`libcupti.dylib`别名获得。 SDK 船舶本地活动标题。运行 `make -C cuda test-cupti-activity-gpu` 以检查 Runtime、 Driver 和 Kernel9 与选定 NVK 铸造者的相关性。 [支助CUPTI活动](SDK-API-VALIDATION.md#cupti-launch-activities)

| 库 | 支持子集 |
| --- | --- |
| `libcuda_nvk.dylib` | 设备查询和 UUID, 一个重计的主上下文，一次加一个清晰的上下文，一个当前文本堆叠、 设备及固定主机配置，同步和无同步的复制件，byte memset, PTX /cubin 连接，module/function 查看，以及默认流或清晰流的内核启动。 见 [`cuda_subset.h`](../cuda_subset.h)。 |
| `libcudart_nvk.dylib` | 基本设备、 设备、 定点主机配置、 同步和不同步的复制、 介质、 同步、 APIs 错误、 `cudaLaunchKernelExC` 错误、 `cudaFuncGetAttributes` 和 Clang 生成的已注册的预建库的启动根根。 包括 CUDA 12.9 `cudaDeviceProp` v2 ABI、 选定设备属性、 指针分类、 `VK_EXT_memory_budget` 可用时预算支持的 `cudaMemGetInfo` , 以及 CUDA 图流捕捉和重播。 |
| `libnvrtc_nvk.dylib` | macOS客户端可以用 NVIDIA NVRTC 编译 CUDA C++, 查询其支持的架构，并检索 PTX、 CUBIN、 LTO IR 设备、 日志和降低模板名称。 |
| `libnvJitLink_nvk.dylib` | macOS 客户端可以将单独编译的 GPU 代码与 NVIDIA 12.9 设备链接器连接。 公共库及其工作人员在用户空间运行。 |
| `libnvvm_nvk.dylib` | 公共 NVVM 程序、 模块、 校验、 编译、 结果和诊断 APIs。 默认工人使用Darwin LLVM NVPTX。 设置 `NVK_CUDA_LIBNVVM` 选择 NVIDIA 的 Linux x86-64 编译器。 |
| `libcublas_nvk.dylib` | `cublasSgemm_v2`、`cublasGemmEx`、`cublasSgemmStridedBatched` 和 `cublasGemmStridedBatchedEx` 共用 GEMM 内核。`GemmEx` 支持 FP32、FP16、BF16 输入和 `CUBLAS_COMPUTE_32F`，输出类型与算法组合有限。`cublasStrsmBatched` 支持 FP32 左侧或右侧求解、上三角或下三角矩阵、N/T/C 操作、单位或非单位对角线、设备端指针数组和主机或设备端 `alpha`。图重放时，GPU 在句柄指定的流上读取设备标量。 |
| `libcublasLt_nvk.dylib` | 提供 16 个 cuBLASLt 入口，覆盖句柄、矩阵布局、运算描述符与偏好、启发式查询和 `cublasLtMatmul`。GEMM 支持 FP32、FP16、BF16 和 sm_86 上逐张量缩放的 FP8，使用 FP32 计算，并支持行/列主序、转置及步长分批/广播。FP8 的 BIAS 范围见下文。 |
| `libcudnn_nvk.dylib` | cuDNN 9 遗留 C API 子集，并提供有限的 Backend C 操作图路径，支持批量归一化、卷积、矩阵乘法和逐点运算。卷积支持带独立正步幅的 rank-4/rank-5 FP32、FP16、BF16 数据，以及 OIHW/OHWI 或 OIDHW/ODHWI 滤波器；矩阵乘法支持 rank-2 至 rank-4 张量和广播批次轴。遗留批量归一化支持 rank-4/rank-5 FP32、FP16、BF16 推理、训练和反向，并支持 `CUDNN_BATCHNORM_OPS_BN` BatchNorm Ex 子集。六种激活模式支持 4 至 8 维的 FP32、FP16、BF16 张量。超过 5 维时，空间轴须紧密排列。池化和 Softmax 的数据类型及维度范围见验证记录。图执行计划支持虚拟中间结果、engine/heuristic 选择、工作区和 variant pack。 |
| `libcufft_nvk.dylib` | 已验证范围覆盖 FP32/FP64 rank 1–3 变换、单设备 Xt 计划、调用方工作区和流选择。FP16/BF16 Xt 输入输出存储也已在一张 RTX 3080（`sm_86`）上验证，变换使用 FP32 阶段和蝶形运算。低精度范围仅限单设备，其他 GPU 架构尚无结果。限制和 PyTorch FP16 覆盖见[兼容性矩阵](SDK-API-VALIDATION.zh-CN.md#cufft-low-precision-and-pytorch-fft)。 |
| `libcusolver_nvk.dylib` | 用于打字、 X 和折旧的通用 APIs 的 Real FP32 / FP64 密密库尔斯基和 LU。 LU 支持以可选的 1-based 支流和方解法进行矩形因子化，包括多右侧和 N/T/C 操作。 GPU 测试是 `bin/cusolver_cholesky` 和 `bin/cusolver_lu`。 |
| `libcusparse_nvk.dylib` | 通用的 FP32 / FP64 CSR 和 CSC SpMV 和斜纹- 批次 SpMM、 矩阵和矢量描述符、 host/device 弧和 CUDA 流选择。 运行 `bin/cusparse_spmv` 和 `bin/cusparse_spmm` 以检查硬件路径。 |

多个主机线程可以共享一个主上下文，调用 CUDA Driver 和 Runtime。每个线程的上下文栈支持压入和弹出主上下文及一个显式上下文。线程等待流、事件或上下文同步时，其他主机线程仍可发起 Driver 调用。多个线程在各自绑定同一 CUDA 上下文后，可以共享经典 cuBLAS 句柄。`cuDeviceGetUuid` 返回设备 UUID。Runtime 按需保留并设置主上下文，通常在进程存续期间持有引用，在 `cuCtxSetCurrent(NULL)` 后复用句柄，外部释放导致句柄失效时重新获取。`cuDevicePrimaryCtxRelease_v2` 释放主上下文，`cuCtxDestroy_v2` 销毁显式上下文。主上下文释放最后一个引用后，如果仍是当前上下文，会保持有效直到清除或切换。Driver 和 Runtime 入口解析器在请求 CUDA 12.5 以前的 API 时选择双参数 `cuStreamGetCtx`，从 12.5 起选择三参数 `cuStreamGetCtx_v2`。暂不支持绿色上下文。设备提供 `VK_EXT_memory_budget` 时，`cudaMemGetInfo` 可查询实时显存预算和用量。

显式流上的内核、设备复制和填充操作异步提交到同一条 Vulkan 计算队列。固定主机内存使用一致性分配，可异步传输。可分页内存上传使用后端暂存区，下载在调用返回前完成。流和事件通过 GPU 围栏查询完成状态。固定主机内存分配仅接受文档列出的标志。cuBLAS、cuDNN、cuFFT 和 cuSOLVER 支持选择流。同一上下文中，不同显式流上相邻且相互独立的两个内核可在同一命令缓冲区内重叠执行。后续操作由共享屏障排序。同流操作、事件依赖、默认流和图重放保留顺序。逐内核追踪和每批只提交一个命令时禁用配对。启动前设置 `NVK_CUDA_STREAM_OVERLAP=0` 可做串行对照。实际重叠取决于设备资源和渲染器。

CUDA Graph 支持流捕获、基于事件的分支和汇合、事件记录与等待节点、实例化、兼容更新和异步重放。cuDNN OperationGraph 描述执行计划的张量操作与依赖。`include/` 中的头文件仅覆盖已实现的接口子集。部分卷积支持有限的训练实验。兼容性矩阵记录 cuBLAS、cuBLASLt、cuSPARSE、cuSOLVER、NVRTC 及 PyTorch CUDA 的接口覆盖情况。

遗产和版本 `cuDevicePrimaryCtxReset` 入口清除了主要环境的资源并保存了调用方的 Driver 保留参考文献供发布。 `cudaDeviceReset` 和 `cudaThreadExit` 重新初始化 Runtime 保留按需求排列的活流池分配。 Driver 上下文为当前， Runtime 重置其内部启动状态并保持 Driver 可用资源。 [重置测试和范围](SDK-API-VALIDATION.md#device-reset-and-context-lifetimes) .

CUDA 12.9 每行默认流电话使用所选的流，用于线性存储和投放内存副本、字节填充和内核发布。见 [移交完成规则和测试](SDK-API-VALIDATION.md#per-thread-default-stream-memory-and-launches)。

Driver 和 Runtime 时间段电话读取共享 NVK 队列上记录的 GPU 时间戳。 原始和 CUDA 12.8 版本的入口返回毫秒。 事件创建支持屏蔽同步和禁用时间。 见 [时间测试和限制](SDK-API-VALIDATION.md#cuda-event-timing)。

<a id="compile-cuda-c-at-runtime"></a>
### 运行时编译 CUDA C++

在提取的 SDK 中运行 `bin/cache-nvrtc` 以缓存 NVIDIA NVRTC 12.9.86 及其匹配内建物。 使用 `bin/cache-nvrtc --wheel /path/to/wheel.whl` 进行离线安装。 助手检查方向盘和提取的文件，以锁定 SHA - 256 摘要。 SDK 将一个 Mach-O `libnvrtc.dylib` 和一个 x86-64 工人装船。 每个编译器都从用户缓存中装入原始编译器。可以在 `NVK_CUDA_LIBNVRTC` 和 `NVK_CUDA_NVRTC_BUILTINS` 中选择带有绝对路径的自定义缓存。

通过源和可选头文件到 `nvrtcCreateProgram`, 然后调用 `nvrtcCompileProgram`。 选项 `--gpu-architecture=sm_86` 生成一个可用 `nvrtcGetCUBINSize` 和 `nvrtcGetCUBIN` 并可用 `cuModuleLoadData` 直接装载的镜像。 PTX 使用 `--gpu-architecture=compute_86`。 Driver 使用外部 nvJitLink 将 PTX装入此 GPU。对于 C++ 模板内核，在编译前登记其表达式，并在装入函数前请求降低名称。

从提取的 SDK 中，使用一个兼容的 nvJitLink 库运行本地客户端。 第二个命令需要 Numba 0.59.1 环境描述如下。

```sh
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run
./bin/numba-cuda-python ./tests/numba_nvrtc.py
```

本地客户端来源为 [NVRTC 实例](../tests/nvrtc_compile_run.c)。 要构建客户端，请添加 SDK 包含目录和 `-L"$SDK/bin" -lnvrtc -lcuda` 的链接，以及一个合适的运行时搜索路径。 引用界面在 [NVIDIA NVRTC 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html) 中记录。

<a id="link-separately-compiled-cuda-device-code"></a>
### 单独链接已编译的 CUDA 设备代码

安装 `bin/cache-nvrtc` 和 `bin/cache-nvjitlink` 两个匹配的编译器组件。 每个人接受 `--verify` 进行本地检查，或者接受 `--wheel FILE` 进行离线安装。 SDK 包括 macOS 库和工人。 缓存助手单独安装原 NVIDIA 12.9.86 x86-64 编译器库。

使用 `-dlto` 和 `--relocatable-device-code=true` 将每个 CUDA C++ 翻译器与 NVRTC 翻译器同步。 用 `nvrtcGetLTOIRSize` 和 `nvrtcGetLTOIR` 读取每个二进制处理器。 创建 nvJitLink 处理器，使用 `-lto` 和 `-arch=sm_86` , 然后将这些处理器添加为 `NVJITLINK_INPUT_LTOIR`。 在 `nvJitLinkComplete` 之后，复制连接的 Cubin 和 `nvJitLinkGetLinkedCubin` 并装入 `cuModuleLoadData`。 本地客户端链接到 `-lnvrtc -lnvJitLink -lcuda`。 [NVIDIA nvJitLink 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

从提取的 SDK 中编译两个示例翻译单位，并将其传送到链接器和 GPU 测试。

```sh
./bin/nvrtc_lto --emit-dir ./nvrtc-lto
./bin/nvjitlink_public --lto-dir ./nvrtc-lto
```

要重复 SAXPY 交叉模块检查，使用 NVIDIA 的未修改的 CUDA 样例 v12.9, 下载定点样本并运行下面的命令。 验证器比较了所有 4,096 值。 [NVIDIA jitLto 来源](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

```sh
python3 tests/verify_jit_lto_sample.py /path/to/jitLto.cpp
```

<a id="driver-entry-point-lookup"></a>
### Driver 入口查询

应用程序可以通过 `cuGetProcAddress`、 `cuGetProcAddress_v2` 或 `cudaGetDriverEntryPointByVersion` 的基名、 API 版本和默认流标请求 Driver 函数。 Driver ABI 的四条参数从 CUDA 11.3. 开始。 五个参数表格在初始化前添加了 CUDA 12.0. 查找工程中的查询状态。 普通环境创建根据请求版本选择 3-, 5- 或 4-argument 函数。SM 的亲和和图形共享环境是没有支持的。 单线流标记会选择匹配的启动、 传输和事件入口。 GPU 工作仍然使用一个命令的计算队列。 从 SDK 运行 `bin/driver_proc_address cuda/kernels/vector_add.sm_86.cubin` 来进行查看和加固内核启动。

<a id="context-events-and-stream-callbacks"></a>
### 上下文事件与流回调

`cuCtxRecordEvent(ctx, event)` 记录该上下文此前提交的工作，包括非阻塞流和每线程默认流。事件须在同一上下文中创建。`cuCtxWaitEvent(target, event)` 让目标上下文此后提交的工作等待这次记录，调用它的 CPU 线程无需等待。主上下文与一个显式上下文可以在同一设备上相互等待。两个接口都不会切换当前上下文。重新记录事件不会改变已经建立的等待关系。

只需控制顺序时，使用 `CU_EVENT_DISABLE_TIMING`。计时事件会在共享的 NVK 队列上提交时间戳。当前只有一条队列，不支持跨队列并行执行或绿色上下文。请先结束图捕获，再记录或等待上下文事件。冲突会使相关捕获失效。

需要收到完成状态时，调用 `cuStreamAddCallback` 或 `cudaStreamAddCallback`，标志位填零。请让用户数据在回调结束前保持有效。工作线程可能串行执行不同流的回调。回调中不要调用 CUDA 接口或等待后续 GPU 工作。图捕获期间可以使用不带状态参数的 `cuLaunchHostFunc` 或 `cudaLaunchHostFunc`。

[示例及回归测试](../tests/context_events.c) · [NVIDIA 上下文接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html) · [NVIDIA 流接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__STREAM.html)

<a id="prepare-a-cuda-graph-for-replay"></a>
### 为 CUDA 图重放预先准备命令

将参数结构清零后传给 `cudaGraphInstantiateWithParams` 或 `cuGraphInstantiateWithParams`。如需在实例化时预录命令，请设置上传标志并指定上传流。已有可执行图可以调用 `cudaGraphUpload` 或 `cuGraphUpload`。上传按指定流的顺序进行，可以通过事件或流同步确认完成。上传期间不会执行图中的内核、主机回调、内存分配或释放节点。

```c
cudaGraphInstantiateParams p = {0};
p.flags = cudaGraphInstantiateFlagUpload;
p.uploadStream = stream;
cudaGraphExec_t exec = NULL;
cudaError_t status = cudaGraphInstantiateWithParams(&exec, graph, &p);
if (status == cudaSuccess) {
    status = cudaGraphLaunch(exec, stream);
    cudaGraphExecDestroy(exec);
}
```

失败时检查 `result_out` 和 `errNode_out`（Driver 中为 `hErrNode_out`）。上传只执行一次，`cudaGraphExecGetFlags` 与 `cuGraphExecGetFlags` 不会返回该标志。自动释放和节点优先级标志会保留。当前队列只有优先级零，暂不支持从设备端启动图。

对于主机启动的图，NVK 在每个可复用的命令缓冲区中最多预录 64 个连续内核，保留内核之间的同步屏障。每个子图单独预录。主机节点和复制操作在重放时调度。修改或禁用某个内核后，对应组的预录命令会失效。更新整张图后，旧的预录命令全部失效。两种更新后都可直接重放，也可以再次上传以预录新命令。开启内核跟踪时，每次启动都会重新录制命令，以便分别记录时间戳。

[Driver 图接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__GRAPH.html) · [Runtime 图接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html) · [GPU 测试](../tests/graph_upload.c)

模块和函数配置保持不变时，已上传的内核组会复用校验结果。模块卸载或动态共享内存上限变化后，重放前会重新检查。复制、事件和内存分配节点仍会单独预检。预检失败时，本次启动中排在前面的节点也不会提交。

在解压后的 SDK 根目录执行以下命令，对比普通重放和预上传后的重放。每组对照使用相同的流和缓冲区，交替执行两条路径。CSV 中的时间为每批次内单次启动的平均微秒数。提交耗时包含队列繁忙时的等待，总耗时还包含最后一次流同步。两者均不计入初始化、上传、预热和结果核验。

```sh
./bin/graph_replay_timing ./cuda/kernels/vector_add.sm_86.cubin > replay.csv
```

<a id="pointer-queries-and-synchronous-copies"></a>
### 指针查询与同步复制

`cuCtxGetApiVersion` 可查询有效上下文，传入 NULL 时查询当前上下文。支持的宽指针上下文使用 3020 版 ABI。驱动接口版本由独立的版本查询函数返回。

`cuPointerGetAttributes` 在一次驱动加锁期间批量读取属性。对于 CUDA 未登记的指针，批量查询会把输出清零，单项查询 `cuPointerGetAttribute` 则会报错。锁页内存的主机地址和设备地址可能不同。Driver 将 GPU 别名视为设备复制端点，`cudaPointerGetAttributes` 则报告主机存储并返回两个别名。当前实现不会为外部注册的主机内存提供 GPU 别名。

使用 `RANGE_START_ADDR` 和 `RANGE_SIZE` 查询预留的虚拟地址范围，再通过 `MAPPED`、`MAPPING_BASE_ADDR`、`MAPPING_SIZE` 和 `ACCESS_FLAGS` 检查物理映射与访问权限。存在物理映射时，GPU 仍可能没有访问权限。内存池重新分配同一内存块时，分配标识 `BUFFER_ID` 会变化，底层物理块标识 `MEMORY_BLOCK_ID` 保持不变。

通过 `cuPointerSetAttribute` 将 `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` 设置为无符号整数 1 或 0。启用时会等待该分配上尚未完成的同步复制。显式异步操作仍遵循各自的流语义。暂不支持 Linux P2P 令牌查询。

[Driver 指针接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__UNIFIED.html) · [上下文接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html) · [Runtime 指针接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__UNIFIED.html)

<a id="copies-with-inferred-directions"></a>
### 自动识别复制方向

线性复制可调用 `cuMemcpy(dst, src, bytes)` 或 `cuMemcpyAsync(dst, src, bytes, stream)`。将 CPU 指针先转为 `uintptr_t`，再转为 `CUdeviceptr`。Driver 根据分配记录和主机页面权限判断复制方向。注册为只读的缓冲区可以作为源。可分页内存可能需要 CPU 暂存或等待。

带步幅的复制可将任一端的内存类型设为 `CU_MEMORYTYPE_UNIFIED`，把该端地址写入 `srcDevice` 或 `dstDevice`。行步幅和 X 偏移以字节为单位，所有行都须在有效范围内并具有访问权限。CUDA Graph 捕获时，主机端须使用 CUDA 分配的锁页缓冲区。图节点会保存解析后的复制方向，重放期间须保持缓冲区有效。

本 SDK 能识别自身分配的内存并判断复制方向。GPU 内核访问锁页内存仍需使用 `cuMemHostGetDevicePointer` 返回的设备别名。Driver 和 Runtime 的统一寻址能力属性均返回零。暂不支持托管内存分配和透明迁移。[NVIDIA 内存管理文档](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html)

<a id="cuda-arrays"></a>
### CUDA 数组

使用 `cuArrayCreate` 或 `cudaMallocArray` 分配一维、二维存储。使用 `cuArray3DCreate` 或 `cudaMalloc3DArray` 分配三维、分层或立方体贴图存储。高度为零表示一维，深度为零表示非分层的一维或二维数组。Driver 与 Runtime 在同一 CUDA 上下文中共用数组句柄，每个数组只需调用一次 `cuArrayDestroy` 或 `cudaFreeArray` 释放。

SDK 使用私有设备缓冲区保存紧密排列的数组。支持 1、2 或 4 个等宽通道，类型包括有符号及无符号的 8、16、32 位整数，以及 FP16 和 FP32。分层数组和立方体贴图支持描述符查询与数据传输。暂不支持纹理采样、表面访问、压缩格式及平面格式。

| 接口 | 数组横向偏移 | 复制宽度 |
| --- | --- | --- |
| Driver 一维、二维和三维复制 | 字节 | 字节 |
| Runtime 一维和二维复制 | 字节 | 字节 |
| 涉及数组的 Runtime 三维复制 | 元素 | 元素 |
| 涉及数组的 Driver 和 Runtime 三维批量复制 | 元素 | 元素 |

以字节表示的偏移和宽度必须按完整的数组元素对齐。例如，5 个像素宽的 RGBA8 区域在 `cudaMemcpy2DToArray` 中使用 20 字节，在 `cudaMemcpy3D` 中宽度填 5。`cudaPitchedPtr` 的行步幅始终以字节为单位。图重放期间须保持数组句柄有效。详见[数组回归测试](../tests/cuda_arrays.c)。

<a id="mipmapped-arrays-and-deferred-storage"></a>
### 多级数组与延迟映射

使用 `cuMipmappedArrayCreate` 或 `cudaMallocMipmappedArray` 创建多级数组，通过 `cuMipmappedArrayGetLevel` 或 `cudaGetMipmappedArrayLevel` 获取从零编号的级别句柄。每升一级，非零空间维度减半并向下取整，最小为 1。层数和立方体贴图面数保持不变。SDK 至少分配一级，最长空间轴缩小到 1 后停止。各级句柄归父数组所有。图重放期间须保持父数组有效，使用完毕后通过 `cuMipmappedArrayDestroy` 或 `cudaFreeMipmappedArray` 统一释放。

二维、二维分层和三维数组可使用延迟映射。先查询 `cudaDevAttrDeferredMappingCudaArraySupported`，确认 NVK 渲染器支持稀疏缓冲区绑定。

1. 创建时设置 `cudaArrayDeferredMapping` 或 `CUDA_ARRAY3D_DEFERRED_MAPPING`。独立数组使用 `cudaArrayGetMemoryRequirements` 查询大小和对齐要求，整条多级数组使用 `cudaMipmappedArrayGetMemoryRequirements`。Driver 提供对应的 `cu` 接口。普通分配和单个级别句柄不接受这类查询。
2. 通过 `cuMemCreate` 分配设备物理内存池，类型选用 PINNED，设置 `allocFlags.usage = CU_MEM_CREATE_USAGE_TILE_POOL`。按查询结果指定大小和对齐的池内偏移。未映射时可查询描述符，不能读写数据。
3. 调用 `cuMemMapArrayAsync`，传入独立数组或父数组句柄、通用内存句柄、设备掩码 1 和零标志。同一延迟映射资源在列表中只能出现一次。当前后端会先等待先前的工作完成，再等待 NVK 稀疏绑定的栅栏完成后返回。请勿依赖该调用与计算并行执行。
4. 销毁前使用零句柄和零偏移解除映射。映射成功后，即使调用者释放内存池句柄，物理内存也会保留到解除映射为止。如需稍后重新映射并读取原数据，请保留内存池句柄。

参见[映射测试客户端](../tests/mipmapped_arrays.c)、[Driver 内存接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html)及 [Runtime 内存接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html)。

<a id="sparse-array-tiles"></a>
### 稀疏数组的分块映射

先查询 `cudaDevAttrSparseCudaArraySupported`，再为二维、二维分层或三维数组指定 `cudaArraySparse` 或 `CUDA_ARRAY3D_SPARSE`。稀疏映射和延迟映射只能选一种。独立数组通过 `cudaArrayGetSparseProperties` 查询布局，多级数组通过父句柄调用 `cudaMipmappedArrayGetSparseProperties`。Driver 提供对应的 `cu` 接口。各级句柄用于数据传输。

- 按上节方法分配设备内存池。当前后端每块占 64 KiB。块的尺寸以元素计，映射偏移和范围须按查询到的尺寸对齐。边缘不足一块时仍按整块映射，数据复制须限定在数组的逻辑范围内。
- 使用 `CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL` 时，指定级别和层号。二维数组的 Z 偏移为 0，深度为 1。一次 `cuMemMapArrayAsync` 可以提交同一数组内多个互不重叠的区域。每个区域使用连续的物理页，按 X、Y、Z 顺序排列，X 变化最快。
- 如果 `miptailSize` 非零，从 `miptailFirstLevel` 开始的各级使用 `CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL`。所有层共用一个尾部区域。层号填 0，偏移和大小按页对齐，以字节为单位，范围不能超出尾部。独立数组只要有一个空间维度小于块尺寸，也按尾部映射。

调用会等待 NVK 绑定栅栏完成。捕获和重放前都要映射复制所涉及的全部页。遇到缺页时，该次复制在提交任何数据前就会返回 `CUDA_ERROR_NOT_MAPPED`。销毁父数组前应解除所有区域的映射。参见[稀疏数组测试客户端](../tests/sparse_arrays.c)。

<a id="batched-copies"></a>
### 批量复制

使用 `cuMemcpyBatchAsync` 或 `cudaMemcpyBatchAsync` 提交相互独立的线性复制。`attrsIdxs` 的每个元素指定一组属性的起始位置。首项必须为零，后续索引须严格递增且小于复制总数。例如，13 项复制可通过 `{0, 4, 9}` 分成三组。具有先后依赖的复制须分批提交。

`cuMemcpy3DBatchAsync` 和 `cudaMemcpy3DBatchAsync` 支持指针和数组。两端都是指针时，宽度和行长以字节为单位。涉及数组时，两者以数组元素为单位。两个数组的元素大小必须相同。行长或层高为零时，分别使用复制宽度或高度。三个维度均须为正。请使用非传统默认流。每线程版本会把空流参数映射到当前线程的默认流。

如果源数据由流内先前的操作生成，选择按流顺序读取。源数据的生命周期仅到调用结束时，选择调用期间读取。此模式可能等待流完成，不能用于图捕获。任意顺序模式允许延迟读取，须保留源数据直到操作完成。计算重叠标志仅为提示，当前支持的固定位置缓冲区会忽略位置提示。

SDK 在提交前校验整批请求。单项错误通过 `failIdx` 返回从零开始的索引，整批参数错误返回 `SIZE_MAX`。若提交后发生 GPU 执行错误，之前的操作可能已经入队。[Driver 接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html) · [Runtime 接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html)

<a id="cuda-runtime-launch-configuration-and-function-attributes"></a>
### CUDA Runtime 启动配置和功能属性

`cudaLaunchKernelExC` 在普通的 Runtime 流路径中启动已注册的内核。 它接受一个没有属性或 `cudaLaunchAttributeIgnore` 的配置。 已知的 CUDA 启动属性在无操作值返回 `cudaErrorNotSupported`; 未知的 IDs 和错误的配置返回错误。 集集启动、 程序独立的启动和 CUDA 图表启动没有执行。

`cuFuncGetAttribute` 读取由装入的 CUBIN 元数据和设备限制建立的值。 这包括资源字段和镜像字段，如登记册、 shared/local/constant 字节、 PTX / 二进制版本，以及当资源扫描能够证明它们时的最大线索。 当单个值未建立时，它返回 `CUDA_ERROR_NOT_SUPPORTED`。 Runtime `cudaFuncGetAttributes` 集合多个字段，因此当无法使用所需的字段时它可能失败。对于没有被记录的 ptxas 选项的 cuban, 单个缓存模式查询返回 `CUDA_ERROR_NOT_SUPPORTED` 和 Runtime 字段 `cacheModeCA` 使用 SDK 默认的 0.

<a id="cublaslt"></a>
### cuBLASLt

出口的cuBLASLt API有16入境点：`cublasLtCreate`、`cublasLtDestroy`;`cublasLtMatrixLayoutCreate`、`cublasLtMatrixLayoutDestroy`、`cublasLtMatrixLayoutSetAttribute`、`cublasLtMatrixLayoutGetAttribute`;`cublasLtMatmulDescCreate`、`cublasLtMatmulDescDestroy`、`cublasLtMatmulDescSetAttribute`、`cublasLtMatmulDescGetAttribute`;`cublasLtMatmulPreferenceCreate`、`cublasLtMatmulPreferenceDestroy`、`cublasLtMatmulPreferenceSetAttribute`、`cublasLtMatmulPreferenceGetAttribute`;`cublasLtMatmulAlgoGetHeuristic`和`cublasLtMatmul`。

同类型 GEMM 路径要求 A、B 使用相同的 FP32、FP16 或 BF16 类型；C、D 使用相同的输出类型，该类型须与 A/B 相同或为 FP32。计算采用 FP32，alpha、beta 使用主机标量。矩阵布局支持行主序或列主序、leading dimension 和步长分批；A 或 B 可由单批次或零批次步长进行广播。输出批次不得重叠。C、D 只有在使用同一布局描述符时才能别名；省略 C 描述符时默认使用 D。此路径支持实数的 N/T/C 转置、默认 epilogue、主机指针模式，以及零工作区的一个启发式算法。此路径不支持其他计算/缩放类型、设备指针模式、指针数组/平面批次、额外算法和不支持的偏好模式。已验证的非 FP8 bias 与激活 epilogue 见[API 验证矩阵](SDK-API-VALIDATION.zh-CN.md#cublaslt导出电话和gemm限)；FP8 BIAS 范围见下文。捆绑的 `sm_86` 镜像可通过 `NVK_CUBLASLT_GEMM_CUBIN` 替换。

#### cuBLASLt 逐张量缩放 FP8 矩阵乘法

在 sm_86 上，`cublasLtMatmul` 的 A、B 可使用 E4M3FN 或 E5M2，分别支持设备端
FP32 标量缩放系数（可省略，默认值为 1）；alpha、beta 使用主机标量，C、D
使用相同的 FP32、FP16 或 BF16 类型。默认 epilogue 支持四种 A/B 格式组合。
`CUBLASLT_EPILOGUE_BIAS` 仅支持 E4M3FN×E4M3FN、E4M3FN×E5M2 和 E5M2×E4M3FN，
不支持 E5M2×E5M2。启用 BIAS 时 D 必须为列主序；FP16 输出对应 FP16 bias，
BF16 输出对应 BF16 bias，FP32 输出对应 BF16 bias；默认 bias 类型遵循同一映射。
Bias 是长度为 M 的连续向量，在 N 方向广播；批次步长为 0 时各批次共享，
正值时各批次使用独立向量。FP8 路径不支持其他 epilogue，并要求 `FAST_ACCUM=0`。

解压 SDK 后运行 `bin/cublaslt_fp8_scaled`，或在源码仓库运行
`make -C cuda test-cublaslt-fp8`。
RTX 3080 上，使用 SDK 自带头文件和 NVIDIA CUDA 12.9 官方头文件的回归均通过：
每种头文件配置各覆盖 36 组 GEMM（18 组默认 epilogue、18 组 BIAS），每组包含
直接执行和两次图重放；启发式查询还验证了 E5M2×E5M2 BIAS 与 BIAS 下行主序 D
会被拒绝。详见[API 验证记录](SDK-API-VALIDATION.zh-CN.md#cublaslt-逐张量缩放-fp8-矩阵乘法)。

<a id="cudnn-softmax"></a>
### cuDNN Softmax

`cudnnSoftmaxForward` 和 `cudnnSoftmaxBackward` 支持 4 至 8 维的 FP32、FP16 和 BF16 张量。`CHANNEL` 在每个空间位置沿通道归一化，`INSTANCE` 对每个样本的全部通道和空间位置一起归一化。`FAST` 和 `ACCURATE` 都先减去最大值再取指数，`LOG` 输出对数概率。缩放和累加使用 FP32。

4 维和 5 维张量可使用独立的正步幅，也可在行或深度切片之间留出填充。6 至 8 维张量从第 2 轴到最后一轴的空间维度须紧密排列，长度为 1 的轴除外，通道可以交错存储。原位前向（`x == y`）和原位梯度（`dy == dx`）要求相应描述符相同。输出与输入部分重叠或输出元素之间重叠时，调用会返回错误。

在解包的 SDK 中运行 `./bin/cudnn_rope_dynamic`，验证变长序列、角度表偏移、事件顺序
和原生图更新。下方源码测试目标同时检查固定和动态形状。

在源码仓库运行 `make -C cuda test-cudnn-rope`，或在解包后的 sm_86 SDK 根目录运行
`./bin/cudnn_rope`。测试直接调用 cuDNN Backend，使用 FP32 角度和 FP16 或 BF16 输入，
无需加载 Qwen3 模型。详见[旋转位置编码的张量布局和验证方法](SDK-API-VALIDATION.zh-CN.md#cudnn-backend-旋转位置编码)。

在源码仓库运行 `make -C cuda test-cudnn-softmax`，或在解压后的 SDK 根目录运行 `./bin/cudnn_softmax`。测试会比对 CPU 参考值，检查输出边界、原位梯度、跨流事件和 CUDA Graph 重放。[cuDNN Softmax 接口](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnsoftmaxforward)

<a id="cudnn-activation"></a>
### cuDNN 启动

遗留 BatchNorm 推理和训练支持 rank-4、rank-5 数据张量。推理支持 FP32 数据配 FP32 参数、FP16 数据配 FP32 参数，以及 BF16 数据配 BF16 参数。训练使用设备端批量归约。Spatial 模式按通道分组，Per-activation 模式按通道和空间坐标分组。`cudnnDeriveBNTensorDescriptor` 提供参数形状。训练路径支持可选运行均值和样本方差、可选保存统计量，以及输入和参数梯度的独立混合系数。BatchNorm Ex 接口支持 `CUDNN_BATCHNORM_OPS_BN`，使用零工作区和零保留空间并复用训练内核。`bin/cudnn_batchnorm` 测试覆盖带填充的 rank-4 张量、别名、CPU 有限差分和流间同步。`bin/cudnn_batchnorm_rank5_gpu` 测试覆盖 NCDHW 的 FP32、FP16、BF16 前向、反向和 Ex 调用。[批量归一化覆盖率](SDK-API-VALIDATION.md#cudnn-api-coverage)

`cudnnActivationForward` 和 `cudnnActivationBackward` 支持正步幅的 4 至 8 维 FP32、FP16、BF16 张量，覆盖 Sigmoid、Tanh、ReLU、Clipped ReLU、ELU 和 Swish。6 至 8 维张量的第 2 轴到末轴（从 0 编号）须能按固定步幅展平，允许通道交错。Clipped ReLU 使用描述符上限，ELU 使用 alpha，Swish 的 beta 默认为 1。两个接口使用 FP32 进行 alpha/beta 累积，beta 为零时跳过目标读取。布局匹配时支持前向输入输出共用缓冲区和反向 dy 与 dx 共用缓冲区。暂不支持独立的 IDENTITY。`bin/cudnn_activation` 检查四维 NCHW/NHWC、CPU 参考值和有限差分梯度。`bin/cudnn_activation_rank5_gpu` 验证五至八维下的六种模式、两种通道顺序、原位运算以及销毁描述符后两次重放图。`NVK_CUDNN_ACTIVATION_CUBIN` 可指定替代的 sm_86 镜像。

### cuDNN Tensor Transform

`cudnnTransformTensor` 支持 4 至 8 维 FP32、FP16、BF16 张量。源和目标的形状及类型须相同，内存范围不能重叠，正步幅可分别设置。四维、五维、六至八维入口的参数块分别为 80、96、136 字节。`bin/cudnn_transform_tensor`、`bin/cudnn_transform_tensor_rank5_gpu` 和 `bin/cudnn_tensor_utilities` 检查带填充的布局、源数据保留、保护区和 alpha/beta 缩放。`NVK_CUDNN_TRANSFORM_TENSOR_CUBIN` 可指定替代的 sm_86 镜像。

`cudnnTransformTensorEx` 增加 rank-4 和 rank-5 的零填充与裁剪路径，匹配的 FP32、FP16 或 BF16 存储格式均要求 alpha=1、beta=0，同时保留复用 Tensor Transform alpha/beta 路径的 rank-5 无填充调用。rank-5 支持带独立正步幅的 FP32、FP16 和 BF16 D/H/W folding 与 unfolding。`bin/cudnn_transform_tensor_ex` 回归测试覆盖两种 rank、独立步幅、带保护区的三种存储格式混合填充/裁剪和 rank-5 D/H/W folding 与 unfolding，并在写入前拒绝无效调用。

`cudnnScaleTensor` 使用 FP32 主机标量原位缩放 4 至 8 维 FP32、FP16、BF16 张量。`cudnnSetTensor` 按位复制与张量存储类型相同的主机标量。六至八维时，两者共用带步幅的变换内核。`bin/cudnn_tensor_utilities` 检查填充区、分配空间不足、布局重叠以及输入变化后的图重放。

<a id="cudnn-2d-pooling"></a>
### cuDNN 2D 池塘

对于 rank-4 FP32 张量，`cudnnPoolingForward` 和 `cudnnPoolingBackward` 支持最大、 最大确定性和平均粘合，包括或排除于底盘中。 SDK 处理正张量长、 粘贴、 重叠窗口和 alpha/beta 缩放。 `bin/cudnn_pooling` 包件测试将结果与 CPU 参考和检查事件排序和守护进行比较。 使用 `NVK_CUDNN_POOLING_CUBIN` 覆盖内核镜像。

<a id="legacy-convolution-algorithm-queries"></a>
### 遗留式算法查询

v7 前向和后向算法查询返回一个决定因素 FMA 每个方向的候选人，无工作区。它们覆盖已执行 2D 和 3D 遗留的卷土重来路径。 FindEx 可用候选人的时间 GPU 活动并等待基准完成。 FindEx 翻转了来电者提供的目的地 `cudnnConvolutionBackwardBias` 减少每个通道的梯度 FP32 , FP16 和 BF16 数组并支持流捕捉。 `bin/cudnn_graph` 测试这些调用与后端示例所用的描述符相同。

<a id="cudnn-backend-c-operation-graphs"></a>
### cuDNN 后端 C 操作图

后端 C 子集将操作描述符编译为 UID - 链接的依赖性图形，因此调用方可以提供执行命令以外的操作。 支持的节点包括 FP32 / FP16 / BF16 convolution forward/backward-data/backward-filter, FP32 matmul, 批次正常化推理和训练( 前向和后向) , 以及逐点 ADD / MUL / ReLU。革命使用 rank-4 和 rank-5 数据，并有正不重叠的长步，包装 OIHW / OHWI 或 OIDHW / ODHWI 过滤器，FP32 累积，独立的 pre/post 粘贴和从形状推断的组。 后端 API 可以写入 FP16 或 BF16 源的 FP32 输出或梯度。Matmul 接受 2 - 4 FP32 级的 1010、 行或列主轴最后两轴布局，并有积极的进步和可选的音轨，并在主轴上进行批量广播。 实际的 shor 元素跨度和指针范围被检查；拒绝重复输出布局、 不支持的形状、别名和距离外的形状。ADD / MUL / ReLU 通过rank-5 支持 rank-3 产出，不重叠的步进、广播投入和独立申报 FP32、FP16 或 BF16 储存。 Houristic A 和 INSTANT 返回一个已安装的引擎配置(全球指数 0 )。计划报告工作区大小和计算虚拟中间体 UIDs ; 工作区保持对齐的虚拟加速器存储，而需要额外抓痕的操作则不被接受。变量包将外部UIDs地图用于虚拟 UIDs 设备指针和提供工作区。不支持动态形状和只运行的中间计划。

<a id="cudnn-layernorm-and-rmsnorm"></a>
### cuDNN LayerNorm和RMSNorm

后端 C 图 API 支持 LayerNorm 和 RMSNorm 前方的推理和训练。 内核使用 FP32 算术并接受 FP32、 FP16 和 BF16 数据。 训练可以返回 FP32 统计数据。 每个操作都在 cuDNN 处理流上运行，并可以被捕获到 CUDA 图表中。 后向使用所保存的统计数据来计算输入梯度和可选折叠梯度。前向和后向节点可以在一个操作图中共享虚拟统计数据。

使用 `make -C cuda test-cudnn-norm` 或 SDK 的 `bin/cudnn_norm` 来运行后端检查。 SDK 默认会装入捆绑的规范 cubin。 `NVK_CUDNN_NORM_FORWARD_CUBIN` 覆盖镜像路径。 使用 `make -C cuda test-cudnn-norm-backward` 或 `bin/cudnn_norm_backward` 来进行渐变检查。 其镜像覆盖为 `NVK_CUDNN_NORM_BACKWARD_CUBIN`。 [普通化图支持](SDK-API-VALIDATION.md#cudnn-layernorm-and-rmsnorm-forward)

<a id="cudnn-scaled-dot-product-attention"></a>
### cuDNN 缩放点积注意力

`sm_86` SDK 能识别由分数矩阵乘法、标量缩放、展开的逐行 Softmax 和值矩阵乘法组成的静态分组查询推理图，并将其合为一个内核。该路径支持 FP16 和 BF16，键数上限为 4,096，值向量维度上限为 128。分数计算可包含广播加性偏置或左上对齐的因果选择。布尔掩码可能需要 PyTorch 额外生成转换节点。需要对外输出统计量等其他通过校验的图仍使用通用执行路径。参见 [PyTorch 34 组测试](QWEN3-HF-PRETRAINED-ACCEPTANCE.md)。

组合式分组查询注意力可以保留 K 和 V 的原始头数。执行计划会识别两次矩阵乘法之间的 Softmax 描述符，也能识别由逐行归约和逐元素操作组成的 Softmax。GPU 将连续的一组查询头映射到对应的键值头。查询头数须能被键头数和值头数整除，批次、序列长度和矩阵乘法的内积维度须匹配。独立矩阵乘法仍使用常规广播规则。参见 [PyTorch 重放及 Qwen3 验证](QWEN3-HF-PRETRAINED-ACCEPTANCE.md)。

Unified SDPA 的前向计算支持 FP32、FP16 和 BF16 张量，统一用 FP32 累加。它支持连续缓存、分组查询注意力、以设备序列长度控制的 padding、左上或右下对齐的因果掩码和滑动窗口、主机或设备端缩放系数，以及 FP32 softmax 统计量。Backend 反向描述符读取保存的 O 和自然对数 LSE，计算 dQ、dK 和 dV。前向和反向运算均在句柄所选的流上执行，并支持 CUDA Graph 捕获。

在 `sm_86` 上使用 FP8 缓存时，把 E4M3 或 E5M2 缓存池与虚拟输出设为同一类型。后续以 FP32 计算时，用逐点 IDENTITY 将存储值解码为 FP32。运行 `bin/cudnn_sdpa` 可验证分页，运行 `bin/cudnn_fp8_decode` 可验证数值转换。

运行 `bin/cudnn_sdpa_fp8` 可验证 Ampere 上逐张量缩放的 FP8 注意力 Backend。C++ 示例包含缩放因子和最大值张量的声明、缓冲区绑定及 CPU 参考计算。 [示例源码](../tests/cudnn_sdpa_fp8.cpp)

在配有 CUDA 版 PyTorch 的环境下，从解压后的 SDK 根目录运行 `python3 tests/pytorch-toolchain/pytorch_fp8_sdpa.py bin/libcudnn_nvk.dylib --case both`，可用 PyTorch 分配的显存验证同一个公开 Backend 接口。

在 `sm_86` 上，前向推理可以给 K、V 分别启用分页缓存。在 NVIDIA Frontend 中选择 `UNIFIED` 或 `COMPOSITE`，启用 padding mask，绑定 Q 和 KV 长度，然后用 `set_paged_attention_k_table` 或 `set_paged_attention_v_table` 绑定相应的设备端 INT32 页表。用 `set_paged_attention_max_seq_len_kv` 指定逻辑最大 KV 长度。未绑定页表的一侧使用普通连续缓存。

使用 `COMPOSITE` 时，先构建图，调用 `get_workspace_size` 获取所需字节数，在设备上分配工作区后传入 `execute`。CUDA Graph 两次启动之间可以更换页表或逐批长度。在另一条流上更新时，先记录事件，让执行流等待该事件再重放。SDK 中的 `bin/cudnn_matmul_overrides` 和 `bin/cudnn_diagonal_band` 可分别验证矩阵乘法和掩码操作。

从源码运行 `make -C cuda test-cudnn-sdpa`，或运行 SDK 内的 `bin/cudnn_sdpa` 验证 Backend。使用下节的官方头文件参数运行 `make -C cuda test-cudnn-sdpa-frontend`，可验证 NVIDIA Frontend 的前向和反向运算。 [SDPA 接口和实测范围](SDK-API-VALIDATION.zh-CN.md#cudnn-scaled-dot-product-attention-forward)

<a id="using-the-nvidia-cudnn-c-frontend"></a>
### PyTorch FP8 推理

为 PyTorch 2.8 应用 sm_86、缩放矩阵乘法和原生 SDPA 补丁。矩阵乘法从显存读取
每个输入的 FP32 标量系数，使用默认累加方式，可输出 FP32、FP16 或 BF16。
RTX 3080 上的 PyTorch bias 测试已通过：E4M3FN×E4M3FN、E4M3FN×E5M2 和
E5M2×E4M3FN 支持匹配的 FP16 或 BF16 输出与 bias；带 bias 的 FP32 输出、类型不匹配、
FP32 bias、长度错误以及 E5M2×E5M2 仍由框架拒绝。
注意力补丁让稠密 FP8 输入通过 PyTorch 默认的 SDPA 数学后端执行推理。
[构建说明](PYTORCH-TOOLCHAIN.zh-CN.md)

```sh
python3 tests/pytorch-toolchain/pytorch_scaled_mm_fp8.py
python3 tests/pytorch-toolchain/pytorch_native_sdpa.py
python3 tests/pytorch-toolchain/pytorch_fp8_attention_block.py
```

请在已构建上述 CUDA 版 PyTorch 的 Python 环境中运行。最后一个测试串联四个投影、
因果分组查询注意力和残差相加。显式传入缩放张量的 cuDNN Backend 接口另有
[独立的 FP8 测试](../tests/pytorch-toolchain/pytorch_fp8_sdpa.py)。

### 使用 NVIDIA cuDNN C++ 前端

[本地 C++ 示例](../tests/cudnn_frontend.cpp)使用NVIDIA cuDNN 前端 v1.33.0 验证和执行 FP32 Convulation+bias + ReLU, FP16 / BF16 2D 和 3D 前向和梯度，以及 FP32 批次的 matmul+bias + ReLU 计划。 它选择了 macOS Runtime 和 cuDNN 库，它们通过前端的动态载荷界面与应用程序连接。CUDA Runtime和cuDNN版本查询确定了参考ABIs(12.9和9.28.1),支持的特征列在[兼容矩阵](SDK-API-VALIDATION.md)中。它也捕捉了混杂精度变异、偏差ADD、广播MUL和ReLU作为四个CUDA图节点，同一客户还练习`Graph::batchnorm_inference`,使用四维FP32数据输入ReLU和独立的五维FP32数据。它还核查`Graph::batchnorm`训练的前期情况、可选的运行统计数据和`Graph::batchnorm_backward`消耗同一计划中节省的统计数据。

为了从此校验中构建示例，请在正式前端、 cuDNN 和 CUDA ** 包括目录。 CUDA 包含目录需要 CUDA Runtime、 CRT、 CCCL 和 NVRTC 头文件。 另添加一个安装在单独目录中的每个组件的 `-isystem` 参数。

```sh
make -C cuda test-cudnn-frontend \
  CUDNN_FRONTEND_CPPFLAGS="-isystem $FRONTEND_INCLUDE -isystem $CUDNN_INCLUDE -isystem $CUDA_INCLUDE"
```

可移动的 SDK 同一例子 `tests/` . 它的 README 包括独立链接命令。示例使用 CUDA Runtime 设备分配和副本，以及 SDK cuDNN 后端 GPU 执行。

<a id="numba-cuda-on-the-rtx-3080"></a>
### Numba CUDA RTX 3080上

[`tests/numba_cuda.py`](../tests/numba_cuda.py) 练习 Numba 0.59.1 设备阵列和 Driver API 模块与已检入的 `sm_86` 向量加法 cubin 一起启动。 从安装了 Numba 0.59.1 和 NumPy 的孤立的 Python 环境运行

```sh
SDK=/path/to/extracted/sdk
NUMBA_CUDA_DRIVER="$SDK/bin/libcuda_nvk.dylib" \
  NUMBA_ENABLE_CUDASIM=0 python tests/numba_cuda.py
```

预编示例检查设备阵列、 传输、 启动和完成，没有编译器。 要编译 Python 内核，请使用 SDK 启动器，配有 Numba 0.59.1, Darwin LLVM 21.1.8, 配有 NVPTX 和 NVIDIA CUDA 12.9.86 libddevice 和 nvJitLink。 启动器提供每个 Python 进程所需的库布局 Numba。

```sh
export NVK_CUDA_PYTHON=/path/to/venv/bin/python
export NVK_CUDA_LLVM_BIN=/path/to/llvm/bin
export NVK_CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Numba从 Python 函数中释放 LLVM IR。 SDK ' s Mach-O NVVM 适配器将模块传送到本地 LLVM , 用于连接、验证和 PTX 一代。 NVIDIA nvJitLink 将 PTX 转换为 `sm_86` cubin, 安装的 NVK 驱动程序在 RTX 上执行。混合 float32/int32/float64 示例与所有 259 CPU 参考值相匹配，包括校验异常写作和事件完成情况。 [NVVM API](https://docs.nvidia.com/cuda/archive/12.9.1/libnvvm-api/index.html) / [nvJitLink](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

要选择 NVIDIA 原创 CUDA 12.9.86 x86-64 Linux 编译器，设置 `NVK_CUDA_LIBNVVM` 与它绝对的路径。 macOS 工人装载未经修改的库并供应其 C/POSIX 语区 ABI 。汇编选项由供应商汇编者负责。 `compute_86` 输出测试未变 nvJitLink 或 RTX 3080 通过 C 客户端和 Numba . LLVM 在此模式下，工具是可选的。

```sh
export NVK_CUDA_LIBNVVM=/path/to/libnvvm.so
"$SDK/bin/nvvm_vector" --arch compute_86 --expect-target sm_86
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

在 RTX 3080 上，LLVM 和 NVIDIA NVVM 两条路径均通过 259 项混合运算、259 项覆盖至 ±DBL_MAX 的 FP64 正弦计算（最大绝对误差 1.11e−16）和 26 项逐位一致的 `nextafter` 对照，保护值和事件同步均正确。NVIDIA libNVVM 12.9.86 默认输出虚拟目标 `sm_52`。Driver 在导入前验证机器码的物理架构。对于 OSABI 0x33、CUDA ABI 7 的 cubin，Driver 会为旧版 NVK 单独生成一份使用物理架构标记的导入副本。原始二进制及 Driver 查询得到的 PTX 版本保留虚拟架构信息。

### 位置无关的 GPU 函数调用

当目标为 `-arch=sm_86` 时，SDK 的 `ptxjit` 和 nvJitLink 辅助进程默认使用 `-Xptxas=-pic=true`。NVK 可以通过 `.nv.constant4` 中的 64 位地址表解析设备函数调用，保留原始 PTX 的运算精度。调用者显式传入的 nvJitLink PIC 选项优先。对照构建时可设置 `NVK_CUDA_PTXAS_PIC=0` 使用编译器默认值。[NVIDIA ptxas 选项](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html#ptxas-options) · [nvJitLink 选项](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

运行 `make -C cuda test-module-catalog`，在选中的 GPU 上导入 SDK 内核镜像并解析全部入口。验证执行结果时，设置 `NVK_CUDA_NVJITLINK` 后运行 `make -C cuda test-link test-ptx-jit-flags`。独立探针 `driver_link --require-external-call` 特意生成原始类型 58 重定位，需要渲染器支持该类型。应用内嵌的旧 cubin 如含该类重定位，需要搭配兼容渲染器或从设备端源码重新编译。


<a id="link-a-native-host-program"></a>
## 设备内存和单 token 投影

当直接映射的内存位于系统 RAM 时，普通设备分配从 1 MiB 起优先使用显存。
若显存不足，分配器会改用可映射的内存类型重试。小块分配和支持完整 BAR
映射的设备沿用直接映射路径。固定页主机缓冲区和传输暂存区优先使用带缓存的
主机内存。SDK 不修改驱动设置。设置 `NVK_CUDA_TRACE_PLACEMENT=1`
可记录 Vulkan 内存类型和属性。设置 `NVK_CUDA_DEVICE_LOCAL=0`
可恢复原来的分配策略。

在 sm_86 上，符合条件的 FP16 和 BF16 向量 GEMM 由一个线程束计算一个输出。
紧密排列的 FP16 短提示投影会复用共享内存中的分块，按[投影形状](SDK-API-VALIDATION.zh-CN.md)
选择 128 或 256 线程。设置 `NVK_CUBLAS_GEMM_PREFILL_256=0` 保留 128 线程路径，
设置 `NVK_CUBLAS_GEMM_PREFILL=0` 可关闭两种预填充优化。
使用随包镜像和默认设置运行 `bin/cublas_vector_timing --compare-prefill`，
即可在同一进程中交替测量每个形状的 7 组请求。CSV 对照 128 线程基线和自动选择结果。
创建 cuBLAS 句柄前设置 `NVK_CUBLAS_GEMM_VECTOR=0` 可与原来的分块路径对比。
FP32 归约顺序发生了变化，结果的低位可能不同。在解压后的 SDK 中分别运行
`bin/device_local_transfers` 和 `bin/cublas_gemm_vector_gpu` 检查正确性。
单独运行 `bin/cublas_vector_timing`，预热后每种形状采集七个样本。
CSV 记录每次矩阵乘法的微秒数，包含按重复次数分摊的流同步开销，
不含内存分配、上传和输出校验。

## 链接本地主机程序

Driver API 声明使用`cuda_subset.h`, Runtime、 cuBLAS、 cuDNN、 cuFFT、 cuSPARSE 和 cuSOLVER 的匹配头文件使用`include/`。 软件包只将应用程序所用的库链接起来。 软件包构建了版本的 `*_nvk.dylib`10 文件以及常规兼容性符号链接，如 `libcuda.dylib`。

```sh
SDK=/path/to/app/SDK
mkdir -p app/bin
clang -I"$SDK/include" app.c \
  -L"$SDK/bin" -lcudart -lcublasLt -lcublas -lcudnn -lcuda \
  -Wl,-rpath,@executable_path/../SDK/bin -o app/bin/app
```

此运行路径示例假设所提取的 SDK 位于 `app/SDK`, 与应用程序 `bin/` 目录相邻。 应用程序和 SDK 可以作为一个文件夹一起移动：库可以解决与 SDK 的 `bin/` 位置相对的 sibling 依赖性和默认内核测试镜像。 只有在 cubain 位于软件包布局之外时才设置明确的内核环境覆盖。

<a id="build-and-use-gpu-images"></a>
## 构建和使用 GPU 镜像

通常路径是用 `cuModuleLoad` 装入一个可兼容的预建 `sm_86` cubin。 对于普通 CUDA 源，有关 Linux 的 CUDA 工具包可以用 `nvcc -arch=sm_86 --cubin ...` 构建设备代码；与 Clang 分别构建 macOS 主机程序。 已检入的测试镜像和建筑来源记录在 [`kernels/README.md`](../kernels/README.md)、 [`kernels/macuda/README.md`](../kernels/macuda/README.md) 和 [`kernels/cudnn/README.md`](CUDNN-KERNELS.md) 中。

发展可选的Clang路线有文件记载：

- [`kernels/compile-cu-sm86-ptx.sh`](../kernels/compile-cu-sm86-ptx.sh) 脚本使用 Clang/LLVM 构建，并使用 NVPTX 支持来将选定的 `.cu` 设备源编集为 PTX。 它使用 Clang 的 CUDA 内建物；它不提供 CUDA 头文件、 `libdevice`、 主机汇编、 `ptxas` 或一般 CUDA 工具包行为。 一个单独的 `nvJitLink` 12.9 步骤可以将 PTX 转换为 `sm_86` cubin。 Kernel 特定的重新生成指令在 [`kernels/cudnn/README.md`](CUDNN-KERNELS.md) 中。
- `kernels/README.md` 显示如何根据嵌入的 NVIDIA cubin fatbin箱来编集 Clang CUDA 主机专用 `<<< >>>` 根块。 这将编辑主机启动包；它不会编译设备内核。
- [`kernels/build-cu-app.sh`](../kernels/build-cu-app.sh) 可将单个 `.cu` 构建成 macOS 可执行文件。
  使用 `--rdc` 时，各 `.cu` 独立编译，设备代码经 nvJitLink 链接成一个共享的
  `sm_86` 镜像。运行时用同一个模块注册所有翻译单元中的主机入口和设备变量。
  需要 LLVM NVPTX、支持旧版 CUDA 注册 ABI 的 Clang、Python 3，以及通过
  `NVK_CUDA_NVJITLINK` 和 `NVK_CUDA_NVFATBIN` 指定的 NVIDIA 库。

从解压后的 SDK 根目录可以构建并运行跨文件调用示例。

```sh
./cuda/kernels/build-cu-app.sh --rdc ./cuda-rdc-demo \
  tests/cuda-rdc/main.cu tests/cuda-rdc/provider.cu tests/cuda-rdc/device.cu
./cuda-rdc-demo
```

Driver 从文件或内存装入fatbin桶。 编译器的 v1 主机包装器也使用 Driver 内存装入和 Runtime 注册。 fatbin桶可以包含普通、 raw-LZ4 或 Z标准压缩条目。 装载器更喜欢 `sm_86` cubin, 并可以返回兼容 PTX。 Runtime 注册器拥有所选镜像，并在当前上下文中先加载。

可选 PTX 装入时使用 `libcuda_nvk.dylib` 旁边的 `ptxjit` 辅助器。 设置 `NVK_CUDA_NVJITLINK` 用于兼容的 x86-64 Linux `libnvJitLink.so.12`。 辅助器运行离线，目标 `sm_86` 并限制于 PTX 的 64 MiB、 输出 Cubin 和 60 秒的 256 MiB。 Driver 和 Runtime 库负载和 `cuModuleLoadDataEx` 将调试和线信息选项作为 nvJitLink `-g` 和 `-lineinfo`。对于 PTX 输入，`cuLinkCreate` 接受 `CU_JIT_GENERATE_DEBUG_INFO` 和 `CU_JIT_MAX_REGISTERS`, 以 `-g` 和 `-maxrregcount` 的形式转发。 PTX 模块装载器和 Driver / Runtime 库装载器也接受注册限制。 nvJitLink 应用其特定架构的最低登记允许。 CUDA 12.9 将线程信息作为编译器选项。 原始 cubin 保存其调试记录。 NVK 导入视图跳过针对不可装入的 NVIDIA 行表的迁移。使用 `make -C cuda test-ptx-jit-flags` 以这些选项装入并运行已编译的内核。 `cuModuleLoadDataEx` 也支持诊断日志缓冲和动词记录。 Driver 链接器通过 `cuLinkAddData` 和 `cuLinkAddFile` 接受 PTX 和 cubin 输入。 在用 `cuLinkDestroy` 释放状态前先装入链接镜像。

`cuLibraryLoadData` 和 `cuLibraryLoadFromFile` 接受相同的支持代码格式，而不使用当前上下文。 `CUlibrary` 拥有导入的模块。 `cuLibraryGetKernel` 返回一个库拥有的控件，`cuKernelGetFunction` 将它解析为当前上下文中的函数。 默认加载模式是 `LAZY`。 在使用 Driver 装入 APIs 以将库导入现有和新建的背景之前先设置 `CUDA_MODULE_LOADING=EAGER`。使用 [Driver 库设置](../tests/driver_library.c) 公共模式运行两种模式。

重建可选的 PTX 测试镜像并运行两个装载路径：

```sh
cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu cuda/kernels/vector_add.clang.ptx
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

<a id="hardware-validation"></a>
复现 `pooling_f32`、`resample_f32` 和 `resample3d_f32` 使用 Apple clang 21.0.0（clang-2100.1.1.101）、MacPorts `llvm-22` 22.1.8 revision 1 的 NVPTX 后端及 nvJitLink 12.9.86。为 `cuda/kernels/cudnn/rebuild-pooling-f32.sh` 设置 `CLANG`、`LLC`、`PTXJIT` 和 `NVJITLINK`，分别传入 `pooling`、`resample` 或 `resample3d`。脚本逐一核对 PTX 和 cubin 的 SHA-256。若 MacPorts 安装位置经过迁移，可在 `llc` 的包装脚本内设置它的动态库搜索路径，让 JIT 工具继续使用自身的依赖库。 [固定版本的 MacPorts 配方](https://github.com/macports/macports-ports/blob/23b6d120ee1cd8d3e4123e58310ee8e778602347/lang/llvm-22/Portfile)

## 硬件验证

在Intel x86-64 macOS 26.7.4 和 RTX 3080 (`sm_86`) 中，记录到的Driver API 和 Runtime 向量加法检查通过于 1, 64, 65, 和 4099 元素。Driver API 也通过这些长度，内装了ELF cubin、未压缩的 cubin Fatbin 和 Clang 生成的 PTX。导入的 GEMM 与 CPU 参考值完全吻合，所有四个转接配对都吻合。Runtime加上cuBLAS SGEMM通过了9对N/T/C和bounds/error检查；`cublasGemmEx`通过了FP32、FP16和BF16 input/output结合了保护性产出。cuDNN 9转发了3个CPU参考比较及其negative/error检查，并与官方cuDNN 9.28.1头文件进行了汇编。向后数据和后过滤器`ALGO_1`分别通过了两个形状，而CPU参考值又与官方头文件发生了最大错误0,。这些案例包括batch/grouping、过滤器翻转、带有NAN初始输出的β-零、斜坡、铺垫和放大。1x1 FP32变迁在4个样本中学习 y = 3x。训练损失在25 GPU重更新后每3次都达到零。主机计算了损失和输出梯度。Clang产生的主机启动根通过65元素。

cuDNN 后端 C 路径已根据官方程序编译 cuDNN 9.28.1.4 头文件和通过 RTX 3080 硬件检查：一种摇摆的变速 广播偏差 ADD → ReLU 图表匹配 CPU 参考文献 90 通过超速 A 和清晰的引擎索引输出 0. 独立的后向数据( 32 和后向过滤器( 54 匹配的图表 CPU 引用。 Matmul 检查覆盖的独立级别 2 ( 4 产出),级别 3 与分批广播， transposed/pitched 输入和投影输出 8 产出),级别 3 分批输出 12 产出)和等级 4 之后是偏置， ReLU ( 24 输出， 11 负检查拒绝形状和计算类型错配、非零平面、尺寸过低 input/output 在写前别名、 算术溢出、 无效的指针区域，并校对输出批次。 Guards、 虚拟中间线、 工作区、 洗牌 UIDs ,并且检查了无部分写法的验证。 NVIDIA cuDNN 前端 v1.33.0 客户同时执行 convolution+bias+ ReLU ( 24 和分批的 matmul+bias+ ReLU ( 18 输出， 9 (c) 与独立实体(独立实体)相对应。 FP32 CPU 引用，最大绝对错误 0 使用 512 工作区字节。 cuBLAS `GemmEx` 支持有记录的混合输入存储类型 FP32 累积，和 cuDNN 支持 matmul FP32 仅此；两条路径都重复使用共享的 Macuda GEMM 库宾，这些是分开的 CPU - 参考检查，不是交叉... API 精确度测试。

Runtime头文件宣布 CUDA 12.9 x86-64 `cudaDeviceProp` v2布局( 1032 字节，8-byte对齐); ABI已编译时间 size/offset 声明。 RTX 3080, SM 计数来自 Vulkan `VK_NV_shader_sm_builtins` ( 68 SMs) 和 PCI Bus-ID 查勘 0. 如果 Vulkan SM - 计数属性不可用，Driver 属性不支持，Runtime `multiProcessorCount` 仍为零。与行卫兵一起通过 pitched 分配和 2D 行印检查。 设备通过 Vulkan `VK_EXT_memory_budget` 进行实时 free/total 内存报告；没有扩展的装置上无法使用 `cudaMemGetInfo`。 也进行了上下文 push/pop、 `cuDeviceGetUuid`、 上下文 IDs、 GetDevice、 duplicate/destroy 处理。 CUDA 图重播测试将捆绑的向量加法的 cubin 作为参数。 兼容性矩阵列出了支持的节点和操作。

函数资源探测器检查了 RTX 3080 `sm_86` 测试镜像上的元数据属性。 矢量内核报告 12 登记每线、 380 常数字节、 0 静态 shared/local 字节和 1,024-thread 最大值。 链接的 NVIDIA - 混为正弦的输入报告 44 登记、 500 常数字节、 40-byte 每行堆占用和 1,024-thread 最大值。Numba 的本地阵列探测器报告 4,000 和 8,000 的 int32 和 float64 长度 1,000. 的本地字节。 这些数值是 cubin/backend 证据；尚未为每个镜像或属性确定本地 NVIDIA - 驱动对等值。

llama.cpp b12921 CUDA 为本地端构建后端 x86_64 macOS 与全部 152 翻译单位 sm_86 配置。 `llama-bench` 列举 RTX 3080 改为 `CUDA0` 。与主机适配器 Vulkan 分配限额， `llama-completion` 全部生成文本 37 Qwen3-8B Q4_K_M 硬件检查也覆盖 FP32 SCALE , SOFT_MAX ,引信 RMS_NORM 有重量，有单吨 Q4_K 矩阵矢量乘法。 [构建和测试后端](../tests/ggml-graph/README.md) · [数值结果和模型状态](SDK-API-VALIDATION.md#evidence-and-how-to-verify)

这个无序的模具套房穿过了HtoD D和DtoH `vector_add` 内核、 无法对接的字节填充、 订购、 可调阅的副本、 边框和保护值检查，并在工作排队时解密封记。 ABI 对照 NVIDIA CUDA 12.9 头文件已校验 4,194,304 数值和事件顺序 RTX 3080. cuFFT 套件已过 FP32 C2C, R2C, 和 C2R 反对 CPU 奇数甚至长度的引用、批次、 本地加插真实变换、 流选择、 内部指针和保护值。 A 65,536-point 变动- 免疫素变换通过分析阶段比较，反向错误被绑定。 cuFFT 也是建造和运行 NVIDIA CUDA 12.9 Runtime 和 cuFFT 11.4.1.4 这些检查只覆盖有记录的一维子集。

<a id="package-a-relocatable-sdk"></a>
## 套件可移动 SDK

首先构建，然后将匹配的库、 头文件、 示例、 测试和内核测试镜像包起来

```sh
make -C cuda
cuda/package-sdk.sh --output-dir ./dist
```

用 `--renderer-build-dir <build_nvk.sh-output> --renderer-provenance <validation-report>` 包件测试的制版器。 如果制版器是用一个单独的 Git 检查，请使用 `--renderer-source-dir <driver-checkout>`。 包件员检查已记录的修订版、 源头和硬件测试报告。 提取的 SDK 包括`renderer/` 下的证据。 要将先前测试的 NullMoth 3.1 制版器包含在内，请添加 `--renderer-archive /path/to/nullmoth-nvidia-3.1.tar.gz`。 包件员检查释放档案和提取的库。SDK 仍然使用本地安装的内核驱动程序。 [NullMoth 3.1释放](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1)

该档案包括非同步模仪和cuFFT测试程序、FP32 FFT cubin和重建源头、`bin/clang_host_vector_add`、`bin/make_nvfatbin`、source/header文件、NVIDIA nvFatbin正式测试镜像、Clang生成的`vector_add.clang.ptx`以及cuDNN演化和Softmaxforward/backward cubins和测试。它还包括可选的`kernels/build-cu-app.sh`工作流程。 SDK不包装 LLVM 或 NVIDIA 共享库。

软件包脚本检查固定的 hashes 和 PTX targets/entries , 然后验证Mach-O 结构、 签名、 异常依赖性、 归档路径以及 SHA - 256 显示。 它不建立 SDK 或运行 GPU 测试。 它的肮脏检查覆盖 SDK 输入路径 ; 当输入被修改时使用 `--allow-dirty` 进行清晰标签的本地快照。提取的SDK使用相对库和内核路径，仍然需要安装的 NVK 驱动器和一个支持的 NVIDIA GPU。

<a id="publish-a-validated-sdk-round"></a>
### 发布已验证的 SDK 回合

从驱动器全面退出，维护者部署工作流程在硬件回归和激活后检查成功后呼叫 `bash cuda/push-validated-sdk.sh "$commit" "$active_sdk"`。 脚本检查了活动软件包身份和校验和，然后使用经认证的 GitHub CLI 将承诺的 CUDA 源和所需依赖关系导出到 `GeekAudio/Hackintosh-cude`。 它需要 `hackintosh-cude` 远程程序并核查`main` 修订结果。 `CUDA-Source-Commit` 拖车记录了经验证的来源。中断的推键可以使用相同的承诺和 SDK 目录重新尝试。

在驱动程序检查中编辑 `cuda/HACKINTOSH-CUDE.md` 以更新公共仓库的 root README。 对于仅使用文档的更新，将子文件作为第三个参数传递给您，同时保留已验证的 SDK 承诺和活动的软件包目录。
