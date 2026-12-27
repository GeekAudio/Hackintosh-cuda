<a id="cuda-compatibility-status"></a>
# 历史 CUDA SDK API 兼容性与测试记录

[English](SDK-API-VALIDATION.md)

本页为历史开发参考，适用范围见[实验索引](README.md#简体中文)。

公开发布的运行环境支持本地大模型推理。本报告记录开发 SDK 的 API 测试，
包括历史训练实验。正式发布支持范围见[推理兼容性](../INFERENCE-COMPATIBILITY.md#简体中文)。

此实验 SDK 通过项目的 NVK Vulkan 驱动提供有限的 CUDA 兼容接口。
本页记录的硬件证据来自配备 GeForce RTX 3080（`sm_86`）的 Intel x86-64 macOS
26.7.4 环境。其他 macOS 版本、Apple Silicon、其他 GPU 厂商和其他 NVIDIA 架构
均无本页对应的验证结果。

NVIDIA 以 CUDA 10.2 作为最后支持 macOS 目标的 CUDA Toolkit 版本。同时提供 macOS
主机版 Nsight Systems 和 Nsight Compute，以查看报告并分析受支持的远程目标。
本 SDK 在 macOS 工具链上构建主机库，并通过 NVK 运行 CUDA 设备镜像。
[CUDA 10.2 发布说明](https://docs.nvidia.com/cuda/archive/10.2/cuda-toolkit-release-notes/index.html) · [CUDA 13.4 macOS 主机工具](https://developer.nvidia.com/nvidia-cuda-toolkit-13_4_0-developer-tools-mac-hosts)

<a id="implemented-interface"></a>
## 已实现的接口

| 构成部分 | 目前范围 | 限制 |
| --- | --- | --- |
| GPU 和设备镜像 | NVK 导入兼容 CUDA ELF 穿透 `VK_NVX_binary_import` 检查的测试镜像目标 `sm_86` . | 只有 RTX 3080 `sm_86` 路径才经过硬件测试。 此 Vulkan 扩展未被批准，且 Cubain 兼容性是镜像、 NVK 构建和 GPU 所特有。 |
| CUDA Driver API ( `libcuda_nvk.dylib` ) | 设备查询和 UUID, 一个有支持的排程标记加上重计设备主上下文的清晰上下文，当前文字堆叠 push/pop, `cuCtxGetId`, 版本为 Driver / Runtime 查询，通过三个 ABIs 创建普通上下文，都为 `cuStreamGetCtx` ABIs, 元数据支持 `cuFuncGetAttribute`, module/function 查看，内存操作，以及使用 `kernelParams` 的内核启动。明确的流会自动提交；事件跟踪顺序和完成，并可以记录 GPU 时间戳。 报告的 SM 计数来自 Vulkan `VK_NV_shader_sm_builtins` , 如果有的话；支持 PCI bus- ID lookup/roundtrip。 见 [`cuda_subset.h`](../cuda_subset.h)。 | 主机线索可以共享主上下文并同时发布 Driver 调用。 它们保持单独的当前文本堆放和每行默认流。 流、 事件和上下文同步发布 Driver 状态，等待 GPU 栅栏。 一个明确的上下文可以与主上下文同时存在。 函数属性需要支持的 Cubain 元数据和设备限制证据；无法使用的字段返回 `CUDA_ERROR_NOT_SUPPORTED`。如果 Vulkan 无法建立 SM 计数，Driver 属性是无支持的，Runtime `multiProcessorCount` 属性是零。 `cuCtxDestroy_v2` 摧毁了明确的上下文；主上下文标记和发布支持范围 CUDA 7 和 CUDA 11 ABIs。 CUDA 7 标数拒绝一个活动环境，而最后的 CUDA 7 释放则破坏上下文，即使它是当前。CUDA 11 发布让当前上下文保持活动，直到它被清除或切换。 所有流都共享一个硬件队列。 Pinned- host 分配支持默认和可移动的旗帜；映射和写入组合模式没有被执行。 这不是完整的 Driver API。 |
| CUDA Runtime API ( `libcudart_nvk.dylib` ) | 基本设备 selection/query、 装置和定点主机 allocation/free、 同步和非同步副本，包括 2D 列副本、 字节间距、 同步、 错误查询、 已注册的预建fatbin桶的主机启动根、 `cudaLaunchKernelExC` 和 `cudaFuncGetAttributes`。 `cudaGetDeviceProperties_v2` 使用 CUDA 12.9 x86-64 `cudaDeviceProp` ABI (1032 字节、 8-byte 对齐) ; 选定字段被覆盖，包括 Vulkan - 已报告的 SM 计数，没有固定值的字段为 0。选择 `cudaDeviceGetAttribute` 值、 PCI 总线- ID 圆柱、 指针分类和 CUDA Graph抓取状态查询都可以使用。 `cudaMemGetInfo` 查询在显示扩展的装置上以Vulkan 堆积 budget/usage 至 `VK_EXT_memory_budget` 进行。 | Lazy Runtime 初始化保留并设定主上下文；Runtime 引用通常持续到进程寿命期间。 Runtime 在 `cuCtxSetCurrent(NULL)` 之后重新使用留存的控点，如果外部释放使操作无效，则重新获取主上下文。 入点解决者选择 `cuStreamGetCtx` ABI 的两条参数，用于 12.5 之前的CUDA API 版本请求和 12.5 之后的 `cuStreamGetCtx_v2` ABI 的三条参数 ; 绿色环境不支持。`cudaLaunchKernelExC` 不接受属性或 `cudaLaunchAttributeIgnore` ; 其他已知的启动属性返回 `cudaErrorNotSupported` 和未知的 IDs 无效。 Runtime 函数属性以元数据支持的总和 Driver 查询，且当所需的字段无法使用时可能失败。 明确流支持内核、 设备副本、 字节填充、 事件记录、 依赖性等待和完成查询。 可打印 HtoD 使用后端配置；可打印的 DtoH 在返回前完成。 点点名 - 主机传输是无常的。CUDA 图捕获内核，支持非同步副本和填充，以及记录为 CUDA 事件的附属关系。 如果缺少 Vulkan 记忆预算扩展名，`cudaMemGetInfo` 无法使用。 |
| PTX, fatbin桶和小白鼠 | `cuModuleLoad` 接受 Cubin、 Fatbin 和 PTX 文件。 `cuModuleLoadData` 和 `cuModuleLoadDataEx` 接受原始fatbinbin 和 v1 编译器包装。 Runtime 注册使用同一包装器。 支持的条目包括 plain、 raw-LZ4 和 Z标准 sm_86 cubins 以及兼容的 64-bit PTX。 模块和 Driver / Runtime 库 PTX 装入 nvJitLink 前调试和线程信息标记。Driver 链接器、 模块装载器和 Driver / Runtime 库装载器接受 PTX 输入的全线登记限制。 Driver 链接也可以生成调试信息。 CUDA 12.9 将线程信息作为编译器选项处理。 | PTX JIT 需要侧车 `ptxjit` 助手和一个兼容的 x86-64 Linux `libnvJitLink.so.12`。 限值是 64 MiB PTX、 256 MB 输出和 60 秒。 原始 cubins 保存调试记录。 NVK 导入视图跳过不可装入的 NVIDIA 线表的重新定位。 RTX 3080 测试运行 JIT 内核，通过 Driver 和 Runtime 进行调试和线信息。 调试器整合仍然打开。Fatbin LTO-IR和每次进入PTXAS选项不属于这一覆盖范围。见[编译器支持](../kernels/README.md)。 |
| CUDA C++ 编译 | macOS 应用构建器使用 Clang、LLVM NVPTX、nvJitLink 和 nvFatbin 生成可执行文件。`--rdc` 模式会独立编译多个翻译单元，再链接为同一个 sm_86 镜像。 | RTX 3080 测试覆盖跨文件的设备函数调用、同名内部内核、设备符号初值、共享全局变量和常量，以及跨流事件同步。 [RDC 测试](../tests/cuda-rdc/) |
| 连接 / nvJitLink 的设备 | macOS 客户端使用 CUDA 12.9 nvJitLink ABI 将单独编译的输入链接。 NVIDIA x86-64 原始链接器显示设备连接时间优化。 其输出 Cubain 可经由 CUDA Driver API 装入。 | 需要用户缓存中的 NVIDIA 12.9.86 链接。其他标题版本 ABIs 和输入格式需要单独覆盖。 |
| NVVM和Numba | Mach-O NVVM API 接收热心和懒惰的IR模块，进行校验，并返回 PTX 和通过公众的 C ABI 进行诊断。 Numba 0.59.1 使用此路径根据需要编译 `@cuda.jit` 设备代码。 | 选择Darwin LLVM 21 和 NVPTX 或 NVIDIA 原 Linux x86-64 libNVVM 12.9.86 , 由孤立的 ELF 工人完成。 两人都为 RTX 3080. 编译了一个 Python 内核。 双方都接受外部 NVIDIA libdevice。 Python 源的执行也需要外部 nvJitLink。 CUDA C++ 编集使用单独的 NVRTC 库。 其他 Python 框架需要单独验证。 |
| PyTorch CUDA（FP8 推理子集） | PyTorch 2.8 的 Darwin 补丁将逐张量 `torch._scaled_mm` 调用接入 NVK cuBLASLt，并启用 PyTorch 默认分派器中的稠密 FP8 SDPA。RTX 3080 测试覆盖 18 组无 bias、12 组有 bias 的缩放矩阵乘法比对，更新缩放值的两次图重放、更新 bias 的两次图重放、KV 长度 1,024 的五种 SDPA 类型，以及三个合成注意力块。 | 这是有限的推理子集。FP8 bias 仅支持下文列出的三种 A/B 格式组合，并要求 FP16 或 BF16 的输出与 bias 类型匹配。SDPA 测试没有强制指定后端；分析器记录了补丁中的数学后端。注意力块是合成用例，并非完整模型。显式 cuDNN Backend 缩放/反缩放图是独立的 C API 路径。 |
| cuBLAS 兼容库（`libcublas_nvk.dylib`） | 直接、步长分批和指针表分批 GEMM 接受主机或设备标量，提供标准和 64 位入口。分组 GEMM 使用主机缩放系数数组。FP32 分批三角求解使用设备指针表，支持左侧或右侧、上三角或下三角、N/T/C 和单位或非单位对角线。 | 下方各 GEMM 小节列出已验证的数据类型、运算精度和显卡。 |
| cuBLASLt 兼容库（`libcublasLt_nvk.dylib`） | 句柄、矩阵布局、运算描述符、启发式算法选择和矩阵乘法。 | RTX 3080 上已验证 FP32、FP16、BF16 和逐张量缩放 FP8 矩阵乘法。FP8 回归使用 SDK 自带头文件及 NVIDIA CUDA 12.9 头文件均通过；每种头文件配置覆盖 18 组默认 epilogue 和 18 组 BIAS，每组均直接执行并重放两次 CUDA Graph。BIAS 仅支持下文列出的格式组合；需设 `FAST_ACCUM=0`。 |
| cuDNN 兼容库（`libcudnn_nvk.dylib`） | cuDNN 9 遗留 C API 子集支持 FP32/FP16/BF16 卷积前向、反向数据、反向滤波器和反向偏置，并提供 v7 算法查询及 Find/FindEx 计时；支持 4 至 8 维 FP32/FP16/BF16 Softmax 前向和反向，4 至 8 维张量的六种激活模式及填充、缩放和变换，FP32/FP16/BF16 二维和三维池化前向及反向，以及 rank-4/rank-5 FP32/FP16/BF16 批量归一化推理、训练和反向，包含 `CUDNN_BATCHNORM_OPS_BN` 的 BatchNorm Ex 路径。有限的 Backend C 图路径支持卷积、矩阵乘法、逐点运算、二维/三维重采样池化、批量归一化、LayerNorm、RMSNorm 和统一 SDPA。卷积支持带正非重叠步幅的 rank-4/rank-5 数据和 OIHW/OHWI 或 OIDHW/ODHWI 滤波器。矩阵乘法支持 rank-2 至 rank-4 FP32/FP16/BF16 存储、FP32 计算、匹配或 FP32 输出，以及行主序或列主序矩阵轴和广播批次轴。逐点运算支持 rank-3 至 rank-5 输出、广播输入和独立数据类型；Backend ADD、MIN、MAX 归约使用图工作区。 | RTX 3080 上的 Backend C 测试覆盖卷积、反向卷积、矩阵乘法、虚拟中间结果和形状/缓冲区错误检查。遗留激活测试覆盖 rank-4 ReLU 边界行为，以及5 至 8 维张量的六种模式，在 FP32、FP16、BF16 下分别验证前向和反向。Standalone IDENTITY 不支持，cuDNN 将其定义为下文所述的融合卷积路径。动态形状、仅运行中间结果、其他 engine index 和完整 cuDNN 训练生态仍未实现或验证。 |
| cuFFT 兼容库（`libcufft_nvk.dylib`） | 支持 cuFFT 11.4.1 ABI 的 FP32 和 FP64 一维、二维和三维实数及复数变换，包括 C2C/R2C/C2R 和 Z2Z/D2Z/Z2D。 | 支持紧凑、带跨距和批次交错的布局，以及匹配布局的原地变换。RTX 3080 测试覆盖奇偶长度、用户工作区和 CUDA Graph 重放。非 2 的幂长度不超过 512 时使用直接 DFT，更长的轴使用 Bluestein 算法。FP16/BF16 Xt 存储变换也已在一张 RTX 3080（`sm_86`）上验证，运算使用 FP32 阶段和蝶形；其他架构尚无低精度结果。 |
| cuSOLVER - 兼容的库(`libcusolver_nvk.dylib`) | RTX 3080测试涵盖实数和复数的Cholesky、LU、QR、对称和Hermitian eigenpairs、遗留的S/D/C/Z `gesvd`, 以及被划过的`gesvda`。 | 遗留的 `gesvd` 支持 `0 <= n <= m`、 `m <= 32` 和 `n <= 16`。 它的 Jacobi 非聚合性诊断报告在 `rwork` 中存在 Gram 残留物。 Batched Clolesky 解答处理每个矩阵的右侧。 |
| cuSPARSE - 兼容的库(`libcusparse_nvk.dylib`) | 通用 FP32 和 FP64 CSR 和 CSC SpMV 和 SpMM。 每一个索引阵列都可以使用有符号的 32- 或 64-bit 存储。 支持零和一基指数、 主机端和设备端标量、 转换( 包括实际同质转换) 和零外部工作区。 SpMM 接受密集的行和列主操作，并使用可选的挂接、 平铺 CSR 和密密批次以及单吨输入广播。SpGEMM级将实际FP32/FP64 CSR输入到 CSR 输出中，并配有调用员提供的工作区。 | 原生 macOS 客户 NVIDIA cuSPARSE 12.5.10.65 和 CUDA 12.9 头 RTX 3080 测试包括数字结果、输出保护、拒绝的短输出或重叠输出以及事件定序的设备端标量。 散射使用原子，允许浮动点顺序变换。 |

<a id="cuda-application-paths-exercised-on-ga102"></a>
### 在 GA102 上运行的 CUDA 应用程序路径

| 应用程序的使用 | 硬件证据和限制 |
| --- | --- |
| 投影镜像和主机传输 | `cudaMallocPitch`, `cuMemAllocPitch_v2`, 以及字节方向的2D 副本，用于行划和内部指针。 注册的可播页内存被封住，并通过中转传输。 由映射的 Vulkan 缓冲支持的主机分配暴露了 GPU 地址，并和保护值一起通过了 257-element 内核。 |
| 流和设备选择 | 遗留和 perthread 默认串流在支持的上下文所有者线索内，与明确的流和活动一起操作。 PCI 设备对 RTX 3080 进行环切检查，Vulkan 阴影- SM 查询报告 68 SMs。 Runtime 单设备报告其对等、 管理模拟和合作启动能力限制。 |
| cuBLAS 句柄与批处理 | 公开 API 验证了句柄数学模式和对齐的用户工作区。`cublasGemmBatchedEx` 通过设备端指针数组访问三组不连续的矩阵，FP32、FP16、BF16 均通过输出填充和跨流事件检查。`cublasSgemmBatched` 通过 FP32 验证。`cublasStrsmBatched` 对三个批次验证了左侧或右侧、上三角或下三角、N/T/C、单位或非单位对角线的 24 种组合，主机标量和设备标量各测一遍。行列填充和批次间保护区保持不变，图重放时能读到更新后的设备端 `alpha`。 |
| 核心资源和占用情况 | 在 RTX 3080, 上，使用 164 登记册每条线的装载ggml 熔化内核报告384-thread CTA 限值。 使用测试将 93 组合与 CUDA 12.9 标头计算器和查询功能资源进行比较。 这将校验计算到的居住限值。 |
| CUDA C++汇编 | SDK 编译器包装器对主机和设备声明使用Darwin前端，LLVM ' s NVPTX 后端为 PTX , NVIDIA nvJitLink 和 sm_86 镜像使用 nvFatbin。在写入 Mach-O 对象之前，每个已注册的主机内核名称都对照 PTX 条目进行检查，并连接 Cubin。测试区分 `long` 和 `long long` 超载。此折叠件仍然不支持跨翻译单位连接的单独设备。 |

<a id="cufft-xt-and-caller-allocated-work-areas"></a>
### cuBLAS INT8 矩阵乘法

`cublasGemmEx`、`cublasGemmStridedBatchedEx` 和
`cublasGemmBatchedEx` 支持有符号 INT8 输入与有符号 INT32 输出。
计算模式可选 `CUBLAS_COMPUTE_32I` 或 `CUBLAS_COMPUTE_32I_PEDANTIC`，
INT32 的 alpha 和 beta 可放在主机或显存。GPU 使用 DP4A 指令计算点积。
输入基址和主维度须满足 cuBLAS 的 4 字节对齐要求。

RTX 3080 回归覆盖全部 N/T/C 转置组合、带填充的矩阵、零 alpha 和零 K。
跨流事件确保每次 CUDA Graph 重放读取最新的设备端标量。测试逐元素比对
CPU 整数参考值，并检查输出填充区域。在仓库根目录运行
`make -C cuda test-cublas-gemm-i8`。
[回归测试源码](../tests/cublas_gemm_i8_gpu.c)

### cuBLASLt INT8 矩阵乘法

`cublasLtMatmul` 支持常规行主序与列主序的 INT8 A/B 矩阵，以及 INT32
的 C/D 矩阵和缩放系数。两种 32 位整数计算模式均支持零工作区算法查询、
隐式算法选择、步长分批，以及原地计算或使用独立的 C、D。独立的 C
可将主维度设置为零，按存储顺序选择广播轴。默认后处理支持主机标量、
设备标量，以及设备端逐行 alpha 向量配合主机端 beta。alpha 向量可设置
批次步长。

RTX 3080 测试覆盖混合 A/B 存储顺序和两种输出顺序，逐元素比对 CPU
整数参考与填充区域。新句柄的首次调用也可捕获进 CUDA Graph，重放时
读取另一条流更新的标量或 alpha 向量。在仓库根目录运行
`make -C cuda test-cublaslt-gemm-i8`。
[回归测试源码](../tests/cublaslt_gemm_i8_gpu.c)

由 `cublasCreate` 创建的经典 cuBLAS 句柄可转换为
`cublasLtHandle_t`，供 Lt 算法查询和矩阵乘法使用。Lt 资源随经典句柄
管理。销毁时等待已经提交的 Lt 操作，销毁失败可重试。经典库通过弱链接
加载 Lt 句柄桥接，仍支持单独加载经典 cuBLAS 的旧环境。

RTX 3080 上的 PyTorch 2.8 测试通过原生 `torch._int_mm` 得到精确的
INT32 矩阵乘积，并对两层 INT8 计算及其 INT8 中间值执行三次 CUDA
Graph 重放。每次重放通过 CUDA 事件接收新输入。可使用准备好的 PyTorch
构建运行 [pytorch_python_smoke.py](../tests/pytorch-toolchain/pytorch_python_smoke.py)，
选择 `--case int8-matmul`。

### cuBLASLt 算法查询与校验

应用可用 `cublasLtMatmulAlgoGetIds` 枚举算法、用
`cublasLtMatmulAlgoInit` 初始化算法，并查询能力和读写配置。
`cublasLtMatmulAlgoCheck` 校验算法与运算描述符的匹配关系，并返回所需
工作区及执行波次数估算。算法描述符记录计算、缩放和矩阵数据类型，启动前
会校验配置。现有内核使用单个 K 分区，工作区大小为零。早期 SDK 的算法
描述符可继续使用。

RTX 3080 测试覆盖 FP32、FP16 和 BF16 输入配合 FP32 累加，以及 INT8
输入的两种 INT32 计算模式。测试核对手工初始化和启发式查询的结果，恢复
序列化后的描述符，并验证当前不支持的 split-K 配置会被拒绝且保持输出原值。
在仓库根目录运行 `make -C cuda test-cublaslt-algo`。
[回归测试源码](../tests/cublaslt_algo_gpu.c)

### cuBLASLt 矩阵变换

`cublasLtMatrixTransform` 在 GPU 上完成实数矩阵的转置、缩放、求和
及数据类型转换。矩阵可使用 FP16、BF16、FP32、FP64、有符号 INT8
或有符号 INT32，缩放类型可选 FP32、FP64 或 INT32。支持行主序、
列主序及 `COL32`、`COL4_4R2_8C`、`COL32_2R_4R4` 分块布局，
并支持步长分批、输入广播和主机或设备端的标量。在设备指针模式下省略
矩阵时，对应的标量指针也须省略。

RTX 3080 测试逐字节核对跨瓦片的打包结果及还原结果，并检查跨流更新
标量后的 Graph 重放、舍入和饱和、输出填充区域、重叠拒绝及超过
65,535 个线程块的矩阵变换。在仓库根目录运行
`make -C cuda test-cublaslt-transform`。
[回归测试源码](../tests/cublaslt_transform_gpu.c)

### cuBLASLt 分块 INT8 矩阵乘法

`cublasLtMatmul` 可直接读取不转置的 `COL32` A 矩阵和转置的
`COL4_4R2_8C` 或 `COL32_2R_4R4` B 矩阵，C、D 使用 `COL32`。
GPU 使用有符号 DP4A 点积和 32 位整数累加。支持 INT32 缩放和输出，
也支持 FP32 缩放后将结果舍入并饱和到 INT8。后一种路径也支持常规布局。
分块路径支持主机标量、设备标量，以及逐行设备端 alpha 和 beta，或
逐行设备端 alpha 配合隐式零 beta。

RTX 3080 回归使用 `cublasLtMatrixTransform` 打包，执行核验过的算法，
再还原结果。测试使用 CPU 参考比对逻辑结果和分块填充区域，覆盖两种 B
布局、两种输出类型、步长分批、独立的 C 和 D，以及由跨流事件更新逐行
标量后的 CUDA Graph 重放。在仓库根目录运行
`make -C cuda test-cublaslt-gemm-packed-i8`。
[回归测试源码](../tests/cublaslt_gemm_packed_i8_gpu.c)

### 向量 GEMM 和显存传输

当缩放系数位于主机端，输入和输出同为 FP16 或同为 BF16，归约维度至少为 128，
且两个操作数沿该维度连续时，普通和固定步长批量 GEMM 可选择
`nvk_cublas_gemm_vector_v1`。适用形状包括转置矩阵 A 乘单列向量，
以及单行向量乘未转置的矩阵 B。内核使用 FP32 累加和 56 字节的参数块。
设备端系数、非连续归约、跳过输入、超出原有窄索引范围及缺少可选内核时沿用原路径。

同一 sm_86 镜像还提供 `nvk_cublas_gemm_prefill_v1`，用于紧密排列的 FP16
转置矩阵 A 乘矩阵 B。主机端 alpha 为 1、beta 为 0，M 和 K 均为 32 的倍数，
K 至少为 128，N 在 8 到 128 之间。每个线程块通过共享内存计算 32 行、最多
16 列，保持沿 K 递增的 FP32 融合乘加顺序。40 字节的参数块沿用窄索引 GEMM
的范围检查。可选入口 `nvk_cublas_gemm_prefill_256_v1` 使用相同参数和 8 个线程束。
M 为 1024 时，适用于 K 为 1024、2048 或 3072 且 N 为 8 到 48 的投影。
M 为 2048 或 3072 时，适用于 K 为 1024 且 N 为 8 到 32 的投影。其他满足
分块条件的形状和不含新入口的旧镜像继续使用 128 线程路径。两种内核的 K 累加顺序相同。

向量测试还将 46 次预填充图重放与 CPU 融合乘加参考结果对照，
覆盖输入变化、尾列、输出保护区和优化范围之外的边界形状。

[向量测试](../tests/cublas_gemm_vector_gpu.c) 将直接调用和 48 次图重放的结果
与独立 CPU 计算对比，覆盖行填充、尾部不足一个线程束、固定步长批量计算、
跨流事件更新输入、主机系数快照、设备端系数和输出越界检查。beta 为零时，
输出区预填的 NaN 不得影响结果。[传输测试](../tests/device_local_transfers.c)
覆盖非对齐拷贝与填充、跨越 8 MiB 边界的分块回读、SDK 的同步重叠拷贝扩展，
以及两个流之间通过事件排序的固定页异步传输。按 [SDK 指南](SDK-GUIDE.zh-CN.md)
分别使用默认设置和回退设置复测。

### cuBLAS 分组批量矩阵乘法

`cublasSgemmGroupedBatched`、`cublasDgemmGroupedBatched` 和
`cublasGemmGroupedBatchedEx` 支持 CUDA 12.9 的接口签名和对应的
`_64` 入口。每组的形状和缩放系数由主机数组传入，展平后的矩阵指针表
由 GPU 按流顺序读取。Ex 接口支持同类型的 FP32、FP16、BF16 和 FP64
矩阵及文档规定的实数计算类型。FP16 和 BF16 使用 FP32 累加，快速
TF32 选项使用 FP32 运算。主机检查所有分组后，在句柄绑定的流上为
每个有输出的分组提交一个内核。

RTX 3080 测试使用官方 cuBLAS 头文件，将矩阵结果和填充区域逐项与
CPU 参考比对。覆盖同一次调用中的不同分组形状、跳过无须读取的输入、
2³² 的前导维度、发现后续分组参数非法时提前拒绝，以及其他流更新
矩阵指针表后的 CUDA Graph 重放。运行
`make -C cuda test-cublas-grouped`。
[回归测试源码](../tests/cublas_gemm_grouped_gpu.c)

### cuBLAS 设备指针表分批矩阵乘法

`cublasHgemmBatched`、`cublasSgemmBatched`、`cublasDgemmBatched`、
`cublasCgemmBatched`、`cublasZgemmBatched` 和 `cublasGemmBatchedEx`
支持标准入口和 `_64` 入口。在句柄绑定的流上读取设备矩阵指针表，
缩放系数可位于主机或设备。Ex 支持实数与复数 FP64 和 FP32、FP16 与 BF16
规定的累加和输出类型，以及文档规定的有符号实数或复数 INT8 输入类型和
对应的 FP32 或 INT32 输出。严格 FP16 模式每次乘加都舍入到 FP16。
FP32 快速选项及 BF16x9 仿真选项使用 FP32 运算。满足条件的调用继续使用
分块实数内核或 DP4A INT8 内核。

RTX 3080 回归使用 CUDA 12.9 头文件编译，检查共轭、转置、填充区域、
跳过输入表、64 位前导维度、溢出拒绝，以及跨流更新设备缩放系数和矩阵
指针后的 CUDA Graph 重放。INT8 测试还通过稀疏映射的两个 CUDA 虚拟内存页
读取了偏移 2 GiB 的输入列。PyTorch CUDA 客户端也使用 PyTorch 的
cuBLAS 句柄、张量和流调用复数 FP64 的 `_64` 入口。运行
`make -C cuda test-cublas-batched-wide` 可以复测独立客户端。
[独立测试](../tests/cublas_gemm_batched_wide_gpu.cpp) ·
[PyTorch 客户端](../tests/pytorch-toolchain/pytorch_cublas_batched.py)

### cuBLAS 直接和步长分批矩阵乘法

`cublasGemmEx`、`cublasGemmStridedBatchedEx`、`cublasSgemmEx` 以及
H/S/D/C/Z 各类型的直接和步长分批函数均提供标准与 `_64` 入口。Ex 系列与上文的
指针表分批 GEMM 支持相同的精度组合。批次步长以元素计数，可以取正值或负值。
输出矩阵的有效元素不能重叠。矩阵列之间以及批次之间可以留出填充区域，其中可包含
未映射的虚拟内存。快速 FP32 和 BF16x9 计算模式均使用 FP32 运算。

RTX 3080 测试对照 CPU 参考值检查 18 组精度配置，分别使用主机和设备标量，
覆盖负步长、2³² 的前导维度和相距 2 GiB 的两个已映射输入页。当某个输入批次、
输入列或输出页不可访问时，调用在写入首个结果前返回错误。运行
`make -C cuda test-cublas-batched-wide`，或解压 sm_86 SDK 后执行
`bin/cublas_gemm_batched_wide_gpu` 即可复测。PyTorch 2.8 客户端将 FP16、
BF16 的 `torch.mm` 和 `torch.baddbmm` 结果与 FP64 CPU 参考值逐项比对，
还在一条流更新设备标量后，在另一条流上两次重放调用 `cublasZgemmStridedBatched_64`
的 CUDA Graph。[显卡测试](../tests/cublas_gemm_batched_wide_gpu.cpp) · [PyTorch 客户端](../tests/pytorch-toolchain/pytorch_cublas_batched.py)

### cuFFT Xt和调用员分配的工作区

FP32 和 FP64 实数及复数计划在 GPU 上执行长尺寸 Bluestein 卷积。
工作区查询包含填充后的 FFT 缓冲区。RTX 3080 测试覆盖 65,537 点移位脉冲、
521×1,025 双长轴计划以及使用调用方工作区的二维和三维实数 CUDA Graph 重放。
逆变换保持未归一化。
[内核说明和测试](CUFFT.zh-CN.md)

`cufftXtMakePlanMany` 和 `cufftXtExec` 的单设备路径使用现有 FP32/FP64 复数及实数 FFT 内核。规划前调用 `cufftSetAutoAllocation(plan, 0)`，调用方即可分配计划查询或 `cufftGetSize` 返回的工作区。`cufftSetWorkArea` 会验证对齐和设备地址范围，并在不等待流的情况下绑定缓冲区。图执行期间，计划及捕获变换所用的所有缓冲区都必须保持有效。替换 SDK 管理的临时区时，计划会保留旧分配直到销毁，以确保已捕获的内核继续使用原来的地址。低精度 Xt 路径已在一张 RTX 3080（`sm_86`）上验证，使用 FP16/BF16 存储和 FP32 FFT 阶段及蝶形运算；此 SDK 的 cuFFT 路径为单设备。

RTX 3080 上使用 CUDA 12.9 头文件的测试覆盖了调用方分配、FP32 复数和实数变换、FP64 复数变换、捕获期间重新绑定，以及无效工作区。紧凑的 3×5 rank-2 Xt 用例将两个批次都与 CPU DFT 对照。[工作区回归](../tests/fft_xt_workarea.c) · [PlanMany 回归](../tests/fft_plan_many.c)

<a id="cufft-low-precision-and-pytorch-fft"></a>
### cuFFT 低精度与 PyTorch FFT

`cufftXtGetSizeMany` 返回受支持的 FP32、FP64、FP16 和 BF16 Xt 布局所需的工作区字节数，
包括多维低精度实数变换需要的 FP32 暂存空间。可在已配置并绑定工作区的计划上查询其他形状或批大小。
常规接口 `cufftMakePlan1d`、`cufftMakePlan2d`、`cufftGetSize1d` 和 `cufftGetSize2d`
遵循相同的计划与工作区计算规则。RTX 3080 上，SDK 头文件和 NVIDIA cuFFT 11.4.1.4 头文件
编译的客户端各通过 63 项检查，覆盖按查询值分配工作区以及 GPU 数值验证。
运行 `make -C cuda test-cufft-plan-sizes` 可复测。

[CUDA 12.9.1 cuFFT API](https://docs.nvidia.com/cuda/archive/12.9.1/cufft/index.html#half-precision-cufft-transforms)
定义了 FP16 和 BF16 Xt 数据类型组合。NVIDIA 规定 FP16 最低架构为 SM_53、BF16
最低架构为 SM_80；这是上游 API 要求，不代表 NVK 承诺兼容所有允许的架构。NVK
低精度 Xt 路径目前只在一张 RTX 3080（`sm_86`）上完成硬件验证。该路径接受
FP16/BF16 存储数据，通过现有 FP32 FFT 阶段和蝶形运算，再将结果转回低精度；
不使用原生 FP16/BF16 蝶形算术。已测试路径为单设备。

NVIDIA API 的限制仍适用：每个变换轴的长度必须是 2 的幂；R2C/C2R 的实数数据侧
不支持跨距；不支持多 GPU；单个变换不能超过 40 亿个元素。CUDA 12.9.1 还注明，
FP16 的 1 点变换不能使用大于 1 的 `istride` 或 `ostride`。

RTX 3080 上的直接 cuFFT Xt 测试使用 SDK 自带头文件报告 41 项通过，使用官方
cuFFT 11.4.1.4 头文件也报告 41 项通过。测试覆盖 FP16 和 BF16 的 rank 1–3 C2C、
R2C、C2R，CPU DFT 对照、调用方工作区和指定流、未归一化逆变换、图捕获与回放，
以及 rank 1–3 填充布局的原地 R2C/C2R 和精确边界保护。还检查长度为 1 的变换、
FP16 size-1 跨距计划拒绝、同一计划先拒绝非法尺寸后成功重试、调用方工作区过短
时拒绝，以及计划阶段拒绝非 2 的幂尺寸和实数侧跨距。旧版 `fft_xt_workarea`
回归也通过。

PyTorch 2.8 CUDA 客户端的 13 个 FP16/complex32 用例通过，涵盖 rank 1–3、
`torch.fft.fft/ifft/fftn/rfft/irfft/rfftn/irfftn` 和 16 kHz Hann 窗口的
`torch.stft`。输入生成和 FFT 执行分别在两个非默认 CUDA 流上进行，并通过事件
建立依赖；结果与 CPU FP64 参考值比较。STFT 输出形状为 `[1, 257, 97]`，相对
FP64 参考值的最大绝对误差为 `0.0078222367`。此 PyTorch 结果不代表支持 BF16 FFT。

从仓库根目录运行以下命令；PyTorch 命令必须使用链接到 NVK SDK 的 CUDA 版
PyTorch 2.8 环境：

```sh
make -C cuda test-cufft-low-precision
python3 cuda/tests/pytorch-toolchain/pytorch_fft_inference.py --device cuda:0
```

内核实现、已验证硬件范围和 API 约束见
[cuFFT 内核子集](CUFFT.zh-CN.md#fp16-and-bf16-cufft-xt-constraints)。


同一主环境上的两条主机线运行独立的 FP32 复合变换，与 CPU DFT 匹配 48 RTX 结果。 主机回归操作在六个逻辑背景下同时进行计划创建和处置。

`cufftMakePlanMany64` , `cufftGetSizeMany64` 和 `cufftGetSizeMany` 支持一维带跨距布局，以及二维和三维的紧凑或嵌入布局。 工作区查询使调用方的计划保持不变。 几何超出执行签名范围 32-bit 在缩小范围前拒绝区域。 RTX 3080 测试将两个工作区查询进行比较，用一个保护值设置一个调用方拥有的工作区，并核实批次 FP32 C2C 两种布局的变换 CPU DFT . [规划和查询测试](../tests/cufft_plan_many64_gpu.c)

Rank-2 和 rank-3 复杂计划收集嵌入或间断输入到密闭的设备工作区，并在保存输出孔的同时将结果散落。 元素移动的输出批次需要脱节地址间隔。 RTX 3080 回归检查 FP32 和 FP64 , 现场和场外执行，并重放已修改的输入。 [嵌入式布局回归](../tests/cufft_embedded_complex_gpu.c)

二维和三维 R2C/C2R、D2Z/Z2D 支持独立设置实数域和频域的跨度、行距和批次间距。
实数域以标量计数，频域以复数计数，最后一轴包含 `nz / 2 + 1` 个频点。
GPU 仅写入逻辑输出位置，保留填充区。原地变换要求共享缓冲区中实数行和对应频谱行
的起始字节位置一致。输出批次在最内轴跨度上的余数相同时，其地址范围须互不重叠。
RTX 3080 上使用 NVIDIA 头文件验证了 FP32 和 FP64 的 CPU DFT 对照、
未归一化的逆变换、原地和异地布局、工作区保护，以及更换输入后的 CUDA Graph 重放。
[实数变换测试](../tests/cufft_plan3d_padded_gpu.c)

包装 rank-3 C2C, R2C, C2R, Z2Z, D2Z 和 Z2D 支持 `cufftPlan3d`、 `cufftMakePlan3d`、 大小查询和 `cufftXtMakePlanMany`。 它们使用三个一维通道和设备侧轴的排列。 实际变换使用 `2 * (nz / 2 + 1)` 真实的每行卡路里，每行的缓冲区与 `nz / 2 + 1` 复杂文件箱相同。 使用默认的布局或匹配有单位步数的直线插嵌入。明确的加插布局还使用单独的输入和输出缓冲。 C2R 和 Z2D 在所有三个轴上使用 Hermitian 的对称法重建负频率一半。 `cufftEstimate1d`、 `cufftEstimate2d`、 `cufftEstimate3d` 和 `cufftEstimateMany` 报告 SDK 所支持的几何方法的工作区，但不初始化 GPU。 CPU 固定包括包装布局、 rank-1 大步、默认嵌入和溢出。[估计回归](../tests/cufft_estimate_cpu.c) RTX 3080 回归比较了包装转换为 CPU DFT 引用，检查呼叫员工作区保护，以及由专用和Xt APIs 创建到 CUDA Graph的重播计划。实际转换覆盖 2 × 3 × 4 和 2 × 3 × 5 几何。[FP32 rank-3 回归](../tests/cufft_plan3d_c2c_gpu.c) = [FP64 rank-3 回归](../tests/cufft_plan3d_z2z_gpu.c) □ [FP32 rank-3 真实回归](../tests/cufft_plan3d_real_gpu.c) □ [FP64 rank-3 真实回归](../tests/cufft_plan3d_real64_gpu.c) □ [添加 rank-3 真实回归](../tests/cufft_plan3d_padded_gpu.c) ° [cuFFT 12.9 API](https://docs.nvidia.com/cuda/archive/12.9.2/cufft/index.html#cufftplan3d)

<a id="cublaslt-exported-calls-and-gemm-limits"></a>
### cuBLASLt导出电话和GEMM限

16出口的函数为`cublasLtCreate`、`cublasLtDestroy`、`cublasLtMatrixLayoutCreate`、`cublasLtMatrixLayoutDestroy`、`cublasLtMatrixLayoutSetAttribute`、`cublasLtMatrixLayoutGetAttribute`、`cublasLtMatmulDescCreate`、`cublasLtMatmulDescDestroy`、`cublasLtMatmulDescSetAttribute`、`cublasLtMatmulDescGetAttribute`、`cublasLtMatmulPreferenceCreate`、`cublasLtMatmulPreferenceDestroy`、`cublasLtMatmulPreferenceSetAttribute`、`cublasLtMatmulPreferenceGetAttribute`、`cublasLtMatmulAlgoGetHeuristic`和`cublasLtMatmul`。这些功能涵盖物体生命周期和元数据、一个超常结果和一个GEMM执行；它们并不意味着cuBLASLt API的其余部分存在。

GEMM 路径接受 2D 行主体或列主体布局，布局具有领先尺寸和条块。 A和 B 必须具有相同的 FP32、 FP16 或 BF16 类型。 C和 D 必须共享输出类型，即输入类型或 FP32。 计算和比例为 FP32 ; Alpha 和 Beta 是主机天线。N/T/C 转换操作为真实数据支持，所有四个版式都需要在请求 C ( conjuction transport) 时使用相同的顺序。 A 或 B 可以从一个批次或零批次中播放，C 也可以使用零批次。 C 和 D 尺寸、 顺序和批次数必须匹配；省略的 C 描述符使用 D 的描述符。C和D的外端可能有不同的引力尺寸；位置为 C/D 的控件需要相同的描述处理。 输出批次不能重叠。 默认值、 偏差值、 ReLU、 GELU 及其偏差上下文使用主机alpha和beta，以及由超动选择的零工作区算法。 双端前导号接受 D 行的矢量、 可选批次的批量、 FP32、 FP16 或 BF16 偏差存储。RTX 3080测试涵盖FP32 GELU和混合储存 GELU_BIAS、行和列主要布局、批量广播、缩放和铺垫。 [硬件测试](../tests/cublaslt_matmul.c) 复杂算术、混合的 A/B 输入类型、指针- array/planar 批次、其他上下文、设备端标量指针、不支持的偏好模式和其他算法被拒绝或无法获得。

`include/` 中的头文件声明了与源兼容的子集；它们不代表完整的 NVIDIA SDK 头文件。 cuDNN 遗产和后端 C 声明使用了官方 cuDNN 9.28.1头文件的 ABI 值。 测试的操作图是编译为 cuDNN 执行计划的 cuDNN 描述符 DAG。 CUDA 图捕获和重放可以记录使用支持的无同步操作的库呼叫。NVIDIA cuDNN 前端 v1.33.0 C++ 客户通过超自然计划行使 FP32 Convolution+bias+ ReLU 和批量的 matmul+bias+ ReLU。 Mattmul 客户将所有 18 输出( 9 非零) 匹配为最大绝对错误 0, 并使用了 512 字节的工作区。 其他前端图形需要单独验证。

### cuBLASLt 逐张量缩放 FP8 矩阵乘法

在 sm_86 上，`cublasLtMatmul` 的 A、B 可使用 E4M3FN 或 E5M2，并可分别提供
设备端 FP32 标量缩放系数（省略时默认为 1）；alpha、beta 使用主机标量，C、D
使用相同的 FP32、FP16 或 BF16 类型。默认 epilogue 支持四种 A/B 格式组合。
逐张量缩放的计算先以 FP32 累加原始点积，再乘以 A、B 缩放系数的乘积，然后
应用 alpha 与 beta × C。快速累加须关闭，即 `FAST_ACCUM=0`。

`CUBLASLT_EPILOGUE_BIAS` 支持 E4M3FN×E4M3FN、E4M3FN×E5M2 和 E5M2×E4M3FN；
E5M2×E5M2 不提供 BIAS 能力。启用 BIAS 时 C、D 使用相同的 FP32、FP16 或 BF16
类型，且 D 必须为列主序。bias 类型映射为：FP16 输出使用 FP16 bias、BF16 输出
使用 BF16 bias、FP32 输出使用 BF16 bias。默认 bias 类型遵循相同映射。bias 是
长度为 M 的连续向量，并沿 N 方向广播；批次步长为 0 时共享向量，正值时每批次
使用独立向量。FP8 路径不支持其他 epilogue。

RTX 3080 上，SDK 自带头文件和 NVIDIA CUDA 12.9 官方头文件配置均通过回归；
每种配置有 36 组 GEMM（18 组默认 epilogue、18 组 BIAS），每组都直接执行并
重放两次 CUDA Graph。用例覆盖四种默认 epilogue 输入组合、三种 BIAS 输入组合、
默认及显式 bias 类型、批次/布局/转置变化、非单位缩放、非零 beta 和独立 C/D。
启发式查询拒绝 E5M2×E5M2 BIAS 及 BIAS 下的行主序 D。无 bias 用例还覆盖无效
缩放范围、经典 cuBLAS 句柄、默认单位缩放，以及互为倒数的 2¹²¹ 和 2⁻¹²¹。
[回归测试源码](../tests/cublaslt_fp8_scaled.cpp)

<a id="cuda-c-runtime-compilation"></a>
### CUDA C++ 运行时汇编

SDK出口所有 26 NVRTC C 符号，根据 NVIDIA NVRTC 12.9.86. 进行审计，它们涵盖程序生命周期、 version/error 文本、 支持结构查询、 汇编、 PTX、 CUBIN、 LTO IR、 日志、 C++ 名称表达式、 OptiX IR、 PCH 和汇编回调。 与 NVIDIA 头文件一起创建的本地 C 客户端编译了独立程序，与一个模拟模板头和汇编时间定义平行。生成的 PTX, 直接的 CUBIN 和重新编译的 PTX , 在 RTX 3080. 上生成了所有 259 预期的整数。 无效的 CUDA C++ 和一个未知的选项返回了 NVIDIA 错误代码( 6 和 5) 和诊断。 未修改的 Numba 0.59.1 还编译了 CUDA C++ , 通常包括路径和可移动的代号选项。直线流上的处决与 257 FP32 值和两个保护词匹配。

NVIDIA 释放一些带有弱 ELF 绑定功能的即时内核条目。在连接设备后，SDK 在其最后 sm_86 镜像的私人副本中向 NVK 进口商披露一个定义的、默认可见的弱CUDA 项。输入镜像、 设备代码和设备链接分辨率保留其原始内容或行为。

<a id="linux-elf-compiler-workers"></a>
### Linux ELF 编译员

装载器根据定义的 ELF 镜像解决了 TLS 导入。 CPU 检查通过两个线程核查独立的存储，然后在发布模块 ID 之前拒绝尚未解决的 TLS 导入。 Linux pthread 属性检查验证内存保护区和线索外损耗器。

与世隔绝 NVIDIA NVRTC , nvJitLink 和 libNVVM 工人通过编译、链接和 GPU 执行检查 RTX 3080. 未修改 Numba 0.59.1 也通过 CUDA C++ 编译通过 NVRTC 以及混合型和异构内核 NVIDIA libNVVM 。 cuDNN 9.28.1 ELF 通过了 LRN 说明性生命周期 CPU 原页 CUDA Runtime 设备查点和原始 cuDNN GPU 执行无结果。

<a id="graph-instantiation-and-upload"></a>
### 图实例化与上传

在 Intel macOS 和 RTX 3080 上，[图上传测试](../tests/graph_upload.c) 使用 SDK 和 NVIDIA CUDA 12.9 头文件，两种默认流模式均通过。测试检查两个 32 字节参数结构、Driver 按版本查询入口、持久标志、设备启动不支持的节点、无效流导致的回滚，以及捕获失效。

前序主机回调暂停时，上传调用已返回，同一流的事件仍未完成。另一条流上的上传也排在第一次上传之后。正式启动前，图内主机回调次数、分配用量和带边界保护的 GPU 数据均保持不变。连续提交 16 次启动，257 个元素的累加结果全部精确一致。另行验证了设备数据变化、参数替换、整图更新、子图重放、执行期间销毁实例及模块卸载后拒绝重放。

运行 `bin/graph_upload cuda/kernels/vector_add.sm_86.cubin`，再使用 `bin/graph_upload_ptds` 复测。设置 `NVK_CUDA_TRACE_GRAPH_UPLOAD=1` 可以分别记录内核预录和提交。

<a id="uploaded-pytorch-attention-graphs"></a>
### PyTorch 注意力图上传

在 Intel macOS 和 RTX 3080 上，[PyTorch 图上传客户端](../tests/pytorch-toolchain/pytorch_graph_upload.py) 使用 FP16 和 BF16，分别验证查询头与键值头为 16/8 和 8/2 的两种配置。四组用例都捕获了 cuDNN 注意力、投影和 ReLU，每组更换输入后重放四次。合计 2,048 个结果与 GPU 直接执行完全一致。独立的 CPU FP32 参考计算显式展开键值头并核验投影结果。另一个 Frontend 测试使用单个 Softmax 描述符和两个批次，检查 4/2 个头、5 个查询位置、64 个键以及输出统计量。未提供长度覆盖参数的独立 4/2 批量矩阵乘法仍会报告形状不匹配。

[图上传回归测试](../tests/graph_upload.c) 分别通过库和函数接口调节动态共享内存上限。测试确认重放被拒绝时，前序复制的目标保持不变。恢复上限后可以重新执行，卸载库后旧实例失效。

<a id="context-events-and-stream-callbacks"></a>
### 上下文事件与流回调

在 Intel macOS 26.7.6 和 RTX 3080 上，[context_events.c](../tests/context_events.c) 使用 SDK 与 NVIDIA CUDA 12.9 头文件，在两种默认流模式下均通过。Driver 回调检查了页锁定内存中 257 个 GPU 加法结果，全部精确一致。Runtime 回调阻止后续工作继续时，较早的事件记录仍能完成。测试还覆盖计时和非计时事件、流已销毁、提交线程已退出，以及回调状态和调用次数。

主上下文的回调暂停时，空闲的显式上下文可以完成 `cuCtxSynchronize`。调用 `cuCtxWaitEvent` 后，已有流和新建流中的事件都要等到回调返回才能完成。重新记录并销毁源事件不影响原有等待关系。测试还验证了多个冲突的捕获同时失效，以及捕获期间拒绝注册回调。

运行 `bin/context_events cuda/kernels/vector_add.sm_86.cubin`，再使用 `bin/context_events_ptds` 复测。在源码仓库中运行 `sh cuda/tests/run_backend_fence_wait_host.sh`，可模拟一次超时和随后的设备丢失，验证两个带状态的回调都能收到错误，普通主机函数会被跳过。设备丢失用例仅在主机上模拟。

<a id="stream-host-functions"></a>
### 流式主机函数

Driver 和 Runtime 的主机函数等待前序 GPU 工作完成，再由主机线程执行回调。
同一 Vulkan 队列的后续工作等待回调完成。RTX 3080 测试验证了回调前的锁页内存回读、
回调阻塞期间事件仍未完成，以及回调后的 GPU 运算结果。测试也覆盖按版本查询
每线程默认流入口和流的销毁。IPC 事件导入和导出返回 `NOT_SUPPORTED`。

在回调尚未返回时，使用空流或 `CU_STREAM_LEGACY` 提交 kernel 后即可返回。
完成事件在回调放行后才结束，两个测试均核对了 17 个向量结果和输出保护区。

[硬件测试](../tests/cuda_host_function.c) · [CUDA 同步行为](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/api-sync-behavior.html)

### CUDA Graph 主机节点

Driver 和 Runtime Graph 支持显式添加主机节点，也可捕获 `cudaLaunchHostFunc`。
重放时，回调按图依赖提交到上下文的主机函数队列，完成状态记录在启动流上。
源图、克隆图和执行实例各自保留
回调参数，已经提交的回调继续使用提交时的函数与参数。

RTX 3080 测试确认捕获阶段回调不会提前运行，重放时回调能读到前序 GPU 写入锁页
内存的数据，后续 GPU 拷贝也能读到回调写入的值。每次重放执行一次回调，测试同时
覆盖 Driver 和 Runtime 的节点参数与快照行为。
[GPU 回归](../tests/cuda_graph_host_nodes_gpu.c) ·
[CUDA 12.9 Graph API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__GRAPH.html)

<a id="host-thread-device-discovery"></a>
### 主机线索设备发现

一个进程可以从任何主机线索中初始化 CUDA。 Driver 发布物理设备元数据而不考虑其逻辑 Vulkan 上下文的寿命。 Driver 和 Runtime 设备查点、 结构、 UUID、 PCI 身份和分配限制不会将上下文与调用线索捆绑在一起。 一个未连接的线从 `cuCtxGetCurrent` 接收空控。

在 RTX 3080, 上，一名工人初始化了 CUDA 并退出。 主线随后分配了设备内存并验证了 GPU 写入。 另外四条线索继续读取同一设备属性，主线三次重设并重新创建主上下文，并在每次重置后验证了 GPU 回溯。 [硬件测试](../tests/cuda_device_discovery_threads.c) ° [NVIDIA 上下文 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

<a id="shared-primary-context-and-per-thread-capture"></a>
### 共享主上下文和每条抓取

主机线索可以绑定设备主上下文，交换 CUDA 流和其中的事件，并发布 GPU 操作。 清晰的上下文、 流和事件同步快照提交了工作，并在栅栏等候期间释放 Driver 哑巴。 现有的同步副本和资源回收使用所订购的 Vulkan 队列。

RTX 3080 验证了一个交叉线索事件，而另一个线程创建并摧毁了一个事件。 两个同时出现的每个线索默认串存生成了不同的图表并重播了 128 预想的字节。 一个线程本地抓取只能通过启动线结束，而一个清晰线索上的松动抓取则被转到另一个线程。

[硬件测试](../tests/cuda_host_function.c) · [捕获测试](../tests/cuda_multihost_graph.c) · [NVIDIA河 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__STREAM.html)

<a id="companion-libraries-on-multiple-host-threads"></a>
### 多个主机线索上的合作库

cuDNN、cuFFT、cuSOLVER、cuSPARSE、cuBLAS和cuBLASLt支持对共享主上下文的线程进行单独的控点或计划。 cuDNN-人口众多的CUDA图通过另一个主机线上的Driver图形克隆保持其保留的执行计划，包括在释放计划的客户端后。两个cuSPARSE主机线运行着14 CSR和CSC SpMV 病例，并进行了CPU参考查询。两名 cuBLASLt 工人完成了 CUDA GEMM 和描述回归。 经典 cuBLAS 也接受一个共享控点，当控点 CUDA 上下文在每条线上时，RTX 3080 测试使用一个共同的清晰流，并匹配两个主机线上的8个有保护的 SGEMM 值。 共享控点的应用程序会协调其流、 工作区和数学模式的更改。

[cuDNN 图形回归](../tests/cudnn_graph_cuda.c) · [cuSPARSE SpMV 回归](../tests/cusparse_spmv.c) · [共享 cuBLAS 回归](../tests/library_streams.c) · [NVIDIA cuBLAS 线程安全](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#thread-safety)

<a id="runtime-primary-context-selection"></a>
### Runtime 主要上下文选择

`cudaInitDevice` 初始化设备主上下文并保存调用线索当前上下文。当 `cudaInitDeviceFlagsAreValid` 已经设置。 `cudaSetDevice` 将主要环境与 `cuCtxSetCurrent` ,包括明确 Driver 上下文为当前。 Runtime 业务继续使用相同的互换规则下的现有明确上下文。

[Runtime 国旗和 GPU 回溯测试](../tests/device_flags.c) · [NVIDIA Driver和Runtime插座](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-runtime-api/group__CUDART__DRIVER.html)

<a id="device-reset-and-context-lifetimes"></a>
### 设备重设和上下文寿命

Driver 输出 `cuDevicePrimaryCtxReset` 和 `cuDevicePrimaryCtxReset_v2` , 包括版本化的入口查询。 一次主要重置等待队列设备的工作，并退出旧的主上下文 ID 及其资源。 保留引用仍然可以释放，而明确的 Driver 上下文保存着资源。

当调用器匹配并保存其它线程上的不透明上下文处理时，破坏一个明确的上下文会弹出当前条目。 使用破坏当前上下文的报告 Driver 或 Runtime 错误的操作 709. 一个对等点可以弹出控点并恢复 GPU 的工作。硬件测试使用 NVIDIA ' s CUDA 12.9 头文件在恢复之前和之后检查公开错误路径和内存回溯。 [上下文寿命测试](../tests/cuda_device_discovery_threads.c) - [NVIDIA 上下文 API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__CTX.html)

`cudaDeviceReset` 及其失效的别名 `cudaThreadExit` 在下一个需要设备上下文的操作中重新启用 Runtime。 主要上下文的常规配置、 锁定的主机资源、 流、 事件、 图和装入模块被回收。 从默认或清晰的内存集合中发出的活流排序分配在 Runtime 重设中，需要明确的自由。当一个明确的 Driver 上下文为时，Runtime 重新卸载其 Runtime - 装入的内核模块，并清除 Runtime 启动状态。 上下文及其 Driver 对象保持实时。 注册的 Fatbin 元数据在重新启用后生存并提供内核镜像。

在RTX 3080,客户中，NVIDIA CUDA 12.9头文件对Driver重置 ABIs、推迟原始保留释放、普通分配清理以及通过Runtime重置的默认和定制集合分配的存续进行了验证。 注册内核测试在重置和检查259 GPU结果和输出保护后重新装入了同一个fatbin桶项。原NVIDIA型和XLU样本完成了Runtime重置调用。

[重设测试](../tests/device_reset.c) · [NVIDIA Runtime 重设](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__DEVICE.html#cudaDeviceReset) · [NVIDIA 主上下文重置](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__PRIMARY__CTX.html#cuDevicePrimaryCtxReset)

<a id="context-local-storage-and-profiler-control"></a>
### 本地存储和配置控制

Driver 将 CUDART 上下文本地存储 v0301 表通过 `cuGetExportTable` 曝光。 存储范围被覆盖到上下文中。 RTX 3080 测试在回调返回和主上下文重置销毁期间进行了检查。 其他私人出口表格需要个人支持。 [主机测试](../tests/context_local_storage_cpu.c)

`cuProfilerStart`、`cuProfilerStop`、`cudaProfilerStart`和`cudaProfilerStop`暴露了剖析器控制 ABI。在 RTX 3080 中，测试核实了 Driver 上下文验证，通过两个接口进行了搜索和重复调用，没有附加剖析档器。 [配置测试](../tests/cuda_profiler_control.c)

<a id="cupti-launch-activities"></a>
### CUPTI启动活动

`libcupti_nvk.dylib` 显示 CUPTI 12.9 活动子集有调用器自有的缓冲、记录迭代、冲洗和整个流程的投放记录。 Driver 和 Runtime 内核启动记录带有相关身份。 上下同时的内核追踪显示Kernel9 记录，其中的ID和Vulkan 设备时标都绘制在主机单声钟上。 队列、 提交和完成时间被报告为未知。

注册回调，启用 Driver 和 Runtime 活动类型，并启用一个活的同步内核 CUDA 通过 `cuptiActivityEnableContext` . 在停止活动之前使已启动的工作同步化并冲刷。全球同时启动核心和额外活动类型需要得到进一步支持。 RTX 3080 常规固定检查 Runtime 启动，每行默认流 Runtime 启动和直接启动 Driver 通过《公约》 PTDS 入口。 它验证相关性，匹配 CUDA 结果和防护，零下降记录，以及停止在禁用后收集。 调回订阅、度量和剖析器整合在此启动子集之外需要单独的资格认证。 [RTX 回归](../tests/cupti_runtime_driver_join_gpu.c) · [CUPTI 12.9活动 API](https://docs.nvidia.com/cupti/12.9/api/group__CUPTI__ACTIVITY__API.html)

<a id="cuda-stream-identity"></a>
### CUDA 流身份

`cuStreamGetId`、 `cudaStreamGetId`、 `cuStreamGetDevice` 和 `cudaStreamGetDevice` 识别流及其设备。 Driver 和 Runtime 共享 IDs。 清晰的流将他们的ID保存在生命中。 遗留的流每个上下文都有ID, 而每个主机都有一个 ID- thread/context 配对。RTX 3080 测试涵盖默认流编译模式、 上下文 push/pop、 流娱乐、 设备零以及 CUDA 12.0 和 12.8 解析器边界。 [流体测试](../tests/stream_metadata_identity_gpu.c)

<a id="cuda-graph-capture-and-replay"></a>
### CUDA 图捕获和重播

Driver 和 Runtime 串流捕捉 APIs 能够添加或替换捕获流的未解决依赖关系。 替换可以清除边框。 从源流依赖关系组中明确删除的分支可以在捕获结束时保持分离。 稍后排队的分支仍需要加入捕捉。版本的 APIs 通过抓取和查询包含支持的边缘注释，包括抓取的事件依赖性。 可执行的图形需要普通的全序列边。 程序依赖性不计为分支连接。 RTX 3080 固定值重播了由此产生的 DAG 并检查未合并的分支与新工作的拒绝情况。 [流捕获回归](../tests/cuda_graph.c) - [CUDA 12.9 Driver 流](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__STREAM.html)

Driver 和 Runtime 共享图形控点。 清晰或每条路径流可以捕捉 CUBINE 内核、 打字设备填充、 设备复制件和从 SDK - 分配的固定主机缓冲区的无同步副本。 捕获的标准事件包含叉子和连接的依存性。 图表检查报告节点类型、 依存性、 边缘说明和无流入边缘的结点。Driver 和 Runtime 根查询反映依赖性删除和恢复，支持只进行点数和捆绑的数组查询。 [根和填充回归](../tests/cuda_graph_memset_nodes.c)

抓取可使用 Driver 或 Runtime `StreamBeginCaptureToGraph` 将内核和填充到已有的图表中。 所提供的依赖度用作初始抓取边界。 RTX 3080 回归检查重复抓取、 返回的图形控点，以及销毁源图后执行。 [抓图回归](../tests/stream_capture_to_graph_rtx.c)

Driver `cuGraphAddKernelNode` 和 `_v2` 和 Runtime `cudaGraphAddKernelNode` 接受 `kernelParams` 数组或装入 `extra` 缓冲。 Driver 和 Runtime 可执行设置也接受两种格式。 节点创建和更新使用 Cubin 参数元数据复制参数字节。 直接 `cuLaunchKernel` 可以从包装缓冲中启动或捕获。RTX 3080测试检查缓冲范围、链 Driver 和 Runtime 库内核，并在更改调用方的参数存储后核实保密结果。 [内核节回归](../tests/cuda_graph_exec_kernel_params.c)

Driver `cuGraphKernelNodeGetParams` 和 `cuGraphKernelNodeSetParams` 支持原始和 v2 ABIs。 Getter 以最近提供的格式返回节点所有参数。 设置器复制参数并更新源图。 经证实的可执行文件保留其快照。 在活动流捕捉过程中的更新仍然打开。 [Driver 源节回归](../tests/cuda_graph_kernel_node_params_gpu.c)

Runtime `cudaGraphKernelNodeGetParams` 和 `cudaGraphKernelNodeSetParams` 保存已注册的主机功能和 `cudaKernel_t` 标语，以及指针组和包装参数。 Runtime - 创建或捕获的节点通过克隆和源编辑保留其功能标语。 RTX 3080 测试使用已注册的主机根和库内核，然后在克隆、修改、捕捉和重播后检查 CPU - 预期值。使用节点时保持原Runtime登记或库的活性。 [Runtime 源节回归](../tests/cuda_graph_kernel_node_params_runtime_gpu.cpp)

Kernel 节点查询报告支持的集、 合作启动和优先属性。 Driver 和 Runtime 克隆了支持的图形表层，并用其直接源图解析结点。 RTX 3080 检查覆盖不同的控点、 复制依赖性和内核参数、 多代映射，并在销毁源后重播。 带有分配或自由节点的图表被克隆人拒绝。 [图形克隆回归](../tests/cuda_graph_clone.c)

Driver 和 Runtime 子节点嵌入其输入图的深处副本。 验证快照将嵌入节点和依赖性，而执行文件保留了在源图销毁后重播所需的工作。 RTX 3080 回归将两个独立的矢量进行跨子边界的添加，并检查嵌入的克隆映射和所有权。 嵌入的图形不包括分配和自由节点。 [子图回归](../tests/cuda_graph_child.c)

删除图节点时会移除与其相连的依赖边，已实例化的可执行图仍可运行。
无内存分配和释放节点的图支持节点删除。替换可执行图中的子图要求节点
顺序、类型和依赖一致。RTX 3080 回归测试验证了替换前后排队的两次启动，
即使源图被编辑和销毁，各自仍写入预期的字节。
[图变更回归测试](../tests/cuda_graph_mutation.c)

Driver `cuGraphExecUpdate` 和 Runtime `cudaGraphExecUpdate` 支持整体更新
可执行图中的多层子图。更新成功时安装完整的执行快照，并保留原始节点句柄
和启用状态。子图拓扑不兼容时，原执行图仍可启动。替换下来的快照在已排队
的启动完成后释放。使用 NVIDIA CUDA 12.9 官方头文件的 RTX 3080 测试覆盖
两层子图、更新前后不同的 GPU 输出，以及拒绝更新且销毁源图后的重放。
主机测试验证了嵌套用户对象的生命周期。
[RTX 3080 测试](../tests/cuda_graph_child.c) · [主机测试](../tests/cuda_graph_user_object_host.c) · [CUDA 12.9 Runtime 图接口](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

通用 Driver 和 Runtime 节点设置器可以在克隆所有权下替换源子子图。 先前的即时执行器保留了它们的快照。 RTX 3080 测试检查了重新恢复之前和之后的嵌套启动输出以及保留参数字节的处理。 [源子节点更新测试](../tests/cuda_graph_node_set_params.c)

版本的 Driver 内核参数设置器和 Runtime 设置器更新了未来可执行图的发布。 它们接受同一 CUDA 上下文中的不同的内核，并根据其 CUBIN 签名复制参数。 RTX 3080 测试由官方头文件组成，覆盖以不同参数数和大小、 交叉文本拒绝、 已经排队的启动、 调用器参数变化和源图独立替换函数。参数阵列使用 `kernelParams`。 动态平行性仍然打开。 [可执行内核参数测试](../tests/cuda_graph_exec_kernel_params.c)

Driver 和 Runtime 图APIs 创建并查询 8-bit, 16-bit, 和 32-bit 间距节点，并更新其源值或可执行参数。 编辑适用于随后的启动并保存已排队执行的快照。 可执行文件可以在相同的分配类型中切换目的地。 单维节点可以改变宽度和元素大小。 两维更新可以保留宽度、 高度、 投放和元素大小。RTX 3080 固定检查键入填充、行垫、目的地更改和参数拒绝。 [图形映射回归](../tests/cuda_graph_memset_nodes.c)

Driver 和 Runtime 也暴露了清晰的记录，等待节点并通过捕获流上的外部事件标记捕捉它们。 记录节点可以刷新每次重播的时间戳。 等待节点使用共享设备队列上的最新记录提交文件，包括该设备上其他 CUDA 上下文的事件。图节点和可执行节点设置程序更新了它们自己用于未来启动的快照。 保持节点引用的事件在使用它们时保持生命状态。 RTX 3080 回归删除了一个较早的源节点，然后更新剩余记录或等待可执行的节点。 它核查源节点保留了它的事件，排队的跨流依赖性在原始事件的删除中得以幸存。 [可执行事件设置回归](../tests/cuda_graph_exec_event_setters.c)

Driver 和 Runtime 图形执行程序支持启用或禁用内核、 memset 和 memcpy 节点。 禁用节点会被跳过，而其依赖性仍留在执行命令中；每个可执行文件都保留独立的标记，即时启动，兼容的完整更新则保存当前标记。 此子组接受用于即时化的图表中的节点控点，并拒绝删除的节点和不支持的节点类型。 焦点固定也检查克隆启动的和启用的。 Driver 和 Runtime 声明符合其公开 ABI . [可执行节点启用回归](../tests/cuda_graph_node_enabled.c) · [CUDA 12.9 Runtime 图APIs](https://docs.nvidia.com/cuda/archive/12.9.2/cuda-runtime-api/group__CUDART__GRAPH.html) 集中的固定点传递 RTX 3080.

CUDA 11.3 Driver 和 Runtime 用户目标 APIs 支持共享引用，将所有权转换为图形和不同步销毁。 图形克隆、 可执行快照和队列启动保留了它们使用的引用。 RTX 3080 测试在销毁源代码和克隆后重放一个捕获的填充，校验输出，在销毁可执行文件后观察到一个完全的破坏信号。 [图形用户对象主机测试](../tests/cuda_graph_user_object_host.c) ° [CUDA 11.3 ABI试验](../tests/cuda_user_object_abi.c)

使用标记 0 的验证保留了与图形控点无关的抓取内核参数。 重放验证复制和填充范围及内核控点，然后将图表按表情顺序提交到共享的 GPU 队列中。 兼容更新取代了用于未来启动的快照。 失败更新保存了可执行文件。 保留内核及其模块在执行过程中使用的设备缓冲。

开 RTX 3080, 与官方对立的客户 CUDA 12.9 头领抓住一个七节 DAG 两条流有7个边缘。 抓取目标时未触及。 测试了两个重放 258 整数结果和保护词，包括修改被钉住的输入数据并用数值参数捕捉。 额外的检查覆盖了无效性、 未加入的流、 自由的复制目的地、 可执行更新和 perthread Driver 查找 ABI 。图形事件测试计时了两次重播、核实结果和在制片流和消费图上保护，并检查了独立的图形和可执行事件更新。在提交任何节点之前，被摧毁的事件被否决。替换事件恢复了可执行文件。 A Driver 测试在主上下文的待决事件的明确背景中等待。 cuBLAS FP32 GEMM 续续 cuDNN ReLU 重播产生了所有四个预期结果并保存了两个保护区 [图表测试](../tests/cuda_graph.c) · [跨库测试](../tests/library_streams.c) · [NVIDIA图 APIs](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html)

Driver 和 Runtime DOT 出口商为所捕捉的图形撰写节点 IDs, 依赖关系、 内核名称和传输方向。 动画输出包括启动尺寸、 内存操作大小、 流事件和节点控点以及边缘注释。RTX 3080 回归，由正式 CUDA 12.9 头文件在所捕捉的复制件、填充和内核图上验证出口情况，包括验证和操作系统错误，然后成功重放同一图。 [DOT 回归](../tests/graph_dot.c)

抓取路径覆盖每个图形的一个主机线索和一个上下文。 抓取的主机缓冲必须是 SDK - 分配和固定的。 可选传输、 设备侧图启动、 交叉设备事件等待、 外部网状和用于其他节点类型的设置仍然打开。 [图形内存节点](#cuda-graph-memory-nodes) 有单独的覆盖。

<a id="cudnn-backend-reduction-storage"></a>
### cuDNN 后端减少储存

ADD、MUL、MIN和MAX的削减接受FP16、BF16和FP32的独立的输入进步。它们积累并在FP32中存储。FP32的结果可以直接捆绑起来或储存在工作区进行下游操作。RTX 3080前端 v1.33.0的固定检查直接检查ADD的结果、虚拟MAX的结果以及MIN和MUL的两种输出表。它用两个 16-bit 格式的修改输入校验粘贴和 CUDA Graph重放。 后端描述符在定稿时拒绝不支持的运算符，可以在被拒绝的运算符之后校正和定稿。 [前端减少回归](../tests/cudnn_frontend.cpp) - [cuDNN 图形支持面](https://docs.nvidia.com/deeplearning/cudnn/latest/developer/graph-api.html)

<a id="cudnn-convolution-captured-into-cuda-graph"></a>
### cuDNN 变异成 CUDA Graph

已包装的 FP32 NCHW / OIHW 启动使用 104-byte v2 参数块。 FP16、 BF16 和标注的 FP32 启动使用 152-byte v3 块块，有独立的源、过滤器和目的地长。 捕获的每个节点按值保留其参数。 通过重播保持 cuDNN 控点和设备配置。

开 RTX 3080, 横跨两个流的图形 1 × 1 变换到 y = 3x. 每次重播都运行错误计算，输入梯度变换和重量更新 GPU 。主机检查了更新前的错误和输入梯度，以及相对于 FP32 参考材料：在 25 更新，在 26th 重放，完全重放 3. 捕获记录了一个设备复制件和三个内核节点，并让目标未动，直到重放。 此结果覆盖了四个样的训练案例。 [遗产训练测试](../tests/cudnn_backward.c)

cuDNN 后端测试还捕获并重新播放了变速+bias+ ReLU 和一个清晰的引擎，每个计划都有 90 参考输出。后向数据和后向过滤器计划生成了 32 和 54 参考输出。每个重播都匹配 CPU 引用和测试检查输出保护。 [后端抓取测试](../tests/cudnn_graph.c) 和 [CUDA 流捕捉](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-programming-guide/index.html#creating-a-graph-using-stream-capture)

Rank-4 和 rank-5 革命支持匹配 FP32, FP16 或 BF16 在所有带有 FP32 计算和主机 FP32 alpha 和 beta 的张量上存储。 前方使用 IMPLICIT_GEMM。 后向数据和后向过滤器使用 ALGO_1。 过滤器被包装 OIHW / OHWI 或 OIDHW / ODHWI。 数据张量支持积极的不重叠元素步。 两种支持组、 步态、 放大、 交叉坐标和变速。遗留电话需要匹配存储。 后端计划还允许有 FP16 或 BF16 源和 FP32 目标的对子用于前方、 输入梯度和过滤梯度操作。

6个 RTX 3080 案例覆盖了所有三种存储类型，并投放频道第一和频道最后数据、1个遗留的前向输出和梯度传球以及2个后端计划重播每个案例。它们对照双精度 CPU 散射引用检查了 5,688 值。 FP16 和 BF16 匹配了参考存储比特。测试还检查了NAN目的地的零beta、非零beta、保护区和拒绝误差或尺寸过低的装配物，然后写作。 NVIDIA cuDNN 前端 v1.33.0 建造并实施了 FP16 和 BF16 NHWC 向前推进、输入梯度和过滤梯度，在一个计划中核查72 进一步值。 [后端和遗留测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA 变换配置](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnconvolutionforward)

Nd 设置和获取器的变换和过滤支持两个或三个空间轴。 遗留的 Nd 查询计算了相应的 rank-4 或 rank-5 输出形状，过滤器大小查询使用实际存储宽度。 三维内核使用 200-byte 参数块，输入、 过滤和输出则使用不同的长步。

六个 3D RTX 3080 核实的案件 17,136 前向输出和梯度值，并检查了粘贴边界保护。 它们覆盖 FP32 , FP16 和 BF16 ,投进 NCDHW 和 NDHWC 数据，打包 OIDHW 和 ODHWI 过滤器，组合和放大，零和非零beta，以及 2 CUDA 使用已修改的输入重放图。 NVIDIA cuDNN 9.28.1 头文件开的是同一个套房两个 NVIDIA cuDNN 前端 v1.33.0 图表已校验 144 或 FP16 和 BF16 输出和梯度，使用推理的前形、不对称的深度斜体，以及 NDHWC 数据。 [遗产和后端测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA Nd 革命 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html#cudnnsetconvolutionnddescriptor)

<a id="folded-convolution-and-2d-fft-backward-data"></a>
### 折叠变现和 2D FFT 后向数据

\ `cudnnGetFoldedConvBackwardDataDescriptors\` 为 FP32、 四级、 二维互相关和单位放大而建构折叠和变形。 RTX 3080 回归后，通过过滤折叠、 dY 折叠、 后向变形和梯度演化，跟随返回的描述符。

遗留的 FP32 \ `FFT_TILING\` 路径使用 cuFFT R2C 和 C2R 变换，以在句柄流上提供的工作区中积累 2D 瓷砖。 RTX 3080 检查将 17,226 梯度与 NCHW 和 NHWC 的直接变异进行比较，包括组合式变速、 步态、 放大、 过滤器逆转、 alpha/beta 和填充区保护。 最大绝对错误是 1.79e-7. 此路径返回 CUDA 图捕获中的\ `CUDNN_STATUS_NOT_SUPPORTED\`。[FFT 硬件测试](../tests/cudnn_conv2d_backward_fft_gpu.c) 和 [折叠硬件测试](../tests/probes/cudnn_folded_conv_backward_data_probe.c)

<a id="legacy-convolution-algorithm-queries-timed-search-and-bias-gradient"></a>
### 遗留的演算法查询、时间搜索和偏差梯度

遗留的算法最大数和 v7 查询显示每个方向有一个可运行的算法。 向前选择 IMPLICIT_GEMM。 两种梯度都选择 ALGO_1。 它们使用零工作区、 确定性输出和 FMA 数学。 记录时间为零，因为查询没有基准。 描述符存储了所有四种公开数学偏好，结果报告了 FMA 模式的实施。v7查询写下一个记录，即使调用器提供更大的数组。

3 Find 和 3 FindEx 调用 CUDA 流中可用的候选人基准。 查找设备上的临时 shows。 FindEx 使用调用者的缓冲并覆盖目标。 两者都运行一次热量并报告以 GPU 事件衡量的三次处决的平均毫秒。 它们等待停止事件后返回，拒绝对控件流进行主动捕捉。无工作区被视为零容量。 每一个方向目前都有一个确定性的零工作区 FMA 候选人。 [NVIDIA cuDNN 变迁搜索 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.21.1/api/cudnn-cnn-library.html#cudnnfindconvolutionforwardalgorithmex)

一个根据官方 cuDNN 9.28.1 头文件编辑的客户检查了 48-byte 算法结果 ABI, 询问了12 等级、储存类型和布局组合的所有三个方向，并在 RTX 3080. 上执行了返回的算法，它检查了无效的查询能力和形状、 首选往返旅行、 未写第二记录和数字结果。同一客户端对 12 配置的所有六个查找和 FindEx 入口进行计时。 它将 7,608 FindEx 输出与独立的 CPU 引用和检查保护区、 结果能力、 串流完成、 无效的间隔、 重叠和抓取拒绝进行对比。 测试了默认流和清晰的无阻断流。 [革命倒退](../tests/cudnn_graph.c)

`cudnnConvolutionBackwardBias`通过FP32累积和主机 FP32 缩放的分批和空间位置减少每个频道。输入梯度和偏差梯度使用匹配的 FP32、 FP16 或 BF16 储存。 Rank-4 和 rank-5 数据可能使用不重叠的正步。输出形状有单吨的分批和空间尺寸。6次 RTX 3080 测试检查了 54 偏差梯度值、 投影和卫士，每频道输入 195 或 525。 测试覆盖了 0 beta , 现有 NaN, 非零beta , 事件排序，CUDA Graph , 输入被修改，之前的拒绝写着坏形状、 缩放和重叠。 [遗留物ABI和硬件测试](../tests/cudnn_graph.c) · [NVIDIA 遗产演变](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-cnn-library.html)

### cuDNN 融合卷积与偏置

显式选择 `IMPLICIT_PRECOMP_GEMM` 时使用现有 GPU 卷积内核，调用方工作区大小为零。
`cudnnConvolutionBiasActivationForward` 的 FP32 路径支持两种隐式卷积算法
搭配 ReLU，以及 `IMPLICIT_PRECOMP_GEMM` 搭配 IDENTITY。IDENTITY 保留卷积、
残差与偏置之和中的负值。

RTX 3080 回归将普通 PRECOMP 前向和各支持的融合组合与 CPU 参考值对比，
覆盖独立和原地残差，并验证 IDENTITY 搭配错误算法时输出保持原值。
[GPU 回归](../tests/cudnn_convolution_bias_activation.c) ·
[NVIDIA 融合卷积 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnconvolutionbiasactivationforward)

<a id="cudnn-typed-legacy-activations"></a>
### cuDNN 键入的遗留启动

Sigmoid、Tanh、ReLU、Clipped ReLU、ELU 和 Swish 的前向、反向支持 FP32、FP16、BF16 张量，使用 FP32 计算。RTX 3080 上的四维测试覆盖独立步幅、保护区、NaN 行为和 alpha/beta 累积。五至八维按模式、维数和存储类型组合，共 72 组前向、反向结果与 CPU 参考值相符。超过五维时，空间轴须紧密排列。无效布局、分配空间不足、形状不匹配和部分重叠会在写入前被拒绝。六维 FP16 和 BF16 图在销毁描述符后更换输入并各重放两次，另一个流通过事件等待计算结束。[四维激活测试](../tests/cudnn_activation.c) · [五至八维激活测试](../tests/cudnn_activation_rank5_gpu.c)

<a id="mixed-precision-convolution-graphs"></a>
### 混合精度变速图

后端点 ADD、SUB、MUL、DIV、EXP、LOG、ABS、NEG、IDENTITY、SQRT、RSQRT、RECIPROCAL、MIN、MAX和ReLU使用独立的FP32、FP16和BF16 温度存储法的FP32数学。内核只有在写出低精度张量时，才使用所宣布的宽度和长距和圆形来读。广播在扩展轴上使用零步。 虚拟 FP32 变速结果通过以下操作保持 FP32 , 直到图形指定一个狭窄的目的地。 图形使用不同的内核启动和工作区来进行虚拟反射。NVIDIA cuDNN 前端还核查了SUB、DIV、EXP、LOG、ABS、NEG、IDENTITY、SQRT、RSQRT、RECIPROCAL、MIN和MAX,并输入了FP16、BF16二进制广播存储和FP32产出。MIN/MAX以默认纳纳民族币模式忽略了一个纳民族民族，并按PTX的规定命令为负数和正数零。GEN_INDEX 沿所选轴写入 INT32 坐标。 整数比较接受播放 INT32 输入，并写入行标的 BOOL shor 包装八个元素，每个字节，最小值比特先写。 BINARY_SELECT 支持广播包装前置，匹配 FP32、 FP16 或 BF16 设备 1040 存储，和 FP32 主机 scalorends。 [NVIDIA cuDNN 后端图形文档](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.6.0/developer/graph-api.html)

RNG后端操作生成了rank-1至rank-5FP32张量的伯努利面罩。它接受INT64描述器种子值或INT32/INT64设备种子，并在每次启动时读取INT32/INT64设备抵消。 RTX 3080测试镜像验证了CPU Philox引用、投放输出卫士和CUDA图在更新设备偏移后进行重播。 [后端 RNG 测试](../tests/cudnn_graph.c) · [NVIDIA RNG说明性合同](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-rng-descriptor)

在RTX 3080, NVIDIA cuDNN 前端v1.33.0 验证的216 FP32前向输出和梯度中，FP16或BF16前端输入在2D和3D.多图中捕捉了四张前端图，FP32偏差ADD,将MUL和ReLU作为四个CUDA图节点播放，每个图中使用的两幅重播改变了输入和偏差。全部 216 FP16 / BF16 输出值和目的投手匹配 CPU 引用。 在 37 比较中，变速中间体的过早四舍五入会改变最终值。 3D 图形也为 ReLU 提供了狭义的乘法结果。 [前端测试](../tests/cudnn_frontend.cpp) · [NVIDIA 图形数据类型](https://docs.nvidia.com/deeplearning/cudnn/v1.12.0/developer/graph-api.html)

<a id="device-linking-on-the-rtx-3080"></a>
### RTX 3080 上连接的设备

macOS nvJitLink 库导出 NVIDIA ' s CUDA 12.9 头文件使用的所有 14 调用目标，包括版本查询。其他 13 未翻译的拼写也可用于动态查询。本次审计涵盖 12.9 头文件 ABI。 旧小版本符号名称和额外输入格式需要单独测试。

NVIDIA 未经修改 `jitLto.cpp` 从 CUDA 样本 v12.9 汇编a SAXPY 内核及其设备功能分开 NVRTC 程序。 库将两者链接 LTO IR 模块进入 CUBIN 和 Driver 执行 RTX 3080. 两者 SDK 头文件和原件 NVIDIA 头文件构建了这个例子。 4,096 打印 FP32 结果与样本六位数输出精度的独立引用匹配。 4个同步链接控点还生成了不同的名称 PTX 内核不跨越其产出。 [NVIDIA CUDA样本 v12.9源](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

第二个客户端检查了 257 整数结果，input/output 卫兵检查了三个路径的一条清晰流。 它连接了内存和一个文件的两个 PTX 模块，连接了两个 NVRTC LTO IR 模块到 Cubin , 并要求连接这些 IR 模块中的 PTX 模块，然后再将其传递给另一个 nvJitLink 控点来生成 Cubin。 链接的 PTX 大小包括它终止 NUL。无效的选项和缺少的架构以允许日志检索和销毁的控点返回了供应商错误。 空日志报告为零字节，他们的抓取者写了一个 NUL。 [公共链接测试](../tests/nvjitlink_public.c)

<a id="cublas-vector-routines"></a>
### cuBLAS 矢量常规

FP32 SAXPY、SSCAL和SGEMV和FP64 DAXPY、DSCAL和DGEMV用主机或设备端标量在控管流上运行，RTX 3080测试比照CPU预期，对矢量值、转换模式和正负增量进行比较，FP32 Sdot/Snrm2/Sasum和FP64 Ddot/Dnrm2/Dasum支持主机和设备结果绑定。RTX 3080 测试涵盖矢量步进、多区块缩小和大小星系的稳定规范。 `cublasDgemm_v2` 和 `cublasDgemmStridedBatched` 支持真正的 FP64 矩阵，包括主机或设备端标量、 转换和清晰流。 RTX 3080 回归检查 CPU 参考、 领先分解布、 批量和缓冲保护使用官方 cuBLAS 头文件。 内核使用每输出一条线，并串联 K. [FP64 GEMM 测试](../tests/cublas_dgemm_double_gpu.c)。

`cublasCgemm_v2` 和 `cublasZgemm_v2` 及其支架的变体使用间断的 C32/C64 矩阵。 RTX 3080 测试涵盖转接和共鸣转接、主机和装置复合电路、负批次进步、带有有毒输出数据的 `beta=0` 和缓冲保护区。 [复杂 GEMM 测试](../tests/cublas_complex_gemm_gpu.c)

`cublasDotEx` 使用 FP32 和 FP64 当操作、结果和计算都使用相同的支持类型时，点减少。官方标题测试使用主机 FP32 结果和一个设备 FP64 后，将进行不支持的检查。 `cublasSgemmEx` 用途 FP32 计算和默认 GEMM 主机卡路里算法。 20 RTX 3080 情况包括四对转体， FP32 input/output , FP16 输入 FP32 或 FP16 输出，并且 BF16 输入 FP32 或 BF16 输出。 [GEMM 测试](../tests/gemm_ex.c) [FP32 矢量测试](../tests/cublas_vectors.c) · [FP64 矢量测试](../tests/cublas_vectors_double.c) · [FP32减试](../tests/cublas_reductions.c) · [FP64减试](../tests/cublas_reductions_double.c)

Complex C/Z `dotu` 和 `dotc` 使用 sm_86 平行减法。测试涵盖 `dotc` 中第一个矢量的相交、正负增量、主机和设备结果模式、空矢量和保护值。 [复杂的点测试](../tests/cublas_complex_dot_gpu.c)

复合 C/Z GEMV 支持主机或设备端标量和已签名矢量递增的N、T和同质转换操作。 RTX 3080 测试对照 CPU 引用进行两种精度检查，并包括零卡路里情况。 [复杂 GEMV 测试](../tests/cublas_complex_gemv_gpu.c)

分批的 GEMV 支持 FP32、 FP64、 C32 和 C64. RTX 3080 测试，覆盖列主 `N`、 `T` 和 `C` 操作、 签名的批量和矢量步进、 主机和装置卡路里，并订购一个非阻塞流。 每个批量在句柄流上排队 GEMV。 输出矢量必须是独立的。 [批次 GEMV 测试](../tests/cublas_gemv_strided_batched_gpu.c)

<a id="cusparse-coo"></a>
### cuSPARSE COO

COO 标注符含有以零或一基行和列指数的 32- 或 64-bit 储存。 SpMV 和 SpMM 使用带有转换支持和积累 GPU 上重复坐标的FP32 或 FP64 值。 SpMM 接受行或列总密度数据和条纹。 6 RTX 3080 检查覆盖精度、 转换模式、 重复和未排序坐标以及空 SpMV。 [硬件测试](../tests/cusparse_coo.c)

<a id="cusparse-sparse-triangular-solve"></a>
### cuSPARSE 分散的三角形解析

通用 SpSV 路径解析方形 FP32 和 FP64 CSR 系统，其填充、 单位或存储的对角值，并转换支持。 它验证分析描述符，并接受句柄流上的主机或设备 alpha。 RTX 3080 检查覆盖四个案例、 混合指数宽度和基数、 矩阵值更新和输出保护。当前的内核连续处理解答，并报告无外部工作区。 [硬件测试](../tests/cusparse_spsv.c)

Real FP32 / FP64 SpSM 解答方形 CSR 系统，有多个右侧和行或列高密度标注符。 Strided 列使用 GPU 复制件和调用者提供的在句柄流上的工作区。 RTX 3080 测试覆盖转换，包括索引基、主机端和设备端标量，以及当 B 和 C 共享相同布局时的就位操作。 [SpSM 回归](../tests/cusparse_spsm_gpu.c) · [NVIDIA cuSPARSE SpSM](https://docs.nvidia.com/cuda/archive/12.9.0/cusparse/index.html#cusparsespsm)

<a id="cusparse-sddmm-and-legacy-conversion"></a>
### cuSPARSE SDDMM和遗产转换

SDDMM 支持真实 FP32 / FP64 CSR 或 COO , 32- 或 64-bit 指数，包括索引基数、 行和列的密度输入、 转换和主机或设备端标量。 其缓冲大小查询返回零外部工作区。 RTX 3080 与官方建立测试 cuSPARSE 12.5.10.65 头文件比较 3 CSR / COO 案件数量 CPU 参考和练习缓冲保护值。 [SDDMM 测试](../tests/cusparse_sddmm_gpu.c)

遗留矩阵描述符披露其类型、 填充、 对角和索引基属性。 `cusparseXcoo2csr` 计算 CSR 行从分类的 32-bit COO 行指数中抵消，`cusparseCreateIdentityPermutation` 写零基身份指数。 测试使用明确的流，覆盖零和一个基数、 空行、 重复、 短缓冲和部分重叠的分配。 [遗留物 cuSPARSE 测试](../tests/cusparse_legacy_gpu.c)

COO 排序命令按行、 列、 或列分别签名 32-bit 坐标。 它保留等坐标的顺序，并可以选择重新排序调用按键旁的调用。 RTX 3080 测试使用官方 cuSPARSE 头文件，检查两个命令、 重复的键、 签名的坐标以及拒绝的错配和短缓冲。 调用者提供缓冲大小查询返回的工作区。 [COO类回归](../tests/cusparse_legacy_sort_gpu.c)

CSR 排序在每行内重新排序列索引，保存重复的顺序并可选择更新排列。 它共享 COO 排序设备模块。 RTX 3080 上的测试包含零和一基索引、 空行和错误匹配的工作区拒绝。 [CSR类回归](../tests/cusparse_legacy_csr_sort_gpu.c)

CSRGEAM2 使用分类的 32-bit 指数、 独立索引基数和 FP32、 FP64、 C32 或 C64 值，添加了常规 CSR 矩阵。 工作区查询大小为计数缓冲。 结构阶段构造 CSR 行偏移和可选的非零计数。 数字阶段合并列并评价 `alpha * A + beta * B`。请求在主机内存中进行计数，在返回控件流之前完成结构阶段。 [CSRGEAM2 回归](../tests/cusparse_csrgeam2_gpu.c)

传统 S/D/C/Z BSRMM 和 BSRMV 接受宽度大于 1 的普通区块，包括行主区块或列主区块以及零基指数或单基指数。 BSRMM 使用列主密度操作符。 S/D 矩阵路径将 BSR 扩展至临时 CSR , 并在句柄流上运行 SpMM。 C/Z 矩阵乘法接受了非转换的稀有操作符和不转换或移植的稠密操作符。BSRMV 接受所有四种类型的非传输的稀有操作。 这些直径不使用临时设备存储。 RTX 3080 测试与官方头文件一起制作，覆盖主机和设备天花板、输出板、 NAN 目的地为零beta和图回放。 [BSR 回归](../tests/cusparse_bsrmm_gpu.c)

<a id="cusparse-bsr-triangular-solve"></a>
### cuSPARSE BSR 三角式解析

遗留的 S/D/C/Z BSRsv2 路径因子是全对角块，带有部分对角。 它使用调用器提供的设备工作区来进行分析和解析。 RTX 3080 测试覆盖了非传输的清晰流、 零和一基索引、 主机和装置指针模式、 需要行转换的密集对角块、 单位对角块、 结构和数值为零的对角块。复杂的测试镜像还对照参考解决方案核对同族体转换，并核实一个复杂的数字零轴。

[真正的硬件测试](../tests/cusparse_bsrsv2_gpu.c) · [复杂的硬件测试](../tests/cusparse_bsrsv2_complex_gpu.c) · [CPU 参考](../tests/cusparse_bsrsv2_oracle_test.c)

<a id="cusparse-bsr-solve-with-multiple-right-hand-sides"></a>
### cuSPARSE BSR 多个右侧解答

遗留的 S/D/C/Z BSRSM2 导出查询空间，分析 BSR 三角矩阵，解决多个密度极右侧的问题，并报告零点。 稀疏的操作没有被传输。 密的右侧和解决方案接受 `transX` 所选择的两种布局。 分析和解决使用控点的流和一个调用器提供的 128-byte-aligned 工作区。

RTX 3080 测试用例包括四个精度、下三角形和上三角形、零和一基指数、主机和装置alpha以及带有行交换的全对角块。 它验证了两种密度布局的斜体、不同的引线尺寸、元素对齐输入和输出地址以及基于一个结构和数字的零对角报告。

[RTX 3080测试镜像](../tests/cusparse_bsrsm2_gpu.c) · [ABI检查](../tests/cusparse_bsrsm2_official_abi.c) · [CPU 参考](../tests/cusparse_bsrsm2_oracle.py)

<a id="cusparse-csr-spgemm"></a>
### cuSPARSE CSR SpGEMM

分阶段描述、工作估计、计算和复制 APIs 支持未转换、未划线 FP32 或 FP64 CSR ,具有独立性 32-/64-bit 索引数组和零/ 一基索引。 通过空工作区查询其大小，以及执行每个阶段的设备缓冲。 RTX 3080 与 NVIDIA 12.5.10.65 头文件和检查 FP32 主机缩放，首字母为 C , FP64 设备端标量，与 C 相同的宽度模式、 分类输出、 产品计数，以及清晰流中的短输出拒绝。 当前 default/deterministic 内核将稀疏的工作连成一系列。 它限制输出轴到 4,096 和中间产品 16,777,216. 内存估计和再利用算法是开放的。 [硬件测试](../tests/cusparse_spgemm.c) · [NVIDIA SpGEMM API](https://docs.nvidia.com/cuda/archive/12.9.2/cusparse/index.html#cusparsespgemm)

<a id="cusolver-dense-cholesky-hardware-validation"></a>
### cuSOLVER 密密库尔斯基硬件验证

输入 `cusolverDn{S,D}potrf_bufferSize`、 `potrf` 和 `potrs` 电话及其 `cusolverDnX` 和折旧的通用等同器使用为 `sm_86` 汇编的相同的四个 CUDA 内核。 倍增 A 选定的三角形，并解决右侧每侧的溢出物 B。 工作区查询返回零。执行启动在句柄流上，在设备上写入 `devInfo` , 并保持其他三角形和弯曲垫的完整。 正数 `devInfo` 给出第一个非正数轴，使用一个基于单一的索引。 错误的尺寸返回 `CUSOLVER_STATUS_INVALID_VALUE` , 当提供独立、 有效的设备信息缓冲时报告负参数索引。

土著客户与NVIDIA cuSOLVER 11.7.5.82头文件相配，与macOS SDK链接，通过折旧通用电话CUDA图重播和被拒绝的维度核实了FP64高因数分数和两个右侧。X API 也传递了 FP32 137 × 137 矩阵，其中RTX 3080, 右侧为 131 , 相对于该输入的已知系数和解决方案没有误差。 64-bit API 参数在缩小到内核尺寸之前经过检查。 系数内核使用一个线程块。 大矩阵的性能不具有特性。求解器控件及其装入模块必须通过图重播保持实时。 [硬件测试](../tests/cusolver_cholesky.c) / [NVIDIA cuSOLVER 12.9.2](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html)

真正的 S/D `potrfBatched` 和 `potrsBatched` 入口读取设备指针阵列。 乘数报告每个矩阵有一个单独的轴状状态。 解密接受一个右侧，并报告一个设备状态。 RTX 3080 固定点覆盖精度、 单输入、 增长和单手边限制的上下两个系数。 [棒极了的考尔斯基测试](../tests/cusolver_cholesky_batched_gpu.c)

Complex C/Z Cholesky 使用相同的打印和通用 X 界面，并添加复杂的分批计数和解析。 RTX 3080 回归检查在三角方向和精确度中都包含 Hermitian conjugation。 键入和 X 解答覆盖多个右侧。 Batched 解答接受一个右侧。 工作区查询返回零。 [复杂的考尔斯基测试](../tests/cusolver_complex_cholesky_gpu.c)

<a id="cusolver-dense-lu"></a>
### cuSOLVER 密度LU

输入 `cusolverDn{S,D,C,Z}getrf_bufferSize`、 `getrf` 和 `getrs` 调用本地 `sm_86` 内核。 X 和折旧的通用界面支持 S/D. GETRF 与 L 和 U 覆盖一个 MxN 列主要阵列。 它在设备内存中储存 `min(M,N)` 单行轴，使用 32-bit 型API 和 64-bit 通用 APIs 的指数。 传递空点阵列选择未引用的系数。单一矩阵报告`devInfo`的第一个零点。

GETRS 使用提供的平方 LU 系数覆盖多个右侧。 它支持 N、 T 和 C 操作。 没有换行的参数化输入可能是无效的。 GPU 检查了对流范围，之后再写给 B。 这两种操作都保留了领先的二极分位墙和向句柄流的路径工作。 工作区查询报告为零。 `cusolverDnSetAdvOptions` 接受 `CUSOLVER_ALG_0`。

与NVIDIA cuSOLVER 11.7.5.82头文件一起汇编的客户对RTX 3080中APIs打字、X和CPU引用的PA=LU和已知X进行了折旧。 测试使用了5 × 7 和 7 × 5乘数，用131右侧的方形解析，包括一个FP64 137 × 137系统和两个CUDA图重编。他们检查了事件排序的传输、 轴索引、 粘贴、 单轴和所有右侧都保存的错误设备轴阵列。 C/Z号官方头条测试通过了 N/T/C 号轴和 RTX 3080. [复杂的 LU 回归](../tests/cusolver_complex_lu_gpu.c) [硬件测试](../tests/cusolver_lu.c) · [NVIDIA XGETRF](https://docs.nvidia.com/cuda/archive/12.9.2/cusolver/index.html#cusolverdnxgetrf) 号未插入的 N 号解答

未修改的 NVIDIA 打字和 X 示例也与预期的解决方案运行，包括最终的 `cudaDeviceReset()` 调用。 输入的示例没有使用轴线。 X 示例使用了部分轴线，并返回 `info = 0` 和 `[3, 3, 3]`。 [键入示例](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/getrf/cusolver_getrf_example.cu) 和 [X 示例](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSOLVER/Xgetrf/cusolver_Xgetrf_example.cu)。

<a id="cusparse-spmv-hardware-validation"></a>
### cuSPARSE SpMV 硬件验证

测试共进行了7个CSR和CSC配置，输出为1,543。FP32的最大绝对误差低于1.53e−7和FP64,与5.56e−15的双精度累积相比低于CPU。测试涵盖32/64-bit阵列，这些阵列有独立宽度、零和一基指数、长空压缩段、转换乘法和非零beta。设备端标量被上传到一个无阻隔的流上，消耗在另一个流上，并随后按事件顺序进行回溯。 在输入前拒绝了一个小目标、 重复输入和输出以及无法读取的卡路里。 被钉住的 NVIDIA CSR 样本也在不修改源码的情况下建立和运行。 它无条件地分配了所报告的工作区，所以 Runtime 返回成功，并且为 `cudaMalloc` 零字返回一个空指针。 [SpMV 测试](../tests/cusparse_spmv.c) · [NVIDIA CSR样本](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmv_csr/spmv_csr_example.c)

<a id="cusparse-spmm-hardware-validation"></a>
### cuSPARSE SpMM 硬件验证

macOS 库导出 53 下使用日刊 448 公职 cuSPARSE 12.5.10.65 头文件。 使用头文件检查的客户端已编译 5,967 7个组合中的结果 RTX 3080. 双精度的最大绝对差异 CPU 参考文献 1.50e−7 下使用 FP32 和 4.45e−16 下使用 FP64 ,并进行整数。这些案例覆盖了A级广播、B级广播和配对输入的分批内容。它们还检查了独立的传输、行和列的布局、布局、空的 CSR , 0 beta 与 NaN 目标相匹配，设备端标量在跨流事件之前被传输。超过输出批次和短端被拒绝。 CSR ALG3 复选时返回相同的字节。 NVIDIA CSR SpMM 样本已编译并传递，且未对源进行修改。 [SpMM 测试](../tests/cusparse_spmm.c) · [NVIDIA CSR样本](https://github.com/NVIDIA/CUDALibrarySamples/blob/6b378d54ad7dad3ce79b84339189b2c403582fd9/cuSPARSE/spmm_csr/spmm_csr_example.c)

<a id="cusolver-inversion-from-a-cholesky-factor"></a>
### cuSOLVER 从Cholesky 系数转换

`cusolverDnSpotri` 和 `cusolverDnDpotri` 颠倒了原因数正对数正对数矩阵，工作区查询返回 `n*n` 弧度元素。 RTX 3080 测试覆盖三角形和精度、 无阻隔流、 工作区界限、 零对角状态，并保存未使用的三角形和前位三角形。 [硬件测试](../tests/cusolver_potri.c)

<a id="cusolver-dense-qr"></a>
### cuSOLVER 密度QR

键入 `cusolverDnSgeqrf` 和 `cusolverDnDgeqrf` 路径因子加列主序矩阵在句柄流上。 它们将 R 和Householder 反射器写入 A , 并写入设备存储的系数和状态。 工作区查询返回零。 RTX 3080 测试对 CPU 重建和正弦化进行了高、宽空 FP32 和 FP64 矩阵的验证。 类型 C/Z QR 支持复杂的 FP32 和 FP64。`cusolverDnXgeqrf` 通用界面在 A、 tau 和计算类型匹配时，以零主机和设备工作区匹配实数和复数的内核。 64-bit 界面对设备内核 32-bit 索引限制进行维度验证。 复合 RTX 3080 测试检查重建、 均匀性、 对等级以及 A. S/D ORGQR 和 C/Z UNGQR 窗体 Q。RTX 3080测试系数高而宽，从所生产的GPUQ和R中重建源头，并核查Q正弦性、主要尺寸垫面和工作区。C/Z测试检查复合体的重建、部分反射计数、零反射计数、平板和对短工作区的拒绝。S/D ORMQR将存储反射器应用到带有left/right和N/T/C选择的加插式C。12 RTX 3080组合都针对明确的CPU Q。最大的错误是3.90e-7 (FP32)和8.89e-16 (FP64),C/Z UNMQR涵盖双方和所有三种行动，用正式头文件建造的测试镜像针对明显的复杂Q通过了12 RTX 3080。最大的绝对错误是3.63e-7 (C32)和4.97e-16 (C64)。[GEQRF 测试](../tests/cusolver_qr.c);[Xgeqrf 测试](../tests/cusolver_xgeqrf_generic_gpu.c);[复杂的 QR 测试](../tests/cusolver_complex_geqrf_gpu.c);[ORGQR 测试](../tests/cusolver_orgqr.c);[UNGQR 测试](../tests/cusolver_complex_ungqr_gpu.c);[ORMQR 测试](../tests/cusolver_ormqr.c);[UNMQR 测试](../tests/cusolver_complex_unmqr_gpu.c)。

<a id="cusolver-symmetric-and-hermitian-eigenpairs"></a>
### cuSOLVER对称和Hermitian eigenpairs(对称)

输入 `Ssyevd` , `Dsyevd` , `Cheevd` 和 `Zheevd` 电话和通用 `Xsyevd` 以本地语言运行环形雅各比旋转 `sm_86` 内核 cuSOLVER 控件流。内核读取选定的三角形，返回在 A 列中用可选的源码排序真实的源值。 RTX 3080 通过测试 108 对于三角形、向量和仅使用eigenvalue 模式、极端尺度、矩阵填充区和工作区不足的情况。 CUDA 12.9 头文件验证了 10 个输入和通用函数符号。 数字测试镜像通过顺序覆盖矩阵 64. 四个 order-64 运行中的最大常规剩余值 4.65e-7. 更大的矩阵和性能仍然需要硬件验证。

[GPU 测试镜像](../tests/cusolver_eigen_gpu.c) · [工作区和内核细节](CUSOLVER.md)

打印的 Jacobi 接口 `syevj` 和 `heevj` 运行 RTX 3080. 上的所有四种卡路里类型 FP32 测试镜像还运行了打字和通用分批界面、每个调用的两个独立矩阵、分类和未分类输出以及工作区不足。 打印的单矩阵操作可用剩余和扫描抓取器。 Jacobi 信息对象的交叉文本再利用目前返回错误。较大的批量仍需要硬件覆盖。

[雅各比硬件固定](../tests/cusolver_syevj_gpu.c)

<a id="cusolver-symmetric-indefinite-factorization-and-solve"></a>
### cuSOLVER 对称的无限期乘数化和解答

S/D/C/Z 键入 SYTRF 设备上上下三角形的入口系数。 Xsytrs 从该系数中解答并签名为 64-bit 轴。 矩阵尺寸和引线尺寸必须与设备内核的 32-bit 指数匹配。 复杂矩阵使用对称转换。 RTX 3080 测试用例验证了两个三角形的所有四种精度。它比较了输入系数，并签署了 2 × 2 点与加速，将32-bit 点扩展为 Xsyrs 的 64 比特，并检查剩余和垫面。 CPU 内核也覆盖 1 × 1 点和未稀释的系数化。 通用 Xsytrf 管道和未稀释的设备解决方案仍然需要硬件覆盖。

[GPU 系数和溶液固定](../tests/cusolver_sytrs_gpu.c) · [CPU 系数符](../tests/cusolver_sytrf_kernel_oracle.cpp) · [CUDA 12.9 cuSOLVER](https://docs.nvidia.com/cuda/archive/12.9.0/cusolver/index.html)

<a id="cusolver-legacy-svd"></a>
### cuSOLVER遗产 SVD

四个输入 `gesvd` 的常规和工作区查询支持 `m <= 32`、`n <= 16`和`m >= n`内实数和复数的柱状矩阵。 RTX 3080 测试检查了全位和低位输入、 `A/S/O/N` 矢量模式、 单值和重建、 `V^H` 版式和输出键。 在不协调的情况下，Jacobi 内核在 `rwork` 中存储 Gram 残留物。 NVIDIA 指定了该输出的剩余多直角。

[真实固定](../tests/cusolver_gesvd_gpu.c) · [复杂固定](../tests/cusolver_complex_gesvd_gpu.c)

<a id="cusolver-jacobi-svd"></a>
### cuSOLVER Jacobi SVD 卫星

S/D/C/Z Jacobi SVD常规及其分批变体运行sm_86单向迭代。分批的入境点接受32至32的矩阵，并支持未分类的单向三重体。 RTX 3080固定体运行所有四种类型，包括完全、经济且仅限价值的单一矩阵输出、未分批的批次、重建、添加的领先尺寸以及剩余和扫描诊断。CPU神谕也覆盖宽广和低级的矩阵。

[GPU 测试镜像](../tests/cusolver_gesvdj_gpu.c) · [CPU 质谱](../tests/cusolver_gesvdj_oracle_test.py) · [CUDA 12.9.2 头文件 ABI 固定](../tests/cusolver_gesvdj_official_abi.c)

<a id="cusolver-approximate-tall-skinny-svd"></a>
### cuSOLVER 约高个子 SVD

`S/D/C/ZgesvdaStridedBatched` 类型及其工作区查询用于有 `m >= n`、 等级选择、 可选矢量、 `info` 设备以及主机 `h_R_nrmF` 的列主要批次。 执行时遵循 CUDA 12.9 `n <= 32768` 和批次限制。 单向的 Jacobi 内核保留 A, 返回 V 作为列矢量。 调序式 `h_R_nrmF` 使用已签名的 `||U*S*V^H||F - ||S||F` 公式。正式的 cuSOLVER 12.9.2 ABI 编集，全部八个主机出口，CPU 参考实现和sm_86 cubin/launch-ABI 检查都通过。 12个 RTX 3080 案例验证了所有四种卡路里类型，完整和短排等级、仅限值模式、剩余部分和批量。 绩效和较大批量矩阵仍有待测量。

[GPU 测试镜像](../tests/cusolver_gesvda_gpu.c) · [工作区和内核细节](CUSOLVER.md)

<a id="cublas-triangular-solves"></a>
### cuBLAS 三角式解析

直接 TRSM 包括 S/D/C/Z. 组装变异体采用设备-驻留设备矩阵指针阵列。 RTX 3080 添加条目的测试涉及 left/right、 lower/upper、 N/T/C、 unit/non-unit 和 host/device alpha。 解决方案写入 B. 保护值检查覆盖前排嵌布和批量缺口。 [类型 TRSM 测试](../tests/cublas_trsm_typed_gpu.c)

S/D/C/Z 分批的 LU 参数化和解析设备矩阵指针的使用设备阵列。 RTX 3080 固定检查括号和未括号的系数化、 单批单数、 本地解答和使用正式头文件声明的复杂共和转换解答。 复杂的回归包括大尺度和小尺度的分划和分划。 [紧凑 LU 回归](../tests/cublas_lu_batched_gpu.c)

<a id="cublas-batched-qr"></a>
### cuBLAS 批量的 QR

S/D/C/Z `geqrfBatched` 设置并储存设备矢量中的家居器卡路里 `TauArray` 。 RTX 3080 QR 重建 CPU 全级、低级和零矩阵参考，以及领先分层、零批和参数诊断。 [cuBLAS 参考](https://docs.nvidia.com/cuda/archive/12.9.1/cublas/index.html#cublas-t-geqrfbatched) · [紧凑的 QR 回归](../tests/cublas_geqrf_batched_gpu.c)

<a id="cublas-batched-least-squares"></a>
### cuBLAS 分批最少的方形

S/D/C/Z `gelsBatched` 使用`m >= n`在把手流上使用家居器QR解决了非转接系统。它写了对A的乘数和C领先行的解算。 RTX 3080 固定线检查了全层最小平方的解决方案、剩余规范、同一批次中排位不全的矩阵、划线、空批量和状态输出。

[硬件测试](../tests/cublas_gels_batched_gpu.c) · [cuBLAS ABI](https://docs.nvidia.com/cuda/archive/12.9.2/cublas/index.html#cublas-t-gelsbatched)

<a id="cudnn-layernorm-and-rmsnorm-forward"></a>
### cuDNN LayerNorm和RMSNorm 前进

cuDNN 后端常规描述符接受 LayerNorm 和 RMSNorm , rank-2 通过 rank-5 激活，积极的不重叠步，FP32 算术和 FP32、 FP16 或 BF16 存储输入、 输出和折线等条件。 比例 shor 识别了已归正轴。 在训练中，统计形状可以在没有缩放时识别这些轴。 不带直线的推理需要明确的特性轴。Epsilon 描述符是FP32的标值

训练可以写出 LayerNorm 或 RMSNorm 的 RMS 反差。 两种模式都支持可选的线程、 添加布局和虚拟中间体。 轴的选择遵循操作图中的 shor 形状。 CUDA Graph记录了以约束的 epsilon 值执行。

RTX 3080 后端测试比较 2,100 双精度输出元素 CPU 四个配置的引用。 257-element 非最终正常化轴线、添加的投入和产出、未触及目的地的负面环球、 RMSNorm → ReLU 使用虚拟中间体的图形，以及 LayerNorm CUDA 镜像重放。 NVIDIA cuDNN 前端 v1.33.0 生产 552 经核实的产出 26 配置为 cuDNN 9.28.1 头文件。 测试覆盖 FP32 , FP16 和 BF16 启动、训练统计、推理、单轴和多轴、独立的松动缓冲区和护板。 [后端测试](../tests/cudnn_norm.c) · [前端测试](../tests/cudnn_norm_frontend.cpp) [NVIDIA 正常化图 API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

<a id="cudnn-layernorm-and-rmsnorm-backward"></a>
### cuDNN LayerNorm和RMSNorm 向后

后端图形使用LayerNorm 保存的远端密码 FP32 平均值和逆差，RMSNorm 保存的逆向 RMS 分母。 标准向后描述符使用 X 和 DY 并写入 dX。 当提供缩放时，它也可以写入 dScale 和 dBias。 一个 GPU 内核为 dX 减少每行，另一行为折叠梯度减少。

内核使用 FP32 算术，包括 FP32、 FP16 和 BF16 存储。 它们接受 rank-2 的 rank-5 激活，并使用正不重叠的步数和单轴或多轴。 该计划可以将变量包中传递的或由前端节点生成的已保存的统计数据作为同一操作图中的虚拟 Exrons。 此路径需要为后向计算保存统计数据。

RTX 3080, 后端 C 测试比对 5,831 输入梯度和 545 扇形梯度，相对于 CPU 引用。 它覆盖 257-feature LayerNorm 与 CUDA 图重播、 压缩 RMSNorm 统计数据和 137-row RMSNorm 折形减小。 被拒绝的别名保存了整个输入和输出缓冲。NVIDIA cuDNN Frontend v1.33.0 测试运行26 前向后向图，有cuDNN 9.28.1头文件，包括FP32、FP16和BF16、虚拟保存统计数据、多功能轴和未缩放输入梯度。 [后端测试](../tests/cudnn_norm_backward.c) / [前端测试](../tests/cudnn_norm_backward_frontend.cpp) [NVIDIA 正常化图 API](https://docs.nvidia.com/cudnn/operations/Normalizations/)

<a id="cudnn-scaled-dot-product-attention-forward"></a>
### cuDNN 缩放点积注意力前向计算

Unified Backend SDPA 使用四维 Q、K、V 和 O 张量。连续 KV 缓存的布局为 `[batch, heads, sequence, depth]`，各轴可使用有间距且不重叠的正步长。Q 与 KV 可以有不同的序列长度，V 的特征维度也可以不同于 Q/K。查询头数必须同时是 K 头数和 V 头数的整数倍，即 `Hq % Hk == 0` 和 `Hq % Hv == 0`。张量可用 FP32、FP16 或 BF16 存储，点积和 softmax 采用 FP32 计算。缩放系数默认为 1，可通过主机按值传入，也可绑定到设备标量。设备端的 INT32 或 INT64 长度张量可指定每个序列的有效范围。对角带掩码支持左上或右下对齐，可分别设置左右边界。右下对齐可使用固定长度或逐序列长度。未启用 attention sink 时，完全被遮蔽的行输出零，log-sum-exp 为负无穷。

RTX 3080（`sm_86`）上的前向推理支持 K 单独分页、V 单独分页或两者同时分页。每个分页操作数各有一个物理缓存池 `[num_blocks, heads, block_size, depth]` 和一个设备端 INT32 页表 `[batch, 1, ceil(max_kv_length / block_size), 1]`。用 `CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_KDESC` 和 `CUDNN_ATTR_OPERATION_SDPA_FWD_PAGE_TABLE_VDESC` 分别绑定两张表。对逻辑位置 `t`，先用 `t / block_size` 查询物理块号，再用 `t % block_size` 定位块内元素。K 和 V 可使用不同的块大小，多个序列可以共享同一个前缀块。Backend 分页需要设备端 KV 长度。使用 NVIDIA Frontend 时，启用 padding mask 并绑定 Q 和 KV 长度。最后一页未填满时，可通过 `set_paged_attention_max_seq_len_kv` 指定逻辑最大长度。

在 `sm_86` 上，NVIDIA Frontend v1.33.0 也能用 `AttentionImplementation_t::COMPOSITE` 构建分页前向图。每个分页操作数各生成一个 `CUDNN_BACKEND_OPERATION_PAGED_CACHE_LOAD_DESCRIPTOR` 节点。该节点按页表将 FP16 或 BF16 元素复制到调用者提供的工作区，K 的虚拟张量布局为 `[batch, heads, depth, tokens]`，V 为 `[batch, heads, tokens, depth]`。当深度与 token 数相等时，用元素步长为 1 的轴识别深度。每次重放都会重新读取 INT32 页表和设备上的 INT32 或 INT64 长度。独立分页读取保留元素的存储位，对无效块号和超出序列长度的位置填零，张量描述符在操作定型时校验。

组合图的两次矩阵乘法可从设备读取 M、N、K，并让分组查询头共享 K、V 头。M、N 决定有效输出区域，区域外的逻辑元素填零，张量步长形成的间隙保留原值。K 决定参与点积的有效长度。padding mask 可以比较有符号 INT32 索引和 INT32 或 INT64 长度，并对按位打包的布尔掩码做逻辑与。Softmax 概率在与 V 相乘前舍入到输入的存储精度。工作区的大小从已构建的执行计划获取，其有效期须覆盖计算和 CUDA Graph 重放。

嵌入的分数子图可以在 QK 缩放后、对角带掩码之前添加四维偏置。各轴均支持相同长度或长度为一的广播。偏置可使用 FP32，也可使用与 Q 相同的 FP16 或 BF16。融合内核按块添加偏置，使用固定大小的共享内存。完全遮蔽的块对输出的贡献为零，包括位于首个可见 token 之前的块。

前向操作可直接返回 FP32 自然对数 LSE，也可通过嵌入的 softmax 描述符返回以 2 为底的 LSE、每行最大值和指数和。在线 softmax 每次处理 128 个键位置。计算支持连续缓存、变长 padding、因果掩码和滑动窗口，CUDA Graph 捕获和重放沿用句柄上的流及张量绑定。对角带使用按值传入的边界和负无穷填充值。Bernoulli dropout 可读取设备上的 INT64 种子和偏移，选配 FP32 随机掩码输出。分页路径使用固定步长张量。ragged offsets 紧凑布局、任意分数修改、块稀疏注意力和原生 FP8 注意力计算仍待支持。

RTX 3080 验证将 Backend FP32 和官方 Frontend v1.33.0 的 FP16、BF16 输出与按实际存储值计算的双精度 CPU 参考比对。测试覆盖 257 个键位置、不同 K/V 头数的分组查询、带间距的张量、softmax 统计量和 CUDA Graph 重放。Backend 还覆盖 V 深度 144、默认缩放、设备缩放、描述符缺少输入、固定和变长掩码、短 KV 序列形成的空查询行、顺序相反的双算子子图，以及有限掩码填充值在写输出前被拒绝。Frontend Unified 测试覆盖 FP16 与 FP32 广播偏置、完全遮蔽的头、BF16 偏置与因果掩码，以及直接执行和重放所得的 LSE、行最大值和指数和。

分页测试用相同逻辑数据运行连续和分页两条 GPU 路径，逐字节比对输出、启用的统计量和填充区，并与独立 CPU 参考比对。捕获后，在另一条 CUDA 流先后上传两组页表并通过事件交接，每次重放都与当次映射的连续缓存结果比对。用例包含有间距的页表、跨批次共享前缀块、末页未满、空序列、滑动窗口，以及广播偏置与 attention sink 同时启用。原生 Backend FP32 测试仅提供 KV 长度，还核对无效块号的结果，并验证设备页表缓冲区过短时输出保持原值。 [测试源码](../tests/cudnn_sdpa.cpp) · [NVIDIA Backend 图 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-fwd-descriptor)

独立矩阵乘法测试在两次图启动之间修改设备上的 M、N、K，检查有符号长度、输出填充、分组查询头、缓冲区过短和越界写入。独立对角带测试串联左右边界，检查有限填充值和负无穷，并在重放前更新设备长度。

在 `sm_86` 上，缓存池可使用 `CUDNN_DATA_FP8_E4M3` 或 `CUDNN_DATA_FP8_E5M2`。将 `PAGED_CACHE_LOAD` 的虚拟输出设为与缓存池相同的类型。同类型的 `CUDNN_POINTWISE_IDENTITY` 会保留原始编码，包括有符号零和 NaN 的有效载荷。下游运算需要浮点数时，把 IDENTITY 节点的输出设为 FP32，GPU 会把存储字节解码为 FP32。模型使用的量化缩放因子可在后续 FP32 节点中显式应用。

RTX 3080 上的 Backend 测试覆盖两种格式各 256 种字节编码，以及 K、V 两种布局。转换为 FP32 后，有限值和有符号零逐位核对，无穷大核对符号，NaN 核对分类。独立的 NVIDIA Frontend 图为每种格式解码 24 个 FP8 激活值，随后执行两批 FP32 矩阵乘法，并与 CPU 参考逐项比对全部 18 个输出。动态形状回归还把 IDENTITY 内核序列化到 v2 缓存，恢复后用第二组 FP8 输入重新执行并核对结果。 [Backend 回归测试](../tests/cudnn_fp8_decode.cpp) · [Frontend 矩阵乘法](../tests/cudnn_fp8_frontend.cpp)

将 IDENTITY 的输入设为 FP32、输出设为 E4M3 或 E5M2，即可在 GPU 上写回 FP8。舍入到最近值，中点取偶数。溢出和无穷大饱和到带符号的最大有限值，零保留符号。每种格式各测试 327,680 个 FP32 输入位模式，包括正负 NaN，所得字节与 CUDA 12.9 官方主机函数 `__nv_cvt_float_to_fp8` 的 `__NV_SATFINITE` 模式一致。

对逐张量缩放的 FP8 Backend 注意力前向运算，Q、K、V 和 O 使用同一 FP8 格式。六个缩放输入均为形状 `[1,1,1,1]` 的 FP32 张量。调用方应提供有限的缩放与反量化因子，内核在绑定的流上读取这些设备标量。GPU 先用 FP32 累加原始 QK 点积，应用注意力缩放及 Q、K 的反量化因子，再计算 softmax。概率乘以 `SCALE_S` 后舍入到 FP8，再与 V 相乘。乘积应用 `DESCALE_S` 和 `DESCALE_V` 后可取得输出绝对值最大值 `AMAX_O`，最后乘以 `SCALE_O` 并写回 FP8。调用方必须绑定 `AMAX_O`，也可绑定 `AMAX_S` 取得乘以 `SCALE_S` 之前的最大概率。

在 Ampere 上，通过公开的 Backend 前向描述符调用 `cudnnBackendExecute` 可运行此软件实现。NVIDIA Frontend v1.33 的 `Graph::sdpa_fp8` 建图入口要求计算能力至少为 9.0。

使用设备端序列长度处理填充。包含 ragged offset（非等长张量偏移）描述符的 FP8 图会在建图时返回不支持。

Backend 客户端还验证了 32 个查询头、8 个 KV 头、头宽 128 的单 token 分页解码。在同一个 CUDA Graph 中，KV 长度依次取 63、1,024 和 63，并更新 K、V 两张独立页表。组合图测试重新绑定输出，两个下游逐点运算分别读取工作区中的两个最大值。 [组合图回归](../tests/cudnn_sdpa_fp8_composite.cpp)

PyTorch 客户端将 CUDA 张量和非默认流绑定到 cuDNN Backend。在 32 个查询头、8 个 KV 头、头宽 128、KV 长度 63 的 E4M3 单 token 解码中，4,096 个输出字节和两个最大值均已与 CPU 参考值核对。PyTorch 自动选择此实现的行为尚待验证。 [PyTorch 客户端](../tests/pytorch-toolchain/pytorch_fp8_sdpa.py) · [Backend 回归测试](../tests/cudnn_sdpa_fp8.cpp) · [NVIDIA 注意力接口](https://docs.nvidia.com/deeplearning/cudnn/latest/operations/Attention.html)

在 RTX 3080 上，用 NVIDIA 样例原有的 BF16 建图函数进行单 token 解码。两条序列使用 8 个查询头，每个头 128 维，KV 容量为 1,024 token。默认模式捕获到 1 个内核，显式选择 `COMPOSITE` 时捕获到 12 个内核，工作区为 1,415,168 字节。在两种模式下，独立的 CPU 参考计算分别核对了三组页表对应的全部 2,048 个 BF16 输出和 16 个 FP32 log-sum-exp（LSE）统计值。 [矩阵乘法测试](../tests/cudnn_matmul_overrides.cpp) · [对角带测试](../tests/cudnn_diagonal_band.cpp) · [NVIDIA 样例](https://github.com/NVIDIA/cudnn-frontend/blob/4b6fdac8282a3481fc9481983fa7163e6317b943/samples/cpp/sdpa/fp16_fwd_with_paged_caches.cpp)

<a id="cudnn-backend-softmax-and-composite-attention-forward"></a>
### cuDNN Backend 旋转位置编码

独立的 `CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR` 按
[NVIDIA 前向运算约定](https://docs.nvidia.com/cudnn/latest/operations/RoPE/) 实现。
输入和输出均按 [B,H,S,D] 排列，使用相同的 FP16 或 BF16 类型。角度张量按
[S,1,1,R] 排列，使用 FP32 原始弧度值。各张量采用正步幅且元素不重叠，输入、
角度和输出分别使用独立存储。头宽 D 和旋转宽度 R 都是正偶数。省略旋转宽度或传入 0 时，R 取 D，
可通过 `CUDNN_ATTR_OPERATION_ROPE_FWD_ROPE_DIM` 指定末尾参与旋转的 R 个通道。
这部分按前后两半配对。`CUDNN_ATTR_OPERATION_ROPE_FWD_OUTPUT_SCALE` 是可选的
FP32 缩放系数，默认为 1，作用于整个输出，包括前面不旋转的 D 减 R 个通道。

C++ Frontend 测试通过 `Graph::rope` 分别调用默认全宽旋转和指定尾部宽度的旋转，
并对照 CPU 参考结果验证 FP16、BF16 输出。

sm_86 内核使用 136 字节参数块，执行计划不需要额外工作区。
[Backend 测试](../tests/cudnn_rope.c) 覆盖 64、128、192、256 四种头宽，
全宽和部分旋转、带填充及非连续步幅、极大角度与正负缩放。每种用例均在更换输入后
重放两次已上传的图。测试采用双精度 CPU 三角函数作参考，并验证输入不被改写、
输出保护区完好、错误描述符及重叠绑定被拒绝。

变长请求需要在操作图中启用形状覆盖，同时绑定本次输入和输出的形状、角度行数及对应步幅。
将 FP32 角度指针偏移到起始位置，偏移量按元素计算，等于起始位置乘以角度行步幅。
整个窗口都要位于设备分配范围内。内核保留基础计划的启动网格，按当前有效行数遍历，
因此序列缩短或增长时可以保留原图节点。

[变长示例](../tests/cudnn_rope_dynamic.cpp) 使用事件衔接输入复制流和执行流。窗口变化时，
先调用 `cudnnBackendUpdateCudaGraph` 更新源图，再调用 `cudaGraphExecUpdate` 更新执行图。
只更新源图时，已有执行图仍然使用原参数。测试覆盖 8 个窗口，包括 4,096 行角度表的最后一行。
角度行数不符或窗口越界时，更新失败且上一次有效图保持可用。

### cuDNN 后端Softmax和复合注意向前

独立后端Softmax描述符沿斜面 rank-4 至 10 的最后一个轴进行常规化。 它接受独立的 FP32、 FP16 或 BF16 输入和输出存储，并使用 FP32 算术。 可选 FP32 行输出包括自然或 base-2 日志总和、 最大和移动指数总和。一排负无限产生零概率和指数总和，最大和日志总和为负无限。

独立和嵌入的Softmax接受一个可选的 FP32 汇散点和形状`[1,Hq,1,1]`。 每个汇会为其头部的正常化添加一个登录。 它有助于 LSE、 最大行和移动的指数和对引力输出的零值贡献。如果有限的水槽是一行中唯一可见的登录，则其值为最大值和LSE, 移动的指数数是1。负无限的水槽贡献了零重量。 [NVIDIA关注统计](https://docs.nvidia.com/cudnn/operations/Attention#score-side-outputs-score-max-score-sum-exp)

后端 C 测试覆盖已投出 I/O 和统计绑定。图重放还读取同一设备缓冲的汇值。 RTX 3080 测试覆盖 FP16 和复合体 FP16 / BF16 关注通过 NVIDIA 前端 v1.33.0. 他们比较产出， LSE ,列数和指数数字对准 CPU 参考文献。综合案例结合了广播 FP32 偏差，在水槽为唯一可见的登录点的行。 [后端测试](../tests/cudnn_graph.c) · [前端测试](../tests/cudnn_sdpa.cpp) · [NVIDIA Softmax描述符](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-softmax-descriptor)

<a id="cudnn-scaled-dot-product-attention-backward"></a>
### cuDNN 缩放的点积关注向后

后端 SDPA 后向描述符消耗 Q、 K、 V、 预存的 O 和 FP32 自然log LSE 以及即将到来的 dO。 它生成了 dQ、 dK 和 dV , 积累了 FP32 和 FP32、 FP16 或 BF16 温度存储。 所保存的 shor 可以是同一训练图中前方节点的外部或虚拟输出。直接消耗前方节点 base-2 统计数据的后方节点被拒绝。 组合头、 配对序列长度和嵌入的因果或滑动窗口面具使用前方几何。 对于退位，后方内核会从同一种子中重新生成成远端菲力克斯面具并进行冲销。3个 GPU 内核使用平铺概率重计来收集每个梯度，并且除图形的虚拟反射器外不再使用额外的执行工作区。

RTX 3080 后端测试用双精度引用来检查三个梯度。 FP32 训练图使用 137 查询和 257 KV 位置，将 K/V 头数分开，虚拟 O 和 LSE。 FP16 使用外部保存的张量和因果滑动窗口。 BF16 将一个图的前向和后向与变量长度、 底向窗口和 144-wide 值张量合并。所有三个检查板条和CUDA图都与预期的内核重放。

NVIDIA 前端 v1.33.0 应用程序可以使用 cuDNN 9.28.1 头文件调用 `Graph::sdpa_backward`。 计划者检查扩大的图形操作、 高频类型、 形状、 边缘和每批配对限值，然后将支持的构成降低到三个后端内核。 FP32 由前端约束的中间输出包含人口，包括行衍生物和可选的 dQ 累积器。支持的训练图表包括FP16和BF16 MHA 和 GQA, 密集和因果关系，底极滑动窗口和配对的设备序列长度。 四个前端回归器从官方前端入口处再利用 GPU - 生成的 O 和自然对数 LSE。 它们比较 dQ/dK/dV 与双精度 CPU 引用，然后检查 CUDA Graph重播。BF16 确定性案例还比较了直接执行和捕获执行之间的完全梯度缓冲位位。种子退步回归验证了 RTX 3080. 后端测试中的掩码、前方结果、梯度和 CUDA 图重放。 后端测试练习了一个设备来抵消变化，并将掩码与独立的 Philox 引用进行对比。 与 NVIDIA cuDNN 的种子到映射对应是不经过核实的。复合后向路径接受可播放的添加偏差，并可以将未标分梯度减为可选的 dBias 输出。 前端 FP16 测试将 O 和 LSE 从复合执行从 GPU 向后传递。 它检查 Q/K/V 梯度、 dBias、 输出卫士和 4 点 CUDA Graph重播。一个单独的前端箱子提供从United GPU前方内核中保存的O和LSE。

直接后端 SDPA 后向描述符也接受嵌入的偏差 ADD 和 `CUDNN_ATTR_OPERATION_SDPA_BWD_DBIAS_DESC`。 本地的 dBias 输出与 dQ 存储类型一起包装行主体。 它保留了两个序列轴，并减少了由偏差所播放的批次轴和头轴。FP16试验使用一个带有虚拟O和LSE的单向后向计划，对照CPU参考文件检查dQ/dK/dV和分批减少的dBias,并核实五个捕获的GPU内核和重播。

直接后向描述符接受每个头 FP32 水槽和 dSink 10。 两种后向路径都使用保存的吸收水槽的O 和 LSE 来计算 dQ、 dK 和 dV。 直接描述符返回软式max 衍生物 `-sum(exp(sink - LSE) * dot(dO, O))`。 被钉住的前端 v1.33.0 复合图明显减少了正值产品，而规划器保存了该图的算术。 [NVIDIA 原为dSink减少数](https://docs.nvidia.com/deeplearning/cudnn/latest/fe-oss-apis/attention/sdpa_bwd_sm120.html) · [前端 v1.33.0 源](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/scaled_dot_product_flash_attention.h)

RTX 3080 测试比较了 dSink 和 dQ/dK/dV 与 CPU 引用的路径和重播所捕捉的内核。 复合测试还检查了 dBias 并使用 GPU 前方图生成的 O 和 LSE。

标记的抵消和任意的分数修改仍然不在此覆盖范围之内。 [SDPA 测试](../tests/cudnn_sdpa.cpp) · [NVIDIA 后端图 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.0/api/cudnn-graph-library.html#cudnn-backend-operation-sdpa-bwd-descriptor)

<a id="cudnn-legacy-optensor"></a>
### cuDNN遗产 OpTensor

FP32 OpTensor 遗留路径在 handle 流上运行 ADD、MUL、MIN、MAX、SQRT 和 NOT，并支持 rank-4/rank-5 张量和广播维度。RTX 3080 检查覆盖六种运算和 alpha/beta 缩放。遗留 AddTensor、ScaleTensor 和 SetTensor 在 handle 流上更新带步幅的 FP32 张量；AddTensor 还支持匹配的 FP16 或 BF16 输入与 FP32 运算。ScaleTensor 使用 FP32 主机标量原地缩放 FP16/BF16 张量。SetTensor 使用与描述符数据类型匹配的 16 位主机标量填充 FP16 或 BF16 张量。低精度回归检查独立步幅、CPU 参考值和保护区；Tensor Utilities 在 RTX 3080 上通过 11 项检查，覆盖 FP16/BF16 SetTensor 数值（包括有符号零和 NaN payload）、步幅空隙及保护区。FP32 测试覆盖广播、输出步幅、原地缩放，以及 beta 为零时忽略非有限旧 C。版本查询 `cudnnGetCudartVersion` 返回链接的 Runtime 版本。[OpTensor 测试](../tests/cudnn_op_tensor.c) · [Tensor Utilities 测试](../tests/cudnn_tensor_utilities.c) · [NVIDIA cuDNN SetTensor API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.17.1/api/cudnn-ops-library.html#cudnnsettensor)

<a id="cudnn-api-coverage"></a>
### cuDNN API覆盖率

x86_64 库导出了 cuDNN 9.28.1 六个受检组件头文件声明的全部 239 个公开 C 函数。符号覆盖仅验证导出情况。各操作、数据类型和布局的支持范围见下文。[导出审计](../tests/audit-cudnn-exports.py)

### cuDNN Frontend 执行时形状覆盖

NVIDIA cuDNN Frontend v1.33.0 测试使用 FP32 构建一张操作图，声明形状为
M/K/N = 9/5/7，A/B/Y 行跨度为 8/9/10。同一计划还执行了较小的 3/4/5
形状（行跨度 6/7/6）和较大的 18/6/8 形状（行跨度 9/11/12）。
图的计算为矩阵乘法 → 加偏置 → ReLU。覆盖参数为图输入、虚拟中间张量、偏置和输出
分别提供形状与步幅。三个形状在 RTX 3080 上的结果均与独立 CPU 参考相符。

此路径在构建图时启用 `CUDNN_ATTR_OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED`
（属性 805），然后在执行时传入对应张量 UID、形状和步幅。NVIDIA 的
[动态形状和内核缓存文档](https://docs.nvidia.com/cudnn/latest/utilities/dynamic-kernel-cache/)
分别说明执行时覆盖和构建时动态形状的接口约定。

工作区大小随运行形状变化。计划的静态
`CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE` 对声明的基础形状报告 1024 字节；
较小形状需要 512 字节，较大形状需要 2048 字节。取消覆盖后，基础形状的查询和
执行恢复为 1024 字节。每次调用都应按实际形状查询并分配工作区。

较小形状捕获为包含三个节点的 CUDA Graph，并重放两次。第二次重放由另一条流更新
输入矩阵，图所在的流等待 CUDA 事件后再执行。两次重放均匹配各自的 CPU 参考结果，
输出保护区及行填充保持完整。重放沿用捕获时的形状。

未知或重复的 UID、维数或步幅的秩不匹配，以及少 1 字节的工作区均在修改输出前被拒绝。
结果覆盖 RTX 3080（`sm_86`）上的这个 FP32 图。通过
`CUDNN_FRONTEND_CPPFLAGS` 指定官方 cuDNN Frontend、cuDNN 和 CUDA 头文件后，
运行 `make -C cuda test-cudnn-dynamic-shape` 复测。
[测试夹具](../tests/cudnn_dynamic_shape.cpp)

### cuDNN Graph 逐元素激活

Backend 计划支持 Softplus 前向，以及 ReLU、tanh、sigmoid、ELU、Softplus
和 Swish 反向。RTX 3080 上使用 NVIDIA Frontend v1.33.0，验证了带跨距的
2 维 FP32、4 维 FP16 和 5 维 BF16 张量。测试对照 CPU 参考值，并检查
输出填充区、广播的 FP32 梯度以及修改梯度数据后的 CUDA Graph 重放。
动态形状测试还验证了激活算子与已有逐元素算子的内核缓存可以一并恢复。
[逐元素内核](CUDNN-KERNELS.zh-CN.md) · [Frontend 测试](../tests/cudnn_frontend.cpp)

### cuDNN Frontend 动态形状内核缓存

用 `CUDNN_ATTR_OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED` 构建的图可以在同一
CUDA 上下文中共享显式 Frontend `KernelCache`。计划定稿时从随包 cubin 解析所需的
逐元素和 Bernoulli 内核句柄，按内核 ABI 缓存。每份计划各自保留张量形状和工作区。

RTX 3080 上，五份独立构建的 FP32 NEG → ReLU 图均匹配 CPU 参考，输出保护区和
行填充保持完整。两个连续形状共用第一条记录。第一个带额外行跨度的形状新增第二条，
后续同类布局复用该记录。Backend 的引擎配置查询在插入前报告未命中，插入后报告
命中。两个线程用各自的 cuDNN 句柄和流，共享同一个已定稿的缓存，修订号保持不变。

整份引擎配置的命中查询适用于全部内核都由该缓存管理的计划。混合图中的逐元素和
Bernoulli 内核也能复用缓存，其余算子沿用各自的执行路径。

官方 Frontend 的 `KernelCache::to_json()` 和 `from_json()` 使用带版本的 NVK
缓存格式。记录保存内核 ABI 和实际传给 CUDA 加载器的模块镜像 SHA-256。
新进程可以在创建 CUDA 句柄前定稿恢复的描述符，之后在构建计划时将内核绑定到当前上下文。
读取缓冲区过小时，Backend 返回所需容量。格式错误、未知版本或镜像摘要不匹配时拒绝恢复。

RTX 3080 跨进程测试保存了一个连续布局条目，新进程恢复后在另一形状上命中缓存，
输出和 CPU 参考相符。恢复时修订号为 0，新增带行跨度的内核后增至 1。
再次保存并恢复时，两条记录均可用。当前格式适用于此处所述的随包内核，
NVIDIA 专有缓存文件和运行时编译仍待支持。[测试夹具](../tests/cudnn_dynamic_shape.cpp)

<a id="cudnn-legacy-divisive-normalization"></a>
### cuDNN 遗留的分裂性正常化

`cudnnDivisiveNormalizationForward` 和 `cudnnDivisiveNormalizationBackward` 在 `CUDNN_DIVNORM_PRECOMPUTED_MEANS` 模式中支持 FP32 张量。 每个空间窗口都以输出站点的平均值为中心。 边界窗口被剪切到有效的输入上，而正常化则使用整个窗口的体积。 前方使用非以内输入作为它的分子。 向后计算输入值和平均梯度。

RTX 3080 固定值在两个不相连的 rank-4 版式上验证了 288 值，其最大绝对误差低于 2e-7。 它将输出与独立的 CPU 公式和两个有中心差异的梯度进行比较。 它还检查了输出填充区、 前方位置、 可选的平均梯度和从起始点开始的独立性。 CPU 测试还覆盖了 5, 级奇数甚至窗口和省略手段。参考投入反映了在NVIDIA ' s嵌入的 PTX 中观察到的方程式。执行原始 NVIDIA 库时没有通过 GPU 比较。 [硬件测试镜像](../tests/cudnn_divnorm_gpu.c) · [数值比较](../tests/check-cudnn-divnorm-gpu.py) · [CPU 质谱](../tests/cudnn_divnorm_cpu_oracle.c)

<a id="cudnn-legacy-fusedops"></a>
### cuDNN遗产 FusedOps

12 遗留的 FusedOps 入口支持 `CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE` 的计划和参数包生命周期。 与官方头文件一起汇编的 RTX 3080 固定点包括空间和空间持久性 FP32 / 气流、 rank-4 和 rank-5 斜面布局、 独立的可选比例和偏差输出以及错误路径。 操作运行在手柄的流上，需要零调用器工作区。 其他 FusedOps 操作仍然打开。 [FusedOps GPU 回归](../tests/cudnn_legacy_fusedops_bn_finalize_gpu.c)

`cudnnBackendPopulateCudaGraph` 将最终计划记录为空的 CUDA Graph。 `cudnnBackendUpdateCudaGraph` 在保存图节点控点的同时，替换了同一计划和地形图的抓取指针。 逐点引擎将本地的 CUDA Graph支持做广告。 RTX 3080 测试由官方头文件重播 FP32 add/ReLU 进行，验证了拒绝的更新，并在销毁原始图表和计划后用更改的缓冲重播。通过重播保持 cuDNN 控件和缓冲区的活性。 测试还更新了克隆人，在源图及其计划引用发布后又重播第二代克隆人。 [原生图形回归](../tests/cudnn_graph_cuda.c)

遗留空间变换器支持 FP32 2D 仙子格和双线标本前向和后向。 RTX 3080 的回归由官方头文件检查矩形输入和输出、 NCHW - - NHWC 取样、 清晰流、 alpha/beta 缩放和预写拒绝。 CPU 章定义了正统坐标和零铺设检查。 NVIDIA 库边界对等仍然无法验证。 [空间变形器回归](../tests/cudnn_spatial_transformer_gpu.c)

`cudnnQueryRuntimeError` 支持无标签 RAWCODE、 NONBLOCKING 和 BLOCKING 查询。 它报告完成了 FP32 遗留的空间持久性 BatchNorm 前方训练的溢出通过控管的诊断状态。 RTX 3080 回归包括非同步投票、 流切换、 读清和 BatchNorm 抓取和重播。 捕捉批次标准化内核时，省略了外溢量。 [Runtime 错误回归](../tests/cudnn_runtime_error.c)

CTC 支持FP32 形状 `[T,N,A]` 或等效的尾端- singleon `[T,N,A,1]` 的包装时间偏重数损失和梯度。 遗留界面级主机标签。 v8 界面读取选定流上设备内存的标签和长度。RTX 3080 官方标题测试与 CPU 标注有效 CTC 路径、覆盖重复标签和不同输入长度的 v8 CUDA 图回放和输出保护匹配。 [CTC 回归](../tests/cudnn_ctc_gpu_regression.c) / [NVIDIA CTC API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html#cudnnctcloss-v8)

GNN AggSimple 支持 FP32 SUM , MEAN , MAX 和 MIN 前向和后向 CSC 图表和 32- 或 64-bit 指数。 MAX / MIN 路径为后端通道保存获胜位置，并处理节点、边缘和交错特性。 SDK 选择第一个 CSC 连接位置，传播第一个纳尼特并使用位置 - 1 这些位置和边框政策没有供应商-库的比较。 [SUM / MEAN 回归](../tests/cudnn_gnn_agg_simple_cuda.c) · [MAX / MIN 回归](../tests/cudnn_gnn_agg_maxmin_cuda.c)

`cudnnGnnMhaGatForward` 运行 FP32 多头图注意 CSC 投入与 32-bit 或 64-bit 指数、可选边缘特征和面具，以及混合或平均头部。 RTX 3080 固定比较输出和分数 CPU 用于索引宽度和7个激活。 [GAT 前方测试](../tests/cudnn_gnn_mha_gat_cuda.c)

`cudnnGnnMhaGatBackward` 计算 FP32 节点、 边缘和注意量梯度。 RTX 3080 测试覆盖了绘图边缘、 退出、 上游注意梯度、 连接和平均头以及原子和确定工作区路径。 SDK 存储 `gradSmScores` 的两半的登录和概率梯度。 这些抓取值尚未与 NVIDIA 的启用相比。 [GAT 后向测试](../tests/cudnn_gnn_mha_gat_backward_cuda.c)

`cudnnGnnMhaGatV2Forward` 支持 FP32 具有相同的索引宽度、可选边距特征和Dropout,以及连接或平均头部。 RTX 3080 测试输出、 保存的活性矢量、 登录和软负载 CPU 参考实现，包括绘图边缘顺序和零度的单个目的地。非空端设置至少需要一个边缘。 FP32 后退使用已保存的激活和分数。 RTX 3080 测试将节点、边缘和注意量梯度与 CPU 包括原子和决定性的减少 CUDA 镜像重放。 初始化外部抓取的内核后再抓取一个呼叫。 SDK 使用两半 `gradSmScores` 的参数，以及预退出概率梯度。 NVIDIA - 对这些刮痕值和非无限投入的级别比较尚未确定。 [GATv2 前方测试](../tests/cudnn_gnn_mha_gat_v2_cuda.c) · [GATv2 后向测试](../tests/cudnn_gnn_mha_gat_v2_backward_cuda.c) · [NVIDIA GAT和GATv2](https://docs.nvidia.com/cudnn/latest/operations/gnn/mha_gat/)

遗留的 `cudnnMultiHeadAttnForward` 处理 FP32 推理，但不退缩。 它包括引力描述器创建、 配置、 查询和销毁，以及推理缓冲和重量查询。 RTX 3080 测试涵盖预测和偏差、 不转换配置、 剩余、 非默认序列轴、 变长、 剪切引线窗口和单项排查。 引力缓冲查询省略了训练保留大小输出。FP32训练支持装有time/batch/beam/vector序列且有一条波束和退位功能的功能。训练接受或启用 Q/K/V 预测，匹配预测的查询和关键宽度、输出预测和可选投影偏差。前进时保存调用器配置的备用数据中的中间数据。`cudnnMultiHeadAttnBackwardData`计算dQ、dK和dV。`cudnnMultiHeadAttnBackwardWeights` 以 ADD 或 SET 的后向数据计算启用的矩阵和偏差梯度。 RTX 3080 测试与官方头文件一起建立，用 CPU 的引用来比较身份和预测配置，包括两个独立的流、 保留再利用和推断。 [遗留物 MHA 测试](../tests/cudnn_attn_f32_gpu_regression.c) / [NVIDIA cuDNN 高级 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-adv-library.html) [传统 MHA 训练回归](../tests/cudnn_mha_training_f32_gpu_regression.c)

亚赤道库支持毗连 FP32 深度因果 Conv1d 前向和反向 NHW 和 NWH 具有偏置和身份，或 SiLU 激活。 支持的内核大小为 2 – 8, 16, 32, 64, 128 和 256. 向后积累重量和偏差梯度。 NVIDIA - 头儿 RTX 3080 将前方结果和输入、权重和偏差梯度对比为a CPU 参考。它使用两个明确的流和检查保护值和拒绝的通话。 [NHW 回归](../tests/cudnn_causal_conv1d_gpu_regression.c) · [NWH 回归](../tests/cudnn_causal_conv1d_nwh_gpu_regression.c)

B2B 因果关系支持 FP32 , FP64 , FP16 和 BF16 ,带有投影宽度 2 – 32 和混音器宽度 2 – 256. 前方写出混音器+-skip 中间输出和 Gated 输出。 后向写进梯度，并累积重梯度和跳偏梯度。 参数梯度使用 FP64 下使用 FP64 投入和 FP32 用于其他输入类型。 RTX 3080 固定检查输出和所有四个梯度缓冲 CPU 参考文献，包括双流事件依赖性和两个 CUDA 镜像重放。 [B2B 前向和后向回归](../tests/cudnn_b2b_causal_conv1d_gpu.c) · [NVIDIA因果 Conv1d](https://docs.nvidia.com/cudnn/operations/CausalConv1d/)

介质 FFT 因果关系 Conv1d 转发用途 cuFFT 重叠添加为 FP64 算术 FP64 ,并 FP32 算术 FP32 , FP16 和 BF16 。它接受连续的批次频道时间输入。过滤宽度是从 128, 限制 4,096 下使用 FP64 , 8,192 下使用 FP16 / BF16 和 16,384 下使用 SDK FP32 路径上 sm_86 。序列长度必须用过滤宽度进行区分。 FFT 常规，在当前样本中启动零。 RTX 3080 测试涵盖所有八种 FP32 其他输入的宽度、最大大小、超过这些限制的拒绝、多通道输入和 CUDA Graph重放。 初始化模块和所需的计划在抓取之外。 Scratch 按流序分配和释放。

介质 FP32 反向覆盖了输入和过滤梯度。 RTX 3080 与官方头文件一起创建的固定点检查了 CPU 参考实现的多道插件，从 128 至 8,192, 的7个过滤宽度，以及冷抓拒绝和热计划重播。 [前进回归](../tests/cudnn_fft_causal_conv1d_gpu.c) · [向后回归](../tests/cudnn_fft_causal_conv1d_backward_gpu.c) · [NVIDIA FFT因果 Conv1d](https://docs.nvidia.com/cudnn/operations/FFTCausalConv1d/)

FP32 LongFFT 因果关系 Conv1d 支持相毗的张量的大小查询、前向和后向，其序列和过滤长度相等。 4,096 通过 8,388,608 开开 sm_86 。转发保存调用器配置的备用系统中的信号和过滤光谱。向后读取该保留区并写出两个梯度。 RTX 3080 将产出和梯度比作 CPU 详细引用 4,096, 测试两个流之间的事件依赖性，并重播一个温暖的 CUDA 图. 分别通过脉冲测试 65,536, 1,048,576 和 8,388,608. [LongFFT GPU 回归](../tests/cudnn_longfft_causal_conv1d_gpu.c)

传统 RNN 描述符的创建、配置、剪辑设置和查询支持 FP16、 FP32 和 FP64 数据描述符的主机端元数据。 排名 3 个 10 0 描述符圆行尺寸和长步，包括 ATen CTC 所用的时标形状。 [RNN 描述回归](../tests/cudnn_rnn_descriptor.c) = [梯度元数据回归](../tests/cudnn_metadata.c)

FP32 香草 TANH RNN 推理和训练支持标准算法、 1层、 1 方向、 双偏差和序列主控无包装数据。 官方标题训练固定检查序列输出、 隐藏状态、 输入和隐藏状态梯度，以及 ADD 和 SET 模式中的重量梯度。 它使用明确的设备长度、 描述符的长度和默认提供的完整长度。 引用测试包括零长度和添加序列。[TANH 推理](../tests/cudnn_rnn_tanh_f32_cuda.c) - [TANH训练](../tests/cudnn_rnn_tanh_training_f32_cuda.c)

`cudnnBuildRNNDynamic` 支持 FP32 `PERSIST_DYNAMIC` TANH 单向线层的推理，其序列长度固定。 NVRTC 汇编a CUBIN 专门用于当前 GPU 和迷你大便。 `cudnnRNNForward` 用于该微型批次的编译内核。 官方头文件固定测试重复构建、 小型批次匹配、 全长度序列输出和最终状态 RTX 3080. 动态路径使用 SDK NVRTC 编译器缓存。 标准 TANH 训练继续使用其预制内核。 [动态 RNN GPU 回归](../tests/cudnn_rnn_dynamic_f32_cuda.c)

LSTM 推断和训练支助 FP32 ,一个层，一个方向，双向偏移，没有投影，以及序列主控无包装数据。对于变量长度，通过设备序列长度矩阵。 SDK 其训练储备中的储存启动量，并通过 `cudnnRNNBackwardData_v8` 续续 `cudnnRNNBackwardWeights_v8` 。 RTX 3080 使用官方头文件创建的测试检查序列输出、最终状态、输入和状态梯度以及重量梯度。 ADD 和 SDK SET 模式。 [推理检验](../tests/cudnn_rnn_lstm_f32_cuda.c) · [训练测试](../tests/cudnn_rnn_lstm_training_f32_cuda.c)

`cudnnReorderFilterAndBias` 支持 rank-4 INT8x32 NCHW_VECT_C 描述符的 `CUDNN_NO_REORDER` 过滤选项。 RTX 3080 测试检查字节数、 直流副本、 输出守护器和无效的缓冲区域。 默认的排列和偏差重新排序仍然打开。 [过滤器重排序回归](../tests/cudnn_reorder_filter_gpu.c)

`cudnnDeriveNormTensorDescriptor`为四维或五维张量生成一个组参数形状，并将FP16 参数推广到 FP32。 `cudnnTransformFilter` 将rank-4 FP32 KCRS 和 KRSC 过滤器的斜面变换再使用，没有折叠。 RTX 3080 回归检查布局、 alpha/beta 缩放和拒绝重叠过滤缓冲。 [描述和过滤回归](../tests/cudnn_derive_filter_regression.c)

传统张量变换支持 4 至 8 维 FP32、FP16、BF16 张量，源和目标可独立设置正步幅，支持 alpha/beta 缩放。四维和五维入口分别保留 80 字节和 96 字节 ABI。六至八维共用 136 字节入口，同时支持按存储类型填充和原位缩放。RTX 3080 上的[张量工具测试](../tests/cudnn_tensor_utilities.c)检查独立布局、源数据保留、目标填充区、边界、beta 为零且目标含 NaN 的情形及图重放。跨通道 LRN 运行 FP32 rank-4 前向和后向，使用独立的填充布局与奇偶窗口。FP32 rank-4 融合卷积使用 `IMPLICIT_GEMM` 和 ReLU，支持独立残差或与输出别名的残差。NVIDIA cuDNN 前端测试也覆盖混合存储的后端 TANH、SIGMOID、ELU 和 SWISH。[rank-4 Tensor Transform](../tests/cudnn_transform_tensor.c) · [rank-5 Tensor Transform](../tests/cudnn_transform_tensor_rank5_gpu.c) · [LRN](../tests/cudnn_lrn_reference.c) · [融合卷积](../tests/cudnn_convolution_bias_activation.c) · [前端](../tests/cudnn_frontend.cpp)

`cudnnIm2Col` 接受未分组 rank-4 FP32 NCHW 具有独立正输入进步的数以万计。 它写了一个包装的矩阵，每行一行 batch/output 位置和每个输入一列 channel/filter 位置。 RTX 3080 回归范围包括矩形过滤器、垫板、斜线、推弧、变形模式和 CUDA Graph重放。 它比较矩阵 CPU 及其包装成册的产品 OIHW 供应商-库字节对等性仍未得到核实。 [Im2col 测试](../tests/cudnn_im2col.c) · [NVIDIA cuDNN im2col API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-cnn-library.html#cudnnim2col)

遗留的 ReduceTensor 支持 rank-4/5 ADD, MUL, MIN, MAX, AMAX, AVG, NORM1和NORM2, 使用零工作区，FP32计算，FP32 或 FP16 输入和输出存储。 在添加前一个输出的倍数之前，缩放以alpha乘以减少的结果。 MIN / MAX 从非缩放输入中选择索引。RTX 3080 测试覆盖 FP16 - to-FP32 和 FP32 - to-FP16 转换，FP16 - to-FP16 输出，负alpha和稳妥的步态。 后端削减继续使用 FP32 存储。 [混合减少试验](../tests/cudnn_reduce_half_float.c)

用于 MIN / MAX 会议纪要 SDK 可以返回一个无符号的 32-bit 按逻辑输出的索引，平整在降低轴上。 RTX 3080 检查覆盖了加长的步伐、多轴指数、连接和两种 NaN 模式。 SDK 选择连接最小平坦的索引和第一个传播模式中的 NAN。全- NAN 切片在忽略模式中以索引返回操作身份 `UINT32_MAX` 。指数缓冲布局和边际政策仍然需要对供应商库进行比较。 [NVIDIA cuDNN ReduceTensor API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnreducetensor) · [减少试验](../tests/cudnn_reduce.c)

遗留的Dropout支持 FP32 rank-4/5 有独立进步的数以万计，前面罩的生成，后面面具的再利用和恢复 SDK RNG 状态。 SDK - 特定格式。 RTX 3080 回归校验 756 元素加长、 流转换、 状态恢复、 概率为零和缓冲。 遗留路径拒绝 CUDA 提交工作前进行图解采集。 [Dropout测试](../tests/cudnn_dropout.c)

BatchNorm Ex 训练和反向支持 `CUDNN_BATCHNORM_OPS_BN`，覆盖匹配的 rank-4 和 rank-5 FP32、FP16 或 BF16 数据张量。仿射参数、运行统计和参数梯度使用 FP32 存储。该路径复用现有训练内核，工作区和保留空间均为零。RTX 3080 测试检查三个大小查询、前向输出、运行统计，以及输入、scale 和 bias 梯度；rank-5 Ex 前向和反向覆盖三种存储类型。融合激活与残差模式仍不支持。[rank-4 BatchNorm Ex 测试](../tests/cudnn_batchnorm_ex.c) · [rank-5 BatchNorm Ex 测试](../tests/cudnn_batchnorm_rank5_gpu.c)

6 个遗留归一化函数支持 rank-4 和 rank-5 FP32 数据，使用标准归一化算法和一个分组。Scale/bias 与 mean/variance 描述符必须具有匹配的形状和步幅。3 个大小查询均返回零工作区和零保留空间。依据 9.28.1 官方头文件编译的测试覆盖按通道和按激活推理，以及按通道训练和反向，并在 RTX 3080 上对比 CPU 参考结果，包含 NCDHW rank-5 描述符。[归一化测试](../tests/cudnn_normalization.c) · [NVIDIA cuDNN 归一化 API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnnormalizationforwardtraining)

3–8 维 Tensor Transform 描述符保存布局和变换参数。源 rank 匹配时，`cudnnInitTransformDest` 可生成 packed rank-4 或 rank-5 目标描述符。`cudnnTransformTensorEx` 支持匹配的 FP32、FP16 或 BF16 rank-4 和 rank-5 零填充与裁剪（alpha=1、beta=0），并支持沿用 Tensor Transform alpha/beta 缩放的 rank-5 无填充调用。rank-5 支持带独立正步幅的 FP32、FP16 和 BF16 D/H/W folding 与 unfolding。RTX 3080 测试覆盖 rank-4 和 rank-5 三种存储格式的混合填充/裁剪、独立步幅、缩放、三种存储格式的 rank-5 D/H/W folding 与 unfolding，以及写入前拒绝无效调用。负填充按 SDK 裁剪处理，仍需与厂商库比较。[Tensor Transform Ex 测试](../tests/cudnn_transform_tensor_ex.c)

四个序列的描述符函数运行在主机和四轴版式和批量主轴长度的圆曲上。回归运行在无效的制导器路径中，并检查无效的长度和重复的轴使描述符完好无损。 [序列描述测试](../tests/cudnn_seq_data.c)

`cudnnSetCallback` 和 `cudnnGetCallback` 配置一个用于 SDK 错误诊断的全过程处理器。 手动处理器同步运行在配置锁外，可以重新输入 SDK 而不反复调回。 传递空处理器可以恢复 SDK 的默认行为，同时保存线性本地错误报告。 公开 - API 测试检查错误传送、 严重性掩码和在没有生成器情况下返回。 [调回测试](../tests/cudnn_error_callback.c)

`cudnnGetTensorSizeInBytes` 返回 3 至 8 维 FP32、FP16、BF16 张量按步幅计算的完整地址跨度。`cudnnGetTensorNdDescriptor` 返回实际维数，写入的维度与步幅数量受调用者指定的容量限制。8 维用例检查了容量 1、5、8，拒绝 9 维时保留原描述符，以及重新配置为 4 维。传统 Softmax 支持 4 至 8 维。高于 5 维时，空间轴如果未紧密排列，调用会在写入前返回 `CUDNN_STATUS_NOT_SUPPORTED_LAYOUT`。

遗留的 2D 集合描述符支持最大值、 最大值( 包括铺设和平均排除铺设)。 前向和后向运行在 rank-4 FP32 的 10个和 NCHW 的 10 个上下的和加上 NHWC 长。 RTX 3080 上的八个数字案例包括重叠的窗口、 斜面 2、 矩形窗口和底线。 与 CPU 引用的最大绝对差是 4.77e−7 ( 圆形 )。其它案例检查了两个最大 NaN 策略和事件。 窗口必须交叉输入。 输入和输出缓冲必须有断开的地址范围。 两种无效的形状调用都保持了输出完整。

传统 BatchNorm 推理使用调用者提供的均值和方差，支持 rank-4 和 rank-5 FP32 张量。RTX 3080 测试覆盖空间、空间持久性和逐元素模式、带填充的 NCHW/NHWC 与 NCDHW 数据、派生和显式参数步长、alpha/beta 累积、零 epsilon、零方差加正 epsilon，以及原地执行。六个 rank-4 案例每个检查 210 个输出，和双精度 CPU 公式的最大绝对误差低于 4.77e−7。新增 rank-5 回归覆盖派生的 1xCx1x1x1 参数描述符、FP32/FP16/BF16 存储和保护区。无效参数、缓冲区过小和不安全重叠会在写入前被拒绝。[FP32 硬件测试](../tests/cudnn_batchnorm.c) · [rank-5 硬件测试](../tests/cudnn_batchnorm_inference_rank5_gpu.c)

Rank-4 和 rank-5 BatchNorm 推理支持 FP16 数据配 FP32 参数，以及 BF16 数据配 BF16 参数。计算和主机缩放使用 FP32，输出按数据类型舍入。RTX 3080 回归检查 rank-4 的空间和逐元素模式、rank-5 空间模式、不同的填充步长、原地和非原地缓冲区，以及拒绝不匹配的输出描述符。[混合推理回归](../tests/cudnn_batchnorm_inference_mixed_gpu.c)

后端前方和后向支持 FP32, FP16 和 BF16 rank-4 计数器，具有正面的不重叠长步、 整形窗口和步态，以及不同的编程前和编程后方。 三种模式是最大集合和平均集合，与 disvisor 协议合并。 训练时，最大集合写着已签名为 8-, 32- 或 64-bit 窗口相对指数，并将其用于后向，或者从前方输入中重新计算获胜者。等值最大值选择行主扫描顺序中的第一个输入。 指数 stror 跟随输出形状，并随其自身步伐前进。 当分数值描述符属性代表整数时，支持它们。

RTX 3080 后端 C 测试将 364 前向输出和梯度值与 CPU 的分布引用进行对比，该引用贯穿六个配置，包括一个 CUDA Graph重放。 最大绝对错误是 2.98e−8. 测试核实的索引值和空洞，并证实一个大小不足的索引连接使两个输出缓冲都完好无损。NVIDIA cuDNN 前端 v1.33.0 执行三种模拟模式，然后是 ReLU, 检查 24 结果和八个最大指数。 分数再切换和内插仍然打开。 平均排除划线要求每个窗口交叉输入。 [NVIDIA 抽样](https://docs.nvidia.com/cudnn/latest/operations/Resampling/) / [后端验证](../tests/cudnn_graph.c) / [前端验证](../tests/cudnn_frontend.cpp)

FP16 和 BF16 路径使用 FP32 的算术和已申报存储类型的圆目的。 Tensor 大小查询和校验使用两字元素宽度。 RTX 3080 检查覆盖了双对齐的嵌入缓冲和全卫区。 后端 C 匹配了全部 520 前方存储的值和位渐变值，包括两个格式的索引最大集合和 CUDA 图重放。NVIDIA cuDNN 前端 v1.33.0 匹配了 48 额外的低精度前方值和 16 最大指数。 遗留的 API 匹配了 480 测试的所有输出值和梯度值，包括 FP32 alpha/beta 缩放、 事件排序跨流执行，以及平均没有 X/Y 的后向。遗留的测试检查了混合型的拒绝，其中含有完好输出，双向连接，每个格式中最小的正次正常状态都保留了。其他图形操作员保留了它们各自的数据类型限制。 [遗产共享合同](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnpoolingforward) - [集合测试](../tests/cudnn_pooling.c)

遗留的 Exmor Nd 设置器和获取器接受 rank-4 和 rank-5 FP32, FP16 和 BF16 描述器。 包装设置器计算 NCHW / NCDHW 或 NHWC / NDHWC 步。 明确的设置器保留了调用器的步调。 集合 Nd 调用器配置和查询 2D 和 3D 窗口，并得出匹配的输出尺寸。 批量组合使用独立的深度、 高度和宽度窗口、 步态和垫线。后端重现支持不同的编织前和编织后，其最大索引在整个 3D 窗口中是一个行主偏移符。

在 RTX 3080, 18 遗留量和后端体积配置中，3,384 输出值和梯度值与 CPU 散射参考值对照，216 窗口-对应最大指数和 CUDA 图重放在所有三种存储格式中。 FP32 错误留在 1e−6, 和 FP16 和 BF16 值匹配的存储位数之内。测试范围包括包装和添加的 rank-5 版式、 描述性圆形以及拒绝 3D 描述性2D 输出描述性请求。 NVIDIA cuDNN 前端 v1.33.0 推断出 rank-5 输出形状，运行了 9个具有 216 校验输出值和 72 最大指数的前方配置。 其他遗留操作员仍受各自的级别限制。 [NVIDIA 集合描述符](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.12.0/api/cudnn-ops-library.html#cudnnsetpoolingnddescriptor) · [后端和遗产验证](../tests/cudnn_graph.c) · [前端验证](../tests/cudnn_frontend.cpp)



FP32 rank-4 和 rank-5 批量正常化训练计算正常化的人口差异和运行平均值的样本差异。向后计算输入、比例和偏差梯度，并可以重新使用或重新计算已保存的统计数据。空间-持久性模式使用与空间模式相同的减少值。 RTX 3080 使用的测试 255 空间个案中每个通道的样本，并覆盖每起活动的统计数据，有区别 alpha/beta 混合、精确的本地输出或输入梯度，以及 CUDA 连接独立流的事件。检查了四个案例 3,060 远期值和 3,588 梯度值，加上保存和更新的统计数据。相对于双精度的最大绝对错误 CPU 参考文献和有限差异如下： 5.22e−7. 需要不重叠正面产出和统计数字数以万计。 FP32 存储，如此大的偏移加上小的变异会影响缓存梯度。 FP16 和 BF16 数据支持 rank-4 和 rank-5 训练和落后 APIs 使用时 FP32 近似参数和统计。 RTX 测试覆盖使用 Ex 的训练 API、NCDHW rank-5 布局、两字节数据缓冲、输出和梯度值以及未触及的填充。[FP32 测试](../tests/cudnn_batchnorm.c) · [混合精度测试](../tests/cudnn_batchnorm_training_mixed_gpu.c) · [rank-5 测试](../tests/cudnn_batchnorm_rank5_gpu.c)

后端批次正常化推断遵循 NVIDIA cuDNN 前端 v1.33.0. 所使用的描述符合同。 它读取了所提供通道的正反标准偏差( `INV_VARIANCE_DESC` 输入)、 缩放和偏差。 它接受 rank-4 和 rank-5 FP32 输入和输出长不重叠的反射。 每个参数振标的等级与数据相同，频道范围 C 和所有其他轴的单吨尺寸。一个 C 客户端提交了 ReLU、 正常化和比例生成的 ADD 描述符，以反向依赖性顺序。 执行计划解决了虚拟的 10个，并将所有 CPU 的结果匹配在一个无阻断流上。 前端 C++ 客户端也匹配了 90 输出的 rank-4 正常化加上 ReLU 和 180 输出的独立 rank-5 正常化，包括铺设的长途和独立跨行参数。rank-5 节点需要零工作区。 客户端验证了一个大小不足的连接数据没有损坏目的地。 [NVIDIA 前端操作](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm_inference.h) / [前端验证](../tests/cudnn_frontend.cpp)

后端批次常规化训练前描述符支持 rank-4 和 rank-5 FP32 以每条通道的统计数字计数。 它需要 Epsilon 和可选的动力作为 FP32 主机在变量包中绘制卡路里。 它可以生成正常输出，保存平均和反标准偏差，并单独移动平均和抽样差异。 前端 v1.33.0 执行 rank-4 计划三次，有动力 0, 0.25 和 1. 计划中的推理节点消耗了节省的训练统计数据。 rank-5 案例使用嵌入的 Epsilon 将虚拟统计数据传送到后方。 3,600 数据产出和 36 与独立双精度对比的统计值 CPU 计算，最大绝对误差在下方 2.39e−7. 无法读取的主机电路标地址、 负 Epsilon 和超出距离的动向仍保持原样。 多 - GPU 同侪统计仍然开放。 [NVIDIA 前端操作](https://github.com/NVIDIA/cudnn-frontend/blob/v1.33.0/include/cudnn_frontend/node/batchnorm.h) · [前端验证](../tests/cudnn_frontend.cpp)

后端的批次正态向后退生成 rank-4 和 rank-5 FP32 Exclor 的输入、 比例和偏差梯度。 前端客户端发送了从训练前节到同一计划中的后向的默认和反向标准偏差。 它检查 2,094 梯度值与 CPU 双精度前向损失的中心差异，包括独立的梯度长和斜线。合并的前方、统计和梯度检查在 2.39e−7. 下有一个最大的绝对错误。 C 客户在无阻断流上运行可选的重计路径，提供主机 epsilon 并验证 12 梯度。 该测试拒绝在任何写作前的描述定稿和负 Epsilon 时缺失的统计和 epsilon。 [NVIDIA 正常化](https://docs.nvidia.com/cudnn/latest/operations/Normalizations/) · [前端验证](../tests/cudnn_frontend.cpp) · [后端验证](../tests/cudnn_graph.c)

独立遗留激活电话支持 FP32 sigmoid、 ReLU、 tanh、 剪切的 ReLU、 ELU 和 Swish 用于正向的 四维张量; RTX 3080 ReLU 测试覆盖纳纳民族(NN)政策、 签署零、 零beta NaN 目标及在位别名。 对于另外五个模式，一位正式头目 C 客户先排队后退，在一个无阻塞的流上，有 NCHW 输入和 NHWC 输出。8个配置( 包括4个Swish beta 值) , 每个检查 12 前方值和 12 梯度，与双精度 CPU 函数和中心差异相对。 最大的绝对错误是每个方向低于 2.39e−7。 有限偏差样本避免了片断边界。 测试不会在 NVIDIA 的 cuDNN 执行中建立位对等。

<a id="versioned-driver-lookup"></a>
### 版本 Driver 查询

两个 Driver 个条目 ABIs 和 Runtime 查询共享 137 版本了 124 基名的条目。 版本阈值符合已公布的 CUDA 12.9 函数指针类型。 对于每个条目，解析的遗产和每行函数指针都匹配导出符号。测试过的 CUDA 12.9 客户端解决了正确的正则背景和流查询签名，使用每面线默认流启动一个内核，并检查 65 值和两个守护字。 同一客户端与捆绑的和 NVIDIA 头文件一起传递，每个头文件都是为遗留和每面线默认流编译的。 无法使用的功能的查询和新版本 API 版本返回一个空函数指针。从 API 版本 12.4, `cuFuncGetParamInfo` 报告参数从装入的 cubin 中抵消和大小。 Driver 支持只设抵消的查询。 匹配的 Runtime 调用解答注册主机功能。 RTX 3080 检查读取矢量内核的四个参数，1-, 2-, 3-, 4-, 5- 和 8-byte 遗留启动固定参数，以及集合内核的 168-byte 参数。

<a id="per-thread-default-stream-memory-and-launches"></a>
### 每行默认流内存和启动

CUDA 12.9 Runtime PTDS 线性、投放副本和字节填充条目选择了每条线索默认流。 Runtime 内核和扩展内核启动和流查询项选择了该串流为空控。 SDK 仍然使用一个 CUDA 所有人主机线和一个共享的 GPU 队列。

可选主机到设备副本在启动源之前将选中流的先前工作留存下来。 将主机到设备操作等待完成。 设备到主机操作在返回前完成，使用 GPU 中位器进行可选目标。 设备到设备复制件和设备填充可以记录在 PTDS 捕捉中。 需要主机访问或串流完成的呼叫拒绝捕捉选中的流。在 CPU 读取结果之前完成被钉住的主机填充。 遗留入口保留了它们现有的行为。 [NVIDIA 同步规则](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/api-sync-behavior.html) - [NVIDIA 默认流](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/stream-sync-behavior.html)

RTX 3080 检查覆盖置放、 保护线性传输和投放传输、 记录复制和填充节点、 捕捉孤立和独立普通和扩展内核启动。 完整的图形回归以两种默认流模式的官方 CUDA 12.9 头文件运行。 全部 27 PTDS / PTSZ 变量由这些头文件宣布的已经出口的 Runtime 入口都在库的符号表中。[Driver 测试](../tests/driver_proc_address.c);[Runtime启动试验](../tests/runtime_launch_config.c);[切入式复印测试](../tests/pitched_copy.c)

<a id="cuda-virtual-memory"></a>
### CUDA 虚拟内存

Driver 保留 GPU 虚拟地址，单独分配 64 KiB- granulal 设备- 本地物理存储，并通过 Vulkan 稀疏缓冲连接到兼容的 NVK 铸造器上。 设定区域开始无法访问。 Read/write 访问将物理页面捆绑起来，取消它们。RTX 3080 测试覆盖了两个映射的复制，使用这些设备指针运行一个 Cubain, 拒绝提交前的空白，异常的映射、 重新映射和处理寿命。 此设定将一个保留限制在 4 GIB。 仅读访问、 可分享控控控以及部分映射权限仍然打开。 额外的 GPU 测试将同时验证投影者暴露稀有别名的位置。 [硬件测试](../tests/driver_vmm.c)

<a id="allocation-metadata-and-synchronization"></a>
### 分配信息与内存同步

在 Intel macOS 26.7.6、RTX 3080 和系统 NVK（`5734f5e73e2623a8`）上，分别使用 SDK 与 NVIDIA CUDA 12.9 头文件编译、链接并运行了[指针测试](../tests/pointer_attributes.c)、[虚拟内存测试](../tests/driver_vmm.c)和[图内存测试](../tests/graph_memory.c)。Driver 与 Runtime 按版本查询 `cuCtxGetApiVersion`（3020）、`cuPointerSetAttribute`（6000）及 `cuPointerGetAttributes`（7000）时，两条路径返回了相同的函数入口。

指针测试覆盖批量查询默认值、无效请求不写入部分结果、主机和设备别名，以及按流顺序复用内存池时的分配标识。启用分配级和上下文级同步后，在每线程默认流上传输 1 MiB 数据，立即检查流完成状态并逐字节比对，均通过。虚拟内存测试区分地址预留、物理映射和访问权限，验证重新映射后的物理块标识不变，并在跨页数据上运行向量内核。图内存测试检查分配前、启动后、释放后和可执行图销毁后的指针状态。上述结果覆盖单个 CUDA 设备。暂不支持 P2P 令牌和托管内存分配。

在 SDK 解压目录中运行 `bin/pointer_attributes`、`bin/driver_vmm cuda/kernels/vector_add.sm_86.cubin` 和 `bin/graph_memory`。独立复核 ABI 时，使用 NVIDIA CUDA 12.9 Runtime、NVCC、CCCL 的头文件目录编译对应的 C 源文件，再链接 SDK 的 `libcudart_nvk` 和 `libcuda_nvk`。

<a id="driver-graph-dependencies"></a>
### Driver 图表依赖性

Driver 支持查询进出的附属关系，添加和删除边缘，以及检查 CUDA 12.3 通过 v2 入口。 Runtime APIs 显示相同的操作和边缘元数据。 图表可执行文件保持自己的依赖性快照。 RTX 3080 回归覆盖源编辑、循环和重复拒绝后的图回放，并精确去除注释边缘。 需要早期程序启动的边缘可以被检查和编辑。 图形即时化和可执行更新拒绝这些排程模式。 [Driver 测试](../tests/cuda_graph.c) · [Runtime 测试](../tests/runtime_graph_dependencies.c)

<a id="driver-and-runtime-fatbin-loading"></a>
### Driver和Runtimefatbin桶装载

装载器更喜欢 sm_86 cubin , 并且可以使用配置的 nvJitLink 工人来编译兼容 PTX。 Runtime 注册将选中的字节保留在当前的上下文中，并且将其装入沉着。 读者会检查全部申报的范围，包括覆盖多个可读映射的fatbin桶。

RTX 3080 测试使用 NVIDIA nvFatbin 12.9.82 生成 Z标准模式和 raw-LZ4 模式中的 PTX - 仅用cubin 和混合镜像。通过 Driver 文件、内存装载和 Runtime 登记检查向量加法结果和输出保护。 CPU 测试在绘图边界上运行错误的框和无法进入的内存。 [CPU 测试镜像](../tests/test_module_fatbin.py) · [GPU 测试镜像](../tests/module_fatbin_gpu.c)

PTX JIT 测试覆盖 Driver 模块负荷， Driver 链接和 Runtime 从内存和文件装入库。 全部 257 输出结果和两个卫兵匹配 RTX 3080. 模块和库加载返回动词 nvJitLink 通过调用器的封闭日志缓冲信息，包括书面长度。 回归测试完整和短时间的日志，检查文件的静态装入。 Driver 链接测试还检查导入返回镜像的字节是否保持不变。 PTX 内核通过 nvJitLink 12.9.86. 使用 38 无上限的登记册 29 使用时 `CU_JIT_MAX_REGISTERS=32` . " 零 " 请求产生 22 之后登记 nvJitLink 适用最小值 sm_86 。所有三个链接镜像都产生相同的整数结果。 RTX 3080. 模块装入和 Driver / Runtime 从内存装入库或文件也生成 29 登记册 32-register 上限和相同整数结果。 [JIT 选项测试](../tests/cuda_jit_flags_gpu.c) · [登记册限制测试](../tests/driver_link_max_registers_gpu.c)

<a id="cuda-driver-module-function-queries"></a>
### CUDA Driver 模块功能查询

`cuModuleGetFunctionCount` 和 `cuModuleEnumerateFunctions` 列出一个已装入模块可执行的入口。 `cuFuncGetName` 和 `cuFuncGetModule` 查询每个函数的名称和所有者。 RTX 3080 测试检查是否与命名的查找、 无效和残废控控点相一致，以及 CUDA 12.9 解答器版本的门。 [模块函数测试](../tests/driver_module_introspection.c)

<a id="cuda-driver-libraries-and-kernel-handles"></a>
### CUDA Driver 库和内核把手

`cuLibraryLoadData` 和 `cuLibraryLoadFromFile` 保留 cubin, Fatbin 或 JIT - 编译 PTX 用于不同背景。 `CUDA_MODULE_LOADING=LAZY` 使用 Driver 导入了一个模块，用于一个背景。 `EAGER` 也输入到库负载的活环境中，并在创建时准备以后的背景中。 本地内核查点和参数元数据可以在上下文现时之前提供。

`cuKernelGetFunction` 返回上下文所属函数。 A `CUkernel` 抛到 `CUfunction` 也与 `cuLaunchKernel` ,它选择了拥有清晰流的上下文。一个库的内核可以保存上下文重置。 `cuLibraryUnload` 发布其借用模块、功能和装置全球地址。 `cuKernelSetAttribute` 可以为设备设置动态共享存储限制。管理下的符号和主机通用表格仍然不支持。 [库测试](../tests/driver_library.c) · [解析器测试](../tests/driver_proc_address.c)

<a id="cuda-runtime-libraries"></a>
### CUDA Runtime 库

`cudaLibraryLoadData`和`cudaLibraryLoadFromFile`接受 Cubin、Fatbin和PTX, 并返回与 Driver API 共享的库控件。 应用程序可以通过 Runtime 绘制内核和查询上下文- 局域全局。 `cudaKernel_t` 可传送到 Runtime 启动和功能查询 APIs。 一个明确的流选择内核启动的背景。

`cudaGetKernel` 显示在编译器注册主机根后面的现有模块。 两种启动表格都保留相同的设备，并保留恒定的全局。 内核控管能维持 Runtime 上下文重置，并且能够解决新的上下文模块。 每一个设备动态共享的内存设置可以在库的寿命内重新设置，而函数级别设置则优先。 [Runtime 测试](../tests/runtime_library.c) / [注册全球测试](../tests/device_globals/runtime_device_globals.cu)

当串流抓取阻止卸载编译器登记时，Runtime报告抓取错误并保留其余模块，这样调用器可以在抓取结束后以相同的注册方式重试。 注册的主机根在清理中无法使用。 [登记测试](../tests/module_fatbin_gpu.c)

<a id="cmake-client-using-the-cuda-sdk-compiler"></a>
### CMake 客户端使用 CUDA SDK 编译器

CMake 4.5.1 创建本地 x86-64 Mach-O 客户端 SDK 编译器和严格的未定义符号检查。 CUDA - 语言路径也配置了真实的Clang 21.1.8 编译器标识和补丁 PyTorch v2.8.0 CUDA 发现模块。 它已装入 cuDNN 9.28.1 和所有匹配 513 CUDA 向量添加结果 RTX 3080. 递归 PyTorch v2.8.0 退出生成的构建目标 CUDA , cuDNN , NVRTC 和 Python 已启用。 `torch_cuda` 目标已编译为 Hardshrink 和 Softshrink 编译单元并嵌入 28 和 56 sm_86 内核准确的 Mach-O 对象通过 ATen 硬化前向和后向测试 RTX 3080 连接到现有 C10/ATen 主机带。 [CMake 工具链探测器](PYTORCH-TOOLCHAIN.md)

<a id="cuda-device-globals-inside-cubins"></a>
### CUDA 设备在 CUBINS 内全局

sm_86模块的初始化和恒定数据在第一次 RTX 3080 启动和第二次 `{8, 5, 9}` 上返回了 `{7, 5, 8}`。测试演习的迁移、初始化负荷和持久性设备都写了下来。 NVK 模块-全球桥的Driver 模块在装入内核功能之前还用名称解决了可写入和恒定符号。 地址在模块卸载前仍然有效。RTX 3080 探测器检查地址和大小查询，部分写作，设备从恒定内存复制，卸载后拒绝。

Runtime 解析了 CUDA 编译器注册的可写和常数符号。 探测器验证大小和查询地址，同步和不同步的复制件，以偏移、 流顺序和内核访问两种默认流模式。 这些路径覆盖了被支持的 Cubain 区域存储的符号。 [设备全局探测器](../tests/device_globals/README.md)

<a id="cuda-driver-copies-with-inferred-direction"></a>
### CUDA Driver 自动识别复制方向

在 RTX 3080 上，分别使用项目和 NVIDIA CUDA 12.9 头文件，以传统默认流和每线程默认流两种方式编译并运行了 [driver_unified_copy.c](../tests/driver_unified_copy.c)。原生客户端从 API 版本 4000 起可查询 `cuMemcpy` 和 `cuMemcpyAsync`，从 7000 起可查询每线程默认流入口。测试覆盖四种线性复制方向、奇数字节长度、锁页内存别名、只读注册内存、跨流事件、带步幅的统一地址，以及无效请求不改变目标数据。

五节点图复制两个输入，在 GPU 上计算 257 对数的和，再通过第二个设备缓冲区读回。更换输入后重放三次，771 个结果及两端保护值均正确。另一张图验证锁页主机复制、上传和下载的执行顺序。可执行图只允许保持原复制方向的参数更新。[虚拟内存测试](../tests/driver_vmm.c) 验证跨页复制与访问权限撤销。以上操作通过地址分类完成。GPU 访问主机缓冲区仍需显式设备别名，因此两种统一寻址能力查询都返回零。

<a id="cuda-array-storage-and-transfers"></a>
### CUDA 数组存储与传输

在 RTX 3080 上使用 SDK 与 NVIDIA CUDA 12.9 头文件，分别以传统默认流和每线程默认流模式运行[数组测试](../tests/cuda_arrays.c)。测试覆盖 24 种格式与通道数组合，在 Driver 与 Runtime 之间交叉创建、查询和释放数组。同时检查分层数组和立方体贴图的维度、上下文归属和失效句柄。

数组数据通过设备缓冲区送入向量加法内核，257 个结果和两端保护值全部匹配。FP16 四通道的带步幅复制保留了填充区。三次图重放保留三维数组句柄，Driver 字节偏移和 Runtime 元素偏移转换正确。数组销毁后重新分配存储，原图仍会拒绝失效句柄。RGBA8 批量测试覆盖指针和数组端点、以元素计量的行长，并验证第二项无效时两个目标都保持不变。

<a id="mipmap-levels-and-whole-array-mappings"></a>
### 多级数组与整块映射

在 Intel macOS 26.7.6 和 RTX 3080 上，[mipmapped_arrays.c](../tests/mipmapped_arrays.c) 使用 SDK 与 NVIDIA CUDA 12.9 头文件，在两种默认流模式下均通过。检查覆盖八种形状、奇数尺寸、级数上下限、层数与面数保持不变、各级独立写入、上下文销毁、三次图重放以及失效句柄。客户端还核验了 32 字节的内存需求结构、96 字节的映射描述符，以及多级数组（5000）、数组映射（11010）和内存需求查询（11060）的入口版本边界。

系统 NVK 渲染器支持 64 KiB 的稀疏缓冲区页面。257 × 9 的单通道 uint32 数组需要 65,536 字节，包含五级的 513 × 33 uint32 数组需要 131,072 字节。两者通过一次提交绑定到同一物理内存池中互不重叠的区域。映射或解除映射时，如果第二项参数无效，第一项的状态保持不变。向量内核通过事件在两个流之间传递数据，257 个求和结果均正确。解除映射并重新绑定后，即使调用者在映射期间释放了物理内存句柄，源数据、输出以及第 4 级标记值仍与原值一致。

运行 `bin/mipmapped_arrays cuda/kernels/vector_add.sm_86.cubin`，再使用 `bin/mipmapped_arrays_ptds` 复测。渲染器不支持稀疏绑定时会跳过映射部分，普通多级数组测试仍会运行。延迟映射按整块资源绑定，返回前会等待绑定栅栏完成。

<a id="sparse-array-transfers"></a>
### 稀疏数组传输

在 Intel macOS 26.7.6 和 RTX 3080 上，[sparse_arrays.c](../tests/sparse_arrays.c) 使用 SDK 与 NVIDIA CUDA 12.9 头文件，在两种默认流模式下均通过。测试核验了 48 字节结构布局、按版本查询入口、拒绝无效批次、最后一块缺页时保留目标标记、交换物理页，以及两条流之间 257 个向量求和结果完全一致。还验证了解除映射并重新绑定后的图重放、跨八块的三维数据传输、边界错开的数组复制、各层隔离，以及只映射两页尾部中的一页。

运行 `bin/sparse_arrays cuda/kernels/vector_add.sm_86.cubin`，再使用 `bin/sparse_arrays_ptds` 复测。该测试要求支持稀疏缓冲区绑定。内核在两次数组传输之间使用线性设备缓冲区计算，测试不覆盖纹理采样和表面指令。

<a id="driver-and-runtime-batch-copies"></a>
### Driver 与 Runtime 批量复制

在 RTX 3080 上使用 SDK 和 NVIDIA CUDA 12.9 头文件，分别以传统默认流、每线程默认流两种模式运行了[批量复制客户端](../tests/batch_copy.c)。测试验证了 24 字节的属性结构、40 字节的操作数结构、112 字节的三维操作结构，以及 CUDA 12.8 的函数入口版本边界。三维批量复制接口支持指针和紧密排列的数组。

客户端把 13 项独立复制划分为三组属性，检查主机回调后的流顺序、跨流事件依赖、短生命周期源缓冲区的立即复用，以及最后一项无效时所有目标保持不变。两组三维数据往返复制后，行和切片填充区均保持完整。四节点图捕获两项 Runtime 上传、一个向量内核和一次 Driver 三维读回。清空调用方的描述符后重放三次，771 个求和结果和两端保护值全部正确。要求在调用期间读完源数据的操作会使捕获失效，因为延后重放无法满足该生命周期约束。

<a id="cuda-driver-2d-memory"></a>
### CUDA Driver 二维复制

`cuMemcpy2D_v2`、`cuMemcpy2DAsync_v2` 和 `cuMemcpy2DUnaligned_v2` 共用逐行复制实现，各自提供默认流 ABI 入口。基于 NVIDIA 官方 CUDA 12.9 头文件的 RTX 3080 测试覆盖字节和行偏移、带填充的主机与设备复制、3020 版本查询边界、PTDS/PTSZ 入口和错误保护。支持线性 `CU_MEMORYTYPE_UNIFIED` 端点和紧密排列的 CUDA 数组。[ABI 与硬件测试](../tests/driver_copy2d.c)

<a id="cuda-driver-16-bit-and-32-bit-fills"></a>
### CUDA Driver 16-bit和32-bit填充

`cuMemsetD16`、`cuMemsetD32`、`cuMemsetD2D16`、`cuMemsetD2D32`及其非同步表单写入线性设备内存。计数和宽度在元素中，行曲以字节表示。 RTX 3080 测试覆盖不匹配至四字的 16-bit 目标、 守备行布、 图捕获和重放以及遗留的 PTDS 和 PTSZ 解答器条目。 图解器返回元素中的原始元素大小和宽度。 [填充测试](../tests/driver_memset_16_32.c) - [CUDA 同步行为](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/api-sync-behavior.html#memset)10

<a id="cuda-driver-3d-memory"></a>
### CUDA Driver 三维复制

`cuMemcpy3D_v2` 和 `cuMemcpy3DAsync_v2` 及其 PTDS/PTSZ 入口支持带步幅的主机和设备线性内存，可设置字节、行及切片偏移。RTX 3080 测试使用 NVIDIA CUDA 12.9 Driver 头文件，覆盖两种默认流、锁页异步传输、四种复制方向、填充区保护，以及存在未映射行时在写入前拒绝操作。任一线性端点均可设为 `CU_MEMORYTYPE_UNIFIED`，紧密排列的数组支持 LOD 零级。[ABI 与硬件测试](../tests/driver_copy3d.c)

<a id="cuda-runtime-3d-memory"></a>
### CUDA Runtime 3D内存

`cudaMalloc3D`、`cudaMemcpy3D` 和 `cudaMemcpy3DAsync` 支持带步幅的线性内存、自动识别复制方向、三维偏移及每线程默认流入口。RTX 3080 回归在两种默认流模式下检查同步与异步复制、边界和无效数组句柄。[硬件测试](../tests/pitched_copy3d.c)

`cudaMemset2D`, `cudaMemset3D`, 其无序和单轨变量，Driver `cuMemsetD2D8` 家族填充投影、 线性存储，但不覆盖行或切片粘贴。 在提交前验证后继范围，捕获的填充成为 CUDA Graph间距节点。 `cuGraphMemsetNodeGetParams` 和 `cudaGraphMemsetNodeGetParams` 查询一个符合二维参数布局的被捕获的填充。量子填充可以重放，它们的整片几何在这些抓取器中没有代表。 测试通过两个公开的 ABIs 查询相同的节点。 [筛选填充测试](../tests/pitched_memset.c)

<a id="curand-philox"></a>
### cuRAND 菲卢克斯

主机 `CURAND_RNG_PSEUDO_PHILOX4_32_10` 支持种子、 偏移、 流、 无符号的 32-bit 数据、 FP32 / FP64 制服 `(0, 1]` 和 FP32 / FP64 正常和日志正常。 RTX 3080 的结果匹配了独立的 Philox 已知的答案引用，并可在重置种子和偏移中复制。 测试检查样本意味着和差异，当标准偏差为零时保留 FP64 平均值。NVIDIA cuRAND 流的精确顺序未经核实。 [硬件测试](../tests/curand_philox.c)

<a id="nvrtc-optix-ir-and-pch-queries"></a>
### NVRTC OptiX IR和PCH查询

供应商编译员将 `--optix-ir` 转发，并通过 `nvrtcGetOptiXIRSize` 和 `nvrtcGetOptiXIR` 返回 OptiX IR。 它也传送每个程序 PCH 创建状态和所需的堆积大小。 CUDA 12.9.86 编译员测试在没有 GPU 启动的情况下检索 OptiX IR。 PCH 启用的请求共享了一名私人编译员及其销售商的堆积。供应商汇编器明确报告创建并随后使用内容不变的 6,930,432 字节 PCH。 CPU 测试还涵盖同时提出的请求和横跨叉段的会话隔离。 PCH - 使用二进制可以要求兼容的堆放地址，因此这一结果涵盖在一个留存的编译器实例中的再利用。 [OptiX 测试](../tests/nvrtc_extended_abi.c) / [PCH 测试](../tests/nvrtc_pch_artifact.c)

`nvrtcSetFlowCallback` 在 `nvrtcCompileProgram` 期间接收 NVIDIA 编译器的进度回调。 返回 `1` 取消 `NVRTC_ERROR_CANCELLED` 的当前编译。 回调有效有效载荷留在客户程序内，保留参数为无效。 回调必须遵循 NVIDIA 对重新输入编译器 APIs 的限制。 客户端还可以启用可选的 C++ `nvrtcGetTypeName` 帮助器，包括 Clang 和 GCC `NVRTC_GET_TYPE_NAME`。CPU 测试检查继续并取消。 RTX 3080 测试运行一个编译的 CUBIN, 安装回调，并验证所有 259 输出值。 [调回测试](../tests/nvrtc_flow_callback.c) / [RTX 测试](../tests/nvrtc_compile_run.c)

<a id="cuda-event-timing"></a>
### CUDA 事件计时

`cuEventElapsedTime`、`cudaEventElapsedTime` 及其 `_v2` 表格用毫秒测量 GPU 时间戳。 版本的 Driver 解答器从 CUDA 12.8. 中选择 `cuEventElapsedTime_v2` , 每个计时记录都提交共享 NVK 队列上的查询。 折叠时间调用返回 CUDA 状态，而记录或未记录或计时障碍事件的无效手势状态都处于等待状态。 屏蔽事件同步使用设备栅栏。跨流测量可包括在共享队列上的任何干预工作。

在RTX 3080,上，一个客户端根据NVIDIA CUDA 12.9 前置和反向间隔测量的标本进行了编译，在相同事件时获得零，并在排队的内存填充时观察到`CUDA_ERROR_NOT_READY`。 重新记录和销毁测试覆盖待查问题。 Runtime测试对内核、双流制片和消费序列进行计时，然后比较输出值和边界保护值。 队列需要 Vulkan 倍印支持。[CUDA Driver事件 API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__EVENT.html) [Vulkan 时间戳查询](https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps) [Driver 回归](../tests/driver_proc_address.c)

<a id="stream-ordered-memory-pools"></a>
### 流序存储池

Driver 和 Runtime 支持设备 0, 的默认和自定义集合，以及免费、 单池再利用控制、 保留和使用字节会计和修剪。 缓存区块是 Vulkan 设备分配。 提交的工作和推迟留存使用共享的 NVK 队列序列。 GPU 底部的内存一直被分配到最后可能的用途完成后。 明确的剪辑和 stream/event 同步回收已经免费完成。Runtime和Driver披露了13游泳池的呼声，包括CUDA 11.2 Driver搜索版本和每行默认流变体。

开 RTX 3080, 独立客户端已检查 16,384 GPU - 填充具有同一流再利用、事件排序的跨流再利用和普通分配留存的字节。 它还检查了池的选择、再利用控制、剪裁后的保留内存、高水标记，以及用实时分配的方式销毁池子后的清理。 NVIDIA CUDA 12.9 用于创建遗产和经传的每条线索模式的头文件。 IPC 和主机 NUMA 游泳池仍然开放。 [内存池 API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY__POOLS.html) · [硬件测试](../tests/memory_pools.c)

<a id="cuda-graph-generic-node-apis"></a>
### CUDA Graph 通用节点接口

Driver 和 Runtime 提供各自带 `cu` 或 `cuda` 前缀的 `GraphAddNode`、
`GraphAddNode_v2`、`GraphNodeSetParams` 和 `GraphExecNodeSetParams`。
通用创建接口支持内核、拷贝、填充、主机函数、克隆子图、空节点、
事件记录与等待，以及内存分配和释放。更新源图和可执行图的参数时，
沿用对应专用接口的限制。可执行图各自保留快照，支持将 Runtime 库的
内核句柄解析为 Driver 函数。

CUDA 12.3 起的添加接口可以在创建时指定边数据。SDK 在添加节点前校验
依赖。内核程序化依赖的元数据可查询，当前图重放使用普通依赖。
RTX 3080 测试使用 NVIDIA CUDA 12.9 官方头文件，执行混合 Driver 和
Runtime 的图，并验证 GPU 输出、边界保护值、回调顺序、参数更新和
内存分配的生命周期。 [Driver API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__GRAPH.html) · [真机测试](../tests/cuda_graph_generic_nodes.c)

<a id="cuda-graph-symbol-copies"></a>
### CUDA Graph 符号复制

Runtime 为 `cudaGraphAddMemcpyNode`、`cudaGraphMemcpyNodeSetParams` 和 `cudaGraphExecMemcpyNodeSetParams` 分别提供 `ToSymbol` 和 `FromSymbol` 接口。C++ 传入已注册变量的引用，C 传入主机注册标识。字节偏移和非零长度须在符号范围内。另一端可以是 CUDA 分配的页锁定主机指针或设备指针。更新可执行图时须保持复制方向不变。

在 Intel macOS 和 RTX 3080 上，[符号测试客户端](../tests/device_globals/README.zh-CN.md) 使用 SDK 和 CUDA 12.9 头文件均通过。测试覆盖 GPU 写入、常量读取、图克隆、实例隔离、非对齐的两字节复制、更新失败和流捕获。重新注册模块后复用了原设备地址，旧节点在任何写入前拒绝重放，重新绑定并实例化后成功。Driver 用 `cudaGetFuncBySymbol` 返回的函数启动内核，三个输出值均符合预期。这些测试要求 NVK 支持模块全局变量接口。

<a id="cuda-graph-memcpy-nodes"></a>
### CUDA Graph 内存拷贝节点

CUDA 12.9 Driver 和 Runtime 接口可以创建、查询及修改线性和带跨距的
内存拷贝节点。Runtime 同时提供一维便捷接口，支持 `cudaMemcpyDefault`
按地址判断拷贝方向。每次显式三维拷贝或捕获到的线性、二维和三维异步
拷贝对应一个节点，保留偏移、范围、跨距和切片布局。主机到主机拷贝节点
按图的顺序执行。图中的主机与 GPU 间传输使用映射到 GPU 的锁页缓冲区，
例如用 `cudaMallocHost` 分配的缓冲区。

更新可执行图中的单个拷贝节点时，拷贝必须是一维非空拷贝，源和目标
内存类型保持一致。源图与独立实例化的其他可执行图各自保留参数。
拓扑和内存类型一致时，整图更新也可更新带跨距的拷贝。构图时可绑定
图内分配的设备地址，实际访问遵循图中的分配和释放依赖。当前拷贝路径
覆盖同一 CUDA 上下文中的线性主机与设备存储。

使用 NVIDIA CUDA 12.9 官方头文件构建的测试，在 RTX 3080 上验证了
四种拷贝方向、偏移与填充、跨流事件顺序、克隆查询、快照更新及图内分配
的生命周期。二维和三维捕获测试验证每次调用对应一个节点，最后一个切片
越界时没有留下部分拷贝节点，修改参数后可重放。二维测试从每线程默认流
开始捕获，并与非阻塞流汇合。
[Driver API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__GRAPH.html) · [真机测试](../tests/cuda_graph_memcpy_nodes.c)

<a id="cuda-graph-memory-nodes"></a>
### CUDA Graph内存节点

流捕获记录分配，从 `cudaMallocAsync`、 `cudaMallocFromPoolAsync` 和 `cudaFreeAsync` 中解脱出来。 应用程序也可以通过 CUDA 11.4 Driver 和 Runtime APIs 建立和检查分配和自由节点。 图形分配有一个稳定的设备地址。 SDK 在创建节点时保留其 NVK 支持，并在图形执行命令中更改地址 CUDA 的活性。执行程序可以在源图销毁后保留支持。 启动结束时的实时配置可以在图形之外读取或释放。 第二次启动需要完成逻辑自由或`AutoFreeOnLaunch`标记。 图表测量队列并在上次提交后收回不活动、 未作参考的缓冲。 保留为图形稳定地址的备份。各个拨款的推迟实物制图和实物缓冲别名仍未开放。

RTX 3080 测试验证了 16,384 GPU 字节，并配有跨流抓取的图形和清晰的图形，以释放另一个图形的分配。 它检查了节点参数的所有权、 丢弃源图后的有效性、 重放或不自动自由的功能、 验证缺少的主机绑定、 中止清理和上次空闲后保留零字节。 [CUDA图API](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-driver-api/group__CUDA__GRAPH.html) ° [硬件测试](../tests/graph_memory.c)

<a id="pytorch-c10-on-intel-macos"></a>
### PyTorch C10 英特尔 macOS

PyTorch 2.8.0 ' s CMake CUDA 发现预计为 nvcc 和 CUDA 工具包布局。 C10 验证项目导入 SDK ' s Runtime 库，并使用 PyTorch ' C10 目标建造 Mach-Olibc10 和 libc10_cuda。Darwin部分接受单一优先设备范围，不包括 Linux driver/NVML 集成和 CUDA IPC。两个上游的 C10 分配后端与正式 CUDA 头文件一起建造。

在 RTX 3080, 上，本地缓冲分配器使用图解专用池并两次重放矢量内核。 `cudaMallocAsync` 后端使用 C10 的跨流事件依赖性，在最后回溯同步前释放分配，并将保留内存减为零。 每个模式都用保护字校验 258 GPU 结果。一个单独的非同步图形测试捕捉到两个C10分配和一个免费，在两个自动自由重播中使用了剩余输出，并验证了 258 的GPU 保护结果。C10 释放输出后，预留的字节恢复为零。Darwin建筑用`expandable_segments:True`, 使用设备- 本地 VMM 来练习其正常的 C10 扩展定位器，并检查两幅生长的物理绘图，命令 GPU 工作，以及缓存回收。 [PyTorch C10 验证](PYTORCH-C10.md) ° [NVIDIA 流优先事项](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html)

<a id="pytorch-cuda-toolchain-on-intel-macos"></a>
### PyTorch CUDA Intel macOS的工具链

本地DarwinName CUDA 规则使用 Clang 主机 ABI 兼容模式 PyTorch CUDA 对象和用于可执行文件、 dilibs 和捆绑的Darwin链接。The ABI 探针匹配五号 `TensorBase::const_data_ptr` 相对于苹果Clang C++ 对象的引用。 补丁 PyTorch 发现探测器装载 CUDA Runtime 和 cuDNN 并核实a 513-element GPU 矢量结果。

PyTorch 2.8 ' s `BatchNorm2d`训练选择cuDNN为毗连区和频道Last FP32 和 FP16 张量，并带有 FP32 参数和统计数据。 PyTorch 可选的补丁为 rank-4 BF16 训练添加了FP32 Affine Excors 相同的cuDNN 路径。为邻近等级、推理和省略了 apindue 参数的固定检查发送。每一次 RTX 3080 测试都比较 420 输出、 420 输入梯度、 缩放和偏差梯度，并用 FP64 CPU 的引用来更新运行中的统计数据。 前向和后向保留测试的布局和数据类型。 没有可选的补丁，PyTorch 保留 BF16 BatchNorm2d 的原版 CUDA 路径。[框架测试](../tests/pytorch-toolchain/pytorch_batchnorm_training.py) ° [补丁说明](PYTORCH-TOOLCHAIN.md#bf16-batchnorm-training-through-cudnn) PyTorch 2.8 CUDA 对象与x86-64 Mach-O `libtorch_cuda` dilib 和 Xcode 的经典链接(`-Wl,-ld_classic`)和 Mach-O 的经典基准(`-Wl,-no_fixup_chains`)连接。 本地的 Python 3.12 扩展程序启动了 RTX 3080, 并匹配 513 矢量结果。它核查了跨流事件和CUDA图重放，包括修改输入，以及所有四种卡路里类型，包括`gesvd`、`gesvdj`和`gesvda`。PyTorch ' s FP32 cuDNN后端变迁与504前方结果相对应，而CPU参考文献与之相对应。发动机提取保留了在原始图形控件释放后其引擎配置已经拥有的操作图。原生 PyTorch 元素自动地与设备工人的17 CUDA 梯度匹配。 FP32 cuDNN 演化训练与 504 输出、 378 输入梯度和 108 重量梯度匹配。 两名Python cuDNN 工人与 1,008 变化结果匹配，两名 cuSOLVER 工人与 6 个实数和复数的单数值匹配。 2个 PyTorch 主机线运行 FP32 矩阵产品，并通过经典的 cuBLAS 运行两种梯度。LU 解析测试将FP32、FP64、complex64和complex128.中的单个矩阵和批次的溶液、状态和两个梯度与CPU进行比较。 PyTorch cuDNN 前端端安装了密集的注意，配有分批的垫模、过量的缩放、FP32的削减和逐点操作。 导致注意使用行和列坐标、 包装整数比较前端和二进制选择来应用掩码。FP16和BF16的推理和训练匹配了CPU FP32中的因果和非因果关注参考，包括dQ/dK/dV.的Dropout训练也匹配了急切执行中的FP32和梯度引用以及CUDA图重播。 引用推理每个都使身份值矩阵的遮罩不被注意，然后检查该掩码的梯度。重播复制面罩和输出，同时推进 CUDA 生成器，两者都会发生变化。 非因果 cuDNN 测试还涵盖批次和头部播放的添加面罩、每批次和头部的不同偏差以及布林面罩。 FP16 和 BF16 前方、 dQ、 dK 和 dV 匹配 CPU 引用。 cuDNN 注意图解为完全遮盖的查询行返回零输出和 dQ。一组含有所有隐藏查询的批次还返回 0 dK 和 dV。 测试覆盖 FP16 和 BF16 , 并结合了完全遮蔽的行与急于退缩和 CUDA 图重放。 独立点减法和分数保留了 IEEE 行为。 PyTorch 的数学后端也匹配了 CPU 两种格式的引用。 [构建和测试](PYTORCH-TOOLCHAIN.md)

#### PyTorch 原生 FP8 矩阵乘法与注意力

PyTorch 2.8 在 RTX 3080 上报告计算能力 8.6。18 组无 bias 的 `torch._scaled_mm`
比对均通过，覆盖 E4M3FN×E4M3FN、E4M3FN×E5M2 和 E5M2×E4M3FN、三种输出类型及
两组缩放值。非默认流上的两次 CUDA Graph 重放都读到了更新后的缩放值。重链接的
PyTorch 2.8 候选库还通过了 12 组 FP8 bias 比对，覆盖上述三种 A/B 格式组合与匹配的
FP16 或 BF16 输出和 bias 类型，并使用非恒定列向量。另有两次非默认流图重放读取了
更新后的 bias。测试验证框架拒绝带 bias 的 FP32 输出、输出/bias 类型不匹配、FP32
bias 和长度不足的 bias。PyTorch 仍拒绝 E5M2×E5M2；cuBLASLt C API 仅支持该组合的
默认 epilogue。

常规调用 `torch.nn.functional.scaled_dot_product_attention` 时，
分析器记录了 ATen 数学后端。32 个查询头、8 个 KV 头、1 个查询 token、
1024 个历史 token、头宽 128 的解码用例通过了 FP32、FP16、BF16、E4M3FN 和
E5M2 测试。两种 FP8 的输出均与独立 CPU 参考逐字节一致。

三种合成推理块均串联了 Q/K/V 投影、默认因果分组注意力、输出投影和残差相加。
各 FP32 投影与参考值完全一致，最终残差的最大绝对误差为 7.45 × 10⁻⁹。
显式 cuDNN FP8 Backend 客户端另行验证其缩放接口。[构建与复测](PYTORCH-TOOLCHAIN.zh-CN.md)

<a id="pytorch-aten-hardshrink"></a>
### PyTorch ATen 硬片

PyTorch 2.8.0 公开的 C++ `at::hardshrink_out` 跑着 RTX 3080 通过生成 CUDA 上游调度员 ATen 执行情况以及其 TensorIterator CUDA 内核。 测试使用预分配 CUDA 推进器和已核实 1,025 毗连和 129 跃进 FP32 外加保护值。 `at::hardshrink_backward_out` 调度员通过了相同的形状，包括阈值和非无限的大小写。 带线直接操作预分配输出变量。 [构建和 GPU 测试](PYTORCH-ATEN.md)

<a id="pytorch-aten-jiterator"></a>
### PyTorch ATen 弹簧器

Darwin LazyNVRTC 补丁加载 SDK Driver 和 NVRTC 变性者。 A PyTorch 2.8 C++ 上游带线电话 `CompileAndLaunchKernel` 使用 TensorIterator 和 C10 分配。 RTX 3080 输出匹配独立 CPU 相连、投影广播和双输出的值 FP32 3个缓存程序 `sm_86` cubin 没有重写它们。 这验证了 ATen 客户端路径及其缓存。 PyTorch CUDA 建筑和皮顿的装订仍然开放。 [构建和 GPU 测试](PYTORCH-ATEN.md)

<a id="runtime-launch-and-function-attribute-boundary"></a>
### Runtime 启动和函数归属边界

`cudaLaunchKernelExC` 接受一个已注册的内核和没有属性或 `cudaLaunchAttributeIgnore` 的标准流配置。 已知的 CUDA 启动属性不被支持；未知的 IDs 和无效的配置被拒绝。 `cuFuncGetAttribute` 仅报告由 Cubin 元数据和设备限制建立的值。 `cudaFuncGetAttributes` 合并了这些查询，如果无法建立所需的字段，可能会失败。对于缓存模式，Driver 检查已记录的 ptxas 命令行。 没有该记录，Driver 查询返回 `CUDA_ERROR_NOT_SUPPORTED` 并保存其输出。 Runtime 报告在该情况下SDK 默认为 0 默认为 `cacheModeCA`。 在测试的 GA102 中，默认的每个功能共享- 移动允许值是 49,152 字节减去静态共享- 模量要求。

<a id="features-outside-this-scope"></a>
## 此范围以外的特征

开放兼容区域包括原型macOS `nvcc`、其余的NVRTC、其他的CUDA图表节点类型和图管理 APIs、另外的CUDA Driver和Runtime APIs,以及更广泛的cuBLAS和cuDNN的覆盖范围。 此外，cuSPARSE SpMM格式和算法、SpGEMM内存估计和再利用、更广泛的三角求解器覆盖面以及额外的cuSOLVER和PyTorch CUDA操作也仍然开放。以下框架证据确定了经过测试的后端、操作和模型配置。

`VK_NVX_binary_import`登记为Vulkan,但Hhronos没有批准**。NVIDIA的CUBIN保证与NVIDIA生产的二进制相匹配。将结果作为测试过的NVK库、CUBIN、建筑和工作量的具体处理。[Vulkan 扩展引用](https://docs.vulkan.org/refpages/latest/refpages/source/VK_NVX_binary_import.html) - [CUDA 二进制兼容性](https://docs.nvidia.com/cuda/cuda-programming-guide/01-introduction/cuda-platform.html#binary-compatibility)

<a id="evidence-and-how-to-verify"></a>
## 证据和如何核实

RTX 3080 的系统 NVK（`d442aac9328f2938`）导入了 SDK 全部 101 个 `sm_86` 镜像。`cuModuleEnumerateFunctions` 解析出 415 个入口，并核验了函数名称、所属模块和二进制架构。与 `5ebc3eaff988` 的 ELF 内核元数据逐项比对，原有 413 个入口的参数序号、偏移和大小保持一致。另外两个入口分别使用 64 字节的 STRSM 设备标量参数块和 136 字节的多维张量变换参数块。运行 `make -C cuda test-module-catalog` 可复测模块导入，运行 `make -C cuda test` 可验证数值结果。

通用地址探针分别使用预编译镜像和运行时编译的 PTX，两条路径均通过 256 项数值及保护区检查。`nvJitLinkAddData` 与 `nvJitLinkAddFile` 分别提供涉及共享和局部地址的输入，跨模块内核的 257 个结果均与参考值相符。[Qwen3-0.6B 测试](QWEN3-HF-PRETRAINED-ACCEPTANCE.md)用相同的编译路径验证了原生 PyTorch 构建。

编译 `sm_86` PTX 时，nvJitLink 12.9.86 生成通过 `.nv.constant4` 地址表调用的机器码。SDK 分别识别函数专属常量区和链接器地址表，逐项核验 64 位指针槽的重定位记录，并结合 `.nv.callgraph` 确认直接调用的叶函数，再报告调用栈占用。跨模块测试的 67 个结果和两端保护值均正确。位置无关镜像的函数专属常量区为 380 字节，局部内存为 0 字节。原始类型 58 重定位探针在 NVK `54fb8911dd66510b` 上通过。

在系统 NVK 上，原始物理架构 `sm_86`、虚拟架构 `sm_52` 的向量 cubin 通过长度 1、64、65 和 4,099 的检查。NVIDIA NVVM 默认目标测试的 259 个结果和两端保护值均正确。Numba 0.59.1 分别使用 LLVM 与 NVIDIA libNVVM，两条路径均通过 259 项混合运算、259 项覆盖至 ±DBL_MAX 的 FP64 `sin` 计算（最大绝对误差 1.11e−16），以及 26 项逐位一致的 `nextafter` 比对。测试使用显式流和完成事件。NVRTC 与 nvJitLink 客户端还验证了直接生成 cubin、PTX、两个 LTO 编译单元及链接后的 PTX 再编译。[CUDA 函数资源属性](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__EXEC.html)

单独的 Numba 0.59.1 模块测试使用真实的设备阵列、预编集模块、清晰流和RTX 3080. 上的补全事件，所有 257 添加内容都与主机引用匹配，所有四个保护字都完好无损。 Driver 读取已装入的 cubin 的函数属性。在运输的矢量内核上，它报告12登记册每条线、380常数字节、零静态共享和本地字节以及最大区块大小的1,024线。对于NVIDIA - 编译正弦条目，SDK报告的44登记册每线、500常数字节、零静态共享字节、40-byte 单轨迹足迹和1,024. NVIDIA nvJitLink的最大块尺寸，独立报告了44登记册、40-byte累积堆栈和468+32常数字节。上溢 Numba 的 1,000-element 本地数测试返回 4,000 和 8,000 本地字节，用于 int32 和 float64. 与 NVIDIA 本地驱动器的精确属性对等。 尚未在这个 cuban 上测量。 从支持的元数据无法确定的资源查询返回错误。

原llama.cpp b12921 CUDA后端初始化器和公开的`ggml_backend_graph_compute`在RTX 3080. SCALE SCALE 和 SCALE SOFT_MAX 上运行了三个两个节点图，分别产生51 FP32结果，最大绝对误差为0和2.98e−8. Fused RMS_NORM MUL 生成16,384 FP32结果，横跨4096四行，具有每列重和Epsilon 1e−6.,其最大绝对误差是1.19e−7. 全部152源单位，这些单位在选定的上游CUDA配置中已编集并链接到一个原x86_64插件。这三张图以强烈的符号分辨率通过，原`llama-bench --list-devices`将RTX 3080列为`CUDA0`。

原件 Q8_1 激活内核 `quantize.cu` 链接成一个单独的 sm_86 镜像，启用 Q4_K 与上游后端的单 token 矩阵向量乘。 256 × 384 和 512 × 384 匹配的案件 CPU 量化和双精度参考点积 3.73e−9 和 8.85e−9 平衡 Q8_1 启动 `GGML_CUDA_PDL=0` 。在相同的形状上， Q8_1 缩放和测试非零组总和给出的最大绝对误差 2.52e−8 和 3.31e−8. 两次测试都使用了 9,437,184 从 Qwen3-8B Q4_K_M GGUF 电压 `blk.0.attn_q.weight` ( 4096 × 4096 最大绝对误差 4096 产出为 1.27e−7 零和组别； 1.55e−7 与全部 128 组数合计非零。

b12921 CUDA 插件和库存 `llama-completion` 运行 Qwen3-8B Q4_K_M 与私有的渲染器， `NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000` ,并 `GGML_CUDA_PDL=0` 。地址保留妨碍可读性 GGUF 主机映射被误认为重叠 Vulkan 缓冲设备地址。 `-ngl 12` , llama.cpp 指定输出层和 11 下使用日刊 36 变压器块到 CUDA0 拨款 1719.57 米布公司 GPU 模型权重，并复制 CPU 6个贪婪的象征 ` Paris. The capital of Germany` 这些检查使用了快速 `The capital of France is` ,上下文 256, 批次和微批次 1, 和四个 CPU 线程

36Transformer 层和CUDA0(`-ngl 37`)的输出层都与CPU 对照相同，GPU持有4455.34 MiB的模型权重和36.00 MiB的KV缓存。CPU保留了333.84 MiB的映射式重量，包括输入嵌入。 Flash Attention被禁用。ggml 主机缓冲类型从选中的物理设备中获得其每个位置的限制。 在这个 RTX 3080 上的限制是 2 GiB, 允许上游规划师在 Shor 边界分割 4,671,766,528-byte 重量缓冲。 与上游来源相比，调整后的翻译单位生成了 byte- unific PTX 和 sm_86 cubin。CPU和CUDA的后端在另一场12-token贪婪的比赛中回答“object:______?” 并接着提出同样的后续问题。

教师强制比较在每个职位上都使用相同的前缀，并对所有职位进行比较。 151,936 登录反对 CPU 后端。 只有输出层在 CUDA0 ( `-ngl 1` )或加一个变压器块( `-ngl 2` 在六号阵地 CPU 选中 ` Germany` ( 21.3372 ) 提前 ` France` ( 21.3164 )所选的单层运行 ` France` 双层运行 ` Italy` 。该位置的词汇表上的绝对平均值差异是 0.1604 和 0.1599 ;所有登录都是有限的。输出重量是 Q6_K 形状 4096 × 151936. 在全部卸载时，所有六个顶级标牌都匹配，每个登录都是有限的。 911,616 得分对，平均绝对差是 0.1473 最大绝对差数是 1.1162. 第六个问题 GPU 德国排名( 21.5137 ) 仅意大利上空( 21.5068 需要分别评价模型的准确性和吞吐量。 [图形和严格链接构建指令](../tests/ggml-graph/README.md)

CUDA Graph启用了一个单独的 b12921 后端结构，运行了与 37/37 层相同的 Qwen3-8B Q4_K_M 模型。 英国和中国的 20-token 贪婪运行与其 CUDA Graph禁用控制字节相匹配。 Runtime API 跟踪测量了三个成功捕获、 三次即时和 69 图形启动，以及三次捕获、 三次即时和 81 中文启动。控制使追踪抓取和重放 APIs 的调用为零。 中国测试也与启用的上方图形优化开关匹配。 这些操作运行了用过的上下文 256, 批次和微批1, 4 CPU 串线，相同的私人制导器、 PDL 禁用和闪光注意功能被禁用。 它们覆盖稳定形状解码。 [复制和追踪来源](../tests/ggml-graph/README.md#verifying-cuda-graph-replay)

记录 RTX 3080 通过运行 Driver API 矢量加长 1, 64, 65, 和 4099 这些长度也随着一个 ELF 从内存中装入的 cubin, 未压缩 NVIDIA 从记忆中装入 cubin fatbin桶，以及 Clang 生成 PTX 从内存装入。 导入 GEMM 测试镜像通过所有四个转换组合；全部 399 元素匹配 CPU 确切的参考，包括初始产出贡献。 Runtime 向量加法通过了相同的四长。 Runtime 加起来 cuBLAS SGEMM 通过 9 N/T/C 换配配对换配点换垫零 K/zero-beta 和最后检查。 `cublasGemmEx` 通过 FP32 , FP16 ,并 BF16 input/output 将支持的转接案件组合在一起，四舍五入产出和保护值。 CUDA - 标头测试；地址 overflow/final-range 校验和校对输出批次在写前被拒绝。 cuDNN 9 前端子集传递三个数字引用案例 negative/error 检查。 使用后向数据和后向过滤 `ALGO_1` 每个经过两个 CPU - 参考显示最大绝对错误的形状 0, 也与公务人员 cuDNN 9.28.1 头文件；例数包括 batch/grouping ,过滤器翻转，乙- 零，带有 NAN 初始输出、 步进、 挂接和放大。 直接启动 FP32 1x1 训练检查是否适合y= 3x 从初始重量为零，学习率为 0.05. GPU 执行变速和重量更新。主机计算损失和输出梯度。 45 页：1 0.0439453125 步进 5, 然后， 2.84217e-13 步进 24. 一步步来 25 体重是准确的 3 四个预测都与目标完全吻合 65-element 检查。

RTX 3080 上的 `cudnnSoftmaxForward` 与 `cudnnSoftmaxBackward` 通过 48 组 FP32 数值对照，覆盖 5 至 8 维、`CHANNEL` 和 `INSTANCE` 两种模式，以及 `FAST`、`ACCURATE` 和 `LOG` 三种算法。相对双精度参考值的最大绝对误差向上取整为 4.77e−7。输入采用通道在前的布局，输出采用通道在后的布局，5 维用例还在行和深度切片间留出填充。6 维 FP16 和 BF16 在两种模式下均通过原位计算。销毁原图和张量描述符后，每组捕获的前向和反向内核均用新输入重放两次，核验了跨流事件、写回值和边界保护。4 维用例还覆盖独立步幅、alpha/beta 累加、beta 为零时的 NaN 目标缓冲区、舍入到最接近偶数以及流重新绑定。[Softmax 测试程序](../tests/cudnn_softmax.c)

后端 C 操作绘图测试已根据官方文件编译 cuDNN 9.28.1.4 标题和运行 RTX 3080. 它提供变幻，偏向 ADD ,并 ReLU 不适用扶养令的描述并经过核实 90 输出值相对于 a CPU 通过 Huristic A 和明确引擎索引引用 0. 独立的后向数据( 32 和后向过滤器( 54 图表也匹配 CPU 引用。 Matmul 检查覆盖的级别 2 独立( 4 输出；排行 3 分批广播 transposed/pitched 输入和投影输出( 8 ; 级别 3 间断输出批次 (% 1) 12 ; 和级别 4 以偏差和 ReLU ( 24 输出， 11 负测试拒绝形状和计算类型不匹配，非零铺设，尺寸过小， A/C 在撰写前，正在别名、 溢出、 离线指针和对调输出批次。 测试还覆盖虚拟中间体、 工作区、 被打乱的外部 UIDs , 保护值，无效 UIDs ,并且没有部分写到验证失败。 NVIDIA cuDNN 前端 v1.33.0 客户运行 convolution+bias+ ReLU ( 24 和分批的 matmul+bias+ ReLU ( 18 输出， 9 平板输出与其独立输出匹配 CPU 引用，最大绝对错误 0 使用 512 工作区字节。 cuBLAS `GemmEx` 混合储存和 cuDNN 数学 FP32 使用共享的 macuda 计算 GEMM 库宾；他们的 CPU - 推荐调查是独立的，不是直接的交叉 API 比较。

粘糊糊的不同步 Driver API 测试通过 HtoD、 DtoD、 DtoH、 字节间距、 事件顺序 4,194,304 值，以及使用 RTX 3080. 对照官方文件汇编的测试 NVIDIA CUDA 12.9 头文件也经过 Runtime 固定传输和存储 65,539 字节。 Runtime 回归套件通过钉住和可打印的传输、流序排序、范围与重叠错误，并用队列工作释放被钉住的内存。 push/pop , GetDevice ,设备 UUID , duplicate/destroy 处理，上下文 ID 检查通过。 `cudaMemGetInfo` 返回现场 free/total 内存 RTX 3080 Vulkan 大量预算可见 DtoH 在返回前完成 cuFFT 通过硬件套件 FP32 C2C, R2C, 和 C2R 单行长、分行数、就地和就地布局，以及防守 CPU 参考文献。 511-point 直接 DFT 通过了与短变相同的耐受度。 65,536-point 转动脉冲，未经正常化的最大绝对组件错误是 0.001185 (预期峰值 65,536 重新创建 CUDA 上下文产生新的上下文ID, 无效 FFT 该套房还建造和通过与官方 CUDA 12.9 Runtime 和 cuFFT 11.4.1.4 头

一样 GPU 中，两个直流传递到一个保护的矢量依赖性和一个 cuBLAS - 来... cuDNN 依赖性。 压力运行队列 48 过自有内核 1,048,576 元素并返回 `CUDA_ERROR_NOT_READY` 全部 48 即时完成查询。 同步后，每个输出等于 CPU 参考文献。 Runtime 和 Driver stream/event 编译时也通过探测器 NVIDIA CUDA 12.9 头文件。 这些检查测量了不同步的提交，并排列一个队列。 [API流流](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html) · [事件API](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__EVENT.html)

```sh
make -C cuda
make -C cuda probe
make -C cuda test
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

测试目标需要安装 NVK ICD ,一个支持的 NVIDIA GPU ,并登入 `sm_86` 可选核心重建道路，其来源记录在 [`kernels/`](../kernels/README.md) 6. 更广泛的支持性债权应列出 API /工具箱目标，包括每个索赔的硬件测试 API ,数据类型、启动表格和库程序。 PyTorch CUDA 只有在 CUDA - 有根据的构建报告 `torch.cuda.is_available()` 和通过 GPU 操作员检查，没有后退。 [CUDA 组件矩阵](https://docs.nvidia.com/cuda/archive/13.1.2/cuda-toolkit-release-notes/index.html#cuda-toolkit-major-components) · [PyTorch 安装矩阵](https://pytorch.org/get-started/locally/)
