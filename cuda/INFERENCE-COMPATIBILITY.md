# Local inference compatibility

[简体中文](#简体中文)

A GPU enters the inference release once its PCI identity, NVK CUDA module
import, numerical GPU execution, and a complete model inference run have been
verified with the packaged runtime. Each row applies to the tested hardware,
OS, and driver combination.

| GPU | PCI ID | CUDA target | Status | Evidence |
| --- | --- | --- | --- | --- |
| GeForce RTX 2080 8 GB (TU104) | `10de:1e87` | `sm_75` | Community source build | Intel x86-64 macOS 26.7.3 (`25G342`). Qwen3-8B Q4_K_M ran with 37/37 layers on CUDA0 at `-c 512`, and English and Chinese prompts match the CUDA-Graph-disabled runs. Qwen3-0.6B Q8_0, Q4_K_M, F16 and BF16 generated with 29/29 layers on CUDA0. Q2_K needs `-ub 8`. [Build and test guide](GPU-PORTING.md#example-rtx-2080-sm_75-10de1e87) |
| GeForce RTX 3080 10 GB (GA102) | `10de:2206` | `sm_86` | Released | Intel x86-64 macOS 26.7.4 (`25G424`), NVK renderer revision `2b6055263594`, llama.cpp b12921, Qwen3-8B Q4_K_M, 37/37 layers on CUDA0. English and Chinese prompts match the CUDA-Graph-disabled runs. |
| GeForce RTX 4060 Ti 8 GB (AD106) | `10de:2803` | `sm_89` | Released with bundled NVK | The v3 community run passed both module imports and 97 diagnostics. Qwen3-8B Q4_K_M generated with all 37 layers on CUDA0 at `-ub 1/2/8/64` and `-b 64`. [Hardware report](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) |
| GeForce RTX 4060 Laptop 8 GB (AD107) | `10de:28a0` | `sm_89` | Community source build | The contributor passed vector checks and generated with Qwen3-8B Q4_K_M. [Build and test guide](GPU-PORTING.md#example-rtx-4060-laptop-sm_89-10de28a0) |
| GeForce RTX 5080 16 GB (GB203) | `10de:2c02` | `sm_120` | Preview | Community reports cover vector, GEMM and model inference on earlier builds. v0.2.5 bundles NullMoth v3.2 NVK with the author's CUDA patch. The v0.2.5 package awaits hardware verification on this GPU. |
| GeForce RTX 5060 8 GB | `10de:2d05`, `10de:2f06` | `sm_120` | Preview | The community passed native vector tests on `2f06`. NullMoth reported Qwen3-8B inference on `2d05` with his patched build. Both IDs select the same Blackwell profile in v0.2.5. The v0.2.5 package awaits hardware verification on this GPU. [Kernel evidence](GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

On the RTX 4060 Ti 8 GB, the Ada window initialization passed
`generic_local` and `generic_shared` independently (128 values each) and
together (256 values), including the output guards. The 16 GB variant
(`10de:2805`) awaits a hardware run.
[Hardware report](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) ·
[Renderer patch](renderer/nvk-ad106-generic-windows.patch)

Other boards require individual evidence. NVIDIA publishes [PCI IDs](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/README.md) and [compute capabilities](https://developer.nvidia.com/cuda/gpus).

| Application or workload | Support |
| --- | --- |
| llama.cpp b12921, Qwen3-8B Q4_K_M (GGUF) | Verified through the CUDA backend on the RTX 3080 10 GB and RTX 4060 Ti 8 GB. |
| llama.cpp b12921, DSpark and n-gram decoding | v0.2.6 provides the same launcher and settings for `sm_86`, `sm_89`, and `sm_120`. Pass a compatible draft GGUF to use DSpark. [Fast inference](inference/README.md#fast-inference-and-model-downloads) |
| Other GGUF models, quantizations and context sizes | Validate the exact configuration and available VRAM. |
| Ollama and other inference applications | Require a separately verified CUDA-enabled build and runtime integration. |

Training and fine-tuning are outside the project scope. Earlier work is
documented in the [experiment archive](experiments/README.md).

## NullMoth v3.2 renderer

On the RTX 3080 with Intel macOS 26.7.4, Hackintosh-cuda's llama.cpp b12921
backend also ran against the original NVK dylib extracted from the
[NullMoth v3.2 release](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2).
The renderer SHA-256 is
`90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2`.
The two renderers were loaded in separate processes on the same host with the
installed GeekAudio 3.0.5 driver stack. This verifies the upstream userspace
renderer with that host configuration.

- Driver API `vector_add` passed the numerical and guard checks for 1, 64,
  65, and 4099 elements with file and memory module loads.
- The v0.2.1 inference binaries put 37/37 Qwen3-8B Q4_K_M layers on CUDA0.
  The English and Chinese completions matched across both renderers and
  both CUDA Graph settings. Flash Attention was disabled by llama.cpp.
- The official dylib lacks the experimental module-global bridge used by
  the developer SDK. Its coverage here is the tested inference path.

The RTX 5060 v5 test overlay uses the same original v3.2 dylib. On the RTX
3080, a vector cubin with a synthetic 4,097-section table passed file and
memory loading and numerical checks after CUDA omitted its unreferenced
Mercury suffix from the NVK import view. Qwen3-8B passed with all 37 layers
on the GPU at `-ub 1`. The Ampere package's `-ub 8` warmup still fails at
module import. The RTX 5060 full-model run awaits that GPU.
[RTX 5060 test guide](inference/RTX5060-WARMUP-TEST.md)

Launch against the selected upstream dylib with the
[process-level renderer option](inference/README.md#use-the-original-nullmoth-nvk).

## 简体中文

显卡列入推理发布支持前，需使用打包后的运行环境依次验证 PCI 身份、NVK CUDA 模块导入、
GPU 数值执行和整模型推理。表中每项结论只适用于记录的硬件、系统与驱动组合。

| 显卡 | CUDA 目标 | 状态 |
| --- | --- | --- |
| RTX 2080 8 GB（`10de:1e87`） | `sm_75` | 社区源码构建。Intel macOS 26.7.3（`25G342`）上，Qwen3-8B Q4_K_M 使用 `-c 512` 时 37 层全部卸载到 CUDA0，中英文提示在 CUDA Graph 开关两种配置下输出一致。Qwen3-0.6B 的 Q8_0、Q4_K_M、F16 和 BF16 均完成生成，29 层全部卸载到 CUDA0。Q2_K 需使用 `-ub 8`。[构建与测试](GPU-PORTING.md#示例rtx-2080sm_7510de1e87) |
| RTX 3080 10 GB（`10de:2206`） | `sm_86` | 已发布。Intel macOS 26.7.4（`25G424`）、NVK 修订 `2b6055263594`，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 CUDA0。已测中英文提示在 CUDA Graph 开关两种配置下输出一致。 |
| RTX 4060 Ti 8 GB（`10de:2803`） | `sm_89` | 已发布，使用随包 NVK。v3 真机通过两项模块导入、97 项诊断。Qwen3-8B Q4_K_M 在 `-b 64` 和 `-ub 1/2/8/64` 下均完成生成，37 层全部卸载到 CUDA0。[真机报告](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) |
| GeForce RTX 4060 Laptop 8 GB AD107（`10de:28a0`） | `sm_89` | 社区源码构建完成向量检查和 Qwen3-8B Q4_K_M 生成。[构建与测试](GPU-PORTING.md#示例rtx-4060-laptopsm_8910de28a0) |
| RTX 5080 16 GB（`10de:2c02`） | `sm_120` | 预览。早期构建已有社区向量、GEMM 和模型推理记录。v0.2.5 随包提供带作者 CUDA 补丁的 NullMoth v3.2 NVK，整包待该显卡验证。 |
| RTX 5060 8 GB（`10de:2d05`、`10de:2f06`） | `sm_120` | 预览。`2f06` 已通过社区原生向量测试，NullMoth 报告其补丁构建在 `2d05` 上完成 Qwen3-8B 推理。两种 ID 在 v0.2.5 中选择同一 Blackwell 配置，整包待该显卡验证。[内核实测](GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

RTX 4060 Ti 8 GB 的 Ada 地址窗口修复已通过独立的 `generic_local` 和
`generic_shared`（各 128 个结果）与组合测试（256 个结果），输出边界均通过。
16 GB 版（`10de:2805`）待真机验证。
[真机报告](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) ·
[渲染器补丁](renderer/nvk-ad106-generic-windows.patch)

其他板卡需要各自的验证证据。查阅 NVIDIA 的
[PCI ID 列表](https://github.com/NVIDIA/open-gpu-kernel-modules/blob/main/README.md)和
[计算能力列表](https://developer.nvidia.com/cuda/gpus)。

| 应用或工作负载 | 支持范围 |
| --- | --- |
| llama.cpp b12921、Qwen3-8B Q4_K_M（GGUF） | 已在 RTX 3080 10 GB 和 RTX 4060 Ti 8 GB 上通过 CUDA 后端验证。 |
| llama.cpp b12921、DSpark 和 n-gram 投机解码 | v0.2.6 为 `sm_86`、`sm_89`、`sm_120` 提供同一套启动命令和参数。使用 DSpark 时需传入匹配的草稿 GGUF。[快速推理](inference/README.md#快速推理与模型下载) |
| 其他 GGUF 模型、量化及上下文长度 | 需按具体配置和可用显存验证。 |
| Ollama 及其他推理应用 | CUDA 构建和运行库集成需要单独验证。 |

项目仅推进本地模型推理，训练与微调的历史记录见
[实验归档](experiments/README.md)。

### NullMoth v3.2 原版渲染库

在 Intel macOS 26.7.4 和 RTX 3080 上，Hackintosh-cuda 的 llama.cpp b12921
后端也可使用从 [NullMoth v3.2 官方发布包](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2)
解压的原版 NVK。其 SHA-256 为
`90913f3c71aebe0648bdc6c69932bd4baf64a436edb528ac2c8f87fa568d0ff2`。
同一台机器使用已安装的 GeekAudio 3.0.5 驱动组合，两个独立进程分别加载原版和随包
NVK。本次结论适用于该环境下的上游用户态渲染库。

- Driver API 的 `vector_add` 分别从文件和内存加载模块，在 1、64、65 和 4099
  元素的配置下均通过数值与边界检查。
- v0.2.1 的推理二进制将 Qwen3-8B Q4_K_M 的 37/37 层卸载到 CUDA0。两套 NVK
  在 CUDA Graph 开、关两种设置下生成的中、英文输出一致。llama.cpp 禁用了
  Flash Attention。
- 官方 dylib 缺少开发 SDK 使用的实验性模块全局变量接口。此处的验证范围是上述推理路径。

RTX 5060 v5 测试包使用同一个 v3.2 原版 dylib。在 RTX 3080 上，CUDA 在送入
NVK 的副本中省略未被引用的 Mercury 尾部节后，添加合成尾节的向量 cubin
以 4,097 节的输入通过文件加载、内存加载和数值检查。Qwen3-8B 在 `-ub 1` 以 GPU 37/37 层完成
生成。Ampere 包的 `-ub 8` 仍在预热时导入模块失败。RTX 5060 整模型结果待该卡验证。
[RTX 5060 测试指南](inference/RTX5060-WARMUP-TEST.md#简体中文)

使用[进程级渲染库选项](inference/README.md#使用-nullmoth-原版-nvk)启动推理。
