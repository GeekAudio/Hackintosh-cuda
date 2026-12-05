<p align="center">
  <img src="cuda/inference/assets/hackintosh-cuda-mark.png" width="112" alt="Hackintosh-cuda logo">
</p>

<h1 align="center">Hackintosh-cuda</h1>

<p align="center">
  <a href="#install-and-run">Install</a> · <a href="#gpu-support">GPU support</a> · <a href="#training-and-fine-tuning">Training</a> · <a href="#简体中文">简体中文</a>
</p>

Hackintosh-cuda runs local large language models on NVIDIA GPUs under Intel
x86-64 macOS. The inference release includes llama.cpp, the CUDA compatibility
libraries it uses, and the NVK renderer. Development is focused on local GGUF
inference, GPU compatibility, and performance.

## GPU support

| GPU | PCI ID | CUDA target | Inference support |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | Supported in the release. On x86-64 macOS 26.7.4, llama.cpp b12921 ran Qwen3-8B Q4_K_M with all 37 layers on the GPU. [NullMoth v3.2 NVK comparison](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer) |
| GeForce RTX 4060 Ti 8 GB | `10de:2803` | `sm_89` | Supported with bundled NVK. Community testing passed 97 diagnostics and Qwen3-8B Q4_K_M at `-ub 1/2/8/64`. All 37 layers ran on the GPU. [Hardware results](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) · [Address-space validation](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Blackwell preview with the CUDA renderer patch for NullMoth v3.2. The community reported vector, matrix and model inference passes on earlier builds. [Compatibility details](cuda/INFERENCE-COMPATIBILITY.md) |
| GeForce RTX 5060 8 GB | `10de:2d05`, `10de:2f06` | `sm_120` | Blackwell preview. Native vector tests passed on `2f06`. NullMoth reported Qwen3-8B inference on `2d05` with a patched build. [Evidence](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

The verified application is llama.cpp. Other GGUF models, quantizations, and
context sizes require testing on the intended configuration. Ollama requires
separate CUDA backend validation. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md).

## Install and run

With the [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
working, download the [combined inference package](https://github.com/GeekAudio/Hackintosh-cuda/releases).
Verify the ZIP's SHA-256, extract it, and run `bash ./install.sh`. The installer
selects the CUDA profile for the detected GPU. Bring your own GGUF model. The
[installation guide](cuda/inference/README.md) includes the full commands,
device check and rollback. The package also provides a shared DSpark and
n-gram launcher for the packaged GPU profiles, plus a checksummed model downloader.
[Fast inference and model downloads](cuda/inference/README.md#fast-inference-and-model-downloads)

## Training and fine-tuning

**Can I train or fine-tune a model with Hackintosh-cuda?** The release ZIP
supports local GGUF inference with llama.cpp only. Full-model training, LoRA,
and QLoRA are experimental. On RTX 3080, the experimental SDK has verified
selected PyTorch and cuDNN operators. End-to-end model training and fine-tuning
still need validation. The
[training guide](cuda/experiments/TRAINING.md) explains how to reproduce an
operator test and how to deploy a model trained on a supported CUDA system.

- [GPU porting guide](cuda/GPU-PORTING.md) and [hardware evidence collection](cuda/GPU-EVIDENCE.md)
- [Report a GPU port, inference failure, or performance result](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK source and build guide](cuda/README.md), [API test coverage](cuda/COMPATIBILITY.md), [license](LICENSE), and [third-party notices](NOTICE)

## 简体中文

Hackintosh-cuda 用于在 Intel x86-64 macOS 上通过 NVIDIA 显卡部署本地大模型。
推理发布包包含 llama.cpp、它调用的 CUDA 兼容库和 NVK 渲染器。开发仅推进本地
GGUF 模型推理、显卡兼容和推理性能。

### 显卡支持

| 显卡 | PCI ID | CUDA 目标 | 推理支持 |
| --- | --- | --- | --- |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | 正式支持。x86-64 macOS 26.7.4 上，llama.cpp b12921 运行 Qwen3-8B Q4_K_M，37 层全部卸载到 GPU。[NullMoth v3.2 原版 NVK 对照](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库) |
| GeForce RTX 4060 Ti 8 GB | `10de:2803` | `sm_89` | 使用随包 NVK。社区真机通过 97 项检查，Qwen3-8B Q4_K_M 在 `-ub 1/2/8/64` 下均完成推理，37 层全部卸载到 GPU。[真机结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) · [地址空间实测](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Blackwell 预览，随包提供带 CUDA 补丁的 NullMoth v3.2 NVK。社区报告早期构建通过向量、矩阵和模型推理测试。[兼容详情](cuda/INFERENCE-COMPATIBILITY.md#简体中文) |
| GeForce RTX 5060 8 GB | `10de:2d05`、`10de:2f06` | `sm_120` | Blackwell 预览支持。`2f06` 已通过原生向量测试。NullMoth 报告补丁构建在 `2d05` 上完成 Qwen3-8B 推理。[测试记录](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

已验证的应用为 llama.cpp。其他 GGUF 模型、量化格式和上下文长度需按配置验证，
Ollama 需要单独验证 CUDA 后端。详见[兼容性说明](cuda/INFERENCE-COMPATIBILITY.md)。

### 安装与运行

确认已有工作的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，
并按[显卡支持表](#显卡支持)核对显卡。下载[统一推理安装包](https://github.com/GeekAudio/Hackintosh-cuda/releases)，
核对发布说明中的 SHA-256，解压后运行 `bash ./install.sh`。安装器会自动选择显卡对应的 CUDA 配置。准备自己的
GGUF 模型。[安装指南](cuda/inference/README.md)提供完整命令、显卡检查和回滚方法。
各配置使用同一套 DSpark 和 n-gram 快速推理入口，随包提供带校验的模型下载工具。
[快速推理与模型下载](cuda/inference/README.md#快速推理与模型下载)

### 训练与微调

**Hackintosh-cuda 能训练或微调模型吗？** 发布的 ZIP 仅支持通过 llama.cpp
运行本地 GGUF 模型。全量训练、LoRA 和 QLoRA 属于实验范围。实验 SDK 已在
RTX 3080 上验证部分 PyTorch 和 cuDNN 算子，整模型端到端训练及微调仍待验证。
[训练支持说明](cuda/experiments/TRAINING.md#简体中文)提供算子复测方法，以及
在受支持的 CUDA 环境训练后如何部署模型。

- [显卡移植指南](cuda/GPU-PORTING.md)与[适配资料提取](cuda/GPU-EVIDENCE.md)
- [提交显卡适配、推理故障或性能结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK 源码与构建指南](cuda/README.zh-CN.md)、[API 测试覆盖](cuda/COMPATIBILITY.zh-CN.md)、[项目许可](LICENSE)和[第三方声明](NOTICE)
