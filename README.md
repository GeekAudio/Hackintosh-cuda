<p align="center">
  <img src="cuda/inference/assets/hackintosh-cuda-mark.png" width="112" alt="Hackintosh-cuda logo">
</p>

<h1 align="center">Hackintosh-cuda</h1>

<p align="center">
  <a href="https://github.com/GeekAudio/Hackintosh-cuda/releases/latest">Stable release</a> · <a href="https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.13">v0.2.13 preview</a> · <a href="#install-and-run">Install</a> · <a href="#gpu-support">GPU support</a> · <a href="#cuda-version-in-system-information">CUDA version display</a> · <a href="#training-and-fine-tuning">Training</a> · <a href="#简体中文">简体中文</a>
</p>

Hackintosh-cuda runs local large language models on NVIDIA GPUs under Intel
x86-64 macOS. The inference release includes llama.cpp, the CUDA compatibility
libraries it uses, and the NVK renderer. Development is focused on local GGUF
inference, GPU compatibility, and performance.

## GPU support

| GPU | PCI ID | CUDA target | Inference support |
| --- | --- | --- | --- |
| GeForce RTX 2080 8 GB (TU104) | `10de:1e87` | `sm_75` | Community source build. Vector, matrix and address-space checks passed, and Qwen3-8B Q4_K_M ran with all 37 layers on the GPU at a 512-token context. It needs a renderer with the [Turing patch](cuda/renderer/nvk-tu104-generic-windows.patch) and is not in the release ZIP. Other Turing boards are untested. [Build and test guide](cuda/GPU-PORTING.md#example-rtx-2080-sm_75-10de1e87) |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | Supported. The v0.2.13 Qwen3-8B Q4_K_L preview was tested on Intel macOS 26.7.6 with 37/37 layers and FP16 KV in VRAM. IQ4_XS retains its existing path. [NullMoth v3.2 NVK comparison](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer) |
| GeForce RTX 4060 Ti 8 GB | `10de:2803` | `sm_89` | Supported with bundled NVK. An earlier community build passed 97 diagnostics and ran all 37 Qwen3-8B Q4_K_M layers on the GPU at `-ub 1/2/8/64`. The updated v0.2.8 Ada libraries await a hardware rerun. [Hardware results](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) · [Address-space validation](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) |
| GeForce RTX 4060 Laptop 8 GB (AD107) | `10de:28a0` | `sm_89` | Inference preview in v0.2.8. A community build passed vector checks and Qwen3-8B inference. The packaged build awaits a hardware rerun. [Build and test guide](cuda/GPU-PORTING.md#example-rtx-4060-laptop-sm_89-10de28a0) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Blackwell preview with the CUDA renderer patch for NullMoth v3.2. The community reported vector, matrix and model inference passes on earlier builds. [Compatibility details](cuda/INFERENCE-COMPATIBILITY.md) |
| GeForce RTX 5060 8 GB | `10de:2d05`, `10de:2f06` | `sm_120` | Blackwell preview. Native vector tests passed on `2f06`. NullMoth reported Qwen3-8B inference on `2d05` with a patched build. [Evidence](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-kernel-results) |

The verified application is llama.cpp. Other GGUF models, quantizations, and
context sizes require testing on the intended configuration. Ollama requires
separate CUDA backend validation. See the [compatibility details](cuda/INFERENCE-COMPATIBILITY.md).

## Install and run

### Qwen3-8B on RTX 3080 · v0.2.13 prerelease

[Download the preview ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip) · [SHA-256](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip.sha256) · [Release notes](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.13)

On `sm_86`, use `--require-vram` with Qwen3-8B Q4_K_L to keep every weight
and the FP16 KV cache in VRAM. The new CUDA kernels run Q6_K down projection,
Q8_0 output projection and greedy token selection on the GPU. The ZIP retains
the v0.2.12 Ada and Blackwell profiles. Use their regular commands without
`--require-vram`. Hardware results below apply to the RTX 3080 only.

Install a working NVIDIA macOS driver first. Download both files to one
directory, then run the following commands. Set `MODEL_DIR` to the directory
containing your own `Qwen_Qwen3-8B-Q4_K_L.gguf`.

```sh
shasum -a 256 -c Hackintosh-cuda-v0.2.13.zip.sha256
unzip Hackintosh-cuda-v0.2.13.zip
cd Hackintosh-cuda-v0.2.13
bash ./install.sh
bash ./install.sh --check
MODEL_DIR="$HOME/Library/Caches/llama.cpp/models"
./qwen3-8b --require-vram --models "$MODEL_DIR" --quant Q4_K_L \
  --prompt 'Explain the phases of the Moon.' --new-tokens 192 --runs 20
```

**RTX 3080 10 GB results.** Two independent starts with the same 69-token
prompt and 192 generated tokens per request matched all 8,064 reference
token IDs. At a 2,048-token context with 37/37 layers on the GPU, the median
across 40 warm requests was **85.90 tokens/s**. The range was 76.08–94.18,
with 37/40 reaching 80. Timing includes prefill and excludes model load.
Free VRAM and desktop activity affect speed. Strict mode stops if it cannot
keep device buffers local. To return to a previously installed v0.2.12, run
`bash ./install.sh --rollback v0.2.12`. [Test settings and troubleshooting](cuda/inference/README.md#q4_k_l-decode-on-sm_86)

### Stable release · v0.2.11

With the [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver)
working, download [Hackintosh-cuda v0.2.11](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.11/Hackintosh-cuda-v0.2.11.zip).
Verify the ZIP against the SHA-256 in the [v0.2.11 release notes](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.11),
extract it, and run `bash ./install.sh`. The installer
selects the CUDA profile for the detected GPU. Bring your own GGUF model. The
[installation guide](cuda/inference/README.md) includes the full commands,
device check and rollback. The package also provides a shared DSpark and
n-gram launcher for the packaged GPU profiles, plus a checksummed model downloader.
[Fast inference and model downloads](cuda/inference/README.md#fast-inference-and-model-downloads)

## CUDA version in System Information

CUDASlotInfo 1.2.1 displays the NVK CUDA compatibility version below
**Metal Support** in **System Information → Graphics/Displays**. The original
PCI slot name is preserved. [Download CUDASlotInfo 1.2.1](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.8/CUDASlotInfo-1.2.1.zip)

**Supported setup.** Use Intel x86-64 macOS with OpenCore, the NVK CUDA SDK
installed at `~/Library/Application Support/GeekAudio/NVK-CUDA-SDK/`, and
a GeekAudio NVIDIA Metal plugin that reads `CUDASlotInfoReport`. The helper
reports one unambiguous CUDA-to-NVIDIA PCI match on segment 0, including on
systems with multiple GPUs. The OpenCore entry covers Darwin 25.5.0–25.99.99.

When upgrading, replace both the kext and the login helper with the files
from this ZIP.

1. Verify the ZIP against the SHA-256 on the [release page](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.8) and extract it.
2. Back up OpenCore's `config.plist` and any existing CUDASlotInfo files. Copy
   `OpenCore/CUDASlotInfo.kext` to `EFI/OC/Kexts/` and merge the entry from
   `OpenCore/Kernel-Add.plist` into `Kernel → Add`. Validate the full
   configuration with the matching OpenCore `ocvalidate`.
3. Copy `User/cuda-slot-sync` to
   `~/Library/Application Support/GeekAudio/CUDASlotInfo/`. From the extracted
   directory, run `bash User/make-agent.command` as the login user and copy the
   generated `User/org.geekaudio.CUDASlotInfo.plist` to `~/Library/LaunchAgents/`.
4. Reboot, log in, and refresh **System Information → Graphics/Displays**.
   See the [verification and rollback guide](https://github.com/GeekAudio/Hackintosh-cuda/blob/fd888b694223a60df775b04739f36f4a5263877f/cuda/CUDASlotInfo/README.md#verify-and-roll-back).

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
| GeForce RTX 2080 8 GB（TU104） | `10de:1e87` | `sm_75` | 社区源码构建。向量、矩阵和地址空间检查通过，Qwen3-8B Q4_K_M 在 512 token 上下文中运行，37 层全部在 GPU 上。需要带 [Turing 补丁](cuda/renderer/nvk-tu104-generic-windows.patch)的渲染器，发布 ZIP 尚未包含。其他 Turing 显卡未测试。[构建与测试](cuda/GPU-PORTING.md#示例rtx-2080sm_7510de1e87) |
| GeForce RTX 3080 10 GB | `10de:2206` | `sm_86` | 正式支持。v0.2.13 已在 Intel macOS 26.7.6 上验证 Qwen3-8B Q4_K_L，37/37 层与 FP16 KV 全部驻留显存。IQ4_XS 沿用已有路径。[NullMoth v3.2 原版 NVK 对照](cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库) |
| GeForce RTX 4060 Ti 8 GB | `10de:2803` | `sm_89` | 使用随包 NVK。社区早期构建通过 97 项真机检查，在 `-ub 1/2/8/64` 下完成 Qwen3-8B Q4_K_M 推理，37 层全部在 GPU 上。v0.2.8 更新后的 Ada 库待真机复测。[真机结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/1#issuecomment-7429598307) · [地址空间实测](https://github.com/GeekAudio/Hackintosh-cuda/issues/3#issuecomment-7430003506) |
| GeForce RTX 4060 Laptop 8 GB（AD107） | `10de:28a0` | `sm_89` | v0.2.8 推理预览。社区源码构建通过向量检查和 Qwen3-8B 推理，发布整包待真机复测。[构建与测试](cuda/GPU-PORTING.md#示例rtx-4060-laptopsm_8910de28a0) |
| GeForce RTX 5080 16 GB | `10de:2c02` | `sm_120` | Blackwell 预览，随包提供带 CUDA 补丁的 NullMoth v3.2 NVK。社区报告早期构建通过向量、矩阵和模型推理测试。[兼容详情](cuda/INFERENCE-COMPATIBILITY.md#简体中文) |
| GeForce RTX 5060 8 GB | `10de:2d05`、`10de:2f06` | `sm_120` | Blackwell 预览支持。`2f06` 已通过原生向量测试。NullMoth 报告补丁构建在 `2d05` 上完成 Qwen3-8B 推理。[测试记录](cuda/GPU-EVIDENCE.md#rtx-5060-blackwell-内核实测) |

已验证的应用为 llama.cpp。其他 GGUF 模型、量化格式和上下文长度需按配置验证，
Ollama 需要单独验证 CUDA 后端。详见[兼容性说明](cuda/INFERENCE-COMPATIBILITY.md)。

### 安装与运行

#### RTX 3080 上的 Qwen3-8B · v0.2.13 预发布

[下载预发布 ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip) · [SHA-256 校验文件](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip.sha256) · [发布说明](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.13)

在 `sm_86` 上运行 Qwen3-8B Q4_K_L 时，添加 `--require-vram` 可让全部权重和 FP16 KV
缓存驻留显存。新版 CUDA 内核在 GPU 上完成 Q6_K 下投影、Q8_0 输出投影和贪心采样。
ZIP 保留 v0.2.12 的 Ada 和 Blackwell 配置，这两种架构请使用常规命令，省略
`--require-vram`。以下实测结果仅适用于 RTX 3080。

请先安装可用的 NVIDIA macOS 驱动。将 ZIP 和校验文件放到同一目录，执行以下命令。
将 `MODEL_DIR` 设为你存放 `Qwen_Qwen3-8B-Q4_K_L.gguf` 的目录。

```sh
shasum -a 256 -c Hackintosh-cuda-v0.2.13.zip.sha256
unzip Hackintosh-cuda-v0.2.13.zip
cd Hackintosh-cuda-v0.2.13
bash ./install.sh
bash ./install.sh --check
MODEL_DIR="$HOME/Library/Caches/llama.cpp/models"
./qwen3-8b --require-vram --models "$MODEL_DIR" --quant Q4_K_L \
  --prompt '请解释月相变化的原因。' --new-tokens 192 --runs 20
```

**RTX 3080 10 GB 实测。** 两次独立启动均使用相同的 69 token 提示词，每次请求生成
192 个 token，全部 8,064 个输出 ID 与参考序列一致。上下文为 2048，37/37 层由 GPU
执行。40 次热请求的完整速度中位数为 **85.90 token/s**，范围为 76.08–94.18，
其中 37 次达到 80。计时包含预填充，模型加载单列。可用显存和桌面负载会影响速度，
严格模式下显存不足会停止运行。若已安装 v0.2.12，可用
`bash ./install.sh --rollback v0.2.12` 回滚。[测试参数与排查方法](cuda/inference/README.md#sm_86-上的-q4_k_l-解码)

#### 稳定版 · v0.2.11

确认已有工作的 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，
并按[显卡支持表](#显卡支持)核对显卡。下载 [Hackintosh-cuda v0.2.11](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.11/Hackintosh-cuda-v0.2.11.zip)，
对照[v0.2.11 发布说明](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.11)核对 SHA-256，解压后运行 `bash ./install.sh`。
安装器会自动选择显卡对应的 CUDA 配置。准备自己的
GGUF 模型。[安装指南](cuda/inference/README.md)提供完整命令、显卡检查和回滚方法。
各配置使用同一套 DSpark 和 n-gram 快速推理入口，随包提供带校验的模型下载工具。
[快速推理与模型下载](cuda/inference/README.md#快速推理与模型下载)

### 在系统信息中显示 CUDA 版本

CUDASlotInfo 1.2.1 在「**系统信息 → 图形卡/显示器**」的「**Metal 支持**」
下方显示 NVK CUDA 兼容接口版本，并保留原始 PCI 插槽名。
[下载 CUDASlotInfo 1.2.1](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.8/CUDASlotInfo-1.2.1.zip)

**支持范围。** 需要 Intel x86-64 macOS、OpenCore、安装在
`~/Library/Application Support/GeekAudio/NVK-CUDA-SDK/` 的 NVK CUDA SDK，
以及支持读取 `CUDASlotInfoReport` 的 GeekAudio NVIDIA Metal 插件。
同步程序按 PCI 地址匹配 PCI 域 0 上唯一对应的 NVIDIA CUDA 设备，多显卡机器也只显示匹配到的一张。
OpenCore 条目适用于 Darwin 25.5.0–25.99.99。

升级时请同时用 ZIP 中的文件替换 kext 和登录同步程序。

1. 按[发布页](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.8)上的 SHA-256 校验 ZIP 后解压。
2. 备份 OpenCore 的 `config.plist` 和已有的 CUDASlotInfo 文件。将
   `OpenCore/CUDASlotInfo.kext` 复制到 `EFI/OC/Kexts/`，把
   `OpenCore/Kernel-Add.plist` 中的条目合并到 `Kernel → Add`，用同版本的
   OpenCore `ocvalidate` 校验完整配置。
3. 将 `User/cuda-slot-sync` 复制到
   `~/Library/Application Support/GeekAudio/CUDASlotInfo/`。用登录账户在解压目录
   运行 `bash User/make-agent.command`，再将生成的
   `User/org.geekaudio.CUDASlotInfo.plist` 复制到 `~/Library/LaunchAgents/`。
4. 重启并登录，刷新「**系统信息 → 图形卡/显示器**」。详见
   [验证与回退](https://github.com/GeekAudio/Hackintosh-cuda/blob/fd888b694223a60df775b04739f36f4a5263877f/cuda/CUDASlotInfo/README.md#验证与回退)。

### 训练与微调

**Hackintosh-cuda 能训练或微调模型吗？** 发布的 ZIP 仅支持通过 llama.cpp
运行本地 GGUF 模型。全量训练、LoRA 和 QLoRA 属于实验范围。实验 SDK 已在
RTX 3080 上验证部分 PyTorch 和 cuDNN 算子，整模型端到端训练及微调仍待验证。
[训练支持说明](cuda/experiments/TRAINING.md#简体中文)提供算子复测方法，以及
在受支持的 CUDA 环境训练后如何部署模型。

- [显卡移植指南](cuda/GPU-PORTING.md)与[适配资料提取](cuda/GPU-EVIDENCE.md)
- [提交显卡适配、推理故障或性能结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)
- [SDK 源码与构建指南](cuda/README.zh-CN.md)、[API 测试覆盖](cuda/COMPATIBILITY.zh-CN.md)、[项目许可](LICENSE)和[第三方声明](NOTICE)
