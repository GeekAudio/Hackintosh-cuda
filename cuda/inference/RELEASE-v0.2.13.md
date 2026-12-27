## Qwen3-8B Q4_K_L on Intel macOS · Prerelease

[Download Hackintosh-cuda-v0.2.13.zip](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip) · [SHA-256 file](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip.sha256) · [Inference guide](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/inference/README.md) · [Changes since v0.2.12](https://github.com/GeekAudio/Hackintosh-cuda/compare/v0.2.12...v0.2.13) · [简体中文](#简体中文)

This preview targets **local GGUF inference on Intel x86-64 macOS**. It includes the installer, llama.cpp b12921, CUDA libraries, NVK renderers and inference tools. Install the [NVIDIA macOS driver](https://github.com/GeekAudio/nvidia-macos-driver) separately and supply your own model.

### What changed

- On `sm_86`, `qwen3-8b --quant Q4_K_L --require-vram` keeps all weights and the FP16 KV cache in VRAM. It reserves the workspace and three prefill buffers before loading weights, and stops if device-local placement fails.
- The GPU handles Q6_K down projection, Q8_0 output projection and greedy token selection. Fused kernels share work across K/V projections, normalization and quantization. Separate graphs for padded KV lengths reduce recapture at 256-token boundaries.
- CUDA modules load alongside model weights. The runtime reuses completed fences and preserves synchronization between dependent operations.
- `sm_89` and `sm_120` retain the v0.2.12 components. Use the standard commands without `--require-vram` on those profiles. Hardware retests are welcome.

### RTX 3080 10 GB results

Two independent starts on Intel macOS 26.7.6 used the same 69-token prompt, 192 generated tokens, 2,048 context, 37/37 GPU layers, FP16 Flash Attention, batch 128 and microbatch 64. All **8,064 output IDs** matched the reference across 42 requests. The model occupied 5,229.68 MiB and FP16 KV occupied 288 MiB of VRAM.

| Run | Load (s) | First request (tokens/s) | Warm median (tokens/s) | Warm range | Warm ≥80 |
|---|---:|---:|---:|---:|---:|
| 1 | 7.66 | 81.296 | 84.219 | 77.361–93.805 | 19/20 |
| 2 | 4.27 | 78.456 | 87.055 | 76.084–94.180 | 18/20 |

**85.90 tokens/s** was the median across 40 warm requests. **37/40** reached 80. Each request clears KV, evaluates the full prompt, samples and synchronizes. Model loading is timed separately. Available VRAM and desktop activity affect throughput. Only the RTX 3080 was tested on hardware for this release.

### Install or upgrade

Download the ZIP and checksum to the same directory. Run the following from that directory and proceed only if the checksum passes.

```sh
shasum -a 256 -c Hackintosh-cuda-v0.2.13.zip.sha256
unzip Hackintosh-cuda-v0.2.13.zip
cd Hackintosh-cuda-v0.2.13
bash ./install.sh
bash ./install.sh --check
```

For the `sm_86` test, set `MODEL_DIR` to the folder containing `Qwen_Qwen3-8B-Q4_K_L.gguf`. The Chinese section below includes the exact benchmark prompt.

```sh
MODEL_DIR="$HOME/Library/Caches/llama.cpp/models"
./qwen3-8b --models "$MODEL_DIR" --quant Q4_K_L --require-vram \
  --prompt 'Explain the phases of the Moon.' --new-tokens 192 --runs 20
```

Add `--compare` to check the token IDs against the standard path. To return to an installed v0.2.12, run `bash ./install.sh --rollback v0.2.12`. [Report results](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose) with the selected profile, VRAM placement, first and warm timings and comparison result.

---

## 简体中文

[下载 Hackintosh-cuda-v0.2.13.zip](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip) · [SHA-256 校验文件](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.13/Hackintosh-cuda-v0.2.13.zip.sha256) · [推理指南](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/inference/README.md#简体中文) · [与 v0.2.12 对比](https://github.com/GeekAudio/Hackintosh-cuda/compare/v0.2.12...v0.2.13)

本预发布版用于 **Intel x86-64 macOS 上的本地 GGUF 大模型推理**。压缩包包含安装脚本、llama.cpp b12921、CUDA 运行库、NVK 渲染库和推理工具。请单独安装 [NVIDIA macOS 驱动](https://github.com/GeekAudio/nvidia-macos-driver)，并自行准备模型。

### 主要更新

- 在 `sm_86` 上使用 `qwen3-8b --quant Q4_K_L --require-vram`，让全部权重和 FP16 KV 缓存驻留显存。加载权重前预留工作区和三块预填充缓冲区，显存不足时停止运行。
- GPU 完成 Q6_K 下投影、Q8_0 输出投影和贪心采样。融合 K/V 投影、归一化与量化等操作。不同 KV 对齐长度使用独立计算图，减少跨过 256 token 边界时的重复建图。
- CUDA 模块与模型权重并行加载，运行库复用已完成的同步栅栏，保留依赖操作之间的同步。
- `sm_89`、`sm_120` 沿用 v0.2.12 组件，请使用常规命令并省略 `--require-vram`。欢迎社区真机复测。

### RTX 3080 10 GB 实测

在 Intel macOS 26.7.6 上独立启动两次，使用相同的 69 token 提示词，每次生成 192 token，上下文 2048，37/37 层 GPU 卸载，FP16 Flash Attention，批大小 128，微批大小 64。42 次请求的 **8,064 个输出 ID** 与参考序列全部一致。权重占用 5,229.68 MiB，FP16 KV 缓存占用 288 MiB，均在显存中。

| 轮次 | 加载（秒） | 首次请求（token/s） | 热请求中位数（token/s） | 热请求范围 | 热请求 ≥80 |
|---|---:|---:|---:|---:|---:|
| 1 | 7.66 | 81.296 | 84.219 | 77.361–93.805 | 19/20 |
| 2 | 4.27 | 78.456 | 87.055 | 76.084–94.180 | 18/20 |

40 次热请求的完整速度中位数为 **85.90 token/s**，其中 **37/40** 次达到 80。每次请求都清空 KV 并重新处理完整提示词，计时包含预填充、采样和同步，模型加载另计。可用显存和桌面负载会影响速度。本版仅在 RTX 3080 上完成真机验证。

### 安装或升级

将 ZIP 和校验文件下载到同一目录，在该目录执行以下命令，校验通过后再解压。

```sh
shasum -a 256 -c Hackintosh-cuda-v0.2.13.zip.sha256
unzip Hackintosh-cuda-v0.2.13.zip
cd Hackintosh-cuda-v0.2.13
bash ./install.sh
bash ./install.sh --check
```

在 `sm_86` 上复测时，将 `MODEL_DIR` 指向包含 `Qwen_Qwen3-8B-Q4_K_L.gguf` 的目录。以下命令使用实测时的原始提示词。

```sh
MODEL_DIR="$HOME/Library/Caches/llama.cpp/models"
./qwen3-8b --models "$MODEL_DIR" --quant Q4_K_L --require-vram \
  --prompt '向一名中学生详细解释月相为什么变化。请写约600个汉字的中文科普短文，通过新月、上弦、满月和下弦的例子说明日地月的相对位置，接着解释为什么月食不在每次满月发生。' \
  --new-tokens 192 --runs 20
```

加上 `--compare` 可对照常规路径逐个检查 token ID。若已安装 v0.2.12，可运行 `bash ./install.sh --rollback v0.2.12` 回滚。[反馈测试结果](https://github.com/GeekAudio/Hackintosh-cuda/issues/new/choose)时请附上所选显卡配置、显存驻留日志、首次和热请求速度以及对照结果。
