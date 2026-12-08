# Hugging Face Qwen3 Inference Acceptance / Hugging Face Qwen3 推理验收

This procedure checks local-only Qwen3-0.6B inference through standard Hugging Face Transformers APIs, plus a separate seeded framework client. It covers inference only; seeded random weights are not pretrained-model evidence.

本指南使用 Hugging Face Transformers 标准 API 检查本地 Qwen3-0.6B 推理，并单独运行 seeded 框架客户端。范围仅限推理；随机权重不能代表预训练模型验收。

## 1. Runtime, clients, and pinned dependencies / 运行环境、客户端与固定依赖

Use x86_64 Python 3.12 and the project-built PyTorch 2.8.0a0+gitba56102 with its matching CUDA SDK. Do not use a CPU/MPS-only PyTorch wheel. See the source-tree [PyTorch toolchain guide](https://github.com/GeekAudio/Hackintosh-cuda/blob/codex/cuda-cudnn-acceptance/cuda/experiments/PYTORCH-TOOLCHAIN.md) for build/runtime setup.

使用 x86_64 Python 3.12、项目构建的 PyTorch 2.8.0a0+gitba56102 及其匹配 CUDA SDK；不要使用仅支持 CPU/MPS 的 PyTorch wheel。

Pin the HF dependencies below. Install them to a separate target so they do not replace PyTorch. Chat templates also require Jinja2.

HF 依赖按下表固定，安装到单独目录，不覆盖 PyTorch。Chat template 还需要 Jinja2。

| Package / 包 | Version / 版本 |
| --- | --- |
| transformers | 4.53.3 |
| huggingface-hub | 0.33.4 |
| tokenizers | 0.21.4 |
| safetensors | 0.5.3 |
| numpy | 1.26.4 |
| jinja2 | 3.1.6 |

CLIENTS points either to cuda/tests/pytorch-toolchain in the source tree or tests/pytorch-toolchain in an extracted SDK. TORCH_PYTHON_ROOT contains the built torch package; TORCH_EGG_BASE holds its real torch.egg-info metadata generated from the matching PyTorch source checkout. A normally installed PyTorch distribution already includes package metadata and can skip the egg-info step.

源码树中 CLIENTS 指向 cuda/tests/pytorch-toolchain；解压 SDK 中指向 tests/pytorch-toolchain。TORCH_PYTHON_ROOT 包含构建出的 torch 包；TORCH_EGG_BASE 放置从对应 PyTorch 源码生成的 torch.egg-info 元数据。正常安装的 PyTorch 已包含发行包元数据，可跳过 egg-info 步骤。

~~~sh
# From an extracted SDK. Set SDK_ROOT to the absolute path to that directory.
CLIENTS="$SDK_ROOT/tests/pytorch-toolchain"
# From the source checkout instead, use the following assignment.
# CLIENTS="$REPO_ROOT/cuda/tests/pytorch-toolchain"

# For a source-built torch stage, TORCH_RUNTIME_LIBS contains its runtime dylibs.
export NVK_CUDA_SDK="$SDK_ROOT"
export DYLD_LIBRARY_PATH="$TORCH_RUNTIME_LIBS:$SDK_ROOT/bin${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
~~~

~~~sh
HF_DEPS="$PWD/.local/qwen3-hf-deps"
MODEL_DIR="$PWD/models/Qwen3-0.6B"
TORCH_EGG_BASE="$PWD/.local/torch-egg-base"
mkdir -p "$HF_DEPS" "$TORCH_EGG_BASE"
python3.12 -m pip install --target "$HF_DEPS" \
  "transformers==4.53.3" "huggingface-hub==0.33.4" \
  "tokenizers==0.21.4" "safetensors==0.5.3" \
  "numpy==1.26.4" "jinja2==3.1.6"
(cd "$PYTORCH_SOURCE" && python3.12 setup.py egg_info --egg-base "$TORCH_EGG_BASE")
export PYTHONPATH="$TORCH_PYTHON_ROOT:$TORCH_EGG_BASE:$HF_DEPS"
python3.12 -m pip freeze --path "$HF_DEPS"
~~~

## 2. Download and verify the pinned model / 下载并校验固定模型

Use the official Qwen/Qwen3-0.6B checkpoint from revision `c1899de289a04d12100db370d81485cdf75e47ca` (Apache-2.0). [Pinned model files](https://huggingface.co/Qwen/Qwen3-0.6B/tree/c1899de289a04d12100db370d81485cdf75e47ca). Set PYTHONPATH for the --target packages before snapshot_download; after downloading, clients run offline.

模型为 Qwen/Qwen3-0.6B，revision c1899de289a04d12100db370d81485cdf75e47ca（Apache-2.0）。下载前将 --target 依赖加入 PYTHONPATH；模型下载后离线运行。

~~~sh
PYTHONPATH="$HF_DEPS" MODEL_DIR="$MODEL_DIR" python3.12 - <<'PY'
import os
from huggingface_hub import snapshot_download
snapshot_download(repo_id="Qwen/Qwen3-0.6B",
                  revision="c1899de289a04d12100db370d81485cdf75e47ca",
                  local_dir=os.environ["MODEL_DIR"])
PY
printf '%s  %s\n' 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b' \
  "$MODEL_DIR/model.safetensors" | shasum -a 256 -c -
printf '%s  %s\n' 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4' \
  "$MODEL_DIR/tokenizer.json" | shasum -a 256 -c -
~~~

Pinned architecture: Qwen3ForCausalLM, hidden/intermediate sizes 1024/3072, 28 layers, 16 attention heads, 8 KV heads, head dimension 128, vocabulary 151936, and 596,049,920 unique parameters.

固定模型配置：Qwen3ForCausalLM，hidden/intermediate size 为 1024/3072，28 层、16 个 attention heads、8 个 KV heads、head dimension 128、词表 151936，不重复参数共 596,049,920。

## 3. Extract only the renderer / 只提取 renderer

Source: the public [RTX 5060 v4 test release](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/rtx5060-warmup-test-v4). Extract only its x86_64 renderer member. The release is a test kit for RTX 5060; Mach-O architecture alone does not prove compatibility with any GPU.

来源是公开的 RTX 5060 v4 测试预发布。这里只提取 x86_64 renderer 成员；该测试包的 Mach-O 架构本身不能证明任何显卡兼容。

~~~sh
WORK="$PWD/.local/qwen3-renderer"
mkdir -p "$WORK"
ARCHIVE="$WORK/Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip"
RENDERER="$WORK/libvulkan_nouveau.dylib"
MEMBER='Hackintosh-cuda-RTX5060-warmup-test-v0.2.3-v4/renderer/libvulkan_nouveau.dylib'
curl -fL 'https://github.com/GeekAudio/Hackintosh-cuda/releases/download/rtx5060-warmup-test-v4/Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip' -o "$ARCHIVE"
printf '%s  %s\n' 'e3e21a7618367b0ce658ba845c26d1989edd671f6389bce5713d26dc1d5112b5' "$ARCHIVE" | shasum -a 256 -c -
unzip -p "$ARCHIVE" "$MEMBER" > "$RENDERER"
printf '%s  %s\n' '54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c' "$RENDERER" | shasum -a 256 -c -
codesign --verify --strict "$RENDERER"
lipo -info "$RENDERER"
otool -D "$RENDERER"
~~~

The member is Mach-O x86_64 with install name @rpath/libvulkan_nouveau.dylib. Keep it local; do not install it system-wide. Pass CUDA_VK_ICD_LIBRARY only to each test process.

成员为 Mach-O x86_64，install name 是 @rpath/libvulkan_nouveau.dylib。仅保存在本地，不要全局安装；每条测试命令单独传入 CUDA_VK_ICD_LIBRARY。

## 4. Run both clients / 运行两个客户端

The local runtime must expose the matching SDK and PyTorch dylibs. Both commands use the NVK CUDA VA guard 0x200000000:0x1000000000. Pretrained inference compares CPU FP32 with CUDA FP16; the seeded command explicitly selects FP16.

本地运行环境需能找到匹配的 SDK 和 PyTorch dylib。两条命令均设置 NVK CUDA VA guard 0x200000000:0x1000000000。预训练推理比较 CPU FP32 与 CUDA FP16；seeded 命令显式选择 FP16。

~~~sh
env CUDA_VK_ICD_LIBRARY="$RENDERER" NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_inference.py" --dtype fp16

env CUDA_VK_ICD_LIBRARY="$RENDERER" NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR"
~~~

The pretrained client uses the real chat template with enable_thinking=False and honors natural EOS. Short output is reported normally. Optional --require-new-tokens N checks length after EOS; it does not change generation. For an open-ended six-token check:

预训练客户端使用真实 chat template 并设置 enable_thinking=False，保留自然 EOS。短输出会正常报告。可选 --require-new-tokens N 在 EOS 后检查数量，不干预生成。六 token 示例：

~~~sh
env CUDA_VK_ICD_LIBRARY="$RENDERER" NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' \
    --new-tokens 6 --require-new-tokens 6
~~~

## 5. Acceptance and RTX 3080 record / 验收标准与 RTX 3080 记录

The pretrained client asserts the full pinned config and 596,049,920 parameters on each device. Every model parameter, buffer, input, output, and KV tensor must stay on the expected device. KV count is 2 × 28 = 56; each tensor must have shape (batch, 8, prompt_tokens + generated_tokens - 1, 128). CPU/GPU token IDs and decoded text must match; raw logits must be finite with relative RMSE ≤ 0.015 and cosine ≥ 0.9999 per generated step.

预训练客户端会校验固定配置和每台设备上的 596,049,920 个参数。模型参数、buffer、输入、输出及 KV tensor 均须留在预期设备。KV 数量为 2 × 28 = 56，形状为 (batch, 8, prompt_tokens + generated_tokens - 1, 128)。CPU/GPU token ID 与文本须一致；每步原始 logits 有限，relative RMSE ≤ 0.015、cosine ≥ 0.9999。

Recorded on RTX 3080 with the pinned stack: the default English factual prompt naturally returned Paris plus EOS (2 tokens), with exact IDs, maximum relative RMSE 0.00265738, and minimum cosine 0.99999649. The Chinese prompt above returned six matching IDs at its six-token limit, output 天空之所以看起来是蓝色的, maximum relative RMSE 0.001191. The seeded client's FP32 and FP16 modes also passed; it uses random weights and is a separate framework regression.

固定环境下 RTX 3080 实测：英文默认短答自然生成 Paris 与 EOS（2 个 token），ID 一致，最大 relative RMSE 0.00265738、最低 cosine 0.99999649。上述中文提示在 6 token 上限生成 6 个一致 ID，输出 天空之所以看起来是蓝色的，最大 relative RMSE 0.001191。seeded 客户端 FP32 与 FP16 均通过，但使用随机权重，仅代表独立框架回归。

This records the listed inference path on Intel macOS / RTX 3080 (sm_86); it does not establish a full Transformers/PyTorch port, arbitrary-model coverage, other GPU support, or training support. Keep logs, hashes, and python3.12 -m pip freeze --path "$HF_DEPS" with local test records.

上述记录只覆盖 Intel macOS / RTX 3080 (sm_86) 上列出的推理路径，不代表完整移植 Transformers/PyTorch、任意模型、其他显卡兼容或训练支持。完整日志、哈希和 pip freeze --path "$HF_DEPS" 请保存在本地测试记录。
