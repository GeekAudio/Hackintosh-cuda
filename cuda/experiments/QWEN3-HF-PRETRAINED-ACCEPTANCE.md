# Hugging Face Qwen3 Inference Acceptance / Hugging Face Qwen3 推理验收

This procedure checks local-only Qwen3-0.6B inference through standard Hugging Face Transformers APIs, plus a separate seeded framework client. It covers inference only; seeded random weights are not pretrained-model evidence.

本指南使用 Hugging Face Transformers 标准 API 检查本地 Qwen3-0.6B 推理，并单独运行 seeded 框架客户端。范围仅限推理；随机权重不能代表预训练模型验收。

## 1. Runtime, clients, and pinned dependencies / 运行环境、客户端与固定依赖

Use x86_64 Python 3.12 and the project-built PyTorch 2.8.0a0+gitba56102 with its matching CUDA SDK. Do not use a CPU/MPS-only PyTorch wheel. See the [PyTorch toolchain guide](https://github.com/GeekAudio/Hackintosh-cuda/blob/codex/cuda-cudnn-acceptance/cuda/experiments/PYTORCH-TOOLCHAIN.md#configure-the-native-pytorch-cuda-targets) for build/runtime setup.

使用 x86_64 Python 3.12、项目构建的 PyTorch 2.8.0a0+gitba56102 及其匹配 CUDA SDK；不要使用仅支持 CPU/MPS 的 PyTorch wheel。

To force cuDNN SDPA for the CUDA generation pass, build PyTorch with the optional `pytorch-v2.8.0-nvk-cudnn-seqlen1.patch`, `TORCH_CUDA_ARCH_LIST=8.6`, and `-DTORCH_NVK_CUDA_SM86_ONLY=ON`. The patch and build conditions are documented in the [PyTorch toolchain guide](https://github.com/GeekAudio/Hackintosh-cuda/blob/codex/cuda-cudnn-acceptance/cuda/experiments/PYTORCH-TOOLCHAIN.md#configure-the-native-pytorch-cuda-targets). The CPU FP32 reference remains unforced; `auto` remains the default.

若要在 CUDA 生成阶段强制使用 cuDNN SDPA，构建 PyTorch 时应用可选补丁 `pytorch-v2.8.0-nvk-cudnn-seqlen1.patch`，并设置 `TORCH_CUDA_ARCH_LIST=8.6` 和 `-DTORCH_NVK_CUDA_SM86_ONLY=ON`。补丁与构建条件见[PyTorch 工具链指南](https://github.com/GeekAudio/Hackintosh-cuda/blob/codex/cuda-cudnn-acceptance/cuda/experiments/PYTORCH-TOOLCHAIN.zh-CN.md#配置本地-pytorch-cuda-目标)。CPU FP32 参考路径不受强制后端影响；`auto` 仍是默认值。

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

For a staged build, set `TORCH_RUNTIME_LIBS` to the directory containing the matching `libtorch_cuda.dylib` and its dependencies. A stage with a `rebased` directory can use `TORCH_RUNTIME_LIBS="$TORCH_PYTHON_ROOT/rebased"`. Check the loaded libraries with `DYLD_PRINT_LIBRARIES=1` on the Python process. The CUDA Driver, Runtime and cuDNN dylibs should come from the same SDK. Older embedded cubins with type-58 calls or large section tables need a compatible renderer. The prebuilt Qwen3 client passed with renderer SHA-256 `54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c`.

使用分阶段构建的 PyTorch 时，将 `TORCH_RUNTIME_LIBS` 指向包含配套 `libtorch_cuda.dylib` 及其依赖的目录。若已有 `rebased` 目录，可设置 `TORCH_RUNTIME_LIBS="$TORCH_PYTHON_ROOT/rebased"`。对 Python 进程设置 `DYLD_PRINT_LIBRARIES=1`，核对 CUDA Driver、Runtime 和 cuDNN 动态库都来自同一份 SDK。旧版内嵌 cubin 如含类型 58 重定位或较大的节表，需要使用兼容的渲染器。已通过 Qwen3 预编译客户端验证的渲染器 SHA-256 为 `54fb8911dd66510b84292792aabccd78a877f8bb1fda5b0604a4caea0f9ccf0c`。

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

## 3. Select one renderer / 选择一种渲染器

### SDK with bundled NVK / 使用内置 NVK 的 SDK

For the `-nvk-large-cubin.tar.gz` variant, run the check below and proceed directly to section 4. Leave `CUDA_VK_ICD_LIBRARY` unset. The loader locates the renderer relative to the SDK's Driver library. PyTorch and the model are separate. The other two choices below are for SDKs without this renderer or for a deliberate comparison.

使用 `-nvk-large-cubin.tar.gz` 版本时，运行以下检查后直接进入第 4 节。保持 `CUDA_VK_ICD_LIBRARY` 未设置，加载器会相对 SDK 的 Driver 库定位渲染器。PyTorch 和模型需要单独准备。下方另外两种方式供未内置此渲染器的 SDK 或对照测试使用。

~~~sh
unset CUDA_VK_ICD_LIBRARY
grep -Fx 'renderer=Hackintosh-cuda-NVK-large-cubin' "$SDK_ROOT/VERSION" &&
  python3 "$SDK_ROOT/tests/sdk_renderer.py"
~~~

### System NVK with rebuilt sm_86 kernels / 系统 NVK 与重新编译的 sm_86 内核

Build the SDK tools before compiling the PyTorch CUDA objects. Use the matching `ptxjit` for all sm_86 objects with device entries, keep the default position-independent calls enabled and relink `libtorch_cuda.dylib`. Select the matching PyTorch library directory in `TORCH_RUNTIME_LIBS`. A cached cubin bypasses the PTX local/shared address conversion. Changing only the host libraries leaves old cubins intact.

先构建 SDK 工具，再用配套的 `ptxjit` 编译所有含设备入口的 sm_86 PyTorch 对象，保留默认的位置无关设备函数调用，重新链接 `libtorch_cuda.dylib`。将 `TORCH_RUNTIME_LIBS` 指向配套的 PyTorch 库目录。缓存的 cubin 会跳过 PTX 局部及共享地址转换。只更换主机端库无法更新这些镜像。

~~~sh
RENDERER=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
test -r "$RENDERER"
shasum -a 256 "$RENDERER"
export CUDA_VK_ICD_LIBRARY="$RENDERER"
"$SDK_ROOT/bin/generic_address_spaces" \
  "$SDK_ROOT/cuda/kernels/generic_address_spaces.sm_86.cubin" both
~~~

The tested Intel Mac used an RTX 3080 and a system NVK library with SHA-256 `d442aac9328f2938d21f18748bb2c8844594835f06c8ed871aa246b1cc8d6ca8`. The probe checks 256 GPU results, including the cross-lane shared reads and local pointers passed through a device function. The model, Python packages and PyTorch build are separate from the SDK archive.

实测环境为 Intel Mac 和 RTX 3080，系统 NVK 库的 SHA-256 如上。探针检查 256 个 GPU 结果，覆盖跨线程读取共享内存，以及向设备函数传递局部指针。模型、Python 依赖和 PyTorch 构建产物须单独准备，SDK 压缩包不包含这些组件。

### Optional renderer for older images / 旧镜像可选的渲染器

Skip this subsection when using the system library. For comparison with older images, the following commands select a standalone renderer for this process.

使用系统库时跳过本小节。与旧镜像进行对照时，可用以下命令选择独立的渲染器，仅在运行测试的进程中使用。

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
export CUDA_VK_ICD_LIBRARY="$RENDERER"
~~~

The member is Mach-O x86_64 with install name @rpath/libvulkan_nouveau.dylib. Use the override only in the test shell. Run `unset CUDA_VK_ICD_LIBRARY` after testing.

该文件为 Mach-O x86_64，安装名为 @rpath/libvulkan_nouveau.dylib。只在测试终端使用此设置，完成后执行 `unset CUDA_VK_ICD_LIBRARY`。

## 4. Run both clients / 运行两个客户端

The local runtime must expose the matching SDK and PyTorch dylibs. Both commands use the NVK CUDA VA guard 0x200000000:0x1000000000. Pretrained inference compares CPU FP32 with CUDA FP16; the seeded command explicitly selects FP16.

本地运行环境需能找到匹配的 SDK 和 PyTorch dylib。两条命令均设置 NVK CUDA VA guard 0x200000000:0x1000000000。预训练推理比较 CPU FP32 与 CUDA FP16；seeded 命令显式选择 FP16。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_inference.py" --dtype fp16

env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR"
~~~

The pretrained client uses the real chat template with enable_thinking=False and honors natural EOS. Short output is reported normally. Optional --require-new-tokens N checks length after EOS; it does not change generation. For an open-ended six-token check:

预训练客户端使用真实 chat template 并设置 enable_thinking=False，保留自然 EOS。短输出会正常报告。可选 --require-new-tokens N 在 EOS 后检查数量，不干预生成。六 token 示例：

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' \
    --new-tokens 6 --require-new-tokens 6
~~~

### Force cuDNN SDPA / 强制 cuDNN SDPA

Run this only with the opt-in PyTorch build above. The client leaves the CPU FP32 reference on its normal path and wraps only CUDA generation in `sdpa_kernel([SDPBackend.CUDNN_ATTENTION])`; with no other backend enabled, a cuDNN selection failure stops the run instead of falling back to math attention. Natural EOS is unchanged. The six-token gate below makes the command fail if the model reaches EOS early, so it can verify multiple decode steps.

仅使用上述 opt-in PyTorch 构建运行此命令。客户端的 CPU FP32 参考路径保持原样，只在 CUDA 生成阶段使用 `sdpa_kernel([SDPBackend.CUDNN_ATTENTION])`；未启用其他 backend，因此 cuDNN 选择失败时会直接报错，不会回退到 math attention。自然 EOS 行为不变。下面的六 token 门槛会在模型提前生成 EOS 时使命令失败，以便验证多个解码步骤。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --attention-backend cudnn \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' \
    --new-tokens 6 --require-new-tokens 6
~~~

In forced cuDNN mode, a CPU-activity profiler with `record_shapes=True` records PyTorch ATen SDPA dispatch events and their Q/K/V shapes. The client requires the cuDNN fused operator for every attention layer: one prefill call at Q/KV lengths `prompt/prompt`, then one call per layer for each cached decode length, with Q length 1 and KV lengths from `prompt + 1` through `prompt + generated_tokens - 1`. It rejects math and other SDPA backend operators and prints the operator, phase call counts and KV lengths. CPU activity profiling identifies dispatch and shapes; it is not a CUDA kernel timing trace.

强制 cuDNN 模式使用 `record_shapes=True` 的 CPU activity profiler，记录 PyTorch ATen SDPA 分派事件及 Q/K/V 形状。客户端要求每层 attention 都调用 cuDNN fused operator：prefill 的 Q/KV 长度均为 `prompt`；随后每个缓存解码长度每层调用一次，Q 长度为 1，KV 长度从 `prompt + 1` 增至 `prompt + generated_tokens - 1`。客户端会拒绝 math 或其他 SDPA backend，并打印算子、各阶段调用数及 KV 长度。CPU activity profiler 用于识别分派和形状，不提供 CUDA kernel 耗时轨迹。

### Keep grouped KV heads on the GPU / 在 GPU 上保留分组的键值头

With the same PyTorch build and Transformers 4.53.3, choose `cudnn-gqa` to pass 16 query heads and 8 key/value heads to cuDNN. This client registers a separate attention function and uses the standard SDPA mask builder. It checks every profiler event for the original head counts, prompt length and cache growth. The CPU reference and the default `auto` and `cudnn` paths are unchanged. This mode targets full attention with zero dropout during inference.

使用相同的 PyTorch 构建和 Transformers 4.53.3 时，选择 `cudnn-gqa` 可直接向 cuDNN 传入 16 个查询头和 8 个键值头。客户端另行注册注意力函数，沿用标准 SDPA 掩码生成方式，并逐次检查性能分析事件中的头数、提示词长度和缓存增长情况。CPU 参考路径以及原有的 `auto` 和 `cudnn` 路径保持不变。此模式用于推理时的全注意力，要求关闭 dropout。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --attention-backend cudnn-gqa --new-tokens 3 --require-new-tokens 2
~~~

To test an uploaded PyTorch graph independently of the model, run the following client. It captures grouped attention, matrix multiplication and ReLU, changes inputs on a producer stream, and compares each replay with direct GPU execution and an independent CPU FP32 calculation. The probe requires `torch.cuda.CUDAGraph(keep_graph=True)` and `raw_cuda_graph()`.

如需单独验证 PyTorch 图上传，可运行下方客户端，无需模型权重。它会捕获分组注意力、矩阵乘法和 ReLU，在生产流上更换输入，然后逐次对比图重放、GPU 直接执行及独立的 CPU FP32 计算结果。需要 PyTorch 提供 `torch.cuda.CUDAGraph(keep_graph=True)` 和 `raw_cuda_graph()`。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  python3.12 "$CLIENTS/pytorch_graph_upload.py" --sdk "$SDK_ROOT"
~~~

### Fused FP16 inference / FP16 融合推理

The SDK launcher runs the local Qwen3-0.6B checkpoint with greedy generation,
KV caching, thinking disabled and grouped attention forced through cuDNN.
It requires the CUDA-enabled PyTorch build and Transformers 4.53.3 from section 1.
Export `TORCH_RUNTIME_LIBS` for a staged PyTorch build. Set `NVK_CUDA_PYTHON`
to the Python interpreter if it is outside PATH. Model files and Python dependencies
are separate from the SDK. The launcher never downloads them.

SDK 启动器使用本地 Qwen3-0.6B 权重，采用贪心解码和 KV 缓存，关闭思考模式，
强制使用 cuDNN 分组查询注意力。需按第 1 节准备 CUDA 版 PyTorch 和
Transformers 4.53.3。使用分阶段构建的 PyTorch 时须导出 `TORCH_RUNTIME_LIBS`。
若解释器不在 PATH 中，请通过 `NVK_CUDA_PYTHON` 指定。模型文件和 Python
依赖需单独准备，启动器仅在本地运行。

~~~sh
export TORCH_RUNTIME_LIBS
"$SDK_ROOT/bin/qwen3-infer" --model "$MODEL_DIR" --prompt '什么是显卡？'
"$SDK_ROOT/bin/qwen3-infer" --model "$MODEL_DIR" --compare-graph --runs 10 --new-tokens 32 \
  --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。'
"$SDK_ROOT/bin/qwen3-infer" --model "$MODEL_DIR" --compare --runs 3 --new-tokens 32 \
  --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。'
~~~

The default launcher uses an sm_86 CUDA Driver kernel for RMSNorm and a
combined query/key normalization and rotary position embedding (RoPE) step.
This is a model-specific kernel. The cuDNN Backend RoPE descriptor is separate.
Full attention, head width 128, contiguous FP16 inputs and a single model
instance in inference mode are required. The adapter restores the instance
on exit. Do not share it with another inference session while active.
Use `--no-fusion` for the original cuDNN GQA path. The benchmark warms each
path once, alternates their order, synchronizes the GPU around each generation
and checks every token ID. Warm timings include prefill and decoding, excluding
model loading, adapter setup and text decoding. Differences in FP32 reduction
order can change low bits or a close token decision.

The default client processes the full prompt on every request. It records
and uploads the CUDA graph only when the first decode step is needed. The
real prefill initializes the model. The graph gathers one embedding, writes
the active KV slot and runs cuDNN attention. A reusable device mask excludes
unused positions. The batch-one loop takes the first maximum of FP32 logits
and stops on any configured EOS ID or the requested limit. A request that
ends at prefill skips graph capture. Custom generation settings that could
modify the scores or stopping criteria use Transformers eager generation.
The graph accepts one unpadded prompt and up to 4,096 KV positions (prompt length plus
the generation limit minus one). Larger requests and one-token limits keep
the fused eager path. Use `--no-graph` to select it explicitly.

Within one decoder session, prompt lengths can change within the reserved
capacity. Before the first replay of a request, the decoder checks the device
addresses, shapes, strides, types and devices of named parameters and buffers.
A changed binding triggers stream synchronization, disposal of the old graph
and a new capture. Updating values in place with unchanged bindings reuses the
graph. `capture_count` includes the initial capture and `rebuild_count` counts
only replacements. Finish updates on the decoder stream or order them with an
event before the request. Recreate the session for model topology or
configuration changes. Do not modify model storage during a request.

For single-token replay on sm_86, the FP16 Q/K normalization and RoPE kernel
writes the rotated key and the original value bits directly to the active
cache slot. This removes two scatter launches per layer. Prefill and eager
execution still use their regular cache updates. Set `NVK_QWEN3_FUSED_KV=0`
before starting the client to use separate scatter operations.

Run `--compare-kv` for a controlled comparison. It explicitly captures both
paths, warms each once, alternates the timed order and checks every generated
ID. Each sample processes the full prompt. The paired percentage is the
median change in complete request throughput across the matched runs. A
first-token EOS cannot exercise either replay path.

```sh
"$SDK_ROOT/bin/qwen3-infer" --model "$MODEL_DIR" --compare-kv --runs 20 --new-tokens 32 \
  --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。'
```

`--compare-graph` runs the graph path first, before any eager warmup. The
`FIRST graph` rate includes adapter and cache setup, prefill, graph capture
and upload, all decode steps and GPU synchronization. `capture_seconds` is
part of this total. Model loading, prompt tokenization and text conversion
are excluded. Start a new process for each first-request sample. The command
then warms up the eager reference and alternates the two paths for `--runs`
timed pairs. It exits on the first token mismatch. `--compare` retains its
original comparison of the two eager modes.

启动器默认用 sm_86 CUDA Driver 内核执行 RMSNorm，并将查询和键的归一化
与旋转位置编码（RoPE）合并。这是模型专用内核，未实现通用 cuDNN Backend
RoPE 描述符。要求全注意力、头宽 128、连续 FP16 输入和推理模式下的独立模型实例。
退出时会还原该实例，运行期间请勿与其他推理会话共享。使用 `--no-fusion`
可切回原有 cuDNN GQA 路径。对照模式为每条路径各预热一次，再交替调整
运行顺序。每次生成前后同步 GPU，并逐个检查输出 token ID。预热后的计时包含预填充
和解码，不含模型加载、适配器初始化及文本转换。FP32 归约顺序变化可能影响
结果低位，在候选分数接近时也可能改变选词。

默认客户端每次请求都完整处理提示词。真实预填充完成模型初始化，只有需要
继续解码时才捕获并上传 CUDA 图。图内读取单个词向量、写入当前 KV 位置并调用
cuDNN 注意力，复用 GPU 掩码排除未写入位置。单条贪心解码按 FP32 分数选择
第一个最大值，遇到任一配置的 EOS 或达到上限即结束。若预填充已产生结束符，
则跳过建图。可能改变分数或停止条件的自定义配置沿用 Transformers 直接执行路径。
图路径接受单条无填充提示词，最多使用 4,096 个 KV 位置（输入长度加生成
上限再减一）。超出容量或只要求生成一个 token 时沿用融合内核直接执行路径，
也可用 `--no-graph` 手动选择该路径。

同一解码会话内可在预留容量范围内切换提示长度。每个请求首次重放前，解码器核对模型参数和
缓冲区的设备地址、形状、步幅、数据类型及所属设备。若其中一项发生变化，会同步解码流、
释放旧图并重新捕获。仅在原地址原布局上更新数值时复用原图。`capture_count` 包含首次捕获，
`rebuild_count` 只统计重建次数。请在解码流上完成更新，或在发起请求前通过事件建立依赖。
模型结构或配置改变后应重新创建会话。请求执行期间请勿改动模型存储。

在 sm_86 的单 token 图重放中，FP16 查询和键的归一化及旋转位置编码内核会把旋转后的键与
保持原始位模式的值直接写入当前缓存位置，每层减少两次分散写入内核启动。预填充和直接执行
仍使用原有的缓存更新路径。启动前设置 `NVK_QWEN3_FUSED_KV=0` 可恢复分离写入。

使用上方的 `--compare-kv` 命令可对照两条路径。它会分别捕获两张图，各预热一次，再交替执行，
每次重新处理完整提示词并逐 token 核对输出。配对百分比为各对完整请求吞吐变化的中位数。
首 token 就结束的提示无法用于此对照。

`--compare-graph` 先执行图路径，此前不做预热。`FIRST graph` 速度包含适配器和
缓存初始化、预填充、建图、上传、全部解码及 GPU 同步。`capture_seconds` 已计入
总耗时。计时不含模型加载、提示词分词及输出文本转换。每次测首请求都需新开
进程。随后预热直接执行路径，按 `--runs` 指定的轮数交替计时。遇到首个 token
差异即报错退出。`--compare` 仍对比原有的两种直接执行模式。

For numerical validation, run the component and CPU comparison tests below.
The original acceptance client keeps its existing behavior unless
`--fused-inference` is explicitly selected with `--attention-backend cudnn-gqa`.

以下命令分别检查算子数值和 CPU 对照结果。原有验收客户端仅在同时指定
`--fused-inference` 和 `--attention-backend cudnn-gqa` 时使用融合内核。

~~~sh
export NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000
python3.12 "$CLIENTS/test_qwen3_fused.py"
python3.12 "$CLIENTS/test_qwen3_decode_graph.py" --model "$MODEL_DIR"
python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
  --attention-backend cudnn-gqa --fused-inference --new-tokens 32 --require-new-tokens 12 \
  --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。'
~~~

The decode graph check reuses one executable for different prompt lengths,
natural EOS and a 64-token generation limit. It checks every token, raw
logit, processed score and all 56 active KV tensors against fused eager
execution with zero tolerance. It repeats the initial prompt after other
requests and verifies that saved results have not been overwritten.

解码图测试使用同一个可执行图，覆盖不同输入长度、自然结束及达到 64 个 token
上限的情况。测试以融合内核直接执行为参考，逐项零容差核对 token、原始
logits、处理后的分数及 56 个有效 KV 张量。切换提示词后再次运行首次请求，
并确认先前保存的结果未被覆盖。

### Attention masks and sequence lengths / 注意力掩码与序列长度

With the same environment, run this check without loading model weights. Choose a new CSV filename for each run.

保持上述环境即可运行此项检查，无需加载模型权重。每次运行请使用新的 CSV 文件名。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  python3.12 "$CLIENTS/pytorch_sdpa_sweep.py" --sdk "$SDK_ROOT" \
    --check-graph --csv attention.csv
~~~

The client forces cuDNN and runs 17 cases per dtype for FP16 and BF16. It checks direct GPU results against uploaded graph replay and a CPU FP32 reference. Fully masked rows and heads must return zeros. At 4,097 keys the general path must remain available. The CSV lists captured node counts, maximum absolute errors, output hashes and synchronized microseconds per replay. Each timed batch excludes capture, upload and three warmups. These times measure the attention operation only.

客户端强制使用 cuDNN，分别对 FP16 和 BF16 各测 17 组，对照 GPU 直接执行、上传图重放和 CPU FP32 参考结果。完全遮蔽的查询行和注意力头必须输出零。键数为 4,097 时须保留通用路径。CSV 记录捕获节点数、最大绝对误差、输出哈希，以及含同步的单次重放平均微秒数。计时排除图捕获、上传和三次预热，仅测注意力操作。

## 5. Acceptance and RTX 3080 record / 验收标准与 RTX 3080 记录

The pretrained client asserts the full pinned config and 596,049,920 parameters on each device. Every model parameter, buffer, input, output, and KV tensor must stay on the expected device. KV count is 2 × 28 = 56; each tensor must have shape (batch, 8, prompt_tokens + generated_tokens - 1, 128). CPU/GPU token IDs and decoded text must match; raw logits must be finite with relative RMSE ≤ 0.015 and cosine ≥ 0.9999 per generated step.

预训练客户端会校验固定配置和每台设备上的 596,049,920 个参数。模型参数、buffer、输入、输出及 KV tensor 均须留在预期设备。KV 数量为 2 × 28 = 56，形状为 (batch, 8, prompt_tokens + generated_tokens - 1, 128)。CPU/GPU token ID 与文本须一致；每步原始 logits 有限，relative RMSE ≤ 0.015、cosine ≥ 0.9999。

### Forced cuDNN result / cuDNN 强制分派实测

The following two requests extend the short English and Chinese checks with a natural stop and a 64-token decode. The minimum length is checked after generation. It does not suppress EOS.

以下两组请求在中英文短测之外增加自然结束和连续 64 个 token 的解码。最低长度只在生成后检查，不会抑制 EOS。

~~~sh
env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --attention-backend cudnn --new-tokens 32 --require-new-tokens 16 \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。'

env NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  python3.12 "$CLIENTS/pytorch_qwen3_pretrained.py" --model "$MODEL_DIR" \
    --attention-backend cudnn --new-tokens 64 --require-new-tokens 64 \
    --prompt 'List the integers from 1 through 50 in ascending order, separated by commas. Output only the list.'
~~~

The RTX 3080 system NVK run used 213 rebuilt CUDA objects containing device entries. Each test matched every CPU FP32 greedy token ID. The profiler saw only `aten::_scaled_dot_product_cudnn_attention` for SDPA, with all 596,049,920 parameters and 56 KV tensors on CUDA. This checks numerical agreement. The model's factual accuracy is outside this test.

RTX 3080 系统 NVK 实测使用 213 个重新编译的含设备入口的 CUDA 对象。各组生成的 token ID 均与 CPU FP32 贪心解码逐个相同。分析器记录到的 SDPA 调用全部为 `aten::_scaled_dot_product_cudnn_attention`，596,049,920 个模型参数和 56 个 KV 张量均位于 CUDA 设备。该测试检查计算一致性，未评估模型回答的事实准确性。

| Prompt / 提示词 | Input / 输入 | Exact tokens / 一致的 token | Final KV length / 最终 KV 长度 | cuDNN calls / 调用次数 | Max relative logit RMSE / 最大相对均方根误差 | Min cosine / 最低余弦相似度 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| English, natural EOS / 英文自然结束 | 25 | 2/2 | 26 | 56 | 0.00275958 | 0.99999624 |
| Chinese, short / 中文短测 | 28 | 6/6 | 33 | 168 | 0.00130545 | 0.99999947 |
| Chinese, natural EOS / 中文自然结束 | 28 | 23/23 | 50 | 644 | 0.00635119 | 0.99998942 |
| Integer list / 数字列表 | 35 | 64/64 | 98 | 1,792 | 0.00434978 | 0.99999471 |

The existing RTX 3080 numerical record below used the default `auto` attention selection. It validates generated IDs and logits but does not identify which SDPA backend was selected. The seeded client's FP32 and FP16 modes also passed; it uses random weights and is a separate framework regression.

以下 RTX 3080 数值记录使用默认的 `auto` attention 选择方式，可用于验收生成 ID 和 logits，但不能说明具体选择了哪个 SDPA backend。seeded 客户端 FP32 与 FP16 均通过，但使用随机权重，属于独立的框架回归。

Recorded on RTX 3080 with the pinned stack: the default English factual prompt naturally returned Paris plus EOS (2 tokens), with exact IDs, maximum relative RMSE 0.00265738, and minimum cosine 0.99999649. The Chinese prompt above returned six matching IDs at its six-token limit, output 天空之所以看起来是蓝色的, maximum relative RMSE 0.001191.

固定环境下 RTX 3080 实测：英文默认短答自然生成 Paris 与 EOS（2 个 token），ID 一致，最大 relative RMSE 0.00265738、最低 cosine 0.99999649。上述中文提示在 6 token 上限生成 6 个一致 ID，输出 天空之所以看起来是蓝色的，最大 relative RMSE 0.001191。

This records the listed inference path on Intel macOS / RTX 3080 (sm_86); it does not establish a full Transformers/PyTorch port, arbitrary-model coverage, other GPU support, or training support. Keep logs, hashes, and python3.12 -m pip freeze --path "$HF_DEPS" with local test records.

上述记录只覆盖 Intel macOS / RTX 3080 (sm_86) 上列出的推理路径，不代表完整移植 Transformers/PyTorch、任意模型、其他显卡兼容或训练支持。完整日志、哈希和 pip freeze --path "$HF_DEPS" 请保存在本地测试记录。
