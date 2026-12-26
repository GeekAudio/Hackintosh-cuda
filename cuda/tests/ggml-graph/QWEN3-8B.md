# Qwen3-8B GGUF inference on Intel macOS

## English

Use the x86_64 sm_86 development SDK with the [v0.2.11 inference ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.11).
The SDK supplies the CUDA libraries and the client source. The ZIP supplies
the matching llama.cpp b12921 host libraries, CUDA Flash Attention plugin and
NVK renderer. The Qwen3-0.6B PyTorch adapter is a separate path.

Set `SDK_ROOT` and `QWEN3_GGUF_RUNTIME` to the absolute paths of the two unpacked
directories. Provide the [pinned llama.cpp headers](https://github.com/ggml-org/llama.cpp/tree/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d)
in `LLAMA_CPP`, with `include/llama.h` and `ggml/include/` intact. The build
script checks their SHA-256 hashes. Use Apple Clang and Python 3.9 or later.

```sh
export QWEN3_GGUF_RUNTIME QWEN3_GGUF_CLIENT="$PWD/qwen3-gguf"
sh "$SDK_ROOT/tests/ggml-graph/build-qwen3-gguf.sh" \
  "$SDK_ROOT" "$QWEN3_GGUF_RUNTIME" "$LLAMA_CPP" "$QWEN3_GGUF_CLIENT"
"$SDK_ROOT/bin/qwen3-8b" --models "$MODEL_DIR" --quant IQ4_XS \
  --prompt "Explain why the sky is blue." --new-tokens 32
```

Place the local [GGUF files](https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF)
in `MODEL_DIR`. Without `--models` the launcher uses
`~/Library/Caches/llama.cpp/models`. No model files are downloaded.
The reference files and hashes are listed below.

| File | SHA-256 |
| --- | --- |
| Qwen_Qwen3-8B-IQ4_XS.gguf | `0f69fe02ca9764c93bcc12ac96509bee53488114d6a7fe47764f80990c28751a` |
| Qwen_Qwen3-8B-Q4_K_L.gguf | `3e59f21097a8102a681b72ea466b7c2389be92605844e5302ec3a9f20841f4f7` |

### Reproduction

```sh
for quant in IQ4_XS Q4_K_L; do
  "$SDK_ROOT/bin/qwen3-8b" --models "$MODEL_DIR" --quant "$quant" \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' \
    --new-tokens 32 --runs 10 --compare --json > "$quant.json"
done
```

The first request includes prompt evaluation, any graph capture and command
recording, all generated tokens and synchronization. Model and context loading
are reported separately. `--runs 10` adds ten requests with the KV cache cleared
and prompt recomputed each time. Time to first token (TTFT) is measured from
the start of a request. The client uses one sequence, a 2,048-token context,
batch 128, microbatch 64, eight CPU threads, FP16 KV, greedy selection,
thinking disabled and natural EOS. A token cap can truncate an answer.

`--compare` runs the baseline and optimized settings in separate processes,
requires 37/37 GPU layer offload and Flash Attention, and checks every token
ID against the same quantization. Different quantizations can select different
tokens. `--baseline` disables both optimizations. Use `--verbose` for placement
and backend logs.

- `NVK_CUDA_GRAPH_PREPARE_ON_LAUNCH=1` prepares reusable kernel groups on
  first launch for flat graphs of at least 64 nodes without allocation nodes.
  Explicit uploads, barriers, validation and node invalidation remain in force.
- `NVK_CUDA_MAPPED_UPLOADS=1` writes pageable weights to a mapped buffer
  when the queue is idle. In-flight and pinned transfers keep their ordering.
- Both modes set `NVK_CUDA_HOST_FALLBACK=1`. A failed allocation in mapped
  VRAM can retry in GPU-addressable host memory. The CLI reports these bytes.
  Layer offload alone does not prove that every buffer resides in VRAM.

## 简体中文

使用 x86_64 sm_86 开发 SDK 和 [v0.2.11 推理 ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.11)。
SDK 提供 CUDA 库和客户端源码，推理包提供匹配的 llama.cpp b12921 主机库、
CUDA Flash Attention 插件和 NVK 渲染库。此路径与 Qwen3-0.6B 的 PyTorch
适配器相互独立。

将 `SDK_ROOT` 和 `QWEN3_GGUF_RUNTIME` 分别设为两个解压目录的绝对路径。
将 `LLAMA_CPP` 指向[指定版本的 llama.cpp](https://github.com/ggml-org/llama.cpp/tree/08dc1cea9e96f2f6fab5ba0dcb29d5f2b802090d)，
保留 `include/llama.h` 和 `ggml/include/` 目录结构。使用 Apple Clang 和 Python
3.9 以上版本，执行上方构建命令。脚本会检查头文件 SHA-256。

将[两份量化权重](https://huggingface.co/bartowski/Qwen_Qwen3-8B-GGUF)放入
`MODEL_DIR`，文件名和校验值见上表。不传 `--models` 时默认读取
`~/Library/Caches/llama.cpp/models`，启动器不会下载模型。

### 复测

```sh
for quant in IQ4_XS Q4_K_L; do
  "$SDK_ROOT/bin/qwen3-8b" --models "$MODEL_DIR" --quant "$quant" \
    --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' \
    --new-tokens 32 --runs 10 --compare --json > "$quant.json"
done
```

首次请求计入预填充、实际发生的图捕获与命令录制、全部输出 token 和同步。
模型及上下文加载时间单列。`--runs 10` 表示首次请求后再测十次，每次均清空
KV 缓存并重新计算提示词。首 token 延迟（TTFT）从本次请求开始计时。固定使用
单序列、2,048 上下文、批量 128、微批量 64、8 个 CPU 线程、FP16 KV 缓存、
贪心解码和自然结束，关闭思考模式。达到生成上限时回答可能被截断。

`--compare` 通过独立进程对比基线和优化模式，要求 37/37 层卸载到 GPU 且开启
Flash Attention，在同一量化版本内逐个核对 token ID。两种量化之间的输出
可以不同。`--baseline` 关闭两项优化，`--verbose` 可查看内存分配和后端日志。

- `NVK_CUDA_GRAPH_PREPARE_ON_LAUNCH=1` 为至少 64 个节点、无子图且不含分配
  节点的图在首次执行时录制可复用的内核组。保留显式上传、屏障、校验及节点更新后的失效处理。
- `NVK_CUDA_MAPPED_UPLOADS=1` 在队列空闲时将普通主机内存中的权重直接写入映射
  缓冲区，保留在途任务和固定页传输的同步顺序。
- 两种模式均设置 `NVK_CUDA_HOST_FALLBACK=1`。映射显存分配失败时，可换用
  GPU 能访问的主机内存。启动器会报告这些字节数。所有层均在 GPU 上执行时，
  仍需查看缓冲区的实际存放位置。
