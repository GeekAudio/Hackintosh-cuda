# Native Qwen3 inference measurements

Use the Darwin CUDA-enabled PyTorch environment described in the
[pretrained-model guide](../../experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md).
Select an unpacked sm_86 SDK, the locally verified Qwen3-0.6B checkpoint at
revision `c1899de289a04d12100db370d81485cdf75e47ca` and the same Python
interpreter for all runs. The baseline uses PyTorch 2.8.0a0+gitba56102 and
Transformers 4.53.3. Run these commands from the repository root.

## 原生 Qwen3 推理测量

按[预训练模型指南](../../experiments/QWEN3-HF-PRETRAINED-ACCEPTANCE.md)
配置支持 CUDA 的 Darwin PyTorch 环境。所有测试使用同一解包的 sm_86 SDK、已在本地
校验的 Qwen3-0.6B 权重和同一个 Python 解释器。基线使用上方指定的模型修订版、
PyTorch 2.8.0a0+gitba56102 和 Transformers 4.53.3。在仓库根目录执行下列命令。

```sh
export NVK_CUDA_SDK="$SDK_ROOT"
export DYLD_LIBRARY_PATH="$SDK_ROOT/bin:$TORCH_RUNTIME_LIBS"
export CUDA_VK_ICD_LIBRARY="$SDK_ROOT/renderer/libvulkan_nouveau.dylib"
export NVK_CUDA_VA_GUARD_RANGE=0x200000000:0x1000000000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
(cd "$SDK_ROOT" && shasum -a 256 -c SHA256SUMS)
(cd "$MODEL_DIR" && shasum -a 256 -c SHA256SUMS)
python3.12 "$SDK_ROOT/tests/pytorch-toolchain/test_qwen3_decode_graph.py" --model "$MODEL_DIR"
python3.12 cuda/tests/inference/qwen3_baseline.py --model "$MODEL_DIR" --out "$RESULTS" --runs 5
python3.12 cuda/tests/inference/check_baseline.py "$RESULTS/report.json"
```

## Measurement rules

Each language uses five independent processes. Each process runs a first request
after model and input transfer, then repeats the full prompt with the uploaded
graph. Both use batch one, FP16 cuDNN GQA, seed 107, greedy decoding, thinking
disabled and natural EOS. Chinese uses 28 prompt tokens and a limit of 32,
English uses 35 and 64. The first-token marker follows the host EOS read,
immediately before KV seeding. First-request timing includes adapter and cache
setup, capture, upload and final synchronization. Input tokenization, model
loading, output text conversion and the separate eager comparison are excluded.
The after-first rate divides the remaining token count by the remaining time,
including capture on the first request.

Each pair must match the unfused eager output, including EOS. A separate
process traces direct launches and kernel counts in submitted graph groups.
Graph preparation records are excluded. Groups are command buffers, not a count
of Vulkan queue submissions. Trace timings never enter the reported medians.
Keep the raw logs local. Compare only like workloads and report other SDK
revisions or GPUs separately.

## 测量规则

每种语言各启动五个独立进程。每个进程在模型和输入完成传输后测量首次请求，再复用已上传的图，
重新处理完整提示词。批量为 1，采用 FP16 cuDNN GQA、种子 107、贪心解码、关闭思考和自然结束。
中文输入 28 个 token，最多生成 32 个。英文输入 35 个，最多生成 64 个。首 token 在主机读取结束标志后、
写入 KV 缓存前计时。首请求包含适配器和缓存初始化、建图、上传和最终同步，排除分词、模型加载、
文本转换及单独的直接执行对照。首 token 后的速度按剩余 token 数和剩余耗时计算，首请求这部分包含建图。

每对输出都要与未融合的直接执行逐 token 一致，包括结束符。另起进程分别统计直接启动的内核和图重放
命令缓冲区中的内核，不计建图记录。命令缓冲区数量与 Vulkan 队列提交次数分开统计。追踪耗时不参与
中位数计算。原始日志仅留本机。不同工作负载、SDK 版本和显卡分别报告。

## RTX 3080 reference / RTX 3080 参考数据

[Fixed token IDs and individual measurements / 固定 token ID 和逐次测量](qwen3-3031378d.json)

| Prompt / 提示 | Graph / 图 | First token / 首 token (ms) | Full / 整请求 (ms) | Full token/s min / median / max | ≥40 | Direct + replayed kernels / 直接与重放内核数 |
|---|---|---:|---:|---:|---:|---:|
| 中文 23 | First / 首次 | 416.25 | 736.45 | 23.67 / 31.23 / 42.69 | 1/5 | 644 + 10,736 |
| 中文 23 | Reuse / 复用 | 55.69 | 270.01 | 50.93 / 85.18 / 109.91 | 5/5 | 638 + 10,736 |
| English 64 | First / 首次 | 352.83 | 1,018.06 | 38.28 / 62.86 / 73.29 | 4/5 | 808 + 30,744 |
| English 64 | Reuse / 复用 | 56.51 | 773.90 | 68.40 / 82.70 / 121.08 | 5/5 | 802 + 30,744 |

Latency columns show medians. The development SDK at `3031378d1047` uses its
bundled NVK renderer on the RTX 3080 10 GB. Each decode step replays eight
groups containing 488 kernels in total. A separate regression checked exact
IDs, logits, scores and 56 KV tensors, including early EOS and prompt changes.

延迟列为中位数。开发版 SDK `3031378d1047` 使用随包 NVK，在 RTX 3080 10 GB 上执行。
每步解码重放八组命令，共 488 个内核。独立回归确认 token ID、logits、分数及 56 个 KV 张量
完全一致，覆盖提前结束和切换提示词。

| SHA-256 | Digest / 摘要 |
|---|---|
| SDK archive / SDK 压缩包 | `7e693fac725b7e09408572212523249940df7c3b0640dd2332faf6c29df7355e` |
| model.safetensors | `f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b` |
