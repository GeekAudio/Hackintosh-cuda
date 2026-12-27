# Hackintosh-cuda v0.2.13 · Intel macOS inference preview

[Install and run](#install-and-run) · [RTX 3080 test](#q4_k_l-decode-on-sm_86) · [简体中文](#简体中文)

This package runs local GGUF models through the llama.cpp CUDA backend and
NVK on Intel x86-64 macOS. The installer and launcher select a backend and
kernel set for the detected GPU. RTX 3080, RTX 5080, and both RTX 5060 IDs
use the author’s CUDA patch for NullMoth v3.2 NVK. RTX 5080 and RTX 5060
(`10de:2d05` and `10de:2f06`) share the Blackwell `sm_120` preview.
[NullMoth driver](https://github.com/nullmoth/nvidia-macos-driver) ·
[GPU and workload compatibility](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md)

Use this release for local GGUF inference. Model training, fine-tuning and
training frameworks are outside its support scope.

## Qwen3-8B GGUF preview

### Strict VRAM placement

On the bundled `sm_86` profile, add `--require-vram` to
`./qwen3-8b` to place the input embedding and all other weights on CUDA0.
The driver reserves the 288 MiB FP16 KV buffer before weight loading and
hands it to the matching allocation during context creation. Strict mode
rejects host placement for device buffers. It cannot free memory held by
other applications. Pinned CPU I/O buffers remain separate.

For Q4_K_L check the placement log for 399 tensor overrides, a 5,229.68 MiB
CUDA0 model buffer, 2,048 KV cells, one graph split and `Qwen3 KV: bound`.
Every device allocation should report `placement=local`. A 37/37 offload
message alone does not verify residency. For `sm_89` and `sm_120`, use the regular
commands below without `--require-vram`. Those profiles retain their v0.2.12 components.

The regular Qwen3-8B command works across all three profiles. The CUDA driver prepares
reusable command groups for large flat graphs at first use and can upload
weights directly to mapped memory when idle. Kernel ordering and checks
remain enabled. With host fallback enabled, allocations of 32 MiB or more
temporarily reserve 128 MiB for GPU commands and shaders while choosing
placement. If VRAM is tight, GPU-addressable host memory may be used
and reported in the log. This can reduce generation speed. Set
`NVK_CUDA_HOST_FALLBACK=0` to require the original allocation policy.

Set `MODEL_DIR` to the folder containing
`Qwen_Qwen3-8B-IQ4_XS.gguf` and/or `Qwen_Qwen3-8B-Q4_K_L.gguf`.
Run from the extracted directory. No Python or compiler is required.

```sh
./qwen3-8b --models "$MODEL_DIR" --quant IQ4_XS --prompt 'Explain the phases of the Moon.' --new-tokens 32 --runs 10 --compare
```

Repeat with `--quant Q4_K_L`. The first request includes prefill and graph
preparation. Loading is separate. Each repeated request clears the KV cache.
`--compare` runs a baseline and the optimized mode in separate processes and
checks all token IDs for the same weight file. Different quantizations can
produce different answers. Remove `--compare` and `--runs 10` for a single
request. Use `--baseline` to disable the optimized path. For `llama-infer`
and `llama-infer-fast`, set `NVK_CUDA_GRAPH_PREPARE_ON_LAUNCH=0` and
`NVK_CUDA_MAPPED_UPLOADS=0` for the same control.

### Q4_K_L decode on sm_86

The ZIP includes `q4k_mmv.sm_86.cubin` and `qwen3_projection.sm_86.cubin`
under `targets/sm_86/cuda/kernels/inference/`. The launcher uses them for optimized Q4_K_L runs
in strict VRAM mode. The driver checks
the image digest, original b12921 module identities and launch layouts.
Unmatched matrix shapes use the original kernel. Other profiles and baseline
runs use the standard path.

```sh
./qwen3-8b --require-vram --models "$MODEL_DIR" --quant Q4_K_L --prompt 'Explain the phases of the Moon.' --new-tokens 192 --runs 10 --compare
```

For a speed test, omit `--compare` and use `--runs 20`. The client clears KV
for every request. Check for `sm_86 projections and GPU greedy selection enabled`.
If the local allocation fails, free VRAM before retrying. Omitting `--require-vram`
allows the standard path to use host memory and changes the test conditions.

The launcher separates prefill and decode graphs and defaults to submitting
up to 16 queued operations at a time. An explicit `NVK_CUDA_SUBMIT_BATCH`
takes precedence. The strict sm_86 Q4_K_L launcher defaults to
`GGML_CUDA_GRAPH_CHUNK_SIZE=0`, so ggml captures the full graph in one piece.
Set it to `512` to compare with the original ggml chunking. The driver
still records bounded command groups and submits the host visibility
barrier on every batch. A completed batch fence becomes reusable only
after all pending waiters release it.

For a 151,936-token vocabulary the projection image enables Q6_K down
projection, Q8_0 output projection and greedy selection on the GPU.
The client requests only the last position and reads back its token ID.
Ties keep the lowest ID. Without the projection image the Q4_K client
scans logits on the host. Both paths clear KV and reprocess the entire
prompt at batch size 128 and microbatch size 64.

The b12921 single-output profile reserves the 13.25 MiB compute workspace
and three prefill scratch buffers alongside KV before loading the weights.
It rechecks the local memory budget before submitting the first graph. A
profile without enough VRAM can fail to start even on a 10 GiB card. The
client prepares the common CUDA modules while reading the model, without
running a prompt. Set `NVK_QWEN_PRELOAD=0` to use lazy registration instead.

The graph cache separates the prefill blocks and the padded KV lengths
used in decoding. It stores commands only. Compatible adjacent operations
share a dispatch for K/V projection, RMS normalization with quantization,
or attention partition merging with quantization. Both original outputs
remain available where required. Changing any participating node invalidates
the corresponding group. Report the first request separately, count every
subsequent request and check the minimum alongside the median.

The specialized path shares activation loads between the gate and up projections.
It reuses a Q8_1 row only when the inputs match and intervening writes cannot
overlap its source or destination. Command groups can hold 128 logical nodes.
Copies, disabled nodes and child graphs still end a group. Each executed
kernel retains its synchronization barrier. The reported rate includes
prefill. Measure decode alone as `(generated tokens - 1) / (duration - TTFT)`.

The following developer checks use the [v0.2.13 source tree](https://github.com/GeekAudio/Hackintosh-cuda/tree/v0.2.13/cuda/tests/ggml-graph).
For a differential test, set `CUDA_VK_ICD_LIBRARY` to the profile renderer
and run `cuda/tests/ggml-graph/test-q4k-mmv.sh "$CUDA_LIBRARY_DIR" "$FA_PLUGIN"`
from the repository root. Supply the new driver library directory and the
matching sm_86 `libggml-cuda-fa.so`. The test checks FP32 bits and dispatch
counts across five supported shapes and one fallback shape.

Use `cuda/tests/ggml-graph/test-qwen3-projection.sh "$CUDA_LIBRARY_DIR" "$FA_PLUGIN"`
for the additional GPU projections, selection and fusion checks. This also
compares the original and fused Q8_1 buffers byte for byte, including the
attention scratch reuse case. The optional file is specific to sm_86.

## CUDA startup in v0.2.13

The full release ZIP includes the startup checks and retry logic.
On all three profiles, the regular `./llama-infer` completion entry and
`./qwen3-8b` reserve the full 64 GiB of virtual address space at the 8 GiB base before
model or backend initialization. This does not allocate 64 GiB of VRAM.
Only a fixed-address collision at that entry permits up to two re-execs.
An already-started model is never replayed. A persistent conflict fails
without relaxing the guard. The separate GPU probe can also retry before a
model runs. Speculative executables retain their previous startup path. No sm_75 binary is included.

After extraction, run `bash tools/check-startup.sh 30` for separate ordinary
and Flash Attention startup counts plus nine numerical checks. These are
not generation runs. If reporting a failure, include the selected GPU profile,
the startup summary and whether an actual generation completed.
[RTX 3060 results](https://github.com/GeekAudio/Hackintosh-cuda/issues/6#issuecomment-8029906385).

## Install and run

Download the ZIP and its `.sha256` file from the [v0.2.13 prerelease](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.13). Run these commands from the download directory.

```sh
release='Hackintosh-cuda-v0.2.13'
shasum -a 256 -c "$release.zip.sha256"
unzip "$release.zip"
cd "$release"
bash ./install.sh
```

The installer checks package integrity, detects the CUDA target, and runs
a native vector test on that GPU. On Ada it also checks the Q4_K module import.
It installs a version under your Library directory and activates it after
validation. The NVIDIA driver and OpenCore require separate installation.

```sh
runner="$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference/current/llama-infer"
"$runner" --list-devices
"$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" -ngl 37 -t 4 -c 256 -b 1 -ub 1 \
    --temp 0 --no-conversation -n 20 -p 'The capital of France is'
```

Look for `CUDA0` and the GPU layer-offload count. To recheck the active release,
run `bash ./install.sh --check`. To activate a previously installed version,
run `bash ./install.sh --rollback vX.Y.Z` with its actual version. The ZIP
contains the installer, the payload's checksum manifest, and
`tools/extract-cubin.py` for GPU compatibility diagnostics.

## GPU Flash Attention

The multi-GPU Flash Attention test package uses the same arguments on every
card. The launcher probes the GPU and selects its bundled NVK renderer and
CUDA backend. For 128-wide heads with padded FP16 K/V, the backend selects
the native vector kernel for prefill and decode.

| GPU | Profile | Verification |
| --- | --- | --- |
| RTX 3080 | `sm_86` | GPU operation and Qwen3-8B inference tested |
| RTX 4060 Ti / 4060 Laptop | `sm_89` | Native backend built, hardware test pending |
| RTX 5060 and RTX 5080 | `sm_120` | Shared native backend built, hardware test pending on each card |

From the extracted test package, run the GPU numerical check and then the
same Qwen3-8B inference command on each card:

```sh
bash ./tools/check-flash-attention.sh
./llama-infer -m "$QWEN_GGUF" -ngl 37 -c 2048 -b 128 -ub 64 \
    -fa on -ctk f16 -ctv f16 --temp 0 --seed 42 -n 64 --no-conversation \
    -p 'Explain why the phases of the Moon change.'
```

Set `QWEN_GGUF` to a local Qwen3-8B IQ4_XS or Q4_K_L GGUF. The first command
prints the selected GPU and compares 9 GPU results with a CPU reference.
For the model test, check for `offloaded 37/37 layers to GPU`, enabled
Flash Attention and a graph with two splits. The same Flash Attention
arguments work with `llama-infer-fast`.

## Fast inference and model downloads

All packaged GPUs use the same launch command and default settings. The
launcher selects the CUDA backend for the detected GPU. When you pass a
matching draft GGUF with `-md`, it uses DSpark with Flash Attention and
n-gram lookup. Run without `-md` to use n-gram lookup with the main model.
The DSpark defaults are `-c 1024 -b 128 -ub 32` on every GPU. You can
override them to fit the model and available VRAM.

```sh
models="$HOME/Models/Qwen3-8B"
bash ./get-models.sh "$models"
./llama-infer-fast -m "$models/Qwen3-8B-Q4_K_M.gguf" \
    -md "$models/Qwen3-8B-DSpark-Q4_0.gguf" \
    -p 'Explain how a CPU cache works.' -n 128
```

Run these commands from the extracted ZIP or the installed version directory.
The default download checks the pinned Qwen3-8B and DSpark GGUF SHA-256 values,
then uses the bundled `llama-quantize` to prepare the Q4_0 draft file. To
fetch a different public GGUF using its Hugging Face LFS checksum, use
`bash ./get-models.sh --hf OWNER/REPO FILE.gguf [directory]`.

Each profile includes a Flash Attention-enabled DSpark backend with the
same kernel fallback for the supported 128-wide FP16 attention path.
See the compatibility list for GPU test results and use a matching draft for
the target model.
[GPU and workload compatibility](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md)

## Ampere and Blackwell options

The Ampere and Blackwell profiles batch CUDA submits, stage downloads in cached host
memory, and enable the renderer's dependent launch chain. These options
apply to the renderer and runtime bundled for `sm_86` and `sm_120`.

| Setting | Effect |
| --- | --- |
| `NVK_CUDA_SHARED_OPTIN=101376` | Expose up to 99 KiB of opt-in shared memory per block with the bundled renderer. |
| `NVK_CUDA_VK_DEBUG=1` or `2` | Print Vulkan renderer diagnostics. Use `2` for informational messages. |
| `NVK_CUDA_DUMP_REJECTED=<directory>` | Save rejected cubins in an existing directory. |
| `NVK_CUDA_TRACE=1`, `NVK_CUDA_KERNEL_PROFILE=1` | Log rejected launch requests or report per-kernel GPU timing at exit, respectively. |
| `NVK_CUBIN_GDQ=0` | Use the renderer's previous launch path. |
| `NVK_HUGEPAGE=1` | Opt in to 2 MiB pages for eligible VRAM buffers. |

For a performance comparison, set one of these switches at a time.
`NVK_CUDA_SUBMIT_BATCH=1`, `NVK_CUDA_KERNEL_HOST_BARRIERS=1`,
`NVK_CUDA_KERNEL_PRE_BARRIER=1`, `NVK_CUDA_STAGED_SMALL_UPLOADS=1`,
`NVK_CUDA_DIRECT_DOWNLOAD=1`, `NVK_CUBLAS_BATCHED_UNTILED=1`, and
`NVK_LOCAL_MAP_SYSMEM=1` restore the corresponding earlier behavior.
`NVK_CUDA_DEFAULT_MAXNTID=0` is a build-time option.
`NVK_CUDA_NC_ENTRIES` is an experimental build-time regex for applying
non-coherent read-only loads to selected kernels. The release leaves it unset.
Leave
`NVK_CUDA_DEBUG_NO_KERNEL_BARRIER` unset for inference because it disables
ordering between dependent kernels.

The regular launcher also accepts speculative decoding flags through the
bundled llama.cpp CLI. Pass `--spec-type draft-dspark -md /path/to/drafter.gguf`
with the main model to select the same DSpark backend.

## Use the original NullMoth NVK

Set `CUDA_VK_ICD_LIBRARY` when calling `llama-infer` to use a specific NVK
dylib for device detection and inference. Pass the absolute path to the
installed renderer or to the dylib extracted from the upstream release.
Use a launcher that supports this override.

```sh
renderer=/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib
CUDA_VK_ICD_LIBRARY="$renderer" "$runner" --list-devices
CUDA_VK_ICD_LIBRARY="$renderer" "$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" \
    -ngl 37 -t 4 -c 256 -b 1 -ub 1 --temp 0 --no-conversation -n 20 \
    -p 'The capital of France is'
```

See the RTX 3080 comparison using the official NullMoth v3.2 renderer.
[Compatibility results](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer)

## 简体中文

[安装与运行](#安装与运行) · [RTX 3080 复测](#sm_86-上的-q4_k_l-解码)

本包在 Intel x86-64 macOS 上通过 llama.cpp CUDA 后端和 NVK 运行本地 GGUF
模型。安装器和启动器会按 GPU 选择后端与内核。RTX 3080、RTX 5080 和 RTX 5060
使用带作者 CUDA 补丁的 NullMoth v3.2 NVK。RTX 5080 与两种 RTX 5060
（`10de:2d05` 和 `10de:2f06`）共用 Blackwell `sm_120` 预览配置。
[NullMoth 驱动](https://github.com/nullmoth/nvidia-macos-driver) ·
[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md#简体中文)
模型训练、微调和训练框架不在支持范围内。

### Qwen3-8B GGUF 预发布

#### 严格显存模式

在随包提供的 `sm_86` 配置上，可为 `./qwen3-8b` 添加 `--require-vram`，把输入词嵌入和
其他全部权重都放在 CUDA0。驱动在加载权重前预留 288 MiB FP16 KV 缓存，并在
创建上下文时将其交给对应的分配请求。严格模式禁止设备缓冲区回退至主机内存，
无法释放其他应用占用的显存。固定页 CPU 输入输出缓冲区仍独立存在。

Q4_K_L 的日志应显示 399 个张量放入 CUDA0、5,229.68 MiB 的 CUDA0 模型缓冲区、
2,048 个 KV 位置、单段计算图和 `Qwen3 KV: bound`。每个设备分配均应显示
`placement=local`。仅看到 37/37 层卸载无法证明实际驻留位置。
`sm_89` 和 `sm_120` 沿用 v0.2.12 的组件，请使用下方常规命令并省略 `--require-vram`。

三个显卡配置均支持常规 Qwen3-8B 命令。运行库在大型无子图计算图首次执行时录制可复用的
命令组，并在队列空闲时直接向可映射显存上传权重。保留内核执行顺序和校验。
启用主机内存回退时，为不小于 32 MiB 的设备缓冲区选择存放位置时会临时留出
128 MiB 显存，以便后续提交 GPU 命令和加载着色器。
若显存不足，运行库可改用 GPU 可访问的主机内存，并输出日志。这可能降低
生成速度。设置 `NVK_CUDA_HOST_FALLBACK=0` 可恢复原分配策略。

将 `MODEL_DIR` 指向存放 `Qwen_Qwen3-8B-IQ4_XS.gguf` 或
`Qwen_Qwen3-8B-Q4_K_L.gguf` 的目录。在解压目录执行，无需安装 Python 或编译器。

```sh
./qwen3-8b --models "$MODEL_DIR" --quant IQ4_XS --prompt '请用中文写一句完整的话，说明为什么天空看起来是蓝色的。' --new-tokens 32 --runs 10 --compare
```

再将量化类型换成 `--quant Q4_K_L` 复测。首次请求包含预填充和建图，加载时间单列。
每轮重新清空 KV 缓存。`--compare` 通过两个独立进程对比同一份权重在基线和
优化模式下的所有 token ID。不同量化版本的回答可能不同。单次生成时可去掉
`--compare` 和 `--runs 10`。使用 `--baseline` 关闭优化路径。对于 `llama-infer`
和 `llama-infer-fast`，设置 `NVK_CUDA_GRAPH_PREPARE_ON_LAUNCH=0` 和
`NVK_CUDA_MAPPED_UPLOADS=0` 可做相同对照。

#### sm_86 上的 Q4_K_L 解码

ZIP 中的 `targets/sm_86/cuda/kernels/inference/` 已包含 `q4k_mmv.sm_86.cubin`
和 `qwen3_projection.sm_86.cubin`。严格显存模式下，启动器会在
Q4_K_L 优化推理时选择这些文件。驱动会校验文件摘要、原始 b12921 模块和启动参数布局。
不匹配的矩阵形状沿用原内核。其他显卡配置和基线测试沿用标准路径。

```sh
./qwen3-8b --require-vram --models "$MODEL_DIR" --quant Q4_K_L --prompt '请解释月相变化的原因。' --new-tokens 192 --runs 10 --compare
```

测试速度时省略 `--compare` 并设置 `--runs 20`。每次请求都清空 KV。
检查日志中是否显示 `sm_86 projections and GPU greedy selection enabled`。
本地分配失败时请释放显存后再试。省略 `--require-vram` 会切换到允许使用主机内存的
常规路径，测试条件也会改变。

启动器为预填充和解码分别
保存计算图，默认每次最多提交 16 项排队操作。用户设置的 `NVK_CUDA_SUBMIT_BATCH`
优先。sm_86 的 Q4_K_L 严格显存模式默认设置 `GGML_CUDA_GRAPH_CHUNK_SIZE=0`，
让 ggml 一次捕获完整计算图。设为 `512` 可以对照原来的分块方式。驱动仍按大小
受限的命令组录制，每批提交都保留主机可见性屏障。批次完成且所有等待线程释放
引用后，驱动才会复用该批次的同步栅栏。

当词表大小为 151,936 时，投影内核文件会启用 GPU 上的 Q6_K 下投影、Q8_0 输出投影
和贪心采样。客户端只请求最后一个位置的输出，回传选中的 token ID。遇到并列最大值时
保留最小 ID。未安装投影内核文件时，Q4_K 客户端在主机上扫描 logits。两种方式每次都
清空 KV 并重新处理完整提示词，批大小为 128，微批大小为 64。

b12921 单输出配置在加载权重前一并预留 KV、13.25 MiB 计算工作区和三块预填充临时缓冲区，
并在提交首张计算图前复查显存预算。即使显卡有 10 GiB 显存，剩余空间不足时仍可能无法
启动。客户端在读取模型时并行准备常用 CUDA 模块，不会提前执行提示词。
设置 `NVK_QWEN_PRELOAD=0` 可以切换回按需加载。

计算图按预填充块和解码时对齐后的 KV 长度分别缓存，只保留命令。满足条件时，
K/V 投影、RMS 归一化与量化、注意力分块合并与量化各自合并为一次调度。仍会写出
后续操作需要的原始结果。修改任意参与合并的节点都会使对应的命令组失效。首次请求
单独统计，热请求保留之后的全部样本，同时检查中位数和最低速度。

专用内核让门控投影和升维投影共享激活值读取。仅当输入一致、期间的写入不会覆盖
源数据和目标数据时，才复用 Q8_1 量化行。每组最多容纳 128 个逻辑节点，遇到拷贝、
禁用节点或子图仍会分组。每个实际执行的内核保留同步屏障。启动器显示的速度包含
预填充。纯解码速度按 `（生成 token 数 − 1）/（总秒数 − 首 token 秒数）` 计算。

以下开发者测试需要 [v0.2.13 源码](https://github.com/GeekAudio/Hackintosh-cuda/tree/v0.2.13/cuda/tests/ggml-graph)。
做差分测试时，将 `CUDA_VK_ICD_LIBRARY` 指向该配置的渲染库，在仓库根目录运行
`cuda/tests/ggml-graph/test-q4k-mmv.sh "$CUDA_LIBRARY_DIR" "$FA_PLUGIN"`。
两个参数分别是新驱动库目录和匹配的 sm_86 `libggml-cuda-fa.so` 文件。
测试会逐位比对 FP32 结果并检查内核调用次数，覆盖五种支持的形状和一种回退形状。

运行 `cuda/tests/ggml-graph/test-qwen3-projection.sh "$CUDA_LIBRARY_DIR" "$FA_PLUGIN"`
可进一步验证 GPU 投影、采样和融合路径。测试会逐字节比对原始和融合后的 Q8_1
缓冲区，包含注意力计算复用临时缓冲区的情况。新增的可选内核文件仅适用于 sm_86。

### v0.2.13 的 CUDA 启动

下载完整预发布 ZIP，无需额外覆盖包或外部重试脚本。三个配置的普通
`./llama-infer` 入口（包括 `-fa on`）和 `./qwen3-8b` 都在模型和后端初始化前完整保留从
8 GiB 起的 64 GiB 虚拟地址窗口，不是分配 64 GiB 显存。仅该入口固定地址冲突
可重新执行，最多两次；仍冲突则退出，不放宽保护，也不重新运行已开始的推理。
独立显卡探测可以在推理前单独重试。推测解码保留原来的启动路径，
发布包不含 sm_75 二进制。

解压后运行 `bash tools/check-startup.sh 30`，可分别查看普通/FA 启动成功数以及
9 项 FA 数值校验；启动次数不等于完成推理次数。
[RTX 3060 社区原机实测](https://github.com/GeekAudio/Hackintosh-cuda/issues/6#issuecomment-8029906385)。

### 安装与运行

在 [v0.2.13 预发布页](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.13) 下载 ZIP 和对应的 `.sha256` 校验文件，在下载目录中运行以下命令。

```sh
release='Hackintosh-cuda-v0.2.13'
shasum -a 256 -c "$release.zip.sha256"
unzip "$release.zip"
cd "$release"
bash ./install.sh
```

安装器会校验包内文件、检测 CUDA 目标并在选中的显卡上运行向量测试。Ada 另检查 Q4_K 模块导入。安装器将对应版本安装到用户的
Library 目录，验证通过后再激活。NVIDIA 驱动和 OpenCore 需单独安装。

```sh
runner="$HOME/Library/Application Support/GeekAudio/Hackintosh-cuda-Inference/current/llama-infer"
"$runner" --list-devices
"$runner" -m "/path/to/Qwen3-8B-Q4_K_M.gguf" -ngl 37 -t 4 -c 256 -b 1 -ub 1 \
    --temp 0 --no-conversation -n 20 -p 'The capital of France is'
```

查看日志中的 `CUDA0` 和 GPU 卸载层数。用 `bash ./install.sh --check` 可以复查当前版本，
用 `bash ./install.sh --rollback vX.Y.Z` 可以激活已安装的旧版本，需填写实际版本号。
ZIP 包内包含安装脚本、文件校验清单和用于显卡兼容检查的 `tools/extract-cubin.py`。

### GPU Flash Attention

多显卡 Flash Attention 测试包在各显卡上使用相同参数。启动器探测显卡并选择随包
NVK 渲染库与 CUDA 后端。对 128 维注意力头和已填充对齐的 FP16 K/V，后端在预填充和
生成阶段使用对应架构的原生 VEC 内核。

| 显卡 | 配置 | 验证状态 |
| --- | --- | --- |
| RTX 3080 | `sm_86` | 已验证 GPU 算子和 Qwen3-8B 推理 |
| RTX 4060 Ti / 4060 Laptop | `sm_89` | 原生后端已构建，待真机测试 |
| RTX 5060、RTX 5080 | `sm_120` | 共用原生后端已构建，待两张卡分别真机测试 |

在解压后的测试包目录运行 GPU 数值检查，再用同一条命令测试 Qwen3-8B：

```sh
bash ./tools/check-flash-attention.sh
./llama-infer -m "$QWEN_GGUF" -ngl 37 -c 2048 -b 128 -ub 64 \
    -fa on -ctk f16 -ctv f16 --temp 0 --seed 42 -n 64 --no-conversation \
    -p 'Explain why the phases of the Moon change.'
```

把 `QWEN_GGUF` 设为本地的 Qwen3-8B IQ4_XS 或 Q4_K_L GGUF 路径。第一条命令
会输出选中的 GPU，并将 9 组 GPU 结果与 CPU 参考值对照。模型测试应显示
`offloaded 37/37 layers to GPU`、Flash Attention 已启用、计算图分成 2 段。
`llama-infer-fast` 使用相同的 Flash Attention 参数。

### 快速推理与模型下载

所有随包支持的显卡使用同一套命令和默认参数。启动器会按显卡选择 CUDA 后端。
通过 `-md` 传入匹配的草稿 GGUF，启用 DSpark、Flash Attention 和 n-gram 查找。
省略 `-md` 时，仅使用主模型的 n-gram 查找。
DSpark 在所有显卡上默认使用 `-c 1024 -b 128 -ub 32`。可按模型和可用显存调整参数。

```sh
models="$HOME/Models/Qwen3-8B"
bash ./get-models.sh "$models"
./llama-infer-fast -m "$models/Qwen3-8B-Q4_K_M.gguf" \
    -md "$models/Qwen3-8B-DSpark-Q4_0.gguf" \
    -p '解释 CPU 缓存的作用。' -n 128
```

请在 ZIP 解压目录或已安装版本的目录下运行。下载脚本会核对固定版本的 Qwen3-8B
和 DSpark GGUF 的 SHA-256，再调用随包的 `llama-quantize` 生成 Q4_0 草稿文件。
下载其他公开 GGUF 时，使用 `bash ./get-models.sh --hf OWNER/REPO FILE.gguf [目录]`，
脚本按 Hugging Face 提供的 LFS 哈希校验。

各配置随包提供启用 Flash Attention 的 DSpark 后端，对支持的 128 宽 FP16 注意力
使用同一套内核回退逻辑。请为主模型选用匹配的草稿文件，并参考各卡的验证记录。
[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md#简体中文)

### Ampere 和 Blackwell 运行选项

Ampere 和 Blackwell 配置会合批提交 CUDA 操作，使用可缓存主机内存暂存 GPU 下载，
并通过 NVK 串接有依赖的内核。以下选项适用于随包的 `sm_86` 和 `sm_120` 运行库与渲染器。

| 设置 | 作用 |
| --- | --- |
| `NVK_CUDA_SHARED_OPTIN=101376` | 使用随包渲染器时，允许每个线程块申请最多 99 KiB 共享内存。 |
| `NVK_CUDA_VK_DEBUG=1` 或 `2` | 输出 Vulkan 渲染器诊断信息。设为 `2` 时也输出提示信息。 |
| `NVK_CUDA_DUMP_REJECTED=<目录>` | 将被拒绝的 cubin 保存到已有目录。 |
| `NVK_CUDA_TRACE=1`、`NVK_CUDA_KERNEL_PROFILE=1` | 分别记录被拒绝的启动请求、在退出时汇总各内核的 GPU 用时。 |
| `NVK_CUBIN_GDQ=0` | 切换回渲染器先前的内核启动方式。 |
| `NVK_HUGEPAGE=1` | 为符合条件的显存缓冲区启用 2 MiB 大页。 |

做性能对照时可逐项设置 `NVK_CUDA_SUBMIT_BATCH=1`、
`NVK_CUDA_KERNEL_HOST_BARRIERS=1`、`NVK_CUDA_KERNEL_PRE_BARRIER=1`、
`NVK_CUDA_STAGED_SMALL_UPLOADS=1`、`NVK_CUDA_DIRECT_DOWNLOAD=1`、
`NVK_CUBLAS_BATCHED_UNTILED=1` 和 `NVK_LOCAL_MAP_SYSMEM=1`。
`NVK_CUDA_DEFAULT_MAXNTID=0` 是编译开关。`NVK_CUDA_NC_ENTRIES` 是实验性
编译选项，用正则表达式选取内核并启用非一致性只读加载。发布包默认关闭此项。
运行推理时请保持
`NVK_CUDA_DEBUG_NO_KERNEL_BARRIER` 未设置，它会关闭依赖内核之间的顺序保证。

常规启动器也通过随包的 llama.cpp CLI 接收投机解码选项。在主模型参数后加入
`--spec-type draft-dspark -md /path/to/drafter.gguf`，会选择相同的 DSpark 后端。

### 使用 NullMoth 原版 NVK

运行支持此选项的 `llama-infer` 时，设置 `CUDA_VK_ICD_LIBRARY`，让显卡探测和
推理使用同一套 NVK。填写系统已安装的渲染库绝对路径，或填写从官方发布包解压出的
dylib 绝对路径。使用[上方命令](#use-the-original-nullmoth-nvk)执行设备检查和推理。
RTX 3080 上的 NullMoth v3.2 原版 NVK 对照结果见
[兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/v0.2.13/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库)。
