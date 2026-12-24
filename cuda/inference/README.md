# Local LLM inference on Intel macOS

[简体中文](#简体中文)

This package runs local GGUF models through the llama.cpp CUDA backend and
NVK on Intel x86-64 macOS. The installer and launcher select a backend and
kernel set for the detected GPU. RTX 3080, RTX 5080, and both RTX 5060 IDs
use the author’s CUDA patch for NullMoth v3.2 NVK. RTX 5080 and RTX 5060
(`10de:2d05` and `10de:2f06`) share the Blackwell `sm_120` preview.
[NullMoth driver](https://github.com/nullmoth/nvidia-macos-driver) ·
[GPU and workload compatibility](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md)

Use this release for local GGUF inference. Model training, fine-tuning and
training frameworks are outside its support scope.

## CUDA startup and Issue 6 retest

Packages with `early_cuda_va=1` initialize the selected CUDA driver in the
inference process before loading the large ggml CUDA image. This keeps the
64 GiB virtual address reservation at the 8 GiB base. It does not allocate
64 GiB of VRAM. The ordinary, Flash Attention and DSpark backends retain
their original kernels. Set `NVK_INFERENCE_TRACE=1` to print the load order.
Only a separate GPU detection probe can retry a reservation conflict, up to
three attempts on the same profile. Model generation is never replayed.

For the Issue 6 kit, put both ZIPs in a new directory and run the commands
below. Use the original v0.2.10 release ZIP. The script verifies its digest
and creates a separate directory without installing anything. The kit
includes the loader source and its build script. No compiler is needed.

```sh
unzip Hackintosh-cuda-issue6-va1.zip
bash Hackintosh-cuda-issue6-va1/prepare.sh Hackintosh-cuda-v0.2.10.zip
cd Hackintosh-cuda-v0.2.10-va1
bash tools/check-startup.sh 30 > ../startup.log 2>&1
cat ../startup.log
```

Look for 30/30 detections in each mode and 9/9 numerical cases. If the VA
reservation still fails, report whether the error came from a target probe
or before backend loading. Earlier host mappings can still occupy the window.
Keep the guard enabled. A later `VK_ERROR_OUT_OF_DEVICE_MEMORY` during model
loading is a separate allocation failure. To revert, use the original folder.

## Install and run

Download the `Hackintosh-cuda-vX.Y.Z.zip` shown on the GitHub release page.
Compare its SHA-256 with the value in the release notes. In the download
directory, use the actual version in the following commands.

```sh
release='Hackintosh-cuda-vX.Y.Z'
shasum -a 256 "$release.zip"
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
| RTX 4060 Ti | `sm_89` | Native backend built, hardware test pending |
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
[GPU and workload compatibility](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md)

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
[Compatibility results](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-renderer)

## 简体中文

本包在 Intel x86-64 macOS 上通过 llama.cpp CUDA 后端和 NVK 运行本地 GGUF
模型。安装器和启动器会按 GPU 选择后端与内核。RTX 3080、RTX 5080 和 RTX 5060
使用带作者 CUDA 补丁的 NullMoth v3.2 NVK。RTX 5080 与两种 RTX 5060
（`10de:2d05` 和 `10de:2f06`）共用 Blackwell `sm_120` 预览配置。
[NullMoth 驱动](https://github.com/nullmoth/nvidia-macos-driver) ·
[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#简体中文)
模型训练、微调和训练框架不在支持范围内。

### CUDA 启动与 Issue 6 复测

标记为 `early_cuda_va=1` 的包会在推理进程内先初始化选定的 CUDA 驱动，
再加载较大的 ggml CUDA 动态库。虚拟地址窗口仍从 8 GiB 开始，长度为 64 GiB，
不会占用 64 GiB 显存。普通推理、Flash Attention 和 DSpark 保留原有内核。
设置 `NVK_INFERENCE_TRACE=1` 可查看加载顺序。只有独立的显卡检测探针遇到
地址预留冲突时才会重试，同一配置最多尝试三次。不会重复执行模型生成。

使用 Issue 6 测试包时，将两个 ZIP 放进新目录并运行以下命令。
脚本校验 v0.2.10 原版 ZIP 的哈希后创建独立目录，不会执行安装。
包内附带加载器源码和构建脚本，复测无需安装编译器。

```sh
unzip Hackintosh-cuda-issue6-va1.zip
bash Hackintosh-cuda-issue6-va1/prepare.sh Hackintosh-cuda-v0.2.10.zip
cd Hackintosh-cuda-v0.2.10-va1
bash tools/check-startup.sh 30 > ../startup.log 2>&1
cat ../startup.log
```

两种模式的设备检测应各通过 30/30，数值检查应通过 9/9。
更早加载的主机映射仍有可能占用地址窗口。若地址预留失败，请报告错误出现在
显卡探针阶段还是加载后端之前，并保持地址保护开启。加载模型时若出现
`VK_ERROR_OUT_OF_DEVICE_MEMORY`，需要另行检查显存分配。切回原目录即可恢复。

### 安装与运行

从 GitHub Release 下载 `Hackintosh-cuda-vX.Y.Z.zip`，将文件的 SHA-256 与发布说明中
的值核对。在下载目录运行下面的命令，并将 `vX.Y.Z` 替换为实际版本。

```sh
release='Hackintosh-cuda-vX.Y.Z'
shasum -a 256 "$release.zip"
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
| RTX 4060 Ti | `sm_89` | 原生后端已构建，待真机测试 |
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
[显卡与工作负载兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#简体中文)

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
[兼容列表](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/INFERENCE-COMPATIBILITY.md#nullmoth-v32-原版渲染库)。
