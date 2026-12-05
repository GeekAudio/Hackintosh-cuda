# RTX 5060 warmup test kit

This kit tests a candidate NVK renderer on the RTX 5060 (`sm_120`) against the
published [Hackintosh-cuda v0.2.3 package](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3).
It can optionally replace that package's `sm_120` llama.cpp CUDA plugin in a
private test copy. The published ZIP and its extracted directory remain intact.
The kit runs from the private copy without installing it.

The v2 kit adds a Blackwell Driver API library for CUDA shared-memory opt-in.
On RTX 5060, the first kit passed the original FP16 module import and the
vector test. Both Qwen3-8B runs reached Softmax in warmup and stopped at
`cudaFuncSetAttribute`. v2 caps the opt-in value at the NVK workgroup limit.
Its probe checks that the Driver and Runtime report the same value before
running both model cases.

The v2 hardware run passed the opt-in probe. Softmax then hit the per-kernel
limit because 1,024 bytes of static shared memory left 48,128 bytes for dynamic
allocation. The v3 backend uses each Softmax kernel's available space and
keeps the CUDA Driver's original bounds checks.

v4 retains the v3 backend. Its Driver accepts standard ELF section counts
above 4,096, and cuBLAS reads binary16 host scales for FP16-input,
FP16-output GEMM with `CUBLAS_COMPUTE_16F`. The kit adds a memory-import
test and a numerical batched GEMM check.

v5 uses the original NullMoth v3.2 renderer. The CUDA Driver retains the
native SASS section indices and omits the independent trailing Mercury
sections from the copy submitted to NVK. The FP16 fixture fits the upstream
4,096-section limit with 3,178 native sections. [NullMoth v3.2](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2)

The package builder pins the base ZIP SHA-256 to
`b797e4ca3791624e2741943ccbe45d50da3d0792bc080b4417bf391030203c9d` and verifies
the base payload checksums. It derives the fixture from the original v0.2.3
`sm_120` plugin at offset `0x19003d0`. The 10,003,928-byte module has SHA-256
`bc8f1f9713eb1b27631ec4d5b5481a066fc14ae9a828884c72c9e4586ffa6d45`.
The module import probe resolves the original FP16 entry
`_ZL13mul_mat_vec_fI6__halffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSB_iiiSB_iiii`.
v4 and v5 include the six program headers immediately following the earlier fixture,
bringing the full module to 10,004,264 bytes with SHA-256
`50f43840c69ff9e50f7dc007f29fa703bf9587c13773e29407ff37286e163971`.

## Create the overlay ZIP

Use a candidate renderer built from the stated source revision with the section
limit patch. The optional backend must be the `sm_120` llama.cpp plugin built
from the RTX 5060 no-device-vprintf variant. The packager records both input and
packaged hashes. It ad-hoc signs a staged copy only when the supplied dylib does
not already pass strict code-signature verification.

```sh
base="$HOME/Downloads/Hackintosh-cuda-v0.2.3.zip"
renderer="/path/to/candidate/libvulkan_nouveau.dylib"
backend="/path/to/candidate/libggml-cuda.dylib"
output="$HOME/Downloads/rtx5060-warmup-test"

bash ./cuda/inference/package-rtx5060-warmup-test.sh \
  --base-zip "$base" \
  --renderer "$renderer" \
  --renderer-revision 454e5523744ac9f42ba4b4e62d1f5b57e8349a3c \
  --renderer-patch "6fbaddc219274488446c4d5a78a37108497cf67f plus source patch" \
  --backend "$backend" \
  --backend-revision 0a10cc333aa19abaa4276fbabb6f7862304f04e8 \
  --backend-note "sm_120 no-device-vprintf build with 78 rebuilt objects" \
  --output-dir "$output"
```

Add `--driver /path/to/libcuda_nvk.dylib --driver-revision <revision>` to
build v2. The Driver library uses `KERNEL_SM=120` and the v0.2.3 runtime
source with the updated `device_info.c` and `device_target.h`.
For v3, use the Softmax-aware backend built with
`NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT=ON` and add `--kit-revision 3`.
For v4, build and sign both `libcuda_nvk.dylib` and `libcublas_nvk.dylib`
with `KERNEL_SM=120`, using the v0.2.3 runtime and the v4 source changes.
Keep the v3 backend and pass `--kit-revision 4 --cublas /path/to/libcublas_nvk.dylib --cublas-revision <revision>`
alongside the Driver and backend options. For v5 use the updated Driver, the v4
cuBLAS and Softmax backend, and the original NullMoth v3.2 dylib. Pass
`--kit-revision 5 --renderer-patch none` with the renderer's source revision,
and `--renderer-license` with its `LICENSE.txt` from the official archive.
The runner applies these overlays to the private test copy.
`source/nvk-large-cubin-sections.patch` and `COMPONENTS.txt`
record the renderer source change and input hashes. The package builder does
not publish or change v0.2.3.

## Run on RTX 5060

Extract the published v0.2.3 ZIP and this overlay ZIP. Prepare a Qwen3-8B
Q4_K_M GGUF model with enough free disk space for temporary copies and logs.
Run the command from the extracted test-kit directory:

```sh
bash ./scripts/run-rtx5060-warmup-test.sh \
  --base-dir "/path/to/Hackintosh-cuda-v0.2.3" \
  --model "/path/to/Qwen3-8B-Q4_K_M.gguf"
```

The runner checks Intel x86_64 macOS, verifies the pinned base and overlay manifests, and
requires the selected device to identify as an RTX 5060 with compute capability
12.0. It copies v0.2.3 to a new results directory, applies the candidate
plugin there, then sets `CUDA_VK_ICD_LIBRARY` to the candidate renderer in the
test kit for each process. It does not install a package or write to the global
inference directory. The original base checksums are checked again after all
tests.

Pass `--renderer "/path/to/libvulkan_nouveau.dylib"` to compare a different
NVK build with the same overlay. Return `RENDERER.txt` with the results so the
comparison uses the exact renderer SHA-256.

The runner records each command and its output in a new results directory. It
continues after individual test failures so the import probe, vector control,
and both model configurations each produce a log. The Qwen runs keep model
warmup enabled:

1. Import the FP16 MMV cubin and resolve its entry point. v4 and v5 also import it
   from memory through `cuModuleLoadDataEx`.
2. Run the `sm_120` vector control. v2 and later check shared-memory attributes.
   v4 and v5 check batched GEMM results against a CPU reference, including
   FP16 host scales and FP16 output.
3. Run Qwen3-8B with warmup enabled, `-c 256 -b 1 -ub 1 -n 20 --offline -lv 4`.
4. Run Qwen3-8B again with `-b 64 -ub 8`.
   Both logs must show 37/37 GPU layers, a warmup marker, and at least one
   decode run. Read the generated text to verify the answer.

Add `--batch-boundary` to run the same geography prompt with `-b 64 -ub 16`
and `-b 64 -ub 17`. Compare the answers and return both logs, even if both
processes exit successfully. The expected region is Île-de-France.
For command and package checks without starting CUDA, add `--dry-run`. Share
`COMPONENTS.txt`, `target-probe.log`, `original-mmvf-module-import.log`,
`sm120-vector-control.log`, both `qwen3-warmup-*.log` files, and
`sm120-shared-memory.log` for v2 or later. Include
`original-mmvf-module-import-memory.log` and `sm120-cublas-batched.log` for v4 or v5.

## 简体中文

此测试包用于在 RTX 5060（`sm_120`）上验证候选 NVK 渲染器，基线为已发布的
[Hackintosh-cuda v0.2.3](https://github.com/GeekAudio/Hackintosh-cuda/releases/tag/v0.2.3)。
可选地替换临时测试副本中的 `sm_120` llama.cpp CUDA 插件。脚本会保留原发布 ZIP
和解压目录，直接在临时副本中运行。

v2 加入支持 Blackwell 动态共享内存 opt-in 的 CUDA Driver API 库。RTX 5060
在第一版测试包上已通过原始 FP16 模块导入和向量对照。两档 Qwen3-8B 测试
均在预热的 Softmax `cudaFuncSetAttribute` 调用处中止。v2 会先核对 Driver
和 Runtime 的共享内存属性，再跑两档模型测试。

v2 真机复测的 opt-in 探针已通过。Softmax 内核的 1,024 字节静态共享内存
将动态空间限制为 48,128 字节。v3 后端按内核核算空间，并沿用 CUDA Driver
的边界检查。

v4 沿用 v3 后端。CUDA Driver 接受节数超过 4,096 的标准 ELF 模块。
对于 FP16 输入和输出的 `CUBLAS_COMPUTE_16F` GEMM，cuBLAS 按 16 位读取
主机侧缩放系数。测试包增加了内存导入和批量 GEMM 数值检查。

v5 使用 NullMoth v3.2 原版渲染库。CUDA Driver 送入 NVK 的副本沿用原生 SASS
节索引，只省略尾部独立的 Mercury 元数据节。FP16 测试镜像以 3,178 个原生节满足
上游 4,096 个节的限制。[NullMoth v3.2](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.2)

打包器锁定 v0.2.3 ZIP 的 SHA-256 为
`b797e4ca3791624e2741943ccbe45d50da3d0792bc080b4417bf391030203c9d`，并检查包内文件校验和。
失败镜像从 v0.2.3 `sm_120` 插件的 `0x19003d0` 偏移提取，大小为 10,003,928 字节，
SHA-256 为 `bc8f1f9713eb1b27631ec4d5b5481a066fc14ae9a828884c72c9e4586ffa6d45`。
导入测试会加载原始 FP16 模块，并解析入口
`_ZL13mul_mat_vec_fI6__halffLi1ELi256ELb0ELb0EfEvPKT_PKT5_PKi31ggml_cuda_mm_fusion_args_devicePfi5uint3iiiSB_iiiSB_iiii`。
v4 和 v5 包含旧镜像范围之后的六个程序头。完整模块大小为 10,004,264 字节，
SHA-256 为 `50f43840c69ff9e50f7dc007f29fa703bf9587c13773e29407ff37286e163971`。

### 生成 overlay ZIP

准备带 section limit 补丁的候选 NVK 渲染器，以及对应的源版本。可选后端应为
RTX 5060 no-device-vprintf 变体编译的 `sm_120` llama.cpp 插件。打包器会记录输入文件
和 ZIP 内文件的哈希。如果候选 dylib 未通过严格签名校验，脚本只对暂存副本进行
ad-hoc 签名。

```sh
base="$HOME/Downloads/Hackintosh-cuda-v0.2.3.zip"
renderer="/path/to/candidate/libvulkan_nouveau.dylib"
backend="/path/to/candidate/libggml-cuda.dylib"
output="$HOME/Downloads/rtx5060-warmup-test"

bash ./cuda/inference/package-rtx5060-warmup-test.sh \
  --base-zip "$base" \
  --renderer "$renderer" \
  --renderer-revision 454e5523744ac9f42ba4b4e62d1f5b57e8349a3c \
  --renderer-patch "6fbaddc219274488446c4d5a78a37108497cf67f plus source patch" \
  --backend "$backend" \
  --backend-revision 0a10cc333aa19abaa4276fbabb6f7862304f04e8 \
  --backend-note "sm_120 no-device-vprintf build with 78 rebuilt objects" \
  --output-dir "$output"
```

传入 `--driver /path/to/libcuda_nvk.dylib --driver-revision <revision>` 生成 v2。
此库基于 v0.2.3 运行时源码和更新后的 `device_info.c`、`device_target.h`，
使用 `KERNEL_SM=120` 构建。运行脚本会在临时副本中应用后端和 Driver 库。包内
`source/nvk-large-cubin-sections.patch` 和 `COMPONENTS.txt` 会记录渲染器补丁及输入哈希。
脚本不会发布测试包或修改 v0.2.3。
生成 v3 时，使用带 `NVK_CUDA_SM120_SOFTMAX_SHARED_LIMIT=ON` 的后端，
并添加 `--kit-revision 3`。
生成 v4 时，使用 v0.2.3 运行时和 v4 源码改动，以 `KERNEL_SM=120` 构建并签名
`libcuda_nvk.dylib` 和 `libcublas_nvk.dylib`。沿用 v3 后端，在 Driver 和后端参数
之外传入 `--kit-revision 4 --cublas /path/to/libcublas_nvk.dylib --cublas-revision <revision>`。
生成 v5 时，使用更新后的 Driver、v4 的 cuBLAS 和 Softmax 后端，以及 NullMoth v3.2
原版 dylib。传入 `--kit-revision 5 --renderer-patch none` 和该渲染库的源码版本，
并通过 `--renderer-license` 附带官方包内的 `LICENSE.txt`。

### 在 RTX 5060 上运行

分别解压公开 v0.2.3 ZIP 和本 overlay ZIP，并准备 Qwen3-8B Q4_K_M GGUF 模型。
运行前请为临时副本和日志预留足够磁盘空间。在测试包目录执行：

```sh
bash ./scripts/run-rtx5060-warmup-test.sh \
  --base-dir "/path/to/Hackintosh-cuda-v0.2.3" \
  --model "/path/to/Qwen3-8B-Q4_K_M.gguf"
```

脚本检查 Intel x86_64 macOS，验证固定版本的基线和测试包清单，并确认设备为计算能力
12.0 的 RTX 5060。它会将 v0.2.3 复制到新的结果目录，在副本中替换可选后端，并将
`CUDA_VK_ICD_LIBRARY` 指向测试包里的候选渲染器。脚本不会安装软件或写入全局推理目录。
测试结束后会再次检查原始基线文件，确认校验和未变。

如需对照其他 NVK，请传入 `--renderer "/path/to/libvulkan_nouveau.dylib"`，并随日志回传
记录实际加载文件 SHA-256 的 `RENDERER.txt`。

每次运行会创建独立结果目录并保存命令及日志。单项失败不会阻止后续测试，因此模块导入、
向量对照和两种模型配置都会分别留下日志。Qwen 测试会保留模型预热：

1. 导入 FP16 MMV cubin 并解析入口函数。v4 和 v5 同时通过 `cuModuleLoadDataEx` 从内存导入。
2. 运行 `sm_120` 向量对照。v2 起检查共享内存属性。v4 和 v5 增加批量 GEMM 对照，
   用 CPU 参考值检查 FP16 主机缩放系数和 FP16 输出。
3. 使用 `-c 256 -b 1 -ub 1 -n 20 --offline -lv 4` 运行 Qwen3-8B，并保留预热。
4. 使用 `-b 64 -ub 8` 再次运行。两份日志都必须显示 GPU 37/37 层、预热标记，
   以及至少一次解码运行。请阅读生成文本确认答案。

可添加 `--batch-boundary`，对同一道地理题分别使用 `-b 64 -ub 16` 和
`-b 64 -ub 17`。即使两次进程都成功退出，也请核对答案并回传两份日志。
预期答案是法兰西岛大区（Île-de-France）。
若只需检查命令和包结构而不启动 CUDA，可添加 `--dry-run`。反馈时请提供
`COMPONENTS.txt`、`target-probe.log`、`original-mmvf-module-import.log`、
`sm120-vector-control.log` 和默认两档 `qwen3-warmup-*.log`。v2 起还需提供
`sm120-shared-memory.log`。v4 和 v5 请同时提供 `original-mmvf-module-import-memory.log`
和 `sm120-cublas-batched.log`。
