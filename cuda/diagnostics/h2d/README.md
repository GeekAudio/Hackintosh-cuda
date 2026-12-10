# RTX 5060 host-to-device copy diagnostics

Requires Intel macOS, a working NVIDIA driver, and the extracted [Strata v0.2.29-nvk.6 command-line ZIP](https://github.com/GeekAudio/Strata/releases/download/v0.2.29-nvk.6/Strata-0.2.29-nvk.6.zip). The kit uses the exact renderer shipped with Strata and checks its SHA-256. It runs from the extracted folders without installing libraries or modifying your application or driver.

## 1. Run the model-free probe

From the diagnostics folder, replace the path below with the extracted Strata command-line folder. Close other GPU workloads so the probe can report available VRAM. If Strata uses a CUDA device other than 0, pass that same device number to both scripts.

```bash
shasum -a 256 -c SHA256SUMS
./run-probe.sh "/path/to/Strata-0.2.29-nvk.6" sweep 0
```

Each run uses a fresh process. The probe tests pinned and pageable host buffers with a 1, 820, or 1,229 MiB device allocation. Each allocation receives a few copies of 4 KiB to 32 MiB using both `cudaMemcpy` and `cuMemcpyHtoD`. Every successful copy is read back and compared with a CPU pattern. The largest cases use a 64 MiB host source and a 32 MiB readback buffer. A case skips if its allocation would leave less than 1 GiB of reported free VRAM. Use `smoke` for the 1 MiB cases only.

## 2. Trace the original model load

Run this if the sweep passes or if the model produces a different failure. Use the same model and PLE file as the failing run. The commands reproduce the reported 2,048-token context and eight-token generation. Run `0.10` first, then `0.15` if the system remains responsive. Leave other models and GPU workloads closed. The release engine is copied into a temporary folder with the diagnostic CUDA libraries.

```bash
strata="/path/to/Strata-0.2.29-nvk.6"
compact="/path/to/Qwen4-35B-A3B-Compact.strata"
ple="/path/to/Qwen4-35B-A3B-PLE-Q4.gguf"
./trace-strata.sh "$strata" "$compact" "$ple" 0.10 0
./trace-strata.sh "$strata" "$compact" "$ple" 0.15 0
```

## Read and share the results

Use the first nonzero `status` for the failing copy. The model wrapper logs only failures by default.

| First failing trace | What it locates |
| --- | --- |
| `layer=runtime stage=destination-type`, `source-type`, `copy-direction` or `host-range` | CUDA Runtime pointer classification, copy direction or host span validation. |
| `layer=driver stage=device-range` or `host-range` | CUDA Driver compatibility layer allocation span validation, before upload. |
| `layer=upload stage=vulkan-buffer-range` | The CUDA-to-Vulkan backend rejected the internal buffer span, before transferring bytes. |
| `layer=upload stage=synchronize`, `flush-mapped-memory`, `staging-submit` or `staging-wait` | The NVK-backed upload path reached a synchronization, cache flush, submission or completion error. |
| `verify ... result=mismatch` | The copy reported success but readback differed. Include both API results and the preceding upload lines. |

Please share `h2d-probe-*/probe.log`, any `h2d-strata-*/strata.log` files, the NVIDIA driver version and whether the card selected `sm_120`. Keep the first failure and preceding trace lines. Remove personal paths before posting logs. A passing sweep only covers these isolated allocations. The model trace exercises Strata's actual allocation and copy order.

# 简体中文

需要 Intel macOS、可用的 NVIDIA 驱动，以及已解压的 [Strata v0.2.29-nvk.6 命令行 ZIP](https://github.com/GeekAudio/Strata/releases/download/v0.2.29-nvk.6/Strata-0.2.29-nvk.6.zip)。诊断包校验并复用发布包中的 NVK 渲染器，在解压目录运行，无需安装库，也无需修改现有应用或驱动。

## 1. 先跑无模型探针

在诊断包解压目录执行。把下面的路径改成 Strata 命令行包的解压目录。先关闭其他 GPU 工作负载。如果 Strata 选用的 CUDA 设备编号不是 0，两种脚本都改成相同的编号。

```bash
shasum -a 256 -c SHA256SUMS
./run-probe.sh "/path/to/Strata-0.2.29-nvk.6" sweep 0
```

每个用例单独启动进程，分别用锁页内存和普通内存，测试 1、820、1,229 MiB 显存分配。每次分别调用 `cudaMemcpy` 和 `cuMemcpyHtoD` 拷贝 4 KiB 到 32 MiB 的有效区间，并回读成功的拷贝，逐字节校验数据。用例的主机缓冲区最多使用 64 MiB 源缓冲和 32 MiB 回读缓冲。如果按运行库报告的可用显存计算，分配后不足 1 GiB，就跳过该用例。只测 1 MiB 时可以把 `sweep` 改成 `smoke`。

## 2. 跟踪 Strata 实际加载模型

探针通过，或模型出现不同的报错时，用原来报错的 Compact 模型和 PLE 文件运行下面两条命令。上下文固定 2,048 token，生成 8 token。先跑 `0.10`，系统正常响应后再跑 `0.15`。保持其他模型和 GPU 工作负载关闭。脚本在临时目录运行原发布引擎，并加载诊断库。

```bash
strata="/path/to/Strata-0.2.29-nvk.6"
compact="/path/to/Qwen4-35B-A3B-Compact.strata"
ple="/path/to/Qwen4-35B-A3B-PLE-Q4.gguf"
./trace-strata.sh "$strata" "$compact" "$ple" 0.10 0
./trace-strata.sh "$strata" "$compact" "$ple" 0.15 0
```

## 结果判读和反馈

以失败拷贝首个非零 `status` 为准。模型跟踪默认只记录失败阶段。

| 首个报错阶段 | 定位 |
| --- | --- |
| `layer=runtime` 的 `destination-type`、`source-type`、`copy-direction` 或 `host-range` | CUDA Runtime 的指针分类、方向或主机缓冲区范围检查。 |
| `layer=driver` 的 `device-range` 或 `host-range` | CUDA Driver 兼容层的分配范围检查，尚未进入上传。 |
| `layer=upload stage=vulkan-buffer-range` | CUDA 到 Vulkan 的后端内部范围检查，尚未搬运数据。 |
| `layer=upload` 的 `synchronize`、`flush-mapped-memory`、`staging-submit` 或 `staging-wait` | NVK 上传路径在同步、缓存刷新、提交或等待时出错。 |
| `verify ... result=mismatch` | 拷贝返回成功但回读不一致，需要保留两个 API 的结果与之前的上传日志。 |

请回传 `h2d-probe-*/probe.log` 和实际生成的 `h2d-strata-*/strata.log`，并注明 NVIDIA 驱动版本及是否选中 `sm_120`。保留首个报错及之前的跟踪行，公开日志前请隐去个人目录。探针通过仅覆盖这些独立分配，模型跟踪另行验证 Strata 实际的分配和拷贝顺序。
