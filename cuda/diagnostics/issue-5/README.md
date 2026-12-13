# RTX 5060 Ti CUDA VA diagnostic

This package tests the fixed CUDA virtual-address reservation reported in
[Hackintosh-cuda issue #5](https://github.com/GeekAudio/Hackintosh-cuda/issues/5).
It contains the published v0.2.9 `sm_120` runtime, renderer and vector kernel,
plus a diagnostic runtime that accepts `NVK_CUDA_VA_GUARD_RANGE=off`.

## Run

```sh
cd Hackintosh-cuda-RTX5060Ti-VA-diagnostic-v1
bash ./run-diagnostic.sh
```

The script records the host address map and runs six checks:

1. The current 64 GiB fixed guard. Failure at the reservation is expected on the
   reported RTX 5060 Ti system.
2. A compact 24 GiB guard that covers a 16 GiB card.
3. CUDA initialization with the guard disabled.
4. `sm_120` target detection with the guard disabled.
5. The `sm_120` vector kernel with the guard disabled.
6. The same vector kernel with the compact guard.

Attach `diagnostic.log` to issue #5. Do not install these files over the system
driver or the existing inference installation.

## Optional full-model check

After the four checks pass, point the script at an extracted official v0.2.9
ZIP and an existing Qwen3-8B GGUF:

```sh
bash ./run-model-diagnostic.sh /path/to/Hackintosh-cuda-v0.2.9 \
  /path/to/Qwen3-8B-Q4_K_M.gguf
```

This runs the published backend with the diagnostic runtime and writes
`model-diagnostic.log`. The command uses the same model, 37-layer offload,
context and greedy parameters as the existing Blackwell validation work.

## 简体中文

这个诊断包用于验证 [Issue #5](https://github.com/GeekAudio/Hackintosh-cuda/issues/5)
报告的 CUDA 固定虚拟地址预留失败。它包含 v0.2.9 已发布的 `sm_120` 运行库、
渲染器和向量内核，以及一个支持 `NVK_CUDA_VA_GUARD_RANGE=off` 的诊断运行库。

解压后运行：

```sh
cd Hackintosh-cuda-RTX5060Ti-VA-diagnostic-v1
bash ./run-diagnostic.sh
```

脚本会记录进程地址空间，并依次测试 64 GiB 固定窗口、覆盖 16 GiB 显卡的
24 GiB 紧凑窗口、关闭窗口后的 CUDA 初始化、`sm_120` 目标识别和向量内核数值。
RTX 5060 Ti 上第一条固定窗口测试预期会在预留阶段失败，后续测试用于判断
初始化、紧凑窗口和内核路径本身是否可用。请把生成的
`diagnostic.log` 附到 Issue #5。不要把包内文件覆盖到系统驱动或现有推理安装目录。

四项检查通过后，如果本机已有 Qwen3-8B GGUF，可继续运行：

```sh
bash ./run-model-diagnostic.sh /path/to/Hackintosh-cuda-v0.2.9 \
  /path/to/Qwen3-8B-Q4_K_M.gguf
```
