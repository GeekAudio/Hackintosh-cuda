# RTX 4060 Ti module import diagnostic

This x86-64 macOS package is for [Hackintosh-cuda Issue #1](https://github.com/GeekAudio/Hackintosh-cuda/issues/1). It creates a CUDA context, loads modules and resolves their entries without launching a CUDA kernel. Keep the existing driver installed. Each renderer is selected only for the test process.

1. Verify the archive using the separately downloaded `SHA256SUMS`, then extract it.
2. From the extracted directory, run `bash ./run-import.sh 2>&1 | tee issue-1-results.txt`. The test finds the original Gist cubin in the driver cache if available. To use a decoded download instead, run `bash ./run-import.sh /path/to/test.sm_89.cubin 2>&1 | tee issue-1-results.txt`.
3. Return the renderer hashes, probe, individual module results and summary to Issue #1. On the RTX 4060 Ti the probe should show `Compute capability: 8.9`. A passing import prints `PASS CUDA module import and entry resolution`. Copy the raw `vkCreateCuModuleNVX` error if module creation fails or the `cuModuleGetFunction` error if entry resolution fails.

A uses the installed NVK renderer and B uses the bundled NVK renderer. Both run the unchanged native `sm_89` vector-add import check. If the original Gist image is present and its digest matches, both also resolve `k_conv_fp16_nhwc`. The native vector fixture comes from `cuda/kernels/vector_add.cu` and NVRTC 12.9.86.

An import pass verifies module creation and entry resolution. Kernel execution, numerical checks and model inference are separate stages.

## 简体中文

先核对外层 `SHA256SUMS` 再解压。在解压目录运行以下命令。

```sh
bash ./run-import.sh 2>&1 | tee issue-1-results.txt
```

脚本先用已安装渲染器做 A 组，再用包内渲染器做 B 组。每组探测 RTX 4060 Ti，导入原生 `sm_89` 的 `vector_add`，并在本机有哈希匹配的 Gist 样本时导入 `k_conv_fp16_nhwc`。没有原始缓存文件时，可把解码后的 Gist cubin 路径作为第一个参数。请把 A/B 两组结果和末尾汇总贴回 Issue #1。本轮只验证导入与入口解析，不启动 CUDA kernel。
