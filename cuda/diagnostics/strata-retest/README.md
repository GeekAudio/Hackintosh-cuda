# Strata RTX 5060 retest kit

Use this small kit with the extracted [Strata v0.2.29-nvk.6 command-line ZIP](https://github.com/GeekAudio/Strata/releases/download/v0.2.29-nvk.6/Strata-0.2.29-nvk.6.zip). It verifies and reuses the official engines and NVK renderer, and uses two updated CUDA libraries in a temporary directory. It leaves existing applications and drivers untouched.

The updated Runtime retains compiler fatbins at registration and selects the image after CUDA has initialized and knows the GPU architecture. The bundled CUDA libraries also use the launcher’s virtual address reservation by default for direct engine invocations. Explicit custom reservations still take precedence.

## Retest on the RTX 5060

Run the following in the extracted kit directory. Replace the paths with the extracted Strata folder and the same two model files as before. Test with other GPU inference stopped. Use the actual CUDA device number if the RTX 5060 is not device 0.

```bash
strata="/path/to/Strata-0.2.29-nvk.6"
compact="/path/to/Qwen4-35B-A3B-Compact.strata"
ple="/path/to/Qwen4-35B-A3B-PLE-Q4.gguf"
shasum -a 256 -c SHA256SUMS
./run-strata.sh "$strata" --device 0 --mtp-q4-selftest

./run-strata.sh "$strata" --device 0 --model "$compact" --ple-gguf "$ple" \
    --ids 109266 --eos 248046 --gen 8 --max-ctx 2048 --ple-io mmap --expert-frac 0.10

./run-strata.sh "$strata" --device 0 --model "$compact" --ple-gguf "$ple" \
    --ids 109266 --eos 248046 --gen 8 --max-ctx 2048 --ple-io mmap --expert-frac 0.15
```

Expected output includes selection of `sm_120`, all 16 numerical checks passing, and eight generated tokens per model run. Run `0.15` after the `0.10` run has finished and the system remains responsive. Each command saves a separate `strata-5060-retest-*/strata.log`. Share the self-test log and both model logs, with the fraction for each. Include the first error if any and remove personal paths before sharing.

# 简体中文

诊断包配合已解压的 [Strata v0.2.29-nvk.6 命令行 ZIP](https://github.com/GeekAudio/Strata/releases/download/v0.2.29-nvk.6/Strata-0.2.29-nvk.6.zip) 使用。脚本校验并复用官方引擎和 NVK 渲染器，在临时目录加载两份更新后的 CUDA 库。现有应用和驱动无需改动。

更新后的 CUDA Runtime 会在注册时保存 fatbin，等 CUDA 初始化并识别显卡架构后，再选择对应的内核镜像。随包 CUDA 库也为直接启动引擎的路径提供与启动器一致的虚拟地址保留区。用户显式指定的范围优先。

## RTX 5060 复测步骤

在解压后的诊断包目录执行上方命令，把 Strata 目录和两个模型文件换成实际路径。先关闭其他 GPU 推理。如果 RTX 5060 不是 CUDA 设备 0，请统一换成实际的设备号。

预期自动选中 `sm_120`，16 组数值自检通过，两个专家比例均能生成 8 token。先跑完 `0.10`，系统正常响应后再跑 `0.15`。每条命令都会在单独的 `strata-5060-retest-*/strata.log` 保存日志。请回传自检和两次模型加载日志，标明比例，保留首个报错，并在公开粘贴前隐去个人目录。
