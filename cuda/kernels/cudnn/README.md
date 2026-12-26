# cuDNN forward operation fixtures

[简体中文](#简体中文)

These SDK fixtures cover forward cuDNN operation paths. The
[inference compatibility page](../../INFERENCE-COMPATIBILITY.md) defines the
supported release workload and hardware.

| Fixture | Forward path |
| --- | --- |
| `conv2d_f32`, `conv3d` | Implicit-GEMM convolution with the tensor and filter layouts exercised by the numerical tests. |
| `batchnorm_inference_f32` | Legacy rank-4 and rank-5 BatchNorm with supplied statistics. The original entries keep the rank-4 ABI, and `_v2` entries carry the rank-5 ABI. FP16 data use FP32 parameters. BF16 data use BF16 parameters. |
| `transform_tensor_f32` | FP32, FP16 and BF16 tensor transforms use 80-byte `v1` for rank 4, 96-byte `v2` for rank 5 and 136-byte `nd_v1` for ranks 6–8. The ND entry also fills and scales strided tensors. |
| `op_tensor_f32` | OpTensor and strided tensor fill/update kernels. `nvk_cudnn_tensor_fill_u16_v1` shares the 64-byte tensor-fill parameter ABI and writes the low 16 bits stored at byte offset 56. |
| `softmax_f32`, `activation_f32`, `resample_f32`, `resample3d_f32` | Legacy Softmax accepts ranks 4–8 with packed spatial axes above rank 5. Standalone Backend Softmax uses rank-4 tensors. `activation_f32` keeps the rank-4 `v3` ABI and uses `v4` for ranks 5–8 in FP32, FP16 and BF16. The same spatial packing rule applies to activation. |
| `sdpa_forward` | Scaled dot-product attention, attention sinks and CUDA Graph replay. The 632-byte `nvk_cudnn_sdpa_composite_v1` entry fuses eligible inference graphs with dense, upper-left causal or broadcast additive masks. |

See the [kernel ABI and historical test records](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/CUDNN-KERNELS.md)
for launch layouts, rebuild commands, hashes, and experimental operations.

## 简体中文

这些开发 SDK 测试用于验证 cuDNN 前向算子。[推理兼容列表](../../INFERENCE-COMPATIBILITY.md#简体中文)
记录发布版实际支持的工作负载和硬件。

| 测试镜像 | 前向路径 |
| --- | --- |
| `conv2d_f32`、`conv3d` | 隐式 GEMM 卷积，覆盖数值测试使用的张量和滤波器布局。 |
| `batchnorm_inference_f32` | 使用给定统计量的传统四维和五维 BatchNorm。原有入口保留四维 ABI，`_v2` 入口使用五维 ABI。FP16 数据配 FP32 参数，BF16 数据配 BF16 参数。 |
| `transform_tensor_f32` | FP32、FP16、BF16 张量变换的四维 `v1`、五维 `v2`、六至八维 `nd_v1` 入口分别使用 80、96、136 字节参数块。多维入口还支持带步幅的张量填充和缩放。 |
| `op_tensor_f32` | OpTensor 和带步幅的张量填充/更新内核。`nvk_cudnn_tensor_fill_u16_v1` 沿用 64-byte 张量填充参数 ABI，并写入字节偏移 56 处所存数值的低 16 位。 |
| `softmax_f32`、`activation_f32`、`resample_f32`、`resample3d_f32` | 传统 Softmax 支持 4 至 8 维，超过 5 维时空间轴须紧密排列。独立的 Backend Softmax 使用 4 维张量。`activation_f32` 保留四维 `v3` ABI，五至八维 FP32、FP16、BF16 张量使用 `v4` 入口，空间轴紧密排列的要求与 Softmax 相同。 |
| `sdpa_forward` | 缩放点积注意力、注意力汇聚项和 CUDA 图重放。使用 632 字节参数的 `nvk_cudnn_sdpa_composite_v1` 入口可融合符合条件的推理图，支持无掩码、左上对齐因果掩码和广播加性偏置。 |

启动参数布局、重建命令、哈希和实验算子见
[内核 ABI 和历史验证记录](https://github.com/GeekAudio/Hackintosh-cuda/blob/main/cuda/experiments/CUDNN-KERNELS.zh-CN.md)。
