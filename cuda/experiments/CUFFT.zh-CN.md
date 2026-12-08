# cuFFT 内核子集

[English](CUFFT.md)

历史开发参考。适用范围见[实验索引](README.md#简体中文)。

这些 CUDA ELF 内核为 NVK 后端的 cuFFT 子集执行一维变换、连续的二维实数和复数变换，
以及紧凑布局的三维 FP32 C2C/R2C/C2R 和 FP64 Z2Z/D2Z/Z2D 变换。sm_86 cubin
包含以下连续批次内核。

| 入口 | 用途 |
| --- | --- |
| `nvk_cufft_bit_reverse` / `nvk_cufft_bit_reverse_z` | 在基 2 FFT 前重排单精度或双精度复数输入。 |
| `nvk_cufft_radix2_stage` / `nvk_cufft_radix2_stage_z` | 执行一阶段基 2 蝶形计算，各阶段按升序启动。 |
| `nvk_cufft_dft_fallback` / `nvk_cufft_dft_fallback_z` | 对受支持的较短非 2 的幂长度执行直接 DFT。 |
| `nvk_cufft_expand_real` / `nvk_cufft_expand_real_z` | 将实数输入扩展为虚部为零的复数。 |
| `nvk_cufft_pack_hermitian` / `nvk_cufft_pack_hermitian_z` | 实数前向变换后存储前 `N/2 + 1` 个复数频点。 |
| `nvk_cufft_expand_hermitian` / `nvk_cufft_expand_hermitian_z` | 由 `N/2 + 1` 个频点重建完整频谱，包含奇数长度。 |
| `nvk_cufft_expand_hermitian3d` | 由紧凑的 `[x][y][z/2+1]` 频点重建三维 FP32 完整频谱，镜像 x/y 并共轭负 z 频率。 |
| `nvk_cufft_expand_hermitian3d_z` | 上述三维 Hermitian 展开的 FP64 内核。 |
| `nvk_cufft_extract_real` / `nvk_cufft_extract_real_z` | 实数逆变换后写出实部。 |
| `nvk_cufft_transpose` / `nvk_cufft_transpose_z` | 在二维变换的行、列运算之间交换每个矩阵的两轴。 |
| `nvk_cufft_permute3d` / `nvk_cufft_permute3d_z` | 重排紧凑 FP32 或 FP64 三维复数数据，使下一个变换轴连续。 |
| `nvk_cufft_copy_embedded` | 在计划使用的流中收集和分散带行距或交错的实数和复数数据。主机和 GPU 共用 `fft_embedded_abi.h` 中的 72 字节布局。 |

无后缀入口处理相邻的 FP32 实部和虚部。`_z` 入口采用 `fft64_abi.h` 中的 FP64 布局。
主机为每个计划生成精度匹配的单位根表。基 2 计划使用位反转和分阶段蝶形内核。
不超过 512 的非 2 的幂长度使用直接 DFT，更长的非 2 的幂长度使用 Bluestein 算法。与 cuFFT 一致，正反变换均不归一化。
奇数和偶数长度的实数变换都存储 `N/2 + 1` 个复数。三维 C2R/Z2D 镜像 x 和 y，
重建负 z 频率，包含奇数深度。原地实数变换使用主机 API 管理的填充行布局。

RTX 3080 测试覆盖 FP32 和 FP64 一维实数及复数变换、奇偶长度、批次、原地布局、流选择、
缓冲区边界，以及 65,536 点 FP32 脉冲。二维测试对比了紧凑批次 C2C 和 Z2Z 的正逆变换、
原地执行、非 2 的幂轴和目标保护区。二维 R2C/D2Z 压缩最后一个频率轴，
C2R/Z2D 使用对侧行的共轭重建剩余频率。真机覆盖两种精度、奇偶轴长、行填充与原地 FP32。
紧凑的三维 C2C/Z2Z 和 R2C/C2R/D2Z/Z2D 分别对三个轴做变换。三维测试用 CPU DFT
作对照，覆盖批次、调用方持有的工作区、CUDA Graph 回放和原地复数逆变换。

带跨距或批次交错的实数变换分别传入实数域和紧凑频域的逻辑尺寸，
复用同一个收集与分散内核。二维嵌入布局的逆变换将最外轴设为 1，
复用多维 Hermitian 频谱展开内核。中间数据使用已有的工作区。
[实数变换测试](../tests/cufft_plan3d_padded_gpu.c)

### 长尺寸 Bluestein 变换

`nvk_cufft_bluestein` 和 `nvk_cufft_bluestein_z` 将长的非 2 的幂轴转换成
由基 2 FFT 执行的卷积。计划阶段生成固定的旋转因子和卷积频谱，输入信号的变换
在 GPU 上完成。计划查询包含两个卷积缓冲区，多个轴共用这两个缓冲区，并按需求
最大的轴确定大小。Bluestein 的内部逆 FFT 只按卷积长度缩放，cuFFT 的最终正逆
变换语义仍为未归一化。

RTX 3080 测试覆盖 521 点 CPU DFT 数值对照、600 点变换、65,537 点移位脉冲、
521×1,025 双长轴，以及 FP32、FP64 实数布局、保护区和 CUDA Graph 重放。
最大尺寸受卷积扩展后的 32 位索引、设备分配和网格上限约束。
[一维测试](../tests/fft.c) · [多维实数测试](../tests/cufft_plan3d_padded_gpu.c)

<a id="rebuild"></a>

## 重新构建

先用仓库的 LLVM NVPTX 工具链将 CUDA C 编译成 PTX，再以 NVIDIA nvJitLink 12.9.86
链接为小端 ELF64 sm_86 cubin。

```sh
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/cufft/build_ptx.sh
./cuda/kernels/cufft/build_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

FFT 为 sm_86 选择 PTX 7.1。生成 cubin 无需 GPU。

SHA-256 校验值

- CUDA 源码为 `caaa172b036bd9f757035d4192cb847f22526aa5258dd1d54441a06a1f3fc0cf`
- 双精度复数 ABI 头文件为 `4d5951092977a02dd3e81c82be8eb5217492f21ce083cb8e6415a6fe8594c1a2`
- PTX为 `cf35f595b005177a100a448234c86b846200155157e6859241cf840cb909bdb0`
- sm_86 cubin为 `1f5ebc7b35984625e5c3452b78e2cfc6c5975eeb43ca56ab06284741d2af10eb`

- 嵌入布局 ABI 头文件 `3859b103d13b14191286a2387840bf637614fbcc7d49d1367dfa1710bf14b78d`
