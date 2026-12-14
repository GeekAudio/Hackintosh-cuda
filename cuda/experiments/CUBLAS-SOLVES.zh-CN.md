<a id="cublas-single-precision-batched-strsm"></a>
# cuBLAS 单精度批量三角求解

[English](CUBLAS-SOLVES.md)

本文记录开发与验证范围，参见[实验索引](README.md)。

`cublasStrsmBatched` 为每个独立的右端项分配一个 GPU 线程。线程在句柄指定的流上读取驻留在设备端的 A、B 指针数组，然后进行前代或回代。FP32 支持左侧和右侧求解、上三角和下三角矩阵、N/T/C 操作以及单位或非单位对角线。求解前先用 `alpha` 缩放 B。

主机指针模式通过 56 字节入口按值传递标量。设备指针模式使用 64 字节的 `nvk_cublas_strsm_batched_v2` 入口，在执行时读取设备内存中的 `alpha`。CUDA Graph 每次重放都会读取当前值。RTX 3080 测试对两种标量模式各验证 24 种组合，并在重放时将 `alpha` 改为零，检查主维度填充及批次之间的保护区。

内核目标为 sm_86，求解在 GPU 上完成。主机端只检查指针数组自身的分配范围，不读取数组成员。调用者须确保每个成员指向有效的设备矩阵。

使用以下脚本重建内核。

```sh
cuda/kernels/cublas/rebuild_strsm.sh
```

可通过 `CLANG`、`LLC`、`BUILD_DIR`、`NVJITLINK`、`PTX_OUTPUT` 和 `CUBIN_OUTPUT` 指定工具及输入输出路径。`build_strsm_ptx.sh` 检查两个入口的参数大小，`build_strsm_cubin.sh` 检查链接后的 ELF 入口和 `KPARAM_INFO`。

<a id="typed-trsm-entry-points"></a>
## 按类型区分的 TRSM 入口

`cublasStrsm_v2`、`cublasDtrsm_v2`、`cublasCtrsm_v2`、`cublasZtrsm_v2` 和 D/C/Z 批处理入口均采用每个右端项一个线程的求解方式。支持左侧和右侧求解、上三角和下三角矩阵、N/T/C 操作、单位或非单位对角线及主机或设备端 alpha。C 操作对复数矩阵执行共轭转置，对实数矩阵等同于 T。

批处理的 A、B 指针数组保留在设备端，由句柄指定的流读取。主机只检查数组本身的分配范围，无法检查其中每个设备指针。sm_86 构建脚本验证 PTX 和 cubin 的参数布局，并拒绝使用线程局部存储的镜像。

```sh
cuda/kernels/cublas/build_trsm_typed.sh
```

<a id="batched-lu-factorization-and-solve"></a>
## 批量 LU 分解与求解

sm_86 的 `cublasS/D/C/ZgetrfBatched` 和 `cublasS/D/C/ZgetrsBatched` 将 `Aarray`、`Barray` 作为驻留在 GPU 的设备指针数组。`PivotArray` 和 `devIpiv` 各使用连续存储的 `n * batchSize` 个主元索引，索引从 1 开始。传入空指针可跳过选主元。`getrfBatched` 将各批次状态写入设备端 `infoArray[batch]`，`getrsBatched` 通过主机标量 `info` 报告参数状态。复数求解支持 N/T/C，包括共轭转置。

```sh
cuda/kernels/cublas/rebuild_lu_batched.sh
```

脚本验证八个 PTX 和 cubin 入口及其 56 字节参数块。`cuda/tests/cublas_lu_batched_gpu.c` 检查选主元分解、各批次的奇异状态、求解、复数共轭转置及空主元指针。按 `cuda/tests/build_cublas_lu_batched_host_fixtures.sh` 的说明设置 CUDA 12.9 官方头文件目录后，运行该脚本编译主机对象并检查 cuBLAS ABI。

<a id="batched-qr-factorization"></a>
## 批量 QR 分解

`cublasSgeqrfBatched`、`cublasDgeqrfBatched`、`cublasCgeqrfBatched` 和 `cublasZgeqrfBatched` 对设备端 `Aarray` 中的列主序矩阵执行 Householder QR 分解。设备端 `TauArray` 为每个矩阵提供一个指针，指向含有 `min(m, n)` 个反射系数的向量。主机标量 `info` 只报告参数校验结果，0 表示有效，负数表示无效参数的位置。此接口不报告数值秩，秩亏矩阵和全零矩阵仍会执行分解，必要时反射系数为零。

sm_86 内核为每个矩阵启动一个线程块，在句柄指定的流上读取两个指针表，并保留列填充。以下脚本重建四个入口。

```sh
cuda/kernels/cublas/rebuild_geqrf_batched.sh
```

主机测试使用 NVIDIA 官方 cuBLAS 和 CUDA 头文件检查导出 ABI。数值测试针对 S/D/C/Z 输入重建 Q 和 R，覆盖秩亏矩阵、全零矩阵、填充区、零批次及无效参数的位置。

<a id="batched-least-squares-solve"></a>
## 批量最小二乘求解

`cublasS/D/C/ZgelsBatched` 支持不转置的超定方程组（`m >= n`）。设备指针表中的 `Aarray` 和 `Carray` 矩阵采用列主序。每个 `Carray` 矩阵同时作为输入和输出，前 `n` 行保存解，剩余 `m-n` 行保存变换后的残差。`Aarray` 被 Householder QR 因子覆盖。主机端 `info` 报告参数状态。可选的设备端 `devInfoArray` 报告各矩阵 R 中第一个零对角元的位置，索引从 1 开始。秩亏时跳过三角除法，保留变换后的右端项供检查。

sm_86 实现为每个批次矩阵分配一个线程块，合并执行 QR 分解、对各右端项应用 `Q^H`、秩检测和三角回代。允许 `devInfoArray` 为空，支持 `nrhs == 0`，并在零列方程组中清零 `devInfoArray`。

```sh
cuda/kernels/cublas/rebuild_gels_batched.sh
```

GPU 测试比较 S/D/C/Z 的实数与复数最小二乘解及残差范数，检查秩亏报告与填充区，并使用 NVIDIA 官方头文件验证主机 ABI。
