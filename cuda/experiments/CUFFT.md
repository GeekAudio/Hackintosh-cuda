# cuFFT kernel subset

[简体中文](CUFFT.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

These CUDA ELF kernels provide the device work for the NVK-backed
cuFFT subset for one-dimensional transforms and contiguous two-dimensional
real and complex transforms, and packed rank-3 FP32 C2C/R2C/C2R and FP64
Z2Z/D2Z/Z2D transforms. The sm_86 cubin contains the following
contiguous-batch kernels.

| Entry point | Purpose |
| --- | --- |
| `nvk_cufft_bit_reverse` / `nvk_cufft_bit_reverse_z` | Reorder single- / double-precision complex input before a radix-2 FFT. |
| `nvk_cufft_radix2_stage` / `nvk_cufft_radix2_stage_z` | Run one radix-2 butterfly stage, with stages launched in increasing order. |
| `nvk_cufft_dft_fallback` / `nvk_cufft_dft_fallback_z` | Compute direct DFTs for supported small lengths that are not powers of two. |
| `nvk_cufft_expand_real` / `nvk_cufft_expand_real_z` | Expand real input to complex values with zero imaginary parts. |
| `nvk_cufft_pack_hermitian` / `nvk_cufft_pack_hermitian_z` | Store the first `N/2 + 1` complex bins after a real forward transform. |
| `nvk_cufft_expand_hermitian` / `nvk_cufft_expand_hermitian_z` | Reconstruct a full spectrum from `N/2 + 1` bins, including odd lengths. |
| `nvk_cufft_expand_hermitian3d` | Reconstruct the full rank-3 FP32 spectrum from packed `[x][y][z/2+1]` bins, mirroring x/y and conjugating negative z frequencies. |
| `nvk_cufft_expand_hermitian3d_z` | FP64 counterpart of the rank-3 Hermitian expansion kernel. |
| `nvk_cufft_extract_real` / `nvk_cufft_extract_real_z` | Write the real component after an inverse real transform. |
| `nvk_cufft_transpose` / `nvk_cufft_transpose_z` | Swap each matrix's two axes between the row and column passes of a rank-2 transform. |
| `nvk_cufft_permute3d` / `nvk_cufft_permute3d_z` | Reorder a packed FP32 / FP64 complex volume so the next transform axis is contiguous. |
| `nvk_cufft_copy_embedded` | Gather and scatter pitched or interleaved real and complex data in the plan stream. The host and GPU share the 72-byte layout in `fft_embedded_abi.h`. |
| `nvk_cufft_gather_lowp` | Convert FP16 or BF16 storage to the FP32 input layout used by the existing FFT stages. |
| `nvk_cufft_scatter_lowp` | Convert FP32 FFT output to FP16 or BF16 storage and the requested output layout. |

The unsuffixed transform entries operate on adjacent FP32 real/imaginary values. The
`_z` entries use the FP64 layout in `fft64_abi.h`. The host builds matching
precision root tables per plan. Radix-2 plans use the bit-reversal and staged
butterfly kernels; non-power-of-two lengths through 512 use a direct DFT and longer lengths use Bluestein convolution.
Forward and inverse transforms are unnormalized, matching cuFFT. Real transforms
store `N/2 + 1` complex values for odd and even lengths. Rank-3 C2R/Z2D
reconstruct negative z frequencies by mirroring both x and y, including for odd depths.
In-place real transforms
use the padded row layout managed by the host API.

RTX 3080 tests cover FP32 and FP64 real and complex one-dimensional
transforms, odd and even lengths, batches, in-place layouts, stream selection,
buffer guards, and a 65,536-point FP32 impulse. Rank-2 tests exercise packed
batched C2C and Z2Z, forward and inverse, in-place execution, non-power-of-two
axes and destination guards against CPU references. Rank-2 R2C/D2Z pack the
last frequency axis. C2R/Z2D reconstruct the remaining frequencies using
the conjugate in the opposite row. RTX 3080 checks cover both precisions,
odd and even axes, row padding, and in-place FP32 transforms. Rank-3 C2C/Z2Z and R2C/C2R/D2Z/Z2D use three separately transformed axes.
The rank-3 fixture sources compare packed transforms against CPU DFT
references, including batches, caller-owned workspace, CUDA Graph replay, and
in-place complex inverse transforms.

For pitched or interleaved real transforms, the host supplies the
logical extents of the real and packed frequency sides separately.
The existing embedded copy entry handles both element widths. Rank-2
embedded inverse transforms use the multidimensional Hermitian expansion
with a unit outer axis. The existing workspace holds all intermediate
data. [Real transform regression](../tests/cufft_plan3d_padded_gpu.c)

### Bluestein transforms

`nvk_cufft_bluestein` and `nvk_cufft_bluestein_z` apply the chirp, multiply
the convolution spectrum, and write the final result. Each long
non-power-of-two axis uses two radix-2 FFTs at the smallest power of two
at least twice the axis length minus one. Planning precomputes immutable
chirp tables and the convolution kernel's spectrum. Plan estimates
include two FFT buffers shared across axes and sized for the largest
padded axis batch. The convolution's internal scale preserves cuFFT's
unnormalized forward and inverse transforms.

RTX 3080 tests cover 521-point CPU DFT comparisons, 600-point transforms, a
65,537-point shifted impulse, two long axes in one 521×1,025 plan, and
FP32 and FP64 real transforms with guards and CUDA Graph replay. Sizes are
bounded by padded 32-bit indexing, device allocations and dispatch limits.
[1D tests](../tests/fft.c) · [Multidimensional real tests](../tests/cufft_plan3d_padded_gpu.c)

<a id="fp16-and-bf16-cufft-xt-constraints"></a>
### Workspace size queries

`cufftXtGetSizeMany` returns the workspace bytes for all supported FP32,
FP64, FP16 and BF16 Xt layouts, including the FP32 staging required by
multidimensional low-precision real transforms. The query leaves a configured
plan and its bound work area intact. The classic `cufftMakePlan1d`,
`cufftMakePlan2d`, `cufftGetSize1d` and `cufftGetSize2d` APIs use the same
planning and sizing rules. On RTX 3080, the SDK and NVIDIA cuFFT 11.4.1.4
headers each passed 63 checks with exact-sized workspace and numerical
execution tests. Run `make -C cuda test-cufft-plan-sizes` to reproduce.

### FP16 and BF16 cuFFT Xt constraints

The [CUDA 12.9.1 cuFFT API](https://docs.nvidia.com/cuda/archive/12.9.1/cufft/index.html#half-precision-cufft-transforms)
defines low-precision transforms through `cufftXtMakePlanMany` and
`cufftXtExec`. The type combinations are:

| Transform | Input | Output | Execution type |
| --- | --- | --- | --- |
| FP16 C2C | `CUDA_C_16F` | `CUDA_C_16F` | `CUDA_C_16F` |
| FP16 R2C | `CUDA_R_16F` | `CUDA_C_16F` | `CUDA_C_16F` |
| FP16 C2R | `CUDA_C_16F` | `CUDA_R_16F` | `CUDA_C_16F` |
| BF16 C2C | `CUDA_C_16BF` | `CUDA_C_16BF` | `CUDA_C_16BF` |
| BF16 R2C | `CUDA_R_16BF` | `CUDA_C_16BF` | `CUDA_C_16BF` |
| BF16 C2R | `CUDA_C_16BF` | `CUDA_R_16BF` | `CUDA_C_16BF` |

CUDA 12.9.1 specifies FP16 support from SM_53 and BF16 support from SM_80.
Those are NVIDIA API requirements, not NVK architecture claims. The NVK
low-precision Xt path has been verified on one Intel x86-64 macOS system with
one RTX 3080 (`sm_86`) only. It accepts low-precision storage and converts
values to the existing FP32 FFT stages and butterflies, then converts results
back to FP16 or BF16; it does not perform FP16 or BF16 butterfly arithmetic.
This tested path is single-device. Other GPU architectures have no low-precision
result recorded.

The CUDA 12.9.1 constraints still apply: each transformed axis must have a
power-of-two length; R2C and C2R cannot stride their real-data side; multi-GPU
transforms are unsupported; and a transform cannot span more than four billion
elements. CUDA 12.9.1 also documents that a size-1 FP16 transform cannot use
`istride > 1` or `ostride > 1`.

On the RTX 3080, the direct cuFFT Xt fixture reported 41 passing cases with
the bundled SDK headers and 41 with official cuFFT 11.4.1.4 headers. Coverage
includes FP16 and BF16 C2C, R2C and C2R at ranks 1–3, CPU DFT comparisons,
caller-owned work areas and selected streams, unnormalized inverse behavior,
capture and replay, and padded in-place R2C/C2R at ranks 1–3 with exact-boundary
guards. It also checks unit-length transforms, FP16 size-1 strided-plan
rejection, retrying a valid plan after an invalid shape on the same handle,
short caller-workspace rejection, and rejection of non-power-of-two sizes and
real-side strides. The legacy `fft_xt_workarea` regression also passes.

The PyTorch 2.8 CUDA client passes 13 FP16/complex32 cases across ranks 1–3,
including `torch.fft.fft/ifft/fftn/rfft/irfft/rfftn/irfftn` and a 16 kHz
Hann-window `torch.stft`. Its inputs are produced on one non-default stream and
consumed on another through an event dependency, and results are compared with
CPU FP64 references. The STFT output shape is `[1, 257, 97]`; its maximum
absolute error against the FP64 oracle is `0.0078222367`. This PyTorch result
does not claim BF16 FFT support.

Run both acceptance checks from the repository root, using the CUDA-enabled
PyTorch 2.8 environment linked to the NVK SDK for the second command:

```sh
make -C cuda test-cufft-low-precision
python3 cuda/tests/pytorch-toolchain/pytorch_fft_inference.py --device cuda:0
```

Both commands are repeatable hardware acceptance checks for the verified
sm_86 setup. The first runs the direct FP16/BF16 Xt fixture; the second runs
the CUDA-enabled PyTorch 2.8 client.

## Rebuild

The CUDA C source can be compiled to PTX with the repository's LLVM NVPTX
toolchain, then linked to the little-endian ELF64 sm_86 cubin with NVIDIA
nvJitLink 12.9.86:

```sh
CLANG=/path/to/llvm/bin/clang LLC=/path/to/llvm/bin/llc \
  ./cuda/kernels/cufft/build_ptx.sh
./cuda/kernels/cufft/build_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

The FFT build selects PTX 7.1 for sm_86. Cubin generation does not use the GPU.

SHA-256:

- CUDA source `fft_kernels.cu`: `30820ba43faf9cdb7b0dd8a3e1ebc33faa39df01ad01b09f008972ed32fb6eff`
- FP32 ABI header `fft32_abi.h`: `54a2a4fdfb68cd625904a721f38f12798d975e94c5cabe1a56945db7593fdffc`
- double-complex ABI header `fft64_abi.h`: `4d5951092977a02dd3e81c82be8eb5217492f21ce083cb8e6415a6fe8594c1a2`
- embedded layout ABI header `fft_embedded_abi.h`: `3859b103d13b14191286a2387840bf637614fbcc7d49d1367dfa1710bf14b78d`
- low-precision ABI header `fft_lowp_abi.h`: `288d656f62de613bcb07379680f20e2117e5d34b1618156d8faae6a6a0ec4e0c`
- PTX `fft_kernels.ptx`: `77a1d04750d14ce3811d7f8edd9b2b66e5ec9eda532358aa4a2840d378e8a0eb`
- sm_86 cubin: `0ba575c62bee12bbed1bc72a0311376e782efcb956647ccf9f1ba3fa221fef15`
