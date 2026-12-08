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

- CUDA source: `caaa172b036bd9f757035d4192cb847f22526aa5258dd1d54441a06a1f3fc0cf`
- double-complex ABI header: `4d5951092977a02dd3e81c82be8eb5217492f21ce083cb8e6415a6fe8594c1a2`
- PTX: `cf35f595b005177a100a448234c86b846200155157e6859241cf840cb909bdb0`
- sm_86 cubin: `1f5ebc7b35984625e5c3452b78e2cfc6c5975eeb43ca56ab06284741d2af10eb`

- Embedded layout ABI header `3859b103d13b14191286a2387840bf637614fbcc7d49d1367dfa1710bf14b78d`
