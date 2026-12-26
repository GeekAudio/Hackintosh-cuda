# cuDNN kernels

[简体中文](CUDNN-KERNELS.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

The 2D convolution kernels support forward, input gradient and filter gradient
with FP32, FP16 or BF16 storage and FP32 accumulation. All three operations
support groups, stride, symmetric padding, dilation, and alpha/beta scaling.
Zero beta skips the destination read.

The packed FP32 NCHW/OIHW path still uses the v2 kernel entries with one
104-byte launch parameter block. Each cubin also supplies three v3 entries
for FP32, FP16 and BF16. A 152-byte v3 block appends the input, weight and
output element strides in logical NCHW/OIHW axis order. This supports pitched
data tensors and packed OIHW or OHWI filters. Mixed entries also write FP32 outputs or gradients from FP16 or BF16 sources.
CUDA Graph retains the argument block by value per node. Overrides must export the selected entry with its
corresponding argument ABI.

## Forward

`conv2d_f32.cu` provides `nvk_cudnn_conv2d_f32_v2`, with one thread gathering each output element. The v3 variants perform the same gather through element strides. Mode 0 performs cross-correlation. Mode 1 reverses the filter in both spatial dimensions for mathematical convolution.

## Backward

`conv2d_backward_f32.cu` provides `nvk_cudnn_conv2d_backward_f32_v2` and three v3 variants. Each thread gathers one destination gradient element. The v2 entries use the parameter structure in `conv2d_f32_abi.h`:

- `mode & 1`: 0 for cross-correlation, 1 for convolution with the spatial filter flip.
- `mode & 2`: 0 computes dX; 2 computes dW.
- dX mode: `x` points to the dX destination, `w` to the forward weights, and `y` to dY.
- dW mode: `x` points to the forward input, `w` to the dW destination, and `y` to dY.

The host must bound each tensor and the selected gradient destination to fewer than 2^32 elements. Flat indices and divisions are 32-bit; tensor address offsets use 64-bit arithmetic. The dX inverse-stride coordinates use unsigned 32-bit arithmetic with underflow and divisibility checks. Coordinate spans must fit the host's validated signed 32-bit bounds.

## 3D convolution

The `conv3d.cu` image provides forward, input gradient and filter gradient
entries for FP32, FP16 and BF16. Each entry takes one 200-byte parameter
block. The block contains addresses, extents and element strides for the input,
filter and output tensors, plus padding, step, dilation, group count, mode
and FP32 scaling. The runtime selects the entry for the operation and storage
type. Mixed entries use the same parameter block and write an FP32 result.
Each thread gathers one destination value with FP32 accumulation.

Legacy convolution accepts symmetric padding via Nd descriptors. Backend
plans may supply different pre/post padding. Kernels use pre-padding to
locate filter taps and rely on the validated output extent for the far edge.
`NVK_CUDNN_CONV3D_CUBIN` overrides the packaged sm_86 image.

Rebuild with the same Clang, LLVM and nvJitLink used for 2D convolution.

```sh
fixture=./cuda/kernels/cudnn/conv3d
./cuda/kernels/cudnn/build_ptx.sh "$fixture.cu" "$fixture.ptx"
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 "$fixture.sm_86.cubin" "$fixture.ptx"
```

| File | SHA-256 |
| --- | --- |
| `conv3d.ptx` | `cae8a3963489873c69d63e2c84cc5be71ae95bf5cd81115c75a8e3e5e739101f` |
| `conv3d.sm_86.cubin` | `b4d480ae64adf1490aba5cd5f18b50f89457347fb56ca9d65b59f71d2bfb0f39` |

## Convolution bias gradient

The `nvk_cudnn_conv_bias_backward` entry reduces one channel per thread block
with 128 threads and a fixed FP32 reduction tree. It accepts rank-4 and rank-5
inputs with FP32, FP16 or BF16 storage. The 72-byte by-value parameter block
includes input and destination element strides, FP32 alpha and beta and the
logical reduction shape. Zero beta skips the destination read.

`NVK_CUDNN_CONV_BIAS_CUBIN` overrides the packaged sm_86 image. Rebuild with
the same toolchain used for 2D convolution.

```sh
fixture=./cuda/kernels/cudnn/conv_bias
./cuda/kernels/cudnn/build_ptx.sh "$fixture.cu" "$fixture.ptx"
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 "$fixture.sm_86.cubin" "$fixture.ptx"
```

| File | SHA-256 |
| --- | --- |
| `conv_bias.ptx` | `7d9705ea9ff8f030b74ac422b42bf450d14856b3ec18cf55d6074f225576c11e` |
| `conv_bias.sm_86.cubin` | `14811b3f421f030fd2aba4e24f117aa78429f189996cc4378a8cbf0b62b21ee5` |

## Softmax forward and backward

`nvk_cudnn_softmax_v2` takes one 160-byte parameter block by value. Each block of 256 threads reduces one INSTANCE or CHANNEL group. Forward subtracts the group maximum before computing the exponential sum. LOG returns the shifted input minus the log of that sum. Given forward output `y` and incoming gradient `dy`, backward computes `y * (dy - sum(y * dy))` for ordinary Softmax and `dy - exp(y) * sum(dy)` for LOG. The legacy API accepts FP32, FP16 and BF16 descriptors of rank 4 through 8. Rank 5 keeps independent D, H and W strides. Higher ranks fold packed spatial axes into W after checking each descriptor, including channels-last layouts and singleton dimensions. Reduction and scaling use FP32, and narrow outputs round to nearest even. Zero beta skips the destination read.

The checked-in PTX and cubin reproduced byte-for-byte with Apple Clang 21.0.0 (clang-2100.1.1.101), NVPTX-enabled LLVM `llc` 22.1.8, and NVIDIA nvJitLink 12.9.86 with the SDK’s position-independent `sm_86` default. From the repository root, select those compiler executables when rebuilding.

```sh
CLANG=/usr/bin/clang LLC=/path/to/llvm-22/bin/llc ./cuda/kernels/cudnn/build_softmax_ptx.sh
./cuda/kernels/cudnn/build_softmax_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

| File | SHA-256 |
| --- | --- |
| `softmax_f32.ptx` | `56bfa5842e3d8324b5b115e50e6718f2fe2efde60da5e6af52dd106573a10d97` |
| `softmax_f32.sm_86.cubin` | `b8f59378c4055f3fe52ad97d617303f42a0add4a952dfe8b63bd946c182cd966` |

The `nvk_cudnn_graph_softmax_fwd_v1` entry takes a 232-byte parameter block
describing rank-four score and probability tensors and up to three FP32 row
statistics. Each thread block reduces the last axis to produce probabilities,
the maximum, the shifted exponential sum and natural or base-2 LSE. A row of
negative infinities has zero probabilities and zero shifted exponential sum.

The `nvk_cudnn_graph_softmax_sink_fwd_v1` entry adds a strided per-head FP32
sink to the 248-byte parameter block. Each sink contributes one logit to
the row statistics without occupying a probability output slot.

## Pointwise forward

The pointwise kernels use FP32 arithmetic. ADD, SUB, MUL and DIV operate
on `alpha1 * X` and `alpha2 * B`. EXP and LOG apply their function to the
scaled X input. ABS, NEG, IDENTITY, SQRT, RSQRT and RECIPROCAL also read
only X. TANH, SIGMOID, ELU and SWISH use scaled X, with the descriptor's
ELU alpha or Swish beta where applicable. MIN/MAX use numeric-preferred NaN behavior by default, propagate
NaNs when requested, and order signed zero according to PTX.
ReLU applies the scale, lower and upper clips, lower slope and NaN policy.
A zero lower slope returns the lower clip even for negative infinity.

The original `nvk_cudnn_pointwise_f32` entry uses 23 scalar parameters for
dense rank-3 or rank-4 FP32 output. The `nvk_cudnn_pointwise_strided_v3` entry
uses one 160-byte by-value launch block for rank-3 through rank-5 output.
It supports independent FP32, FP16 and BF16 storage on X, B and Z, explicit
element strides, and zero strides for broadcast input axes. The
`nvk_cudnn_pointwise_strided_value_v1` entry uses the same parameter layout and
adds pass-by-value FP32 scalar support on either binary operand. Its versioned
symbol keeps older overridden cubins from treating host scalar bits as device
addresses. The `nvk_cudnn_pointwise_predicate_v1` entry handles INT32 index
generation, signed INT32 comparisons and floating-point binary selection with a
separate 160-byte parameter layout. A compare thread packs up to eight
row-major results into one byte. Selection reads only the chosen data operand
and preserves the original bits when the input and output use the same storage
type. The entries share one sm_86 cubin and context-local module cache.
The `nvk_cudnn_rng_bernoulli_v1` entry uses an 80-byte launch block to produce
strided FP32, FP16 or BF16 0/1 values from device or immediate seeds and a
device offset. Its Philox counter, word lane and comparison match the local
SDPA dropout kernels. Rebuilding the pointwise image requires the shared device
helper at `cuda/kernels/philox4x32.h`, included by the pointwise CUDA source.

The `nvk_cudnn_pointwise_softmax_v1` entry uses the 160-byte strided ABI for
the subtraction and division nodes of decomposed attention softmax. It
keeps the shifted scores at negative infinity for a fully masked row and
writes zero probabilities when both the numerator and denominator are zero.

The `nvk_cudnn_pointwise_gelu_v1` entry executes `CUDNN_POINTWISE_GELU_FWD` and
`CUDNN_POINTWISE_GELU_APPROX_TANH_FWD` using the 160-byte strided parameter
layout. It applies `alpha1` before activation and supports FP32, FP16 and BF16
storage with FP32 arithmetic. The erf-based mode evaluates the negative tail
with a continued fraction for the Gaussian tail to avoid cancellation.
The `nvk_cudnn_pointwise_gelu_backward_v1` entry executes
`CUDNN_POINTWISE_GELU_BWD` and `CUDNN_POINTWISE_GELU_APPROX_TANH_BWD`. Its
160-byte parameter block carries the strided tensors X, dY and dX, with
optional pointwise scales defaulting to 1. The backward path accepts rank-2
through rank-5 tensors, broadcasts input axes of extent 1, and computes
the analytic activation derivative times dY in FP32.
Both entry points can be resolved and reused by a dynamic kernel cache.
A pointwise image supplied through an override must expose the requested entry.

On RTX 3080, NVIDIA cuDNN Frontend tests compare both modes against separate
CPU references for FP32, FP16 and BF16. They check pitched input and output,
output padding, signed zero, infinity, and NaN. The backward tests use a
broadcast FP32 dY and capture both modes into a CUDA Graph before replaying
with updated dY. The dynamic-shape fixture restores a cache containing the
forward and backward GELU entries and reuses them for other shapes.
Run `make -C cuda test-cudnn-frontend test-cudnn-dynamic-shape` with
`CUDNN_FRONTEND_CPPFLAGS` pointing to the official headers.

The `nvk_cudnn_pointwise_activation_v1` entry executes Softplus forward and
ReLU, tanh, sigmoid, ELU, Softplus and Swish backward. It uses the existing
160-byte strided parameter block with Softplus beta in the former trailing
padding. It supports FP32, FP16 and BF16 storage with FP32 arithmetic.
Backward operations take separate X and dY tensors and support dY
broadcast. Tests use rank-2, rank-4 and rank-5 tensors and cover padded
strides, infinities, NaNs and CUDA Graph replay after changing dY. Dynamic
kernel caches use the two-byte v2 mask when they contain the new entry.
Caches containing only the previous entries keep the one-byte v1 format.

The pointwise image was built with Apple Clang 21.0.0, NVPTX-enabled LLVM
`llc` 22.1.8 and nvJitLink 12.9.86.

```sh
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_pointwise_ptx.sh
./cuda/kernels/cudnn/build_pointwise_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

| File | SHA-256 |
| --- | --- |
| `cuda/kernels/philox4x32.h` | `6fcf360b96937075c35ba4cfb7f5267b0d0807822e18d34009e33d5d52c1bab6` |
| `pointwise_f32.cu` | `2b7eb093b970a5d549b3f81458885b5515f5ff0905a01cb0fd547a22a8c8d909` |
| `pointwise_abi.h` | `3c01bd8057287b1369db9ca04e49c83d31141533d71f3a6721068d83fb47ca3e` |
| `pointwise_f32.ptx` | `cdfc429e11e893710bf6744c6629456b245e7d86e6d3caa63457a2ef4a60f4b3` |
| `pointwise_f32.sm_86.cubin` | `1941076ca4b6f8c3ee517b3cc553c6020bc2e16da384283ca20acdab2a4aba14` |

## Legacy activation forward and backward

`cudnnActivationForward` and `cudnnActivationBackward` execute sigmoid,
ReLU, tanh, clipped ReLU, ELU and Swish on positive-stride tensors of ranks
4–8. For ranks 6–8 the spatial axes must collapse to one constant stride.
Singleton axes do not affect the offset. Interleaved channels are supported.
FP32, FP16 and BF16 tensors use FP32 arithmetic, with round-to-nearest-even
when writing FP16 or BF16.
Clipped ReLU uses the descriptor's ceiling, ELU uses its alpha, and Swish
uses its separate beta parameter (default 1). The two ReLU modes respect
the descriptor's NaN policy. Both calls support alpha/beta accumulation.
Zero beta skips the destination read. In-place forward and in-place
backward (dy = dx) require matching descriptor metadata. The clipped ReLU
mask uses the open interval (0, ceiling). ELU uses the positive-side
derivative at zero. Standalone IDENTITY remains unsupported.

The `nvk_cudnn_activation_v3` entry takes one 144-byte parameter block by
value, uses a flat 128-thread launch, and computes offsets from the four
descriptor strides. It remains the rank-4 ABI. The `nvk_cudnn_activation_v4`
entry takes 160 bytes for the rank-5 layout. Ranks 6–8 use the same entry
with a flattened spatial index. Inputs and outputs may use distinct layouts.
Both kernels use 128 threads per block. Rebuild the sm_86 image with NVPTX
and nvJitLink.

```sh
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_activation_ptx.sh
./cuda/kernels/cudnn/build_activation_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

The fixture ABI is checked from both PTX and cubin at packaging time. Hardware
numerical validation is recorded separately in the compatibility report.

SHA-256:

- Activation CUDA C: `960913d6e0eac96654b4049c35550f3f5818d961a8b2685e3b4e904cb06c58a5`
- Activation PTX: `5c4d924d7e87065baae84bae90d105ce8ffd11f18d7d6646f14f679ff15436d2`
- Activation sm_86 cubin: `5d8d1b0b1778213bc5f4eb1092b6510c0c0cb5d901acf84b8f87fd5cffff9976`
- Activation ABI header: `0e533c739ad007b57c91c7aa813976b29db6d9cca99f090f6c40f134b0793ec0`
- Rank-5 activation ABI header: `093d5985ce5549a2f94ba62c37afa2253bb31992fffa45c5760ca3cccb9a9764`

## Legacy tensor transform

`cudnnTransformTensor` uses the 80-byte `nvk_cudnn_transform_tensor_v1`
entry for rank 4, the 96-byte `nvk_cudnn_transform_tensor_v2` entry for
rank 5 and the 136-byte `nvk_cudnn_transform_tensor_nd_v1` entry for ranks
6–8. The ND entry also implements bit-preserving `cudnnSetTensor` and
in-place `cudnnScaleTensor`. Each axis has an independent positive stride.
The transform requires disjoint source and destination spans. All three
entries use FP32 arithmetic for FP32, FP16 and BF16 storage, skip the old
destination when beta is zero and use 128 threads per block.

Rebuild the shared sm_86 image with the transform scripts.

```sh
./cuda/kernels/cudnn/build_transform_tensor_ptx.sh
./cuda/kernels/cudnn/build_transform_tensor_cubin.sh \
  ./cuda/build/ptxjit /path/to/libnvJitLink.so.12
```

SHA-256

- Tensor transform CUDA C `33eb423db77380502c833dff01b15e2166ece63d6c6f650f276bece693807836`
- Tensor transform PTX `c51a500712b4d8d6a6ff87df860006a4b7ed3a7bd06913225bd585f2e0e7753c`
- Tensor transform sm_86 cubin `65197b372905aebe7f94fd052badd117ccfd0a68cbdd19277c02b766681be580`
- Rank-4 and ND tensor transform ABI header `a75e9dee51055e59b1edf836377e15ff57573a8bc87924fc41010904a30e4dc4`
- Rank-5 tensor transform ABI header: `373fff6f227383f503f1661e7b93fef1f41be7859f0df604cecfbf5ca561dd74`

## Legacy batch normalization inference

`nvk_cudnn_batchnorm_inference_f32`, `nvk_cudnn_batchnorm_inference_f16_v1`,
and `nvk_cudnn_batchnorm_inference_bf16_v1` use one 128-byte parameter block
for rank-4 tensors. The `_v2` entries use a 144-byte parameter block for
rank-5 tensors. Each thread normalizes one value using device-resident scale,
bias, mean and variance. The narrow entries compute in FP32 and round the
output to its storage type. The FP16 entry reads FP32 affine parameters and
statistics; the BF16 entry reads BF16 affine parameters and statistics,
following the cuDNN 9.28.1 legacy inference type configurations. Parameter
strides broadcast the statistics over the batch and, in spatial mode, over
depth, height and width.
`NVK_CUDNN_BATCHNORM_CUBIN` overrides the bundled image. Rebuild it with LLVM
21 and nvJitLink 12.9.86:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh
```

## Legacy batch normalization training

`nvk_cudnn_batchnorm_training_f32_v4`, `nvk_cudnn_batchnorm_training_f16_v1`
and `nvk_cudnn_batchnorm_training_bf16_v1` share a 280-byte parameter block
and launch 128 threads per block. Each block processes one or more independent
normalization groups using shared-memory reductions with FP64 accumulators.
The forward paths can save FP32 mean and inverse standard deviation and update
running statistics. Their backward paths reduce scale and bias gradients before
writing individual input gradients. FP16 and BF16 loads convert to FP32, and stores round to the tensor's storage type. Affine parameters and statistics use FP32. Graph forward
and backward use the FP32 entry and support separate
channel strides for scale, bias, saved and running statistics, and gradients.
`NVK_CUDNN_BATCHNORM_TRAINING_CUBIN`
overrides the bundled image. Supply an output directory and the `training`
mode to the same rebuild script:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn training
```

## Batch normalization in a cuDNN graph

`nvk_cudnn_batchnorm_graph_f32` accepts a 128-byte argument block. Each GPU
thread processes one or more output elements and reads channel statistics
through the supplied parameter strides. The graph passes inverse standard
deviation directly. Use `NVK_CUDNN_BATCHNORM_GRAPH_CUBIN` to select an alternate
image. Rebuild the sm_86 fixture with the `graph` mode:

```sh
CLANG=clang LLC=llc PTXJIT=./cuda/build/ptxjit NVJITLINK=/path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/rebuild-batchnorm-inference.sh ./cuda/kernels/cudnn graph
```

## Rebuild

The convolution fixtures rebuild with Apple Clang 21.0.0 and LLVM llc 22.1.8. nvJitLink 12.9.86 links each PTX input into a compact sm_86 cubin. The runtime imports the prebuilt cubin through `VK_NVX_binary_import`; it does not require a CUDA compiler or JIT linker.

With a Clang and `llc` build that has NVPTX support, plus nvJitLink 12.9.86:

```sh
# Forward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit /path/to/libnvJitLink.so.12

# Backward
CLANG=clang LLC=llc ./cuda/kernels/cudnn/build_ptx.sh \
  ./cuda/kernels/cudnn/conv2d_backward_f32.cu \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
./cuda/kernels/cudnn/build_cubin.sh ./cuda/build/ptxjit \
  /path/to/libnvJitLink.so.12 \
  ./cuda/kernels/cudnn/conv2d_backward_f32.sm_86.cubin \
  ./cuda/kernels/cudnn/conv2d_backward_f32.ptx
```

Each 2D cubin exports one v2 entry with a 104-byte parameter and five v3
entries with 152-byte parameters. Both regenerated images reproduced byte for byte.

## Validation and limits

The RTX 3080 suite checked FP32, FP16 and BF16 forward, input gradients and
filter gradients against a CPU scatter reference for grouped convolutions
with pitch, dilation, padding and two storage layouts. Legacy calls and
Backend CUDA Graph replay passed 5,688 comparisons. The cuDNN Frontend also
checked 72 FP16/BF16 forward and gradient values.

| File | SHA-256 |
| --- | --- |
| `conv2d_f32.cu` | `bdff72ddb3d97bb1bcea4c39eb590ba1153a00897018ff07bad7b6858b5e4263` |
| `conv2d_f32.ptx` | `ddc2ebb52da6176afecd7cd6a28119d28f71fbca5ba2b862100d93153e3c938f` |
| `conv2d_f32.sm_86.cubin` | `35dedbe6d75a17faa6406f81b950ed94d95b99e650e172ef5e4cd8b569ddf310` |
| `conv2d_backward_f32.cu` | `86e7fba0e7b7e919688512376904ded62527619b0b709001265a199187343f63` |
| `conv2d_backward_f32.ptx` | `4f6700197cf2a1f5f55b192409e08ff1f1c0207be9a6e8bce4fdce719c1e0bf9` |
| `conv2d_backward_f32.sm_86.cubin` | `a5f22c6041ac5e629f762989bbd145d7e6f13f336d147ca86650430f0ce35bf4` |
| `conv2d_f32_abi.h` | `e10a31219ca5a72751dfd5d9c1f0897a1300c056be016100930996134c4d9e55` |
| `conv2d_device.h` | `38c9767a11b9f00296dff24cf0513e16e92d3e1b241c0794d5581f1e1ff8dea9` |


## Composite SDPA inference

`nvk_cudnn_sdpa_composite_v1` takes a 632-byte argument containing the forward bias parameters, a causal flag and the caller's fill value. One 128-thread block computes each query row. The kernel keeps up to 4,096 scores in shared memory, sums exponentials in key order and rounds probabilities to FP16 or BF16 before the value product. It preserves strided inputs and outputs. Only complete static inference graphs with private intermediate tensors qualify. Rebuild it with `kernels/cudnn/rebuild-sdpa-forward.sh` from the CUDA directory.

## Unified SDPA forward

`nvk_cudnn_sdpa_forward` takes one 576-byte parameter block defined in
`sdpa_forward_abi.h`. A 128-thread block handles one query row and one tile
of value columns. It computes the attention probabilities from Q and K
and merges key tiles using online log-sum-exp before storing the weighted
V result. Optional row statistics are written by the first column tile.
The per-row key tile uses fixed shared storage independent of sequence length.
The optional left and right diagonal bands intersect with the padding range
before tiling the keys. The ABI carries the bounds and each band's optional
query/KV length inputs. Device INT64 seed/offset drive the shared Philox
Bernoulli mask and the optional FP32 RNG dump.

The `nvk_cudnn_sdpa_forward_bias_v1` entry takes a 624-byte parameter
block with the original forward parameters and a strided bias view.
It adds FP32, FP16 or BF16 bias to the scaled scores before online
softmax. Broadcast axes use zero strides. Fully masked key tiles add
zero weight, and a fully masked row writes zero output and exponential
sum, with negative infinity for the maximum and log-sum-exp.

The `nvk_cudnn_sdpa_forward_sink_v1` entry uses a 640-byte parameter block
for the existing bias layout plus one FP32 sink logit per query head. It
initializes the online softmax from that logit with a zero weighted value.
Visible keys retain their original dropout indexing.

Run `./cuda/kernels/cudnn/rebuild-sdpa-forward.sh` with LLVM NVPTX, the
`ptxjit` worker and nvJitLink. The script checks for sm_86, PTX 7.1, the
parameter ABI, and reproducible PTX/cubin bytes. The SDK packager verifies
the fixture hashes and ABI. `NVK_CUDNN_SDPA_FORWARD_CUBIN` can override the
bundled cubin for local tests.


## Unified SDPA backward

The `nvk_cudnn_sdpa_backward_q`, `_k`, and `_v` entries take one 832-byte
parameter block defined in `sdpa_backward_abi.h`. Each gradient tile has
a single owning block. The kernels recompute the probabilities from Q, K
and saved natural-log LSE. They use saved O and dO for the row-wise
softmax derivative and reuse the forward padding and band geometry. The
dQ kernel also writes the FP32 row derivative and dQ accumulator when a
matched Frontend graph exposes those intermediate buffers. For seeded dropout,
all three kernels regenerate the same mask used by forward.

The versioned `_q_bias_v1`, `_k_bias_v1`, `_v_bias_v1` and `_dbias_v1`
entries use a 952-byte parameter block. They add broadcastable bias to the
scaled score during probability recomputation. The dBias kernel gathers the
unscaled softmax gradient over the broadcast axes and writes one final value
per output element.

The `nvk_cudnn_sdpa_backward_dsink_v1` entry uses a 992-byte parameter block.
Each block reduces `exp(sink - LSE) * dot(dO, O)` over queries and batches
for one head. The launch chooses the sign from the requested operation.
The original dQ, dK, dV and dBias entries reuse the sink-inclusive LSE.

Run `./cuda/kernels/cudnn/rebuild-sdpa-backward.sh` to reproduce the
PTX 7.1 and sm_86 images with LLVM NVPTX and nvJitLink. The SDK verifies
each entry ABI. `NVK_CUDNN_SDPA_BACKWARD_CUBIN` overrides the
bundled image for local testing.
## Legacy FusedOps BN finalize inference

The legacy `cudnnFusedOps*` compatibility surface exports the 12 lifecycle
functions declared by cuDNN 9.28.1. This implementation currently creates a
plan only for `CUDNN_FUSED_BN_FINALIZE_STATISTICS_INFERENCE`. It accepts FP32
rank-4 or rank-5 per-channel tensors in spatial or spatial-persistent mode,
with independently optional output scale and bias tensors and zero workspace.
For each channel, it computes `eqscale = scale / sqrt(variance + epsilon)` and
`eqbias = bias - mean * eqscale`, where epsilon must be at least the official
minimum (zero in cuDNN 9.28.1). A null output parameter suppresses only that
output; a null const parameter selects the API's documented default.

`build_bn_finalize_f32_ptx.sh` uses the repository LLVM NVPTX pipeline, and
`build_bn_finalize_f32_cubin.sh` links the PTX into an sm_86 cubin with the
project `ptxjit` worker and nvJitLink. `verify_bn_finalize_f32.sh` checks the
entry ABI and rejects PTX local/stack storage. The static fixture compiles
against the official header and runs a CPU numerical oracle. The executable
GPU fixture is `tests/run_cudnn_legacy_fusedops_bn_finalize_gpu.sh`; GPU
execution remains a separate validation gate.

| File | SHA-256 |
| --- | --- |
| `bn_finalize_f32.ptx` | `da842c5b71e9019bc033b668c7957d5d333d2b3326421c066c4ebd153e05c0a4` |
| `bn_finalize_f32.sm_86.cubin` | `000c67da332511e501daebd4092347b7fda440f28f9de9fdadcd6148f49d63dd` |
