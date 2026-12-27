# NVK-backed CUDA Compatibility SDK for Intel macOS

[简体中文](SDK-GUIDE.zh-CN.md)

Archived development reference. See the [experiment index](README.md) for scope.

The project prioritizes local LLM inference, including GPU offload,
correctness and inference throughput. See the [inference release guide](../inference/README.md)
and [supported configurations](../INFERENCE-COMPATIBILITY.md). Training and fine-tuning
are outside the release support scope. Their source and tests remain experimental.

This experimental SDK lets native x86-64 macOS programs call a limited CUDA-compatible C API and run compatible NVIDIA `sm_86` cubins on the installed NVK driver. It builds host libraries with Apple Clang. It is not the NVIDIA CUDA Toolkit, and an API symbol in the headers does not imply support for the full CUDA API.

See [COMPATIBILITY.md](SDK-API-VALIDATION.md) for the implemented API ranges, hardware evidence, and current validation limits.

The fixtures cover CUDA Graph node removal and executable child replacement,
real and complex Cholesky, and PyTorch CUDA compiler and cuDNN discovery.
The cuDNN 9.28.1 compatibility library covers selected legacy and Backend C
operations. A native PyTorch 2.8 Python extension initializes the RTX 3080 and
executes CUDA vector arithmetic, elementwise autograd, cross-stream event tests, graph replay,
classic cuBLAS matrix products and gradients across two host threads, real and
complex LU solves and gradients, selected SVD paths and FP32 cuDNN convolution
training. Use the compatibility
matrix to check framework coverage.

## Requirements

- Intel x86-64 macOS with Xcode Command Line Tools.
- The HighDelay/GeekAudio NVK driver and a compatible NVIDIA GPU. RTX 3080 / GA102 `sm_86` is the tested configuration.
- Khronos Vulkan-Headers, available at `~/Vulkan-Headers/include` by default. Set `VULKAN_HEADERS` to another checkout when needed.
- For the included binary fixtures, no CUDA Toolkit is needed. Device images are prebuilt and target `sm_86`.

The SDK loads its optional `renderer/libvulkan_nouveau.dylib` in the calling process. SDKs without that file use `/Library/GPUBundles/nvmtl/libvulkan_nouveau.dylib`. Set `CUDA_VK_ICD_LIBRARY` to an absolute dylib path to override either choice. The Vulkan implementation must expose an NVIDIA device, buffer device addresses, and `VK_NVX_binary_import`.

CUDA module-global address and symbol copies require the NVK module-global bridge. The large-cubin SDK includes this bridge. For custom builds, the [renderer patch](../renderer/nvk-module-globals.patch) applies to HighDelay/nvidia-macos-driver-nvk at `ba557f12bf1d53748a5167f1bdc46b970c906e74`. Build it from that driver checkout, then select the resulting renderer when running the [device-global regressions](../tests/device_globals/README.md).

On sm_86 the SDK compilers lower [PTX `cvta`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cvta) conversions between generic addresses and local or CTA shared memory to arithmetic using NVK's window bases. This works on the tested system renderer even when it leaves the CUDA window constants unset. Explicit device code in existing cubins is unchanged. Rebuild from PTX if an older image depends on those constants. This conversion does not provide the separate module-global bridge.

Use `make -C cuda test-generic-address-spaces` for the bundled cubin. With `NVK_CUDA_NVJITLINK` set, run `make -C cuda test-ptx-address-spaces test-nvjitlink-public` to exercise runtime PTX compilation and cross-module linking from data and files. The first two address probes check 128 reversed shared values and 128 local pointers passed to another device function.

## Build and run

```sh
make -C cuda
make -C cuda probe
make -C cuda test
```

The build directory defaults to `cuda/build`; override it with `OUT=...`. `probe` reports the detected device. `test` runs vector, GEMM, Runtime launch-configuration, function-resource, cuBLAS/cuBLASLt, cuDNN, asynchronous-memory, cuFFT, cuSOLVER, cubin/fatbin/PTX-loading, and Clang host-launch checks and requires the NVK driver and GPU. The cuBLAS, cuBLASLt, cuDNN, cuFFT, and cuSOLVER libraries find their bundled cubin fixtures relative to the SDK by default. Override those paths with `NVK_CUDA_GEMM_CUBIN`, `NVK_CUBLASLT_GEMM_CUBIN`, `NVK_CUDNN_CUBIN`, `NVK_CUFFT_CUBIN`, `NVK_CUSOLVER_CUBIN` (Cholesky), or `NVK_CUSOLVER_LU_CUBIN` when storing images elsewhere.

### Bundle NVK for precompiled PyTorch modules

For the Intel Mac `sm_86` SDK, obtain the original [v0.2.3 ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/v0.2.3/Hackintosh-cuda-v0.2.3.zip) and [warmup v4 ZIP](https://github.com/GeekAudio/Hackintosh-cuda/releases/download/rtx5060-warmup-test-v4/Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip). From the repository root, after building the SDK, run the following command.

```sh
bash cuda/package-sdk.sh --large-cubin-renderer \
  Hackintosh-cuda-v0.2.3.zip Hackintosh-cuda-v0.2.3-RTX5060-warmup-test-v4.zip
```

This offline option verifies both ZIPs. It uses the signed NVK library from v4 and reconstructs its source inputs from the base release and the section-table patch. CUDA libraries and GPU kernels come from your current SDK build. The resulting archive ends in `-nvk-large-cubin.tar.gz`. Omitting renderer options retains the system NVK path.

Extract the SDK, change to its root and run `python3 tests/sdk_renderer.py`. It checks the loaded library paths, imports a 5,282-section module, and verifies GPU results, address spaces and context events. With clang and `NVK_CUDA_NVJITLINK` configured, add `--external-call --module-globals` for cross-module calls and device symbols. See [Qwen3 inference](QWEN3-HF-PRETRAINED-ACCEPTANCE.md) for the separate PyTorch and model requirements.

## API coverage

CUPTI launch activities are available through `libcupti_nvk.dylib` and the
`libcupti.dylib` alias. The SDK ships local Activity headers. Run
`make -C cuda test-cupti-activity-gpu` to check Runtime, Driver and Kernel9
correlation with the selected NVK renderer.
[Supported CUPTI activities](SDK-API-VALIDATION.md#cupti-launch-activities)

| Library | Supported subset |
| --- | --- |
| `libcuda_nvk.dylib` | Device query and UUID, a refcounted primary context plus one explicit context at a time, a current-context stack, device and pinned-host allocation, synchronous and asynchronous copies, byte memset, PTX/cubin linking, module/function lookup, and kernel launch on the default stream or an explicit stream. See [`cuda_subset.h`](../cuda_subset.h). |
| `libcudart_nvk.dylib` | Basic device, device and pinned-host allocation, synchronous and asynchronous copy, memset, synchronization, error APIs, `cudaLaunchKernelExC`, `cudaFuncGetAttributes`, and Clang-generated launch stubs for registered prebuilt cubins. Includes a CUDA 12.9 `cudaDeviceProp` v2 ABI, selected device attributes, pointer classification, budget-backed `cudaMemGetInfo` when `VK_EXT_memory_budget` is available, and CUDA Graph stream capture and replay. |
| `libnvrtc_nvk.dylib` | A macOS client can compile CUDA C++ with NVIDIA NVRTC, query its supported architectures, and retrieve PTX, CUBIN, device LTO IR, logs and lowered template names. |
| `libnvJitLink_nvk.dylib` | A macOS client can link separately compiled GPU code with the NVIDIA 12.9 device linker. The public library and its worker run in user space. |
| `libnvvm_nvk.dylib` | Public NVVM program, module, verify, compile, result and diagnostic APIs. The default worker uses Darwin LLVM NVPTX. Setting `NVK_CUDA_LIBNVVM` selects NVIDIA's Linux x86-64 compiler. |
| `libcublas_nvk.dylib` | `cublasSgemm_v2`, `cublasGemmEx`, `cublasSgemmStridedBatched`, and `cublasGemmStridedBatchedEx` use the shared GEMM kernels. `GemmEx` supports FP32, FP16, and BF16 input storage with `CUBLAS_COMPUTE_32F` and limited output/algorithm combinations. `cublasStrsmBatched` supports FP32 left/right triangular solves, upper/lower matrices, N/T/C operations, unit/non-unit diagonals, device-resident pointer arrays and a host or device `alpha`. Graph replay reads a device scalar on the handle stream. |
| `libcublasLt_nvk.dylib` | 16 cuBLASLt entry points for handles, matrix layouts, matmul descriptors/preferences, one heuristic result, and `cublasLtMatmul`. GEMM covers FP32, FP16, BF16, and tensorwise-scaled FP8 on sm_86 with FP32 compute, row/column-major layouts, transpose, and strided batches/broadcast. The FP8 BIAS subset is listed below. |
| `libcudnn_nvk.dylib` | cuDNN 9 legacy C subset plus a limited Backend C operation-graph path for batch normalization inference and training (forward and backward), convolution, matmul, and pointwise operations. Convolution supports rank-4 and rank-5 FP32/FP16/BF16 data with independent positive strides and packed OIHW/OHWI or OIDHW/ODHWI filters; matmul supports ranks 2–4 with positive nonoverlapping padded/transposed matrix strides and broadcast batch axes. Forward convolution supports groups, both modes, stride, symmetric padding, dilation, alpha/beta, and implicit-GEMM with zero convolution workspace. Backward-data and backward-filter use `ALGO_1`. Legacy batch normalization supports rank-4/rank-5 FP32/FP16/BF16 inference, training, backward and BatchNorm Ex for `CUDNN_BATCHNORM_OPS_BN`. Six activation modes support ranks 4–8 in FP32, FP16 and BF16. Ranks above five require packed spatial axes. 2D/3D pooling and Softmax have the documented datatype/rank limits in the validation record. Graph plans support virtual intermediates, engine/heuristic selection, workspace, and variant packs. |
| `libcufft_nvk.dylib` | The verified subset covers FP32/FP64 rank-1 through rank-3 transforms, single-device Xt plans, caller-allocated work areas, and stream selection. FP16/BF16 Xt input/output storage is also verified on one RTX 3080 (`sm_86`); transforms use FP32 stages and butterflies. This low-precision scope is single-device and has no result for other GPU architectures. See the [compatibility matrix](SDK-API-VALIDATION.md#cufft-low-precision-and-pytorch-fft) for constraints and PyTorch FP16 coverage. |
| `libcusolver_nvk.dylib` | Real FP32/FP64 dense Cholesky and LU for the typed, X, and deprecated generic APIs. LU supports rectangular factorization with optional 1-based pivots and square solves with multiple right-hand sides and N/T/C operations. Both use column-major matrices, handle streams, and zero external workspace. The GPU tests are `bin/cusolver_cholesky` and `bin/cusolver_lu`. |
| `libcusparse_nvk.dylib` | Generic real FP32/FP64 CSR and CSC SpMV and strided-batch SpMM, matrix and vector descriptors, host/device scalars and CUDA stream selection. Run `bin/cusparse_spmv` and `bin/cusparse_spmm` to check the hardware paths. |

CUDA Driver and Runtime calls work from multiple host threads sharing one primary context. Each thread's current-context stack can push and pop the primary and one explicit context. Stream, event, and context synchronization wait for submitted GPU work while other host threads can issue Driver calls. Classic cuBLAS permits multiple host threads to use a handle while its CUDA context is current on each thread. `cuDeviceGetUuid` reports the device UUID. The Runtime lazily retains and sets the device primary context, normally holding its reference for the process lifetime; it reuses the handle after `cuCtxSetCurrent(NULL)` and reacquires if an external release invalidates it. `cuDevicePrimaryCtxRelease_v2` releases primary contexts; `cuCtxDestroy_v2` destroys explicit contexts. A final primary release leaves a current context active until it is cleared or switched away. The Driver and Runtime entry-point resolvers select two-argument `cuStreamGetCtx` for requested CUDA API versions before 12.5 and three-argument `cuStreamGetCtx_v2` from 12.5 onward; green contexts are not implemented. `cudaMemGetInfo` queries live Vulkan heap budget and usage through `VK_EXT_memory_budget`; it is available only when the Vulkan device exposes that extension. Kernels, device copies, and byte fills on explicit streams are submitted asynchronously to one ordered Vulkan compute queue. Pinned-host transfers use coherent host allocations and can complete asynchronously. Pageable HtoD uses backend-owned staging, while pageable DtoH completes before the call returns. Stream and event queries report completion from GPU fences. Pinned-host allocation supports only the documented Runtime and Driver flags. cuBLAS, cuDNN, cuFFT, and cuSOLVER support stream selection. Adjacent independent kernels on different explicit streams in the same context can overlap inside one command buffer. A shared barrier orders subsequent operations. Same-stream work, event dependencies, default streams and graph replay retain their ordering. Per-kernel tracing and a submit batch of one disable pairing. Set `NVK_CUDA_STREAM_OVERLAP=0` before startup for a serial comparison. Actual overlap depends on device resources and the renderer. CUDA Graph supports stream capture, event-based forks and joins, event record and wait nodes, instantiation, compatible executable updates, and asynchronous replay. A cuDNN OperationGraph describes tensor operations and dependencies for a cuDNN execution plan. The headers under `include/` describe these subsets. They are not full NVIDIA SDK headers; unsupported API calls, data types, layouts, algorithms, and stream modes are outside the implementation. The available convolution routines can participate in a narrow training loop, but do not provide the complete cuDNN training ecosystem. The compatibility matrix tracks open API coverage in cuBLAS, cuDNN, cuSPARSE, cuSOLVER, and NVRTC, as well as CUDA-enabled PyTorch.

The legacy and versioned `cuDevicePrimaryCtxReset` entry points clear the
primary context's resources and preserve the caller's Driver retain references
for release. `cudaDeviceReset` and `cudaThreadExit` reinitialize the Runtime
on demand and preserve live stream-ordered pool allocations. If an explicit
Driver context is current, Runtime reset clears its internal launch state and
keeps its Driver resources available. See the [reset tests and scope](SDK-API-VALIDATION.md#device-reset-and-context-lifetimes).

CUDA 12.9 per-thread default-stream calls use the selected stream for linear and pitched memory copies, byte fills and kernel launches. See the [transfer completion rules and tests](SDK-API-VALIDATION.md#per-thread-default-stream-memory-and-launches).

Driver and Runtime elapsed-time calls read GPU timestamps recorded on the
shared NVK queue. Both the original and CUDA 12.8 versioned entry points return
milliseconds. Event creation supports blocking synchronization and disabled
timing. See the [event timing tests and limits](SDK-API-VALIDATION.md#cuda-event-timing).

### Compile CUDA C++ at runtime

Run `bin/cache-nvrtc` in the extracted SDK to cache NVIDIA NVRTC 12.9.86 and its matching builtins. Use `bin/cache-nvrtc --wheel /path/to/wheel.whl` for an offline installation. The helper checks the wheel and the extracted files against pinned SHA-256 digests. The SDK ships a Mach-O `libnvrtc.dylib` and an x86-64 worker. Each compilation loads the original compiler from the user cache. A custom cache can be selected with absolute paths in `NVK_CUDA_LIBNVRTC` and `NVK_CUDA_NVRTC_BUILTINS`.

Pass source and optional headers to `nvrtcCreateProgram`, then call `nvrtcCompileProgram`. The option `--gpu-architecture=sm_86` produces an image retrievable with `nvrtcGetCUBINSize` and `nvrtcGetCUBIN` and directly loadable with `cuModuleLoadData`. Use `--gpu-architecture=compute_86` for PTX. The Driver uses an external nvJitLink to load PTX on this GPU. For a C++ template kernel, register its expression before compilation and request its lowered name before loading the function.

From the extracted SDK, run the native client with a compatible nvJitLink library selected. The second command requires the Numba 0.59.1 environment described below.

```sh
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 ./bin/nvrtc_compile_run
./bin/numba-cuda-python ./tests/numba_nvrtc.py
```

The native client source is in [the NVRTC example](../tests/nvrtc_compile_run.c). To build a client, add the SDK include directory and link with `-L"$SDK/bin" -lnvrtc -lcuda` and an appropriate runtime search path. The reference interface is documented in [NVIDIA NVRTC 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvrtc/index.html).

### Link separately compiled CUDA device code

Install the two matching compiler components with `bin/cache-nvrtc` and `bin/cache-nvjitlink`. Each accepts `--verify` for a local check or `--wheel FILE` for an offline install. The SDK includes the macOS libraries and workers. The cache helpers install the original NVIDIA 12.9.86 x86-64 compiler libraries separately.

Compile each CUDA C++ translation unit with NVRTC using `-dlto` and `--relocatable-device-code=true`. Read each binary with `nvrtcGetLTOIRSize` and `nvrtcGetLTOIR`. Create an nvJitLink handle with `-lto` and `-arch=sm_86`, then add the units as `NVJITLINK_INPUT_LTOIR`. After `nvJitLinkComplete`, copy the linked cubin with `nvJitLinkGetLinkedCubin` and load it with `cuModuleLoadData`. A native client links with `-lnvrtc -lnvJitLink -lcuda`. [NVIDIA nvJitLink 12.9](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

From the extracted SDK, compile the two example translation units and pass them to the linker and GPU test.

```sh
./bin/nvrtc_lto --emit-dir ./nvrtc-lto
./bin/nvjitlink_public --lto-dir ./nvrtc-lto
```

To repeat the cross-module SAXPY check with NVIDIA's unmodified CUDA Samples v12.9, download the pinned sample and run the command below. The verifier compares all 4,096 values at the precision the sample prints. [NVIDIA jitLto source](https://github.com/NVIDIA/cuda-samples/blob/cab7c66b4fcf35b09ea8fbc4c3c1a9272e92d997/Samples/4_CUDA_Libraries/jitLto/jitLto.cpp)

```sh
python3 tests/verify_jit_lto_sample.py /path/to/jitLto.cpp
```

### Driver entry-point lookup

Applications can request a Driver function by its base name, API version and default-stream flags through `cuGetProcAddress`, `cuGetProcAddress_v2` or `cudaGetDriverEntryPointByVersion`. The four-argument Driver ABI starts at CUDA 11.3. The five-argument form adds a query status in CUDA 12.0. Lookup works before initialization. Ordinary context creation selects the 3-, 5- or 4-argument function according to the requested version. SM affinity and graphics-shared contexts are unsupported. The per-thread stream flag selects matching launch, transfer and event entry points where available. GPU work still uses one ordered compute queue. Run `bin/driver_proc_address cuda/kernels/vector_add.sm_86.cubin` from the SDK to exercise lookup and a guarded kernel launch.

### Context events and stream callbacks

Use `cuCtxRecordEvent(ctx, event)` to snapshot prior work in a context, including nonblocking streams and per-thread defaults. Create the event in that context. `cuCtxWaitEvent(target, event)` orders future submissions in the target context after that snapshot without waiting on the calling CPU thread. The primary context and one explicit context can exchange these dependencies on the same device. Neither call changes the current context. Subsequent recordings leave existing waits intact.

Use `CU_EVENT_DISABLE_TIMING` when only ordering matters. Timed events enqueue a timestamp on the single shared NVK queue. Independent GPU execution across queues and green contexts are unavailable. Finish capture before recording or waiting on a context event. A conflict invalidates the affected captures.

For a host notification with a completion status, call `cuStreamAddCallback` or `cudaStreamAddCallback` with zero flags. Keep the user data alive through callback completion. The worker can serialize callbacks from different streams. Do not call CUDA or wait on later GPU work from the callback. During graph capture, use `cuLaunchHostFunc` or `cudaLaunchHostFunc` for a host function without a status argument.

[Example and regression](../tests/context_events.c) · [NVIDIA context API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html) · [NVIDIA stream API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__STREAM.html)

### Prepare a CUDA graph for replay

Use `cudaGraphInstantiateWithParams` or `cuGraphInstantiateWithParams` with a zero-initialized parameter record. To prepare commands during instantiation, set the upload flag and the upload stream. To prepare an existing executable later, call `cudaGraphUpload` or `cuGraphUpload`. Upload is ordered on the selected stream. Use an event or synchronize that stream to observe completion. No graph kernel, host callback, allocation or free node executes during upload.

```c
cudaGraphInstantiateParams p = {0};
p.flags = cudaGraphInstantiateFlagUpload;
p.uploadStream = stream;
cudaGraphExec_t exec = NULL;
cudaError_t status = cudaGraphInstantiateWithParams(&exec, graph, &p);
if (status == cudaSuccess) {
    status = cudaGraphLaunch(exec, stream);
    cudaGraphExecDestroy(exec);
}
```

Check `result_out` and `errNode_out` (Driver `hErrNode_out`) on failure. The upload flag is a one-time action and is omitted by `cudaGraphExecGetFlags` and `cuGraphExecGetFlags`. Auto-free and node-priority flags persist. The current queue has only priority zero. Device-side graph launch is unsupported.

For host launches, NVK records up to 64 consecutive kernels per reusable command buffer, preserving barriers between kernels. Each child graph is prepared separately. Host nodes and copies are dispatched during replay. Editing or disabling a kernel invalidates its group. A whole-graph update discards the previous preparation. Replay still works after either update, and another upload prepares the changed commands. Kernel tracing uses fresh commands for per-launch timestamps.

[Driver graph API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__GRAPH.html) · [Runtime graph API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__GRAPH.html) · [GPU test](../tests/graph_upload.c)

Uploaded groups reuse their kernel validation while the module and function settings remain unchanged. Unloading a module or changing a dynamic shared-memory limit forces another check before replay. Copies, events and allocation nodes still run their own preflight. A failure prevents submission of earlier nodes in that launch.

Run the following from an extracted SDK to measure ordinary and uploaded replay. Each pair uses the same stream and buffers, with alternating order. The CSV reports mean microseconds per launch within each batch. Submission time includes any queue backpressure. Total time includes the final stream synchronization. Neither column includes initialization, upload, warmup or result verification.

```sh
./bin/graph_replay_timing ./cuda/kernels/vector_add.sm_86.cubin > replay.csv
```

### Pointer queries and synchronous copies

Use `cuCtxGetApiVersion` to query a live context or pass NULL for the current context. The context ABI is 3020 for the supported wide-pointer contexts. The separate driver version query reports the interface level.

Use `cuPointerGetAttributes` to read a batch under one driver lock. A pointer outside the CUDA registry returns zeroed outputs in this call. For the same pointer, `cuPointerGetAttribute` returns an error. A pinned allocation can have distinct host and device addresses. The Driver classifies the GPU alias as a device copy endpoint. `cudaPointerGetAttributes` reports host storage with both aliases. Externally registered host memory has no GPU alias in this implementation.

For virtual memory, check the reservation with `RANGE_START_ADDR` and `RANGE_SIZE`, then inspect `MAPPED`, `MAPPING_BASE_ADDR`, `MAPPING_SIZE` and `ACCESS_FLAGS`. A physical mapping can exist without GPU access. Memory pool reuse changes the allocation's `BUFFER_ID` even when the underlying `MEMORY_BLOCK_ID` stays the same.

Set `CU_POINTER_ATTRIBUTE_SYNC_MEMOPS` to an unsigned 1 or 0 through `cuPointerSetAttribute`. Enabling it retires pending synchronous copies on the allocation. Explicit asynchronous operations retain their stream semantics. The Linux P2P token query remains unsupported.

[Driver pointer API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__UNIFIED.html) · [Context API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__CTX.html) · [Runtime pointer API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__UNIFIED.html)

### Copies with inferred directions

Use `cuMemcpy(dst, src, bytes)` or `cuMemcpyAsync(dst, src, bytes, stream)` for linear copies. Cast a CPU pointer through `uintptr_t` to `CUdeviceptr`. The Driver checks allocation metadata and host page permissions to select the direction. Registered read-only buffers may be sources. Pageable endpoints can require CPU staging or a wait.

For a pitched transfer, set either memory type to `CU_MEMORYTYPE_UNIFIED` and put that address in `srcDevice` or `dstDevice`. Specify pitches and X offsets in bytes. Each row must fit and be accessible. CUDA Graph capture requires CUDA-allocated pinned host buffers and stores the resolved direction. Keep the buffers alive across replays.

This SDK supports copy direction inference on its own allocations. A kernel accessing pinned storage still needs the device alias from `cuMemHostGetDevicePointer`. The Driver and Runtime unified-addressing attributes report zero. Managed allocation and transparent migration are unavailable. [NVIDIA memory management](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html)

### CUDA arrays

Use `cuArrayCreate` or `cudaMallocArray` for 1D and 2D storage. Use `cuArray3DCreate` or `cudaMalloc3DArray` for volumes, layers and cubemap faces. A zero height denotes 1D storage and a zero depth denotes a non-layered 1D or 2D allocation. The Driver and Runtime share the same opaque handles in a CUDA context. Release each array once with `cuArrayDestroy` or `cudaFreeArray`.

The SDK stores dense arrays in private device buffers. It accepts one, two or four equal-width channels of signed or unsigned 8-, 16- or 32-bit integers, FP16 or FP32. Layered arrays and cubemaps support descriptor queries and transfers. Texture sampling, surface access, compressed formats and planar formats remain unsupported.

| API | Horizontal offset on an array | Copy width |
| --- | --- | --- |
| Driver 1D, 2D and 3D copies | Bytes | Bytes |
| Runtime 1D and 2D copies | Bytes | Bytes |
| Runtime 3D copies with an array | Elements | Elements |
| Driver and Runtime 3D batches with an array | Elements | Elements |

Byte offsets and widths must cover whole array elements. For example, an RGBA8 region five pixels wide uses 20 bytes in `cudaMemcpy2DToArray` and a width of 5 in `cudaMemcpy3D`. A pointer's pitch in `cudaPitchedPtr` is always in bytes. Keep array handles alive through every graph replay. See the [array regression](../tests/cuda_arrays.c).

### Mipmapped arrays and deferred storage

Create a chain with `cuMipmappedArrayCreate` or `cudaMallocMipmappedArray`. Get the zero-based level handle with `cuMipmappedArrayGetLevel` or `cudaGetMipmappedArrayLevel`. Each level halves the nonzero spatial dimensions, rounding down to a minimum of one. Layer counts and cubemap faces stay fixed. The SDK clamps the requested count to at least one and stops when the largest spatial axis reaches one. Level handles are borrowed. Keep the parent alive for graph replay, then release the parent with `cuMipmappedArrayDestroy` or `cudaFreeMipmappedArray`.

For deferred 2D, layered 2D and 3D storage, first check `cudaDevAttrDeferredMappingCudaArraySupported`. This requires an NVK renderer with sparse buffer binding.

1. Allocate with `cudaArrayDeferredMapping` or `CUDA_ARRAY3D_DEFERRED_MAPPING`. Request the size and alignment with `cudaArrayGetMemoryRequirements` for a standalone array or `cudaMipmappedArrayGetMemoryRequirements` for the complete chain. The Driver exposes the corresponding `cu` functions. Ordinary allocations and individual level handles reject these queries.
2. Allocate a pinned device tile pool with `cuMemCreate` and `allocFlags.usage = CU_MEM_CREATE_USAGE_TILE_POOL`. Use the reported size and an aligned pool offset. An unmapped resource accepts descriptor queries but rejects transfers.
3. Submit `cuMemMapArrayAsync` with the standalone or parent handle, generic memory handle, device mask 1 and zero flags. Each deferred resource may occur only once per list. The current backend drains prior work and waits for the NVK sparse-bind fence before returning. Do not depend on overlap with computation.
4. Unmap with a zero handle and offset before destroying the array. A successful mapping retains the physical storage if the caller releases the pool handle. Keep the pool handle if you need to remap its contents later.

See the [mapping client](../tests/mipmapped_arrays.c), [Driver memory API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html) and [Runtime memory API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html).

### Sparse array tiles

Check `cudaDevAttrSparseCudaArraySupported` before requesting `cudaArraySparse` or `CUDA_ARRAY3D_SPARSE` on a 2D, layered 2D or 3D array. Choose either sparse or deferred mapping. Use `cudaArrayGetSparseProperties` on a standalone array or `cudaMipmappedArrayGetSparseProperties` on the parent. The Driver provides the equivalent `cu` queries. Individual level handles are for transfers.

- Allocate a device tile pool as above. On this backend each tile occupies 64 KiB. Use the returned element dimensions for offsets and extents, including the full tile at a partial edge. Copies must stay inside the logical array.
- For `CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_SPARSE_LEVEL`, select a level and layer. Use Z offset 0 and depth 1 for 2D. A single `cuMemMapArrayAsync` list can cover several disjoint rectangles in one array. Each rectangle consumes consecutive physical pages in X, Y, Z order with X changing fastest.
- When `miptailSize` is nonzero, use `CU_ARRAY_SPARSE_SUBRESOURCE_TYPE_MIPTAIL` for levels from `miptailFirstLevel` onward. All layers share one tail. Set layer 0 and give a page-aligned byte offset and size inside the tail. A standalone array smaller than one tile in any spatial dimension uses this path too.

The call waits for the NVK bind fence. Map every page a copy touches before capture and replay. A missing page returns `CUDA_ERROR_NOT_MAPPED` before any part of that copy is submitted. Unmap all regions before freeing the parent. See the [sparse array client](../tests/sparse_arrays.c).

### Batched copies

Use `cuMemcpyBatchAsync` or `cudaMemcpyBatchAsync` for independent linear copies. A group starts at each entry of `attrsIdxs`. The first index must be zero, and subsequent indices must increase and stay below the copy count. For example, indices `{0, 4, 9}` select three groups for a batch of 13 copies. Do not put dependent copies in the same batch.

`cuMemcpy3DBatchAsync` and `cudaMemcpy3DBatchAsync` accept pointers and arrays. With two pointers, width and row length are measured in bytes. With an array, both use the array element size. Two arrays must have the same element size. A zero row length or layer height selects the matching extent. All three dimensions must be positive. Use a non-legacy stream. The per-thread variants map a null stream to the per-thread default.

Choose stream order when a prior operation produces the source. For a short-lived source, use the during-call order to complete all reads before return. This mode may wait for the stream and cannot be captured. The any-order option permits deferred reads, so keep the source alive through completion. The overlap flag is a hint. Location hints are ignored for the supported fixed-location buffers.

The SDK validates every item before submission. A per-copy error reports its zero-based index through `failIdx`. A batch-wide error reports `SIZE_MAX`. A GPU error after submission can leave earlier operations queued. [Driver API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-driver-api/group__CUDA__MEM.html) · [Runtime API](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-runtime-api/group__CUDART__MEMORY.html)

### CUDA Runtime launch configuration and function attributes

`cudaLaunchKernelExC` launches a registered kernel through the ordinary Runtime stream path. It accepts a configuration with no attributes or `cudaLaunchAttributeIgnore`. Known CUDA launch attributes outside that no-op value return `cudaErrorNotSupported`; unknown IDs and malformed configurations return errors. Cluster launches, programmatic dependent launch, and CUDA Graph launches are not implemented.

`cuFuncGetAttribute` reads values established by loaded cubin metadata and device limits. This includes resource and image fields such as registers, shared/local/constant bytes, PTX/binary versions, and maximum threads when the resource scan can prove them. It returns `CUDA_ERROR_NOT_SUPPORTED` when an individual value is not established. Runtime `cudaFuncGetAttributes` gathers multiple fields together, so it can fail when a required field is unavailable. For cubins without recorded ptxas options, the individual cache-mode query returns `CUDA_ERROR_NOT_SUPPORTED` and the Runtime field `cacheModeCA` uses the SDK default of 0.

### cuBLASLt

The exported cuBLASLt API has 16 entry points: `cublasLtCreate`, `cublasLtDestroy`; `cublasLtMatrixLayoutCreate`, `cublasLtMatrixLayoutDestroy`, `cublasLtMatrixLayoutSetAttribute`, `cublasLtMatrixLayoutGetAttribute`; `cublasLtMatmulDescCreate`, `cublasLtMatmulDescDestroy`, `cublasLtMatmulDescSetAttribute`, `cublasLtMatmulDescGetAttribute`; `cublasLtMatmulPreferenceCreate`, `cublasLtMatmulPreferenceDestroy`, `cublasLtMatmulPreferenceSetAttribute`, `cublasLtMatmulPreferenceGetAttribute`; `cublasLtMatmulAlgoGetHeuristic`; and `cublasLtMatmul`.

The same-type GEMM path requires A and B to share FP32, FP16, or BF16 type. C and D must share an output type matching A/B or FP32. It accumulates in FP32 and uses FP32 host alpha/beta scalars. Matrix layouts support row-major or column-major matrices, leading dimensions, and strided batches; A or B may broadcast from a single batch, and zero batch stride can broadcast. Output batches must not overlap. C and D may alias only with the same layout descriptor; a missing C descriptor defaults to D. This path supports N/T/C transpose modes for real data, the default epilogue, host pointer mode, and one heuristic-selected algorithm with zero workspace. Its other compute/scale types, device pointer mode, pointer-array/planar batches, extra heuristic algorithms, and unsupported preference modes are outside this subset. The tested non-FP8 bias and activation epilogues are summarized in the [API validation matrix](SDK-API-VALIDATION.md#cublaslt-exported-calls-and-gemm-limits); the FP8 BIAS subset is documented below. The bundled `sm_86` image can be overridden with `NVK_CUBLASLT_GEMM_CUBIN`.

#### cuBLASLt tensorwise FP8 matrix multiplication

On sm_86, `cublasLtMatmul` accepts E4M3FN or E5M2 A/B, optional device FP32
scalar scales (default 1), host alpha/beta, and matching C/D storage in FP32,
FP16 or BF16. The default epilogue supports all four A/B format pairs. Select
`CUBLASLT_EPILOGUE_BIAS` to add the supported bias subset: E4M3FN×E4M3FN,
E4M3FN×E5M2, and E5M2×E4M3FN. E5M2×E5M2 does not support BIAS. With BIAS,
D must be column-major; FP16 output takes FP16 bias, BF16 output takes BF16
bias, and FP32 output takes BF16 bias. The default bias type follows that same
mapping. Bias is a packed length-M vector broadcast across N, with batch stride
0 for a shared vector or a positive element offset for per-batch vectors. Other
FP8 epilogues are unsupported. The FP8 path uses one scale per input tensor and
requires `FAST_ACCUM=0`.

Run `bin/cublaslt_fp8_scaled` from the unpacked SDK or
`make -C cuda test-cublaslt-fp8` in the source checkout.
On the RTX 3080, the regression passed with both bundled and NVIDIA CUDA 12.9
headers. It covers 36 GEMM cases per header set (18 default-epilogue and 18
BIAS), direct execution and two graph replays per case, plus heuristic rejection
of E5M2×E5M2 BIAS and row-major D with BIAS. See the
[API validation record](SDK-API-VALIDATION.md#cublaslt-tensorwise-fp8-matrix-multiplication).

### cuDNN Softmax

`cudnnSoftmaxForward` and `cudnnSoftmaxBackward` accept rank-4 through rank-8 FP32, FP16 and BF16 tensors. `CHANNEL` normalizes channels separately at each spatial position. `INSTANCE` normalizes all channels and spatial positions in one batch item. `FAST` and `ACCURATE` subtract the maximum before exponentiation. `LOG` emits log probabilities. Scaling and accumulation use FP32.

Rank 4 and 5 allow independent positive strides, including row and depth padding. For ranks 6–8, non-singleton spatial axes must form a packed run from axis 2 to the last axis. Channels may be interleaved. Exact aliases (`x == y` or `dy == dx`) require identical descriptors. A partially overlapping output or an output with overlapping elements is rejected.

Run `./bin/cudnn_rope_dynamic` to verify variable sequence lengths, angle
table offsets, event ordering and native graph updates in the unpacked SDK.
The source target below includes both static and dynamic checks.

Run `make -C cuda test-cudnn-rope` in the checkout or `./bin/cudnn_rope`
in the unpacked sm_86 SDK. This tests the public cuDNN Backend operation
with FP32 angles and FP16 or BF16 inputs, independently of the Qwen3
inference adapter. See [RoPE tensor layouts and validation](SDK-API-VALIDATION.md#cudnn-backend-rotary-position-embedding).

Run `make -C cuda test-cudnn-softmax` in the source checkout or `./bin/cudnn_softmax` in the extracted SDK. The test checks CPU references, destination bounds, in-place gradients, cross-stream events and CUDA Graph replay. [cuDNN Softmax API](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.28.1/api/cudnn-ops-library.html#cudnnsoftmaxforward)

### cuDNN Activation

Legacy BatchNorm inference and training support rank-4 and rank-5 data tensors. Inference accepts FP32 data with FP32 parameters, FP16 data with FP32 parameters, and BF16 data with BF16 parameters. Training uses on-device batch reductions. Spatial modes group by channel. Per-activation mode groups by channel and spatial coordinates. `cudnnDeriveBNTensorDescriptor` supplies the parameter shape. The training path supports optional running mean and sample variance, optional saved statistics and separate blending factors for input and parameter gradients. BatchNorm Ex accepts `CUDNN_BATCHNORM_OPS_BN` for the same ranks and data types, reports zero workspace and reserve space, and reuses the training kernels. The `bin/cudnn_batchnorm` test checks padded rank-4 tensors, aliases, CPU finite differences and synchronization between streams. The `bin/cudnn_batchnorm_rank5_gpu` test checks NCDHW FP32, FP16 and BF16 forward/backward and Ex calls. [Batch normalization coverage](SDK-API-VALIDATION.md#cudnn-api-coverage)

`cudnnActivationForward` and `cudnnActivationBackward` implement sigmoid, ReLU, tanh, clipped ReLU, ELU and Swish for positive-stride FP32, FP16 and BF16 tensors of ranks 4–8. For ranks 6–8, axes 2 through the last axis must flatten to a single constant stride. This permits interleaved channels. Clipped ReLU uses the descriptor ceiling and ELU uses its alpha. Swish beta has separate getter and setter functions and defaults to 1. Both calls support alpha/beta accumulation and matching-layout in-place forward or dy/dx backward. Zero beta skips the destination read. Standalone IDENTITY is unsupported. The `bin/cudnn_activation` test checks rank-4 NCHW/NHWC strides, independent CPU values and finite-difference gradients. The `bin/cudnn_activation_rank5_gpu` test checks all six modes across ranks 5–8, both channel orders, exact in-place aliases and two graph replays after descriptor destruction. `NVK_CUDNN_ACTIVATION_CUBIN` overrides the bundled sm_86 image.

### cuDNN Tensor Transform

`cudnnTransformTensor` supports FP32, FP16 and BF16 tensors of ranks 4–8. Source and destination must have the same shape and type, disjoint memory ranges and independent positive strides. The rank-4, rank-5 and rank-6–8 entries take 80, 96 and 136 bytes respectively. The tests `bin/cudnn_transform_tensor`, `bin/cudnn_transform_tensor_rank5_gpu` and `bin/cudnn_tensor_utilities` check pitched layouts, source preservation, guards, and alpha/beta scaling. `NVK_CUDNN_TRANSFORM_TENSOR_CUBIN` overrides the bundled sm_86 image.

`cudnnTransformTensorEx` adds rank-4 and rank-5 zero-padding and cropping paths with alpha=1 and beta=0 for matching FP32, FP16 or BF16 storage, plus rank-5 no-padding calls that reuse the Tensor Transform alpha/beta path. Rank-5 FP32, FP16 and BF16 D/H/W folding and unfolding support independent positive strides. The `bin/cudnn_transform_tensor_ex` regression covers both ranks, independent strides, guarded mixed padding/cropping in FP32, FP16 and BF16, and rank-5 D/H/W folding and unfolding in all three storage formats. It rejects invalid calls before writing.

`cudnnScaleTensor` multiplies a rank-4 through rank-8 FP32, FP16 or BF16 tensor in place by an FP32 host scalar. `cudnnSetTensor` copies the bits of a host scalar of the tensor’s storage type. On ranks 6–8 these operations share the strided transform kernel. `bin/cudnn_tensor_utilities` checks padding, short allocations, overlapping layouts and graph replay with changed input.

### cuDNN 2D pooling

For rank-4 FP32 tensors, `cudnnPoolingForward` and `cudnnPoolingBackward` support max, deterministic max and average pooling with padding included or excluded from the divisor. The SDK handles positive tensor strides, padding, overlapping windows and alpha/beta scaling. The packaged `bin/cudnn_pooling` test compares the results with a CPU reference and checks event ordering and guards. Use `NVK_CUDNN_POOLING_CUBIN` to override the kernel image.

### Legacy convolution algorithm queries

The v7 forward and backward algorithm queries return one deterministic FMA
candidate per direction with zero workspace. They cover the implemented 2D
and 3D legacy convolution paths. Find and FindEx time the available candidate
with GPU events and wait for the benchmark to finish. FindEx overwrites the
caller-provided destination. `cudnnConvolutionBackwardBias` reduces
per-channel gradients for FP32, FP16 and BF16 tensors and supports stream
capture. The packaged `bin/cudnn_graph` test exercises these calls with the
same descriptors used for the Backend examples.

### cuDNN Backend C operation graphs

The Backend C subset compiles operation descriptors into a UID-linked dependency graph, so callers may supply operations out of execution order. Supported nodes include FP32/FP16/BF16 convolution forward/backward-data/backward-filter, FP32 matmul, batch normalization inference and training (forward and backward), and pointwise ADD/MUL/ReLU. Convolution uses rank-4 and rank-5 data with positive nonoverlapping strides, packed OIHW/OHWI or OIDHW/ODHWI filters, FP32 accumulation, independent pre/post padding and groups inferred from shapes. The Backend API can write an FP32 output or gradient from FP16 or BF16 sources. Matmul accepts rank 2–4 FP32 tensors, row- or column-major last-two-axis layouts with positive strides and optional pitch, and batch broadcasting on leading axes. The actual tensor element spans and pointer ranges are checked; overlapping output layouts, unsupported shapes, aliases, and out-of-range spans are rejected. Pointwise ADD/MUL/ReLU supports rank-3 through rank-5 outputs with nonoverlapping strides, broadcast inputs and independently declared FP32, FP16 or BF16 storage. Heuristic A and INSTANT return the one implemented engine configuration (global index 0). Plans report workspace size and computed virtual intermediate UIDs; workspace holds aligned virtual-tensor storage, while operations needing additional scratch are not admitted. Variant packs map external UIDs to device pointers and supply workspace for virtual UIDs. Dynamic shapes and run-only intermediate plans are not supported.

### cuDNN LayerNorm and RMSNorm

The Backend C graph API supports LayerNorm and RMSNorm forward in inference
and training. The kernels use FP32 arithmetic and accept FP32, FP16, and
BF16 data. Training can return FP32 statistics. Each operation runs on the
cuDNN handle stream and can be captured into a CUDA Graph. Backward uses
the saved statistics to compute input gradients and optional affine
gradients. The forward and backward nodes can share virtual statistics
within one operation graph.

Use `make -C cuda test-cudnn-norm` or the SDK's `bin/cudnn_norm` to run the
Backend checks. The SDK loads the bundled norm cubin by default.
`NVK_CUDNN_NORM_FORWARD_CUBIN` overrides that image path. Use
`make -C cuda test-cudnn-norm-backward` or `bin/cudnn_norm_backward` for the
gradient checks. Its image override is `NVK_CUDNN_NORM_BACKWARD_CUBIN`.
[Normalization graph support](SDK-API-VALIDATION.md#cudnn-layernorm-and-rmsnorm-forward)

### cuDNN scaled dot-product attention

The `sm_86` SDK can execute a static grouped-query inference graph in one kernel when it recognizes the complete score product, scalar scale, expanded row softmax and value product. It accepts FP16 or BF16 inputs with up to 4,096 keys and a value depth of at most 128. The score path may include a broadcast additive bias or an upper-left causal selection. Boolean masks may require extra PyTorch conversion nodes. Other validated graphs, including those with externally visible statistics, retain their general execution path. See the [34-case PyTorch check](QWEN3-HF-PRETRAINED-ACCEPTANCE.md).

Composite grouped-query attention can keep K and V at their original head counts. The planner recognizes either a softmax descriptor or its row-reduction and pointwise expansion between the score and value products. The GPU maps each consecutive group of query heads to its KV head. Head counts must divide evenly, and the batch, sequence and contraction dimensions must match. Standalone matrix multiplication keeps its normal broadcast rules. See the [PyTorch replay and Qwen3 tests](QWEN3-HF-PRETRAINED-ACCEPTANCE.md).

The unified SDPA forward operation uses FP32 accumulation with FP32, FP16,
or BF16 tensor storage. It supports dense and grouped-query attention,
optional device sequence lengths for padding, top-left and bottom-right
causal or sliding-window masks, a host or device attention scale, and FP32
softmax statistics. The Backend backward descriptor consumes the saved O and
natural-log LSE to produce dQ, dK and dV. Inputs and gradients use the
handle stream and support CUDA Graph capture.

For an FP8 cache pool on `sm_86`, bind the E4M3 or E5M2 container and its virtual result with matching types. Use pointwise IDENTITY with an FP32 output to decode the stored values before FP32 computation. Run `bin/cudnn_sdpa` for paging and `bin/cudnn_fp8_decode` for numerical conversion.

Run `bin/cudnn_sdpa_fp8` to exercise the scaled FP8 attention Backend on Ampere. The public C++ client shows the required scale and maximum tensors, buffer bindings and CPU reference. [Source](../tests/cudnn_sdpa_fp8.cpp)

From an extracted SDK with a CUDA-enabled PyTorch environment, run `python3 tests/pytorch-toolchain/pytorch_fp8_sdpa.py bin/libcudnn_nvk.dylib --case both` to exercise the same public Backend API on PyTorch-owned device memory.

On `sm_86`, forward inference accepts independently paged K and V caches.
In NVIDIA Frontend, select `UNIFIED` or `COMPOSITE`, enable the padding mask, bind Q/KV
lengths and attach each device INT32 page table with
`set_paged_attention_k_table` or `set_paged_attention_v_table`. Pass the
logical maximum KV length to `set_paged_attention_max_seq_len_kv`. An
operand without a page table uses its usual dense layout.

For `COMPOSITE`, build the graph, call `get_workspace_size`, allocate that
many device bytes and pass the workspace to `execute`. The page tables and
per-batch lengths may change between CUDA Graph launches. Order updates on
another stream with an event before launching the captured graph. The SDK
includes `bin/cudnn_matmul_overrides` and `bin/cudnn_diagonal_band` to exercise
the matrix-product and mask operations independently.

Use `make -C cuda test-cudnn-sdpa` or the SDK's `bin/cudnn_sdpa` for the
Backend test. Use `make -C cuda test-cudnn-sdpa-frontend` with the official
include flags below for forward and backward tests through NVIDIA Frontend.
[SDPA graph coverage](SDK-API-VALIDATION.md#cudnn-scaled-dot-product-attention-forward)

### PyTorch FP8 inference

Build PyTorch 2.8 with the sm_86-only, scaled matrix multiplication and native
SDPA patches. The scaled matrix path uses device FP32 scalar scales, default
accumulation, and FP32, FP16 or BF16 output. RTX 3080 bias tests passed for
E4M3FN×E4M3FN, E4M3FN×E5M2 and E5M2×E4M3FN with matching FP16 or BF16 output
and bias types. FP32 output with bias, mismatched/FP32/short bias, and
E5M2×E5M2 remain rejected. The separate attention patch runs dense FP8
inference through PyTorch's default SDPA math backend.
[Build instructions](PYTORCH-TOOLCHAIN.md)

```sh
python3 tests/pytorch-toolchain/pytorch_scaled_mm_fp8.py
python3 tests/pytorch-toolchain/pytorch_native_sdpa.py
python3 tests/pytorch-toolchain/pytorch_fp8_attention_block.py
```

Use the Python environment containing the patched CUDA build. The final test
joins four projection matrices, causal grouped-query attention and a residual.
For the explicit scaled cuDNN Backend interface, see
[the separate FP8 client](../tests/pytorch-toolchain/pytorch_fp8_sdpa.py).

### Using the NVIDIA cuDNN C++ Frontend

The [native C++ example](../tests/cudnn_frontend.cpp) uses NVIDIA cuDNN Frontend v1.33.0 to validate and execute FP32 convolution+bias+ReLU, FP16/BF16 2D and 3D convolution forward and gradients, and FP32 batched matmul+bias+ReLU through heuristic plans. It selects the macOS Runtime and cuDNN libraries linked to the application through the Frontend's dynamic-loading interface. The CUDA Runtime and cuDNN version queries identify the reference ABIs (12.9 and 9.28.1). Supported features are listed in [the compatibility matrix](SDK-API-VALIDATION.md). It also captures mixed precision convolution, bias ADD, broadcast MUL and ReLU as four CUDA Graph nodes. The same client exercises `Graph::batchnorm_inference` with four-dimensional FP32 data feeding ReLU and standalone five-dimensional FP32 data. It also verifies `Graph::batchnorm` training forward, optional running statistics and `Graph::batchnorm_backward` consuming saved statistics in the same plan.

To build the example from this checkout, point the following variables at the official Frontend, cuDNN and CUDA **include directories**. The CUDA include directory needs the CUDA Runtime, CRT, CCCL and NVRTC headers. Add another `-isystem` argument for each component installed in a separate directory.

```sh
make -C cuda test-cudnn-frontend \
  CUDNN_FRONTEND_CPPFLAGS="-isystem $FRONTEND_INCLUDE -isystem $CUDNN_INCLUDE -isystem $CUDA_INCLUDE"
```

The relocatable SDK ships the same example under `tests/`. Its README includes the standalone link command. The example uses the CUDA Runtime for device allocation and copies, and the SDK's cuDNN Backend for GPU execution.

### Numba CUDA on the RTX 3080

[`tests/numba_cuda.py`](../tests/numba_cuda.py) exercises Numba 0.59.1 device arrays and Driver API module launch with the checked-in `sm_86` vector-add cubin. From an isolated Python environment with Numba 0.59.1 and NumPy installed, run:

```sh
SDK=/path/to/extracted/sdk
NUMBA_CUDA_DRIVER="$SDK/bin/libcuda_nvk.dylib" \
  NUMBA_ENABLE_CUDASIM=0 python tests/numba_cuda.py
```

The precompiled example checks device arrays, transfers, launch and completion without a compiler. To compile Python kernels, use the SDK launcher with Numba 0.59.1, Darwin LLVM 21.1.8 built with NVPTX, and the external NVIDIA CUDA 12.9.86 libdevice and nvJitLink. The launcher supplies the library layout Numba expects for each Python process.

```sh
export NVK_CUDA_PYTHON=/path/to/venv/bin/python
export NVK_CUDA_LLVM_BIN=/path/to/llvm/bin
export NVK_CUDA_LIBDEVICE=/path/to/libdevice.10.bc
export NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Numba emits LLVM IR from the Python function. The SDK's Mach-O NVVM adapter passes the modules to native LLVM for linking, verification and PTX generation. NVIDIA nvJitLink turns the PTX into an `sm_86` cubin, which the installed NVK driver executes on the RTX. The mixed float32/int32/float64 example matched all 259 CPU reference values in an explicit stream, including checks for out-of-range writes and event completion. [NVVM API](https://docs.nvidia.com/cuda/archive/12.9.1/libnvvm-api/index.html) · [nvJitLink](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

To select NVIDIA's original CUDA 12.9.86 x86-64 Linux compiler, set `NVK_CUDA_LIBNVVM` to its absolute path. A separate macOS worker loads the unmodified library and supplies its C/POSIX locale ABI. Compilation options go to the vendor compiler. Its `compute_86` output was tested unchanged with nvJitLink on the RTX 3080 through both a C client and Numba. LLVM tools are optional in this mode.

```sh
export NVK_CUDA_LIBNVVM=/path/to/libnvvm.so
"$SDK/bin/nvvm_vector" --arch compute_86 --expect-target sm_86
"$SDK/bin/numba-cuda-python" "$SDK/tests/numba_jit.py" --libdevice --nextafter
```

Both the LLVM and NVIDIA NVVM paths passed 259 mixed arithmetic results, 259 FP64 sine results through ±DBL_MAX (maximum absolute error 1.11e−16), and 26 bitwise `nextafter` comparisons with guards and events on the RTX 3080. NVIDIA libNVVM 12.9.86 emits virtual `sm_52` by default. The Driver validates the physical target before import. For OSABI 0x33 / CUDA ABI 7, it exposes that target to legacy NVK in a separate copy. The original binary and the PTX version reported by the Driver retain the virtual architecture.

### Position-independent GPU calls

For `-arch=sm_86`, the SDK's `ptxjit` and nvJitLink worker default to `-Xptxas=-pic=true`. This lets NVK resolve device calls through a table of 64-bit addresses in `.nv.constant4` while retaining the original PTX arithmetic. Explicit nvJitLink PIC options take precedence. Set `NVK_CUDA_PTXAS_PIC=0` to use the vendor's default for a comparison build. [NVIDIA ptxas options](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-compiler-driver-nvcc/index.html#ptxas-options) · [nvJitLink options](https://docs.nvidia.com/cuda/archive/12.9.1/nvjitlink/index.html)

Run `make -C cuda test-module-catalog` to import every SDK image and resolve its entry points on the selected GPU. For execution tests, set `NVK_CUDA_NVJITLINK` and run `make -C cuda test-link test-ptx-jit-flags`. The separate `driver_link --require-external-call` probe requests the original type-58 relocation and requires a renderer that supports it. Applications with precompiled cubins containing that relocation need a matching renderer or a rebuild from device sources.


## Device memory and single-token projections

On systems where directly mapped allocations use system RAM, ordinary device
allocations of at least 1 MiB prefer local GPU memory. A device-memory
allocation failure due to insufficient VRAM retries with the mapped type.
Smaller allocations and full-BAR mappings retain the direct path. Pinned host
buffers and staging prefer cached host memory. The SDK does not change the
driver configuration. Set `NVK_CUDA_TRACE_PLACEMENT=1` to log the Vulkan
memory type and flags, or `NVK_CUDA_DEVICE_LOCAL=0` to use the previous
allocation policy.

On sm_86, eligible FP16 and BF16 GEMM vectors use one warp per output.
Short packed FP16 prompt projections reuse shared tiles. The SDK selects
128 or 256 threads using [projection dimensions](SDK-API-VALIDATION.md#vector-gemm-and-device-local-transfers).
Set `NVK_CUBLAS_GEMM_PREFILL_256=0` to keep 128 threads, or
`NVK_CUBLAS_GEMM_PREFILL=0` to disable both prefill kernels.
Run `bin/cublas_vector_timing --compare-prefill` with the bundled image
and default settings for seven alternating pairs per projection. The CSV
compares the 128-thread baseline with automatic selection in one process.
Set `NVK_CUBLAS_GEMM_VECTOR=0` before creating the cuBLAS handle to compare
against the tiled path. FP32 reduction order changes, so low bits may differ.
In the unpacked SDK, run `bin/device_local_transfers` and
`bin/cublas_gemm_vector_gpu` for correctness. Run `bin/cublas_vector_timing`
separately to collect seven samples per shape after warmup. The CSV reports
microseconds per matrix product including stream synchronization amortized
over the repetitions. It excludes allocation, upload and output checking.

## Link a native host program

Use `cuda_subset.h` for Driver API declarations, or the matching headers under `include/` for Runtime, cuBLAS, cuDNN, cuFFT, cuSPARSE, and cuSOLVER. Link only the libraries the application uses. The package builds versioned `*_nvk.dylib` files plus conventional compatibility symlinks such as `libcuda.dylib`.

```sh
SDK=/path/to/app/SDK
mkdir -p app/bin
clang -I"$SDK/include" app.c \
  -L"$SDK/bin" -lcudart -lcublasLt -lcublas -lcudnn -lcuda \
  -Wl,-rpath,@executable_path/../SDK/bin -o app/bin/app
```

This runpath example assumes the extracted SDK is at `app/SDK`, beside the application's `bin/` directory. The app and SDK can move together as one folder: libraries resolve sibling dependencies and default kernel fixtures relative to the SDK's `bin/` location. Set an explicit kernel environment override only when the cubin is outside that package layout.

## Build and use GPU images

The normal path is to load a compatible prebuilt `sm_86` cubin with `cuModuleLoad`. For ordinary CUDA source, a CUDA Toolkit on Linux can build device code with `nvcc -arch=sm_86 --cubin ...`; build the macOS host program separately with Clang. Checked-in fixtures and build provenance are documented in [`kernels/README.md`](../kernels/README.md), [`kernels/macuda/README.md`](../kernels/macuda/README.md), and [`kernels/cudnn/README.md`](CUDNN-KERNELS.md).

Optional Clang routes are documented for development:

- The [`kernels/compile-cu-sm86-ptx.sh`](../kernels/compile-cu-sm86-ptx.sh) script uses a Clang/LLVM build with NVPTX support to compile selected `.cu` device sources to PTX. It uses Clang's CUDA builtins; it does not supply CUDA headers, `libdevice`, host compilation, `ptxas`, or general CUDA Toolkit behavior. A separate `nvJitLink` 12.9 step can turn that PTX into an `sm_86` cubin. Kernel-specific regeneration instructions are in [`kernels/cudnn/README.md`](CUDNN-KERNELS.md).
- `kernels/README.md` shows how to compile a Clang CUDA host-only `<<< >>>` stub against an embedded prebuilt NVIDIA cubin fatbin. This compiles the host launch wrapper; it does not compile the device kernel.
- [`kernels/build-cu-app.sh`](../kernels/build-cu-app.sh) builds a `.cu` source into a macOS executable.
  With `--rdc`, it compiles each translation unit separately and links the device code into
  one `sm_86` image with nvJitLink. The host entries and variables in every translation unit
  register against that same image. This mode uses LLVM NVPTX, Clang's legacy CUDA
  registration ABI, Python 3, and the NVIDIA libraries selected by
  `NVK_CUDA_NVJITLINK` and `NVK_CUDA_NVFATBIN`.

Build and run the cross-file example from the extracted SDK root.

```sh
./cuda/kernels/build-cu-app.sh --rdc ./cuda-rdc-demo \
  tests/cuda-rdc/main.cu tests/cuda-rdc/provider.cu tests/cuda-rdc/device.cu
./cuda-rdc-demo
```

The Driver loads fatbins from files or memory. The compiler's v1 host wrapper
also works with Driver memory loading and Runtime registration. A fatbin can
contain plain, raw-LZ4 or Zstandard-compressed entries. The loader prefers an
`sm_86` cubin and can fall back to compatible PTX. Runtime registration owns
the selected image and loads it in the current context on first use.

Optional PTX loading uses the `ptxjit` helper beside `libcuda_nvk.dylib`. Set
`NVK_CUDA_NVJITLINK` to a compatible x86-64 Linux `libnvJitLink.so.12`. The helper
runs offline, targets `sm_86` and limits each compilation to 64 MiB of PTX,
256 MiB of output cubin and 60 seconds. Driver and Runtime library loads
and `cuModuleLoadDataEx` forward the debug and line-information options as
nvJitLink `-g` and `-lineinfo`. For PTX inputs, `cuLinkCreate` accepts
`CU_JIT_GENERATE_DEBUG_INFO` and `CU_JIT_MAX_REGISTERS`, forwarded as
`-g` and `-maxrregcount`. The PTX module loader and Driver/Runtime library
loaders also accept the register limit. nvJitLink applies its architecture-specific minimum
register allowance. CUDA 12.9 treats line information as a compiler option.
The original cubin keeps its debug records. The NVK import view skips
relocations targeting the non-loadable NVIDIA line table.
Use `make -C cuda test-ptx-jit-flags` to load and run the compiled kernels
with these options. `cuModuleLoadDataEx` also supports diagnostic log buffers
and verbose logging. The Driver linker accepts PTX
and cubin inputs through `cuLinkAddData` and `cuLinkAddFile`. Load the linked
image before releasing the state with `cuLinkDestroy`.

`cuLibraryLoadData` and `cuLibraryLoadFromFile` accept the same supported
code formats without a current context. A `CUlibrary` owns the imported modules.
`cuLibraryGetKernel` returns a library-owned handle, and `cuKernelGetFunction`
resolves it to a function in the current context. The default loading mode is
`LAZY`. Set `CUDA_MODULE_LOADING=EAGER` before using the Driver's loading APIs
to import libraries into existing and newly created contexts. Run both modes
with the public [Driver library fixture](../tests/driver_library.c).

To rebuild the optional PTX fixture and run both loading paths:

```sh
cuda/kernels/compile-cu-sm86-ptx.sh \
  cuda/kernels/vector_add.cu cuda/kernels/vector_add.clang.ptx
NVK_CUDA_NVJITLINK=/path/to/libnvJitLink.so.12 make -C cuda test-ptx
```

The pinned `pooling_f32`, `resample_f32` and `resample3d_f32` images use
Apple clang 21.0.0 (clang-2100.1.1.101), the NVPTX backend from MacPorts
`llvm-22` 22.1.8 revision 1, and nvJitLink 12.9.86. Set `CLANG`, `LLC`,
`PTXJIT` and `NVJITLINK` for `cuda/kernels/cudnn/rebuild-pooling-f32.sh`
and pass `pooling`, `resample` or `resample3d`. The script checks the PTX
and cubin SHA-256 values. If using a relocated MacPorts installation, set its
library search path inside a wrapper for `llc` so that the JIT helper loads its
own libraries. [Pinned MacPorts recipe](https://github.com/macports/macports-ports/blob/23b6d120ee1cd8d3e4123e58310ee8e778602347/lang/llvm-22/Portfile)

## Hardware validation

On Intel x86-64 macOS 26.7.4 with an RTX 3080 (`sm_86`), the recorded Driver API and Runtime vector-add checks passed at 1, 64, 65, and 4099 elements. The Driver API also passed those lengths with a memory-loaded ELF cubin, uncompressed cubin fatbin, and Clang-generated PTX. The imported GEMM matched its CPU reference exactly for all four transpose pairs. Runtime plus cuBLAS SGEMM passed nine N/T/C pairs and bounds/error checks; `cublasGemmEx` passed FP32, FP16, and BF16 input/output combinations with guarded outputs. cuDNN 9 forward passed three CPU-reference comparisons and its negative/error checks, and compiled against official cuDNN 9.28.1 headers. Backward-data and backward-filter `ALGO_1` each passed two shapes against a CPU reference with max absolute error 0, also with official headers. The cases include batch/grouping, filter flip, beta-zero with NaN initial output, stride, padding, and dilation. A 1x1 FP32 convolution learned y = 3x on four samples. Training loss reached exact zero after 25 GPU weight updates in each of three runs. The host calculated the loss and output gradients. The Clang-generated host launch stub passed at 65 elements.

The cuDNN Backend C path was compiled against official cuDNN 9.28.1.4 headers and passed RTX 3080 hardware checks: a shuffled convolution → broadcast bias ADD → ReLU graph matched its CPU reference for 90 outputs through heuristic A and explicit engine index 0. Standalone backward-data (32 outputs) and backward-filter (54 outputs) graphs matched CPU references. Matmul checks covered standalone rank 2 (4 outputs), rank 3 with batch broadcast, transposed/pitched inputs and pitched output (8 outputs), rank 3 with interleaved output batches (12 outputs), and rank 4 with two broadcast batch axes followed by bias and ReLU (24 outputs, 11 zero). Negative checks rejected shape and compute-type mismatches, nonzero padding, undersized spans, input/output aliasing, arithmetic overflow, invalid pointer ranges, and colliding output batches before writes. Guards, virtual intermediates, workspaces, shuffled UIDs, and no-partial-write validation were also checked. NVIDIA cuDNN Frontend v1.33.0 clients executed both convolution+bias+ReLU (24 outputs) and batched matmul+bias+ReLU (18 outputs, 9 nonzero); the latter matched its independent FP32 CPU reference with max absolute error 0 and used 512 bytes of workspace. cuBLAS `GemmEx` supports the documented mixed input storage types with FP32 accumulation, and cuDNN matmul supports FP32 only; both paths reuse the shared macuda GEMM cubin. These are separate CPU-reference checks, not a cross-API accuracy test.

The Runtime header declares the CUDA 12.9 x86-64 `cudaDeviceProp` v2 layout (1032 bytes, 8-byte alignment); its ABI has compile-time size/offset assertions. On this RTX 3080, SM count is read from Vulkan `VK_NV_shader_sm_builtins` (68 SMs), and PCI bus-ID lookup roundtrips to device 0. If the Vulkan SM-count property is unavailable, the Driver attribute is unsupported and Runtime `multiProcessorCount` remains zero. Pitched allocation and 2D row-copy checks passed with row guards. The device reports live free/total memory through Vulkan `VK_EXT_memory_budget`; `cudaMemGetInfo` is unavailable on devices without that extension. Context push/pop, `cuDeviceGetUuid`, context IDs, GetDevice, duplicate/destroy handling were also exercised. The CUDA Graph replay test takes the bundled vector-add cubin as its argument. The compatibility matrix lists the supported nodes and operations.

The function-resource probe checked metadata-derived attributes on the RTX 3080 `sm_86` fixtures. The vector kernel reports 12 registers per thread, 380 constant bytes, zero static shared/local bytes, and a 1,024-thread maximum. A linked NVIDIA-compiled sine entry reports 44 registers, 500 constant bytes, a 40-byte per-thread stack footprint, and a 1,024-thread maximum. Numba's local-array probe reports 4,000 and 8,000 local bytes for int32 and float64 arrays of length 1,000. These values are cubin/backend evidence; native NVIDIA-driver parity has not been established for every image or attribute.

The llama.cpp b12921 CUDA backend builds for native x86_64 macOS with all 152 translation units selected by the sm_86 configuration. The original `llama-bench` enumerated the RTX 3080 as `CUDA0`. With a host adapter for the Vulkan allocation limit, `llama-completion` generated text with all 37 Qwen3-8B Q4_K_M layers offloaded. Hardware checks also cover FP32 SCALE, SOFT_MAX, fused RMS_NORM with weights, and single-token Q4_K matrix-vector multiplication. [Build and test the backend](../tests/ggml-graph/README.md) · [Numerical results and model status](SDK-API-VALIDATION.md#evidence-and-how-to-verify)

The asynchronous-memory suite passed pinned HtoD, DtoD, and DtoH around a real `vector_add` kernel, unaligned byte fills, ordering, pageable copies, bounds and guard checks, and freeing pinned memory while work was queued. An ABI test built against NVIDIA CUDA 12.9 headers verified 4,194,304 values and event ordering on the RTX 3080. The cuFFT suite passed FP32 C2C, R2C, and C2R against CPU references for odd and even lengths, batches, in-place padded real transforms, stream selection, interior pointers, and guards. A 65,536-point shifted-impulse transform passed an analytic phase comparison and inverse error bound. cuFFT was also built and run against NVIDIA CUDA 12.9 Runtime and cuFFT 11.4.1.4 headers. These checks cover the documented one-dimensional subset only.

## Package a relocatable SDK

Build first, then package the matching libraries, headers, examples, tests, and kernel fixtures:

```sh
make -C cuda
cuda/package-sdk.sh --output-dir ./dist
```

Package a tested renderer with `--renderer-build-dir <build_nvk.sh-output> --renderer-provenance <validation-report>`. Use `--renderer-source-dir <driver-checkout>` if the renderer was built from a separate Git checkout. The packager checks the recorded revision, source hashes and hardware test report. The extracted SDK includes that evidence under `renderer/`. To include the previously tested NullMoth 3.1 renderer instead, add `--renderer-archive /path/to/nullmoth-nvidia-3.1.tar.gz`. The packager checks the release archive and extracted library. The SDK still uses the locally installed kernel driver. [NullMoth 3.1 release](https://github.com/nullmoth/nvidia-macos-driver/releases/tag/v3.1)

The archive includes asynchronous-memory and cuFFT test programs, the FP32 FFT cubin and rebuild sources, `bin/clang_host_vector_add`, `bin/make_nvfatbin`, their source/header files, the official NVIDIA nvFatbin fixture, the Clang-generated `vector_add.clang.ptx`, and the cuDNN convolution and Softmax forward/backward cubins and tests. It also includes the optional `kernels/build-cu-app.sh` workflow. The SDK does not bundle LLVM or NVIDIA shared libraries.

The package script checks the fixed fixture hashes and PTX targets/entries, then validates staged Mach-O architectures, signatures, dylib dependencies, archive paths, and the SHA-256 manifest. It does not build the SDK or run GPU tests. Its dirty check covers SDK input paths; use `--allow-dirty` for a clearly labeled local snapshot when those inputs are modified. The extracted SDK uses relative library and kernel paths and still requires the installed NVK driver and a supported NVIDIA GPU.

### Publish a validated SDK round

From the full driver checkout, the maintainer deployment workflow calls `bash cuda/push-validated-sdk.sh "$commit" "$active_sdk"` after hardware regressions and post-activation checks succeed. The script checks the active package identity and checksums, then exports the committed CUDA sources and required dependencies to `GeekAudio/Hackintosh-cude` using the authenticated GitHub CLI. It requires the `hackintosh-cude` remote and verifies the resulting `main` revision. The `CUDA-Source-Commit` trailer records the validated source. An interrupted push can be retried with the same commit and SDK directory.

Edit `cuda/HACKINTOSH-CUDE.md` in the driver checkout to update the public repository's root README. For a documentation-only update, pass the descendant documentation commit as the optional third argument while retaining the validated SDK commit and active package directory.
