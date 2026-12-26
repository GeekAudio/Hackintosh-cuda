#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#include "runtime_internal.h"

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>

typedef struct Runtime2DRect {
    uintptr_t address;
    size_t pitch;
    size_t width;
    size_t height;
    size_t span;
} Runtime2DRect;

typedef struct Runtime2DPlan {
    Runtime2DRect destination;
    Runtime2DRect source;
    RuntimeCopyPointerInfo destination_info;
    RuntimeCopyPointerInfo source_info;
    cudaMemcpyKind kind;
    bool contiguous;
} Runtime2DPlan;

static cudaError_t return_error(cudaError_t status)
{
    if (status == cudaSuccess)
        return status;
    return nvkCudaRuntimeSetLastError(status);
}

static cudaError_t driver_error(CUresult result)
{
    return return_error(nvkCudaRuntimeFromDriver(result));
}

static cudaError_t make_rect(const void *pointer,
                             size_t pitch,
                             size_t width,
                             size_t height,
                             Runtime2DRect *rect)
{
    if (!pointer || !rect || width == 0 || height == 0 || pitch < width)
        return cudaErrorInvalidValue;

    size_t preceding_rows = height - 1;
    if (preceding_rows != 0 && pitch > (SIZE_MAX - width) / preceding_rows)
        return cudaErrorInvalidValue;
    size_t span = preceding_rows * pitch + width;
    uintptr_t begin = (uintptr_t)pointer;
    if (span > UINTPTR_MAX - begin)
        return cudaErrorInvalidValue;

    rect->address = begin;
    rect->pitch = pitch;
    rect->width = width;
    rect->height = height;
    rect->span = span;
    return cudaSuccess;
}

static cudaError_t validate_device_rect(const Runtime2DRect *rect)
{
    CUdeviceptr allocation_base = 0;
    size_t allocation_size = 0;
    CUresult result = cuMemGetAddressRange_v2(
        &allocation_base, &allocation_size, (CUdeviceptr)rect->address);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);

    if (allocation_base > UINTPTR_MAX ||
        rect->address < (uintptr_t)allocation_base)
        return cudaErrorInvalidValue;
    size_t offset = rect->address - (uintptr_t)allocation_base;
    if (offset > allocation_size || rect->span > allocation_size - offset)
        return cudaErrorInvalidValue;
    return cudaSuccess;
}

static cudaError_t validate_host_rect(const Runtime2DRect *rect,
                                      const RuntimeCopyPointerInfo *info,
                                      bool destination,
                                      bool runtime_initialized)
{
    if (!rect || !info || info->type == RUNTIME_COPY_DEVICE)
        return cudaErrorInvalidValue;

    return nvkRuntimeValidateHostCopyEndpoint(
        (const void *)rect->address, rect->span, destination, info,
        runtime_initialized && info->type == RUNTIME_COPY_HOST_PAGEABLE);
}

static bool rectangles_overlap(const Runtime2DRect *destination,
                               const Runtime2DRect *source)
{
    if (destination->height == 1 ||
        (destination->pitch == destination->width &&
         source->pitch == source->width)) {
        uintptr_t destination_end = destination->address + destination->span;
        uintptr_t source_end = source->address + source->span;
        return destination->address < source_end &&
               source->address < destination_end;
    }

    size_t destination_row = 0;
    size_t source_row = 0;
    while (destination_row < destination->height &&
           source_row < source->height) {
        uintptr_t destination_begin = destination->address +
                                      destination_row * destination->pitch;
        uintptr_t source_begin = source->address + source_row * source->pitch;
        uintptr_t destination_end = destination_begin + destination->width;
        uintptr_t source_end = source_begin + source->width;

        if (destination_begin < source_end && source_begin < destination_end)
            return true;
        if (destination_end <= source_begin)
            ++destination_row;
        else
            ++source_row;
    }
    return false;
}

static cudaError_t get_max_pitch(size_t *max_pitch)
{
    int device_max_pitch = 0;
    cudaError_t status = cudaDeviceGetAttribute(
        &device_max_pitch, cudaDevAttrMaxPitch, 0);
    if (status != cudaSuccess)
        return status;
    if (device_max_pitch <= 0)
        return cudaErrorNotSupported;
    *max_pitch = (size_t)device_max_pitch;
    return cudaSuccess;
}

static cudaError_t validate_rect_endpoint(const Runtime2DRect *rect,
                                          const RuntimeCopyPointerInfo *info,
                                          bool destination,
                                          bool runtime_initialized)
{
    if (info->type == RUNTIME_COPY_DEVICE)
        return validate_device_rect(rect);
    return validate_host_rect(rect, info, destination, runtime_initialized);
}

static cudaError_t prepare_plan(Runtime2DPlan *plan,
                                void *destination,
                                size_t destination_pitch,
                                const void *source,
                                size_t source_pitch,
                                size_t width,
                                size_t height,
                                cudaMemcpyKind kind,
                                bool async,
                                cudaStream_t stream,
                                bool runtime_initialized)
{
    if (!plan || kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault
                   ? cudaErrorInvalidMemcpyDirection : cudaErrorInvalidValue;

    if (width == 0 || height == 0)
        return cudaSuccess;

    if (!destination || !source)
        return cudaErrorInvalidValue;
    if (destination_pitch < width || source_pitch < width)
        return cudaErrorInvalidPitchValue;

    cudaError_t status = make_rect(destination, destination_pitch,
                                   width, height, &plan->destination);
    if (status != cudaSuccess)
        return status;
    status = make_rect(source, source_pitch, width, height, &plan->source);
    if (status != cudaSuccess)
        return status;

    if (async || kind != cudaMemcpyHostToHost || runtime_initialized) {
        status = cuda_runtime_ensure_context();
        if (status != cudaSuccess)
            return status;
        size_t max_pitch = 0;
        status = get_max_pitch(&max_pitch);
        if (status != cudaSuccess)
            return status;
        if (destination_pitch > max_pitch || source_pitch > max_pitch)
            return cudaErrorInvalidPitchValue;
    } else {
        /* The only supported device reports memPitch no larger than INT32_MAX.
         * A host-to-host copy before cuInit retains the Runtime's CPU-only path. */
        if (destination_pitch > INT32_MAX || source_pitch > INT32_MAX)
            return cudaErrorInvalidPitchValue;
    }

    if (async) {
        unsigned int ignored_flags = 0;
        CUresult result = cuStreamGetFlags(stream, &ignored_flags);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
    }

    if (!runtime_initialized && kind == cudaMemcpyHostToHost) {
        plan->destination_info.type = RUNTIME_COPY_HOST_PAGEABLE;
        plan->source_info.type = RUNTIME_COPY_HOST_PAGEABLE;
        plan->destination_info.range_start = 0;
        plan->destination_info.range_size = 0;
        plan->source_info.range_start = 0;
        plan->source_info.range_size = 0;
        plan->kind = cudaMemcpyHostToHost;
    } else {
        status = nvkRuntimeClassifyCopyPointer(destination,
                                               &plan->destination_info);
        if (status != cudaSuccess)
            return status;
        status = nvkRuntimeClassifyCopyPointer(source, &plan->source_info);
        if (status != cudaSuccess)
            return status;
        status = nvkRuntimeResolveCopyKind(&plan->destination_info,
                                           &plan->source_info, &plan->kind);
        if (status != cudaSuccess)
            return status;
    }

    status = validate_rect_endpoint(
        &plan->destination, &plan->destination_info,
        plan->kind == cudaMemcpyHostToHost ||
            plan->kind == cudaMemcpyDeviceToHost, runtime_initialized);
    if (status != cudaSuccess)
        return status;
    status = validate_rect_endpoint(
        &plan->source, &plan->source_info,
        false, runtime_initialized);
    if (status != cudaSuccess)
        return status;

    if (plan->kind == cudaMemcpyHostToHost ||
        plan->kind == cudaMemcpyDeviceToDevice) {
        if (rectangles_overlap(&plan->destination, &plan->source))
            return cudaErrorInvalidValue;
    }

    plan->contiguous = height == 1 ||
                       (destination_pitch == width && source_pitch == width);
    return cudaSuccess;
}

static CUresult copy_row(void *destination,
                         const void *source,
                         size_t bytes,
                         cudaMemcpyKind kind,
                         bool async,
                         cudaStream_t stream)
{
    CUdeviceptr destination_device = (CUdeviceptr)(uintptr_t)destination;
    CUdeviceptr source_device = (CUdeviceptr)(uintptr_t)source;
    if (!async) {
        switch (kind) {
        case cudaMemcpyHostToHost:
            memmove(destination, source, bytes);
            return CUDA_SUCCESS;
        case cudaMemcpyHostToDevice:
            return stream == cudaStreamPerThread
                ? cuMemcpyHtoD_v2_ptds(destination_device, source, bytes)
                : cuMemcpyHtoD_v2(destination_device, source, bytes);
        case cudaMemcpyDeviceToHost:
            return stream == cudaStreamPerThread
                ? cuMemcpyDtoH_v2_ptds(destination, source_device, bytes)
                : cuMemcpyDtoH_v2(destination, source_device, bytes);
        case cudaMemcpyDeviceToDevice:
            return stream == cudaStreamPerThread
                ? cuMemcpyDtoD_v2_ptds(destination_device, source_device, bytes)
                : cuMemcpyDtoD_v2(destination_device, source_device, bytes);
        default:
            return CUDA_ERROR_INVALID_VALUE;
        }
    }

    switch (kind) {
    case cudaMemcpyHostToHost:
        return CUDA_SUCCESS;
    case cudaMemcpyHostToDevice:
        return cuMemcpyHtoDAsync_v2(destination_device, source, bytes, stream);
    case cudaMemcpyDeviceToHost:
        return cuMemcpyDtoHAsync_v2(destination, source_device, bytes, stream);
    case cudaMemcpyDeviceToDevice:
        return cuMemcpyDtoDAsync_v2(destination_device, source_device,
                                    bytes, stream);
    default:
        return CUDA_ERROR_INVALID_VALUE;
    }
}

static cudaError_t execute_plan(const Runtime2DPlan *plan,
                                bool async,
                                cudaStream_t stream)
{
    if (async && plan->kind == cudaMemcpyHostToHost) {
        CUresult result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
        async = false;
    }

    if (plan->contiguous) {
        size_t bytes = plan->destination.span;
        CUresult result = copy_row(
            (void *)plan->destination.address,
            (const void *)plan->source.address,
            bytes, plan->kind, async, stream);
        return nvkCudaRuntimeFromDriver(result);
    }

    for (size_t row = 0; row < plan->destination.height; ++row) {
        uintptr_t destination = plan->destination.address +
                               row * plan->destination.pitch;
        uintptr_t source = plan->source.address + row * plan->source.pitch;
        CUresult result = copy_row((void *)destination, (const void *)source,
                                   plan->destination.width, plan->kind,
                                   async, stream);
        if (result != CUDA_SUCCESS)
            return nvkCudaRuntimeFromDriver(result);
    }
    return cudaSuccess;
}

static bool runtime_was_initialized_for_host_copy(void)
{
    CUcontext current = NULL;
    CUresult result = cuCtxGetCurrent(&current);
    if (result == CUDA_ERROR_NOT_INITIALIZED)
        return false;
    return true;
}

static cudaError_t memcpy2d_sync(void *destination,
                                 size_t destination_pitch,
                                 const void *source,
                                 size_t source_pitch,
                                 size_t width,
                                 size_t height,
                                 cudaMemcpyKind kind,
                                 cudaStream_t stream)
{
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return return_error(cudaErrorInvalidMemcpyDirection);
    if (width == 0 || height == 0)
        return cudaSuccess;

    bool initialized = true;
    if (kind == cudaMemcpyHostToHost)
        initialized = runtime_was_initialized_for_host_copy();

    Runtime2DPlan plan = { .kind = kind };
    cudaError_t status = prepare_plan(
        &plan, destination, destination_pitch, source, source_pitch,
        width, height, kind, false, stream, initialized);
    if (status != cudaSuccess)
        return return_error(status);

    if (initialized && plan.kind == cudaMemcpyHostToHost) {
        CUresult result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return driver_error(result);
    }

    status = execute_plan(&plan, false, stream);
    return return_error(status);
}

cudaError_t CUDARTAPI cudaMemcpy2D(void *destination,
                                   size_t destination_pitch,
                                   const void *source,
                                   size_t source_pitch,
                                   size_t width,
                                   size_t height,
                                   cudaMemcpyKind kind)
{
    return memcpy2d_sync(destination, destination_pitch, source, source_pitch,
                         width, height, kind, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2D_ptds(void *destination,
                                        size_t destination_pitch,
                                        const void *source,
                                        size_t source_pitch,
                                        size_t width,
                                        size_t height,
                                        cudaMemcpyKind kind)
{
    return memcpy2d_sync(destination, destination_pitch, source, source_pitch,
                         width, height, kind, cudaStreamPerThread);
}

static CUDA_MEMCPY3D driver_copy_params(const struct cudaMemcpy3DParms *params,
                                       cudaMemcpyKind kind)
{
    const bool source_device = kind == cudaMemcpyDeviceToHost || kind == cudaMemcpyDeviceToDevice;
    const bool destination_device = kind == cudaMemcpyHostToDevice || kind == cudaMemcpyDeviceToDevice;
    return (CUDA_MEMCPY3D){
        .srcXInBytes = params->srcPos.x, .srcY = params->srcPos.y, .srcZ = params->srcPos.z,
        .srcMemoryType = source_device ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST,
        .srcDevice = source_device ? (CUdeviceptr)(uintptr_t)params->srcPtr.ptr : 0,
        .srcHost = source_device ? NULL : params->srcPtr.ptr,
        .srcPitch = params->srcPtr.pitch, .srcHeight = params->srcPtr.ysize,
        .dstXInBytes = params->dstPos.x, .dstY = params->dstPos.y, .dstZ = params->dstPos.z,
        .dstMemoryType = destination_device ? CU_MEMORYTYPE_DEVICE : CU_MEMORYTYPE_HOST,
        .dstDevice = destination_device ? (CUdeviceptr)(uintptr_t)params->dstPtr.ptr : 0,
        .dstHost = destination_device ? NULL : params->dstPtr.ptr,
        .dstPitch = params->dstPtr.pitch, .dstHeight = params->dstPtr.ysize,
        .WidthInBytes = params->extent.width,
        .Height = params->extent.height, .Depth = params->extent.depth
    };
}

static cudaError_t try_capture_pitched_copy(const struct cudaMemcpy3DParms *params,
                                            cudaMemcpyKind kind, cudaStream_t stream,
                                            bool *captured)
{
    *captured = false;
    if (kind == cudaMemcpyHostToHost)
        return cudaSuccess;
    CUstreamCaptureStatus capture;
    CUresult result = cuStreamIsCapturing(stream, &capture);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);
    if (capture == CU_STREAM_CAPTURE_STATUS_INVALIDATED)
        return cudaErrorStreamCaptureInvalidated;
    if (capture == CU_STREAM_CAPTURE_STATUS_NONE)
        return cudaSuccess;
    const CUDA_MEMCPY3D copy = driver_copy_params(params, kind);
    *captured = true;
    return nvkCudaRuntimeFromDriver(cuMemcpy3DAsync_v2(&copy, stream));
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync(void *destination,
                                        size_t destination_pitch,
                                        const void *source,
                                        size_t source_pitch,
                                        size_t width,
                                        size_t height,
                                        cudaMemcpyKind kind,
                                        cudaStream_t stream)
{
    if (kind < cudaMemcpyHostToHost || kind > cudaMemcpyDefault)
        return return_error(cudaErrorInvalidMemcpyDirection);
    if (width == 0 || height == 0)
        return cudaSuccess;

    Runtime2DPlan plan = { .kind = kind };
    cudaError_t status = prepare_plan(
        &plan, destination, destination_pitch, source, source_pitch,
        width, height, kind, true, stream, true);
    if (status != cudaSuccess)
        return return_error(status);

    const struct cudaMemcpy3DParms params = {
        .srcPtr = {(void *)source, source_pitch, source_pitch, height},
        .dstPtr = {destination, destination_pitch, destination_pitch, height},
        .extent = {width, height, 1}
    };
    bool captured;
    status = try_capture_pitched_copy(&params, plan.kind, stream, &captured);
    if (status != cudaSuccess || captured)
        return return_error(status);

    status = execute_plan(&plan, true, stream);
    return return_error(status);
}

cudaError_t CUDARTAPI cudaMemcpy2DAsync_ptsz(void *destination,
                                             size_t destination_pitch,
                                             const void *source,
                                             size_t source_pitch,
                                             size_t width,
                                             size_t height,
                                             cudaMemcpyKind kind,
                                             cudaStream_t stream)
{
    return cudaMemcpy2DAsync(destination, destination_pitch, source,
                             source_pitch, width, height, kind,
                             stream ? stream : cudaStreamPerThread);
}

static cudaError_t memset_pitched(void *pointer, int value, size_t width,
                                   size_t height, size_t depth, size_t pitch,
                                   size_t slice_pitch, cudaStream_t stream,
                                   bool synchronous)
{
    if (!width || !height || !depth)
        return cudaSuccess;
    cudaError_t result = cuda_runtime_ensure_context();
    if (result != cudaSuccess)
        return return_error(result);

    return driver_error(nvkCuMemsetPitched((CUdeviceptr)(uintptr_t)pointer,
                                          (unsigned char)value, width, height,
                                          depth, pitch, slice_pitch, stream,
                                          synchronous));
}

cudaError_t CUDARTAPI cudaMemset2D(void *pointer, size_t pitch, int value,
                                   size_t width, size_t height)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0,
                          cudaStreamLegacy, true);
}

cudaError_t CUDARTAPI cudaMemset2D_ptds(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0,
                          cudaStreamPerThread, true);
}

cudaError_t CUDARTAPI cudaMemset2DAsync(void *pointer, size_t pitch, int value,
                                        size_t width, size_t height,
                                        cudaStream_t stream)
{
    return memset_pitched(pointer, value, width, height, 1, pitch, 0, stream,
                          false);
}

cudaError_t CUDARTAPI cudaMemset2DAsync_ptsz(void *pointer, size_t pitch,
                                             int value, size_t width, size_t height,
                                             cudaStream_t stream)
{
    return cudaMemset2DAsync(pointer, pitch, value, width, height,
                             stream ? stream : cudaStreamPerThread);
}

static cudaError_t memset3d(struct cudaPitchedPtr pitched, int value,
                             struct cudaExtent extent, cudaStream_t stream,
                             bool synchronous)
{
    if (!extent.width || !extent.height || !extent.depth)
        return cudaSuccess;
    size_t slice_pitch = 0;
    if (extent.depth > 1) {
        if (!pitched.pitch || pitched.ysize < extent.height ||
            pitched.ysize > SIZE_MAX / pitched.pitch)
            return return_error(cudaErrorInvalidValue);
        slice_pitch = pitched.pitch * pitched.ysize;
    }
    return memset_pitched(pitched.ptr, value, extent.width, extent.height,
                          extent.depth, pitched.pitch, slice_pitch, stream,
                          synchronous);
}

cudaError_t CUDARTAPI cudaMemset3D(struct cudaPitchedPtr pitched, int value,
                                   struct cudaExtent extent)
{
    return memset3d(pitched, value, extent, cudaStreamLegacy, true);
}

cudaError_t CUDARTAPI cudaMemset3D_ptds(struct cudaPitchedPtr pitched, int value,
                                        struct cudaExtent extent)
{
    return memset3d(pitched, value, extent, cudaStreamPerThread, true);
}

cudaError_t CUDARTAPI cudaMemset3DAsync(struct cudaPitchedPtr pitched, int value,
                                        struct cudaExtent extent,
                                        cudaStream_t stream)
{
    return memset3d(pitched, value, extent, stream, false);
}

cudaError_t CUDARTAPI cudaMemset3DAsync_ptsz(struct cudaPitchedPtr pitched,
                                             int value, struct cudaExtent extent,
                                             cudaStream_t stream)
{
    return cudaMemset3DAsync(pitched, value, extent,
                             stream ? stream : cudaStreamPerThread);
}

typedef struct Runtime3DPlan {
    uintptr_t destination;
    uintptr_t source;
    size_t destination_plane_stride;
    size_t source_plane_stride;
    bool runtime_initialized;
    cudaMemcpyKind resolved_kind;
} Runtime3DPlan;

static bool add_size_checked(size_t left, size_t right, size_t *result)
{
    if (right > SIZE_MAX - left)
        return false;
    *result = left + right;
    return true;
}

static cudaError_t validate_pitched_3d_region(
    const struct cudaPitchedPtr *pitched, const struct cudaPos *position,
    const struct cudaExtent *extent, uintptr_t *first_row,
    size_t *plane_stride)
{
    if (!pitched || !position || !extent || !first_row || !plane_stride ||
        !pitched->ptr)
        return cudaErrorInvalidValue;
    if (pitched->pitch < pitched->xsize)
        return cudaErrorInvalidPitchValue;
    if (position->x > pitched->xsize ||
        extent->width > pitched->xsize - position->x ||
        position->y > pitched->ysize ||
        extent->height > pitched->ysize - position->y)
        return cudaErrorInvalidValue;
    if (pitched->pitch == 0 || pitched->ysize == 0 ||
        pitched->pitch > SIZE_MAX / pitched->ysize)
        return cudaErrorInvalidPitchValue;

    size_t row_offset = position->y * pitched->pitch;
    size_t first_offset = 0;
    if (!add_size_checked(position->x, row_offset, &first_offset))
        return cudaErrorInvalidValue;
    size_t stride = pitched->pitch * pitched->ysize;
    if (position->z > SIZE_MAX / stride)
        return cudaErrorInvalidValue;
    size_t first_slice_offset = position->z * stride;
    if (!add_size_checked(first_offset, first_slice_offset, &first_offset))
        return cudaErrorInvalidValue;

    size_t last_z = 0;
    if (!add_size_checked(position->z, extent->depth - 1, &last_z) ||
        last_z > SIZE_MAX / stride)
        return cudaErrorInvalidValue;
    size_t last_slice_offset = last_z * stride;
    size_t last_row_offset = 0;
    if (extent->height - 1 > SIZE_MAX / pitched->pitch)
        return cudaErrorInvalidValue;
    last_row_offset = (extent->height - 1) * pitched->pitch;
    size_t last_byte_offset = last_slice_offset;
    if (!add_size_checked(last_byte_offset, row_offset, &last_byte_offset) ||
        !add_size_checked(last_byte_offset, last_row_offset,
                          &last_byte_offset) ||
        !add_size_checked(last_byte_offset, position->x, &last_byte_offset) ||
        !add_size_checked(last_byte_offset, extent->width, &last_byte_offset))
        return cudaErrorInvalidValue;

    uintptr_t base = (uintptr_t)pitched->ptr;
    if (first_offset > UINTPTR_MAX - base ||
        last_byte_offset > UINTPTR_MAX - base)
        return cudaErrorInvalidValue;
    *first_row = base + first_offset;
    *plane_stride = stride;
    return cudaSuccess;
}

/* Driver widths and X offsets are bytes. Runtime 3D widths and array X
 * offsets are elements. Pointer offsets and 1D/2D calls always use bytes. */
static cudaError_t array_copy_params(const struct cudaMemcpy3DParms *input, bool byte_units,
                                      CUDA_MEMCPY3D *copy)
{
    if (!!input->srcArray == !!input->srcPtr.ptr ||
        !!input->dstArray == !!input->dstPtr.ptr ||
        (!input->srcArray && !input->dstArray))
        return cudaErrorInvalidValue;
    if (input->kind < cudaMemcpyHostToHost || input->kind > cudaMemcpyDefault)
        return cudaErrorInvalidMemcpyDirection;
    struct cudaMemcpy3DParms p = *input;
    size_t element = 1;
    cudaError_t status = nvkRuntimeArrayElement(p.srcArray ? p.srcArray : p.dstArray, &element);
    if (status != cudaSuccess)
        return status;
    if (!byte_units) {
        if (p.extent.width > SIZE_MAX / element ||
            (p.srcArray && p.srcPos.x > SIZE_MAX / element) ||
            (p.dstArray && p.dstPos.x > SIZE_MAX / element))
            return cudaErrorInvalidValue;
        p.extent.width *= element;
        if (p.srcArray)
            p.srcPos.x *= element;
        if (p.dstArray)
            p.dstPos.x *= element;
    }
    RuntimeCopyPointerInfo src = {.type = RUNTIME_COPY_DEVICE};
    RuntimeCopyPointerInfo dst = {.type = RUNTIME_COPY_DEVICE};
    uintptr_t start;
    size_t stride;
    if (!p.srcArray) {
        status = validate_pitched_3d_region(&p.srcPtr, &p.srcPos, &p.extent, &start, &stride);
        if (status == cudaSuccess)
            status = nvkRuntimeClassifyCopyPointer((const void *)start, &src);
    } else if (!p.dstArray) {
        status = validate_pitched_3d_region(&p.dstPtr, &p.dstPos, &p.extent, &start, &stride);
        if (status == cudaSuccess)
            status = nvkRuntimeClassifyCopyPointer((const void *)start, &dst);
    }
    if (status == cudaSuccess)
        status = nvkRuntimeResolveCopyKind(&dst, &src, &p.kind);
    if (status != cudaSuccess)
        return status;
    *copy = driver_copy_params(&p, p.kind);
    if (p.srcArray) {
        copy->srcMemoryType = CU_MEMORYTYPE_ARRAY;
        copy->srcArray = (CUarray)p.srcArray;
    }
    if (p.dstArray) {
        copy->dstMemoryType = CU_MEMORYTYPE_ARRAY;
        copy->dstArray = (CUarray)p.dstArray;
    }
    return cudaSuccess;
}

static cudaError_t array_transfer(const struct cudaMemcpy3DParms *p, bool byte_units,
                                   bool async, cudaStream_t stream)
{
    if (!p->extent.width || !p->extent.height || !p->extent.depth)
        return cudaSuccess;
    CUDA_MEMCPY3D copy;
    cudaError_t status = array_copy_params(p, byte_units, &copy);
    if (status != cudaSuccess)
        return return_error(status);
    if (async)
        return driver_error(cuMemcpy3DAsync_v2(&copy, stream));
    return driver_error(stream == cudaStreamPerThread
        ? cuMemcpy3D_v2_ptds(&copy) : cuMemcpy3D_v2(&copy));
}

cudaError_t CUDARTAPI cudaMemcpyToArray(cudaArray_t dst, size_t dx, size_t dy,
    const void *src,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DToArray(dst, dx, dy, src, width,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpyToArray_ptds(cudaArray_t dst, size_t dx, size_t dy,
    const void *src,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DToArray_ptds(dst, dx, dy, src, width,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpyToArrayAsync(cudaArray_t dst, size_t dx, size_t dy,
    const void *src,
    size_t width,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpy2DToArrayAsync(dst, dx, dy, src, width,
        width, 1, kind, stream);
}

cudaError_t CUDARTAPI cudaMemcpyToArrayAsync_ptsz(cudaArray_t dst, size_t dx, size_t dy,
    const void *src,
    size_t width,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpy2DToArrayAsync_ptsz(dst, dx, dy, src, width,
        width, 1, kind, stream);
}

cudaError_t CUDARTAPI cudaMemcpyFromArray(void *dst,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DFromArray(dst, width, src, sx, sy,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpyFromArray_ptds(void *dst,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DFromArray_ptds(dst, width, src, sx, sy,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpyFromArrayAsync(void *dst,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpy2DFromArrayAsync(dst, width, src, sx, sy,
        width, 1, kind, stream);
}

cudaError_t CUDARTAPI cudaMemcpyFromArrayAsync_ptsz(void *dst,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    return cudaMemcpy2DFromArrayAsync_ptsz(dst, width, src, sx, sy,
        width, 1, kind, stream);
}

cudaError_t CUDARTAPI cudaMemcpyArrayToArray(cudaArray_t dst, size_t dx, size_t dy,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DArrayToArray(dst, dx, dy, src, sx, sy,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpyArrayToArray_ptds(cudaArray_t dst, size_t dx, size_t dy,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width,
    enum cudaMemcpyKind kind)
{
    return cudaMemcpy2DArrayToArray_ptds(dst, dx, dy, src, sx, sy,
        width, 1, kind);
}

cudaError_t CUDARTAPI cudaMemcpy2DToArray(cudaArray_t dst, size_t dx, size_t dy,
    const void *src, size_t spitch,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcPtr = {(void *)src, spitch, spitch, height},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2DToArray_ptds(cudaArray_t dst, size_t dx, size_t dy,
    const void *src, size_t spitch,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcPtr = {(void *)src, spitch, spitch, height},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy2DToArrayAsync(cudaArray_t dst, size_t dx, size_t dy,
    const void *src, size_t spitch,
    size_t width, size_t height,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    const struct cudaMemcpy3DParms p = {
        .srcPtr = {(void *)src, spitch, spitch, height},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, true, stream ? stream : cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2DToArrayAsync_ptsz(cudaArray_t dst, size_t dx, size_t dy,
    const void *src, size_t spitch,
    size_t width, size_t height,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    const struct cudaMemcpy3DParms p = {
        .srcPtr = {(void *)src, spitch, spitch, height},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, true, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy2DFromArray(void *dst, size_t dpitch,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstPtr = {dst, dpitch, dpitch, height},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2DFromArray_ptds(void *dst, size_t dpitch,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstPtr = {dst, dpitch, dpitch, height},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy2DFromArrayAsync(void *dst, size_t dpitch,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstPtr = {dst, dpitch, dpitch, height},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, true, stream ? stream : cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2DFromArrayAsync_ptsz(void *dst, size_t dpitch,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind, cudaStream_t stream)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstPtr = {dst, dpitch, dpitch, height},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, true, stream ? stream : cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy2DArrayToArray(cudaArray_t dst, size_t dx, size_t dy,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy2DArrayToArray_ptds(cudaArray_t dst, size_t dx, size_t dy,
    cudaArray_const_t src, size_t sx, size_t sy,
    size_t width, size_t height,
    enum cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms p = {
        .srcArray = (cudaArray_t)src, .srcPos = {sx, sy, 0},
        .dstArray = dst, .dstPos = {dx, dy, 0},
        .extent = {width, height, 1}, .kind = kind
    };
    return array_transfer(&p, true, false, cudaStreamPerThread);
}

cudaError_t nvkRuntimePrepareGraphCopy(const struct cudaMemcpy3DParms *params,
                                      CUDA_MEMCPY3D *copy)
{
    if (!params || !params->extent.width || !params->extent.height || !params->extent.depth)
        return cudaErrorInvalidValue;
    if (params->kind < cudaMemcpyHostToHost || params->kind > cudaMemcpyDefault)
        return cudaErrorInvalidMemcpyDirection;
    if (params->srcArray || params->dstArray)
        return array_copy_params(params, false, copy);

    uintptr_t source_start, destination_start;
    size_t plane_stride;
    cudaError_t status = validate_pitched_3d_region(&params->srcPtr, &params->srcPos,
                                                    &params->extent, &source_start, &plane_stride);
    if (status == cudaSuccess)
        status = validate_pitched_3d_region(&params->dstPtr, &params->dstPos,
                                            &params->extent, &destination_start, &plane_stride);
    if (status != cudaSuccess)
        return status;

    status = cuda_runtime_ensure_context();
    if (status != cudaSuccess)
        return status;
    RuntimeCopyPointerInfo source_info, destination_info;
    status = nvkRuntimeClassifyCopyPointer((const void *)source_start, &source_info);
    if (status == cudaSuccess)
        status = nvkRuntimeClassifyCopyPointer((const void *)destination_start, &destination_info);
    cudaMemcpyKind kind = params->kind;
    if (status == cudaSuccess)
        status = nvkRuntimeResolveCopyKind(&destination_info, &source_info, &kind);
    if (status != cudaSuccess)
        return status;

    *copy = driver_copy_params(params, kind);
    return cudaSuccess;
}

static struct cudaMemcpy3DParms linear_graph_copy(void *destination, const void *source,
                                                 size_t bytes, cudaMemcpyKind kind)
{
    return (struct cudaMemcpy3DParms){
        .srcPtr = {(void *)source, bytes, bytes, 1},
        .dstPtr = {destination, bytes, bytes, 1},
        .extent = {bytes, 1, 1},
        .kind = kind
    };
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNode(
    cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, const struct cudaMemcpy3DParms *params)
{
    if (!node)
        return return_error(cudaErrorInvalidValue);
    CUDA_MEMCPY3D copy;
    cudaError_t status = nvkRuntimePrepareGraphCopy(params, &copy);
    if (status != cudaSuccess)
        return return_error(status);
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return driver_error(result);
    return driver_error(cuGraphAddMemcpyNode(node, graph, dependencies, count, &copy, context));
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNode1D(
    cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t count, void *destination, const void *source, size_t bytes, cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms params = linear_graph_copy(destination, source, bytes, kind);
    return cudaGraphAddMemcpyNode(node, graph, dependencies, count, &params);
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeGetParams(
    cudaGraphNode_t node, struct cudaMemcpy3DParms *params)
{
    if (!params)
        return return_error(cudaErrorInvalidValue);
    cudaError_t status = cuda_runtime_ensure_context();
    if (status != cudaSuccess)
        return status;
    CUDA_MEMCPY3D copy;
    CUresult result = cuGraphMemcpyNodeGetParams(node, &copy);
    if (result != CUDA_SUCCESS)
        return driver_error(result);
    const bool source_device = copy.srcMemoryType != CU_MEMORYTYPE_HOST;
    const bool destination_device = copy.dstMemoryType != CU_MEMORYTYPE_HOST;
    size_t element = 1;
    if (copy.srcArray || copy.dstArray) {
        status = nvkRuntimeArrayElement((cudaArray_t)(copy.srcArray ? copy.srcArray : copy.dstArray),
                                        &element);
        if (status != cudaSuccess)
            return return_error(status);
    }
    const cudaMemcpyKind kind = source_device
        ? (destination_device ? cudaMemcpyDeviceToDevice : cudaMemcpyDeviceToHost)
        : (destination_device ? cudaMemcpyHostToDevice : cudaMemcpyHostToHost);
    *params = (struct cudaMemcpy3DParms){
        .srcPtr = {source_device ? (void *)(uintptr_t)copy.srcDevice : (void *)copy.srcHost,
                   copy.srcPitch, copy.srcPitch, copy.srcHeight ? copy.srcHeight : copy.srcY + copy.Height},
        .srcPos = {copy.srcXInBytes, copy.srcY, copy.srcZ},
        .dstPtr = {destination_device ? (void *)(uintptr_t)copy.dstDevice : copy.dstHost,
                   copy.dstPitch, copy.dstPitch, copy.dstHeight ? copy.dstHeight : copy.dstY + copy.Height},
        .dstPos = {copy.dstXInBytes, copy.dstY, copy.dstZ},
        .extent = {copy.WidthInBytes / element, copy.Height, copy.Depth},
        .kind = kind
    };
    if (copy.srcArray) {
        params->srcPtr = (struct cudaPitchedPtr){0};
        params->srcArray = (cudaArray_t)copy.srcArray;
        params->srcPos.x /= element;
    }
    if (copy.dstArray) {
        params->dstPtr = (struct cudaPitchedPtr){0};
        params->dstArray = (cudaArray_t)copy.dstArray;
        params->dstPos.x /= element;
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParams(
    cudaGraphNode_t node, const struct cudaMemcpy3DParms *params)
{
    CUDA_MEMCPY3D copy;
    cudaError_t status = nvkRuntimePrepareGraphCopy(params, &copy);
    if (status != cudaSuccess)
        return return_error(status);
    return driver_error(cuGraphMemcpyNodeSetParams(node, &copy));
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParams1D(
    cudaGraphNode_t node, void *destination, const void *source, size_t bytes, cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms params = linear_graph_copy(destination, source, bytes, kind);
    return cudaGraphMemcpyNodeSetParams(node, &params);
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams(
    cudaGraphExec_t exec, cudaGraphNode_t node, const struct cudaMemcpy3DParms *params)
{
    CUDA_MEMCPY3D copy;
    cudaError_t status = nvkRuntimePrepareGraphCopy(params, &copy);
    if (status != cudaSuccess)
        return return_error(status);
    CUcontext context = NULL;
    CUresult result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return driver_error(result);
    return driver_error(cuGraphExecMemcpyNodeSetParams(exec, node, &copy, context));
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParams1D(
    cudaGraphExec_t exec, cudaGraphNode_t node, void *destination, const void *source,
    size_t bytes, cudaMemcpyKind kind)
{
    const struct cudaMemcpy3DParms params = linear_graph_copy(destination, source, bytes, kind);
    return cudaGraphExecMemcpyNodeSetParams(exec, node, &params);
}

typedef struct {
    enum { GRAPH_SYMBOL_ADD, GRAPH_SYMBOL_SET, GRAPH_SYMBOL_EXEC_SET } action;
    cudaGraphNode_t *out;
    cudaGraph_t graph;
    const cudaGraphNode_t *dependencies;
    size_t dependency_count;
    cudaGraphNode_t node;
    cudaGraphExec_t exec;
    void *destination;
    const void *source;
    size_t count, offset;
    cudaMemcpyKind kind;
} GraphSymbolCopy;

/* Keep the registration locked until the Driver has validated the device
 * range and recorded its allocation identity. The graph stores the resolved
 * address, never a pointer into the Runtime registration list. */
static cudaError_t set_graph_symbol_address(CUdeviceptr address, size_t size, void *opaque)
{
    GraphSymbolCopy *c = opaque;
    if (c->offset > size || c->count > size - c->offset ||
        c->offset > UINTPTR_MAX - address)
        return cudaErrorInvalidValue;
    void *symbol = (void *)(uintptr_t)(address + c->offset);
    void *dst = c->destination ? c->destination : symbol;
    const void *src = c->source ? c->source : symbol;
    switch (c->action) {
    case GRAPH_SYMBOL_ADD:
        return cudaGraphAddMemcpyNode1D(c->out, c->graph, c->dependencies,
                                        c->dependency_count, dst, src, c->count, c->kind);
    case GRAPH_SYMBOL_SET:
        return cudaGraphMemcpyNodeSetParams1D(c->node, dst, src, c->count, c->kind);
    case GRAPH_SYMBOL_EXEC_SET:
        return cudaGraphExecMemcpyNodeSetParams1D(c->exec, c->node, dst, src, c->count, c->kind);
    }
    return cudaErrorInvalidValue;
}

static cudaError_t graph_symbol_copy(GraphSymbolCopy *copy, const void *symbol, bool to_symbol)
{
    if (!symbol)
        return return_error(cudaErrorInvalidSymbol);
    if (!copy->count || (to_symbol ? !copy->source : !copy->destination) ||
        (copy->action == GRAPH_SYMBOL_ADD && (!copy->out || !copy->graph ||
            (copy->dependency_count && !copy->dependencies))) ||
        (copy->action != GRAPH_SYMBOL_ADD && !copy->node) ||
        (copy->action == GRAPH_SYMBOL_EXEC_SET && !copy->exec))
        return return_error(cudaErrorInvalidValue);
    if (copy->kind != cudaMemcpyDefault && copy->kind != cudaMemcpyDeviceToDevice &&
        copy->kind != (to_symbol ? cudaMemcpyHostToDevice : cudaMemcpyDeviceToHost))
        return return_error(cudaErrorInvalidMemcpyDirection);
    return nvkCudaRuntimeWithGlobal(symbol, set_graph_symbol_address, copy);
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNodeToSymbol(
    cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t numDependencies, const void *symbol, const void *source,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_ADD, .out = node, .graph = graph, .dependencies = dependencies,
        .dependency_count = numDependencies,
        .source = source, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, true);
}

cudaError_t CUDARTAPI cudaGraphAddMemcpyNodeFromSymbol(
    cudaGraphNode_t *node, cudaGraph_t graph, const cudaGraphNode_t *dependencies,
    size_t numDependencies, void *destination, const void *symbol,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_ADD, .out = node, .graph = graph, .dependencies = dependencies,
        .dependency_count = numDependencies,
        .destination = destination, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, false);
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParamsToSymbol(
    cudaGraphNode_t node, const void *symbol, const void *source,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_SET, .node = node,
        .source = source, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, true);
}

cudaError_t CUDARTAPI cudaGraphMemcpyNodeSetParamsFromSymbol(
    cudaGraphNode_t node, void *destination, const void *symbol,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_SET, .node = node,
        .destination = destination, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, false);
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParamsToSymbol(
    cudaGraphExec_t exec, cudaGraphNode_t node, const void *symbol, const void *source,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_EXEC_SET, .exec = exec, .node = node,
        .source = source, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, true);
}

cudaError_t CUDARTAPI cudaGraphExecMemcpyNodeSetParamsFromSymbol(
    cudaGraphExec_t exec, cudaGraphNode_t node, void *destination, const void *symbol,
    size_t count, size_t offset, cudaMemcpyKind kind)
{
    GraphSymbolCopy copy = {
        .action = GRAPH_SYMBOL_EXEC_SET, .exec = exec, .node = node,
        .destination = destination, .count = count, .offset = offset, .kind = kind
    };
    return graph_symbol_copy(&copy, symbol, false);
}

static bool pitched_3d_regions_overlap(const Runtime3DPlan *plan,
                                      const struct cudaMemcpy3DParms *p)
{
    size_t destination_z = 0;
    size_t destination_y = 0;
    size_t source_z = 0;
    size_t source_y = 0;
    size_t destination_row_offset = 0;
    size_t source_row_offset = 0;

    while (destination_z < p->extent.depth && source_z < p->extent.depth) {
        uintptr_t destination_row = plan->destination +
            destination_z * plan->destination_plane_stride +
            destination_row_offset;
        uintptr_t source_row = plan->source +
            source_z * plan->source_plane_stride + source_row_offset;
        uintptr_t destination_end = destination_row + p->extent.width;
        uintptr_t source_end = source_row + p->extent.width;
        if (destination_row < source_end && source_row < destination_end)
            return true;

        if (destination_end <= source_row) {
            if (++destination_y == p->extent.height) {
                destination_y = 0;
                ++destination_z;
                destination_row_offset = 0;
            } else {
                destination_row_offset += p->dstPtr.pitch;
            }
        } else {
            if (++source_y == p->extent.height) {
                source_y = 0;
                ++source_z;
                source_row_offset = 0;
            } else {
                source_row_offset += p->srcPtr.pitch;
            }
        }
    }
    return false;
}

static cudaError_t prepare_3d_plan(const struct cudaMemcpy3DParms *p,
                                   bool async,
                                   cudaStream_t stream,
                                   Runtime3DPlan *plan)
{
    if (!p || !plan)
        return cudaErrorInvalidValue;
    if (p->kind < cudaMemcpyHostToHost || p->kind > cudaMemcpyDefault)
        return cudaErrorInvalidMemcpyDirection;
    if (p->extent.width == 0 || p->extent.height == 0 ||
        p->extent.depth == 0)
        return cudaSuccess;

    cudaError_t status = validate_pitched_3d_region(
        &p->srcPtr, &p->srcPos, &p->extent,
        &plan->source, &plan->source_plane_stride);
    if (status != cudaSuccess)
        return status;
    status = validate_pitched_3d_region(
        &p->dstPtr, &p->dstPos, &p->extent,
        &plan->destination, &plan->destination_plane_stride);
    if (status != cudaSuccess)
        return status;

    plan->runtime_initialized = async || p->kind != cudaMemcpyHostToHost ||
        runtime_was_initialized_for_host_copy();

    for (size_t z = 0; z < p->extent.depth; ++z) {
        Runtime2DPlan slice = { .kind = p->kind };
        uintptr_t destination = plan->destination +
            z * plan->destination_plane_stride;
        uintptr_t source = plan->source + z * plan->source_plane_stride;
        status = prepare_plan(
            &slice, (void *)destination, p->dstPtr.pitch,
            (const void *)source, p->srcPtr.pitch,
            p->extent.width, p->extent.height, p->kind, async, stream,
            plan->runtime_initialized);
        if (status != cudaSuccess)
            return status;
        if (z == 0)
            plan->resolved_kind = slice.kind;
        else if (plan->resolved_kind != slice.kind)
            return cudaErrorInvalidValue;
    }

    if ((plan->resolved_kind == cudaMemcpyHostToHost ||
         plan->resolved_kind == cudaMemcpyDeviceToDevice) &&
        pitched_3d_regions_overlap(plan, p))
        return cudaErrorInvalidValue;

    return cudaSuccess;
}

static cudaError_t memcpy3d(const struct cudaMemcpy3DParms *p,
                            bool async,
                            cudaStream_t stream)
{
    if (p->srcArray || p->dstArray)
        return array_transfer(p, false, async, stream);
    Runtime3DPlan plan = { .destination = 0 };
    cudaError_t status = prepare_3d_plan(p, async, stream, &plan);
    if (status != cudaSuccess)
        return return_error(status);
    if (p->extent.width == 0 || p->extent.height == 0 ||
        p->extent.depth == 0)
        return cudaSuccess;
    if (async) {
        bool captured;
        status = try_capture_pitched_copy(p, plan.resolved_kind, stream, &captured);
        if (status != cudaSuccess || captured)
            return return_error(status);
    }

    for (size_t z = 0; z < p->extent.depth; ++z) {
        Runtime2DPlan slice = { .kind = p->kind };
        uintptr_t destination = plan.destination +
            z * plan.destination_plane_stride;
        uintptr_t source = plan.source + z * plan.source_plane_stride;
        status = prepare_plan(
            &slice, (void *)destination, p->dstPtr.pitch,
            (const void *)source, p->srcPtr.pitch,
            p->extent.width, p->extent.height, p->kind, async, stream,
            plan.runtime_initialized);
        if (status != cudaSuccess)
            return return_error(status);
        status = execute_plan(&slice, async, stream);
        if (status != cudaSuccess)
            return return_error(status);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy3D(const struct cudaMemcpy3DParms *p)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, false, cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy3D_ptds(const struct cudaMemcpy3DParms *p)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, false, cudaStreamPerThread);
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync(const struct cudaMemcpy3DParms *p,
                                        cudaStream_t stream)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, true, stream ? stream : cudaStreamLegacy);
}

cudaError_t CUDARTAPI cudaMemcpy3DAsync_ptsz(
    const struct cudaMemcpy3DParms *p, cudaStream_t stream)
{
    if (!p)
        return return_error(cudaErrorInvalidValue);
    return memcpy3d(p, true, stream ? stream : cudaStreamPerThread);
}
