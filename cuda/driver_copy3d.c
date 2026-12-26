#define CUDA_SUBSET_NO_V2_SOURCE_ALIASES
#include "cuda_subset.h"
#include "cuda_graph_internal.h"
#include "driver_state_lock.h"

#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(CUmemcpyAttributes) == 24, "CUDA 12.9 batch attributes");
_Static_assert(sizeof(CUmemcpy3DOperand) == 40, "CUDA 12.9 batch operand");
_Static_assert(sizeof(CUDA_MEMCPY3D_BATCH_OP) == 112, "CUDA 12.9 batch operation");

_Static_assert(sizeof(CUDA_MEMCPY3D) == 200,
               "CUDA 12.9 CUDA_MEMCPY3D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY3D) == 8,
               "CUDA 12.9 CUDA_MEMCPY3D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcMemoryType) == 32,
               "CUDA 12.9 CUDA_MEMCPY3D srcMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, srcPitch) == 72,
               "CUDA 12.9 CUDA_MEMCPY3D srcPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, dstMemoryType) == 120,
               "CUDA 12.9 CUDA_MEMCPY3D dstMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, WidthInBytes) == 176,
               "CUDA 12.9 CUDA_MEMCPY3D WidthInBytes offset");
_Static_assert(offsetof(CUDA_MEMCPY3D, Depth) == 192,
               "CUDA 12.9 CUDA_MEMCPY3D Depth offset");
_Static_assert(sizeof(CUDA_MEMCPY2D) == 128,
               "CUDA 12.9 CUDA_MEMCPY2D ABI size");
_Static_assert(_Alignof(CUDA_MEMCPY2D) == 8,
               "CUDA 12.9 CUDA_MEMCPY2D ABI alignment");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcMemoryType) == 16,
               "CUDA 12.9 CUDA_MEMCPY2D srcMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, srcPitch) == 48,
               "CUDA 12.9 CUDA_MEMCPY2D srcPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstMemoryType) == 72,
               "CUDA 12.9 CUDA_MEMCPY2D dstMemoryType offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, dstPitch) == 104,
               "CUDA 12.9 CUDA_MEMCPY2D dstPitch offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, WidthInBytes) == 112,
               "CUDA 12.9 CUDA_MEMCPY2D WidthInBytes offset");
_Static_assert(offsetof(CUDA_MEMCPY2D, Height) == 120,
               "CUDA 12.9 CUDA_MEMCPY2D Height offset");

typedef enum DriverCopy3DKind {
    DRIVER_COPY3D_HOST_TO_HOST,
    DRIVER_COPY3D_HOST_TO_DEVICE,
    DRIVER_COPY3D_DEVICE_TO_HOST,
    DRIVER_COPY3D_DEVICE_TO_DEVICE
} DriverCopy3DKind;

typedef struct DriverCopy3DPlan {
    uintptr_t source;
    uintptr_t destination;
    size_t source_pitch;
    size_t destination_pitch;
    size_t source_slice_pitch;
    size_t destination_slice_pitch;
    size_t width;
    size_t height;
    size_t depth;
    CudaArrayTiles source_tiles, destination_tiles;
    DriverCopy3DKind kind;
} DriverCopy3DPlan;

static bool add_checked(size_t left, size_t right, size_t *result)
{
    if (right > SIZE_MAX - left)
        return false;
    *result = left + right;
    return true;
}

static bool multiply_checked(size_t left, size_t right, size_t *result)
{
    if (left != 0 && right > SIZE_MAX / left)
        return false;
    *result = left * right;
    return true;
}

static CUresult validate_linear_operand(CUdeviceptr device,
                                        const void *host,
                                        size_t x,
                                        size_t y,
                                        size_t z,
                                        size_t pitch,
                                        size_t row_count,
                                        size_t depth_count,
                                        size_t height,
                                        size_t width,
                                        size_t available,
                                        uintptr_t *first,
                                        size_t *slice_pitch)
{
    if ((!device && !host) || (device && host) || !first || !slice_pitch)
        return CUDA_ERROR_INVALID_VALUE;

    size_t x_end = 0;
    size_t y_end = 0;
    if (!add_checked(x, width, &x_end) || !add_checked(y, row_count, &y_end))
        return CUDA_ERROR_INVALID_VALUE;
    if (pitch == 0 || pitch < x_end)
        return CUDA_ERROR_INVALID_VALUE;
    if (height != 0 && y_end > height)
        return CUDA_ERROR_INVALID_VALUE;
    if (height == 0 && (z != 0 || depth_count != 1))
        return CUDA_ERROR_INVALID_VALUE;

    size_t effective_height = height ? height : y_end;
    size_t plane_stride = 0;
    if ((z != 0 || depth_count > 1) &&
        !multiply_checked(pitch, effective_height, &plane_stride))
        return CUDA_ERROR_INVALID_VALUE;

    size_t z_offset = 0;
    size_t y_offset = 0;
    size_t first_offset = 0;
    if (!multiply_checked(z, plane_stride, &z_offset) ||
        !multiply_checked(y, pitch, &y_offset) ||
        !add_checked(z_offset, y_offset, &first_offset) ||
        !add_checked(first_offset, x, &first_offset))
        return CUDA_ERROR_INVALID_VALUE;

    size_t last_z = 0;
    size_t last_y = 0;
    size_t last_z_offset = 0;
    size_t last_y_offset = 0;
    size_t last_end = 0;
    if (!add_checked(z, depth_count - 1, &last_z) ||
        !add_checked(y, row_count - 1, &last_y) ||
        !multiply_checked(last_z, plane_stride, &last_z_offset) ||
        !multiply_checked(last_y, pitch, &last_y_offset) ||
        !add_checked(last_z_offset, last_y_offset, &last_end) ||
        !add_checked(last_end, x, &last_end) ||
        !add_checked(last_end, width, &last_end))
        return CUDA_ERROR_INVALID_VALUE;

    uintptr_t base = device ? (uintptr_t)device : (uintptr_t)host;
    if (last_end > available || first_offset > UINTPTR_MAX - base ||
        last_end > UINTPTR_MAX - base)
        return CUDA_ERROR_INVALID_VALUE;
    *first = base + first_offset;
    *slice_pitch = plane_stride;
    return CUDA_SUCCESS;
}

/* A registered device address remains a device endpoint even if a VMM
 * mapping is inactive. Row preflight checks access and graph ownership.
 * Unknown addresses still have to pass the host VM protection checks. */
static CUresult classify_address(CUdeviceptr ptr, CUmemorytype *kind, size_t *available)
{
    if (!ptr)
        return CUDA_ERROR_INVALID_VALUE;
    unsigned int type;
    CUdeviceptr base;
    size_t size;
    CUpointer_attribute attrs[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
        CU_POINTER_ATTRIBUTE_RANGE_START_ADDR, CU_POINTER_ATTRIBUTE_RANGE_SIZE};
    void *out[] = {&type, &base, &size};
    CUresult result = cuPointerGetAttributes(3, attrs, out, ptr);
    if (result != CUDA_SUCCESS)
        return result;
    if (type) {
        if (ptr < base || ptr - base >= size)
            return CUDA_ERROR_INVALID_VALUE;
        *available = size - (size_t)(ptr - base);
    }
    *kind = type ? (CUmemorytype)type : CU_MEMORYTYPE_HOST;
    return CUDA_SUCCESS;
}

/* Lower array coordinates only for execution. Graphs retain the opaque
 * handle and look it up again on every replay, including validation. */
static CUresult resolve_array(CUarray array, size_t x, size_t width, size_t z,
                              size_t depth, size_t *element, CUdeviceptr *address,
                              size_t *pitch, size_t *height, size_t *available,
                              CudaArrayTiles *tiles)
{
    CUDA_ARRAY3D_DESCRIPTOR desc;
    size_t bytes;
    CUresult result = nvk_array_layout(array, &desc, address, &bytes, tiles);
    if (result != CUDA_SUCCESS)
        return result;
    const size_t layers = desc.Depth ? desc.Depth : 1;
    if ((*element && *element != bytes) || x % bytes || width % bytes ||
        z >= layers || depth > layers - z)
        return CUDA_ERROR_INVALID_VALUE;
    *element = bytes;
    *pitch = desc.Width * bytes;
    *height = desc.Height ? desc.Height : 1;
    *available = *pitch * *height * layers;
    return CUDA_SUCCESS;
}

static CUresult prepare_copy3d(CUDA_MEMCPY3D *copy,
                               DriverCopy3DPlan *plan)
{
    if (!copy || !plan)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0 || copy->Depth == 0)
        return CUDA_SUCCESS;

    /* CUDA uses the Device fields for both unified addresses. Normalize
     * only the private copy, including ignored Host and Array fields. */
    size_t source_available = SIZE_MAX, destination_available = SIZE_MAX;
    if (copy->srcMemoryType == CU_MEMORYTYPE_UNIFIED) {
        CUresult result = classify_address(copy->srcDevice, &copy->srcMemoryType,
                                           &source_available);
        if (result != CUDA_SUCCESS)
            return result;
        copy->srcArray = NULL;
        copy->srcHost = NULL;
        if (copy->srcMemoryType == CU_MEMORYTYPE_HOST) {
            copy->srcHost = (const void *)(uintptr_t)copy->srcDevice;
            copy->srcDevice = 0;
        }
    }
    if (copy->dstMemoryType == CU_MEMORYTYPE_UNIFIED) {
        CUresult result = classify_address(copy->dstDevice, &copy->dstMemoryType,
                                           &destination_available);
        if (result != CUDA_SUCCESS)
            return result;
        copy->dstArray = NULL;
        copy->dstHost = NULL;
        if (copy->dstMemoryType == CU_MEMORYTYPE_HOST) {
            copy->dstHost = (void *)(uintptr_t)copy->dstDevice;
            copy->dstDevice = 0;
        }
    }
    CudaArrayTiles source_tiles = {0}, destination_tiles = {0};
    CUDA_MEMCPY3D linear;
    if (copy->srcMemoryType == CU_MEMORYTYPE_ARRAY || copy->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
        linear = *copy;
        copy = &linear;
        size_t element = 0;
        if (copy->srcMemoryType == CU_MEMORYTYPE_ARRAY) {
            CUresult result = resolve_array(copy->srcArray, copy->srcXInBytes,
                copy->WidthInBytes, copy->srcZ, copy->Depth, &element, &copy->srcDevice,
                &copy->srcPitch, &copy->srcHeight, &source_available, &source_tiles);
            if (result != CUDA_SUCCESS)
                return result;
            copy->srcArray = NULL;
            copy->srcHost = NULL;
            copy->srcMemoryType = CU_MEMORYTYPE_DEVICE;
        }
        if (copy->dstMemoryType == CU_MEMORYTYPE_ARRAY) {
            CUresult result = resolve_array(copy->dstArray, copy->dstXInBytes,
                copy->WidthInBytes, copy->dstZ, copy->Depth, &element, &copy->dstDevice,
                &copy->dstPitch, &copy->dstHeight, &destination_available, &destination_tiles);
            if (result != CUDA_SUCCESS)
                return result;
            copy->dstArray = NULL;
            copy->dstHost = NULL;
            copy->dstMemoryType = CU_MEMORYTYPE_DEVICE;
        }
    }
    if (copy->srcArray || copy->dstArray)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->srcMemoryType != CU_MEMORYTYPE_HOST &&
        copy->srcMemoryType != CU_MEMORYTYPE_DEVICE)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->dstMemoryType != CU_MEMORYTYPE_HOST &&
        copy->dstMemoryType != CU_MEMORYTYPE_DEVICE)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->reserved0 || copy->reserved1 || copy->srcLOD || copy->dstLOD)
        return CUDA_ERROR_INVALID_VALUE;

    bool source_is_device = copy->srcMemoryType == CU_MEMORYTYPE_DEVICE;
    bool destination_is_device = copy->dstMemoryType == CU_MEMORYTYPE_DEVICE;
    if ((source_is_device && (copy->srcHost || !copy->srcDevice)) ||
        (!source_is_device && (copy->srcDevice || !copy->srcHost)) ||
        (destination_is_device && (copy->dstHost || !copy->dstDevice)) ||
        (!destination_is_device && (copy->dstDevice || !copy->dstHost)))
        return CUDA_ERROR_INVALID_VALUE;

    *plan = (DriverCopy3DPlan){
        .source_tiles = source_tiles, .destination_tiles = destination_tiles,
        .width = copy->WidthInBytes,
        .height = copy->Height,
        .depth = copy->Depth,
        .kind = source_is_device
            ? (destination_is_device ? DRIVER_COPY3D_DEVICE_TO_DEVICE
                                     : DRIVER_COPY3D_DEVICE_TO_HOST)
            : (destination_is_device ? DRIVER_COPY3D_HOST_TO_DEVICE
                                     : DRIVER_COPY3D_HOST_TO_HOST),
        .source_pitch = copy->srcPitch,
        .destination_pitch = copy->dstPitch
    };

    CUresult result = validate_linear_operand(
        source_is_device ? copy->srcDevice : 0,
        source_is_device ? NULL : copy->srcHost,
        copy->srcXInBytes, copy->srcY, copy->srcZ, copy->srcPitch,
        copy->Height, copy->Depth, copy->srcHeight, copy->WidthInBytes,
        source_available, &plan->source, &plan->source_slice_pitch);
    if (result != CUDA_SUCCESS)
        return result;
    return validate_linear_operand(
        destination_is_device ? copy->dstDevice : 0,
        destination_is_device ? NULL : copy->dstHost,
        copy->dstXInBytes, copy->dstY, copy->dstZ, copy->dstPitch,
        copy->Height, copy->Depth, copy->dstHeight, copy->WidthInBytes,
        destination_available, &plan->destination, &plan->destination_slice_pitch);
}

static uintptr_t row_address(uintptr_t first, size_t pitch,
                             size_t slice_pitch, size_t row, size_t slice)
{
    return first + slice * slice_pitch + row * pitch;
}

static bool regions_overlap(const DriverCopy3DPlan *plan)
{
    size_t source_slice = 0;
    size_t source_row = 0;
    size_t destination_slice = 0;
    size_t destination_row = 0;

    while (source_slice < plan->depth && destination_slice < plan->depth) {
        uintptr_t source = row_address(plan->source, plan->source_pitch,
                                       plan->source_slice_pitch,
                                       source_row, source_slice);
        uintptr_t destination = row_address(plan->destination,
                                           plan->destination_pitch,
                                           plan->destination_slice_pitch,
                                           destination_row, destination_slice);
        uintptr_t source_end = source + plan->width;
        uintptr_t destination_end = destination + plan->width;
        if (source < destination_end && destination < source_end)
            return true;

        if (destination_end <= source) {
            if (++destination_row == plan->height) {
                destination_row = 0;
                ++destination_slice;
            }
        } else {
            if (++source_row == plan->height) {
                source_row = 0;
                ++source_slice;
            }
        }
    }
    return false;
}

/* Convert a logical row to the maximal contiguous interval inside a tile.
 * A copy may have different tile boundaries at its two endpoints. */
static uintptr_t tile_span(const CudaArrayTiles *t, uintptr_t logical, size_t *length)
{
    if (!t->tile_bytes)
        return logical;
    const size_t offset = logical - t->base;
    const size_t x = offset % t->row_bytes;
    const size_t y = (offset / t->row_bytes) % t->rows;
    const size_t z = offset / t->row_bytes / t->rows;
    const size_t nx = (t->row_bytes - 1) / t->tile_bytes + 1;
    const size_t ny = (t->rows - 1) / t->tile_rows + 1;
    const size_t index = ((z / t->tile_depth) * ny + y / t->tile_rows) * nx + x / t->tile_bytes;
    const size_t local = ((z % t->tile_depth) * t->tile_rows + y % t->tile_rows) *
                         t->tile_bytes + x % t->tile_bytes;
    const size_t available = t->tile_bytes - x % t->tile_bytes;
    if (*length > available)
        *length = available;
    return t->base + index * t->tile_bytes * t->tile_rows * t->tile_depth + local;
}

static CUresult process_copy_rows(const DriverCopy3DPlan *plan, CUstream stream,
                                  bool asynchronous, CUgraph owner, bool submit)
{
    const bool src_device = plan->kind == DRIVER_COPY3D_DEVICE_TO_HOST ||
                            plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE;
    const bool dst_device = plan->kind == DRIVER_COPY3D_HOST_TO_DEVICE ||
                            plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE;
    for (size_t z = 0; z < plan->depth; ++z) {
        for (size_t y = 0; y < plan->height; ++y) {
            uintptr_t src = row_address(plan->source, plan->source_pitch,
                                        plan->source_slice_pitch, y, z);
            uintptr_t dst = row_address(plan->destination, plan->destination_pitch,
                                        plan->destination_slice_pitch, y, z);
            for (size_t x = 0; x < plan->width;) {
                size_t n = plan->width - x;
                uintptr_t a = tile_span(&plan->source_tiles, src + x, &n);
                uintptr_t b = tile_span(&plan->destination_tiles, dst + x, &n);
                CUdeviceptr ds = src_device ? a : 0, dd = dst_device ? b : 0;
                const void *hs = src_device ? NULL : (const void *)a;
                void *hd = dst_device ? NULL : (void *)b;
                CUresult result;
                if (!submit) {
                    result = owner
                        ? nvk_graph_validate_copy_row(owner, ds, hs, dd, hd, n)
                        : nvkCuMemcpy3DPreflight(stream, ds, hs, dd, hd, n, asynchronous);
                } else if (src_device && dst_device) {
                    result = cuMemcpyDtoDAsync_v2(dd, ds, n, stream);
                } else if (dst_device) {
                    result = cuMemcpyHtoDAsync_v2(dd, hs, n, stream);
                } else if (src_device) {
                    result = cuMemcpyDtoHAsync_v2(hd, ds, n, stream);
                } else {
                    return CUDA_ERROR_INVALID_VALUE;
                }
                if (result != CUDA_SUCCESS)
                    return result;
                x += n;
            }
        }
    }
    return CUDA_SUCCESS;
}

static CUresult preflight_copy3d(const DriverCopy3DPlan *plan,
                                 CUstream stream, bool asynchronous, CUgraph owner)
{
    return process_copy_rows(plan, stream, asynchronous, owner, false);
}

static bool copy3d_overlaps(const DriverCopy3DPlan *plan)
{
    if (plan->kind == DRIVER_COPY3D_DEVICE_TO_DEVICE ||
        plan->kind == DRIVER_COPY3D_HOST_TO_HOST)
        return regions_overlap(plan);

    /* Pinned storage can have a distinct BDA in the same copy. Compare the
     * corresponding CPU ranges so that aliased overlap is rejected too. */
    DriverCopy3DPlan aliases = *plan;
    uintptr_t *device = plan->kind == DRIVER_COPY3D_HOST_TO_DEVICE
        ? &aliases.destination : &aliases.source;
    void *host = NULL;
    if (cuPointerGetAttribute(&host, CU_POINTER_ATTRIBUTE_HOST_POINTER,
                              (CUdeviceptr)*device) != CUDA_SUCCESS)
        return false;
    *device = (uintptr_t)host;
    return regions_overlap(&aliases);
}

CUresult nvk_graph_validate_copy3d(CUDA_MEMCPY3D *copy, CUgraph owner)
{
    if (!copy || !owner || !copy->WidthInBytes || !copy->Height || !copy->Depth)
        return CUDA_ERROR_INVALID_VALUE;
    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy3d(copy, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    result = preflight_copy3d(&plan, NULL, true, owner);
    if (result != CUDA_SUCCESS)
        return result;
    return copy3d_overlaps(&plan) ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

static void copy_host_rows(const DriverCopy3DPlan *plan)
{
    for (size_t z = 0; z < plan->depth; ++z) {
        for (size_t y = 0; y < plan->height; ++y) {
            uintptr_t source = row_address(plan->source, plan->source_pitch,
                                           plan->source_slice_pitch, y, z);
            uintptr_t destination = row_address(plan->destination, plan->destination_pitch,
                                                plan->destination_slice_pitch, y, z);
            memmove((void *)destination, (const void *)source, plan->width);
        }
    }
}

static void replay_host_copy(void *data)
{
    copy_host_rows(data);
    free(data);
}

static CUresult submit_copy3d(const CUDA_MEMCPY3D *copy,
                               const DriverCopy3DPlan *plan,
                               CUstream stream,
                               bool asynchronous)
{
    CUresult result;

    /* Reuse the synchronous Driver paths for contiguous copies. In
     * particular, legacy pageable uploads need no full-size staging buffer. */
    if (!asynchronous && plan->height == 1 && plan->depth == 1 &&
        !plan->source_tiles.tile_bytes && !plan->destination_tiles.tile_bytes) {
        const bool ptds = stream == CU_STREAM_PER_THREAD;
        switch (plan->kind) {
        case DRIVER_COPY3D_HOST_TO_DEVICE:
            return ptds ? cuMemcpyHtoD_v2_ptds(plan->destination, (const void *)plan->source, plan->width)
                        : cuMemcpyHtoD_v2(plan->destination, (const void *)plan->source, plan->width);
        case DRIVER_COPY3D_DEVICE_TO_HOST:
            return ptds ? cuMemcpyDtoH_v2_ptds((void *)plan->destination, plan->source, plan->width)
                        : cuMemcpyDtoH_v2((void *)plan->destination, plan->source, plan->width);
        case DRIVER_COPY3D_DEVICE_TO_DEVICE:
            return ptds ? cuMemcpyDtoD_v2_ptds(plan->destination, plan->source, plan->width)
                        : cuMemcpyDtoD_v2(plan->destination, plan->source, plan->width);
        case DRIVER_COPY3D_HOST_TO_HOST:
            break;
        }
    }

    if (asynchronous) {
        CUcontext context = NULL;
        result = cuCtxGetCurrent(&context);
        if (result != CUDA_SUCCESS)
            return result;
        CudaCaptureStream *target = NULL;
        result = nvk_graph_capture_target(context, stream, &target);
        if (result != CUDA_SUCCESS)
            return result;
        /* Row preflight has checked the full rectangle. Capture one operation
         * so graph queries and updates retain the original pitches and offsets. */
        if (target)
            return nvk_graph_capture_copy(target, copy);
    }

    if (plan->kind == DRIVER_COPY3D_HOST_TO_HOST) {
        const CudaGraphReplayPhase phase = nvk_graph_replay_phase();
        if (phase == GRAPH_REPLAY_VALIDATE)
            return cuLaunchHostFunc(stream, replay_host_copy, NULL);
        if (phase == GRAPH_REPLAY_ENQUEUE) {
            DriverCopy3DPlan *snapshot = malloc(sizeof(*snapshot));
            if (!snapshot)
                return CUDA_ERROR_OUT_OF_MEMORY;
            *snapshot = *plan;
            result = cuLaunchHostFunc(stream, replay_host_copy, snapshot);
            if (result != CUDA_SUCCESS)
                free(snapshot);
            return result;
        }
        result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            return result;
        copy_host_rows(plan);
        return CUDA_SUCCESS;
    }

    result = process_copy_rows(plan, stream, asynchronous, NULL, true);
    if (result != CUDA_SUCCESS)
        return result;
    return asynchronous ? CUDA_SUCCESS : cuStreamSynchronize(stream);
}

static CUresult validate_copy3d(const DriverCopy3DPlan *plan, CUstream stream,
                                bool asynchronous)
{
    CUresult result = preflight_copy3d(plan, stream, asynchronous, NULL);
    if (result != CUDA_SUCCESS)
        return result;
    return copy3d_overlaps(plan) ? CUDA_ERROR_INVALID_VALUE : CUDA_SUCCESS;
}

static CUresult execute_copy3d(const CUDA_MEMCPY3D *copy, const DriverCopy3DPlan *plan,
                               CUstream stream, bool asynchronous)
{
    CUresult result = validate_copy3d(plan, stream, asynchronous);
    return result == CUDA_SUCCESS ? submit_copy3d(copy, plan, stream, asynchronous) : result;
}

typedef struct BatchCopy {
    CUDA_MEMCPY3D volume;
    DriverCopy3DPlan plan;
    bool drain_source;
} BatchCopy;

/* The Runtime has ABI-equivalent descriptors with distinct C types. Always
 * snapshot caller storage by bytes before using it as a Driver descriptor. */
static void read_element(void *out, const void *array, size_t index, size_t width)
{
    memcpy(out, (const unsigned char *)array + index * width, width);
}

static CUresult prepare_batch_item(BatchCopy *item, const CUDA_MEMCPY3D_BATCH_OP *op,
                                   CUstream stream, CudaCaptureStream *capture,
                                   bool *wait_before)
{
    if (op->srcAccessOrder < CU_MEMCPY_SRC_ACCESS_ORDER_STREAM ||
        op->srcAccessOrder > CU_MEMCPY_SRC_ACCESS_ORDER_ANY ||
        (op->flags & ~CU_MEMCPY_FLAG_PREFER_OVERLAP_WITH_COMPUTE) ||
        !op->extent.width || !op->extent.height || !op->extent.depth)
        return CUDA_ERROR_INVALID_VALUE;
    const bool src_array = op->src.type == CU_MEMCPY_OPERAND_TYPE_ARRAY;
    const bool dst_array = op->dst.type == CU_MEMCPY_OPERAND_TYPE_ARRAY;
    if ((!src_array && op->src.type != CU_MEMCPY_OPERAND_TYPE_POINTER) ||
        (!dst_array && op->dst.type != CU_MEMCPY_OPERAND_TYPE_POINTER))
        return CUDA_ERROR_INVALID_VALUE;

    size_t element = 1;
    if (src_array || dst_array) {
        CUresult status = nvk_array_layout(src_array ? op->src.op.array.array :
            op->dst.op.array.array, NULL, NULL, &element, NULL);
        if (status != CUDA_SUCCESS)
            return status;
    }
    item->drain_source = op->srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_DURING_API_CALL;
    CUDA_MEMCPY3D *v = &item->volume;
    *v = (CUDA_MEMCPY3D){.Height = op->extent.height, .Depth = op->extent.depth};
    if (!multiply_checked(op->extent.width, element, &v->WidthInBytes))
        return CUDA_ERROR_INVALID_VALUE;
    if (src_array) {
        v->srcMemoryType = CU_MEMORYTYPE_ARRAY;
        v->srcArray = op->src.op.array.array;
        if (!multiply_checked(op->src.op.array.offset.x, element, &v->srcXInBytes))
            return CUDA_ERROR_INVALID_VALUE;
        v->srcY = op->src.op.array.offset.y;
        v->srcZ = op->src.op.array.offset.z;
    } else {
        v->srcMemoryType = CU_MEMORYTYPE_UNIFIED;
        v->srcDevice = op->src.op.ptr.ptr;
        if (!multiply_checked(op->src.op.ptr.rowLength, element, &v->srcPitch))
            return CUDA_ERROR_INVALID_VALUE;
        if (!v->srcPitch)
            v->srcPitch = v->WidthInBytes;
        v->srcHeight = op->src.op.ptr.layerHeight ? op->src.op.ptr.layerHeight : v->Height;
    }
    if (dst_array) {
        v->dstMemoryType = CU_MEMORYTYPE_ARRAY;
        v->dstArray = op->dst.op.array.array;
        if (!multiply_checked(op->dst.op.array.offset.x, element, &v->dstXInBytes))
            return CUDA_ERROR_INVALID_VALUE;
        v->dstY = op->dst.op.array.offset.y;
        v->dstZ = op->dst.op.array.offset.z;
    } else {
        v->dstMemoryType = CU_MEMORYTYPE_UNIFIED;
        v->dstDevice = op->dst.op.ptr.ptr;
        if (!multiply_checked(op->dst.op.ptr.rowLength, element, &v->dstPitch))
            return CUDA_ERROR_INVALID_VALUE;
        if (!v->dstPitch)
            v->dstPitch = v->WidthInBytes;
        v->dstHeight = op->dst.op.ptr.layerHeight ? op->dst.op.ptr.layerHeight : v->Height;
    }
    CUresult result = prepare_copy3d(&item->volume, &item->plan);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_copy3d(&item->plan, stream, true);
    if (result != CUDA_SUCCESS)
        return result;
    if (capture && item->drain_source)
        return nvk_graph_unsupported(capture);

    /* A pageable or externally registered source is read by CPU staging.
     * Honor earlier stream work before that read. CUDA-owned pinned sources
     * use queued transfers, and HtoH already waits in submit_copy3d. */
    if (item->plan.kind == DRIVER_COPY3D_HOST_TO_DEVICE) {
        unsigned int type = 0;
        CUdeviceptr alias = 0;
        CUpointer_attribute keys[] = {CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
                                      CU_POINTER_ATTRIBUTE_DEVICE_POINTER};
        void *out[] = {&type, &alias};
        result = cuPointerGetAttributes(2, keys, out, (CUdeviceptr)item->plan.source);
        if (result != CUDA_SUCCESS)
            return result;
        if (op->srcAccessOrder == CU_MEMCPY_SRC_ACCESS_ORDER_STREAM && !alias)
            *wait_before = true;
        /* A pageable upload takes a CPU snapshot before returning. Its
         * private staging storage can remain queued after the call. */
        if (!type)
            item->drain_source = false;
    } else if (item->plan.kind == DRIVER_COPY3D_HOST_TO_HOST) {
        item->drain_source = false;
    }
    return CUDA_SUCCESS;
}

static CUresult batch_copy(size_t count, const CUDA_MEMCPY3D_BATCH_OP *volumes,
                           const CUdeviceptr *dsts, const CUdeviceptr *srcs,
                           const size_t *sizes, const CUmemcpyAttributes *attrs,
                           const size_t *indices, size_t num_attrs, size_t *failed,
                           CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    if (failed)
        *failed = SIZE_MAX;
    if (!stream || stream == CU_STREAM_LEGACY || !count || count > SIZE_MAX / sizeof(BatchCopy))
        return CUDA_ERROR_INVALID_VALUE;
    if (!volumes) {
        if (!dsts || !srcs || !sizes || !attrs || !indices || !num_attrs ||
            num_attrs > count || indices[0] != 0)
            return CUDA_ERROR_INVALID_VALUE;
        for (size_t i = 1; i < num_attrs; ++i)
            if (indices[i] <= indices[i - 1] || indices[i] >= count)
                return CUDA_ERROR_INVALID_VALUE;
    }
    CUresult result = nvkCuMemcpy3DPreflight(stream, 0, NULL, 0, NULL, 0, 1);
    if (result != CUDA_SUCCESS)
        return result;
    CUcontext context;
    result = cuCtxGetCurrent(&context);
    if (result != CUDA_SUCCESS)
        return result;
    CudaCaptureStream *capture = NULL;
    result = nvk_graph_capture_target(context, stream, &capture);
    if (result != CUDA_SUCCESS)
        return result;

    BatchCopy local[8];
    BatchCopy *items = count <= 8 ? local : calloc(count, sizeof(*items));
    if (!items)
        return CUDA_ERROR_OUT_OF_MEMORY;
    size_t group = 0;
    bool wait_before = false;
    for (size_t i = 0; i < count; ++i) {
        CUDA_MEMCPY3D_BATCH_OP op = {0};
        if (volumes) {
            read_element(&op, volumes, i, sizeof(op));
        } else {
            if (group + 1 < num_attrs && i == indices[group + 1])
                ++group;
            CUmemcpyAttributes attr;
            read_element(&attr, attrs, group, sizeof(attr));
            op.src.type = op.dst.type = CU_MEMCPY_OPERAND_TYPE_POINTER;
            read_element(&op.src.op.ptr.ptr, srcs, i, sizeof(CUdeviceptr));
            read_element(&op.dst.op.ptr.ptr, dsts, i, sizeof(CUdeviceptr));
            op.extent = (CUextent3D){sizes[i], 1, 1};
            op.srcAccessOrder = attr.srcAccessOrder;
            op.flags = attr.flags;
        }
        result = prepare_batch_item(&items[i], &op, stream, capture, &wait_before);
        if (result != CUDA_SUCCESS) {
            if (failed)
                *failed = i;
            goto done;
        }
    }

    /* No destination is touched until the entire batch has passed validation.
     * CUDA does not promise inter-copy ordering within a batch. */
    if (wait_before) {
        result = cuStreamSynchronize(stream);
        if (result != CUDA_SUCCESS)
            goto done;
    }
    bool drain = false;
    for (size_t i = 0; i < count; ++i) {
        drain |= items[i].drain_source;
        result = submit_copy3d(&items[i].volume, &items[i].plan, stream, true);
        if (result != CUDA_SUCCESS) {
            if (failed)
                *failed = i;
            break;
        }
    }
    if (drain) {
        CUresult wait = cuStreamSynchronize(stream);
        if (result == CUDA_SUCCESS)
            result = wait;
    }
done:
    if (items != local)
        free(items);
    return result;
}

CUresult cuMemcpyBatchAsync(CUdeviceptr *dsts, CUdeviceptr *srcs, size_t *sizes, size_t count,
                            CUmemcpyAttributes *attrs, size_t *indices, size_t num_attrs,
                            size_t *failed, CUstream stream)
{
    return batch_copy(count, NULL, dsts, srcs, sizes, attrs, indices, num_attrs, failed, stream);
}

CUresult cuMemcpyBatchAsync_ptsz(CUdeviceptr *dsts, CUdeviceptr *srcs, size_t *sizes, size_t count,
                                 CUmemcpyAttributes *attrs, size_t *indices, size_t num_attrs,
                                 size_t *failed, CUstream stream)
{
    return cuMemcpyBatchAsync(dsts, srcs, sizes, count, attrs, indices, num_attrs,
                              failed, stream ? stream : CU_STREAM_PER_THREAD);
}

CUresult cuMemcpy3DBatchAsync(size_t count, CUDA_MEMCPY3D_BATCH_OP *ops,
                              size_t *failed, unsigned long long flags, CUstream stream)
{
    if (flags || !ops) {
        if (failed)
            *failed = SIZE_MAX;
        return CUDA_ERROR_INVALID_VALUE;
    }
    return batch_copy(count, ops, NULL, NULL, NULL, NULL, NULL, 0, failed, stream);
}

CUresult cuMemcpy3DBatchAsync_ptsz(size_t count, CUDA_MEMCPY3D_BATCH_OP *ops,
                                   size_t *failed, unsigned long long flags, CUstream stream)
{
    return cuMemcpy3DBatchAsync(count, ops, failed, flags, stream ? stream : CU_STREAM_PER_THREAD);
}

static CUresult copy3d(const CUDA_MEMCPY3D *copy, CUstream stream, bool asynchronous)
{
    NVK_CUDA_DRIVER_GUARD();
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (!copy->WidthInBytes || !copy->Height || !copy->Depth)
        return CUDA_SUCCESS;

    CUDA_MEMCPY3D volume = *copy;
    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy3d(&volume, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    return execute_copy3d(&volume, &plan, stream, asynchronous);
}

CUresult cuMemcpyDtoA_v2(CUarray dst, size_t dstOffset, CUdeviceptr src, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_DEVICE, .srcDevice = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpyDtoA_v2_ptds(CUarray dst, size_t dstOffset, CUdeviceptr src, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_DEVICE, .srcDevice = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyAtoD_v2(CUdeviceptr dst, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpyAtoD_v2_ptds(CUdeviceptr dst, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_DEVICE, .dstDevice = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyHtoA_v2(CUarray dst, size_t dstOffset, const void *src, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_HOST, .srcHost = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpyHtoA_v2_ptds(CUarray dst, size_t dstOffset, const void *src, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_HOST, .srcHost = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyAtoH_v2(void *dst, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_HOST, .dstHost = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpyAtoH_v2_ptds(void *dst, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_HOST, .dstHost = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyAtoA_v2(CUarray dst, size_t dstOffset, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpyAtoA_v2_ptds(CUarray dst, size_t dstOffset, CUarray src, size_t srcOffset, size_t bytes)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyHtoAAsync_v2(CUarray dst, size_t dstOffset, const void *src, size_t bytes, CUstream stream)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_HOST, .srcHost = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpyHtoAAsync_v2_ptsz(CUarray dst, size_t dstOffset, const void *src, size_t bytes, CUstream stream)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_HOST, .srcHost = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_ARRAY, .dstArray = dst, .dstXInBytes = dstOffset,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, stream ? stream : CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpyAtoHAsync_v2(void *dst, CUarray src, size_t srcOffset, size_t bytes, CUstream stream)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_HOST, .dstHost = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpyAtoHAsync_v2_ptsz(void *dst, CUarray src, size_t srcOffset, size_t bytes, CUstream stream)
{
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_ARRAY, .srcArray = src, .srcXInBytes = srcOffset,
        .dstMemoryType = CU_MEMORYTYPE_HOST, .dstHost = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, stream ? stream : CU_STREAM_PER_THREAD, true);
}

static CUresult copy_linear(CUdeviceptr dst, CUdeviceptr src, size_t bytes,
                            CUstream stream, bool asynchronous)
{
    if (!bytes) {
        NVK_CUDA_DRIVER_GUARD();
        return nvkCuMemcpy3DPreflight(stream, 0, NULL, 0, NULL, 0, asynchronous);
    }
    const CUDA_MEMCPY3D copy = {
        .srcMemoryType = CU_MEMORYTYPE_UNIFIED, .srcDevice = src, .srcPitch = bytes,
        .dstMemoryType = CU_MEMORYTYPE_UNIFIED, .dstDevice = dst, .dstPitch = bytes,
        .WidthInBytes = bytes, .Height = 1, .Depth = 1
    };
    return copy3d(&copy, stream, asynchronous);
}

CUresult cuMemcpy(CUdeviceptr dst, CUdeviceptr src, size_t bytes)
{
    return copy_linear(dst, src, bytes, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy_ptds(CUdeviceptr dst, CUdeviceptr src, size_t bytes)
{
    return copy_linear(dst, src, bytes, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpyAsync(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream)
{
    return copy_linear(dst, src, bytes, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpyAsync_ptsz(CUdeviceptr dst, CUdeviceptr src, size_t bytes, CUstream stream)
{
    return copy_linear(dst, src, bytes, stream ? stream : CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpy3DAsync_v2(const CUDA_MEMCPY3D *copy, CUstream stream)
{
    return copy3d(copy, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpy3D_v2(const CUDA_MEMCPY3D *copy)
{
    return copy3d(copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy3DAsync_v2_ptsz(const CUDA_MEMCPY3D *copy, CUstream stream)
{
    return copy3d(copy, stream ? stream : CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpy3D_v2_ptds(const CUDA_MEMCPY3D *copy)
{
    return copy3d(copy, CU_STREAM_PER_THREAD, false);
}

static CUresult prepare_copy2d(const CUDA_MEMCPY2D *copy,
                               CUDA_MEMCPY3D *volume,
                               DriverCopy3DPlan *plan)
{
    if (!copy || !volume || !plan)
        return CUDA_ERROR_INVALID_VALUE;
    *volume = (CUDA_MEMCPY3D){
        .srcXInBytes = copy->srcXInBytes,
        .srcY = copy->srcY,
        .srcZ = 0,
        .srcLOD = 0,
        .srcMemoryType = copy->srcMemoryType,
        .srcHost = copy->srcHost,
        .srcDevice = copy->srcDevice,
        .srcArray = copy->srcArray,
        .reserved0 = NULL,
        .srcPitch = copy->srcPitch,
        /* CUDA_MEMCPY2D has no allocation-height member. Depth and Z are
         * fixed to one and zero, so the 3D validator's documented zero
         * srcHeight/dstHeight form preserves the 2D address calculation. */
        .srcHeight = 0,
        .dstXInBytes = copy->dstXInBytes,
        .dstY = copy->dstY,
        .dstZ = 0,
        .dstLOD = 0,
        .dstMemoryType = copy->dstMemoryType,
        .dstHost = copy->dstHost,
        .dstDevice = copy->dstDevice,
        .dstArray = copy->dstArray,
        .reserved1 = NULL,
        .dstPitch = copy->dstPitch,
        .dstHeight = 0,
        .WidthInBytes = copy->WidthInBytes,
        .Height = copy->Height,
        .Depth = 1
    };
    return prepare_copy3d(volume, plan);
}

static CUresult validate_2d_pitch_limit(const CUDA_MEMCPY2D *copy)
{
    CUdevice device = 0;
    CUresult result = cuCtxGetDevice(&device);
    if (result != CUDA_SUCCESS)
        return result;
    int max_pitch = 0;
    result = cuDeviceGetAttribute(&max_pitch,
                                  CU_DEVICE_ATTRIBUTE_MAX_PITCH,
                                  device);
    if (result != CUDA_SUCCESS)
        return result;
    if (max_pitch <= 0 ||
        (copy->srcMemoryType != CU_MEMORYTYPE_ARRAY && copy->srcPitch > (size_t)max_pitch) ||
        (copy->dstMemoryType != CU_MEMORYTYPE_ARRAY && copy->dstPitch > (size_t)max_pitch))
        return CUDA_ERROR_INVALID_VALUE;
    return CUDA_SUCCESS;
}

static CUresult copy2d(const CUDA_MEMCPY2D *copy,
                       CUstream stream,
                       bool asynchronous)
{
    if (!copy)
        return CUDA_ERROR_INVALID_VALUE;
    if (copy->WidthInBytes == 0 || copy->Height == 0)
        return CUDA_SUCCESS;

    CUDA_MEMCPY3D volume = {0};
    DriverCopy3DPlan plan = {0};
    CUresult result = prepare_copy2d(copy, &volume, &plan);
    if (result != CUDA_SUCCESS)
        return result;
    result = validate_2d_pitch_limit(copy);
    if (result != CUDA_SUCCESS)
        return result;
    /* The backend copies linear byte rows and imposes no NVIDIA-native pitch
     * alignment requirement. The distinct Unaligned ABI therefore uses the
     * same validated executor while retaining its own exported entry point. */
    return execute_copy3d(&volume, &plan, stream, asynchronous);
}

CUresult cuMemcpy2D_v2(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy2DUnaligned_v2(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_LEGACY, false);
}

CUresult cuMemcpy2DAsync_v2(const CUDA_MEMCPY2D *copy, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, stream ? stream : CU_STREAM_LEGACY, true);
}

CUresult cuMemcpy2DAsync_v2_ptsz(const CUDA_MEMCPY2D *copy, CUstream stream)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, stream ? stream : CU_STREAM_PER_THREAD, true);
}

CUresult cuMemcpy2D_v2_ptds(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_PER_THREAD, false);
}

CUresult cuMemcpy2DUnaligned_v2_ptds(const CUDA_MEMCPY2D *copy)
{
    NVK_CUDA_DRIVER_GUARD();
    return copy2d(copy, CU_STREAM_PER_THREAD, false);
}
