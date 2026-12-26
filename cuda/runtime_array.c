#include "runtime_internal.h"

_Static_assert(sizeof(struct cudaChannelFormatDesc) == 20, "CUDA channel descriptor ABI");
_Static_assert(sizeof(CUDA_ARRAY_DESCRIPTOR) == 24, "CUDA array descriptor ABI");
_Static_assert(sizeof(CUDA_ARRAY3D_DESCRIPTOR) == 40, "CUDA array 3D descriptor ABI");
_Static_assert(sizeof(struct cudaArrayMemoryRequirements) == 32, "Runtime memory requirements ABI");
_Static_assert(sizeof(CUDA_ARRAY_MEMORY_REQUIREMENTS) == 32, "Driver memory requirements ABI");
_Static_assert(sizeof(struct cudaArraySparseProperties) == 48, "Runtime sparse properties ABI");
_Static_assert(sizeof(CUDA_ARRAY_SPARSE_PROPERTIES) == 48, "Driver sparse properties ABI");

typedef struct {
    enum cudaChannelFormatKind kind;
    int bits;
    CUarray_format format;
} ChannelFormat;

static const ChannelFormat formats[] = {
    {cudaChannelFormatKindUnsigned, 8, CU_AD_FORMAT_UNSIGNED_INT8},
    {cudaChannelFormatKindUnsigned, 16, CU_AD_FORMAT_UNSIGNED_INT16},
    {cudaChannelFormatKindUnsigned, 32, CU_AD_FORMAT_UNSIGNED_INT32},
    {cudaChannelFormatKindSigned, 8, CU_AD_FORMAT_SIGNED_INT8},
    {cudaChannelFormatKindSigned, 16, CU_AD_FORMAT_SIGNED_INT16},
    {cudaChannelFormatKindSigned, 32, CU_AD_FORMAT_SIGNED_INT32},
    {cudaChannelFormatKindFloat, 16, CU_AD_FORMAT_HALF},
    {cudaChannelFormatKindFloat, 32, CU_AD_FORMAT_FLOAT}
};

struct cudaChannelFormatDesc CUDARTAPI cudaCreateChannelDesc(
    int x, int y, int z, int w, enum cudaChannelFormatKind kind)
{
    return (struct cudaChannelFormatDesc){x, y, z, w, kind};
}

static cudaError_t allocate_array(cudaArray_t *out, cudaMipmappedArray_t *mipmap,
                                  const struct cudaChannelFormatDesc *desc,
                                  struct cudaExtent extent, unsigned int flags, unsigned int levels)
{
    if ((!out && !mipmap) || !desc)
        return cudaErrorInvalidValue;
    const int bits = desc->x;
    const unsigned int channels = desc->w ? 4 : desc->y ? 2 : 1;
    if (!bits || (channels >= 2 && desc->y != bits) ||
        desc->z != (channels == 4 ? bits : 0) || (channels == 4 && desc->w != bits))
        return cudaErrorInvalidChannelDescriptor;

    CUDA_ARRAY3D_DESCRIPTOR volume = {
        .Width = extent.width, .Height = extent.height, .Depth = extent.depth,
        .NumChannels = channels, .Flags = flags
    };
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i)
        if (formats[i].kind == desc->f && formats[i].bits == bits)
            volume.Format = formats[i].format;
    if (!volume.Format)
        return cudaErrorInvalidChannelDescriptor;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    if (mipmap) {
        CUmipmappedArray parent;
        CUresult result = cuMipmappedArrayCreate(&parent, &volume, levels);
        if (result == CUDA_SUCCESS)
            *mipmap = (cudaMipmappedArray_t)parent;
        return nvkCudaRuntimeFromDriver(result);
    }
    CUarray array = NULL;
    CUresult result = cuArray3DCreate_v2(&array, &volume);
    if (result == CUDA_SUCCESS)
        *out = (cudaArray_t)array;
    return nvkCudaRuntimeFromDriver(result);
}

cudaError_t CUDARTAPI cudaMallocArray(cudaArray_t *out, const struct cudaChannelFormatDesc *desc,
                                      size_t width, size_t height, unsigned int flags)
{
    return nvkCudaRuntimeSetLastError(allocate_array(
        out, NULL, desc, (struct cudaExtent){width, height, 0}, flags, 1));
}

cudaError_t CUDARTAPI cudaMalloc3DArray(cudaArray_t *out, const struct cudaChannelFormatDesc *desc,
                                        struct cudaExtent extent, unsigned int flags)
{
    return nvkCudaRuntimeSetLastError(allocate_array(out, NULL, desc, extent, flags, 1));
}

cudaError_t CUDARTAPI cudaMallocMipmappedArray(cudaMipmappedArray_t *out,
    const struct cudaChannelFormatDesc *desc, struct cudaExtent extent,
    unsigned int levels, unsigned int flags)
{
    return nvkCudaRuntimeSetLastError(allocate_array(NULL, out, desc, extent, flags, levels));
}

cudaError_t CUDARTAPI cudaGetMipmappedArrayLevel(cudaArray_t *out,
    cudaMipmappedArray_const_t parent, unsigned int level)
{
    if (!out)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUarray array;
    CUresult result = cuMipmappedArrayGetLevel(&array, (CUmipmappedArray)parent, level);
    if (result == CUDA_SUCCESS)
        *out = (cudaArray_t)array;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(result));
}

cudaError_t CUDARTAPI cudaFreeMipmappedArray(cudaMipmappedArray_t parent)
{
    if (!parent)
        return cudaSuccess;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(
        cuMipmappedArrayDestroy((CUmipmappedArray)parent)));
}

static cudaError_t sparse_properties(struct cudaArraySparseProperties *out,
                                     const void *resource, bool parent)
{
    if (!out)
        return cudaErrorInvalidValue;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUDA_ARRAY_SPARSE_PROPERTIES info;
    CUresult result = parent
        ? cuMipmappedArrayGetSparseProperties(&info, (CUmipmappedArray)resource)
        : cuArrayGetSparseProperties(&info, (CUarray)resource);
    if (result == CUDA_SUCCESS) {
        *out = (struct cudaArraySparseProperties){
            .tileExtent = {info.tileExtent.width, info.tileExtent.height, info.tileExtent.depth},
            .miptailFirstLevel = info.miptailFirstLevel, .miptailSize = info.miptailSize,
            .flags = info.flags
        };
    }
    return nvkCudaRuntimeFromDriver(result);
}

cudaError_t CUDARTAPI cudaArrayGetSparseProperties(
    struct cudaArraySparseProperties *out, cudaArray_t array)
{
    return nvkCudaRuntimeSetLastError(sparse_properties(out, array, false));
}

cudaError_t CUDARTAPI cudaMipmappedArrayGetSparseProperties(
    struct cudaArraySparseProperties *out, cudaMipmappedArray_t parent)
{
    return nvkCudaRuntimeSetLastError(sparse_properties(out, parent, true));
}

static cudaError_t requirements(struct cudaArrayMemoryRequirements *out, const void *resource,
                                bool parent, int device)
{
    if (!out)
        return cudaErrorInvalidValue;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUDA_ARRAY_MEMORY_REQUIREMENTS info;
    CUresult result = parent
        ? cuMipmappedArrayGetMemoryRequirements(&info, (CUmipmappedArray)resource, device)
        : cuArrayGetMemoryRequirements(&info, (CUarray)resource, device);
    if (result == CUDA_SUCCESS)
        *out = (struct cudaArrayMemoryRequirements){.size = info.size, .alignment = info.alignment};
    return nvkCudaRuntimeFromDriver(result);
}

cudaError_t CUDARTAPI cudaArrayGetMemoryRequirements(
    struct cudaArrayMemoryRequirements *out, cudaArray_t array, int device)
{
    return nvkCudaRuntimeSetLastError(requirements(out, array, false, device));
}

cudaError_t CUDARTAPI cudaMipmappedArrayGetMemoryRequirements(
    struct cudaArrayMemoryRequirements *out, cudaMipmappedArray_t parent, int device)
{
    return nvkCudaRuntimeSetLastError(requirements(out, parent, true, device));
}

static cudaError_t array_info(cudaArray_const_t array, struct cudaChannelFormatDesc *desc,
                              struct cudaExtent *extent, unsigned int *flags, size_t *element)
{
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    CUDA_ARRAY3D_DESCRIPTOR d;
    CUresult result = cuArray3DGetDescriptor_v2(&d, (CUarray)array);
    if (result != CUDA_SUCCESS)
        return nvkCudaRuntimeFromDriver(result);
    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i) {
        if (formats[i].format != d.Format)
            continue;
        int bits = formats[i].bits;
        if (desc)
            *desc = cudaCreateChannelDesc(bits, d.NumChannels >= 2 ? bits : 0,
                d.NumChannels == 4 ? bits : 0, d.NumChannels == 4 ? bits : 0, formats[i].kind);
        if (extent)
            *extent = (struct cudaExtent){d.Width, d.Height, d.Depth};
        if (flags)
            *flags = d.Flags;
        if (element)
            *element = d.NumChannels * (size_t)bits / 8;
        return cudaSuccess;
    }
    return cudaErrorInvalidChannelDescriptor;
}

cudaError_t nvkRuntimeArrayElement(cudaArray_const_t array, size_t *element)
{
    return array_info(array, NULL, NULL, NULL, element);
}

cudaError_t CUDARTAPI cudaGetChannelDesc(struct cudaChannelFormatDesc *desc, cudaArray_const_t array)
{
    if (!desc)
        return nvkCudaRuntimeSetLastError(cudaErrorInvalidValue);
    return nvkCudaRuntimeSetLastError(array_info(array, desc, NULL, NULL, NULL));
}

cudaError_t CUDARTAPI cudaArrayGetInfo(struct cudaChannelFormatDesc *desc, struct cudaExtent *extent,
                                       unsigned int *flags, cudaArray_t array)
{
    return nvkCudaRuntimeSetLastError(array_info(array, desc, extent, flags, NULL));
}

cudaError_t CUDARTAPI cudaFreeArray(cudaArray_t array)
{
    if (!array)
        return cudaSuccess;
    cudaError_t error = cuda_runtime_ensure_context();
    if (error != cudaSuccess)
        return error;
    return nvkCudaRuntimeSetLastError(nvkCudaRuntimeFromDriver(cuArrayDestroy((CUarray)array)));
}
