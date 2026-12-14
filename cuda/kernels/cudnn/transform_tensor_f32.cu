#include "transform_tensor_abi.h"
#include "transform_tensor_rank5_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

#include <stdint.h>

extern "C" __global__ void nvk_cudnn_transform_tensor_v1(
    const nvk_cudnn_transform_tensor_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    uint32_t remaining = linear;
    uint64_t x_offset = 0;
    uint64_t y_offset = 0;
    for (int axis = 3; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % p.dimensions[axis];
        remaining /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        y_offset += (uint64_t)coordinate * p.y_strides[axis];
    }

    const float source = nvk_gemm_load(p.x, x_offset, p.storage_type);
    float value = p.alpha * source;
    if (p.beta != 0.0f)
        value = __builtin_fmaf(
            p.beta, nvk_gemm_load(p.y, y_offset, p.storage_type), value);
    nvk_gemm_store(p.y, y_offset, p.storage_type, value);
}

extern "C" __global__ void nvk_cudnn_transform_tensor_v2(
    const nvk_cudnn_transform_tensor_rank5_params p)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= p.count)
        return;

    uint32_t remaining = linear;
    uint64_t x_offset = 0;
    uint64_t y_offset = 0;
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % p.dimensions[axis];
        remaining /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        y_offset += (uint64_t)coordinate * p.y_strides[axis];
    }

    const float source = nvk_gemm_load(p.x, x_offset, p.storage_type);
    float value = p.alpha * source;
    if (p.beta != 0.0f)
        value = __builtin_fmaf(
            p.beta, nvk_gemm_load(p.y, y_offset, p.storage_type), value);
    nvk_gemm_store(p.y, y_offset, p.storage_type, value);
}

extern "C" __global__ void nvk_cudnn_transform_tensor_nd_v1(
    const nvk_cudnn_transform_tensor_nd_params params)
{
    const uint32_t linear = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                            (uint32_t)threadIdx.x;
    if (linear >= params.count)
        return;

    uint32_t remaining = linear;
    uint64_t source = 0;
    uint64_t destination = 0;
    for (int axis = (int)params.rank - 1; axis >= 0; --axis) {
        const uint32_t coordinate = remaining % params.dimensions[axis];
        remaining /= params.dimensions[axis];
        source += (uint64_t)coordinate * params.x_strides[axis];
        destination += (uint64_t)coordinate * params.y_strides[axis];
    }
    if (!params.x) {
        if (params.storage_type == NVK_GEMM_TYPE_F32)
            ((uint32_t *)(uintptr_t)params.y)[destination] = params.fill_bits;
        else
            ((uint16_t *)(uintptr_t)params.y)[destination] = (uint16_t)params.fill_bits;
        return;
    }

    float value = params.alpha * nvk_gemm_load(params.x, source, params.storage_type);
    if (params.beta != 0.0f)
        value = __builtin_fmaf(params.beta,
            nvk_gemm_load(params.y, destination, params.storage_type), value);
    nvk_gemm_store(params.y, destination, params.storage_type, value);
}
