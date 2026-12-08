#include "gemm_fp8_abi.h"
#include "matrix_layout_device.h"
#include "../cudnn/fp8_convert.cuh"

__attribute__((device, always_inline)) static inline float
load_fp8_scale(uint64_t address) {
    return address ? *(const float *)(uintptr_t)address : 1.0f;
}

__attribute__((device, always_inline)) static inline float
load_fp8_value(const nvk_cublaslt_matrix_layout &matrix, uint64_t index) {
    const uint8_t encoded = ((const uint8_t *)(uintptr_t)matrix.base)[index];
    const uint32_t format =
        matrix.type == NVK_GEMM_TYPE_FP8_E4M3 ? 0u : 1u;
    return nvk_cudnn_fp8_to_f32(encoded, format);
}

__attribute__((device, always_inline)) static inline float
load_typed_value(uint64_t base, uint32_t type, uint64_t index) {
    if (type == NVK_GEMM_TYPE_F32)
        return ((const float *)(uintptr_t)base)[index];

    const uint16_t bits = ((const uint16_t *)(uintptr_t)base)[index];
    float value;
    if (type == NVK_GEMM_TYPE_F16)
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    else
        asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__attribute__((device, always_inline)) static inline float
load_output_type(const nvk_cublaslt_matrix_layout &matrix, uint64_t index) {
    if (matrix.type == NVK_GEMM_TYPE_F32)
        return ((const float *)(uintptr_t)matrix.base)[index];

    const uint16_t bits = ((const uint16_t *)(uintptr_t)matrix.base)[index];
    float value;
    if (matrix.type == NVK_GEMM_TYPE_F16)
        asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    else
        asm("cvt.f32.bf16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__attribute__((device, always_inline)) static inline void
store_output_type(const nvk_cublaslt_matrix_layout &matrix,
                  uint64_t index, float value) {
    if (matrix.type == NVK_GEMM_TYPE_F32) {
        ((float *)(uintptr_t)matrix.base)[index] = value;
        return;
    }

    uint16_t bits;
    if (matrix.type == NVK_GEMM_TYPE_F16)
        asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    else
        asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    ((uint16_t *)(uintptr_t)matrix.base)[index] = bits;
}

__attribute__((device, always_inline)) static inline float
compute_fp8_gemm_value(const nvk_cublaslt_gemm_fp8_params &p,
                       uint64_t row, uint64_t column, uint64_t batch) {
    const uint64_t a_base = nvk_cublaslt_matrix_index(p.a, row, 0, batch);
    const uint64_t b_base =
        nvk_cublaslt_matrix_index(p.b, 0, column, batch);
    const uint64_t a_inner =
        (p.a.order == NVK_LT_ORDER_COL) != (p.a.transpose != 0)
            ? p.a.ld : 1;
    const uint64_t b_inner =
        (p.b.order == NVK_LT_ORDER_COL) != (p.b.transpose != 0)
            ? 1 : p.b.ld;

    float dot = 0.0f;
    float input_scale = 1.0f;
    if (p.alpha != 0.0f) {
        const float scale_a = load_fp8_scale(p.scale_a);
        const float scale_b = load_fp8_scale(p.scale_b);
        for (uint32_t inner = 0; inner < p.k; ++inner) {
            const float a = load_fp8_value(p.a, a_base + inner * a_inner);
            const float b = load_fp8_value(p.b, b_base + inner * b_inner);
            asm("fma.rn.f32 %0, %1, %2, %0;"
                : "+f"(dot) : "f"(a), "f"(b));
        }
        input_scale = scale_a * scale_b;
    }

    float result = p.alpha == 0.0f ? 0.0f : p.alpha * (input_scale * dot);
    if (p.beta != 0.0f) {
        const uint64_t c_index =
            nvk_cublaslt_matrix_index(p.c, row, column, batch);
        result += p.beta * load_output_type(p.c, c_index);
    }
    return result;
}

extern "C" __global__ void
nvk_cublaslt_gemm_fp8(nvk_cublaslt_gemm_fp8_params p) {
    const uint64_t matrix_size = (uint64_t)p.m * p.n;
    const uint64_t elements = matrix_size * p.batch_count;
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t index = start; index < elements; index += stride) {
        const uint64_t batch = index / matrix_size;
        const uint64_t row_column = index - batch * matrix_size;
        const uint64_t row = row_column % p.m;
        const uint64_t column = row_column / p.m;
        const uint64_t a_base = nvk_cublaslt_matrix_index(p.a, row, 0, batch);
        const uint64_t b_base =
            nvk_cublaslt_matrix_index(p.b, 0, column, batch);
        const uint64_t a_inner =
            (p.a.order == NVK_LT_ORDER_COL) != (p.a.transpose != 0)
                ? p.a.ld : 1;
        const uint64_t b_inner =
            (p.b.order == NVK_LT_ORDER_COL) != (p.b.transpose != 0)
                ? 1 : p.b.ld;

        float dot = 0.0f;
        float input_scale = 1.0f;
        if (p.alpha != 0.0f) {
            const float scale_a = load_fp8_scale(p.scale_a);
            const float scale_b = load_fp8_scale(p.scale_b);
            for (uint32_t inner = 0; inner < p.k; ++inner) {
                const float a = load_fp8_value(p.a, a_base + inner * a_inner);
                const float b = load_fp8_value(p.b, b_base + inner * b_inner);
                asm("fma.rn.f32 %0, %1, %2, %0;"
                    : "+f"(dot) : "f"(a), "f"(b));
            }
            input_scale = scale_a * scale_b;
        }

        const uint64_t d_index =
            nvk_cublaslt_matrix_index(p.d, row, column, batch);
        const float scaled_dot = input_scale * dot;
        float result = p.alpha == 0.0f ? 0.0f : p.alpha * scaled_dot;
        if (p.beta != 0.0f) {
            const uint64_t c_index =
                nvk_cublaslt_matrix_index(p.c, row, column, batch);
            result += p.beta * load_output_type(p.c, c_index);
        }
        store_output_type(p.d, d_index, result);
    }
}

extern "C" __global__ void
nvk_cublaslt_gemm_fp8_bias(nvk_cublaslt_gemm_fp8_bias_params p) {
    const nvk_cublaslt_gemm_fp8_params &base = p.base;
    const uint64_t matrix_size = (uint64_t)base.m * base.n;
    const uint64_t elements = matrix_size * base.batch_count;
    const uint64_t start = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t index = start; index < elements; index += stride) {
        const uint64_t batch = index / matrix_size;
        const uint64_t row_column = index - batch * matrix_size;
        const uint64_t row = row_column % base.m;
        const uint64_t column = row_column / base.m;
        const uint64_t d_index =
            nvk_cublaslt_matrix_index(base.d, row, column, batch);
        float result = compute_fp8_gemm_value(base, row, column, batch);
        const uint64_t bias_index = batch * p.bias_batch_stride + row;
        result += load_typed_value(p.bias, p.bias_type, bias_index);
        store_output_type(base.d, d_index, result);
    }
}
