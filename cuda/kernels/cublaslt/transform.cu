#include "transform_abi.h"
#include "gemm_device_helpers.h"

#include "matrix_layout_device.h"

NVK_DEVICE_INLINE uint32_t
read_scale32(uint64_t address, uint64_t bits)
{
    if (!address)
        return (uint32_t)bits;
    uint32_t value;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(address));
    return value;
}

NVK_DEVICE_INLINE double
read_scale64(uint64_t address, uint64_t bits)
{
    if (!address)
        return __builtin_bit_cast(double, bits);
    double value;
    asm volatile("ld.global.f64 %0, [%1];" : "=d"(value) : "l"(address));
    return value;
}

NVK_DEVICE_INLINE double
load_value(const nvk_cublaslt_matrix_layout &p, uint64_t i)
{
    if (p.type == NVK_LT_TYPE_I8)
        return ((const int8_t *)(uintptr_t)p.base)[i];
    if (p.type == NVK_LT_TYPE_I32)
        return ((const int32_t *)(uintptr_t)p.base)[i];
    if (p.type == NVK_LT_TYPE_F64)
        return ((const double *)(uintptr_t)p.base)[i];
    return nvk_gemm_load(p.base, i, p.type);
}

NVK_DEVICE_INLINE int32_t
round_int32(double value)
{
    int32_t rounded;
    asm("cvt.rni.s32.f64 %0, %1;" : "=r"(rounded) : "d"(value));
    return rounded;
}

NVK_DEVICE_INLINE float
float_round_to_odd(double value)
{
    // Jam lost bits before narrowing again to avoid a double rounding.
    float rounded;
    asm("cvt.rz.f32.f64 %0, %1;" : "=f"(rounded) : "d"(value));
    uint32_t bits = __builtin_bit_cast(uint32_t, rounded);
    if ((double)rounded != value)
        bits |= 1u;
    return __builtin_bit_cast(float, bits);
}

NVK_DEVICE_INLINE void
store_value(const nvk_cublaslt_matrix_layout &p, uint64_t i, double value)
{
    if (p.type == NVK_LT_TYPE_I8) {
        const int32_t rounded = round_int32(value);
        ((int8_t *)(uintptr_t)p.base)[i] =
            (int8_t)(rounded < -128 ? -128 : rounded > 127 ? 127 : rounded);
    } else if (p.type == NVK_LT_TYPE_I32) {
        ((int32_t *)(uintptr_t)p.base)[i] = round_int32(value);
    } else if (p.type == NVK_LT_TYPE_F64) {
        ((double *)(uintptr_t)p.base)[i] = value;
    } else {
        nvk_gemm_store(p.base, i, p.type, p.type == NVK_GEMM_TYPE_F32
                                              ? (float)value : float_round_to_odd(value));
    }
}

extern "C" __global__ void
nvk_cublaslt_transform(nvk_cublaslt_transform_params p)
{
    const uint64_t matrix_size = (uint64_t)p.m * p.n;
    const uint64_t count = matrix_size * p.batch_count;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < count; index += step) {
        const uint64_t batch = index / matrix_size;
        const uint64_t within = index - batch * matrix_size;
        const uint64_t row = within % p.m;
        const uint64_t col = within / p.m;
        const uint64_t c_index = nvk_cublaslt_matrix_index(p.c, row, col, batch);
        double result;
        if (p.scale_type == NVK_LT_TYPE_F64) {
            const double alpha = read_scale64(p.device_alpha, p.alpha_bits);
            const double beta = read_scale64(p.device_beta, p.beta_bits);
            result = (alpha == 0 ? 0 : alpha * load_value(p.a, nvk_cublaslt_matrix_index(p.a, row, col, batch))) +
                     (beta == 0 ? 0 : beta * load_value(p.b, nvk_cublaslt_matrix_index(p.b, row, col, batch)));
        } else {
            const uint32_t alpha_bits = read_scale32(p.device_alpha, p.alpha_bits);
            const uint32_t beta_bits = read_scale32(p.device_beta, p.beta_bits);
            if (p.scale_type == NVK_LT_TYPE_I32) {
                const uint32_t a = alpha_bits == 0 ? 0 : (uint32_t)
                    round_int32(load_value(p.a, nvk_cublaslt_matrix_index(p.a, row, col, batch)));
                const uint32_t b = beta_bits == 0 ? 0 : (uint32_t)
                    round_int32(load_value(p.b, nvk_cublaslt_matrix_index(p.b, row, col, batch)));
                result = (int32_t)(alpha_bits * a + beta_bits * b);
            } else {
                const float alpha = __builtin_bit_cast(float, alpha_bits);
                const float beta = __builtin_bit_cast(float, beta_bits);
                const float a = alpha == 0 ? 0 :
                    alpha * (float)load_value(p.a, nvk_cublaslt_matrix_index(p.a, row, col, batch));
                const float b = beta == 0 ? 0 :
                    beta * (float)load_value(p.b, nvk_cublaslt_matrix_index(p.b, row, col, batch));
                result = a + b;
            }
        }
        store_value(p.c, c_index, result);
        if (count - index <= step)
            break;
    }
}
