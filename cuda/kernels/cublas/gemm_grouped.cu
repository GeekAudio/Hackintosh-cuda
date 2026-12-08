#include "gemm_grouped_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

template <typename T>
NVK_DEVICE_INLINE T grouped_load(uint64_t address, uint64_t index, uint32_t type)
{
    if constexpr (sizeof(T) == sizeof(double))
        return ((const double *)(uintptr_t)address)[index];
    else
        return nvk_gemm_load(address, index, type);
}

template <typename T>
NVK_DEVICE_INLINE void grouped_store(uint64_t address, uint64_t index,
                                    uint32_t type, T value)
{
    if constexpr (sizeof(T) == sizeof(double))
        ((double *)(uintptr_t)address)[index] = value;
    else
        nvk_gemm_store(address, index, type, value);
}

template <typename T>
NVK_DEVICE_INLINE T grouped_fma(T a, T b, T accumulator)
{
    if constexpr (sizeof(T) == sizeof(double)) {
        double result;
        asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                     : "=d"(result) : "d"(a), "d"(b), "d"(accumulator));
        return result;
    } else {
        return nvk_gemm_fma(a, b, accumulator);
    }
}

template <typename T>
NVK_DEVICE_INLINE void grouped_gemm(const nvk_cublas_gemm_grouped_params &params)
{
    const uint64_t *const a_array = (const uint64_t *)(uintptr_t)params.a_array;
    const uint64_t *const b_array = (const uint64_t *)(uintptr_t)params.b_array;
    const uint64_t *const c_array = (const uint64_t *)(uintptr_t)params.c_array;
    const T alpha = (T)params.alpha;
    const T beta = (T)params.beta;
    const bool use_inputs = params.k != 0 && alpha != (T)0;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < params.output_elements;) {
        const uint64_t batch = index / params.matrix_elements;
        const uint64_t element = index % params.matrix_elements;
        const uint64_t row = element % params.m;
        const uint64_t column = element / params.m;
        T result = 0;

        if (use_inputs) {
            const uint64_t a = a_array[batch];
            const uint64_t b = b_array[batch];
            T sum = 0;
            for (uint64_t inner = 0; inner < params.k; ++inner) {
                const uint64_t a_index = params.transa
                    ? inner + row * params.lda : row + inner * params.lda;
                const uint64_t b_index = params.transb
                    ? column + inner * params.ldb : inner + column * params.ldb;
                const T value_a = grouped_load<T>(a, a_index, params.type);
                const T value_b = grouped_load<T>(b, b_index, params.type);
                sum = grouped_fma(value_a, value_b, sum);
            }
            result = alpha * sum;
        }

        const uint64_t c = c_array[batch];
        const uint64_t c_index = row + column * params.ldc;
        if (beta != (T)0) {
            const T old_c = grouped_load<T>(c, c_index, params.type);
            result = use_inputs ? grouped_fma(beta, old_c, result) : beta * old_c;
        }
        grouped_store(c, c_index, params.type, result);

        if (params.output_elements - index <= step)
            break;
        index += step;
    }
}

extern "C" __attribute__((global)) void
nvk_cublas_gemm_grouped(nvk_cublas_gemm_grouped_params params)
{
    if (params.type == NVK_CUBLAS_GROUPED_TYPE_F64)
        grouped_gemm<double>(params);
    else
        grouped_gemm<float>(params);
}
