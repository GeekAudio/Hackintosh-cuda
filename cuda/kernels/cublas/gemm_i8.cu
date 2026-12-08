#include "gemm_i8_abi.h"
#include "gemm_i8_device.h"

static __device__ inline uint64_t
matrix_address(uint64_t base, uint64_t batch, bool indirect)
{
    return indirect ? ((const uint64_t *)(uintptr_t)base)[batch] : base;
}

extern "C" __global__ void
nvk_cublas_gemm_i8(nvk_cublas_gemm_i8_params p)
{
    const uint32_t alpha = read_scale(p.device_alpha, p.alpha);
    const uint32_t beta = read_scale(p.device_beta, p.beta);
    const bool indirect = p.batch_count != 0;
    const uint64_t matrix_size = (uint64_t)p.m * p.n;
    const uint64_t count = matrix_size * (indirect ? p.batch_count : 1);
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < count; index += step) {
        const uint64_t batch = indirect ? index / matrix_size : 0;
        const uint64_t element = index - batch * matrix_size;
        const uint64_t row = element % p.m;
        const uint64_t column = element / p.m;
        uint32_t sum = 0;
        if (alpha != 0 && p.k != 0) {
            const int8_t *a = (const int8_t *)(uintptr_t)matrix_address(p.a, batch, indirect);
            const int8_t *b = (const int8_t *)(uintptr_t)matrix_address(p.b, batch, indirect);
            sum = dot_i8(a + row * p.a_row, b + column * p.b_column,
                         p.a_inner, p.b_inner, p.k);
        }

        uint32_t *c = (uint32_t *)(uintptr_t)matrix_address(p.c, batch, indirect);
        const uint64_t c_index = row + column * p.ldc;
        /* Keep every intermediate in integer arithmetic, including scale
         * products whose low 32 bits are stored in the signed output. */
        const uint32_t old_c = beta != 0 ? c[c_index] : 0;
        c[c_index] = alpha * sum + beta * old_c;
    }
}

extern "C" __global__ void
nvk_cublaslt_gemm_i8(nvk_cublaslt_gemm_i8_params p)
{
    const uint64_t matrix_size = (uint64_t)p.m * p.n;
    const uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= matrix_size * p.batch_count)
        return;

    const uint64_t batch = index / matrix_size;
    const uint64_t element = index - batch * matrix_size;
    const uint64_t row = element % p.m;
    const uint64_t col = element / p.m;
    const uint64_t alpha_address = p.alpha_vector
        ? p.device_alpha + (row + batch * p.alpha_batch_stride) * sizeof(uint32_t)
        : p.device_alpha;
    const uint32_t alpha = read_scale(alpha_address, p.alpha);
    const uint32_t beta = read_scale(p.device_beta, p.beta);

    uint32_t sum = 0;
    if (alpha != 0 && p.k != 0) {
        const int8_t *a = (const int8_t *)(uintptr_t)p.a;
        const int8_t *b = (const int8_t *)(uintptr_t)p.b;
        sum = dot_i8(a + batch * p.a_batch + row * p.a_row,
                     b + batch * p.b_batch + col * p.b_column,
                     p.a_inner, p.b_inner, p.k);
    }

    const uint32_t *c = (const uint32_t *)(uintptr_t)p.c;
    uint32_t *d = (uint32_t *)(uintptr_t)p.d;
    const uint32_t old_c = beta != 0
        ? c[batch * p.c_batch + row * p.c_row + col * p.c_column] : 0;
    d[batch * p.d_batch + row * p.d_row + col * p.d_column] =
        alpha * sum + beta * old_c;
}
