#include "gemm_i8_layout_abi.h"
#include "matrix_layout_device.h"
#include "../cublas/gemm_i8_device.h"

__attribute__((device, always_inline)) static inline uint32_t
matrix_dot(const nvk_cublaslt_gemm_i8_layout_params &p, uint64_t row,
           uint64_t col, uint64_t batch)
{
    const int8_t *a = (const int8_t *)(uintptr_t)p.a.base;
    const int8_t *b = (const int8_t *)(uintptr_t)p.b.base;
    if (p.a.order <= NVK_LT_ORDER_ROW) {
        const uint64_t a_stride = (p.a.order == NVK_LT_ORDER_COL) != (p.a.transpose != 0)
            ? p.a.ld : 1;
        const uint64_t b_stride = (p.b.order == NVK_LT_ORDER_COL) != (p.b.transpose != 0)
            ? 1 : p.b.ld;
        return dot_i8(a + nvk_cublaslt_matrix_index(p.a, row, 0, batch),
                      b + nvk_cublaslt_matrix_index(p.b, 0, col, batch),
                      a_stride, b_stride, p.k);
    }

    uint32_t sum = 0;
    uint32_t inner = 0;
    // Consecutive groups of four K values reside together in both packed inputs.
    for (; p.k - inner >= 4; inner += 4) {
        const uint64_t ai = nvk_cublaslt_matrix_index(p.a, row, inner, batch);
        const uint64_t bi = nvk_cublaslt_matrix_index(p.b, inner, col, batch);
        const uint32_t a4 = pack_bytes(a + ai, 1);
        const uint32_t b4 = pack_bytes(b + bi, 1);
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(a4), "r"(b4), "r"(sum));
    }
    for (; inner < p.k; ++inner) {
        const uint64_t ai = nvk_cublaslt_matrix_index(p.a, row, inner, batch);
        const uint64_t bi = nvk_cublaslt_matrix_index(p.b, inner, col, batch);
        sum += (uint32_t)((int32_t)a[ai] * (int32_t)b[bi]);
    }
    return sum;
}

extern "C" __global__ void
nvk_cublaslt_gemm_i8_layout(nvk_cublaslt_gemm_i8_layout_params p)
{
    const uint64_t matrix_size = (uint64_t)p.m * p.n;
    const uint64_t count = matrix_size * p.batch_count;
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < count; index += step) {
        const uint64_t batch = index / matrix_size;
        const uint64_t element = index - batch * matrix_size;
        const uint64_t row = element % p.m;
        const uint64_t col = element / p.m;
        const uint64_t alpha_offset = p.alpha_vector ? row + batch * p.alpha_batch_stride : 0;
        const uint64_t beta_offset = p.beta_vector ? row : 0;
        const uint32_t alpha = read_scale(p.device_alpha + 4 * alpha_offset, p.alpha);
        const uint32_t beta = read_scale(p.device_beta + 4 * beta_offset, p.beta);
        const uint64_t dest = nvk_cublaslt_matrix_index(p.d, row, col, batch);
        const uint64_t old = nvk_cublaslt_matrix_index(p.c, row, col, batch);

        if (p.d.type == NVK_LT_TYPE_I32) {
            const uint32_t sum = alpha != 0 ? matrix_dot(p, row, col, batch) : 0;
            const uint32_t previous = beta != 0 ? ((const uint32_t *)(uintptr_t)p.c.base)[old] : 0;
            ((uint32_t *)(uintptr_t)p.d.base)[dest] = alpha * sum + beta * previous;
        } else {
            const float a = __builtin_bit_cast(float, alpha);
            const float b = __builtin_bit_cast(float, beta);
            const float sum = a != 0.0f ? (float)(int32_t)matrix_dot(p, row, col, batch) : 0.0f;
            const float previous = b != 0.0f ? ((const int8_t *)(uintptr_t)p.c.base)[old] : 0.0f;
            const float scaled = a * sum + b * previous;
            int32_t rounded;
            asm("cvt.rni.s32.f32 %0, %1;" : "=r"(rounded) : "f"(scaled));
            ((int8_t *)(uintptr_t)p.d.base)[dest] =
                (int8_t)(rounded < -128 ? -128 : rounded > 127 ? 127 : rounded);
        }
        if (count - index <= step)
            break;
    }
}
