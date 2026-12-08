#ifndef NVK_CUBLAS_GEMM_I8_ABI_H
#define NVK_CUBLAS_GEMM_I8_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t a, b, c;
    uint64_t device_alpha, device_beta;
    uint32_t m, n, k;
    uint32_t a_row, a_inner, b_inner, b_column, ldc;
    uint32_t alpha, beta;
    /* A nonzero count selects device pointer arrays for A, B and C. */
    uint32_t batch_count;
} nvk_cublas_gemm_i8_params;

#if defined(__cplusplus)
#define NVK_I8_ABI_ASSERT static_assert
#else
#define NVK_I8_ABI_ASSERT _Static_assert
#endif
NVK_I8_ABI_ASSERT(sizeof(nvk_cublas_gemm_i8_params) == 88, "integer GEMM ABI size");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublas_gemm_i8_params, device_alpha) == 24, "integer GEMM scalar address offset");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublas_gemm_i8_params, m) == 40, "integer GEMM shape offset");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublas_gemm_i8_params, alpha) == 72, "integer GEMM scalar offset");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublas_gemm_i8_params, batch_count) == 80, "integer GEMM batch offset");
#undef NVK_I8_ABI_ASSERT

#endif
