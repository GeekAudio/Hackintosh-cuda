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

/* cuBLASLt uses separate C and D and element strides for both matrix orders. */
typedef struct {
    uint64_t a, b, c, d;
    uint64_t device_alpha, device_beta;
    uint64_t alpha_batch_stride;
    uint64_t a_row, a_inner, a_batch;
    uint64_t b_inner, b_column, b_batch;
    uint64_t c_row, c_column, c_batch;
    uint64_t d_row, d_column, d_batch;
    uint32_t m, n, k, batch_count;
    uint32_t alpha, beta;
    uint32_t alpha_vector;
} nvk_cublaslt_gemm_i8_params;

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
NVK_I8_ABI_ASSERT(sizeof(nvk_cublaslt_gemm_i8_params) == 184, "Lt integer GEMM ABI size");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublaslt_gemm_i8_params, a_row) == 56, "Lt integer GEMM stride offset");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublaslt_gemm_i8_params, m) == 152, "Lt integer GEMM shape offset");
NVK_I8_ABI_ASSERT(offsetof(nvk_cublaslt_gemm_i8_params, alpha_vector) == 176, "Lt integer GEMM vector mode offset");
#undef NVK_I8_ABI_ASSERT

#endif
