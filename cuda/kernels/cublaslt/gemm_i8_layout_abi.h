#ifndef NVK_CUBLASLT_GEMM_I8_LAYOUT_ABI_H
#define NVK_CUBLASLT_GEMM_I8_LAYOUT_ABI_H

#include "matrix_layout_abi.h"
#include <stddef.h>

typedef struct {
    nvk_cublaslt_matrix_layout a, b, c, d;
    uint64_t device_alpha, device_beta, alpha_batch_stride;
    uint32_t m, n, k, batch_count;
    uint32_t alpha, beta, alpha_vector, beta_vector;
} nvk_cublaslt_gemm_i8_layout_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_gemm_i8_layout_params) == 216, "layout GEMM ABI size");
static_assert(offsetof(nvk_cublaslt_gemm_i8_layout_params, m) == 184, "layout GEMM shape offset");
#else
_Static_assert(sizeof(nvk_cublaslt_gemm_i8_layout_params) == 216, "layout GEMM ABI size");
_Static_assert(offsetof(nvk_cublaslt_gemm_i8_layout_params, m) == 184, "layout GEMM shape offset");
#endif

#endif
