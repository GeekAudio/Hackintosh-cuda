#ifndef NVK_CUBLASLT_GEMM_FP8_ABI_H
#define NVK_CUBLASLT_GEMM_FP8_ABI_H

#include "matrix_layout_abi.h"
#include <stddef.h>

typedef struct {
    nvk_cublaslt_matrix_layout a, b, c, d;
    uint64_t scale_a, scale_b;
    uint32_t m, n, k, batch_count;
    float alpha, beta;
} nvk_cublaslt_gemm_fp8_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40,
              "cuBLASLt matrix layout ABI size");
static_assert(sizeof(nvk_cublaslt_gemm_fp8_params) == 200,
              "cuBLASLt FP8 GEMM ABI size");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, scale_a) == 160,
              "cuBLASLt FP8 scale offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, m) == 176,
              "cuBLASLt FP8 shape offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, alpha) == 192,
              "cuBLASLt FP8 scalar offset");
#else
_Static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40,
               "cuBLASLt matrix layout ABI size");
_Static_assert(sizeof(nvk_cublaslt_gemm_fp8_params) == 200,
               "cuBLASLt FP8 GEMM ABI size");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, scale_a) == 160,
               "cuBLASLt FP8 scale offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, m) == 176,
               "cuBLASLt FP8 shape offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, alpha) == 192,
               "cuBLASLt FP8 scalar offset");
#endif

#endif
