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

/*
 * Bias is a packed vector of base.m elements, broadcast across D columns.
 * bias_batch_stride is measured in elements; zero shares one vector across
 * batches. Bias uses a new entry point so a legacy 200-byte FP8 cubin cannot
 * interpret an extended launch argument as the old ABI.
 */
typedef struct {
    nvk_cublaslt_gemm_fp8_params base;
    uint64_t bias;
    uint64_t bias_batch_stride;
    uint32_t bias_type;
    uint32_t reserved;
} nvk_cublaslt_gemm_fp8_bias_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40,
              "cuBLASLt matrix layout ABI size");
static_assert(sizeof(nvk_cublaslt_gemm_fp8_params) == 200,
              "cuBLASLt FP8 GEMM ABI size");
static_assert(sizeof(nvk_cublaslt_gemm_fp8_bias_params) == 224,
              "cuBLASLt FP8 GEMM bias ABI size");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, scale_a) == 160,
              "cuBLASLt FP8 scale offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, m) == 176,
              "cuBLASLt FP8 shape offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, alpha) == 192,
              "cuBLASLt FP8 scalar offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias) == 200,
              "cuBLASLt FP8 bias pointer offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias_batch_stride) == 208,
              "cuBLASLt FP8 bias batch stride offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias_type) == 216,
              "cuBLASLt FP8 bias type offset");
static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, reserved) == 220,
              "cuBLASLt FP8 bias reserved offset");
#else
_Static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40,
               "cuBLASLt matrix layout ABI size");
_Static_assert(sizeof(nvk_cublaslt_gemm_fp8_params) == 200,
               "cuBLASLt FP8 GEMM ABI size");
_Static_assert(sizeof(nvk_cublaslt_gemm_fp8_bias_params) == 224,
               "cuBLASLt FP8 GEMM bias ABI size");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, scale_a) == 160,
               "cuBLASLt FP8 scale offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, m) == 176,
               "cuBLASLt FP8 shape offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_params, alpha) == 192,
               "cuBLASLt FP8 scalar offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias) == 200,
               "cuBLASLt FP8 bias pointer offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias_batch_stride) == 208,
               "cuBLASLt FP8 bias batch stride offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, bias_type) == 216,
               "cuBLASLt FP8 bias type offset");
_Static_assert(offsetof(nvk_cublaslt_gemm_fp8_bias_params, reserved) == 220,
               "cuBLASLt FP8 bias reserved offset");
#endif

#endif
