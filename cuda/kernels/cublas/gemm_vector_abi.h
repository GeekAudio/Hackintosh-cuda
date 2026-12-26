#ifndef NVK_CUBLAS_GEMM_VECTOR_ABI_H
#define NVK_CUBLAS_GEMM_VECTOR_ABI_H

#include <stdint.h>
#include "../cublaslt/gemm_type_codes.h"

#define NVK_GEMM_VECTOR_THREADS 128u
#define NVK_GEMM_PREFILL_ROWS 32u
#define NVK_GEMM_PREFILL_COLS 16u

typedef struct {
    uint64_t a, b, c;
    uint32_t m, n, k, reserved;
} nvk_cublas_gemm_prefill_params;

typedef struct {
    uint64_t matrix, vector, output;
    uint32_t rows, inner, matrix_stride, output_stride;
    uint32_t type, reserved;
    float alpha, beta;
} nvk_cublas_gemm_vector_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemm_vector_params) == 56, "vector GEMM launch ABI");
static_assert(sizeof(nvk_cublas_gemm_prefill_params) == 40, "prefill GEMM launch ABI");
#else
_Static_assert(sizeof(nvk_cublas_gemm_vector_params) == 56, "vector GEMM launch ABI");
_Static_assert(sizeof(nvk_cublas_gemm_prefill_params) == 40, "prefill GEMM launch ABI");
#endif

#endif
