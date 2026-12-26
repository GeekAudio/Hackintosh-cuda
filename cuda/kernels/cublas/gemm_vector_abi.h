#ifndef NVK_CUBLAS_GEMM_VECTOR_ABI_H
#define NVK_CUBLAS_GEMM_VECTOR_ABI_H

#include <stdint.h>
#include "../cublaslt/gemm_type_codes.h"

#define NVK_GEMM_VECTOR_THREADS 128u

typedef struct {
    uint64_t matrix, vector, output;
    uint32_t rows, inner, matrix_stride, output_stride;
    uint32_t type, reserved;
    float alpha, beta;
} nvk_cublas_gemm_vector_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemm_vector_params) == 56, "vector GEMM launch ABI");
#else
_Static_assert(sizeof(nvk_cublas_gemm_vector_params) == 56, "vector GEMM launch ABI");
#endif

#endif
