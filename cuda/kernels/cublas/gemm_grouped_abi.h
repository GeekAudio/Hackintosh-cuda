#ifndef NVK_CUBLAS_GEMM_GROUPED_ABI_H
#define NVK_CUBLAS_GEMM_GROUPED_ABI_H

#include <stdint.h>

#include "../cublaslt/gemm_type_codes.h"

#define NVK_CUBLAS_GROUPED_TYPE_F64 3u

typedef struct {
    uint64_t a_array, b_array, c_array;
    uint64_t m, k;
    uint64_t lda, ldb, ldc;
    uint64_t matrix_elements, output_elements;
    double alpha, beta;
    uint32_t transa, transb, type, reserved;
} nvk_cublas_gemm_grouped_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemm_grouped_params) == 112, "grouped GEMM parameter ABI");
#else
_Static_assert(sizeof(nvk_cublas_gemm_grouped_params) == 112, "grouped GEMM parameter ABI");
#endif

#endif
