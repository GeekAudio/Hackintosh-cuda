#ifndef NVK_CUBLAS_GEMM_BATCHED_WIDE_ABI_H
#define NVK_CUBLAS_GEMM_BATCHED_WIDE_ABI_H

#include <stdint.h>

#include "../cublaslt/gemm_type_codes.h"

#define NVK_BATCHED_INPUT_I8 3u

enum nvk_cublas_batched_math {
    NVK_BATCHED_F32,
    NVK_BATCHED_F32_HALF_SCALE,
    NVK_BATCHED_F16,
    NVK_BATCHED_I32,
    NVK_BATCHED_F64,
    NVK_BATCHED_C32,
    NVK_BATCHED_C64,
    NVK_BATCHED_MATH_COUNT
};

typedef struct {
    uint64_t a_array, b_array, c_array;
    uint64_t m, k, lda, ldb, ldc;
    uint64_t matrix_elements, output_elements;
    uint64_t device_alpha, device_beta;
    uint64_t alpha[2], beta[2];
    uint32_t op_a, op_b, input_type, output_type;
} nvk_cublas_gemm_batched_wide_params;

/* Byte strides are encoded modulo 2^64 after the host checks the endpoints. */
typedef struct {
    nvk_cublas_gemm_batched_wide_params matrix;
    uint64_t step_a, step_b, step_c;
} nvk_cublas_gemm_strided_wide_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublas_gemm_batched_wide_params) == 144, "batched GEMM parameter ABI");
static_assert(sizeof(nvk_cublas_gemm_strided_wide_params) == 168, "strided GEMM parameter ABI");
#else
_Static_assert(sizeof(nvk_cublas_gemm_batched_wide_params) == 144, "batched GEMM parameter ABI");
_Static_assert(sizeof(nvk_cublas_gemm_strided_wide_params) == 168, "strided GEMM parameter ABI");
#endif

#endif
