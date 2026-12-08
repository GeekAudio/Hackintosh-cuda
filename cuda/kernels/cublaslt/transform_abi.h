#ifndef NVK_CUBLASLT_TRANSFORM_ABI_H
#define NVK_CUBLASLT_TRANSFORM_ABI_H

#include <stddef.h>
#include <stdint.h>
#include "matrix_layout_abi.h"

typedef struct {
    nvk_cublaslt_matrix_layout a, b, c;
    uint64_t device_alpha, device_beta;
    uint64_t alpha_bits, beta_bits;
    uint32_t m, n, batch_count, scale_type;
} nvk_cublaslt_transform_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40, "matrix transform layout ABI");
static_assert(sizeof(nvk_cublaslt_transform_params) == 168, "matrix transform parameter ABI");
static_assert(offsetof(nvk_cublaslt_transform_params, m) == 152, "matrix transform shape ABI");
#else
_Static_assert(sizeof(nvk_cublaslt_matrix_layout) == 40, "matrix transform layout ABI");
_Static_assert(sizeof(nvk_cublaslt_transform_params) == 168, "matrix transform parameter ABI");
_Static_assert(offsetof(nvk_cublaslt_transform_params, m) == 152, "matrix transform shape ABI");
#endif

#endif
