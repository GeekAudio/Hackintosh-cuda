#ifndef NVK_CUBLASLT_TRANSFORM_ABI_H
#define NVK_CUBLASLT_TRANSFORM_ABI_H

#include <stddef.h>
#include <stdint.h>
#include "gemm_type_codes.h"

enum {
    NVK_LT_TYPE_F64 = 3,
    NVK_LT_TYPE_I8 = 4,
    NVK_LT_TYPE_I32 = 5
};

enum {
    NVK_LT_ORDER_COL = 0,
    NVK_LT_ORDER_ROW = 1,
    NVK_LT_ORDER_COL32 = 2,
    NVK_LT_ORDER_COL4_4R2_8C = 3,
    NVK_LT_ORDER_COL32_2R_4R4 = 4
};

typedef struct {
    uint64_t base, ld, batch_stride;
    uint32_t type, order;
    uint32_t transpose, reserved;
} nvk_cublaslt_transform_matrix;

typedef struct {
    nvk_cublaslt_transform_matrix a, b, c;
    uint64_t device_alpha, device_beta;
    uint64_t alpha_bits, beta_bits;
    uint32_t m, n, batch_count, scale_type;
} nvk_cublaslt_transform_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cublaslt_transform_matrix) == 40, "matrix transform layout ABI");
static_assert(sizeof(nvk_cublaslt_transform_params) == 168, "matrix transform parameter ABI");
static_assert(offsetof(nvk_cublaslt_transform_params, m) == 152, "matrix transform shape ABI");
#else
_Static_assert(sizeof(nvk_cublaslt_transform_matrix) == 40, "matrix transform layout ABI");
_Static_assert(sizeof(nvk_cublaslt_transform_params) == 168, "matrix transform parameter ABI");
_Static_assert(offsetof(nvk_cublaslt_transform_params, m) == 152, "matrix transform shape ABI");
#endif

#endif
