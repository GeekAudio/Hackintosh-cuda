#ifndef NVK_CUBLASLT_MATRIX_LAYOUT_ABI_H
#define NVK_CUBLASLT_MATRIX_LAYOUT_ABI_H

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
} nvk_cublaslt_matrix_layout;

#endif
