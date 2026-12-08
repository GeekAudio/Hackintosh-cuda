#ifndef NVK_CUBLASLT_MATRIX_LAYOUT_DEVICE_H
#define NVK_CUBLASLT_MATRIX_LAYOUT_DEVICE_H

#include "matrix_layout_abi.h"

__attribute__((device, always_inline)) static inline uint64_t
nvk_cublaslt_matrix_index(const nvk_cublaslt_matrix_layout &p, uint64_t row, uint64_t col,
             uint64_t batch)
{
    if (p.transpose) {
        const uint64_t original_row = row;
        row = col;
        col = original_row;
    }
    const uint64_t batch_offset = batch * p.batch_stride;
    if (p.order == NVK_LT_ORDER_COL)
        return batch_offset + row + col * p.ld;
    if (p.order == NVK_LT_ORDER_ROW)
        return batch_offset + row * p.ld + col;

    const uint64_t col_tile = (col / 32) * p.ld;
    const uint64_t local_col = col % 32;
    if (p.order == NVK_LT_ORDER_COL32_2R_4R4) {
        const uint64_t tile_row = row % 32;
        const uint64_t packed_row = 2 * ((tile_row % 8) / 2 * 4 + tile_row / 8) +
                                    tile_row % 2;
        return batch_offset + col_tile + (row / 32) * 1024 + packed_row * 32 + local_col;
    }
    if (p.order == NVK_LT_ORDER_COL4_4R2_8C) {
        const uint64_t even_odd = row % 2;
        const uint64_t group = local_col / 8;
        const uint64_t half = (local_col % 8) / 4;
        const uint64_t inner_row = (row % 8) / 2;
        return batch_offset + col_tile + (row / 8) * 256 + even_odd * 128 +
               group * 32 + half * 16 + inner_row * 4 + local_col % 4;
    }
    return batch_offset + col_tile + row * 32 + local_col;
}

#endif
