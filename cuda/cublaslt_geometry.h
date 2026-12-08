#ifndef NVK_CUBLASLT_GEOMETRY_H
#define NVK_CUBLASLT_GEOMETRY_H

#include "cublaslt_internal.h"

#include <stdbool.h>
#include <stdint.h>

static inline bool
checked_add_u64(uint64_t a, uint64_t b, uint64_t *result)
{
  if (!result || b > UINT64_MAX - a)
    return false;
  *result = a + b;
  return true;
}

static inline bool
checked_mul_u64(uint64_t a, uint64_t b, uint64_t *result)
{
  if (!result || (a != 0 && b > UINT64_MAX / a))
    return false;
  *result = a * b;
  return true;
}

static inline bool
checked_bytes(uint64_t elements, size_t element_size, size_t *bytes_out)
{
  uint64_t bytes;
  if (!bytes_out || !checked_mul_u64(elements, (uint64_t)element_size, &bytes))
    return false;
#if SIZE_MAX < UINT64_MAX
  if (bytes > SIZE_MAX)
    return false;
#endif
  *bytes_out = (size_t)bytes;
  return true;
}

static inline bool
matrix_span_elements(uint64_t rows,
                     uint64_t columns,
                     uint64_t row_stride,
                     uint64_t column_stride,
                     uint64_t *span_out)
{
  uint64_t row_offset;
  uint64_t column_offset;
  uint64_t last;
  if (!span_out || rows == 0 || columns == 0 ||
      !checked_mul_u64(rows - 1, row_stride, &row_offset) ||
      !checked_mul_u64(columns - 1, column_stride, &column_offset) ||
      !checked_add_u64(row_offset, column_offset, &last) ||
      !checked_add_u64(last, 1, span_out))
    return false;
  return true;
}

static inline bool
batched_span_bytes(uint64_t matrix_span,
                   uint32_t batch_count,
                   uint64_t batch_stride,
                   size_t element_size,
                   size_t *bytes_out)
{
  uint64_t batch_offset = 0;
  uint64_t elements;
  if (!bytes_out || matrix_span == 0 || batch_count == 0 ||
      (batch_count > 1 &&
       !checked_mul_u64((uint64_t)(batch_count - 1), batch_stride,
                        &batch_offset)) ||
      !checked_add_u64(batch_offset, matrix_span, &elements) ||
      !checked_bytes(elements, element_size, bytes_out))
    return false;
  return true;
}

static inline bool
device_range_contains(CUdeviceptr pointer, size_t bytes)
{
  CUdeviceptr allocation_base = 0;
  size_t allocation_size = 0;
  CUresult result;
  uint64_t offset;

  if (!pointer || bytes == 0)
    return false;
  result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size, pointer);
  if (result != CUDA_SUCCESS || pointer < allocation_base)
    return false;
  offset = pointer - allocation_base;
#if SIZE_MAX < UINT64_MAX
  if (offset > SIZE_MAX)
    return false;
#endif
  return (size_t)offset <= allocation_size &&
         bytes <= allocation_size - (size_t)offset;
}

static inline bool
aligned_pointer(const void *pointer, size_t element_size)
{
  return pointer && element_size != 0 &&
         ((uintptr_t)pointer % element_size) == 0;
}

static inline bool
ranges_overlap(CUdeviceptr a, size_t a_bytes, CUdeviceptr b, size_t b_bytes)
{
  uint64_t a_end;
  uint64_t b_end;
  if (a_bytes == 0 || b_bytes == 0 || !a || !b)
    return false;
  if (!checked_add_u64(a, (uint64_t)a_bytes, &a_end) ||
      !checked_add_u64(b, (uint64_t)b_bytes, &b_end))
    return true;
  return a < b_end && b < a_end;
}

static inline bool
nvk_cublaslt_packed_span(const nvk_cublaslt_matrix_snapshot *layout, uint64_t *span)
{
  if (!layout->rows || !layout->cols || layout->ld <= 0)
    return false;
  uint64_t tile_rows = 1;
  if (layout->order == CUBLASLT_ORDER_COL4_4R2_8C)
    tile_rows = 8;
  else if (layout->order == CUBLASLT_ORDER_COL32_2R_4R4)
    tile_rows = 32;
  uint64_t rows = (layout->rows - 1) / tile_rows + 1;
  uint64_t last_tile_end;
  uint64_t tile_offset;
  return checked_mul_u64(rows, tile_rows * 32, &last_tile_end) &&
         last_tile_end <= (uint64_t)layout->ld &&
         checked_mul_u64((layout->cols - 1) / 32, (uint64_t)layout->ld, &tile_offset) &&
         checked_add_u64(tile_offset, last_tile_end, span);
}

#endif
