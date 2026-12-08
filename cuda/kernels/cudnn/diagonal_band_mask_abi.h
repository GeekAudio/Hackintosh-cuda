#ifndef NVK_CUDNN_DIAGONAL_BAND_MASK_ABI_H
#define NVK_CUDNN_DIAGONAL_BAND_MASK_ABI_H

#include <stddef.h>
#include <stdint.h>

typedef struct nvk_cudnn_diagonal_band_mask_length {
  uint64_t address;
  uint64_t batch_stride;
  uint32_t type;
  uint32_t host_length;
} nvk_cudnn_diagonal_band_mask_length;

typedef struct nvk_cudnn_diagonal_band_mask_params {
  uint64_t x;
  uint64_t y;
  uint64_t x_strides[4];
  uint64_t y_strides[4];
  uint64_t dimensions[4];
  nvk_cudnn_diagonal_band_mask_length lengths[2];
  int64_t bound;
  float fill_value;
  uint32_t type;
  uint32_t left;
  uint32_t shifted;
  uint32_t reserved;
} nvk_cudnn_diagonal_band_mask_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_diagonal_band_mask_length) == 24,
              "diagonal band length ABI");
static_assert(sizeof(nvk_cudnn_diagonal_band_mask_params) == 192,
              "diagonal band mask ABI");
static_assert(offsetof(nvk_cudnn_diagonal_band_mask_params, bound) == 160,
              "diagonal band bound offset");
static_assert(offsetof(nvk_cudnn_diagonal_band_mask_params, type) == 172,
              "diagonal band type offset");
#else
_Static_assert(sizeof(nvk_cudnn_diagonal_band_mask_length) == 24,
               "diagonal band length ABI");
_Static_assert(sizeof(nvk_cudnn_diagonal_band_mask_params) == 192,
               "diagonal band mask ABI");
_Static_assert(offsetof(nvk_cudnn_diagonal_band_mask_params, bound) == 160,
               "diagonal band bound offset");
_Static_assert(offsetof(nvk_cudnn_diagonal_band_mask_params, type) == 172,
               "diagonal band type offset");
#endif

#endif
