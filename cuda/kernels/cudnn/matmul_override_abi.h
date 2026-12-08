#ifndef NVK_CUDNN_MATMUL_OVERRIDE_ABI_H
#define NVK_CUDNN_MATMUL_OVERRIDE_ABI_H

#include <stdint.h>

enum {
  NVK_CUDNN_MATMUL_LENGTH_INT32 = 1,
  NVK_CUDNN_MATMUL_LENGTH_INT64 = 2
};

typedef struct nvk_cudnn_matmul_override_length {
  uint64_t address;
  uint64_t batch_strides[2];
  uint32_t type;
  uint32_t present;
} nvk_cudnn_matmul_override_length;

/* Strides are in elements; batch repeats map output batch coordinates onto
 * broadcast or grouped-query operand batches. */
typedef struct nvk_cudnn_matmul_override_params {
  uint64_t a_address, b_address, c_address;
  uint64_t a_strides[4], b_strides[4], c_strides[4];
  nvk_cudnn_matmul_override_length m_length, n_length, k_length;
  uint64_t elements;
  uint32_t max_m, max_n, max_k;
  uint32_t a_type, b_type, c_type;
  uint32_t rank, batch_rank;
  uint32_t batch_dimensions[2];
  uint32_t a_batch_repeats[2], b_batch_repeats[2];
} nvk_cudnn_matmul_override_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_cudnn_matmul_override_length) == 32,
              "cuDNN MATMUL override length ABI");
static_assert(sizeof(nvk_cudnn_matmul_override_params) == 280,
              "cuDNN MATMUL override launch ABI");
#else
_Static_assert(sizeof(nvk_cudnn_matmul_override_length) == 32,
               "cuDNN MATMUL override length ABI");
_Static_assert(sizeof(nvk_cudnn_matmul_override_params) == 280,
               "cuDNN MATMUL override launch ABI");
#endif

#endif
