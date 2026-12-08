#ifndef NVK_CUDNN_DIAGONAL_BAND_MASK_CUH
#define NVK_CUDNN_DIAGONAL_BAND_MASK_CUH

#include "diagonal_band_mask_abi.h"

extern "C" __global__ void nvk_cudnn_sdpa_diagonal_band_mask(
    nvk_cudnn_diagonal_band_mask_params p) {
  const uint64_t batch = p.dimensions[0];
  const uint64_t heads = p.dimensions[1];
  const uint64_t queries = p.dimensions[2];
  const uint64_t keys = p.dimensions[3];
  const uint64_t elements = batch * heads * queries * keys;
  const uint64_t step = (uint64_t)gridDim.x * blockDim.x;

  for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       i < elements; i += step) {
    const uint64_t key = i % keys;
    const uint64_t query_row = i / keys;
    const uint64_t query = query_row % queries;
    const uint64_t batch_head = query_row / queries;
    const uint64_t head = batch_head % heads;
    const uint64_t batch_index = batch_head / heads;

    int64_t shift = 0;
    if (p.shifted) {
      const nvk_cudnn_diagonal_band_mask_length q = p.lengths[0];
      const nvk_cudnn_diagonal_band_mask_length kv = p.lengths[1];
      const unsigned q_length = sequence_length(q.address, q.batch_stride,
          q.type, batch_index, (unsigned)queries, q.host_length);
      const unsigned kv_length = sequence_length(kv.address, kv.batch_stride,
          kv.type, batch_index, (unsigned)keys, kv.host_length);
      shift = (int64_t)kv_length - (int64_t)q_length;
    }

    const int64_t diagonal = (int64_t)query + shift;
    const bool keep = p.left
        ? (int64_t)key > diagonal - p.bound
        : (int64_t)key <= diagonal + p.bound;
    const uint64_t x_offset = batch_index * p.x_strides[0] +
        head * p.x_strides[1] + query * p.x_strides[2] + key * p.x_strides[3];
    const uint64_t y_offset = batch_index * p.y_strides[0] +
        head * p.y_strides[1] + query * p.y_strides[2] + key * p.y_strides[3];
    const float value = keep ? load_value(p.x, x_offset, p.type) : p.fill_value;
    store_value(p.y, y_offset, p.type, value);
  }
}

#endif
