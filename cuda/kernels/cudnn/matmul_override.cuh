#ifndef NVK_CUDNN_MATMUL_OVERRIDE_CUH
#define NVK_CUDNN_MATMUL_OVERRIDE_CUH

DEVICE int64_t matmul_override_length(
    const nvk_cudnn_matmul_override_length &length, uint64_t batch0,
    uint64_t batch1, int64_t fallback) {
  if (!length.present)
    return fallback;
  const uint64_t offset = batch0 * length.batch_strides[0] +
                          batch1 * length.batch_strides[1];
  if (length.type == NVK_CUDNN_MATMUL_LENGTH_INT32)
    return ((const int32_t *)length.address)[offset];
  return ((const int64_t *)length.address)[offset];
}

DEVICE uint64_t matmul_override_operand_offset(
    const uint64_t strides[4], uint32_t batch_rank, uint64_t batch0,
    uint64_t batch1, uint32_t batch0_repeat, uint32_t batch1_repeat,
    uint64_t row, uint64_t column) {
  uint64_t offset = 0;
  if (batch_rank > 0)
    offset += (batch0 / batch0_repeat) * strides[0];
  if (batch_rank > 1)
    offset += (batch1 / batch1_repeat) * strides[1];
  offset += row * strides[batch_rank];
  offset += column * strides[batch_rank + 1];
  return offset;
}

extern "C" __global__ void nvk_cudnn_matmul_override_v1(
    nvk_cudnn_matmul_override_params p) {
  const uint64_t matrix_elements = (uint64_t)p.max_m * p.max_n;
  const uint64_t grid_stride = (uint64_t)gridDim.x * blockDim.x;
  for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
       index < p.elements; index += grid_stride) {
    const uint64_t batch = index / matrix_elements;
    const uint64_t matrix_index = index % matrix_elements;
    const uint64_t row = matrix_index / p.max_n;
    const uint64_t column = matrix_index % p.max_n;
    const uint64_t batch1 = p.batch_rank > 1
        ? batch % p.batch_dimensions[1] : 0;
    const uint64_t batch0 = p.batch_rank > 1
        ? batch / p.batch_dimensions[1]
        : p.batch_rank == 1 ? batch : 0;

    const int64_t m = matmul_override_length(p.m_length, batch0, batch1,
                                              p.max_m);
    const int64_t n = matmul_override_length(p.n_length, batch0, batch1,
                                              p.max_n);
    const int64_t k = matmul_override_length(p.k_length, batch0, batch1,
                                              p.max_k);
    const uint64_t c_offset = matmul_override_operand_offset(
        p.c_strides, p.batch_rank, batch0, batch1, 1, 1, row, column);
    if (m < 0 || m > p.max_m || n < 0 || n > p.max_n ||
        k < 0 || k > p.max_k) {
      union {
        uint32_t bits;
        float value;
      } invalid_value = {0x7fc00000u};
      store_value(p.c_address, c_offset, p.c_type, invalid_value.value);
      continue;
    }
    if (row >= (uint64_t)m || column >= (uint64_t)n) {
      // Frontend uses zero padding for ragged attention GEMM outputs. These
      // are logical C elements inside the declared extent, not stride holes.
      store_value(p.c_address, c_offset, p.c_type, 0.0f);
      continue;
    }

    const uint32_t a_repeat0 = p.batch_rank > 0 ? p.a_batch_repeats[0] : 1;
    const uint32_t a_repeat1 = p.batch_rank > 1 ? p.a_batch_repeats[1] : 1;
    const uint32_t b_repeat0 = p.batch_rank > 0 ? p.b_batch_repeats[0] : 1;
    const uint32_t b_repeat1 = p.batch_rank > 1 ? p.b_batch_repeats[1] : 1;
    float sum = 0.0f;
    for (uint64_t inner = 0; inner < (uint64_t)k; ++inner) {
      const uint64_t a_offset = matmul_override_operand_offset(
          p.a_strides, p.batch_rank, batch0, batch1, a_repeat0, a_repeat1,
          row, inner);
      const uint64_t b_offset = matmul_override_operand_offset(
          p.b_strides, p.batch_rank, batch0, batch1, b_repeat0, b_repeat1,
          inner, column);
      const float a = load_value(p.a_address, a_offset, p.a_type);
      const float b = load_value(p.b_address, b_offset, p.b_type);
      asm("fma.rn.f32 %0, %1, %2, %3;"
          : "=f"(sum) : "f"(a), "f"(b), "f"(sum));
    }
    store_value(p.c_address, c_offset, p.c_type, sum);
  }
}

#endif
