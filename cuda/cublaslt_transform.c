#include "cublaslt_internal.h"
#include "cublaslt_geometry.h"
#include "cublaslt_overlap.h"
#include "kernels/cublaslt/transform_abi.h"

#include <string.h>

_Static_assert((int)CUBLASLT_ORDER_COL == NVK_LT_ORDER_COL &&
               (int)CUBLASLT_ORDER_ROW == NVK_LT_ORDER_ROW &&
               (int)CUBLASLT_ORDER_COL32 == NVK_LT_ORDER_COL32 &&
               (int)CUBLASLT_ORDER_COL4_4R2_8C == NVK_LT_ORDER_COL4_4R2_8C &&
               (int)CUBLASLT_ORDER_COL32_2R_4R4 == NVK_LT_ORDER_COL32_2R_4R4,
               "matrix transform storage order ABI");

static size_t
transform_type(cudaDataType dtype, uint32_t *type)
{
  switch (dtype) {
  case CUDA_R_32F: *type = NVK_GEMM_TYPE_F32; return sizeof(float);
  case CUDA_R_16F: *type = NVK_GEMM_TYPE_F16; return sizeof(uint16_t);
  case CUDA_R_16BF: *type = NVK_GEMM_TYPE_BF16; return sizeof(uint16_t);
  case CUDA_R_64F: *type = NVK_LT_TYPE_F64; return sizeof(double);
  case CUDA_R_8I: *type = NVK_LT_TYPE_I8; return sizeof(int8_t);
  case CUDA_R_32I: *type = NVK_LT_TYPE_I32; return sizeof(int32_t);
  default: return 0;
  }
}

static bool
packed_span(const nvk_cublaslt_matrix_snapshot *layout, uint64_t *span)
{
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

static cublasStatus_t
bind_matrix(const nvk_cublaslt_matrix_snapshot *layout, const void *pointer,
            cublasOperation_t trans, uint32_t m, uint32_t n, uint32_t batches,
            bool output, nvk_cublaslt_transform_matrix *matrix, size_t *bytes_out)
{
  uint64_t span = 0;
  const bool transpose = trans != CUBLAS_OP_N;
  const bool linear = layout->order == CUBLASLT_ORDER_COL ||
                      layout->order == CUBLASLT_ORDER_ROW;
  const bool row_order = layout->order == CUBLASLT_ORDER_ROW;
  const size_t element_size = transform_type(layout->type, &matrix->type);
  if (element_size == 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!layout->rows || !layout->cols || layout->ld <= 0 || layout->batch_count <= 0 ||
      layout->batch_stride < 0 || layout->order > CUBLASLT_ORDER_COL32_2R_4R4 ||
      (transpose ? layout->cols : layout->rows) != m ||
      (transpose ? layout->rows : layout->cols) != n ||
      ((uint32_t)layout->batch_count != batches &&
       (output || layout->batch_count != 1)))
    return CUBLAS_STATUS_INVALID_VALUE;

  const uint64_t ld = (uint64_t)layout->ld;
  if (linear) {
    const uint64_t inner = row_order ? layout->cols : layout->rows;
    if (ld < inner ||
        !matrix_span_elements(layout->rows, layout->cols, row_order ? ld : 1,
                              row_order ? 1 : ld, &span))
      return CUBLAS_STATUS_INVALID_VALUE;
  } else if (!packed_span(layout, &span)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }

  const uint64_t batch_stride = layout->batch_count == 1 ? 0 : (uint64_t)layout->batch_stride;
  if (output && batches > 1) {
    if (!linear && batch_stride < span)
      return CUBLAS_STATUS_INVALID_VALUE;
    if (linear && nvk_cublaslt_output_batches_overlap_geometry(
            row_order ? n : m, row_order ? m : n, ld, batch_stride, batches))
      return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (!batched_span_bytes(span, batches, batch_stride, element_size, bytes_out) ||
      !aligned_pointer(pointer, element_size) ||
      !device_range_contains((CUdeviceptr)(uintptr_t)pointer, *bytes_out))
    return CUBLAS_STATUS_INVALID_VALUE;
  matrix->base = (uint64_t)(uintptr_t)pointer;
  matrix->ld = ld;
  matrix->batch_stride = batch_stride;
  matrix->order = layout->order;
  matrix->transpose = transpose;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
bind_operand(const nvk_cublaslt_matrix_snapshot *layout, const void *pointer,
             const void *scale, uint32_t scale_type, size_t scale_size, bool device,
             cublasOperation_t trans, const nvk_cublaslt_transform_params *params,
             size_t output_bytes, nvk_cublaslt_transform_matrix *matrix,
             uint64_t *device_scale, uint64_t *host_bits)
{
  if ((pointer && !layout->rows) || (!scale && pointer))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (!scale)
    return CUBLAS_STATUS_SUCCESS;
  if (device) {
    *device_scale = (CUdeviceptr)(uintptr_t)scale;
    if (!aligned_pointer(scale, scale_size) ||
        !device_range_contains(*device_scale, scale_size) ||
        ranges_overlap(*device_scale, scale_size, params->c.base, output_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  } else {
    memcpy(host_bits, scale, scale_size);
    const uint64_t magnitude = scale_type == NVK_LT_TYPE_F64 ? UINT64_MAX >> 1 :
                               scale_type == NVK_GEMM_TYPE_F32 ? UINT32_MAX >> 1 :
                                                                UINT32_MAX;
    if ((*host_bits & magnitude) == 0)
      return CUBLAS_STATUS_SUCCESS;
  }
  if (!pointer)
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t bytes;
  cublasStatus_t status = bind_matrix(layout, pointer, trans, params->m, params->n,
                                      params->batch_count, false, matrix, &bytes);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  /* An exactly aliased elementwise input is safe. A transpose, layout
   * change, broadcast, or shifted overlap could race with output writes. */
  if (ranges_overlap(matrix->base, bytes, params->c.base, output_bytes) &&
      (matrix->base != params->c.base || matrix->transpose ||
       matrix->ld != params->c.ld || matrix->order != params->c.order ||
       matrix->type != params->c.type || matrix->batch_stride != params->c.batch_stride))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatrixTransform(cublasLtHandle_t handle, cublasLtMatrixTransformDesc_t desc,
                         const void *alpha, const void *a, cublasLtMatrixLayout_t a_desc,
                         const void *beta, const void *b, cublasLtMatrixLayout_t b_desc,
                         void *c, cublasLtMatrixLayout_t c_desc, cudaStream_t stream)
{
  nvk_cublaslt_transform_snapshot snapshot;
  struct cublasLtContext *lease
      __attribute__((cleanup(nvk_cublaslt_release_handle_cleanup))) = NULL;
  cublasStatus_t status = nvk_cublaslt_snapshot_transform(
      handle, desc, a_desc, b_desc, c_desc, &snapshot, &lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = nvk_cublaslt_validate_stream(stream, snapshot.context);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  nvk_cublaslt_transform_params params = {0};
  const size_t scale_size = transform_type(snapshot.scale_type, &params.scale_type);
  if (params.scale_type != NVK_GEMM_TYPE_F32 &&
      params.scale_type != NVK_LT_TYPE_F64 && params.scale_type != NVK_LT_TYPE_I32)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (!scale_size)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  if (snapshot.c.rows > UINT32_MAX || snapshot.c.cols > UINT32_MAX ||
      !snapshot.c.rows || !snapshot.c.cols || snapshot.c.batch_count <= 0)
    return CUBLAS_STATUS_INVALID_VALUE;

  params.m = (uint32_t)snapshot.c.rows;
  params.n = (uint32_t)snapshot.c.cols;
  params.batch_count = (uint32_t)snapshot.c.batch_count;
  uint64_t count;
  if (!checked_mul_u64((uint64_t)params.m * params.n, params.batch_count, &count))
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t output_bytes;
  status = bind_matrix(&snapshot.c, c, CUBLAS_OP_N, params.m, params.n,
                       params.batch_count, true, &params.c, &output_bytes);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  const bool device = snapshot.pointer_mode == CUBLASLT_POINTER_MODE_DEVICE;
  status = bind_operand(&snapshot.a, a, alpha, params.scale_type, scale_size, device,
                        snapshot.transa, &params, output_bytes, &params.a,
                        &params.device_alpha, &params.alpha_bits);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = bind_operand(&snapshot.b, b, beta, params.scale_type, scale_size, device,
                        snapshot.transb, &params, output_bytes, &params.b,
                        &params.device_beta, &params.beta_bits);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  CUfunction function = NULL;
  status = nvk_cublaslt_ensure_kernel(lease, &lease->transform,
                                     "cublaslt/transform", "NVK_CUBLASLT_TRANSFORM_CUBIN",
                                     "nvk_cublaslt_transform", &function);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  const unsigned int threads = 128;
  const uint64_t blocks = count / threads + (count % threads != 0);
  const unsigned int grid = blocks > 65535 ? 65535 : (unsigned int)blocks;
  void *arguments[] = {&params};
  return nvk_cublaslt_map_driver_error(cuLaunchKernel(
      function, grid, 1, 1, threads, 1, 1, 0, (CUstream)stream, arguments, NULL));
}
