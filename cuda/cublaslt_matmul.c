#define _DARWIN_C_SOURCE 1
#include "cubin_elf.h"

#include "cublaslt_internal.h"
#include "cublaslt_geometry.h"
#include "cublaslt_overlap.h"
#include "kernels/cublaslt/gemm_abi.h"
#include "kernels/cublaslt/gemm_fp8_abi.h"
#include "kernels/cublas/gemm_i8_abi.h"
#include "kernels/cublaslt/gemm_i8_layout_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUBLASLT_GEMM_CUBIN_ENV "NVK_CUBLASLT_GEMM_CUBIN"
#define CUBLASLT_GEMM_I8_CUBIN_ENV "NVK_CUBLAS_GEMM_I8_CUBIN"
#define CUBLASLT_GEMM_I8_KERNEL_NAME "nvk_cublaslt_gemm_i8"
#define CUBLASLT_GEMM_I8_LAYOUT_CUBIN_ENV "NVK_CUBLASLT_GEMM_I8_LAYOUT_CUBIN"
#define CUBLASLT_GEMM_I8_LAYOUT_KERNEL_NAME "nvk_cublaslt_gemm_i8_layout"
#define CUBLASLT_GEMM_KERNEL_NAME "nvk_cublaslt_gemm"
#define CUBLASLT_GEMM_FP8_CUBIN_ENV "NVK_CUBLASLT_GEMM_FP8_CUBIN"
#define CUBLASLT_GEMM_FP8_KERNEL_NAME "nvk_cublaslt_gemm_fp8"
#define CUBLASLT_GEMM_FP8_BIAS_KERNEL_NAME "nvk_cublaslt_gemm_fp8_bias"
#define CUBLASLT_GEMM_BLOCK_SIZE 128u

struct LtGemmPlan {
  nvk_cublaslt_matmul_snapshot snapshot;
  uint32_t m;
  uint32_t n;
  uint32_t k;
  uint32_t batch_count;
  uint32_t a_type;
  uint32_t b_type;
  uint32_t c_type;
  uint32_t d_type;
  uint32_t bias_type;
  uint64_t a_row_stride;
  uint64_t a_col_stride;
  uint64_t a_batch_stride;
  uint64_t b_row_stride;
  uint64_t b_col_stride;
  uint64_t b_batch_stride;
  uint64_t c_row_stride;
  uint64_t c_col_stride;
  uint64_t c_batch_stride;
  uint64_t d_row_stride;
  uint64_t d_col_stride;
  uint64_t d_batch_stride;
  uint64_t bias_batch_stride;
  uint64_t a_matrix_span;
  uint64_t b_matrix_span;
  uint64_t c_matrix_span;
  uint64_t d_matrix_span;
  size_t a_bytes;
  size_t b_bytes;
  size_t c_bytes;
  size_t d_bytes;
  size_t bias_bytes;
  size_t alpha_bytes;
  size_t a_element_size;
  size_t b_element_size;
  size_t c_element_size;
  size_t d_element_size;
  size_t bias_element_size;
  uint64_t output_elements;
  uint32_t grid_x;
  bool integer;
  bool fp8;
  bool packed;
  bool layout_kernel;
  bool read_inputs;
  bool read_c;
  bool read_bias;
};

cublasStatus_t
nvk_cublaslt_map_driver_error(CUresult result)
{
  switch (result) {
  case CUDA_SUCCESS:
    return CUBLAS_STATUS_SUCCESS;
  case CUDA_ERROR_OUT_OF_MEMORY:
    return CUBLAS_STATUS_ALLOC_FAILED;
  case CUDA_ERROR_NOT_INITIALIZED:
  case CUDA_ERROR_DEINITIALIZED:
  case CUDA_ERROR_INVALID_CONTEXT:
    return CUBLAS_STATUS_NOT_INITIALIZED;
  case CUDA_ERROR_NOT_SUPPORTED:
    return CUBLAS_STATUS_NOT_SUPPORTED;
  case CUDA_ERROR_INVALID_IMAGE:
  case CUDA_ERROR_INVALID_PTX:
    return CUBLAS_STATUS_ARCH_MISMATCH;
  case CUDA_ERROR_INVALID_VALUE:
  case CUDA_ERROR_INVALID_HANDLE:
  case CUDA_ERROR_INVALID_DEVICE:
  case CUDA_ERROR_FILE_NOT_FOUND:
  case CUDA_ERROR_NOT_FOUND:
    return CUBLAS_STATUS_INVALID_VALUE;
  default:
    return CUBLAS_STATUS_EXECUTION_FAILED;
  }
}

static bool
type_info(cudaDataType type, uint32_t *kernel_type, size_t *element_size)
{
  if (!kernel_type || !element_size)
    return false;
  switch (type) {
  case CUDA_R_32F:
    *kernel_type = NVK_CUBLASLT_TYPE_F32;
    *element_size = sizeof(float);
    return true;
  case CUDA_R_16F:
    *kernel_type = NVK_CUBLASLT_TYPE_F16;
    *element_size = sizeof(uint16_t);
    return true;
  case CUDA_R_16BF:
    *kernel_type = NVK_CUBLASLT_TYPE_BF16;
    *element_size = sizeof(uint16_t);
    return true;
  case CUDA_R_8F_E4M3:
    *kernel_type = NVK_CUBLASLT_TYPE_FP8_E4M3;
    *element_size = sizeof(uint8_t);
    return true;
  case CUDA_R_8F_E5M2:
    *kernel_type = NVK_CUBLASLT_TYPE_FP8_E5M2;
    *element_size = sizeof(uint8_t);
    return true;
  default:
    return false;
  }
}

/* CUDA 12.9 cuBLASLt Table 3 lists these FP8 input pairs for the regular
 * tensorwise path. In the supported non-FP8 C==D output subset, bias is BF16
 * for BF16/FP32 output and F16 for F16 output. */
static bool
fp8_bias_type_allowed(const nvk_cublaslt_matmul_snapshot *snapshot,
                      cudaDataType bias_type)
{
  if (!nvk_cublaslt_fp8_bias_input_pair_supported(snapshot->a.type,
                                                   snapshot->b.type))
    return false;

  if (snapshot->d.type == CUDA_R_16F)
    return bias_type == CUDA_R_16F;
  if (snapshot->d.type == CUDA_R_16BF ||
      snapshot->d.type == CUDA_R_32F)
    return bias_type == CUDA_R_16BF;
  return false;
}

static bool
convert_dimension(uint64_t value, uint32_t *converted)
{
  if (!converted || value > UINT32_MAX)
    return false;
  *converted = (uint32_t)value;
  return true;
}

static bool
logical_strides(const nvk_cublaslt_matrix_snapshot *layout,
                bool transpose,
                bool allow_zero_ld,
                uint64_t *row_stride,
                uint64_t *column_stride)
{
  uint64_t row;
  uint64_t column;
  if (!layout || !row_stride || !column_stride || layout->ld < 0)
    return false;

  if (layout->order == CUBLASLT_ORDER_COL) {
    if (layout->ld == 0) {
      if (!allow_zero_ld)
        return false;
      row = 1;
      column = 0;
    } else {
      if ((uint64_t)layout->ld < layout->rows)
        return false;
      row = 1;
      column = (uint64_t)layout->ld;
    }
  } else if (layout->order == CUBLASLT_ORDER_ROW) {
    if (layout->ld == 0) {
      if (!allow_zero_ld)
        return false;
      row = 0;
      column = 1;
    } else {
      if ((uint64_t)layout->ld < layout->cols)
        return false;
      row = (uint64_t)layout->ld;
      column = 1;
    }
  } else {
    return false;
  }

  if (transpose) {
    uint64_t temporary = row;
    row = column;
    column = temporary;
  }
  *row_stride = row;
  *column_stride = column;
  return true;
}

static bool
output_batches_overlap(const struct LtGemmPlan *plan)
{
  uint64_t inner;
  uint64_t outer;
  uint64_t leading_dimension;

  if (!plan || plan->batch_count <= 1)
    return false;
  if (plan->packed)
    return plan->d_batch_stride < plan->d_matrix_span;

  const nvk_cublaslt_matrix_snapshot *d = &plan->snapshot.d;
  inner = d->order == CUBLASLT_ORDER_COL ? plan->m : plan->n;
  outer = d->order == CUBLASLT_ORDER_COL ? plan->n : plan->m;
  leading_dimension = (uint64_t)d->ld;
  return nvk_cublaslt_output_batches_overlap_geometry(
      inner, outer, leading_dimension, plan->d_batch_stride,
      plan->batch_count);
}

static bool
layout_batch_stride(const nvk_cublaslt_matrix_snapshot *layout,
                    uint32_t output_batch_count,
                    bool allow_single_broadcast,
                    uint64_t *batch_stride)
{
  if (!layout || !batch_stride || layout->batch_count <= 0 ||
      layout->batch_stride < 0)
    return false;
  if (allow_single_broadcast && layout->batch_count == 1) {
    *batch_stride = 0;
    return true;
  }
  if ((uint32_t)layout->batch_count != output_batch_count)
    return false;
  *batch_stride = (uint64_t)layout->batch_stride;
  return true;
}

static bool
packed_integer_layouts(const nvk_cublaslt_matmul_snapshot *s)
{
  return s->a.order == CUBLASLT_ORDER_COL32 &&
         (s->b.order == CUBLASLT_ORDER_COL4_4R2_8C ||
          s->b.order == CUBLASLT_ORDER_COL32_2R_4R4) &&
         s->c.order == CUBLASLT_ORDER_COL32 && s->d.order == CUBLASLT_ORDER_COL32 &&
         s->transa == CUBLAS_OP_N && s->transb == CUBLAS_OP_T;
}

static bool
integer_pointer_mode(bool packed, cublasLtPointerMode_t mode)
{
  if (mode == CUBLASLT_POINTER_MODE_HOST || mode == CUBLASLT_POINTER_MODE_DEVICE)
    return true;
  if (packed)
    return mode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR ||
           mode == CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO;
  return mode == CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST;
}

static cublasStatus_t
configure_matrix_types(const nvk_cublaslt_matmul_snapshot *snapshot,
                       struct LtGemmPlan *plan)
{
  const enum nvk_cublaslt_algo_id id =
      nvk_cublaslt_select_algorithm(nvk_cublaslt_snapshot_types(snapshot));
  if (id == NVK_CUBLASLT_ALGO_NONE)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  plan->integer = id == NVK_CUBLASLT_ALGO_INT8;
  plan->fp8 = id == NVK_CUBLASLT_ALGO_FP8;
  plan->packed = snapshot->a.order > CUBLASLT_ORDER_ROW ||
                 snapshot->b.order > CUBLASLT_ORDER_ROW ||
                 snapshot->c.order > CUBLASLT_ORDER_ROW ||
                 snapshot->d.order > CUBLASLT_ORDER_ROW;
  if (plan->packed && (!plan->integer || !packed_integer_layouts(snapshot)))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (plan->integer) {
    if (snapshot->epilogue != CUBLASLT_EPILOGUE_DEFAULT ||
        !integer_pointer_mode(plan->packed, snapshot->pointer_mode))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    plan->layout_kernel = plan->packed || snapshot->d.type == CUDA_R_8I;
    plan->a_element_size = plan->b_element_size = sizeof(int8_t);
    plan->c_element_size = plan->d_element_size =
        snapshot->d.type == CUDA_R_8I ? sizeof(int8_t) : sizeof(int32_t);
    return CUBLAS_STATUS_SUCCESS;
  }

  if (plan->fp8 &&
      (snapshot->pointer_mode != CUBLASLT_POINTER_MODE_HOST ||
       (snapshot->epilogue != CUBLASLT_EPILOGUE_DEFAULT &&
        snapshot->epilogue != CUBLASLT_EPILOGUE_BIAS) ||
       snapshot->a_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
       snapshot->b_scale_mode != CUBLASLT_MATMUL_MATRIX_SCALE_SCALAR_32F ||
       snapshot->alpha_batch_stride != 0 || snapshot->fast_accum != 0))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (!plan->fp8 && snapshot->has_scale_pointers)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (snapshot->pointer_mode != CUBLASLT_POINTER_MODE_HOST ||
      !type_info(snapshot->a.type, &plan->a_type, &plan->a_element_size) ||
      !type_info(snapshot->b.type, &plan->b_type, &plan->b_element_size) ||
      !type_info(snapshot->c.type, &plan->c_type, &plan->c_element_size) ||
      !type_info(snapshot->d.type, &plan->d_type, &plan->d_element_size))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
build_plan(const nvk_cublaslt_matmul_snapshot *snapshot,
           struct LtGemmPlan *plan)
{
  bool transpose_a;
  bool transpose_b;
  uint64_t a_m;
  uint64_t a_k;
  uint64_t b_k;
  uint64_t b_n;
  uint64_t output_elements;
  uint64_t output_blocks;
  uint64_t bias_elements = 0;
  int grid_limit = 0;
  CUdevice device = 0;
  CUresult driver_result;

  if (!snapshot || !plan)
    return CUBLAS_STATUS_INVALID_VALUE;
  memset(plan, 0, sizeof(*plan));
  plan->snapshot = *snapshot;

  cublasStatus_t status = configure_matrix_types(snapshot, plan);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  if (snapshot->alpha_batch_stride != 0 &&
      snapshot->pointer_mode != CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (snapshot->epilogue != CUBLASLT_EPILOGUE_DEFAULT &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_RELU &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_BIAS &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_RELU_BIAS &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_GELU &&
      snapshot->epilogue != CUBLASLT_EPILOGUE_GELU_BIAS)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if ((snapshot->transa != CUBLAS_OP_N &&
       snapshot->transa != CUBLAS_OP_T &&
       snapshot->transa != CUBLAS_OP_C) ||
      (snapshot->transb != CUBLAS_OP_N &&
       snapshot->transb != CUBLAS_OP_T &&
       snapshot->transb != CUBLAS_OP_C))
    return CUBLAS_STATUS_INVALID_VALUE;

  if ((snapshot->transa == CUBLAS_OP_C ||
       snapshot->transb == CUBLAS_OP_C) &&
      (snapshot->a.order != snapshot->b.order ||
       snapshot->a.order != snapshot->c.order ||
       snapshot->a.order != snapshot->d.order))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  if (snapshot->a.rows == 0 || snapshot->a.cols == 0 ||
      snapshot->b.rows == 0 || snapshot->b.cols == 0 ||
      snapshot->c.rows == 0 || snapshot->c.cols == 0 ||
      snapshot->d.rows == 0 || snapshot->d.cols == 0 ||
      snapshot->d.batch_count <= 0 ||
      snapshot->c.batch_count != snapshot->d.batch_count ||
      snapshot->c.order != snapshot->d.order ||
      snapshot->c.rows != snapshot->d.rows ||
      snapshot->c.cols != snapshot->d.cols)
    return CUBLAS_STATUS_INVALID_VALUE;

  transpose_a = snapshot->transa != CUBLAS_OP_N;
  transpose_b = snapshot->transb != CUBLAS_OP_N;
  a_m = transpose_a ? snapshot->a.cols : snapshot->a.rows;
  a_k = transpose_a ? snapshot->a.rows : snapshot->a.cols;
  b_k = transpose_b ? snapshot->b.cols : snapshot->b.rows;
  b_n = transpose_b ? snapshot->b.rows : snapshot->b.cols;
  if (a_k != b_k || snapshot->d.rows != a_m || snapshot->d.cols != b_n ||
      !convert_dimension(a_m, &plan->m) ||
      !convert_dimension(b_n, &plan->n) ||
      !convert_dimension(a_k, &plan->k))
    return CUBLAS_STATUS_INVALID_VALUE;
  plan->batch_count = (uint32_t)snapshot->d.batch_count;
  plan->read_bias = snapshot->epilogue == CUBLASLT_EPILOGUE_BIAS ||
                    snapshot->epilogue == CUBLASLT_EPILOGUE_RELU_BIAS ||
                    snapshot->epilogue == CUBLASLT_EPILOGUE_GELU_BIAS;
  if (plan->read_bias) {
    cudaDataType bias_data_type = (cudaDataType)snapshot->bias_data_type;
    if (snapshot->bias_data_type == -1) {
      bias_data_type = snapshot->d.type;
      if (plan->fp8 && snapshot->d.type == CUDA_R_32F)
        bias_data_type = CUDA_R_16BF;
    }
    uint64_t bias_batch_prefix;
    if (!snapshot->bias_pointer)
      return CUBLAS_STATUS_INVALID_VALUE;
    if (!plan->fp8 &&
        (bias_data_type == CUDA_R_8F_E4M3 ||
         bias_data_type == CUDA_R_8F_E5M2))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    if (plan->fp8) {
      if (!fp8_bias_type_allowed(snapshot, bias_data_type) ||
          snapshot->d.order != CUBLASLT_ORDER_COL)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }
    if (!type_info(bias_data_type, &plan->bias_type,
                   &plan->bias_element_size))
      return CUBLAS_STATUS_NOT_SUPPORTED;
    plan->bias_batch_stride = (uint64_t)snapshot->bias_batch_stride;
    if (!checked_mul_u64((uint64_t)(plan->batch_count - 1u),
                         plan->bias_batch_stride, &bias_batch_prefix) ||
        !checked_add_u64(bias_batch_prefix, plan->m, &bias_elements) ||
        !checked_bytes(bias_elements, plan->bias_element_size,
                       &plan->bias_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  }

  plan->read_inputs = plan->k != 0;
  plan->output_elements = (uint64_t)plan->m * plan->n;
  if (!checked_mul_u64(plan->output_elements, plan->batch_count,
                       &output_elements))
    return CUBLAS_STATUS_INVALID_VALUE;
  plan->output_elements = output_elements;

  if (!plan->packed &&
      (!logical_strides(&snapshot->a, transpose_a, false,
                        &plan->a_row_stride, &plan->a_col_stride) ||
       !logical_strides(&snapshot->b, transpose_b, false,
                        &plan->b_row_stride, &plan->b_col_stride) ||
       !logical_strides(&snapshot->c, false, true,
                        &plan->c_row_stride, &plan->c_col_stride) ||
       !logical_strides(&snapshot->d, false, false,
                        &plan->d_row_stride, &plan->d_col_stride)))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (!layout_batch_stride(&snapshot->a, plan->batch_count, true,
                           &plan->a_batch_stride) ||
      !layout_batch_stride(&snapshot->b, plan->batch_count, true,
                           &plan->b_batch_stride) ||
      !layout_batch_stride(&snapshot->c, plan->batch_count, false,
                           &plan->c_batch_stride) ||
      !layout_batch_stride(&snapshot->d, plan->batch_count, false,
                           &plan->d_batch_stride))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->integer &&
      (((uint64_t)snapshot->a.ld | (uint64_t)snapshot->b.ld |
        (uint64_t)snapshot->c.ld) & 3u) != 0)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (plan->integer && plan->batch_count > 1 &&
      ((plan->a_batch_stride | plan->b_batch_stride) & 3u) != 0)
    return CUBLAS_STATUS_INVALID_VALUE;
  if (snapshot->pointer_mode >= CUBLASLT_POINTER_MODE_DEVICE_VECTOR &&
      !batched_span_bytes(plan->m, plan->batch_count,
                          (uint64_t)snapshot->alpha_batch_stride,
                          sizeof(int32_t), &plan->alpha_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->batch_count > 1 && plan->d_batch_stride == 0)
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->packed) {
    if (!nvk_cublaslt_packed_span(&snapshot->a, &plan->a_matrix_span) ||
        !nvk_cublaslt_packed_span(&snapshot->b, &plan->b_matrix_span) ||
        !nvk_cublaslt_packed_span(&snapshot->c, &plan->c_matrix_span) ||
        !nvk_cublaslt_packed_span(&snapshot->d, &plan->d_matrix_span))
      return CUBLAS_STATUS_INVALID_VALUE;
  } else if (!matrix_span_elements(plan->m, plan->k, plan->a_row_stride,
                                    plan->a_col_stride, &plan->a_matrix_span) ||
             !matrix_span_elements(plan->k, plan->n, plan->b_row_stride,
                                    plan->b_col_stride, &plan->b_matrix_span) ||
             !matrix_span_elements(plan->m, plan->n, plan->c_row_stride,
                                    plan->c_col_stride, &plan->c_matrix_span) ||
             !matrix_span_elements(plan->m, plan->n, plan->d_row_stride,
                                    plan->d_col_stride, &plan->d_matrix_span)) {
    return CUBLAS_STATUS_INVALID_VALUE;
  }

  if (!batched_span_bytes(plan->a_matrix_span, plan->batch_count,
                          plan->a_batch_stride, plan->a_element_size,
                          &plan->a_bytes) ||
      !batched_span_bytes(plan->b_matrix_span, plan->batch_count,
                          plan->b_batch_stride, plan->b_element_size,
                          &plan->b_bytes) ||
      !batched_span_bytes(plan->c_matrix_span, plan->batch_count,
                          plan->c_batch_stride, plan->c_element_size,
                          &plan->c_bytes) ||
      !batched_span_bytes(plan->d_matrix_span, plan->batch_count,
                          plan->d_batch_stride, plan->d_element_size,
                          &plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  /* Check active row/column spans, allowing batches interleaved through
   * padding when their actual output elements remain disjoint. */
  if (output_batches_overlap(plan))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->output_elements == 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  output_blocks = plan->output_elements / CUBLASLT_GEMM_BLOCK_SIZE +
                  (plan->output_elements % CUBLASLT_GEMM_BLOCK_SIZE != 0);
  driver_result = cuCtxGetDevice(&device);
  if (driver_result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(driver_result);
  driver_result = cuDeviceGetAttribute(&grid_limit,
                                      CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                      device);
  if (driver_result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(driver_result);
  if (grid_limit <= 0 || (!plan->layout_kernel && output_blocks > (uint32_t)grid_limit))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  plan->grid_x = output_blocks > (uint32_t)grid_limit
      ? (uint32_t)grid_limit : (uint32_t)output_blocks;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_workspace(void *workspace, size_t workspace_size)
{
  if (workspace_size == 0)
    return CUBLAS_STATUS_SUCCESS;
  if (!workspace || !aligned_pointer(workspace, 256u) ||
      !device_range_contains((CUdeviceptr)(uintptr_t)workspace,
                             workspace_size))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_addresses(const struct LtGemmPlan *plan,
                   const void *a_pointer,
                   const void *b_pointer,
                   const void *c_pointer,
                   const void *bias_pointer,
                   void *d_pointer,
                   bool in_place)
{
  CUdeviceptr a = (CUdeviceptr)(uintptr_t)a_pointer;
  CUdeviceptr b = (CUdeviceptr)(uintptr_t)b_pointer;
  CUdeviceptr c = (CUdeviceptr)(uintptr_t)c_pointer;
  CUdeviceptr bias = (CUdeviceptr)(uintptr_t)bias_pointer;
  CUdeviceptr d = (CUdeviceptr)(uintptr_t)d_pointer;

  if (!plan || !d_pointer ||
      !aligned_pointer(d_pointer, plan->integer ? 4u : plan->d_element_size) ||
      !device_range_contains(d, plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->read_inputs) {
    if (!aligned_pointer(a_pointer, plan->integer ? 4u : plan->a_element_size) ||
        !aligned_pointer(b_pointer, plan->integer ? 4u : plan->b_element_size) ||
        !device_range_contains(a, plan->a_bytes) ||
        !device_range_contains(b, plan->b_bytes) ||
        ranges_overlap(a, plan->a_bytes, d, plan->d_bytes) ||
        ranges_overlap(b, plan->b_bytes, d, plan->d_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  }

  if (c_pointer && !in_place &&
      ranges_overlap(c, plan->c_bytes, d, plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (plan->read_c) {
    if (!c_pointer ||
        !aligned_pointer(c_pointer, plan->integer ? 4u : plan->c_element_size) ||
        !device_range_contains(c, plan->c_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
    if (in_place) {
      if (c != d || plan->c_bytes != plan->d_bytes)
        return CUBLAS_STATUS_INVALID_VALUE;
    }
  } else if (in_place && plan->c_bytes != plan->d_bytes) {
    /* In-place layout identity remains required even when beta is zero. */
    return CUBLAS_STATUS_INVALID_VALUE;
  }

  if (plan->read_bias &&
      (!bias_pointer ||
       !aligned_pointer(bias_pointer, plan->bias_element_size) ||
       !device_range_contains(bias, plan->bias_bytes) ||
       ranges_overlap(bias, plan->bias_bytes, d, plan->d_bytes)))
    return CUBLAS_STATUS_INVALID_VALUE;

  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
set_integer_scales(struct LtGemmPlan *plan, const void *alpha, const void *beta,
                   nvk_cublaslt_gemm_i8_params *params)
{
  const cublasLtPointerMode_t mode = plan->snapshot.pointer_mode;
  if (mode == CUBLASLT_POINTER_MODE_HOST) {
    memcpy(&params->alpha, alpha, sizeof(params->alpha));
  } else {
    params->device_alpha = (CUdeviceptr)(uintptr_t)alpha;
    const size_t alpha_bytes = plan->alpha_bytes ? plan->alpha_bytes : sizeof(int32_t);
    if (!aligned_pointer(alpha, sizeof(int32_t)) ||
        !device_range_contains(params->device_alpha, alpha_bytes) ||
        ranges_overlap(params->device_alpha, alpha_bytes, params->d, plan->d_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  }
  if (mode == CUBLASLT_POINTER_MODE_DEVICE || mode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR) {
    params->device_beta = (CUdeviceptr)(uintptr_t)beta;
    const size_t beta_bytes = mode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR
        ? plan->alpha_bytes : sizeof(int32_t);
    if (!aligned_pointer(beta, sizeof(int32_t)) ||
        !device_range_contains(params->device_beta, beta_bytes) ||
        ranges_overlap(params->device_beta, beta_bytes, params->d, plan->d_bytes))
      return CUBLAS_STATUS_INVALID_VALUE;
  } else if (mode != CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO) {
    memcpy(&params->beta, beta, sizeof(params->beta));
  }
  params->alpha_vector = mode >= CUBLASLT_POINTER_MODE_DEVICE_VECTOR;
  params->alpha_batch_stride = (uint64_t)plan->snapshot.alpha_batch_stride;
  const uint32_t mask = plan->snapshot.scale_type == CUDA_R_32F ? UINT32_MAX >> 1 : UINT32_MAX;
  plan->read_inputs = plan->k != 0 &&
                      (params->device_alpha || (params->alpha & mask) != 0);
  plan->read_c = params->device_beta || (params->beta & mask) != 0;
  return CUBLAS_STATUS_SUCCESS;
}

static bool
find_kernel_path(char *path, size_t capacity, const char *fixture, const char *override_env)
{
  const char *override = getenv(override_env);
  if (override && *override) {
    int length = snprintf(path, capacity, "%s", override);
    return length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0;
  }

  Dl_info info;
  char library_path[PATH_MAX];
  if (dladdr((const void *)(uintptr_t)cublasLtMatmul, &info) == 0 ||
      !info.dli_fname || strlen(info.dli_fname) >= sizeof(library_path))
    return false;
  memcpy(library_path, info.dli_fname, strlen(info.dli_fname) + 1u);
  char *slash = strrchr(library_path, '/');
  if (!slash)
    return false;
  *slash = '\0';

  static const char *const directories[] = {
      "../kernels", "../cuda/kernels", "kernels", "../share/nvk-cuda/kernels"};
  for (size_t index = 0;
       index < sizeof(directories) / sizeof(directories[0]); ++index) {
    int length = snprintf(path, capacity,
                          "%s/%s/%s.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
                          library_path, directories[index], fixture);
    if (length >= 0 && (size_t)length < capacity && access(path, R_OK) == 0)
      return true;
  }
  return false;
}

static void unlock_mutex_cleanup(pthread_mutex_t **mutex)
{
  if (mutex && *mutex)
    (void)pthread_mutex_unlock(*mutex);
}

void nvk_cublaslt_release_handle_cleanup(struct cublasLtContext **state)
{
  if (state && *state) {
    nvk_cublaslt_release_handle(*state);
    *state = NULL;
  }
}

cublasStatus_t
nvk_cublaslt_ensure_kernel(struct cublasLtContext *state, struct nvk_cublaslt_kernel *kernel,
                            const char *fixture, const char *override_env, const char *entry,
                            CUfunction *function_out)
{
  char path[PATH_MAX];
  CUmodule module = NULL;
  CUfunction function = NULL;
  CUresult result;

  if (!state || !function_out)
    return CUBLAS_STATUS_INVALID_VALUE;
  pthread_mutex_t *kernel_mutex __attribute__((cleanup(unlock_mutex_cleanup))) =
      NULL;
  if (pthread_mutex_lock(&state->kernel_mutex) != 0)
    return CUBLAS_STATUS_INTERNAL_ERROR;
  kernel_mutex = &state->kernel_mutex;
  if (kernel->module && kernel->function) {
    *function_out = kernel->function;
    return CUBLAS_STATUS_SUCCESS;
  }
  if (kernel->module || kernel->function) {
    if (kernel->module) {
      result = cuModuleUnload(kernel->module);
      if (result != CUDA_SUCCESS)
        return nvk_cublaslt_map_driver_error(result);
    }
    kernel->module = NULL;
    kernel->function = NULL;
  }
  if (!find_kernel_path(path, sizeof(path), fixture, override_env))
    return CUBLAS_STATUS_NOT_SUPPORTED;

  result = cuModuleLoad(&module, path);
  if (result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(result);
  result = cuModuleGetFunction(&function, module, entry);
  if (result != CUDA_SUCCESS) {
    CUresult unload_result = cuModuleUnload(module);
    if (unload_result != CUDA_SUCCESS) {
      kernel->module = module;
      kernel->function = NULL;
      return nvk_cublaslt_map_driver_error(unload_result);
    }
    return nvk_cublaslt_map_driver_error(result);
  }
  kernel->module = module;
  kernel->function = function;
  *function_out = function;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_alignment_preference(const nvk_cublaslt_matmul_snapshot *snapshot,
                              const struct LtGemmPlan *plan)
{
  if (snapshot->min_alignment_a_bytes < (plan->integer ? 4u : plan->a_element_size) ||
      snapshot->min_alignment_b_bytes < (plan->integer ? 4u : plan->b_element_size) ||
      snapshot->min_alignment_c_bytes < (plan->integer ? 4u : plan->c_element_size) ||
      snapshot->min_alignment_d_bytes < (plan->integer ? 4u : plan->d_element_size))
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
prepare_snapshot(cublasLtHandle_t handle,
                 cublasLtMatmulDesc_t operation,
                 cublasLtMatrixLayout_t a,
                 cublasLtMatrixLayout_t b,
                 cublasLtMatrixLayout_t c,
                 cublasLtMatrixLayout_t d,
                 cublasLtMatmulPreference_t preference,
                 nvk_cublaslt_matmul_snapshot *snapshot,
                 struct LtGemmPlan *plan,
                 struct cublasLtContext **state_lease)
{
  if (!state_lease)
    return CUBLAS_STATUS_INVALID_VALUE;
  *state_lease = NULL;
  if (!c)
    c = d;
  cublasStatus_t status = nvk_cublaslt_snapshot_matmul(
      handle, operation, a, b, c, d, preference, snapshot, state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = build_plan(snapshot, plan);
  if (status != CUBLAS_STATUS_SUCCESS) {
    nvk_cublaslt_release_handle(*state_lease);
    *state_lease = NULL;
  }
  return status;
}

static cublasStatus_t
query_waves_count(const struct LtGemmPlan *plan, float *waves_count)
{
  CUdevice device = 0;
  int multiprocessor_count = 0;
  CUresult result = cuCtxGetDevice(&device);
  if (result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(result);
  result = cuDeviceGetAttribute(&multiprocessor_count,
                                CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, device);
  if (result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(result);
  if (multiprocessor_count <= 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  *waves_count = (float)plan->grid_x / (float)multiprocessor_count;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoCheck(cublasLtHandle_t lightHandle,
                       cublasLtMatmulDesc_t operationDesc,
                       cublasLtMatrixLayout_t Adesc,
                       cublasLtMatrixLayout_t Bdesc,
                       cublasLtMatrixLayout_t Cdesc,
                       cublasLtMatrixLayout_t Ddesc,
                       const cublasLtMatmulAlgo_t *algo,
                       cublasLtMatmulHeuristicResult_t *result)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(nvk_cublaslt_release_handle_cleanup))) = NULL;

  if (!algo || !result)
    return CUBLAS_STATUS_INVALID_VALUE;

  cublasStatus_t status = prepare_snapshot(
      lightHandle, operationDesc, Adesc, Bdesc, Cdesc, Ddesc,
      NULL, &snapshot, &plan, &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = nvk_cublaslt_check_algorithm(algo, nvk_cublaslt_snapshot_types(&snapshot));
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  float waves_count;
  status = query_waves_count(&plan, &waves_count);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  /* The caller may pass &result->algo. That field is never an output. */
  result->workspaceSize = 0;
  result->state = CUBLAS_STATUS_SUCCESS;
  result->wavesCount = waves_count;
  memset(result->reserved, 0, sizeof(result->reserved));
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t lightHandle,
                               cublasLtMatmulDesc_t operationDesc,
                               cublasLtMatrixLayout_t Adesc,
                               cublasLtMatrixLayout_t Bdesc,
                               cublasLtMatrixLayout_t Cdesc,
                               cublasLtMatrixLayout_t Ddesc,
                               cublasLtMatmulPreference_t preference,
                               int requestedAlgoCount,
                               cublasLtMatmulHeuristicResult_t heuristicResultsArray[],
                               int *returnAlgoCount)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(nvk_cublaslt_release_handle_cleanup))) = NULL;
  cublasStatus_t status;

  if (returnAlgoCount)
    *returnAlgoCount = 0;
  if (requestedAlgoCount <= 0 || !heuristicResultsArray || !returnAlgoCount)
    return CUBLAS_STATUS_INVALID_VALUE;

  status = prepare_snapshot(lightHandle, operationDesc, Adesc, Bdesc, Cdesc,
                            Ddesc, preference, &snapshot, &plan,
                            &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = validate_alignment_preference(&snapshot, &plan);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  float waves_count;
  status = query_waves_count(&plan, &waves_count);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  if (snapshot.max_waves_count > 0.0f &&
      waves_count > snapshot.max_waves_count)
    return CUBLAS_STATUS_NOT_SUPPORTED;

  memset(&heuristicResultsArray[0], 0,
         sizeof(heuristicResultsArray[0]));
  nvk_cublaslt_initialize_algorithm(
      &heuristicResultsArray[0].algo, nvk_cublaslt_snapshot_types(&snapshot),
      plan.integer ? NVK_CUBLASLT_ALGO_INT8 :
      plan.fp8 ? NVK_CUBLASLT_ALGO_FP8 : NVK_CUBLASLT_ALGO_FLOAT);
  heuristicResultsArray[0].workspaceSize = 0;
  heuristicResultsArray[0].state = CUBLAS_STATUS_SUCCESS;
  heuristicResultsArray[0].wavesCount = waves_count;
  *returnAlgoCount = 1;
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
nvk_cublaslt_validate_stream(cudaStream_t stream, CUcontext context)
{
  if (!stream)
    return CUBLAS_STATUS_SUCCESS;
  unsigned int flags;
  CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
  if (result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(result);
  CUcontext stream_context = NULL;
  result = cuStreamGetCtx((CUstream)stream, &stream_context);
  if (result != CUDA_SUCCESS)
    return nvk_cublaslt_map_driver_error(result);
  return stream_context == context ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_INVALID_VALUE;
}

static nvk_cublaslt_matrix_layout
integer_layout(CUdeviceptr base, const nvk_cublaslt_matrix_snapshot *snapshot,
               uint64_t batch_stride, cublasOperation_t op, uint32_t type)
{
  return (nvk_cublaslt_matrix_layout){
      .base = base, .ld = (uint64_t)snapshot->ld, .batch_stride = batch_stride,
      .type = type, .order = (uint32_t)snapshot->order, .transpose = op != CUBLAS_OP_N,
  };
}

static nvk_cublaslt_matrix_layout
fp8_layout(CUdeviceptr base, const nvk_cublaslt_matrix_snapshot *snapshot,
           uint64_t batch_stride, cublasOperation_t op, uint32_t type)
{
  return (nvk_cublaslt_matrix_layout){
      .base = base,
      .ld = (uint64_t)snapshot->ld,
      .batch_stride = batch_stride,
      .type = type,
      .order = (uint32_t)snapshot->order,
      .transpose = op != CUBLAS_OP_N,
  };
}

static cublasStatus_t
validate_fp8_scale_pointer(const struct LtGemmPlan *plan, const void *pointer,
                           CUdeviceptr d_pointer)
{
  if (!pointer)
    return CUBLAS_STATUS_SUCCESS;
  const CUdeviceptr address = (CUdeviceptr)(uintptr_t)pointer;
  if (!aligned_pointer(pointer, sizeof(float)) ||
      !device_range_contains(address, sizeof(float)))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (ranges_overlap(address, sizeof(float), d_pointer, plan->d_bytes))
    return CUBLAS_STATUS_INVALID_VALUE;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
launch_fp8(struct cublasLtContext *handle, const struct LtGemmPlan *plan,
           CUdeviceptr a, CUdeviceptr b, CUdeviceptr c, CUdeviceptr d,
           float alpha, float beta, cudaStream_t stream)
{
  const nvk_cublaslt_matmul_snapshot *s = &plan->snapshot;
  nvk_cublaslt_gemm_fp8_params params = {
      .a = fp8_layout(a, &s->a, plan->a_batch_stride, s->transa, plan->a_type),
      .b = fp8_layout(b, &s->b, plan->b_batch_stride, s->transb, plan->b_type),
      .c = fp8_layout(c, &s->c, plan->c_batch_stride, CUBLAS_OP_N, plan->c_type),
      .d = fp8_layout(d, &s->d, plan->d_batch_stride, CUBLAS_OP_N, plan->d_type),
      .scale_a = (uint64_t)(uintptr_t)s->a_scale_pointer,
      .scale_b = (uint64_t)(uintptr_t)s->b_scale_pointer,
      .m = plan->m,
      .n = plan->n,
      .k = plan->k,
      .batch_count = plan->batch_count,
      .alpha = alpha,
      .beta = beta,
  };
  if (plan->read_bias) {
    nvk_cublaslt_gemm_fp8_bias_params bias_params = {
        .base = params,
        .bias = (uint64_t)(uintptr_t)s->bias_pointer,
        .bias_batch_stride = plan->bias_batch_stride,
        .bias_type = plan->bias_type,
        .reserved = 0,
    };
    CUfunction function = NULL;
    cublasStatus_t status = nvk_cublaslt_ensure_kernel(
        handle, &handle->gemm_fp8_bias, "cublaslt/gemm_fp8",
        CUBLASLT_GEMM_FP8_CUBIN_ENV, CUBLASLT_GEMM_FP8_BIAS_KERNEL_NAME,
        &function);
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
    void *arguments[] = {&bias_params};
    return nvk_cublaslt_map_driver_error(cuLaunchKernel(
        function, plan->grid_x, 1, 1, CUBLASLT_GEMM_BLOCK_SIZE, 1, 1, 0,
        (CUstream)stream, arguments, NULL));
  }

  CUfunction function = NULL;
  cublasStatus_t status = nvk_cublaslt_ensure_kernel(
      handle, &handle->gemm_fp8, "cublaslt/gemm_fp8",
      CUBLASLT_GEMM_FP8_CUBIN_ENV, CUBLASLT_GEMM_FP8_KERNEL_NAME,
      &function);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  void *arguments[] = {&params};
  return nvk_cublaslt_map_driver_error(cuLaunchKernel(
      function, plan->grid_x, 1, 1, CUBLASLT_GEMM_BLOCK_SIZE, 1, 1, 0,
      (CUstream)stream, arguments, NULL));
}

static cublasStatus_t
launch_integer_layout(struct cublasLtContext *handle, const struct LtGemmPlan *plan,
                      const nvk_cublaslt_gemm_i8_params *scales, cudaStream_t stream)
{
  const nvk_cublaslt_matmul_snapshot *s = &plan->snapshot;
  const uint32_t output_type = s->d.type == CUDA_R_8I ? NVK_LT_TYPE_I8 : NVK_LT_TYPE_I32;
  nvk_cublaslt_gemm_i8_layout_params params = {
      .a = integer_layout(scales->a, &s->a, plan->a_batch_stride, s->transa, NVK_LT_TYPE_I8),
      .b = integer_layout(scales->b, &s->b, plan->b_batch_stride, s->transb, NVK_LT_TYPE_I8),
      .c = integer_layout(scales->c, &s->c, plan->c_batch_stride, CUBLAS_OP_N, output_type),
      .d = integer_layout(scales->d, &s->d, plan->d_batch_stride, CUBLAS_OP_N, output_type),
      .device_alpha = scales->device_alpha, .device_beta = scales->device_beta,
      .alpha_batch_stride = scales->alpha_batch_stride,
      .m = plan->m, .n = plan->n, .k = plan->k, .batch_count = plan->batch_count,
      .alpha = scales->alpha, .beta = scales->beta, .alpha_vector = scales->alpha_vector,
      .beta_vector = s->pointer_mode == CUBLASLT_POINTER_MODE_DEVICE_VECTOR,
  };
  CUfunction function = NULL;
  cublasStatus_t status = nvk_cublaslt_ensure_kernel(
      handle, &handle->gemm_i8_layout, "cublaslt/gemm_i8_layout",
      CUBLASLT_GEMM_I8_LAYOUT_CUBIN_ENV, CUBLASLT_GEMM_I8_LAYOUT_KERNEL_NAME, &function);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  void *arguments[] = {&params};
  return nvk_cublaslt_map_driver_error(cuLaunchKernel(
      function, plan->grid_x, 1, 1, CUBLASLT_GEMM_BLOCK_SIZE, 1, 1, 0,
      (CUstream)stream, arguments, NULL));
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmul(cublasLtHandle_t lightHandle,
               cublasLtMatmulDesc_t computeDesc,
               const void *alpha,
               const void *A,
               cublasLtMatrixLayout_t Adesc,
               const void *B,
               cublasLtMatrixLayout_t Bdesc,
               const void *beta,
               const void *C,
               cublasLtMatrixLayout_t Cdesc,
               void *D,
               cublasLtMatrixLayout_t Ddesc,
               const cublasLtMatmulAlgo_t *algo,
               void *workspace,
               size_t workspaceSizeInBytes,
               cudaStream_t stream)
{
  nvk_cublaslt_matmul_snapshot snapshot;
  struct LtGemmPlan plan;
  struct cublasLtContext *state_lease
      __attribute__((cleanup(nvk_cublaslt_release_handle_cleanup))) = NULL;
  nvk_cublaslt_gemm_params parameters;
  nvk_cublaslt_gemm_i8_params integer_parameters = {0};
  void *kernel_parameters[1];
  CUfunction function = NULL;
  CUdeviceptr a_pointer = (CUdeviceptr)(uintptr_t)A;
  CUdeviceptr b_pointer = (CUdeviceptr)(uintptr_t)B;
  CUdeviceptr c_pointer = (CUdeviceptr)(uintptr_t)C;
  CUdeviceptr d_pointer = (CUdeviceptr)(uintptr_t)D;
  cublasLtMatrixLayout_t effective_Cdesc = Cdesc ? Cdesc : Ddesc;
  cublasStatus_t status;
  CUresult driver_result;
  float alpha_value = 0.0f;
  float beta_value = 0.0f;

  if (!alpha)
    return CUBLAS_STATUS_INVALID_VALUE;

  status = prepare_snapshot(lightHandle, computeDesc, Adesc, Bdesc, Cdesc,
                            Ddesc, NULL, &snapshot, &plan, &state_lease);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  if (!beta && snapshot.pointer_mode != CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO)
    return CUBLAS_STATUS_INVALID_VALUE;

  if (algo) {
    status = nvk_cublaslt_check_algorithm(algo, nvk_cublaslt_snapshot_types(&snapshot));
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
  }

  status = nvk_cublaslt_validate_stream(stream, snapshot.context);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  if (plan.integer) {
    integer_parameters = (nvk_cublaslt_gemm_i8_params){
        .a = a_pointer, .b = b_pointer, .c = c_pointer, .d = d_pointer,
        .a_row = plan.a_row_stride, .a_inner = plan.a_col_stride,
        .a_batch = plan.a_batch_stride,
        .b_inner = plan.b_row_stride, .b_column = plan.b_col_stride,
        .b_batch = plan.b_batch_stride,
        .c_row = plan.c_row_stride, .c_column = plan.c_col_stride,
        .c_batch = plan.c_batch_stride,
        .d_row = plan.d_row_stride, .d_column = plan.d_col_stride,
        .d_batch = plan.d_batch_stride,
        .m = plan.m, .n = plan.n, .k = plan.k, .batch_count = plan.batch_count,
    };
    status = set_integer_scales(&plan, alpha, beta, &integer_parameters);
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
  } else {
    memcpy(&alpha_value, alpha, sizeof(alpha_value));
    memcpy(&beta_value, beta, sizeof(beta_value));
    plan.read_inputs = plan.k != 0 && alpha_value != 0.0f;
    plan.read_c = beta_value != 0.0f;
  }

  if (plan.fp8) {
    status = validate_fp8_scale_pointer(&plan, snapshot.a_scale_pointer,
                                        d_pointer);
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
    status = validate_fp8_scale_pointer(&plan, snapshot.b_scale_pointer,
                                        d_pointer);
    if (status != CUBLAS_STATUS_SUCCESS)
      return status;
  }

  if (c_pointer == d_pointer && effective_Cdesc != Ddesc)
    return CUBLAS_STATUS_INVALID_VALUE;
  bool in_place = c_pointer == d_pointer;
  status = validate_addresses(&plan, A, B, C, snapshot.bias_pointer, D,
                              in_place);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  status = validate_workspace(workspace, workspaceSizeInBytes);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  if (plan.fp8)
    return launch_fp8(state_lease, &plan, a_pointer, b_pointer, c_pointer,
                      d_pointer, alpha_value, beta_value, stream);

  if (plan.layout_kernel)
    return launch_integer_layout(state_lease, &plan, &integer_parameters, stream);

  status = nvk_cublaslt_ensure_kernel(
      state_lease, plan.integer ? &state_lease->gemm_i8 : &state_lease->gemm,
      plan.integer ? "cublas/gemm_i8" : "cublaslt/gemm",
      plan.integer ? CUBLASLT_GEMM_I8_CUBIN_ENV : CUBLASLT_GEMM_CUBIN_ENV,
      plan.integer ? CUBLASLT_GEMM_I8_KERNEL_NAME : CUBLASLT_GEMM_KERNEL_NAME,
      &function);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;

  if (plan.integer) {
    kernel_parameters[0] = &integer_parameters;
  } else {
    memset(&parameters, 0, sizeof(parameters));
    parameters.a = (uint64_t)a_pointer;
    parameters.b = (uint64_t)b_pointer;
    parameters.c = (uint64_t)c_pointer;
    parameters.d = (uint64_t)d_pointer;
    parameters.m = plan.m;
    parameters.n = plan.n;
    parameters.k = plan.k;
    parameters.batch_count = plan.batch_count;
    parameters.a_type = plan.a_type;
    parameters.b_type = plan.b_type;
    parameters.c_type = plan.c_type;
    parameters.d_type = plan.d_type;
    parameters.a_row_stride = plan.a_row_stride;
    parameters.a_col_stride = plan.a_col_stride;
    parameters.a_batch_stride = plan.a_batch_stride;
    parameters.b_row_stride = plan.b_row_stride;
    parameters.b_col_stride = plan.b_col_stride;
    parameters.b_batch_stride = plan.b_batch_stride;
    parameters.c_row_stride = plan.c_row_stride;
    parameters.c_col_stride = plan.c_col_stride;
    parameters.c_batch_stride = plan.c_batch_stride;
    parameters.d_row_stride = plan.d_row_stride;
    parameters.d_col_stride = plan.d_col_stride;
    parameters.d_batch_stride = plan.d_batch_stride;
    parameters.alpha = alpha_value;
    parameters.beta = beta_value;
    parameters.bias = (uint64_t)(uintptr_t)snapshot.bias_pointer;
    parameters.bias_batch_stride = plan.bias_batch_stride;
    parameters.bias_type = plan.bias_type;
    parameters.epilogue = (uint32_t)snapshot.epilogue;
    kernel_parameters[0] = &parameters;
  }

  driver_result = cuLaunchKernel(function, plan.grid_x, 1, 1,
                                 CUBLASLT_GEMM_BLOCK_SIZE, 1, 1, 0,
                                 (CUstream)stream, kernel_parameters, NULL);
  return nvk_cublaslt_map_driver_error(driver_result);
}
