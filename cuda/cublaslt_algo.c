#include "cublaslt_internal.h"

#include <limits.h>
#include <string.h>

#define CUBLASLT_ALGORITHM_MAGIC UINT64_C(0x4e564b4c544d4d31)

struct LtAlgorithm {
  uint64_t magic;
  uint64_t id;
  uint32_t compute;
  uint32_t scale;
  uint16_t a, b, c, d;
  uint32_t tile;
  uint32_t split_k;
  uint32_t reduction;
  uint32_t swizzle;
  uint32_t custom_option;
  uint32_t stages;
  uint16_t inner_shape;
  uint16_t cluster_shape;
  uint32_t reserved;
};

_Static_assert(sizeof(struct LtAlgorithm) == sizeof(cublasLtMatmulAlgo_t),
               "serialized cuBLASLt algorithm size");
_Static_assert(offsetof(struct LtAlgorithm, compute) == 16,
               "legacy cuBLASLt algorithm header");
_Static_assert(offsetof(struct LtAlgorithm, split_k) == 36,
               "serialized cuBLASLt split-K offset");

enum nvk_cublaslt_algo_id
nvk_cublaslt_select_algorithm(struct nvk_cublaslt_gemm_types types) {
  if (types.c != types.d)
    return NVK_CUBLASLT_ALGO_NONE;

  if (types.compute == CUBLAS_COMPUTE_32F && types.scale == CUDA_R_32F &&
      (types.a == CUDA_R_8F_E4M3 || types.a == CUDA_R_8F_E5M2) &&
      (types.b == CUDA_R_8F_E4M3 || types.b == CUDA_R_8F_E5M2) &&
      (types.c == CUDA_R_32F || types.c == CUDA_R_16F ||
       types.c == CUDA_R_16BF))
    return NVK_CUBLASLT_ALGO_FP8;

  if (types.a != types.b)
    return NVK_CUBLASLT_ALGO_NONE;

  if (types.compute == CUBLAS_COMPUTE_32I ||
      types.compute == CUBLAS_COMPUTE_32I_PEDANTIC) {
    if (types.a == CUDA_R_8I &&
        ((types.scale == CUDA_R_32I && types.d == CUDA_R_32I) ||
         (types.scale == CUDA_R_32F && types.d == CUDA_R_8I)))
      return NVK_CUBLASLT_ALGO_INT8;
    return NVK_CUBLASLT_ALGO_NONE;
  }

  if (types.compute == CUBLAS_COMPUTE_32F && types.scale == CUDA_R_32F &&
      (types.a == CUDA_R_32F || types.a == CUDA_R_16F || types.a == CUDA_R_16BF) &&
      (types.d == types.a || types.d == CUDA_R_32F))
    return NVK_CUBLASLT_ALGO_FLOAT;
  return NVK_CUBLASLT_ALGO_NONE;
}

struct nvk_cublaslt_gemm_types
nvk_cublaslt_snapshot_types(const nvk_cublaslt_matmul_snapshot *s) {
  return (struct nvk_cublaslt_gemm_types){
      s->compute_type, s->scale_type, s->a.type, s->b.type, s->c.type, s->d.type};
}

bool
nvk_cublaslt_fp8_bias_input_pair_supported(cudaDataType a, cudaDataType b) {
  return (a == CUDA_R_8F_E4M3 &&
          (b == CUDA_R_8F_E4M3 || b == CUDA_R_8F_E5M2)) ||
         (a == CUDA_R_8F_E5M2 && b == CUDA_R_8F_E4M3);
}

static struct nvk_cublaslt_gemm_types
algorithm_types(const struct LtAlgorithm *algorithm) {
  return (struct nvk_cublaslt_gemm_types){
      (cublasComputeType_t)algorithm->compute, (cudaDataType)algorithm->scale,
      (cudaDataType)algorithm->a, (cudaDataType)algorithm->b,
      (cudaDataType)algorithm->c, (cudaDataType)algorithm->d};
}

static bool
decode_algorithm(const cublasLtMatmulAlgo_t *algo, struct LtAlgorithm *decoded) {
  if (!algo)
    return false;
  memcpy(decoded, algo, sizeof(*decoded));
  if (decoded->magic != CUBLASLT_ALGORITHM_MAGIC || decoded->reserved != 0 ||
      (decoded->id != NVK_CUBLASLT_ALGO_FLOAT &&
       decoded->id != NVK_CUBLASLT_ALGO_INT8 &&
       decoded->id != NVK_CUBLASLT_ALGO_FP8))
    return false;

  /* Older SDK heuristics stored only the magic and the kernel ID. */
  if (decoded->compute == 0) {
    if (decoded->scale || decoded->a || decoded->b || decoded->c || decoded->d)
      return false;
    if (decoded->split_k == 0)
      decoded->split_k = 1;
    return true;
  }
  return nvk_cublaslt_select_algorithm(algorithm_types(decoded)) == decoded->id;
}

void
nvk_cublaslt_initialize_algorithm(cublasLtMatmulAlgo_t *algo,
                                 struct nvk_cublaslt_gemm_types types,
                                 enum nvk_cublaslt_algo_id id) {
  const struct LtAlgorithm descriptor = {
      .magic = CUBLASLT_ALGORITHM_MAGIC, .id = id,
      .compute = types.compute, .scale = types.scale,
      .a = types.a, .b = types.b, .c = types.c, .d = types.d,
      .split_k = 1,
  };
  memcpy(algo, &descriptor, sizeof(descriptor));
}

cublasStatus_t
nvk_cublaslt_check_algorithm(const cublasLtMatmulAlgo_t *algo,
                            struct nvk_cublaslt_gemm_types types) {
  struct LtAlgorithm decoded;
  if (!decode_algorithm(algo, &decoded) ||
      decoded.id != nvk_cublaslt_select_algorithm(types))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (decoded.compute != 0 &&
      (decoded.compute != types.compute || decoded.scale != types.scale ||
       decoded.a != types.a || decoded.b != types.b ||
       decoded.c != types.c || decoded.d != types.d))
    return CUBLAS_STATUS_INVALID_VALUE;

  if (decoded.tile != CUBLASLT_MATMUL_TILE_UNDEFINED ||
      decoded.stages != CUBLASLT_MATMUL_STAGES_UNDEFINED ||
      decoded.split_k != 1 || decoded.reduction != CUBLASLT_REDUCTION_SCHEME_NONE ||
      decoded.swizzle != 0 || decoded.custom_option != 0 ||
      decoded.inner_shape != 0 || decoded.cluster_shape != 0)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t validate_query_handle(cublasLtHandle_t handle) {
  cublasStatus_t status = nvk_cublaslt_require_initialized();
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  CUcontext current = NULL;
  if (cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
    return CUBLAS_STATUS_NOT_INITIALIZED;
  NVK_CUBLASLT_REGISTRY_SCOPE();
  return nvk_cublaslt_validate_handle(handle, current, NULL);
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoGetIds(cublasLtHandle_t handle, cublasComputeType_t compute,
                       cudaDataType scale, cudaDataType a, cudaDataType b,
                       cudaDataType c, cudaDataType d, int requested_count,
                       int ids[], int *returned_count) {
  if (returned_count)
    *returned_count = 0;
  if (!ids || !returned_count || requested_count <= 0)
    return CUBLAS_STATUS_INVALID_VALUE;

  cublasStatus_t status = validate_query_handle(handle);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  const struct nvk_cublaslt_gemm_types types = {compute, scale, a, b, c, d};
  const enum nvk_cublaslt_algo_id id = nvk_cublaslt_select_algorithm(types);
  if (id != NVK_CUBLASLT_ALGO_NONE) {
    ids[0] = (int)id;
    *returned_count = 1;
  }
  return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoInit(cublasLtHandle_t handle, cublasComputeType_t compute,
                     cudaDataType scale, cudaDataType a, cudaDataType b,
                     cudaDataType c, cudaDataType d, int id,
                     cublasLtMatmulAlgo_t *algo) {
  if (!algo || (id != NVK_CUBLASLT_ALGO_FLOAT &&
                id != NVK_CUBLASLT_ALGO_INT8 &&
                id != NVK_CUBLASLT_ALGO_FP8))
    return CUBLAS_STATUS_INVALID_VALUE;
  cublasStatus_t status = validate_query_handle(handle);
  if (status != CUBLAS_STATUS_SUCCESS)
    return status;
  const struct nvk_cublaslt_gemm_types types = {compute, scale, a, b, c, d};
  if (nvk_cublaslt_select_algorithm(types) != (enum nvk_cublaslt_algo_id)id)
    return CUBLAS_STATUS_NOT_SUPPORTED;
  nvk_cublaslt_initialize_algorithm(algo, types, (enum nvk_cublaslt_algo_id)id);
  return CUBLAS_STATUS_SUCCESS;
}

static void *
config_field(struct LtAlgorithm *algo, cublasLtMatmulAlgoConfigAttributes_t attr,
             size_t *size) {
  *size = sizeof(uint32_t);
  switch (attr) {
  case CUBLASLT_ALGO_CONFIG_TILE_ID: return &algo->tile;
  case CUBLASLT_ALGO_CONFIG_SPLITK_NUM: return &algo->split_k;
  case CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME: return &algo->reduction;
  case CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING: return &algo->swizzle;
  case CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION: return &algo->custom_option;
  case CUBLASLT_ALGO_CONFIG_STAGES_ID: return &algo->stages;
  case CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID:
    *size = sizeof(algo->inner_shape);
    return &algo->inner_shape;
  case CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID:
    *size = sizeof(algo->cluster_shape);
    return &algo->cluster_shape;
  default: return NULL;
  }
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoConfigGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                   cublasLtMatmulAlgoConfigAttributes_t attr,
                                   void *buf, size_t size, size_t *size_written) {
  struct LtAlgorithm decoded;
  if (!decode_algorithm(algo, &decoded))
    return CUBLAS_STATUS_INVALID_VALUE;
  if (attr == CUBLASLT_ALGO_CONFIG_ID) {
    const int32_t id = (int32_t)decoded.id;
    return nvk_cublaslt_get_output(&id, sizeof(id), buf, size, size_written);
  }
  size_t field_size;
  const void *field = config_field(&decoded, attr, &field_size);
  if (!field)
    return CUBLAS_STATUS_INVALID_VALUE;
  return nvk_cublaslt_get_output(field, field_size, buf, size, size_written);
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoConfigSetAttribute(cublasLtMatmulAlgo_t *algo,
                                   cublasLtMatmulAlgoConfigAttributes_t attr,
                                   const void *buf, size_t size) {
  struct LtAlgorithm decoded;
  if (!buf || !decode_algorithm(algo, &decoded))
    return CUBLAS_STATUS_INVALID_VALUE;
  size_t field_size;
  void *field = config_field(&decoded, attr, &field_size);
  if (!field || size != field_size)
    return CUBLAS_STATUS_INVALID_VALUE;
  memcpy(field, buf, size);
  if (decoded.split_k == 0 || decoded.split_k > INT32_MAX || decoded.swizzle > 1)
    return CUBLAS_STATUS_INVALID_VALUE;

  /* Preserve the requested configuration for AlgoCheck and matmul to
   * evaluate. Unsupported tuning choices must never change execution. */
  memcpy(algo, &decoded, sizeof(decoded));
  return CUBLAS_STATUS_SUCCESS;
}

static uint32_t min_float_alignment(cudaDataType type) {
  if (type == CUDA_R_8F_E4M3 || type == CUDA_R_8F_E5M2)
    return 1u;
  return type == CUDA_R_16F || type == CUDA_R_16BF ? 2u : 4u;
}

cublasStatus_t CUBLASWINAPI
cublasLtMatmulAlgoCapGetAttribute(const cublasLtMatmulAlgo_t *algo,
                                cublasLtMatmulAlgoCapAttributes_t attr,
                                void *buf, size_t size, size_t *size_written) {
  struct LtAlgorithm decoded;
  if (!decode_algorithm(algo, &decoded))
    return CUBLAS_STATUS_INVALID_VALUE;
  const bool integer = decoded.id == NVK_CUBLASLT_ALGO_INT8;
  const bool fp8 = decoded.id == NVK_CUBLASLT_ALGO_FP8;
  const struct nvk_cublaslt_gemm_types types = algorithm_types(&decoded);
  uint32_t value = 0;
  switch (attr) {
  case CUBLASLT_ALGO_CAP_STRIDED_BATCH_SUPPORT:
  case CUBLASLT_ALGO_CAP_OUT_OF_PLACE_RESULT_SUPPORT:
    value = 1;
    break;
  case CUBLASLT_ALGO_CAP_POINTER_MODE_MASK:
    value = CUBLASLT_POINTER_MODE_MASK_HOST;
    if (integer)
      value |= CUBLASLT_POINTER_MODE_MASK_DEVICE |
               CUBLASLT_POINTER_MODE_MASK_DEVICE_VECTOR |
               CUBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_ZERO |
               CUBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_HOST;
    break;
  case CUBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER:
    value = integer ? 1 : 0;
    break;
  case CUBLASLT_ALGO_CAP_EPILOGUE_MASK:
    value = CUBLASLT_EPILOGUE_DEFAULT;
    if (fp8 &&
        nvk_cublaslt_fp8_bias_input_pair_supported(types.a, types.b) &&
        (types.d == CUDA_R_32F || types.d == CUDA_R_16F ||
         types.d == CUDA_R_16BF))
      value |= CUBLASLT_EPILOGUE_BIAS;
    else if (!integer && !fp8)
      value |= CUBLASLT_EPILOGUE_RELU | CUBLASLT_EPILOGUE_BIAS |
               CUBLASLT_EPILOGUE_GELU;
    break;
  case CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS: {
    uint64_t flags = CUBLASLT_NUMERICAL_IMPL_FLAGS_FMA |
                     CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F;
    if (integer) {
      flags = CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I |
              CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I;
    } else if (fp8) {
      flags |= (types.a == CUDA_R_8F_E4M3
                    ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3
                    : CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E5M2) |
               (types.b == CUDA_R_8F_E4M3
                    ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E4M3
                    : CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8F_E5M2);
    } else if (decoded.compute != 0) {
      flags |= types.a == CUDA_R_16F ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16F :
               types.a == CUDA_R_16BF ? CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_16BF :
                                       CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_32F;
    }
    return nvk_cublaslt_get_output(&flags, sizeof(flags), buf, size, size_written);
  }
  case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES:
    value = integer ? 4u : min_float_alignment(types.a);
    break;
  case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_B_BYTES:
    value = integer ? 4u : min_float_alignment(types.b);
    break;
  case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_C_BYTES:
    value = integer ? 4u : min_float_alignment(types.c);
    break;
  case CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES:
    value = integer ? 4u : min_float_alignment(types.d);
    break;
  case CUBLASLT_ALGO_CAP_TILE_IDS:
  case CUBLASLT_ALGO_CAP_STAGES_IDS:
    /* The only selectable value is UNDEFINED. List queries accept a
     * caller buffer larger than the number of returned IDs. */
    if (size >= sizeof(value))
      size = sizeof(value);
    break;
  case CUBLASLT_ALGO_CAP_SPLITK_SUPPORT:
  case CUBLASLT_ALGO_CAP_REDUCTION_SCHEME_MASK:
  case CUBLASLT_ALGO_CAP_CTA_SWIZZLING_SUPPORT:
  case CUBLASLT_ALGO_CAP_UPLO_SUPPORT:
  case CUBLASLT_ALGO_CAP_CUSTOM_OPTION_MAX:
  case CUBLASLT_ALGO_CAP_LD_NEGATIVE:
  case CUBLASLT_ALGO_CAP_ATOMIC_SYNC:
  case CUBLASLT_ALGO_CAP_POINTER_ARRAY_BATCH_SUPPORT:
  case CUBLASLT_ALGO_CAP_FLOATING_POINT_EMULATION_SUPPORT:
    break;
  default:
    return CUBLAS_STATUS_INVALID_VALUE;
  }
  return nvk_cublaslt_get_output(&value, sizeof(value), buf, size, size_written);
}
