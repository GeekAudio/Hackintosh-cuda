#ifndef NVK_CUBLASLT_INTERNAL_H
#define NVK_CUBLASLT_INTERNAL_H

#include "cuda_subset.h"
#include "include/cublasLt.h"

#include <stdbool.h>
#include <pthread.h>
#include <stdint.h>

#define NVK_CUBLASLT_HANDLE_MAGIC UINT64_C(0x4e564b4355424c54)

struct nvk_cublaslt_kernel {
  CUmodule module;
  CUfunction function;
};

/* Private state for the opaque public Lt handle. The GEMM module is lazy so
 * metadata-only users do not load a kernel, and Lt-only users do not load the
 * classic cuBLAS GEMM cubin. */
struct cublasLtContext {
  uint64_t magic;
  cublasLtHandle_t public_handle;
  CUcontext context;
  struct nvk_cublaslt_kernel gemm;
  struct nvk_cublaslt_kernel gemm_fp8;
  struct nvk_cublaslt_kernel gemm_fp8_bias;
  struct nvk_cublaslt_kernel gemm_i8;
  struct nvk_cublaslt_kernel gemm_i8_layout;
  struct nvk_cublaslt_kernel transform;
  pthread_mutex_t kernel_mutex;
  size_t active_calls;
  bool destroying;
  struct cublasLtContext *next;
};

typedef struct nvk_cublaslt_matrix_snapshot {
  cudaDataType type;
  uint64_t rows;
  uint64_t cols;
  int64_t ld;
  cublasLtOrder_t order;
  int32_t batch_count;
  int64_t batch_stride;
} nvk_cublaslt_matrix_snapshot;

typedef struct nvk_cublaslt_transform_snapshot {
  CUcontext context;
  cudaDataType scale_type;
  cublasLtPointerMode_t pointer_mode;
  cublasOperation_t transa, transb;
  nvk_cublaslt_matrix_snapshot a, b, c;
} nvk_cublaslt_transform_snapshot;

typedef struct nvk_cublaslt_matmul_snapshot {
  cublasLtHandle_t handle;
  CUcontext context;
  cublasComputeType_t compute_type;
  cudaDataType scale_type;
  cublasLtPointerMode_t pointer_mode;
  int64_t alpha_batch_stride;
  cublasOperation_t transa;
  cublasOperation_t transb;
  cublasLtEpilogue_t epilogue;
  const void *bias_pointer;
  int64_t bias_batch_stride;
  int32_t bias_data_type;
  int has_scale_pointers;
  const void *a_scale_pointer;
  const void *b_scale_pointer;
  int32_t a_scale_mode;
  int32_t b_scale_mode;
  int8_t fast_accum;
  nvk_cublaslt_matrix_snapshot a;
  nvk_cublaslt_matrix_snapshot b;
  nvk_cublaslt_matrix_snapshot c;
  nvk_cublaslt_matrix_snapshot d;
  uint64_t max_workspace_bytes;
  float max_waves_count;
  uint32_t min_alignment_a_bytes;
  uint32_t min_alignment_b_bytes;
  uint32_t min_alignment_c_bytes;
  uint32_t min_alignment_d_bytes;
} nvk_cublaslt_matmul_snapshot;

struct nvk_cublaslt_gemm_types {
  cublasComputeType_t compute;
  cudaDataType scale, a, b, c, d;
};

enum nvk_cublaslt_algo_id {
  NVK_CUBLASLT_ALGO_NONE = 0,
  NVK_CUBLASLT_ALGO_FLOAT = 1,
  NVK_CUBLASLT_ALGO_INT8 = 2,
  NVK_CUBLASLT_ALGO_FP8 = 3,
};

enum nvk_cublaslt_algo_id
nvk_cublaslt_select_algorithm(struct nvk_cublaslt_gemm_types types);
struct nvk_cublaslt_gemm_types
nvk_cublaslt_snapshot_types(const nvk_cublaslt_matmul_snapshot *snapshot);
bool nvk_cublaslt_fp8_bias_input_pair_supported(cudaDataType a, cudaDataType b);
void nvk_cublaslt_initialize_algorithm(cublasLtMatmulAlgo_t *algo,
                                       struct nvk_cublaslt_gemm_types types,
                                       enum nvk_cublaslt_algo_id id);
cublasStatus_t nvk_cublaslt_check_algorithm(const cublasLtMatmulAlgo_t *algo,
                                            struct nvk_cublaslt_gemm_types types);

typedef struct nvk_cublaslt_registry_scope {
  bool locked;
} nvk_cublaslt_registry_scope;

int nvk_cublaslt_registry_lock(void);
void nvk_cublaslt_registry_unlock(void);

static inline void nvk_cublaslt_registry_scope_cleanup(
    nvk_cublaslt_registry_scope *scope) {
  if (scope && scope->locked)
    nvk_cublaslt_registry_unlock();
}

#define NVK_CUBLASLT_REGISTRY_SCOPE()                                      \
  nvk_cublaslt_registry_scope nvk_cublaslt_registry_scope_                 \
      __attribute__((cleanup(nvk_cublaslt_registry_scope_cleanup))) = {0}; \
  if (nvk_cublaslt_registry_lock() != 0)                                   \
    return CUBLAS_STATUS_INTERNAL_ERROR;                                   \
  nvk_cublaslt_registry_scope_.locked = true

int nvk_cublaslt_registry_wait_idle(struct cublasLtContext *state);
cublasStatus_t nvk_cublaslt_require_initialized(void);
cublasStatus_t nvk_cublaslt_get_output(const void *value, size_t value_size,
                                       void *buf, size_t size, size_t *size_written);
void nvk_cublaslt_release_handle(struct cublasLtContext *state);

/* Validate a public Lt handle without dereferencing an untrusted pointer.
 * Caller holds the registry lock and provides the current CUDA context.
 */
cublasStatus_t nvk_cublaslt_validate_handle(
    cublasLtHandle_t candidate, CUcontext current_context,
    struct cublasLtContext **state);

/* Validate all public objects and copy metadata to caller-owned storage. A
 * NULL preference requests NVIDIA's default preference values. */
cublasStatus_t nvk_cublaslt_snapshot_matmul(
    cublasLtHandle_t handle, cublasLtMatmulDesc_t operation,
    cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b,
    cublasLtMatrixLayout_t c, cublasLtMatrixLayout_t d,
    cublasLtMatmulPreference_t preference,
    nvk_cublaslt_matmul_snapshot *snapshot,
    struct cublasLtContext **state_lease);

cublasStatus_t nvk_cublaslt_snapshot_transform(
    cublasLtHandle_t handle, cublasLtMatrixTransformDesc_t operation,
    cublasLtMatrixLayout_t a, cublasLtMatrixLayout_t b, cublasLtMatrixLayout_t c,
    nvk_cublaslt_transform_snapshot *snapshot, struct cublasLtContext **lease);

cublasStatus_t nvk_cublaslt_map_driver_error(CUresult result);
cublasStatus_t nvk_cublaslt_validate_stream(cudaStream_t stream, CUcontext context);
cublasStatus_t nvk_cublaslt_ensure_kernel(
    struct cublasLtContext *state, struct nvk_cublaslt_kernel *kernel,
    const char *fixture, const char *override_env, const char *entry,
    CUfunction *function_out);
void nvk_cublaslt_release_handle_cleanup(struct cublasLtContext **state);

#endif
