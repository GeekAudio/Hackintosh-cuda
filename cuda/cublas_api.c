#define _DARWIN_C_SOURCE 1
#include "cubin_elf.h"

#include "include/cublas_v2.h"
#include "include/cuda_runtime_api.h"

#include "cuda_subset.h"
#define NVK_CUBLASLT_CLASSIC_WEAK_IMPORT 1
#include "cublaslt_classic.h"
#include "kernels/cublas/strsm_batched_abi.h"
#include "kernels/cublas/lu_batched_abi.h"
#include "kernels/cublas/geqrf_batched_abi.h"
#include "kernels/cublas/gels_batched_abi.h"
#include "kernels/cublas/trsm_typed_abi.h"
#include "kernels/cublas/reductions_abi.h"
#include "kernels/cublas/reductions_double_abi.h"
#include "kernels/cublas/reductions_complex_abi.h"
#include "kernels/cublas/vectors_abi.h"
#include "kernels/cublas/vectors_double_abi.h"
#include "kernels/cublaslt/gemm_batched_ptrarray_abi.h"
#include "kernels/cublas/gemm_batched_wide_abi.h"
#include "kernels/cublas/gemm_double_abi.h"
#include "kernels/cublas/gemm_grouped_abi.h"
#include "kernels/cublas/gemm_vector_abi.h"
#include "kernels/cublas/gemm_i8_abi.h"
#include "kernels/cublas/gemm_complex_abi.h"
#include "kernels/cublas/gemv_complex_abi.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CUBLAS_MAGIC UINT64_C(0x4e564b4355424c41)
#define CUBLAS_GEMM_CUBIN_ENV "NVK_CUDA_GEMM_CUBIN"
#define GEMM_KERNEL_NAME "tinyblas_gemm_f32"
#define CUBLAS_GEMM_I8_CUBIN_ENV "NVK_CUBLAS_GEMM_I8_CUBIN"
#define CUBLAS_GEMM_I8_KERNEL_NAME "nvk_cublas_gemm_i8"
#define CUBLAS_GEMM_DOUBLE_CUBIN_ENV "NVK_CUBLAS_GEMM_DOUBLE_CUBIN"
#define CUBLAS_GEMM_DOUBLE_KERNEL_NAME "nvk_cublas_gemm_f64"
#define CUBLAS_GEMM_GROUPED_CUBIN_ENV "NVK_CUBLAS_GEMM_GROUPED_CUBIN"
#define CUBLAS_GEMM_GROUPED_KERNEL_NAME "nvk_cublas_gemm_grouped"
#define CUBLAS_GEMM_COMPLEX_CUBIN_ENV "NVK_CUBLAS_GEMM_COMPLEX_CUBIN"
#define CUBLAS_GEMM_C32_KERNEL_NAME "nvk_cublas_gemm_c32"
#define CUBLAS_GEMM_C64_KERNEL_NAME "nvk_cublas_gemm_c64"
#define CUBLAS_BATCHED_GEMM_CUBIN_ENV "NVK_CUBLAS_GEMM_BATCHED_EX_CUBIN"
#define CUBLAS_BATCHED_GEMM_KERNEL_NAME "nvk_cublas_gemm_batched_ptrarray"
#define CUBLAS_BATCHED_WIDE_CUBIN_ENV "NVK_CUBLAS_GEMM_BATCHED_WIDE_CUBIN"
#define CUBLAS_STRSM_BATCHED_CUBIN_ENV "NVK_CUBLAS_STRSM_BATCHED_CUBIN"
#define CUBLAS_STRSM_BATCHED_KERNEL_NAME "nvk_cublas_strsm_batched"
#define CUBLAS_LU_BATCHED_CUBIN_ENV "NVK_CUBLAS_LU_BATCHED_CUBIN"
#define CUBLAS_SGETRF_BATCHED_KERNEL_NAME "nvk_cublas_sgetrf_batched"
#define CUBLAS_DGETRF_BATCHED_KERNEL_NAME "nvk_cublas_dgetrf_batched"
#define CUBLAS_CGETRF_BATCHED_KERNEL_NAME "nvk_cublas_cgetrf_batched"
#define CUBLAS_ZGETRF_BATCHED_KERNEL_NAME "nvk_cublas_zgetrf_batched"
#define CUBLAS_SGETRS_BATCHED_KERNEL_NAME "nvk_cublas_sgetrs_batched"
#define CUBLAS_DGETRS_BATCHED_KERNEL_NAME "nvk_cublas_dgetrs_batched"
#define CUBLAS_CGETRS_BATCHED_KERNEL_NAME "nvk_cublas_cgetrs_batched"
#define CUBLAS_ZGETRS_BATCHED_KERNEL_NAME "nvk_cublas_zgetrs_batched"
#define CUBLAS_GEQRF_BATCHED_CUBIN_ENV "NVK_CUBLAS_GEQRF_BATCHED_CUBIN"
#define CUBLAS_GELS_BATCHED_CUBIN_ENV "NVK_CUBLAS_GELS_BATCHED_CUBIN"
#define CUBLAS_TRSM_TYPED_CUBIN_ENV "NVK_CUBLAS_TRSM_TYPED_CUBIN"
#define CUBLAS_TRSM_S32_KERNEL_NAME "nvk_cublas_trsm_s32"
#define CUBLAS_TRSM_D64_KERNEL_NAME "nvk_cublas_trsm_d64"
#define CUBLAS_TRSM_C32_KERNEL_NAME "nvk_cublas_trsm_c32"
#define CUBLAS_TRSM_Z64_KERNEL_NAME "nvk_cublas_trsm_z64"
#define CUBLAS_VECTORS_CUBIN_ENV "NVK_CUBLAS_VECTORS_CUBIN"
#define CUBLAS_VECTORS_DOUBLE_CUBIN_ENV "NVK_CUBLAS_VECTORS_DOUBLE_CUBIN"
#define CUBLAS_REDUCTIONS_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_CUBIN"
#define CUBLAS_REDUCTIONS_DOUBLE_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_DOUBLE_CUBIN"
#define CUBLAS_REDUCTIONS_COMPLEX_CUBIN_ENV "NVK_CUBLAS_REDUCTIONS_COMPLEX_CUBIN"
#define CUBLAS_REDUCE_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_f32_partial"
#define CUBLAS_REDUCE_FINAL_KERNEL_NAME "nvk_cublas_reduce_f32_final"
#define CUBLAS_REDUCE_F64_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_f64_partial"
#define CUBLAS_REDUCE_F64_FINAL_KERNEL_NAME "nvk_cublas_reduce_f64_final"
#define CUBLAS_REDUCE_C32_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_c32_partial"
#define CUBLAS_REDUCE_C32_FINAL_KERNEL_NAME "nvk_cublas_reduce_c32_final"
#define CUBLAS_REDUCE_C64_PARTIAL_KERNEL_NAME "nvk_cublas_reduce_c64_partial"
#define CUBLAS_REDUCE_C64_FINAL_KERNEL_NAME "nvk_cublas_reduce_c64_final"
#define CUBLAS_VECTOR_HOST_KERNEL_NAME "nvk_cublas_vector_f32_host"
#define CUBLAS_VECTOR_DEVICE_KERNEL_NAME "nvk_cublas_vector_f32_device"
#define CUBLAS_GEMV_HOST_KERNEL_NAME "nvk_cublas_gemv_f32_host"
#define CUBLAS_GEMV_DEVICE_KERNEL_NAME "nvk_cublas_gemv_f32_device"
#define CUBLAS_VECTOR_F64_HOST_KERNEL_NAME "nvk_cublas_vector_f64_host"
#define CUBLAS_VECTOR_F64_DEVICE_KERNEL_NAME "nvk_cublas_vector_f64_device"
#define CUBLAS_GEMV_F64_HOST_KERNEL_NAME "nvk_cublas_gemv_f64_host"
#define CUBLAS_GEMV_F64_DEVICE_KERNEL_NAME "nvk_cublas_gemv_f64_device"
#define CUBLAS_GEMV_COMPLEX_CUBIN_ENV "NVK_CUBLAS_GEMV_COMPLEX_CUBIN"
#define CUBLAS_GEMV_C32_KERNEL_NAME "nvk_cublas_gemv_c32"
#define CUBLAS_GEMV_C64_KERNEL_NAME "nvk_cublas_gemv_c64"

struct cublasContext {
    uint64_t magic;
    bool has_lt_alias;
    CUcontext context;
    CUmodule module;
    CUfunction gemm;
    CUmodule gemm_vector_module;
    CUfunction gemm_vector;
    CUfunction gemm_prefill;
    CUfunction gemm_prefill_256;
    CUmodule gemm_i8_module;
    CUfunction gemm_i8;
    CUmodule gemm_double_module;
    CUfunction gemm_double;
    CUmodule gemm_grouped_module;
    CUfunction gemm_grouped;
    CUmodule gemm_complex_module;
    CUfunction gemm_c32;
    CUfunction gemm_c64;
    CUmodule batched_module;
    CUfunction batched_gemm;
    CUfunction batched_gemm_tiled;   /* optional: absent from older kernel images */
    CUmodule batched_wide_module;
    CUfunction batched_wide_gemm[NVK_BATCHED_MATH_COUNT];
    CUfunction strided_wide_gemm[NVK_BATCHED_MATH_COUNT];
    CUmodule strsm_module;
    CUfunction strsm_batched;
    CUfunction strsm_batched_v2;
    CUmodule lu_batched_module;
    CUfunction sgetrf_batched;
    CUfunction dgetrf_batched;
    CUfunction cgetrf_batched;
    CUfunction zgetrf_batched;
    CUfunction sgetrs_batched;
    CUfunction dgetrs_batched;
    CUfunction cgetrs_batched;
    CUfunction zgetrs_batched;
    CUmodule geqrf_batched_module;
    CUfunction geqrf_batched[4];
    CUmodule gels_batched_module;
    CUfunction gels_batched[4];
    CUmodule trsm_typed_module;
    CUfunction trsm_s32;
    CUfunction trsm_d64;
    CUfunction trsm_c32;
    CUfunction trsm_z64;
    CUmodule vectors_module;
    CUfunction vector_f32_host;
    CUfunction vector_f32_device;
    CUfunction gemv_f32_host;
    CUfunction gemv_f32_device;
    CUmodule vectors_double_module;
    CUfunction vector_f64_host;
    CUfunction vector_f64_device;
    CUfunction gemv_f64_host;
    CUfunction gemv_f64_device;
    CUmodule gemv_complex_module;
    CUfunction gemv_c32;
    CUfunction gemv_c64;
    CUmodule reductions_module;
    CUfunction reduce_f32_partial;
    CUfunction reduce_f32_final;
    float *reductions_scratch;
    bool reductions_pending;
    CUmodule reductions_double_module;
    CUfunction reduce_f64_partial;
    CUfunction reduce_f64_final;
    double *reductions_double_scratch;
    bool reductions_double_pending;
    CUmodule reductions_complex_module;
    CUfunction reduce_c32_partial;
    CUfunction reduce_c32_final;
    CUfunction reduce_c64_partial;
    CUfunction reduce_c64_final;
    /* Serializes mutable settings, lazy modules, and scratch for this handle. */
    pthread_mutex_t call_mutex;
    size_t active_calls;
    bool destroying;
    cublasPointerMode_t pointer_mode;
    cublasMath_t math_mode;
    cudaStream_t stream;
    void *workspace;
    size_t workspace_size;
    bool workspace_is_set;
    struct cublasContext *next;
};

static cublasHandle_t g_handles;
/* The registry lock protects list membership and the short-lived call leases.
 * It is always released before taking a handle mutex or entering CUDA APIs. */
static pthread_mutex_t g_handles_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_handles_idle = PTHREAD_COND_INITIALIZER;

typedef struct cublas_handle_scope {
    cublasHandle_t handle;
    bool locked;
} cublas_handle_scope;

static int
handles_lock(void)
{
    return pthread_mutex_lock(&g_handles_mutex);
}

static void
handles_unlock(void)
{
    (void)pthread_mutex_unlock(&g_handles_mutex);
}

static void
release_handle_reference(cublasHandle_t handle)
{
    if (!handle || handles_lock() != 0)
        return;
    if (handle->active_calls > 0) {
        --handle->active_calls;
        if (handle->active_calls == 0)
            (void)pthread_cond_broadcast(&g_handles_idle);
    }
    handles_unlock();
}

static void
release_handle_scope(cublas_handle_scope *scope)
{
    if (!scope || !scope->locked || !scope->handle)
        return;
    (void)pthread_mutex_unlock(&scope->handle->call_mutex);
    release_handle_reference(scope->handle);
    scope->handle = NULL;
    scope->locked = false;
}

static cublasHandle_t
find_handle(cublasHandle_t candidate)
{
    for (cublasHandle_t handle = g_handles; handle; handle = handle->next)
        if (handle == candidate && handle->magic == CUBLAS_MAGIC)
            return handle;
    return NULL;
}

static cublasStatus_t
validate_handle(cublasHandle_t candidate, cublasHandle_t *handle_out,
                cublas_handle_scope *scope)
{
    cublasHandle_t handle = NULL;
    CUcontext current = NULL;
    CUresult result;
    if (handle_out)
        *handle_out = NULL;
    if (!scope)
        return CUBLAS_STATUS_INVALID_VALUE;
    scope->handle = NULL;
    scope->locked = false;

    result = cuInit(0);
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result != CUDA_SUCCESS || cuCtxGetCurrent(&current) != CUDA_SUCCESS ||
        !current)
        return CUBLAS_STATUS_NOT_INITIALIZED;

    if (handles_lock() != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;
    handle = find_handle(candidate);
    if (!handle || handle->destroying || current != handle->context) {
        handles_unlock();
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (handle->active_calls == SIZE_MAX) {
        handles_unlock();
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    ++handle->active_calls;
    handles_unlock();

    if (pthread_mutex_lock(&handle->call_mutex) != 0) {
        release_handle_reference(handle);
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    scope->handle = handle;
    scope->locked = true;

    if (handle_out)
        *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
map_driver_error(CUresult result)
{
    if (result == CUDA_SUCCESS)
        return CUBLAS_STATUS_SUCCESS;
    if (result == CUDA_ERROR_OUT_OF_MEMORY)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_INVALID_HANDLE ||
        result == CUDA_ERROR_INVALID_CONTEXT || result == CUDA_ERROR_INVALID_DEVICE)
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

static cublasStatus_t
map_runtime_error(cudaError_t result)
{
    if (result == cudaSuccess)
        return CUBLAS_STATUS_SUCCESS;
    if (result == cudaErrorMemoryAllocation)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (result == cudaErrorInvalidValue || result == cudaErrorInvalidDevicePointer)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (result == cudaErrorNotSupported)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_EXECUTION_FAILED;
}

static bool
size_multiply(size_t a, size_t b, size_t *result)
{
    if (a != 0 && b > SIZE_MAX / a)
        return false;
    *result = a * b;
    return true;
}

static bool
known_cuda_data_type(cudaDataType type)
{
    switch (type) {
    case CUDA_R_16F: case CUDA_C_16F:
    case CUDA_R_16BF: case CUDA_C_16BF:
    case CUDA_R_32F: case CUDA_C_32F:
    case CUDA_R_64F: case CUDA_C_64F:
    case CUDA_R_4I: case CUDA_C_4I:
    case CUDA_R_4U: case CUDA_C_4U:
    case CUDA_R_8I: case CUDA_C_8I:
    case CUDA_R_8U: case CUDA_C_8U:
    case CUDA_R_16I: case CUDA_C_16I:
    case CUDA_R_16U: case CUDA_C_16U:
    case CUDA_R_32I: case CUDA_C_32I:
    case CUDA_R_32U: case CUDA_C_32U:
    case CUDA_R_64I: case CUDA_C_64I:
    case CUDA_R_64U: case CUDA_C_64U:
    case CUDA_R_8F_E4M3: case CUDA_R_8F_E5M2:
    case CUDA_R_8F_UE8M0: case CUDA_R_6F_E2M3:
    case CUDA_R_6F_E3M2: case CUDA_R_4F_E2M1:
        return true;
    default:
        return false;
    }
}

static bool
known_compute_type(cublasComputeType_t type)
{
    switch (type) {
    case CUBLAS_COMPUTE_16F:
    case CUBLAS_COMPUTE_16F_PEDANTIC:
    case CUBLAS_COMPUTE_32F:
    case CUBLAS_COMPUTE_32F_PEDANTIC:
    case CUBLAS_COMPUTE_64F:
    case CUBLAS_COMPUTE_64F_PEDANTIC:
    case CUBLAS_COMPUTE_32I:
    case CUBLAS_COMPUTE_32I_PEDANTIC:
    case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF:
    case CUBLAS_COMPUTE_32F_FAST_TF32:
    case CUBLAS_COMPUTE_32F_EMULATED_16BFX9:
        return true;
    default:
        return false;
    }
}

static bool
known_gemm_algorithm(cublasGemmAlgo_t algorithm)
{
    int value = (int)algorithm;
    return value == CUBLAS_GEMM_DEFAULT ||
           (value >= CUBLAS_GEMM_ALGO0 && value <= CUBLAS_GEMM_ALGO23) ||
           value == CUBLAS_GEMM_DEFAULT_TENSOR_OP ||
           (value >= CUBLAS_GEMM_ALGO0_TENSOR_OP &&
            value <= CUBLAS_GEMM_ALGO15_TENSOR_OP);
}

static bool
matrix_span(int64_t rows, int64_t columns, int64_t leading_dimension, size_t element_size,
            size_t *bytes_out)
{
    size_t last_column_offset;
    size_t elements;

    if (rows <= 0 || columns <= 0 || leading_dimension < rows)
        return false;
    if (!size_multiply((size_t)(columns - 1), (size_t)leading_dimension,
                       &last_column_offset) ||
        last_column_offset > SIZE_MAX - (size_t)rows)
        return false;
    elements = last_column_offset + (size_t)rows;
    return size_multiply(elements, element_size, bytes_out);
}

static bool
device_range_contains(CUdeviceptr pointer, size_t bytes)
{
    CUdeviceptr allocation_base = 0;
    size_t allocation_size = 0;
    CUresult result;
    uint64_t offset;

    if (!pointer)
        return false;
    result = cuMemGetAddressRange_v2(&allocation_base, &allocation_size, pointer);
    if (result != CUDA_SUCCESS || pointer < allocation_base)
        return false;
    offset = pointer - allocation_base;
    return offset <= allocation_size && bytes <= allocation_size - (size_t)offset;
}

static bool
gemm_range_accessible(CUdeviceptr pointer, size_t bytes, bool write)
{
    if (!bytes || !device_range_contains(pointer, bytes))
        return false;
    CUdevice device;
    if (cuCtxGetDevice(&device) != CUDA_SUCCESS)
        return false;
    const CUmemLocation location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = device};
    unsigned long long flags;
    CUresult result = cuMemGetAccess(&flags, &location, pointer);
    /* The NVK driver only returns access flags for virtual-memory reservations. */
    if (result == CUDA_ERROR_INVALID_VALUE || result == CUDA_ERROR_NOT_SUPPORTED)
        return true;
    const unsigned required = write ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
    if (result != CUDA_SUCCESS || (flags & required) != required)
        return false;
    if (bytes == 1)
        return true;

    const CUmemAllocationProp prop = {.type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = location};
    size_t page;
    if (cuMemGetAllocationGranularity(&page, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
        !page)
        return false;
    size_t next = page - pointer % page;
    while (next < bytes) {
        pointer += next;
        bytes -= next;
        if (cuMemGetAccess(&flags, &location, pointer) != CUDA_SUCCESS || (flags & required) != required)
            return false;
        next = page;
    }
    return true;
}

static bool
gemm_pointer_table_slice(const void *table, size_t offset, size_t bytes,
                         uint64_t *address)
{
    const uintptr_t base = (uintptr_t)table;
    if (!base || base % _Alignof(CUdeviceptr) || offset > UINTPTR_MAX - base)
        return false;
    *address = (uint64_t)(base + offset);
    return gemm_range_accessible((CUdeviceptr)*address, bytes, false);
}

static bool
find_gemm_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/macuda/gemm.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t i = 0; i < sizeof(relatives) / sizeof(relatives[0]); i++) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[i]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_cublas_kernel(char *path, size_t capacity, const char *name,
                   const char *override_env)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas",
        "../kernels/cublas",
        "kernels/cublas",
        "../share/nvk-cuda/kernels/cublas"
    };
    const char *override = getenv(override_env);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s/%s.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
                              library_path, relatives[index], name);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gemm_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gemm_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMM_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_batched_gemm_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublaslt/gemm_batched_ptrarray.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_BATCHED_GEMM_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_vectors_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/vectors.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_VECTORS_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t i = 0; i < sizeof(relatives) / sizeof(relatives[0]); i++) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[i]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_vectors_double_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/vectors_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_VECTORS_DOUBLE_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_double_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions_double.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_DOUBLE_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gemv_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gemv_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEMV_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_reductions_complex_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/reductions_complex.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_REDUCTIONS_COMPLEX_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_strsm_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/strsm_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_STRSM_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_geqrf_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/geqrf_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GEQRF_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_gels_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/gels_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_GELS_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s",
                              library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static bool
find_trsm_typed_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/trsm_typed.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_TRSM_TYPED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }

    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';

    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path,
                              relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cublasStatus_t
ensure_batched_gemm_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->batched_gemm)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_batched_gemm_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_BATCHED_GEMM_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->batched_module = module;
    handle->batched_gemm = function;
    /* The tiled entry is ~10x faster on attention-sized products; an older
     * kernel image without it keeps the per-element kernel. */
    CUfunction tiled = NULL;
    if (!getenv("NVK_CUBLAS_BATCHED_UNTILED") &&
        cuModuleGetFunction(&tiled, module, CUBLAS_BATCHED_GEMM_KERNEL_NAME "_tiled") == CUDA_SUCCESS)
        handle->batched_gemm_tiled = tiled;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_wide_gemm_kernel(cublasHandle_t handle, enum nvk_cublas_batched_math math,
                        bool strided, CUfunction *function_out)
{
    static const char *const suffixes[NVK_BATCHED_MATH_COUNT] = {
        [NVK_BATCHED_F32] = "f32",
        [NVK_BATCHED_F32_HALF_SCALE] = "f32_half_scale",
        [NVK_BATCHED_F16] = "f16",
        [NVK_BATCHED_I32] = "i32",
        [NVK_BATCHED_F64] = "f64",
        [NVK_BATCHED_C32] = "c32",
        [NVK_BATCHED_C64] = "c64",
    };
    CUfunction *slots = strided ? handle->strided_wide_gemm : handle->batched_wide_gemm;
    if (slots[math]) {
        *function_out = slots[math];
        return CUBLAS_STATUS_SUCCESS;
    }

    char cubin_path[PATH_MAX];
    char name[64];
    snprintf(name, sizeof(name), "nvk_cublas_gemm_%s_%s",
             strided ? "strided" : "batched", suffixes[math]);
    CUmodule module = handle->batched_wide_module;
    CUfunction function = NULL;
    CUresult result = CUDA_SUCCESS;
    if (!module) {
        if (!find_cublas_kernel(cubin_path, sizeof(cubin_path), "gemm_batched_wide",
                               CUBLAS_BATCHED_WIDE_CUBIN_ENV))
            return CUBLAS_STATUS_NOT_INITIALIZED;
        result = cuModuleLoad(&module, cubin_path);
    }
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module, name);
    if (result != CUDA_SUCCESS) {
        if (!handle->batched_wide_module && module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->batched_wide_module = module;
    slots[math] = function;
    *function_out = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_i8_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->gemm_i8)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_cublas_kernel(cubin_path, sizeof(cubin_path), "gemm_i8",
                            CUBLAS_GEMM_I8_CUBIN_ENV))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_GEMM_I8_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_i8_module = module;
    handle->gemm_i8 = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_double_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->gemm_double)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_cublas_kernel(cubin_path, sizeof(cubin_path), "gemm_double",
                            CUBLAS_GEMM_DOUBLE_CUBIN_ENV))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_GEMM_DOUBLE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_double_module = module;
    handle->gemm_double = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_grouped_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->gemm_grouped)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_cublas_kernel(cubin_path, sizeof(cubin_path), "gemm_grouped",
                           CUBLAS_GEMM_GROUPED_CUBIN_ENV))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_GEMM_GROUPED_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_grouped_module = module;
    handle->gemm_grouped = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemm_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32 = NULL;
    CUfunction c64 = NULL;
    CUresult result;

    if (handle->gemm_c32 && handle->gemm_c64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gemm_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_GEMM_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64, module, CUBLAS_GEMM_C64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemm_complex_module = module;
    handle->gemm_c32 = c32;
    handle->gemm_c64 = c64;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gemv_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32 = NULL;
    CUfunction c64 = NULL;
    CUresult result;

    if (handle->gemv_c32 && handle->gemv_c64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gemv_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_GEMV_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64, module, CUBLAS_GEMV_C64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gemv_complex_module = module;
    handle->gemv_c32 = c32;
    handle->gemv_c64 = c64;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
find_lu_batched_cubin(char *path, size_t capacity)
{
    static const char *const relatives[] = {
        "../cuda/kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin",
        "../share/nvk-cuda/kernels/cublas/lu_batched.sm_" NVK_CUDA_BUNDLED_SM_STRING ".cubin"
    };
    const char *override = getenv(CUBLAS_LU_BATCHED_CUBIN_ENV);
    Dl_info library_info;
    char library_path[PATH_MAX];
    char *slash;

    if (override && override[0] != '\0') {
        if (strlen(override) >= capacity)
            return false;
        memcpy(path, override, strlen(override) + 1);
        return access(path, R_OK) == 0;
    }
    if (dladdr((const void *)(uintptr_t)cublasCreate_v2, &library_info) == 0 ||
        !library_info.dli_fname || strlen(library_info.dli_fname) >= sizeof(library_path))
        return false;
    memcpy(library_path, library_info.dli_fname, strlen(library_info.dli_fname) + 1);
    slash = strrchr(library_path, '/');
    if (!slash)
        return false;
    *slash = '\0';
    for (size_t index = 0; index < sizeof(relatives) / sizeof(relatives[0]); ++index) {
        int length = snprintf(path, capacity, "%s/%s", library_path, relatives[index]);
        if (length < 0 || (size_t)length >= capacity)
            continue;
        if (access(path, R_OK) == 0)
            return true;
    }
    return false;
}

static cublasStatus_t
ensure_lu_batched_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction sgetrf = NULL, dgetrf = NULL, cgetrf = NULL, zgetrf = NULL;
    CUfunction sgetrs = NULL, dgetrs = NULL, cgetrs = NULL, zgetrs = NULL;
    CUresult result;

    if (handle->sgetrf_batched && handle->dgetrf_batched &&
        handle->cgetrf_batched && handle->zgetrf_batched &&
        handle->sgetrs_batched && handle->dgetrs_batched &&
        handle->cgetrs_batched && handle->zgetrs_batched)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_lu_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;
    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&sgetrf, module, CUBLAS_SGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&dgetrf, module, CUBLAS_DGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&cgetrf, module, CUBLAS_CGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&zgetrf, module, CUBLAS_ZGETRF_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&sgetrs, module, CUBLAS_SGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&dgetrs, module, CUBLAS_DGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&cgetrs, module, CUBLAS_CGETRS_BATCHED_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&zgetrs, module, CUBLAS_ZGETRS_BATCHED_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }
    handle->lu_batched_module = module;
    handle->sgetrf_batched = sgetrf;
    handle->dgetrf_batched = dgetrf;
    handle->cgetrf_batched = cgetrf;
    handle->zgetrf_batched = zgetrf;
    handle->sgetrs_batched = sgetrs;
    handle->dgetrs_batched = dgetrs;
    handle->cgetrs_batched = cgetrs;
    handle->zgetrs_batched = zgetrs;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_strsm_batched_kernel(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction function = NULL;
    CUresult result;

    if (handle->strsm_batched)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_strsm_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&function, module,
                                     CUBLAS_STRSM_BATCHED_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->strsm_module = module;
    handle->strsm_batched = function;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_geqrf_batched_kernels(cublasHandle_t handle)
{
    static const char *const entries[] = {
        "nvk_cublas_sgeqrf_batched", "nvk_cublas_dgeqrf_batched",
        "nvk_cublas_cgeqrf_batched", "nvk_cublas_zgeqrf_batched"
    };
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction functions[4] = {NULL, NULL, NULL, NULL};
    CUresult result;

    if (handle->geqrf_batched[0] && handle->geqrf_batched[1] &&
        handle->geqrf_batched[2] && handle->geqrf_batched[3])
        return CUBLAS_STATUS_SUCCESS;
    if (!find_geqrf_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    for (size_t index = 0; result == CUDA_SUCCESS && index < 4; ++index)
        result = cuModuleGetFunction(&functions[index], module, entries[index]);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->geqrf_batched_module = module;
    memcpy(handle->geqrf_batched, functions, sizeof(functions));
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_gels_batched_kernels(cublasHandle_t handle)
{
    static const char *const entries[] = {
        "nvk_cublas_sgels_batched", "nvk_cublas_dgels_batched",
        "nvk_cublas_cgels_batched", "nvk_cublas_zgels_batched"
    };
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction functions[4] = {NULL, NULL, NULL, NULL};
    CUresult result;

    if (handle->gels_batched[0] && handle->gels_batched[1] &&
        handle->gels_batched[2] && handle->gels_batched[3])
        return CUBLAS_STATUS_SUCCESS;
    if (!find_gels_batched_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    for (size_t index = 0; result == CUDA_SUCCESS && index < 4; ++index)
        result = cuModuleGetFunction(&functions[index], module, entries[index]);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->gels_batched_module = module;
    memcpy(handle->gels_batched, functions, sizeof(functions));
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_trsm_typed_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction s32 = NULL;
    CUfunction d64 = NULL;
    CUfunction c32 = NULL;
    CUfunction z64 = NULL;
    CUresult result;

    if (handle->trsm_s32 && handle->trsm_d64 &&
        handle->trsm_c32 && handle->trsm_z64)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_trsm_typed_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&s32, module, CUBLAS_TRSM_S32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&d64, module, CUBLAS_TRSM_D64_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32, module, CUBLAS_TRSM_C32_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&z64, module, CUBLAS_TRSM_Z64_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->trsm_typed_module = module;
    handle->trsm_s32 = s32;
    handle->trsm_d64 = d64;
    handle->trsm_c32 = c32;
    handle->trsm_z64 = z64;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_vectors_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction vector_host = NULL;
    CUfunction vector_device = NULL;
    CUfunction gemv_host = NULL;
    CUfunction gemv_device = NULL;
    CUresult result;

    if (handle->vector_f32_host && handle->vector_f32_device &&
        handle->gemv_f32_host && handle->gemv_f32_device)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_vectors_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_host, module,
                                     CUBLAS_VECTOR_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_device, module,
                                     CUBLAS_VECTOR_DEVICE_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_host, module,
                                     CUBLAS_GEMV_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_device, module,
                                     CUBLAS_GEMV_DEVICE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->vectors_module = module;
    handle->vector_f32_host = vector_host;
    handle->vector_f32_device = vector_device;
    handle->gemv_f32_host = gemv_host;
    handle->gemv_f32_device = gemv_device;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_vectors_double_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction vector_host = NULL;
    CUfunction vector_device = NULL;
    CUfunction gemv_host = NULL;
    CUfunction gemv_device = NULL;
    CUresult result;

    if (handle->vector_f64_host && handle->vector_f64_device &&
        handle->gemv_f64_host && handle->gemv_f64_device)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_vectors_double_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_host, module,
                                     CUBLAS_VECTOR_F64_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&vector_device, module,
                                     CUBLAS_VECTOR_F64_DEVICE_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_host, module,
                                     CUBLAS_GEMV_F64_HOST_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&gemv_device, module,
                                     CUBLAS_GEMV_F64_DEVICE_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->vectors_double_module = module;
    handle->vector_f64_host = vector_host;
    handle->vector_f64_device = vector_device;
    handle->gemv_f64_host = gemv_host;
    handle->gemv_f64_device = gemv_device;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction partial = NULL;
    CUfunction final = NULL;
    CUresult result;

    if (handle->reduce_f32_partial && handle->reduce_f32_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&partial, module,
                                     CUBLAS_REDUCE_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&final, module,
                                     CUBLAS_REDUCE_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_module = module;
    handle->reduce_f32_partial = partial;
    handle->reduce_f32_final = final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_double_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction partial = NULL;
    CUfunction final = NULL;
    CUresult result;

    if (handle->reduce_f64_partial && handle->reduce_f64_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_double_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&partial, module,
                                     CUBLAS_REDUCE_F64_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&final, module,
                                     CUBLAS_REDUCE_F64_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_double_module = module;
    handle->reduce_f64_partial = partial;
    handle->reduce_f64_final = final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_complex_kernels(cublasHandle_t handle)
{
    char cubin_path[PATH_MAX];
    CUmodule module = NULL;
    CUfunction c32_partial = NULL;
    CUfunction c32_final = NULL;
    CUfunction c64_partial = NULL;
    CUfunction c64_final = NULL;
    CUresult result;

    if (handle->reduce_c32_partial && handle->reduce_c32_final &&
        handle->reduce_c64_partial && handle->reduce_c64_final)
        return CUBLAS_STATUS_SUCCESS;
    if (!find_reductions_complex_cubin(cubin_path, sizeof(cubin_path)))
        return CUBLAS_STATUS_NOT_INITIALIZED;

    result = cuModuleLoad(&module, cubin_path);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32_partial, module,
                                     CUBLAS_REDUCE_C32_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c32_final, module,
                                     CUBLAS_REDUCE_C32_FINAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64_partial, module,
                                     CUBLAS_REDUCE_C64_PARTIAL_KERNEL_NAME);
    if (result == CUDA_SUCCESS)
        result = cuModuleGetFunction(&c64_final, module,
                                     CUBLAS_REDUCE_C64_FINAL_KERNEL_NAME);
    if (result != CUDA_SUCCESS) {
        if (module)
            (void)cuModuleUnload(module);
        return map_driver_error(result);
    }

    handle->reductions_complex_module = module;
    handle->reduce_c32_partial = c32_partial;
    handle->reduce_c32_final = c32_final;
    handle->reduce_c64_partial = c64_partial;
    handle->reduce_c64_final = c64_final;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
ensure_reduction_scratch(cublasHandle_t handle)
{
    const size_t count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    const size_t bytes = (count * 3 + 1) * sizeof(float);
    if (handle->reductions_scratch)
        return CUBLAS_STATUS_SUCCESS;
    return map_runtime_error(cudaMalloc((void **)&handle->reductions_scratch, bytes));
}

static cublasStatus_t
ensure_reduction_double_scratch(cublasHandle_t handle)
{
    const size_t count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    const size_t bytes = (count * 3 + 1) * sizeof(double);
    if (handle->reductions_double_scratch)
        return CUBLAS_STATUS_SUCCESS;
    return map_runtime_error(cudaMalloc(
        (void **)&handle->reductions_double_scratch, bytes));
}

static const char *
status_name(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
    case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
    case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
    case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
    case CUBLAS_STATUS_LICENSE_ERROR: return "CUBLAS_STATUS_LICENSE_ERROR";
    default: return "CUBLAS_STATUS_UNKNOWN";
    }
}

cublasStatus_t
cublasCreate_v2(cublasHandle_t *handle_out)
{
    cublasHandle_t handle;
    CUresult driver_result;
    char cubin_path[PATH_MAX];

    if (!handle_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *handle_out = NULL;

    if (cudaFree(NULL) != 0)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    handle = calloc(1, sizeof(*handle));
    if (!handle)
        return CUBLAS_STATUS_ALLOC_FAILED;
    if (pthread_mutex_init(&handle->call_mutex, NULL) != 0) {
        free(handle);
        return CUBLAS_STATUS_ALLOC_FAILED;
    }

    driver_result = cuCtxGetCurrent(&handle->context);
    if (driver_result != CUDA_SUCCESS || !handle->context) {
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    if (!find_gemm_cubin(cubin_path, sizeof(cubin_path))) {
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }

    driver_result = cuModuleLoad(&handle->module, cubin_path);
    if (driver_result == CUDA_SUCCESS)
        driver_result = cuModuleGetFunction(&handle->gemm, handle->module,
                                            GEMM_KERNEL_NAME);
    if (driver_result != CUDA_SUCCESS) {
        if (handle->module)
            (void)cuModuleUnload(handle->module);
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return map_driver_error(driver_result);
    }

    /* Resolve the optional image before capture. Older SDKs and targets
     * without a matching image keep the regular GEMM path. */
    const char *vector_mode = getenv("NVK_CUBLAS_GEMM_VECTOR");
    if ((!vector_mode || strcmp(vector_mode, "0") != 0) &&
        find_cublas_kernel(cubin_path, sizeof(cubin_path), "gemm_vector",
                           "NVK_CUBLAS_GEMM_VECTOR_CUBIN") &&
        cuModuleLoad(&handle->gemm_vector_module, cubin_path) == CUDA_SUCCESS) {
        if (cuModuleGetFunction(&handle->gemm_vector, handle->gemm_vector_module,
                                "nvk_cublas_gemm_vector_v1") != CUDA_SUCCESS)
            handle->gemm_vector = NULL;
        const char *prefill = getenv("NVK_CUBLAS_GEMM_PREFILL");
        if ((!prefill || strcmp(prefill, "0") != 0) &&
            cuModuleGetFunction(&handle->gemm_prefill, handle->gemm_vector_module,
                                "nvk_cublas_gemm_prefill_v1") != CUDA_SUCCESS)
            handle->gemm_prefill = NULL;
        const char *wide = getenv("NVK_CUBLAS_GEMM_PREFILL_256");
        if (handle->gemm_prefill && (!wide || strcmp(wide, "0") != 0) &&
            cuModuleGetFunction(&handle->gemm_prefill_256, handle->gemm_vector_module,
                                "nvk_cublas_gemm_prefill_256_v1") != CUDA_SUCCESS)
            handle->gemm_prefill_256 = NULL;
    }

    handle->magic = CUBLAS_MAGIC;
    handle->pointer_mode = CUBLAS_POINTER_MODE_HOST;
    handle->math_mode = CUBLAS_DEFAULT_MATH;
    if (handles_lock() != 0) {
        if (handle->gemm_vector_module)
            (void)cuModuleUnload(handle->gemm_vector_module);
        (void)cuModuleUnload(handle->module);
        pthread_mutex_destroy(&handle->call_mutex);
        free(handle);
        return CUBLAS_STATUS_INTERNAL_ERROR;
    }
    if (nvkCublasLtRegisterClassic && nvkCublasLtPrepareClassicDestroy &&
        nvkCublasLtFinishClassicDestroy) {
        cublasStatus_t status = nvkCublasLtRegisterClassic(handle, handle->context);
        if (status != CUBLAS_STATUS_SUCCESS) {
            handles_unlock();
            if (handle->gemm_vector_module)
                (void)cuModuleUnload(handle->gemm_vector_module);
            (void)cuModuleUnload(handle->module);
            pthread_mutex_destroy(&handle->call_mutex);
            free(handle);
            return status;
        }
        handle->has_lt_alias = true;
    }
    handle->next = g_handles;
    g_handles = handle;
    handles_unlock();
    *handle_out = handle;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasDestroy_v2(cublasHandle_t candidate)
{
    cublasHandle_t handle = NULL;
    cublasHandle_t *link;
    cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
    bool lt_prepared = false;
    CUcontext current = NULL;
    CUresult init_result = cuInit(0);
    if (init_result == CUDA_ERROR_NOT_SUPPORTED)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (init_result != CUDA_SUCCESS ||
        cuCtxGetCurrent(&current) != CUDA_SUCCESS || !current)
        return CUBLAS_STATUS_NOT_INITIALIZED;
    if (handles_lock() != 0)
        return CUBLAS_STATUS_INTERNAL_ERROR;
    handle = find_handle(candidate);
    if (!handle || handle->destroying || current != handle->context) {
        handles_unlock();
        return CUBLAS_STATUS_NOT_INITIALIZED;
    }
    handle->destroying = true;
    while (handle->active_calls != 0) {
        if (pthread_cond_wait(&g_handles_idle, &g_handles_mutex) != 0) {
            handle->destroying = false;
            handles_unlock();
            return CUBLAS_STATUS_INTERNAL_ERROR;
        }
    }
    handles_unlock();

    if (handle->has_lt_alias) {
        status = nvkCublasLtPrepareClassicDestroy(handle, current);
        if (status != CUBLAS_STATUS_SUCCESS)
            goto restore_handle;
        lt_prepared = true;
    } else if (cuCtxSynchronize() != CUDA_SUCCESS) {
        status = CUBLAS_STATUS_EXECUTION_FAILED;
        goto restore_handle;
    }

    if (handle->gemm_vector_module) {
        CUresult result = cuModuleUnload(handle->gemm_vector_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_vector_module = NULL;
        handle->gemm_vector = NULL;
        handle->gemm_prefill = NULL;
        handle->gemm_prefill_256 = NULL;
    }
    if (handle->gemm_i8_module) {
        CUresult result = cuModuleUnload(handle->gemm_i8_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_i8_module = NULL;
        handle->gemm_i8 = NULL;
    }

    if (handle->gemm_double_module) {
        CUresult result = cuModuleUnload(handle->gemm_double_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_double_module = NULL;
        handle->gemm_double = NULL;
    }

    if (handle->gemm_grouped_module) {
        CUresult result = cuModuleUnload(handle->gemm_grouped_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_grouped_module = NULL;
        handle->gemm_grouped = NULL;
    }

    if (handle->gemm_complex_module) {
        CUresult result = cuModuleUnload(handle->gemm_complex_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemm_complex_module = NULL;
        handle->gemm_c32 = NULL;
        handle->gemm_c64 = NULL;
    }

    if (handle->batched_module) {
        CUresult result = cuModuleUnload(handle->batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->batched_module = NULL;
        handle->batched_gemm = NULL;
        handle->batched_gemm_tiled = NULL;
    }

    if (handle->batched_wide_module) {
        CUresult result = cuModuleUnload(handle->batched_wide_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->batched_wide_module = NULL;
        memset(handle->batched_wide_gemm, 0, sizeof(handle->batched_wide_gemm));
        memset(handle->strided_wide_gemm, 0, sizeof(handle->strided_wide_gemm));
    }

    if (handle->strsm_module) {
        CUresult result = cuModuleUnload(handle->strsm_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->strsm_module = NULL;
        handle->strsm_batched = NULL;
        handle->strsm_batched_v2 = NULL;
    }

    if (handle->lu_batched_module) {
        CUresult result = cuModuleUnload(handle->lu_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->lu_batched_module = NULL;
        handle->sgetrf_batched = NULL;
        handle->dgetrf_batched = NULL;
        handle->cgetrf_batched = NULL;
        handle->zgetrf_batched = NULL;
        handle->sgetrs_batched = NULL;
        handle->dgetrs_batched = NULL;
        handle->cgetrs_batched = NULL;
        handle->zgetrs_batched = NULL;
    }

    if (handle->geqrf_batched_module) {
        CUresult result = cuModuleUnload(handle->geqrf_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->geqrf_batched_module = NULL;
        memset(handle->geqrf_batched, 0, sizeof(handle->geqrf_batched));
    }

    if (handle->gels_batched_module) {
        CUresult result = cuModuleUnload(handle->gels_batched_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gels_batched_module = NULL;
        memset(handle->gels_batched, 0, sizeof(handle->gels_batched));
    }

    if (handle->trsm_typed_module) {
        CUresult result = cuModuleUnload(handle->trsm_typed_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->trsm_typed_module = NULL;
        handle->trsm_s32 = NULL;
        handle->trsm_d64 = NULL;
        handle->trsm_c32 = NULL;
        handle->trsm_z64 = NULL;
    }

    if (handle->vectors_module) {
        CUresult result = cuModuleUnload(handle->vectors_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->vectors_module = NULL;
        handle->vector_f32_host = NULL;
        handle->vector_f32_device = NULL;
        handle->gemv_f32_host = NULL;
        handle->gemv_f32_device = NULL;
    }

    if (handle->gemv_complex_module) {
        CUresult result = cuModuleUnload(handle->gemv_complex_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->gemv_complex_module = NULL;
        handle->gemv_c32 = NULL;
        handle->gemv_c64 = NULL;
    }

    if (handle->vectors_double_module) {
        CUresult result = cuModuleUnload(handle->vectors_double_module);
        if (result != CUDA_SUCCESS) {
            status = map_driver_error(result);
            goto restore_handle;
        }
        handle->vectors_double_module = NULL;
        handle->vector_f64_host = NULL;
        handle->vector_f64_device = NULL;
        handle->gemv_f64_host = NULL;
        handle->gemv_f64_device = NULL;
    }

    if (handle->reductions_scratch) {
        cudaError_t runtime_result = cudaFree(handle->reductions_scratch);
        if (runtime_result != cudaSuccess) {
            status = map_runtime_error(runtime_result);
            goto restore_handle;
        }
        handle->reductions_scratch = NULL;
        handle->reductions_pending = false;
    }

    if (handle->reductions_double_scratch) {
        cudaError_t runtime_result = cudaFree(handle->reductions_double_scratch);
        if (runtime_result != cudaSuccess) {
            status = map_runtime_error(runtime_result);
            goto restore_handle;
        }
        handle->reductions_double_scratch = NULL;
        handle->reductions_double_pending = false;
    }

    if (handle->reductions_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_module = NULL;
        handle->reduce_f32_partial = NULL;
        handle->reduce_f32_final = NULL;
    }

    if (handle->reductions_double_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_double_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_double_module = NULL;
        handle->reduce_f64_partial = NULL;
        handle->reduce_f64_final = NULL;
    }

    if (handle->reductions_complex_module) {
        CUresult module_result = cuModuleUnload(handle->reductions_complex_module);
        if (module_result != CUDA_SUCCESS) {
            status = map_driver_error(module_result);
            goto restore_handle;
        }
        handle->reductions_complex_module = NULL;
        handle->reduce_c32_partial = NULL;
        handle->reduce_c32_final = NULL;
        handle->reduce_c64_partial = NULL;
        handle->reduce_c64_final = NULL;
    }

    CUresult result = cuModuleUnload(handle->module);
    if (result != CUDA_SUCCESS) {
        status = map_driver_error(result);
        goto restore_handle;
    }

    if (handles_lock() != 0) {
        status = CUBLAS_STATUS_INTERNAL_ERROR;
        goto restore_handle;
    }
    link = &g_handles;
    while (*link && *link != handle)
        link = &(*link)->next;
    if (!*link) {
        handles_unlock();
        status = CUBLAS_STATUS_NOT_INITIALIZED;
        goto restore_handle;
    }
    if (lt_prepared)
        nvkCublasLtFinishClassicDestroy(handle, true);
    *link = handle->next;
    handle->magic = 0;
    handles_unlock();
    pthread_mutex_destroy(&handle->call_mutex);
    free(handle);
    return CUBLAS_STATUS_SUCCESS;

restore_handle:
    if (lt_prepared)
        nvkCublasLtFinishClassicDestroy(handle, false);
    if (handles_lock() == 0) {
        handle->destroying = false;
        handles_unlock();
    }
    return status;
}

cublasStatus_t
cublasSetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode != CUBLAS_POINTER_MODE_HOST && mode != CUBLAS_POINTER_MODE_DEVICE)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    handle->pointer_mode = mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetPointerMode_v2(cublasHandle_t candidate, cublasPointerMode_t *mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->pointer_mode;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetStream_v2(cublasHandle_t candidate, cudaStream_t stream)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (stream) {
        unsigned int flags = 0;
        CUresult result = cuStreamGetFlags((CUstream)stream, &flags);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
    }
    if ((handle->reductions_pending || handle->reductions_double_pending) &&
        handle->stream != stream) {
        CUresult result = cuStreamSynchronize((CUstream)handle->stream);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
        handle->reductions_pending = false;
        handle->reductions_double_pending = false;
    }
    handle->stream = stream;
    /* NVIDIA documents this as unconditional, including when the same stream
     * is selected again. A subsequent SetWorkspace call is required to opt
     * back into a user-owned buffer. */
    handle->workspace = NULL;
    handle->workspace_size = 0;
    handle->workspace_is_set = false;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasGetStream_v2(cublasHandle_t candidate, cudaStream_t *stream)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!stream)
        return CUBLAS_STATUS_INVALID_VALUE;
    *stream = handle->stream;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetWorkspace_v2(cublasHandle_t candidate,
                      void *workspace,
                      size_t workspace_size_in_bytes)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (workspace_size_in_bytes != 0 && !workspace)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (workspace && ((uintptr_t)workspace & (uintptr_t)255) != 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (workspace && !device_range_contains((CUdeviceptr)(uintptr_t)workspace,
                                            workspace_size_in_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* This subset's GEMM kernel needs no scratch storage. Keep the real
     * handle configuration and validate the caller's device range so that
     * clients can use the standard API safely. */
    handle->workspace = workspace;
    handle->workspace_size = workspace_size_in_bytes;
    handle->workspace_is_set = true;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSetMathMode(cublasHandle_t candidate, cublasMath_t mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (mode == CUBLAS_DEFAULT_MATH || mode == CUBLAS_TF32_TENSOR_OP_MATH) {
        handle->math_mode = mode;
        return CUBLAS_STATUS_SUCCESS;
    }

    /* Known modes and reduced-precision flags outside this subset are
     * deliberately rejected. Unknown bits are invalid enum values. */
    if (mode == CUBLAS_TENSOR_OP_MATH || mode == CUBLAS_PEDANTIC_MATH ||
        mode == CUBLAS_FP32_EMULATED_BF16X9_MATH ||
        mode == CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION ||
        ((int)mode >= 0 && (((unsigned int)mode & ~23u) == 0)))
        return CUBLAS_STATUS_NOT_SUPPORTED;
    return CUBLAS_STATUS_INVALID_VALUE;
}

cublasStatus_t
cublasGetMathMode(cublasHandle_t candidate, cublasMath_t *mode)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!mode)
        return CUBLAS_STATUS_INVALID_VALUE;
    *mode = handle->math_mode;
    return CUBLAS_STATUS_SUCCESS;
}

struct gemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    int op_a, op_b;
    int input_dtype, output_dtype;
    size_t b_element_size, c_element_size;
    float alpha, beta;
    uint32_t integer_alpha, integer_beta;
    CUdeviceptr device_alpha, device_beta;
    unsigned int grid_x, grid_y;
    bool integer;
    bool use_inputs;
};

static float
read_half_gemm_scale(const void *scale)
{
    _Float16 value;
    memcpy(&value, scale, sizeof(value));
    return (float)value;
}

static cublasStatus_t
submit_gemm_i8(const struct gemm_plan *plan, CUdeviceptr a, CUdeviceptr b,
               CUdeviceptr c, unsigned int pointer_batch_count)
{
    size_t count;
    if (!size_multiply((size_t)plan->m, (size_t)plan->n, &count) ||
        !size_multiply(count, pointer_batch_count ? pointer_batch_count : 1, &count))
        return CUBLAS_STATUS_INVALID_VALUE;

    cublasStatus_t status = ensure_gemm_i8_kernel(plan->handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    nvk_cublas_gemm_i8_params params = {
        .a = a, .b = b, .c = c,
        .device_alpha = plan->device_alpha, .device_beta = plan->device_beta,
        .m = (uint32_t)plan->m, .n = (uint32_t)plan->n,
        .k = plan->use_inputs ? (uint32_t)plan->k : 0,
        .a_row = plan->op_a ? (uint32_t)plan->lda : 1,
        .a_inner = plan->op_a ? 1 : (uint32_t)plan->lda,
        .b_inner = plan->op_b ? (uint32_t)plan->ldb : 1,
        .b_column = plan->op_b ? 1 : (uint32_t)plan->ldb,
        .ldc = (uint32_t)plan->ldc,
        .alpha = plan->integer_alpha, .beta = plan->integer_beta,
        .batch_count = pointer_batch_count,
    };
    const unsigned int threads = 128;
    const size_t blocks = count / threads + (count % threads != 0);
    const unsigned int grid_x = blocks > 65535 ? 65535 : (unsigned int)blocks;
    void *arguments[] = { &params };
    return map_driver_error(cuLaunchKernel(plan->handle->gemm_i8,
                                           grid_x, 1, 1, threads, 1, 1, 0,
                                           (CUstream)plan->handle->stream,
                                           arguments, NULL));
}

static cublasStatus_t
submit_gemm(const struct gemm_plan *plan,
            CUdeviceptr device_a,
            CUdeviceptr device_b,
            CUdeviceptr device_c)
{
    if (plan->integer)
        return submit_gemm_i8(plan, device_a, device_b, device_c, 0);

    if (plan->handle->gemm_prefill && plan->use_inputs && plan->op_a && !plan->op_b &&
        plan->input_dtype == NVK_GEMM_TYPE_F16 && plan->output_dtype == NVK_GEMM_TYPE_F16 &&
        plan->alpha == 1.0f && plan->beta == 0.0f && plan->lda == plan->k &&
        plan->ldb == plan->k && plan->ldc == plan->m && plan->n >= 8 && plan->n <= 128 &&
        plan->k >= 128 && plan->k % 32 == 0 && plan->m % NVK_GEMM_PREFILL_ROWS == 0 &&
        plan->m / NVK_GEMM_PREFILL_ROWS <= 65535u) {
        nvk_cublas_gemm_prefill_params params = {
            .a = device_a, .b = device_b, .c = device_c,
            .m = (uint32_t)plan->m, .n = (uint32_t)plan->n, .k = (uint32_t)plan->k
        };
        void *args[] = {&params};
        /* Only the measured short projections benefit from eight warps.
         * Keep the four-warp entry for longer prompts and older images. */
        const bool wide = plan->handle->gemm_prefill_256 &&
            ((params.m == 1024 && params.n <= 48 &&
              (params.k == 1024 || params.k == 2048 || params.k == 3072)) ||
             ((params.m == 2048 || params.m == 3072) && params.n <= 32 && params.k == 1024));
        CUfunction kernel = wide ? plan->handle->gemm_prefill_256 : plan->handle->gemm_prefill;
        return map_driver_error(cuLaunchKernel(kernel,
            params.m / NVK_GEMM_PREFILL_ROWS, 1 + (params.n - 1) / NVK_GEMM_PREFILL_COLS,
            1, wide ? 256 : 128, 1, 1, 0, (CUstream)plan->handle->stream, args, NULL));
    }

    /* A^T x and x^T B both reduce contiguous columns. The caller has
     * checked every input/output span, including each strided batch. */
    const bool column = plan->n == 1 && plan->op_a && (!plan->op_b || plan->ldb == 1);
    const bool row = plan->m == 1 && !plan->op_b && (plan->op_a || plan->lda == 1);
    if (plan->handle->gemm_vector && plan->use_inputs && plan->k >= 128 &&
        (column || row) && plan->input_dtype == plan->output_dtype &&
        (plan->input_dtype == NVK_GEMM_TYPE_F16 || plan->input_dtype == NVK_GEMM_TYPE_BF16)) {
        nvk_cublas_gemm_vector_params params = {
            .matrix = column ? device_a : device_b,
            .vector = column ? device_b : device_a,
            .output = device_c,
            .rows = (uint32_t)(column ? plan->m : plan->n),
            .inner = (uint32_t)plan->k,
            .matrix_stride = (uint32_t)(column ? plan->lda : plan->ldb),
            .output_stride = column ? 1u : (uint32_t)plan->ldc,
            .type = (uint32_t)plan->input_dtype,
            .alpha = plan->alpha, .beta = plan->beta
        };
        unsigned int blocks = 1 + (params.rows - 1) / (NVK_GEMM_VECTOR_THREADS / 32);
        void *args[] = {&params};
        return map_driver_error(cuLaunchKernel(plan->handle->gemm_vector,
            blocks > 65535 ? 65535 : blocks, 1, 1, NVK_GEMM_VECTOR_THREADS, 1, 1,
            0, (CUstream)plan->handle->stream, args, NULL));
    }

    int kernel_m = plan->m, kernel_n = plan->n;
    int kernel_k = plan->use_inputs ? plan->k : 0;
    int kernel_lda = plan->lda, kernel_ldb = plan->ldb, kernel_ldc = plan->ldc;
    int op_a = plan->op_a, op_b = plan->op_b;
    int input_dtype = plan->input_dtype, output_dtype = plan->output_dtype;
    float kernel_alpha = kernel_k == 0 ? 1.0f : plan->alpha;
    float kernel_beta = plan->beta;
    void *parameters[] = {
        &device_a, &device_b, &device_c,
        &kernel_m, &kernel_n, &kernel_k,
        &kernel_lda, &kernel_ldb, &kernel_ldc,
        &kernel_alpha, &kernel_beta,
        &op_a, &op_b, &input_dtype, &output_dtype
    };
    /* One 16x16 tile per block puts N/16 blocks on grid Y, which Vulkan
     * caps at 65535: llama.cpp's large batched products (N = 2,105,344)
     * failed to launch. Wide products run as column slices instead, each
     * with B and C advanced to its first column. */
    const int max_columns = 65535 * 16;
    CUresult result = CUDA_SUCCESS;
    if (plan->n <= max_columns) {
        result = cuLaunchKernel(plan->handle->gemm,
                                plan->grid_x, plan->grid_y, 1,
                                16, 16, 1,
                                0, (CUstream)plan->handle->stream, parameters, NULL);
        return map_driver_error(result);
    }
    for (int column = 0; column < plan->n;) {
        int slice_n = plan->n - column < max_columns ? plan->n - column : max_columns;
        CUdeviceptr slice_b = device_b +
            (CUdeviceptr)((uint64_t)column * (op_b == 0 ? (uint64_t)kernel_ldb : 1u) *
                          plan->b_element_size);
        CUdeviceptr slice_c = device_c +
            (CUdeviceptr)((uint64_t)column * (uint64_t)kernel_ldc * plan->c_element_size);
        void *slice_parameters[] = {
            &device_a, &slice_b, &slice_c,
            &kernel_m, &slice_n, &kernel_k,
            &kernel_lda, &kernel_ldb, &kernel_ldc,
            &kernel_alpha, &kernel_beta,
            &op_a, &op_b, &input_dtype, &output_dtype
        };
        result = cuLaunchKernel(plan->handle->gemm,
                                plan->grid_x, ((unsigned int)slice_n + 15u) / 16u, 1,
                                16, 16, 1,
                                0, (CUstream)plan->handle->stream, slice_parameters, NULL);
        if (result != CUDA_SUCCESS)
            break;
        column += slice_n;
    }
    return map_driver_error(result);
}

static bool
batch_device_pointer(CUdeviceptr base,
                     long long stride,
                     int batch_index,
                     size_t element_size,
                     CUdeviceptr *pointer_out)
{
    uint64_t stride_elements;
    uint64_t element_offset;
    uint64_t byte_offset;
    uint64_t index = (uint64_t)batch_index;

    if (!pointer_out || stride == 0 || batch_index < 0 || element_size == 0)
        return false;
    if (stride < 0)
        stride_elements = (uint64_t)(-(stride + 1)) + 1u;
    else
        stride_elements = (uint64_t)stride;
    if (index != 0 && stride_elements > UINT64_MAX / index)
        return false;
    element_offset = stride_elements * index;
    if (element_offset > UINT64_MAX / (uint64_t)element_size)
        return false;
    byte_offset = element_offset * (uint64_t)element_size;

    if (stride < 0) {
        if (base < byte_offset)
            return false;
        *pointer_out = base - byte_offset;
    } else {
        if (base > UINT64_MAX - byte_offset)
            return false;
        *pointer_out = base + byte_offset;
    }
    return true;
}

static uint64_t
stride_magnitude(long long stride)
{
    if (stride < 0)
        return (uint64_t)(-(stride + 1)) + 1u;
    return (uint64_t)stride;
}

static bool
c_batches_overlap(uint64_t m, uint64_t n, uint64_t leading_dimension,
                  uint64_t span_elements, long long stride_c, uint64_t batch_count)
{
    const uint64_t stride = stride_magnitude(stride_c);
    const uint64_t max_column_delta = n - 1;
    const uint64_t row_overlap = m - 1;
    uint64_t max_batch_delta;

    if (batch_count <= 1 || stride >= span_elements)
        return false;
    if (stride < m)
        return true;

    /* Non-neighboring matrices can collide even when adjacent batches do not.
     * No collision is possible once the pointer displacement reaches beyond
     * the span containing the last matrix element. */
    max_batch_delta = (span_elements - 1) / stride;
    if (max_batch_delta > (batch_count - 1))
        max_batch_delta = (batch_count - 1);

    for (uint64_t distance = 1; distance <= max_batch_delta; distance++) {
        uint64_t delta = distance * stride;
        uint64_t column_delta = delta / leading_dimension;
        uint64_t row_delta = delta % leading_dimension;

        if (column_delta <= max_column_delta && row_delta <= row_overlap)
            return true;
        if (row_delta != 0 && column_delta < max_column_delta &&
            leading_dimension - row_delta <= row_overlap)
            return true;
    }
    return false;
}

struct gemm_matrix_layout {
    size_t span_bytes, column_bytes, column_step;
};

static bool
describe_gemm_matrix(int64_t rows, int64_t columns, int64_t ld, size_t element_bytes,
                     struct gemm_matrix_layout *matrix)
{
    if (!matrix_span(rows, columns, ld, element_bytes, &matrix->span_bytes))
        return false;
    matrix->column_bytes = (size_t)rows * element_bytes;
    matrix->column_step = columns > 1 ? (size_t)ld * element_bytes : 0;
    return true;
}

static bool
gemm_matrix_accessible(CUdeviceptr base, const struct gemm_matrix_layout *matrix, bool write)
{
    if (gemm_range_accessible(base, matrix->span_bytes, write))
        return true;
    /* Padding between active columns need not be backed by physical memory. */
    if (matrix->column_step <= matrix->column_bytes || !device_range_contains(base, matrix->span_bytes))
        return false;
    size_t last = matrix->span_bytes - matrix->column_bytes;
    for (size_t column = 0; ; column += matrix->column_step) {
        if (!gemm_range_accessible(base + column, matrix->column_bytes, write))
            return false;
        if (column == last)
            return true;
    }
}

static bool
validate_gemm_strides(CUdeviceptr base, long long stride, uint64_t count,
                      size_t element_bytes, size_t alignment, const struct gemm_matrix_layout *matrix,
                      bool write, uint64_t *step_bytes)
{
    if (!base || base % alignment != 0)
        return false;
    if (count == 1) {
        if (step_bytes)
            *step_bytes = 0;
        return gemm_matrix_accessible(base, matrix, write);
    }

    size_t step, displacement;
    if (!size_multiply(stride_magnitude(stride), element_bytes, &step) ||
        step % alignment != 0 ||
        !size_multiply(step, (size_t)(count - 1), &displacement) ||
        (stride < 0 ? displacement > base : displacement > UINT64_MAX - base))
        return false;

    const uint64_t signed_step = stride < 0 ? UINT64_C(0) - step : step;
    if (step_bytes)
        *step_bytes = signed_step;
    const CUdeviceptr low = stride < 0 ? base - displacement : base;
    if (displacement <= SIZE_MAX - matrix->span_bytes &&
        gemm_range_accessible(low, displacement + matrix->span_bytes, write))
        return true;
    for (uint64_t i = 0; i < count; ++i)
        if (!gemm_matrix_accessible(base + i * signed_step, matrix, write))
            return false;
    return true;
}

struct dgemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    uint32_t op_a, op_b;
    int batch_count;
    long long stride_a, stride_b, stride_c;
    struct gemm_matrix_layout a, b, c;
    size_t matrix_elements, total_elements;
    double alpha, beta;
    bool no_op;
    bool read_inputs;
};

static cublasStatus_t
prepare_dgemm(cublasHandle_t candidate,
              cublasOperation_t transa,
              cublasOperation_t transb,
              int m,
              int n,
              int k,
              const double *alpha,
              int lda,
              long long stride_a,
              int ldb,
              long long stride_b,
              const double *beta,
              int ldc,
              long long stride_c,
              int batch_count,
              bool strided,
              struct dgemm_plan *plan,
              cublas_handle_scope *scope)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle, scope);
    int a_rows, a_columns, b_rows, b_columns;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!plan || !alpha || !beta ||
        (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || batch_count < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (strided && (stride_a == 0 || stride_b == 0 || stride_c == 0))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(plan, 0, sizeof(*plan));
    plan->handle = handle;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldb = ldb;
    plan->ldc = ldc;
    plan->op_a = transa == CUBLAS_OP_N ? 0u : 1u;
    plan->op_b = transb == CUBLAS_OP_N ? 0u : 1u;
    plan->batch_count = strided ? batch_count : 1;
    plan->stride_a = strided ? stride_a : 0;
    plan->stride_b = strided ? stride_b : 0;
    plan->stride_c = strided ? stride_c : 0;
    plan->no_op = m == 0 || n == 0 || plan->batch_count == 0;
    plan->alpha = 0.0;
    plan->beta = 0.0;
    plan->read_inputs = true;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        plan->alpha = *alpha;
        plan->beta = *beta;
        plan->read_inputs = plan->alpha != 0.0;
    } else if (handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (!describe_gemm_matrix(m, n, ldc, sizeof(double), &plan->c) ||
        !size_multiply((size_t)m, (size_t)n, &plan->matrix_elements) ||
        !size_multiply(plan->matrix_elements, (size_t)plan->batch_count,
                       &plan->total_elements))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && k != 0 &&
        (!describe_gemm_matrix(a_rows, a_columns, lda, sizeof(double), &plan->a) ||
         !describe_gemm_matrix(b_rows, b_columns, ldb, sizeof(double), &plan->b)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_dgemm_addresses(const struct dgemm_plan *plan,
                         const double *alpha,
                         const double *a,
                         const double *b,
                         const double *beta,
                         double *c)
{
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;

    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;
    if (plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
        CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
        if ((device_alpha & (sizeof(double) - 1u)) != 0 ||
            (device_beta & (sizeof(double) - 1u)) != 0 ||
            !gemm_range_accessible(device_alpha, sizeof(double), false) ||
            !gemm_range_accessible(device_beta, sizeof(double), false))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    const uint64_t count = (uint64_t)plan->batch_count;
    const size_t bytes = sizeof(double);
    if (c_batches_overlap(plan->m, plan->n, plan->ldc, plan->c.span_bytes / bytes,
                          plan->stride_c, count) ||
        !validate_gemm_strides(device_c, plan->stride_c, count, bytes, bytes, &plan->c, true, NULL))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && plan->k != 0 &&
        (!validate_gemm_strides(device_a, plan->stride_a, count, bytes, bytes, &plan->a, false, NULL) ||
         !validate_gemm_strides(device_b, plan->stride_b, count, bytes, bytes, &plan->b, false, NULL)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_dgemm(const struct dgemm_plan *plan,
             const double *alpha,
             const double *a,
             const double *b,
             const double *beta,
             double *c)
{
    const CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    const CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    const CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    const bool device_scalars = plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
    const unsigned int grid_x = ((unsigned int)plan->m + 15u) / 16u;
    cublasStatus_t status = ensure_gemm_double_kernel(plan->handle);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    for (uint64_t batch_base = 0;
         batch_base < (uint64_t)plan->batch_count;) {
        uint64_t batches_left = (uint64_t)plan->batch_count - batch_base;
        unsigned int grid_z = (unsigned int)(batches_left < 65535u
                                                  ? batches_left : 65535u);
        for (uint64_t column_base = 0;
             column_base < (uint64_t)plan->n;) {
            uint64_t columns_left = (uint64_t)plan->n - column_base;
            unsigned int grid_y = (unsigned int)((columns_left + 15u) / 16u);
            nvk_cublas_gemm_f64_params params;
            void *kernel_parameters[] = { &params };
            CUresult driver_result;

            if (grid_y > 65535u)
                grid_y = 65535u;
            memset(&params, 0, sizeof(params));
            params.a = (uint64_t)device_a;
            params.b = (uint64_t)device_b;
            params.c = (uint64_t)device_c;
            params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
            params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
            params.m = (uint32_t)plan->m;
            params.n = (uint32_t)plan->n;
            params.k = (uint32_t)plan->k;
            params.lda = (uint32_t)plan->lda;
            params.ldb = (uint32_t)plan->ldb;
            params.ldc = (uint32_t)plan->ldc;
            params.op_a = plan->op_a;
            params.op_b = plan->op_b;
            params.batch_count = (uint32_t)plan->batch_count;
            params.stride_a = (int64_t)plan->stride_a;
            params.stride_b = (int64_t)plan->stride_b;
            params.stride_c = (int64_t)plan->stride_c;
            params.batch_base = batch_base;
            params.column_base = column_base;
            params.alpha_value = device_scalars ? 0.0 : plan->alpha;
            params.beta_value = device_scalars ? 0.0 : plan->beta;
            params.pointer_mode = device_scalars ? 1u : 0u;
            params.read_inputs = plan->read_inputs ? 1u : 0u;

            driver_result = cuLaunchKernel(plan->handle->gemm_double,
                                           grid_x, grid_y, grid_z,
                                           16, 16, 1,
                                           0, (CUstream)plan->handle->stream,
                                           kernel_parameters, NULL);
            if (driver_result != CUDA_SUCCESS)
                return map_driver_error(driver_result);
            column_base += (uint64_t)grid_y * 16u;
        }
        batch_base += grid_z;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
dgemm_impl(cublasHandle_t handle,
           cublasOperation_t transa,
           cublasOperation_t transb,
           int m,
           int n,
           int k,
           const double *alpha,
           const double *a,
           int lda,
           long long stride_a,
           const double *b,
           int ldb,
           long long stride_b,
           const double *beta,
           double *c,
           int ldc,
           long long stride_c,
           int batch_count,
           bool strided)
{
    struct dgemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = prepare_dgemm(handle, transa, transb, m, n, k,
                                          alpha, lda, stride_a,
                                          ldb, stride_b, beta, ldc,
                                          stride_c, batch_count, strided, &plan,
                                          &scope);
    if (status != CUBLAS_STATUS_SUCCESS || plan.no_op)
        return status;
    status = validate_dgemm_addresses(&plan, alpha, a, b, beta, c);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_dgemm(&plan, alpha, a, b, beta, c);
}

cublasStatus_t
cublasDgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const double *alpha,
               const double *a,
               int lda,
               const double *b,
               int ldb,
               const double *beta,
               double *c,
               int ldc)
{
    return dgemm_impl(handle, transa, transb, m, n, k,
                      alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                      1, false);
}

cublasStatus_t
cublasDgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const double *alpha,
                          const double *a,
                          int lda,
                          long long int stride_a,
                          const double *b,
                          int ldb,
                          long long int stride_b,
                          const double *beta,
                          double *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return dgemm_impl(handle, transa, transb, m, n, k,
                      alpha, a, lda, stride_a, b, ldb, stride_b,
                      beta, c, ldc, stride_c, batch_count, true);
}

struct complex_gemm_plan {
    cublasHandle_t handle;
    int m, n, k;
    int lda, ldb, ldc;
    uint32_t op_a, op_b;
    int batch_count;
    long long stride_a, stride_b, stride_c;
    size_t element_size;
    struct gemm_matrix_layout a, b, c;
    size_t matrix_elements, total_elements;
    double alpha_real, alpha_imag;
    double beta_real, beta_imag;
    bool is_double;
    bool no_op;
    bool read_inputs;
};

static cublasStatus_t
prepare_complex_gemm(cublasHandle_t candidate,
                     cublasOperation_t transa,
                     cublasOperation_t transb,
                     int m,
                     int n,
                     int k,
                     const void *alpha,
                     int lda,
                     long long stride_a,
                     int ldb,
                     long long stride_b,
                     const void *beta,
                     int ldc,
                     long long stride_c,
                     int batch_count,
                     bool is_double,
                     bool strided,
                     struct complex_gemm_plan *plan,
                     cublas_handle_scope *scope)
{
    cublasHandle_t handle;
    cublasStatus_t status = validate_handle(candidate, &handle, scope);
    int a_rows, a_columns, b_rows, b_columns;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!plan || !alpha || !beta ||
        (transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || batch_count < 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (strided && (stride_a == 0 || stride_b == 0 || stride_c == 0))
        return CUBLAS_STATUS_INVALID_VALUE;

    memset(plan, 0, sizeof(*plan));
    plan->handle = handle;
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->lda = lda;
    plan->ldb = ldb;
    plan->ldc = ldc;
    plan->op_a = (uint32_t)transa;
    plan->op_b = (uint32_t)transb;
    plan->batch_count = strided ? batch_count : 1;
    plan->stride_a = strided ? stride_a : 0;
    plan->stride_b = strided ? stride_b : 0;
    plan->stride_c = strided ? stride_c : 0;
    plan->element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    plan->is_double = is_double;
    plan->no_op = m == 0 || n == 0 || plan->batch_count == 0;
    plan->read_inputs = true;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_double) {
            const cuDoubleComplex *alpha_value = (const cuDoubleComplex *)alpha;
            const cuDoubleComplex *beta_value = (const cuDoubleComplex *)beta;
            plan->alpha_real = alpha_value->x;
            plan->alpha_imag = alpha_value->y;
            plan->beta_real = beta_value->x;
            plan->beta_imag = beta_value->y;
        } else {
            const cuComplex *alpha_value = (const cuComplex *)alpha;
            const cuComplex *beta_value = (const cuComplex *)beta;
            plan->alpha_real = alpha_value->x;
            plan->alpha_imag = alpha_value->y;
            plan->beta_real = beta_value->x;
            plan->beta_imag = beta_value->y;
        }
        plan->read_inputs = plan->alpha_real != 0.0 || plan->alpha_imag != 0.0;
    } else if (handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE) {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    a_rows = transa == CUBLAS_OP_N ? m : k;
    a_columns = transa == CUBLAS_OP_N ? k : m;
    b_rows = transb == CUBLAS_OP_N ? k : n;
    b_columns = transb == CUBLAS_OP_N ? n : k;
    if (lda < (a_rows > 1 ? a_rows : 1) ||
        ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;

    if (!describe_gemm_matrix(m, n, ldc, plan->element_size, &plan->c) ||
        !size_multiply((size_t)m, (size_t)n, &plan->matrix_elements) ||
        !size_multiply(plan->matrix_elements, (size_t)plan->batch_count,
                       &plan->total_elements))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && k != 0 &&
        (!describe_gemm_matrix(a_rows, a_columns, lda, plan->element_size, &plan->a) ||
         !describe_gemm_matrix(b_rows, b_columns, ldb, plan->element_size, &plan->b)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_complex_gemm_addresses(const struct complex_gemm_plan *plan,
                                const void *alpha,
                                const void *a,
                                const void *b,
                                const void *beta,
                                void *c)
{
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;

    if (plan->no_op)
        return CUBLAS_STATUS_SUCCESS;
    if (plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
        CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
        if ((device_alpha & (plan->element_size - 1u)) != 0 ||
            (device_beta & (plan->element_size - 1u)) != 0 ||
            !gemm_range_accessible(device_alpha, plan->element_size, false) ||
            !gemm_range_accessible(device_beta, plan->element_size, false))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    const uint64_t count = (uint64_t)plan->batch_count;
    const size_t bytes = plan->element_size;
    if (c_batches_overlap(plan->m, plan->n, plan->ldc, plan->c.span_bytes / bytes,
                          plan->stride_c, count) ||
        !validate_gemm_strides(device_c, plan->stride_c, count, bytes, bytes, &plan->c, true, NULL))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (plan->read_inputs && plan->k != 0 &&
        (!validate_gemm_strides(device_a, plan->stride_a, count, bytes, bytes, &plan->a, false, NULL) ||
         !validate_gemm_strides(device_b, plan->stride_b, count, bytes, bytes, &plan->b, false, NULL)))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_complex_gemm(const struct complex_gemm_plan *plan,
                    const void *alpha,
                    const void *a,
                    const void *b,
                    const void *beta,
                    void *c)
{
    const CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    const CUdeviceptr device_b = (CUdeviceptr)(uintptr_t)b;
    const CUdeviceptr device_c = (CUdeviceptr)(uintptr_t)c;
    const bool device_scalars = plan->handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
    const unsigned int grid_x = ((unsigned int)plan->m + 15u) / 16u;
    cublasStatus_t status = ensure_gemm_complex_kernels(plan->handle);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    for (uint64_t batch_base = 0;
         batch_base < (uint64_t)plan->batch_count;) {
        uint64_t batches_left = (uint64_t)plan->batch_count - batch_base;
        unsigned int grid_z = (unsigned int)(batches_left < 65535u
                                                  ? batches_left : 65535u);
        for (uint64_t column_base = 0;
             column_base < (uint64_t)plan->n;) {
            uint64_t columns_left = (uint64_t)plan->n - column_base;
            unsigned int grid_y = (unsigned int)((columns_left + 15u) / 16u);
            CUresult driver_result;

            if (grid_y > 65535u)
                grid_y = 65535u;
            if (plan->is_double) {
                nvk_cublas_gemm_c64_params params;
                void *kernel_parameters[] = { &params };
                memset(&params, 0, sizeof(params));
                params.a = (uint64_t)device_a;
                params.b = (uint64_t)device_b;
                params.c = (uint64_t)device_c;
                params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
                params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
                params.m = (uint32_t)plan->m;
                params.n = (uint32_t)plan->n;
                params.k = (uint32_t)plan->k;
                params.lda = (uint32_t)plan->lda;
                params.ldb = (uint32_t)plan->ldb;
                params.ldc = (uint32_t)plan->ldc;
                params.op_a = plan->op_a;
                params.op_b = plan->op_b;
                params.batch_count = (uint32_t)plan->batch_count;
                params.stride_a = (int64_t)plan->stride_a;
                params.stride_b = (int64_t)plan->stride_b;
                params.stride_c = (int64_t)plan->stride_c;
                params.batch_base = batch_base;
                params.column_base = column_base;
                params.alpha_real = device_scalars ? 0.0 : plan->alpha_real;
                params.alpha_imag = device_scalars ? 0.0 : plan->alpha_imag;
                params.beta_real = device_scalars ? 0.0 : plan->beta_real;
                params.beta_imag = device_scalars ? 0.0 : plan->beta_imag;
                params.pointer_mode = device_scalars ? 1u : 0u;
                params.read_inputs = plan->read_inputs ? 1u : 0u;
                driver_result = cuLaunchKernel(plan->handle->gemm_c64,
                                               grid_x, grid_y, grid_z,
                                               16, 16, 1,
                                               0, (CUstream)plan->handle->stream,
                                               kernel_parameters, NULL);
            } else {
                nvk_cublas_gemm_c32_params params;
                void *kernel_parameters[] = { &params };
                memset(&params, 0, sizeof(params));
                params.a = (uint64_t)device_a;
                params.b = (uint64_t)device_b;
                params.c = (uint64_t)device_c;
                params.alpha_pointer = device_scalars ? (uint64_t)(uintptr_t)alpha : 0;
                params.beta_pointer = device_scalars ? (uint64_t)(uintptr_t)beta : 0;
                params.m = (uint32_t)plan->m;
                params.n = (uint32_t)plan->n;
                params.k = (uint32_t)plan->k;
                params.lda = (uint32_t)plan->lda;
                params.ldb = (uint32_t)plan->ldb;
                params.ldc = (uint32_t)plan->ldc;
                params.op_a = plan->op_a;
                params.op_b = plan->op_b;
                params.batch_count = (uint32_t)plan->batch_count;
                params.stride_a = (int64_t)plan->stride_a;
                params.stride_b = (int64_t)plan->stride_b;
                params.stride_c = (int64_t)plan->stride_c;
                params.batch_base = batch_base;
                params.column_base = column_base;
                params.alpha_real = device_scalars ? 0.0f : (float)plan->alpha_real;
                params.alpha_imag = device_scalars ? 0.0f : (float)plan->alpha_imag;
                params.beta_real = device_scalars ? 0.0f : (float)plan->beta_real;
                params.beta_imag = device_scalars ? 0.0f : (float)plan->beta_imag;
                params.pointer_mode = device_scalars ? 1u : 0u;
                params.read_inputs = plan->read_inputs ? 1u : 0u;
                driver_result = cuLaunchKernel(plan->handle->gemm_c32,
                                               grid_x, grid_y, grid_z,
                                               16, 16, 1,
                                               0, (CUstream)plan->handle->stream,
                                               kernel_parameters, NULL);
            }
            if (driver_result != CUDA_SUCCESS)
                return map_driver_error(driver_result);
            column_base += (uint64_t)grid_y * 16u;
        }
        batch_base += grid_z;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
complex_gemm_impl(cublasHandle_t handle,
                  cublasOperation_t transa,
                  cublasOperation_t transb,
                  int m,
                  int n,
                  int k,
                  const void *alpha,
                  const void *a,
                  int lda,
                  long long stride_a,
                  const void *b,
                  int ldb,
                  long long stride_b,
                  const void *beta,
                  void *c,
                  int ldc,
                  long long stride_c,
                  int batch_count,
                  bool is_double,
                  bool strided)
{
    struct complex_gemm_plan plan;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = prepare_complex_gemm(
        handle, transa, transb, m, n, k, alpha, lda, stride_a,
        ldb, stride_b, beta, ldc, stride_c, batch_count,
        is_double, strided, &plan, &scope);
    if (status != CUBLAS_STATUS_SUCCESS || plan.no_op)
        return status;
    status = validate_complex_gemm_addresses(&plan, alpha, a, b, beta, c);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_complex_gemm(&plan, alpha, a, b, beta, c);
}

cublasStatus_t
cublasCgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const cuComplex *alpha,
               const cuComplex *a,
               int lda,
               const cuComplex *b,
               int ldb,
               const cuComplex *beta,
               cuComplex *c,
               int ldc)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                             1, false, false);
}

cublasStatus_t
cublasZgemm_v2(cublasHandle_t handle,
               cublasOperation_t transa,
               cublasOperation_t transb,
               int m,
               int n,
               int k,
               const cuDoubleComplex *alpha,
               const cuDoubleComplex *a,
               int lda,
               const cuDoubleComplex *b,
               int ldb,
               const cuDoubleComplex *beta,
               cuDoubleComplex *c,
               int ldc)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, 0, b, ldb, 0, beta, c, ldc, 0,
                             1, true, false);
}

cublasStatus_t
cublasCgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const cuComplex *alpha,
                          const cuComplex *a,
                          int lda,
                          long long int stride_a,
                          const cuComplex *b,
                          int ldb,
                          long long int stride_b,
                          const cuComplex *beta,
                          cuComplex *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, stride_a, b, ldb, stride_b,
                             beta, c, ldc, stride_c, batch_count, false, true);
}

cublasStatus_t
cublasZgemmStridedBatched(cublasHandle_t handle,
                          cublasOperation_t transa,
                          cublasOperation_t transb,
                          int m,
                          int n,
                          int k,
                          const cuDoubleComplex *alpha,
                          const cuDoubleComplex *a,
                          int lda,
                          long long int stride_a,
                          const cuDoubleComplex *b,
                          int ldb,
                          long long int stride_b,
                          const cuDoubleComplex *beta,
                          cuDoubleComplex *c,
                          int ldc,
                          long long int stride_c,
                          int batch_count)
{
    return complex_gemm_impl(handle, transa, transb, m, n, k,
                             alpha, a, lda, stride_a, b, ldb, stride_b,
                             beta, c, ldc, stride_c, batch_count, true, true);
}

static bool
vector_span_bytes(int count, int increment, size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, sizeof(float), bytes_out);
}

static cublasStatus_t
read_or_defer_scalar(cublasHandle_t handle,
                     const float *scalar,
                     uint64_t *device_pointer_out,
                     float *host_value_out)
{
    CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)scalar;

    if (!scalar || !device_pointer_out || !host_value_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *device_pointer_out = 0;
    *host_value_out = 0.0f;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((pointer & 3u) != 0 || !device_range_contains(pointer, sizeof(float)))
            return CUBLAS_STATUS_INVALID_VALUE;
        *device_pointer_out = (uint64_t)pointer;
    } else {
        memcpy(host_value_out, scalar, sizeof(*host_value_out));
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_float_vector(CUdeviceptr pointer, int count, int increment)
{
    size_t bytes;

    if ((pointer & 3u) != 0 ||
        !vector_span_bytes(count, increment, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
double_vector_span_bytes(int count, int increment, size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, sizeof(double), bytes_out);
}

static cublasStatus_t
read_or_defer_double_scalar(cublasHandle_t handle,
                            const double *scalar,
                            uint64_t *device_pointer_out,
                            double *host_value_out)
{
    CUdeviceptr pointer = (CUdeviceptr)(uintptr_t)scalar;

    if (!scalar || !device_pointer_out || !host_value_out)
        return CUBLAS_STATUS_INVALID_VALUE;
    *device_pointer_out = 0;
    *host_value_out = 0.0;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((pointer & 7u) != 0 || !device_range_contains(pointer, sizeof(double)))
            return CUBLAS_STATUS_INVALID_VALUE;
        *device_pointer_out = (uint64_t)pointer;
    } else {
        memcpy(host_value_out, scalar, sizeof(*host_value_out));
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
validate_double_vector(CUdeviceptr pointer, int count, int increment)
{
    size_t bytes;

    if ((pointer & 7u) != 0 ||
        !double_vector_span_bytes(count, increment, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

static bool
complex_vector_span_bytes(int count,
                          int increment,
                          size_t element_size,
                          size_t *bytes_out)
{
    uint64_t magnitude;
    size_t elements;

    if (count <= 0 || increment == 0 || element_size == 0 || !bytes_out)
        return false;
    magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    if (!size_multiply((size_t)(count - 1), (size_t)magnitude, &elements) ||
        elements == SIZE_MAX)
        return false;
    elements++;
    return size_multiply(elements, element_size, bytes_out);
}

static cublasStatus_t
validate_complex_vector(CUdeviceptr pointer,
                        int count,
                        int increment,
                        size_t element_size)
{
    size_t bytes;

    if (element_size == 0 || (pointer & (element_size - 1u)) != 0 ||
        !complex_vector_span_bytes(count, increment, element_size, &bytes) ||
        !device_range_contains(pointer, bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_SUCCESS;
}

cublasStatus_t
cublasSaxpy_v2(cublasHandle_t candidate,
               int n,
               const float *alpha,
               const float *x,
               int incx,
               float *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f32_host_params host_parameters;
    nvk_cublas_vector_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    float alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 0.0f)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_float_vector(device_y, n, incy);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f32_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasSscal_v2(cublasHandle_t candidate,
               int n,
               const float *alpha,
               float *x,
               int incx)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f32_host_params host_parameters;
    nvk_cublas_vector_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    float alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 1.0f)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f32_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
gemv_f32_with_handle(cublasHandle_t handle,
               cublasOperation_t trans,
               int m,
               int n,
               const float *alpha,
               const float *a,
               int lda,
               const float *x,
               int incx,
               const float *beta,
               float *y,
               int incy,
               bool submit,
               bool *uses_inputs_out,
               bool *no_op_out)
{
    cublasStatus_t status;
    nvk_cublas_gemv_f32_host_params host_parameters;
    nvk_cublas_gemv_f32_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    float alpha_value;
    float beta_value;
    int output_count;
    int inner_count;
    size_t y_bytes;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = read_or_defer_scalar(handle, alpha, &alpha_pointer, &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = read_or_defer_scalar(handle, beta, &beta_pointer, &beta_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE || alpha_value != 0.0f);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_value == 0.0f && beta_value == 1.0f) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if ((device_y & 3u) != 0 ||
        !vector_span_bytes(output_count, incy, &y_bytes) ||
        !device_range_contains(device_y, y_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (use_inputs) {
        if ((device_x & 3u) != 0 ||
            !vector_span_bytes(inner_count, incx, &x_bytes) ||
            !matrix_span(m, n, lda, sizeof(float), &a_bytes) ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_vectors_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.a = (uint64_t)device_a;
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.alpha_pointer = alpha_pointer;
        device_parameters.beta_pointer = beta_pointer;
        device_parameters.m = (uint32_t)m;
        device_parameters.n = (uint32_t)n;
        device_parameters.lda = (uint32_t)lda;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        kernel_parameters[0] = &device_parameters;
        function = handle->gemv_f32_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.a = (uint64_t)device_a;
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.m = (uint32_t)m;
        host_parameters.n = (uint32_t)n;
        host_parameters.lda = (uint32_t)lda;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        host_parameters.alpha_value = alpha_value;
        host_parameters.beta_value = beta_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->gemv_f32_host;
    }
    grid_blocks = ((size_t)output_count + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const float *alpha,
               const float *a,
               int lda,
               const float *x,
               int incx,
               const float *beta,
               float *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return gemv_f32_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                beta, y, incy, true, NULL, NULL);
}


cublasStatus_t
cublasDaxpy_v2(cublasHandle_t candidate,
               int n,
               const double *alpha,
               const double *x,
               int incx,
               double *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f64_host_params host_parameters;
    nvk_cublas_vector_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    double alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 0.0)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_double_vector(device_y, n, incy);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.operation = NVK_CUBLAS_VECTOR_AXPY;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f64_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasDscal_v2(cublasHandle_t candidate,
               int n,
               const double *alpha,
               double *x,
               int incx)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    nvk_cublas_vector_f64_host_params host_parameters;
    nvk_cublas_vector_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    double alpha_value;
    size_t grid_blocks;
    void *kernel_parameters[1];
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0)
        return CUBLAS_STATUS_SUCCESS;

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST && alpha_value == 1.0)
        return CUBLAS_STATUS_SUCCESS;

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.x = (uint64_t)device_x;
        device_parameters.scalar_pointer = alpha_pointer;
        device_parameters.n = (uint32_t)n;
        device_parameters.incx = incx;
        device_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        kernel_parameters[0] = &device_parameters;
        function = handle->vector_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.x = (uint64_t)device_x;
        host_parameters.n = (uint32_t)n;
        host_parameters.incx = incx;
        host_parameters.operation = NVK_CUBLAS_VECTOR_SCAL;
        host_parameters.scalar_value = alpha_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->vector_f64_host;
    }
    grid_blocks = ((size_t)n + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
gemv_f64_with_handle(cublasHandle_t handle,
               cublasOperation_t trans,
               int m,
               int n,
               const double *alpha,
               const double *a,
               int lda,
               const double *x,
               int incx,
               const double *beta,
               double *y,
               int incy,
               bool submit,
               bool *uses_inputs_out,
               bool *no_op_out)
{
    cublasStatus_t status;
    nvk_cublas_gemv_f64_host_params host_parameters;
    nvk_cublas_gemv_f64_device_params device_parameters;
    CUfunction function;
    uint64_t alpha_pointer;
    uint64_t beta_pointer;
    double alpha_value;
    double beta_value;
    int output_count;
    int inner_count;
    size_t y_bytes;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = read_or_defer_double_scalar(handle, alpha, &alpha_pointer,
                                         &alpha_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = read_or_defer_double_scalar(handle, beta, &beta_pointer,
                                         &beta_value);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE || alpha_value != 0.0);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_value == 0.0 && beta_value == 1.0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if ((device_y & 7u) != 0 ||
        !double_vector_span_bytes(output_count, incy, &y_bytes) ||
        !device_range_contains(device_y, y_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (use_inputs) {
        if ((device_x & 7u) != 0 ||
            !double_vector_span_bytes(inner_count, incx, &x_bytes) ||
            !matrix_span(m, n, lda, sizeof(double), &a_bytes) ||
            (device_a & 7u) != 0 ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_vectors_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        memset(&device_parameters, 0, sizeof(device_parameters));
        device_parameters.a = (uint64_t)device_a;
        device_parameters.x = (uint64_t)device_x;
        device_parameters.y = (uint64_t)device_y;
        device_parameters.alpha_pointer = alpha_pointer;
        device_parameters.beta_pointer = beta_pointer;
        device_parameters.m = (uint32_t)m;
        device_parameters.n = (uint32_t)n;
        device_parameters.lda = (uint32_t)lda;
        device_parameters.incx = incx;
        device_parameters.incy = incy;
        device_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        kernel_parameters[0] = &device_parameters;
        function = handle->gemv_f64_device;
    } else {
        memset(&host_parameters, 0, sizeof(host_parameters));
        host_parameters.a = (uint64_t)device_a;
        host_parameters.x = (uint64_t)device_x;
        host_parameters.y = (uint64_t)device_y;
        host_parameters.m = (uint32_t)m;
        host_parameters.n = (uint32_t)n;
        host_parameters.lda = (uint32_t)lda;
        host_parameters.incx = incx;
        host_parameters.incy = incy;
        host_parameters.trans = trans == CUBLAS_OP_N ? 0u : 1u;
        host_parameters.alpha_value = alpha_value;
        host_parameters.beta_value = beta_value;
        kernel_parameters[0] = &host_parameters;
        function = handle->gemv_f64_host;
    }
    grid_blocks = ((size_t)output_count + 127u) / 128u;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}
CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const double *alpha,
               const double *a,
               int lda,
               const double *x,
               int incx,
               const double *beta,
               double *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return gemv_f64_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                beta, y, incy, true, NULL, NULL);
}


static cublasStatus_t
complex_gemv_with_handle(cublasHandle_t handle,
                  cublasOperation_t trans,
                  int m,
                  int n,
                  const void *alpha,
                  const void *a,
                  int lda,
                  const void *x,
                  int incx,
                  const void *beta,
                  void *y,
                  int incy,
                  bool is_double,
                  bool submit,
                  bool *uses_inputs_out,
                  bool *no_op_out)
{
    cublasStatus_t status;
    const size_t element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const size_t scalar_alignment = element_size;
    CUdeviceptr device_alpha = (CUdeviceptr)(uintptr_t)alpha;
    CUdeviceptr device_beta = (CUdeviceptr)(uintptr_t)beta;
    CUdeviceptr device_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    double alpha_real = 0.0;
    double alpha_imag = 0.0;
    double beta_real = 0.0;
    double beta_imag = 0.0;
    int output_count;
    int inner_count;
    size_t x_bytes = 0;
    size_t a_bytes = 0;
    size_t grid_blocks;
    bool use_inputs;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (uses_inputs_out)
        *uses_inputs_out = false;
    if (no_op_out)
        *no_op_out = false;
    if ((trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta)
        return CUBLAS_STATUS_INVALID_VALUE;

    output_count = trans == CUBLAS_OP_N ? m : n;
    inner_count = trans == CUBLAS_OP_N ? n : m;
    if (output_count == 0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((device_alpha & (scalar_alignment - 1u)) != 0 ||
            (device_beta & (scalar_alignment - 1u)) != 0 ||
            !device_range_contains(device_alpha, element_size) ||
            !device_range_contains(device_beta, element_size))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_double) {
            cuDoubleComplex alpha_value;
            cuDoubleComplex beta_value;
            memcpy(&alpha_value, alpha, sizeof(alpha_value));
            memcpy(&beta_value, beta, sizeof(beta_value));
            alpha_real = alpha_value.x;
            alpha_imag = alpha_value.y;
            beta_real = beta_value.x;
            beta_imag = beta_value.y;
        } else {
            cuComplex alpha_value;
            cuComplex beta_value;
            memcpy(&alpha_value, alpha, sizeof(alpha_value));
            memcpy(&beta_value, beta, sizeof(beta_value));
            alpha_real = alpha_value.x;
            alpha_imag = alpha_value.y;
            beta_real = beta_value.x;
            beta_imag = beta_value.y;
        }
    } else {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    use_inputs = inner_count > 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ||
         alpha_real != 0.0 || alpha_imag != 0.0);
    if (uses_inputs_out)
        *uses_inputs_out = use_inputs;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        alpha_real == 0.0 && alpha_imag == 0.0 &&
        beta_real == 1.0 && beta_imag == 0.0) {
        if (no_op_out)
            *no_op_out = true;
        return CUBLAS_STATUS_SUCCESS;
    }

    status = validate_complex_vector(device_y, output_count, incy, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (use_inputs) {
        if (!complex_vector_span_bytes(inner_count, incx, element_size, &x_bytes) ||
            !matrix_span(m, n, lda, element_size, &a_bytes) ||
            (device_x & (element_size - 1u)) != 0 ||
            (device_a & (element_size - 1u)) != 0 ||
            !device_range_contains(device_x, x_bytes) ||
            !device_range_contains(device_a, a_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!submit)
        return CUBLAS_STATUS_SUCCESS;

    status = ensure_gemv_complex_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (is_double) {
        nvk_cublas_gemv_c64_params parameters;
        memset(&parameters, 0, sizeof(parameters));
        parameters.a = (uint64_t)device_a;
        parameters.x = (uint64_t)device_x;
        parameters.y = (uint64_t)device_y;
        parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_alpha : 0;
        parameters.beta_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_beta : 0;
        parameters.m = (uint32_t)m;
        parameters.n = (uint32_t)n;
        parameters.lda = (uint32_t)lda;
        parameters.incx = incx;
        parameters.incy = incy;
        parameters.trans = (uint32_t)trans;
        parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
        parameters.use_inputs = use_inputs ? 1u : 0u;
        parameters.alpha_real = alpha_real;
        parameters.alpha_imag = alpha_imag;
        parameters.beta_real = beta_real;
        parameters.beta_imag = beta_imag;
        kernel_parameters[0] = &parameters;
        grid_blocks = ((size_t)output_count + 127u) / 128u;
        driver_result = cuLaunchKernel(handle->gemv_c64,
                                       (unsigned int)grid_blocks, 1, 1,
                                       128, 1, 1, 0,
                                       (CUstream)handle->stream,
                                       kernel_parameters, NULL);
    } else {
        nvk_cublas_gemv_c32_params parameters;
        memset(&parameters, 0, sizeof(parameters));
        parameters.a = (uint64_t)device_a;
        parameters.x = (uint64_t)device_x;
        parameters.y = (uint64_t)device_y;
        parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_alpha : 0;
        parameters.beta_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
            ? (uint64_t)device_beta : 0;
        parameters.m = (uint32_t)m;
        parameters.n = (uint32_t)n;
        parameters.lda = (uint32_t)lda;
        parameters.incx = incx;
        parameters.incy = incy;
        parameters.trans = (uint32_t)trans;
        parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
        parameters.use_inputs = use_inputs ? 1u : 0u;
        parameters.alpha_real = (float)alpha_real;
        parameters.alpha_imag = (float)alpha_imag;
        parameters.beta_real = (float)beta_real;
        parameters.beta_imag = (float)beta_imag;
        kernel_parameters[0] = &parameters;
        grid_blocks = ((size_t)output_count + 127u) / 128u;
        driver_result = cuLaunchKernel(handle->gemv_c32,
                                       (unsigned int)grid_blocks, 1, 1,
                                       128, 1, 1, 0,
                                       (CUstream)handle->stream,
                                       kernel_parameters, NULL);
    }
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const cuComplex *alpha,
               const cuComplex *a,
               int lda,
               const cuComplex *x,
               int incx,
               const cuComplex *beta,
               cuComplex *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                    beta, y, incy, false, true, NULL, NULL);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemv_v2(cublasHandle_t candidate,
               cublasOperation_t trans,
               int m,
               int n,
               const cuDoubleComplex *alpha,
               const cuDoubleComplex *a,
               int lda,
               const cuDoubleComplex *x,
               int incx,
               const cuDoubleComplex *beta,
               cuDoubleComplex *y,
               int incy)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda, x, incx,
                                    beta, y, incy, true, true, NULL, NULL);
}



typedef cublasStatus_t (*gemv_batch_dispatch_fn)(
    cublasHandle_t handle, cublasOperation_t trans, int m, int n,
    const void *alpha, const void *a, int lda,
    const void *x, int incx, const void *beta, void *y, int incy,
    bool submit, bool *uses_inputs_out, bool *no_op_out);

static cublasStatus_t
gemv_f32_batch_dispatch(cublasHandle_t handle, cublasOperation_t trans,
                         int m, int n, const void *alpha, const void *a,
                         int lda, const void *x, int incx, const void *beta,
                         void *y, int incy, bool submit,
                         bool *uses_inputs_out, bool *no_op_out)
{
    return gemv_f32_with_handle(handle, trans, m, n, alpha, a, lda,
                                x, incx, beta, y, incy, submit,
                                uses_inputs_out, no_op_out);
}

static cublasStatus_t
gemv_f64_batch_dispatch(cublasHandle_t handle, cublasOperation_t trans,
                         int m, int n, const void *alpha, const void *a,
                         int lda, const void *x, int incx, const void *beta,
                         void *y, int incy, bool submit,
                         bool *uses_inputs_out, bool *no_op_out)
{
    return gemv_f64_with_handle(handle, trans, m, n, alpha, a, lda,
                                x, incx, beta, y, incy, submit,
                                uses_inputs_out, no_op_out);
}

static cublasStatus_t
complex_gemv_c32_batch_dispatch(cublasHandle_t handle,
                                cublasOperation_t trans, int m, int n,
                                const void *alpha, const void *a, int lda,
                                const void *x, int incx, const void *beta,
                                void *y, int incy, bool submit,
                                bool *uses_inputs_out, bool *no_op_out)
{
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda,
                                     x, incx, beta, y, incy, false, submit,
                                     uses_inputs_out, no_op_out);
}

static cublasStatus_t
complex_gemv_c64_batch_dispatch(cublasHandle_t handle,
                                cublasOperation_t trans, int m, int n,
                                const void *alpha, const void *a, int lda,
                                const void *x, int incx, const void *beta,
                                void *y, int incy, bool submit,
                                bool *uses_inputs_out, bool *no_op_out)
{
    return complex_gemv_with_handle(handle, trans, m, n, alpha, a, lda,
                                     x, incx, beta, y, incy, true, submit,
                                     uses_inputs_out, no_op_out);
}

static uint64_t
gemv_greatest_common_divisor(uint64_t left, uint64_t right)
{
    while (right != 0) {
        uint64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

/* cuBLAS requires the output vectors in a batch to be independent. */
static bool
gemv_strided_outputs_overlap(int output_count, int increment,
                             long long int stride, int batch_count)
{
    uint64_t increment_magnitude;
    uint64_t stride_step;
    uint64_t divisor;
    uint64_t first_possible_batch_distance;
    uint64_t maximum_vector_offset;

    if (batch_count <= 1 || output_count <= 1)
        return false;
    increment_magnitude = increment < 0
        ? (uint64_t)(-(int64_t)increment)
        : (uint64_t)increment;
    stride_step = stride_magnitude(stride);
    divisor = gemv_greatest_common_divisor(increment_magnitude, stride_step);
    first_possible_batch_distance = increment_magnitude / divisor;
    if (first_possible_batch_distance > (uint64_t)(batch_count - 1))
        return false;
    maximum_vector_offset = (uint64_t)(output_count - 1) * increment_magnitude;
    return first_possible_batch_distance <= maximum_vector_offset / stride_step;
}

static cublasStatus_t
gemv_strided_batched_impl(cublasHandle_t candidate,
                           cublasOperation_t trans, int m, int n,
                           const void *alpha, const void *a, int lda,
                           long long int stride_a, const void *x, int incx,
                           long long int stride_x, const void *beta, void *y,
                           int incy, long long int stride_y, int batch_count,
                           size_t element_size,
                           gemv_batch_dispatch_fn dispatch)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr base_a = (CUdeviceptr)(uintptr_t)a;
    CUdeviceptr base_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr base_y = (CUdeviceptr)(uintptr_t)y;
    bool uses_inputs = false;
    int output_count;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!dispatch || element_size == 0 ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        m < 0 || n < 0 || lda < (m > 1 ? m : 1) ||
        incx == 0 || incy == 0 || !alpha || !beta || batch_count < 0 ||
        stride_a == 0 || stride_x == 0 || stride_y == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (batch_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    output_count = trans == CUBLAS_OP_N ? m : n;
    if (output_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (gemv_strided_outputs_overlap(output_count, incy, stride_y,
                                     batch_count))
        return CUBLAS_STATUS_INVALID_VALUE;

    /* Validate every batch before queuing any GEMV kernels. */
    for (int index = 0; index < batch_count; ++index) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_x = base_x;
        CUdeviceptr device_y = base_y;
        bool batch_uses_inputs = uses_inputs;
        bool no_op = false;

        if (index > 0) {
            if (!batch_device_pointer(base_y, stride_y, index, element_size,
                                      &device_y))
                return CUBLAS_STATUS_INVALID_VALUE;
            if (uses_inputs &&
                (!batch_device_pointer(base_a, stride_a, index, element_size,
                                       &device_a) ||
                 !batch_device_pointer(base_x, stride_x, index, element_size,
                                       &device_x)))
                return CUBLAS_STATUS_INVALID_VALUE;
        }
        status = dispatch(handle, trans, m, n, alpha,
                          (const void *)(uintptr_t)device_a, lda,
                          (const void *)(uintptr_t)device_x, incx, beta,
                          (void *)(uintptr_t)device_y, incy, false,
                          &batch_uses_inputs, &no_op);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
        if (index == 0) {
            if (no_op)
                return CUBLAS_STATUS_SUCCESS;
            uses_inputs = batch_uses_inputs;
        }
    }

    for (int index = 0; index < batch_count; ++index) {
        CUdeviceptr device_a = base_a;
        CUdeviceptr device_x = base_x;
        CUdeviceptr device_y = base_y;

        if (index > 0) {
            if (!batch_device_pointer(base_y, stride_y, index, element_size,
                                      &device_y))
                return CUBLAS_STATUS_INVALID_VALUE;
            if (uses_inputs &&
                (!batch_device_pointer(base_a, stride_a, index, element_size,
                                       &device_a) ||
                 !batch_device_pointer(base_x, stride_x, index, element_size,
                                       &device_x)))
                return CUBLAS_STATUS_INVALID_VALUE;
        }
        status = dispatch(handle, trans, m, n, alpha,
                          (const void *)(uintptr_t)device_a, lda,
                          (const void *)(uintptr_t)device_x, incx, beta,
                          (void *)(uintptr_t)device_y, incy, true, NULL, NULL);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const float *alpha, const float *a,
                          int lda, long long int stride_a, const float *x,
                          int incx, long long int stride_x, const float *beta,
                          float *y, int incy, long long int stride_y,
                          int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count, sizeof(float),
                                     gemv_f32_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const double *alpha, const double *a,
                          int lda, long long int stride_a, const double *x,
                          int incx, long long int stride_x, const double *beta,
                          double *y, int incy, long long int stride_y,
                          int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count, sizeof(double),
                                     gemv_f64_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const cuComplex *alpha,
                          const cuComplex *a, int lda, long long int stride_a,
                          const cuComplex *x, int incx, long long int stride_x,
                          const cuComplex *beta, cuComplex *y, int incy,
                          long long int stride_y, int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count,
                                     sizeof(cuComplex),
                                     complex_gemv_c32_batch_dispatch);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemvStridedBatched(cublasHandle_t handle, cublasOperation_t trans,
                          int m, int n, const cuDoubleComplex *alpha,
                          const cuDoubleComplex *a, int lda,
                          long long int stride_a, const cuDoubleComplex *x,
                          int incx, long long int stride_x,
                          const cuDoubleComplex *beta, cuDoubleComplex *y,
                          int incy, long long int stride_y, int batch_count)
{
    return gemv_strided_batched_impl(handle, trans, m, n, alpha, a, lda,
                                     stride_a, x, incx, stride_x, beta, y,
                                     incy, stride_y, batch_count,
                                     sizeof(cuDoubleComplex),
                                     complex_gemv_c64_batch_dispatch);
}

static cublasStatus_t
cublas_reduce_f32(cublasHandle_t candidate,
                  int n,
                  const float *x,
                  int incx,
                  const float *y,
                  int incy,
                  float *result,
                  uint32_t mode)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_f32_partial_params partial_parameters;
    nvk_cublas_reduce_f32_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 ||
        (mode == NVK_CUBLAS_REDUCE_DOT && incy == 0) || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            *result = 0.0f;
            return CUBLAS_STATUS_SUCCESS;
        }
        if ((result_pointer & 3u) != 0 ||
            !device_range_contains(result_pointer, sizeof(float)))
            return CUBLAS_STATUS_INVALID_VALUE;
        return map_runtime_error(cudaMemsetAsync(result, 0, sizeof(float),
                                                  handle->stream));
    }

    status = validate_float_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode == NVK_CUBLAS_REDUCE_DOT) {
        status = validate_float_vector(device_y, n, incy);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & 3u) != 0 ||
         !device_range_contains(result_pointer, sizeof(float))))
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_reduction_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_reduction_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((unsigned int)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS * sizeof(float);
    partial_sums = (uint64_t)(uintptr_t)handle->reductions_scratch;
    partial_scales = partial_sums + partial_bytes;
    partial_ssqs = partial_scales + partial_bytes;
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_ssqs + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_sums = partial_sums;
    partial_parameters.partial_scales = partial_scales;
    partial_parameters.partial_ssqs = partial_ssqs;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = mode == NVK_CUBLAS_REDUCE_DOT ? incy : 1;
    partial_parameters.mode = mode;
    kernel_parameters[0] = &partial_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f32_partial,
                                   partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    handle->reductions_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_sums = partial_sums;
    final_parameters.partial_scales = partial_scales;
    final_parameters.partial_ssqs = partial_ssqs;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    final_parameters.mode = mode;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f32_final,
                                   1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        handle->reductions_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, sizeof(float),
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
cublas_reduce_complex(cublasHandle_t candidate,
                      int n,
                      const void *x,
                      int incx,
                      const void *y,
                      int incy,
                      void *result,
                      bool is_double,
                      bool conjugate_x)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = is_double ? sizeof(cuDoubleComplex) : sizeof(cuComplex);
    const CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    const CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    const CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_real;
    uint64_t partial_imag;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_complex_partial_params partial_parameters;
    nvk_cublas_reduce_complex_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 || incy == 0 || !result ||
        (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST &&
         handle->pointer_mode != CUBLAS_POINTER_MODE_DEVICE))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & (element_size - 1u)) != 0 ||
         !device_range_contains(result_pointer, element_size)))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST &&
        (result_pointer & (element_size - 1u)) != 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            memset(result, 0, element_size);
            return CUBLAS_STATUS_SUCCESS;
        }
        cudaError_t runtime_result = cudaMemsetAsync(result, 0, element_size,
                                                      handle->stream);
        if (runtime_result == cudaSuccess) {
            if (is_double)
                handle->reductions_double_pending = true;
            else
                handle->reductions_pending = true;
        }
        return map_runtime_error(runtime_result);
    }

    status = validate_complex_vector(device_x, n, incx, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = validate_complex_vector(device_y, n, incy, element_size);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    status = ensure_reduction_complex_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = is_double ? ensure_reduction_double_scratch(handle)
                       : ensure_reduction_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((uint32_t)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS *
                    (is_double ? sizeof(double) : sizeof(float));
    if (is_double) {
        partial_real = (uint64_t)(uintptr_t)handle->reductions_double_scratch;
        partial_imag = partial_real + partial_bytes;
    } else {
        partial_real = (uint64_t)(uintptr_t)handle->reductions_scratch;
        partial_imag = partial_real + partial_bytes;
    }
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_imag + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_real = partial_real;
    partial_parameters.partial_imag = partial_imag;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = incy;
    partial_parameters.conjugate_x = conjugate_x ? 1u : 0u;
    kernel_parameters[0] = &partial_parameters;

    CUfunction partial = is_double ? handle->reduce_c64_partial
                                   : handle->reduce_c32_partial;
    CUfunction final = is_double ? handle->reduce_c64_final
                                 : handle->reduce_c32_final;
    driver_result = cuLaunchKernel(partial, partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (is_double)
        handle->reductions_double_pending = true;
    else
        handle->reductions_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_real = partial_real;
    final_parameters.partial_imag = partial_imag;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(final, 1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        if (is_double)
            handle->reductions_double_pending = false;
        else
            handle->reductions_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, element_size,
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCdotu_v2(cublasHandle_t handle, int n,
               const cuComplex *x, int incx,
               const cuComplex *y, int incy, cuComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 false, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCdotc_v2(cublasHandle_t handle, int n,
               const cuComplex *x, int incx,
               const cuComplex *y, int incy, cuComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 false, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZdotu_v2(cublasHandle_t handle, int n,
               const cuDoubleComplex *x, int incx,
               const cuDoubleComplex *y, int incy,
               cuDoubleComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 true, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZdotc_v2(cublasHandle_t handle, int n,
               const cuDoubleComplex *x, int incx,
               const cuDoubleComplex *y, int incy,
               cuDoubleComplex *result)
{
    return cublas_reduce_complex(handle, n, x, incx, y, incy, result,
                                 true, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSdot_v2(cublasHandle_t handle, int n,
              const float *x, int incx,
              const float *y, int incy, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, y, incy, result,
                             NVK_CUBLAS_REDUCE_DOT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSnrm2_v2(cublasHandle_t handle, int n,
               const float *x, int incx, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_NRM2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSasum_v2(cublasHandle_t handle, int n,
               const float *x, int incx, float *result)
{
    return cublas_reduce_f32(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_ASUM);
}

static cublasStatus_t
cublas_reduce_f64(cublasHandle_t candidate,
                  int n,
                  const double *x,
                  int incx,
                  const double *y,
                  int incy,
                  double *result,
                  uint32_t mode)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    CUdeviceptr device_x = (CUdeviceptr)(uintptr_t)x;
    CUdeviceptr device_y = (CUdeviceptr)(uintptr_t)y;
    CUdeviceptr result_pointer = (CUdeviceptr)(uintptr_t)result;
    uint64_t partial_sums;
    uint64_t partial_scales;
    uint64_t partial_ssqs;
    uint64_t device_result;
    size_t partial_bytes;
    unsigned int partial_count;
    nvk_cublas_reduce_f64_partial_params partial_parameters;
    nvk_cublas_reduce_f64_final_params final_parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || incx == 0 ||
        (mode == NVK_CUBLAS_REDUCE_DOT && incy == 0) || !result)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n == 0) {
        if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
            *result = 0.0;
            return CUBLAS_STATUS_SUCCESS;
        }
        if ((result_pointer & 7u) != 0 ||
            !device_range_contains(result_pointer, sizeof(double)))
            return CUBLAS_STATUS_INVALID_VALUE;
        return map_runtime_error(cudaMemsetAsync(result, 0, sizeof(double),
                                                  handle->stream));
    }

    status = validate_double_vector(device_x, n, incx);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (mode == NVK_CUBLAS_REDUCE_DOT) {
        status = validate_double_vector(device_y, n, incy);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE &&
        ((result_pointer & 7u) != 0 ||
         !device_range_contains(result_pointer, sizeof(double))))
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_reduction_double_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_reduction_double_scratch(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    partial_count = ((unsigned int)n + NVK_CUBLAS_REDUCE_BLOCK_SIZE - 1u) /
                    NVK_CUBLAS_REDUCE_BLOCK_SIZE;
    if (partial_count > NVK_CUBLAS_REDUCE_MAX_BLOCKS)
        partial_count = NVK_CUBLAS_REDUCE_MAX_BLOCKS;
    partial_bytes = (size_t)NVK_CUBLAS_REDUCE_MAX_BLOCKS * sizeof(double);
    partial_sums = (uint64_t)(uintptr_t)handle->reductions_double_scratch;
    partial_scales = partial_sums + partial_bytes;
    partial_ssqs = partial_scales + partial_bytes;
    device_result = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)result_pointer
        : partial_ssqs + partial_bytes;

    memset(&partial_parameters, 0, sizeof(partial_parameters));
    partial_parameters.x = (uint64_t)device_x;
    partial_parameters.y = (uint64_t)device_y;
    partial_parameters.partial_sums = partial_sums;
    partial_parameters.partial_scales = partial_scales;
    partial_parameters.partial_ssqs = partial_ssqs;
    partial_parameters.n = (uint32_t)n;
    partial_parameters.incx = incx;
    partial_parameters.incy = mode == NVK_CUBLAS_REDUCE_DOT ? incy : 1;
    partial_parameters.mode = mode;
    kernel_parameters[0] = &partial_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f64_partial,
                                   partial_count, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    handle->reductions_double_pending = true;

    memset(&final_parameters, 0, sizeof(final_parameters));
    final_parameters.partial_sums = partial_sums;
    final_parameters.partial_scales = partial_scales;
    final_parameters.partial_ssqs = partial_ssqs;
    final_parameters.result = device_result;
    final_parameters.partial_count = partial_count;
    final_parameters.mode = mode;
    kernel_parameters[0] = &final_parameters;
    driver_result = cuLaunchKernel(handle->reduce_f64_final,
                                   1, 1, 1,
                                   NVK_CUBLAS_REDUCE_BLOCK_SIZE, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        driver_result = cuStreamSynchronize((CUstream)handle->stream);
        if (driver_result != CUDA_SUCCESS)
            return map_driver_error(driver_result);
        handle->reductions_double_pending = false;
        cudaError_t runtime_result = cudaMemcpy(result,
            (const void *)(uintptr_t)device_result, sizeof(double),
            cudaMemcpyDeviceToHost);
        if (runtime_result != cudaSuccess)
            return map_runtime_error(runtime_result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDdot_v2(cublasHandle_t handle, int n,
              const double *x, int incx,
              const double *y, int incy, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, y, incy, result,
                             NVK_CUBLAS_REDUCE_DOT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDotEx(cublasHandle_t handle, int n,
             const void *x, cudaDataType x_type, int incx,
             const void *y, cudaDataType y_type, int incy,
             void *result, cudaDataType result_type, cudaDataType execution_type)
{
    /* The typed entrypoint owns the call lease. If Destroy wins before it
     * validates the handle, the typed call safely returns NOT_INITIALIZED. */
    if (x_type == y_type && x_type == result_type && x_type == execution_type) {
        if (x_type == CUDA_R_32F)
            return cublasSdot_v2(handle, n, x, incx, y, incy, result);
        if (x_type == CUDA_R_64F)
            return cublasDdot_v2(handle, n, x, incx, y, incy, result);
    }

    cublasHandle_t live;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(handle, &live, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (!known_cuda_data_type(x_type) || !known_cuda_data_type(y_type) ||
        !known_cuda_data_type(result_type) || !known_cuda_data_type(execution_type))
        return CUBLAS_STATUS_INVALID_VALUE;
    return CUBLAS_STATUS_NOT_SUPPORTED;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDnrm2_v2(cublasHandle_t handle, int n,
               const double *x, int incx, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_NRM2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDasum_v2(cublasHandle_t handle, int n,
               const double *x, int incx, double *result)
{
    return cublas_reduce_f64(handle, n, x, incx, NULL, 1, result,
                             NVK_CUBLAS_REDUCE_ASUM);
}

enum batched_compute_family {
    BATCHED_HALF = 1u << 0,
    BATCHED_HALF_PEDANTIC = 1u << 1,
    BATCHED_SINGLE = 1u << 2,
    BATCHED_SINGLE_FAST = 1u << 3,
    BATCHED_DOUBLE = 1u << 4,
    BATCHED_INTEGER = 1u << 5,
};

struct batched_gemm_format {
    cudaDataType input, output;
    unsigned int families;
    enum nvk_cublas_batched_math math;
    uint32_t input_code, output_code;
    size_t input_bytes, output_bytes, scale_bytes;
};

static const struct batched_gemm_format *
batched_gemm_format(cudaDataType input, cudaDataType output, cublasComputeType_t compute)
{
    static const struct batched_gemm_format formats[] = {
        {CUDA_R_16F, CUDA_R_16F, BATCHED_HALF, NVK_BATCHED_F32_HALF_SCALE,
         NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F16, 2, 2, 2},
        {CUDA_R_16F, CUDA_R_16F, BATCHED_HALF_PEDANTIC, NVK_BATCHED_F16,
         NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F16, 2, 2, 2},
        {CUDA_R_32F, CUDA_R_32F, BATCHED_SINGLE | BATCHED_SINGLE_FAST, NVK_BATCHED_F32,
         NVK_GEMM_TYPE_F32, NVK_GEMM_TYPE_F32, 4, 4, 4},
        {CUDA_R_16F, CUDA_R_16F, BATCHED_SINGLE, NVK_BATCHED_F32,
         NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F16, 2, 2, 4},
        {CUDA_R_16F, CUDA_R_32F, BATCHED_SINGLE, NVK_BATCHED_F32,
         NVK_GEMM_TYPE_F16, NVK_GEMM_TYPE_F32, 2, 4, 4},
        {CUDA_R_16BF, CUDA_R_16BF, BATCHED_SINGLE, NVK_BATCHED_F32,
         NVK_GEMM_TYPE_BF16, NVK_GEMM_TYPE_BF16, 2, 2, 4},
        {CUDA_R_16BF, CUDA_R_32F, BATCHED_SINGLE, NVK_BATCHED_F32,
         NVK_GEMM_TYPE_BF16, NVK_GEMM_TYPE_F32, 2, 4, 4},
        {CUDA_R_8I, CUDA_R_32F, BATCHED_SINGLE, NVK_BATCHED_F32,
         NVK_BATCHED_INPUT_I8, NVK_GEMM_TYPE_F32, 1, 4, 4},
        {CUDA_C_8I, CUDA_C_32F, BATCHED_SINGLE, NVK_BATCHED_C32,
         NVK_BATCHED_INPUT_I8, 0, 2, 8, 8},
        {CUDA_C_32F, CUDA_C_32F, BATCHED_SINGLE | BATCHED_SINGLE_FAST, NVK_BATCHED_C32,
         0, 0, 8, 8, 8},
        {CUDA_R_64F, CUDA_R_64F, BATCHED_DOUBLE, NVK_BATCHED_F64,
         0, 0, 8, 8, 8},
        {CUDA_C_64F, CUDA_C_64F, BATCHED_DOUBLE, NVK_BATCHED_C64,
         0, 0, 16, 16, 16},
        {CUDA_R_8I, CUDA_R_32I, BATCHED_INTEGER, NVK_BATCHED_I32,
         NVK_BATCHED_INPUT_I8, 0, 1, 4, 4},
    };
    unsigned int family;

    switch (compute) {
    case CUBLAS_COMPUTE_16F: family = BATCHED_HALF; break;
    case CUBLAS_COMPUTE_16F_PEDANTIC: family = BATCHED_HALF_PEDANTIC; break;
    case CUBLAS_COMPUTE_32F:
    case CUBLAS_COMPUTE_32F_PEDANTIC: family = BATCHED_SINGLE; break;
    case CUBLAS_COMPUTE_32F_FAST_16F:
    case CUBLAS_COMPUTE_32F_FAST_16BF:
    case CUBLAS_COMPUTE_32F_FAST_TF32:
        /* Preserve the FP32 accumulation path for existing narrow matrices. */
        family = input == CUDA_R_16F || input == CUDA_R_16BF
            ? BATCHED_SINGLE : BATCHED_SINGLE_FAST;
        break;
    case CUBLAS_COMPUTE_32F_EMULATED_16BFX9: family = BATCHED_SINGLE_FAST; break;
    case CUBLAS_COMPUTE_64F:
    case CUBLAS_COMPUTE_64F_PEDANTIC: family = BATCHED_DOUBLE; break;
    case CUBLAS_COMPUTE_32I:
    case CUBLAS_COMPUTE_32I_PEDANTIC: family = BATCHED_INTEGER; break;
    default: return NULL;
    }

    for (size_t i = 0; i < sizeof(formats) / sizeof(formats[0]); ++i)
        if (formats[i].input == input && formats[i].output == output &&
            (formats[i].families & family) != 0)
            return &formats[i];
    return NULL;
}

static bool
batched_host_scale_nonzero(enum nvk_cublas_batched_math math, const uint64_t bits[2])
{
    switch (math) {
    case NVK_BATCHED_F32_HALF_SCALE:
    case NVK_BATCHED_F16: return (bits[0] & UINT64_C(0x7fff)) != 0;
    case NVK_BATCHED_F32: return (bits[0] & UINT64_C(0x7fffffff)) != 0;
    case NVK_BATCHED_I32: return bits[0] != 0;
    case NVK_BATCHED_C32: return (bits[0] & UINT64_C(0x7fffffff7fffffff)) != 0;
    case NVK_BATCHED_F64:
    case NVK_BATCHED_C64: return ((bits[0] | bits[1]) & UINT64_C(0x7fffffffffffffff)) != 0;
    case NVK_BATCHED_MATH_COUNT: return false;
    }
    return false;
}

static cublasStatus_t
gemm_max_grid_x(int *max_grid_x)
{
    CUdevice device;
    CUresult result = cuCtxGetDevice(&device);
    if (result == CUDA_SUCCESS)
        result = cuDeviceGetAttribute(max_grid_x, CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    if (result != CUDA_SUCCESS)
        return map_driver_error(result);
    return *max_grid_x > 0 ? CUBLAS_STATUS_SUCCESS : CUBLAS_STATUS_NOT_SUPPORTED;
}

static float
read_batched_float_scale(bool half, const uint64_t bits[2])
{
    if (half)
        return read_half_gemm_scale(bits);
    float scale;
    memcpy(&scale, bits, sizeof(scale));
    return scale;
}

static bool
narrow_gemm_geometry(const nvk_cublas_gemm_batched_wide_params *p, int64_t n, int64_t batch_count)
{
    return p->m <= INT_MAX && n <= INT_MAX && p->k <= INT_MAX &&
           p->lda <= INT_MAX && p->ldb <= INT_MAX && p->ldc <= INT_MAX &&
           batch_count <= INT_MAX;
}

static cublasStatus_t
submit_wide_gemm(cublasHandle_t handle, enum nvk_cublas_batched_math math,
                 bool strided, void *parameters, uint64_t elements, int max_grid_x)
{
    CUfunction function = NULL;
    cublasStatus_t status = ensure_wide_gemm_kernel(handle, math, strided, &function);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    const unsigned int threads = 128;
    const uint64_t blocks = (elements - 1) / threads + 1;
    const unsigned int grid = blocks > (uint64_t)max_grid_x
        ? (unsigned int)max_grid_x : (unsigned int)blocks;
    void *arguments[] = {parameters};
    return map_driver_error(cuLaunchKernel(function, grid, 1, 1, threads, 1, 1, 0,
                                           (CUstream)handle->stream, arguments, NULL));
}

static cublasStatus_t
launch_batched_gemm(cublasHandle_t handle, nvk_cublas_gemm_batched_wide_params *p,
                    enum nvk_cublas_batched_math math, int64_t n,
                    int64_t batch_count, bool use_inputs)
{
    const bool narrow = narrow_gemm_geometry(p, n, batch_count);
    if (narrow && math == NVK_BATCHED_I32) {
        const struct gemm_plan plan = {
            .handle = handle,
            .m = (int)p->m, .n = (int)n, .k = (int)p->k,
            .lda = (int)p->lda, .ldb = (int)p->ldb, .ldc = (int)p->ldc,
            .op_a = p->op_a != 0, .op_b = p->op_b != 0,
            .integer_alpha = (uint32_t)p->alpha[0], .integer_beta = (uint32_t)p->beta[0],
            .device_alpha = p->device_alpha, .device_beta = p->device_beta,
            .use_inputs = use_inputs,
        };
        return submit_gemm_i8(&plan, p->a_array, p->b_array, p->c_array,
                              (unsigned int)batch_count);
    }

    int max_grid_x;
    cublasStatus_t status = gemm_max_grid_x(&max_grid_x);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    const unsigned int threads = 128;
    const uint64_t blocks = (p->output_elements - 1) / threads + 1;
    const bool half_scales = math == NVK_BATCHED_F32_HALF_SCALE;
    if (narrow && !p->device_alpha && p->input_type != NVK_BATCHED_INPUT_I8 &&
        (math == NVK_BATCHED_F32 || half_scales)) {
        const unsigned int tile_x = ((unsigned int)p->m + 63) / 64;
        const unsigned int tile_y = ((unsigned int)n + 63) / 64;
        /* Older tiled images fetch the input table even when alpha or K is zero. */
        const bool tiled = use_inputs && tile_x <= (unsigned int)max_grid_x &&
                           tile_y <= 65535 && batch_count <= 65535;
        if (tiled || blocks <= (uint64_t)max_grid_x) {
            status = ensure_batched_gemm_kernel(handle);
            if (status != CUBLAS_STATUS_SUCCESS)
                return status;
            nvk_cublas_gemm_batched_ptrarray_params params = {
                .a_array = p->a_array, .b_array = p->b_array, .c_array = p->c_array,
                .m = (uint32_t)p->m, .n = (uint32_t)n, .k = (uint32_t)p->k,
                .batch_count = (uint32_t)batch_count,
                .lda = (uint32_t)p->lda, .ldb = (uint32_t)p->ldb, .ldc = (uint32_t)p->ldc,
                .op_a = p->op_a != 0, .op_b = p->op_b != 0,
                .input_type = p->input_type, .output_type = p->output_type,
                .alpha = use_inputs ? read_batched_float_scale(half_scales, p->alpha) : 0.0f,
                .beta = read_batched_float_scale(half_scales, p->beta),
            };
            void *parameters[] = {&params};
            if (tiled && handle->batched_gemm_tiled)
                return map_driver_error(cuLaunchKernel(handle->batched_gemm_tiled,
                    tile_x, tile_y, (unsigned int)batch_count, 256, 1, 1, 0,
                    (CUstream)handle->stream, parameters, NULL));
            if (blocks <= (uint64_t)max_grid_x)
                return map_driver_error(cuLaunchKernel(handle->batched_gemm,
                    (unsigned int)blocks, 1, 1, threads, 1, 1, 0,
                    (CUstream)handle->stream, parameters, NULL));
        }
    }

    return submit_wide_gemm(handle, math, false, p, p->output_elements, max_grid_x);
}

struct wide_gemm_plan {
    nvk_cublas_gemm_batched_wide_params params;
    const struct batched_gemm_format *format;
    struct gemm_matrix_layout a, b, c;
    bool use_inputs;
};

static cublasStatus_t
prepare_wide_gemm(cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
                  int64_t m, int64_t n, int64_t k, const void *alpha, cudaDataType a_type,
                  int64_t lda, cudaDataType b_type, int64_t ldb, const void *beta,
                  cudaDataType c_type, int64_t ldc, int64_t batch_count,
                  cublasComputeType_t compute, cublasGemmAlgo_t algorithm,
                  struct wide_gemm_plan *plan)
{
    const int64_t a_rows = transa == CUBLAS_OP_N ? m : k;
    const int64_t a_columns = transa == CUBLAS_OP_N ? k : m;
    const int64_t b_rows = transb == CUBLAS_OP_N ? k : n;
    const int64_t b_columns = transb == CUBLAS_OP_N ? n : k;
    if ((transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
        (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
        m < 0 || n < 0 || k < 0 || batch_count < 0 || !alpha || !beta ||
        lda < (a_rows > 1 ? a_rows : 1) || ldb < (b_rows > 1 ? b_rows : 1) ||
        ldc < (m > 1 ? m : 1) ||
        !known_cuda_data_type(a_type) || !known_cuda_data_type(b_type) ||
        !known_cuda_data_type(c_type) || !known_compute_type(compute) ||
        !known_gemm_algorithm(algorithm))
        return CUBLAS_STATUS_INVALID_VALUE;

    const struct batched_gemm_format *format = batched_gemm_format(a_type, c_type, compute);
    if (a_type != b_type || !format)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (format->math == NVK_BATCHED_I32 && ((lda | ldb) & 3) != 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    if (m == 0 || n == 0 || batch_count == 0)
        return CUBLAS_STATUS_SUCCESS;

    nvk_cublas_gemm_batched_wide_params p = {
        .m = (uint64_t)m, .k = (uint64_t)k,
        .lda = (uint64_t)lda, .ldb = (uint64_t)ldb, .ldc = (uint64_t)ldc,
        .op_a = (uint32_t)transa, .op_b = (uint32_t)transb,
        .input_type = format->input_code, .output_type = format->output_code,
    };
    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        p.device_alpha = (CUdeviceptr)(uintptr_t)alpha;
        p.device_beta = (CUdeviceptr)(uintptr_t)beta;
        if ((p.device_alpha | p.device_beta) % format->scale_bytes ||
            !gemm_range_accessible(p.device_alpha, format->scale_bytes, false) ||
            !gemm_range_accessible(p.device_beta, format->scale_bytes, false))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else {
        memcpy(p.alpha, alpha, format->scale_bytes);
        memcpy(p.beta, beta, format->scale_bytes);
    }
    const bool use_inputs = k != 0 && (p.device_alpha ||
        batched_host_scale_nonzero(format->math, p.alpha));
    size_t matrix_elements, output_elements;
    if (!size_multiply((size_t)m, (size_t)n, &matrix_elements) ||
        !size_multiply(matrix_elements, (size_t)batch_count, &output_elements) ||
        !describe_gemm_matrix(m, n, ldc, format->output_bytes, &plan->c) ||
        (use_inputs &&
         (!describe_gemm_matrix(a_rows, a_columns, lda, format->input_bytes, &plan->a) ||
          !describe_gemm_matrix(b_rows, b_columns, ldb, format->input_bytes, &plan->b))))
        return CUBLAS_STATUS_INVALID_VALUE;
    p.matrix_elements = matrix_elements;
    p.output_elements = output_elements;
    plan->params = p;
    plan->format = format;
    plan->use_inputs = use_inputs;
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
gemm_batched_ex(cublasHandle_t candidate, cublasOperation_t transa, cublasOperation_t transb,
                 int64_t m, int64_t n, int64_t k, const void *alpha,
                 const void *const a_array[], cudaDataType a_type, int64_t lda,
                 const void *const b_array[], cudaDataType b_type, int64_t ldb,
                 const void *beta, void *const c_array[], cudaDataType c_type, int64_t ldc,
                 int64_t batch_count, cublasComputeType_t compute, cublasGemmAlgo_t algorithm)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    struct wide_gemm_plan plan = {0};
    status = prepare_wide_gemm(handle, transa, transb, m, n, k, alpha, a_type, lda,
                               b_type, ldb, beta, c_type, ldc, batch_count, compute,
                               algorithm, &plan);
    nvk_cublas_gemm_batched_wide_params *p = &plan.params;
    if (status != CUBLAS_STATUS_SUCCESS || p->output_elements == 0)
        return status;

    size_t table_bytes;
    if (!size_multiply((size_t)batch_count, sizeof(CUdeviceptr), &table_bytes) ||
        !gemm_pointer_table_slice(c_array, 0, table_bytes, &p->c_array) ||
        (plan.use_inputs &&
         (!gemm_pointer_table_slice(a_array, 0, table_bytes, &p->a_array) ||
          !gemm_pointer_table_slice(b_array, 0, table_bytes, &p->b_array))))
        return CUBLAS_STATUS_INVALID_VALUE;
    return launch_batched_gemm(handle, p, plan.format->math, n, batch_count, plan.use_inputs);
}

static cublasStatus_t
submit_legacy_strided_gemm(cublasHandle_t handle, const struct wide_gemm_plan *plan,
                           const nvk_cublas_gemm_strided_wide_params *params,
                           int n, uint64_t batch_count)
{
    const struct batched_gemm_format *format = plan->format;
    const bool integer = format->math == NVK_BATCHED_I32;
    const bool half_scales = format->math == NVK_BATCHED_F32_HALF_SCALE;
    const nvk_cublas_gemm_batched_wide_params *p = &params->matrix;
    const struct gemm_plan narrow = {
        .handle = handle,
        .m = (int)p->m, .n = n, .k = (int)p->k,
        .lda = (int)p->lda, .ldb = (int)p->ldb, .ldc = (int)p->ldc,
        .op_a = p->op_a != 0, .op_b = p->op_b != 0,
        .input_dtype = (int)p->input_type, .output_dtype = (int)p->output_type,
        .b_element_size = format->input_bytes, .c_element_size = format->output_bytes,
        .alpha = integer ? 0.0f : read_batched_float_scale(half_scales, p->alpha),
        .beta = integer ? 0.0f : read_batched_float_scale(half_scales, p->beta),
        .integer_alpha = (uint32_t)p->alpha[0], .integer_beta = (uint32_t)p->beta[0],
        .device_alpha = p->device_alpha, .device_beta = p->device_beta,
        .grid_x = ((unsigned int)p->m + 15u) / 16u,
        .grid_y = ((unsigned int)n + 15u) / 16u,
        .integer = integer, .use_inputs = plan->use_inputs,
    };
    for (uint64_t i = 0; i < batch_count; ++i) {
        cublasStatus_t status = submit_gemm(&narrow, p->a_array + i * params->step_a,
                                          p->b_array + i * params->step_b,
                                          p->c_array + i * params->step_c);
        if (status != CUBLAS_STATUS_SUCCESS)
            return status;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
gemm_matrix_ex(cublasHandle_t candidate,
                cublasOperation_t transa, cublasOperation_t transb,
                int64_t m, int64_t n, int64_t k, const void *alpha,
                const void *a, cudaDataType a_type, int64_t lda, long long stride_a,
                const void *b, cudaDataType b_type, int64_t ldb, long long stride_b,
                const void *beta, void *c, cudaDataType c_type, int64_t ldc, long long stride_c,
                int64_t batch_count, cublasComputeType_t compute, cublasGemmAlgo_t algorithm,
                bool strided)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (strided && (stride_a == 0 || stride_b == 0 || stride_c == 0))
        return CUBLAS_STATUS_INVALID_VALUE;

    struct wide_gemm_plan plan = {0};
    status = prepare_wide_gemm(handle, transa, transb, m, n, k, alpha, a_type, lda,
                               b_type, ldb, beta, c_type, ldc, batch_count, compute,
                               algorithm, &plan);
    if (status != CUBLAS_STATUS_SUCCESS || plan.params.output_elements == 0)
        return status;

    const struct batched_gemm_format *format = plan.format;
    const enum nvk_cublas_batched_math math = format->math;
    const bool integer = math == NVK_BATCHED_I32;
    const size_t input_alignment = integer ? 4 : format->input_bytes;
    const uint64_t count = (uint64_t)batch_count;
    nvk_cublas_gemm_strided_wide_params params = {.matrix = plan.params};
    nvk_cublas_gemm_batched_wide_params *p = &params.matrix;
    p->a_array = (CUdeviceptr)(uintptr_t)a;
    p->b_array = (CUdeviceptr)(uintptr_t)b;
    p->c_array = (CUdeviceptr)(uintptr_t)c;
    if (c_batches_overlap(p->m, (uint64_t)n, p->ldc, plan.c.span_bytes / format->output_bytes,
                          stride_c, count) ||
        !validate_gemm_strides(p->c_array, stride_c, count, format->output_bytes,
                               format->output_bytes, &plan.c, true, &params.step_c) ||
        (plan.use_inputs &&
         (!validate_gemm_strides(p->a_array, stride_a, count, format->input_bytes,
                                 input_alignment, &plan.a, false, &params.step_a) ||
          !validate_gemm_strides(p->b_array, stride_b, count, format->input_bytes,
                                 input_alignment, &plan.b, false, &params.step_b))))
        return CUBLAS_STATUS_INVALID_VALUE;

    const bool legacy_float = !p->device_alpha && format->input_code != NVK_BATCHED_INPUT_I8 &&
        (math == NVK_BATCHED_F32 || math == NVK_BATCHED_F32_HALF_SCALE) &&
        (!plan.use_inputs ||
         (plan.a.span_bytes / format->input_bytes - 1 <= INT_MAX &&
          plan.b.span_bytes / format->input_bytes - 1 <= INT_MAX));
    if (narrow_gemm_geometry(p, n, batch_count) && (integer || legacy_float))
        return submit_legacy_strided_gemm(handle, &plan, &params, (int)n, count);

    int max_grid_x;
    status = gemm_max_grid_x(&max_grid_x);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    return submit_wide_gemm(handle, math, true, &params, p->output_elements, max_grid_x);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *a, cudaDataType a_type, int lda,
    const void *b, cudaDataType b_type, int ldb,
    const void *beta, void *c, cudaDataType c_type, int ldc,
    cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, 0,
        b, b_type, ldb, 0,
        beta, c, c_type, ldc, 0, 1,
        compute_type, algorithm, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const void *alpha,
    const void *a, cudaDataType a_type, int64_t lda,
    const void *b, cudaDataType b_type, int64_t ldb,
    const void *beta, void *c, cudaDataType c_type, int64_t ldc,
    cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, 0,
        b, b_type, ldb, 0,
        beta, c, c_type, ldc, 0, 1,
        compute_type, algorithm, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmStridedBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *a, cudaDataType a_type, int lda, long long stride_a,
    const void *b, cudaDataType b_type, int ldb, long long stride_b,
    const void *beta, void *c, cudaDataType c_type, int ldc, long long stride_c,
    int batch_count,
    cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, stride_a,
        b, b_type, ldb, stride_b,
        beta, c, c_type, ldc, stride_c, batch_count,
        compute_type, algorithm, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmStridedBatchedEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const void *alpha,
    const void *a, cudaDataType a_type, int64_t lda, long long stride_a,
    const void *b, cudaDataType b_type, int64_t ldb, long long stride_b,
    const void *beta, void *c, cudaDataType c_type, int64_t ldc, long long stride_c,
    int64_t batch_count,
    cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, stride_a,
        b, b_type, ldb, stride_b,
        beta, c, c_type, ldc, stride_c, batch_count,
        compute_type, algorithm, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha,
    const void *a, cudaDataType a_type, int lda,
    const void *b, cudaDataType b_type, int ldb,
    const float *beta, void *c, cudaDataType c_type, int ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, 0,
        b, b_type, ldb, 0,
        beta, c, c_type, ldc, 0, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const float *alpha,
    const void *a, cudaDataType a_type, int64_t lda,
    const void *b, cudaDataType b_type, int64_t ldb,
    const float *beta, void *c, cudaDataType c_type, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, a_type, lda, 0,
        b, b_type, ldb, 0,
        beta, c, c_type, ldc, 0, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemm(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const __half *alpha,
    const __half *a, int lda,
    const __half *b, int ldb,
    const __half *beta, __half *c, int ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_16F, lda, 0,
        b, CUDA_R_16F, ldb, 0,
        beta, c, CUDA_R_16F, ldc, 0, 1,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemm_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const __half *alpha,
    const __half *a, int64_t lda,
    const __half *b, int64_t ldb,
    const __half *beta, __half *c, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_16F, lda, 0,
        b, CUDA_R_16F, ldb, 0,
        beta, c, CUDA_R_16F, ldc, 0, 1,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemm_v2(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha,
    const float *a, int lda,
    const float *b, int ldb,
    const float *beta, float *c, int ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_32F, lda, 0,
        b, CUDA_R_32F, ldb, 0,
        beta, c, CUDA_R_32F, ldc, 0, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const float *alpha,
    const float *a, int64_t lda,
    const float *b, int64_t ldb,
    const float *beta, float *c, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_32F, lda, 0,
        b, CUDA_R_32F, ldb, 0,
        beta, c, CUDA_R_32F, ldc, 0, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const double *alpha,
    const double *a, int64_t lda,
    const double *b, int64_t ldb,
    const double *beta, double *c, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_64F, lda, 0,
        b, CUDA_R_64F, ldb, 0,
        beta, c, CUDA_R_64F, ldc, 0, 1,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuComplex *alpha,
    const cuComplex *a, int64_t lda,
    const cuComplex *b, int64_t ldb,
    const cuComplex *beta, cuComplex *c, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_C_32F, lda, 0,
        b, CUDA_C_32F, ldb, 0,
        beta, c, CUDA_C_32F, ldc, 0, 1,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemm_v2_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuDoubleComplex *alpha,
    const cuDoubleComplex *a, int64_t lda,
    const cuDoubleComplex *b, int64_t ldb,
    const cuDoubleComplex *beta, cuDoubleComplex *c, int64_t ldc)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_C_64F, lda, 0,
        b, CUDA_C_64F, ldb, 0,
        beta, c, CUDA_C_64F, ldc, 0, 1,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const __half *alpha,
    const __half *a, int lda, long long stride_a,
    const __half *b, int ldb, long long stride_b,
    const __half *beta, __half *c, int ldc, long long stride_c,
    int batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_16F, lda, stride_a,
        b, CUDA_R_16F, ldb, stride_b,
        beta, c, CUDA_R_16F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const __half *alpha,
    const __half *a, int64_t lda, long long stride_a,
    const __half *b, int64_t ldb, long long stride_b,
    const __half *beta, __half *c, int64_t ldc, long long stride_c,
    int64_t batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_16F, lda, stride_a,
        b, CUDA_R_16F, ldb, stride_b,
        beta, c, CUDA_R_16F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmStridedBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha,
    const float *a, int lda, long long stride_a,
    const float *b, int ldb, long long stride_b,
    const float *beta, float *c, int ldc, long long stride_c,
    int batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_32F, lda, stride_a,
        b, CUDA_R_32F, ldb, stride_b,
        beta, c, CUDA_R_32F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const float *alpha,
    const float *a, int64_t lda, long long stride_a,
    const float *b, int64_t ldb, long long stride_b,
    const float *beta, float *c, int64_t ldc, long long stride_c,
    int64_t batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_32F, lda, stride_a,
        b, CUDA_R_32F, ldb, stride_b,
        beta, c, CUDA_R_32F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const double *alpha,
    const double *a, int64_t lda, long long stride_a,
    const double *b, int64_t ldb, long long stride_b,
    const double *beta, double *c, int64_t ldc, long long stride_c,
    int64_t batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_R_64F, lda, stride_a,
        b, CUDA_R_64F, ldb, stride_b,
        beta, c, CUDA_R_64F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuComplex *alpha,
    const cuComplex *a, int64_t lda, long long stride_a,
    const cuComplex *b, int64_t ldb, long long stride_b,
    const cuComplex *beta, cuComplex *c, int64_t ldc, long long stride_c,
    int64_t batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_C_32F, lda, stride_a,
        b, CUDA_C_32F, ldb, stride_b,
        beta, c, CUDA_C_32F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemmStridedBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuDoubleComplex *alpha,
    const cuDoubleComplex *a, int64_t lda, long long stride_a,
    const cuDoubleComplex *b, int64_t ldb, long long stride_b,
    const cuDoubleComplex *beta, cuDoubleComplex *c, int64_t ldc, long long stride_c,
    int64_t batch_count)
{
    return gemm_matrix_ex(handle, transa, transb, m, n, k, alpha,
        a, CUDA_C_64F, lda, stride_a,
        b, CUDA_C_64F, ldb, stride_b,
        beta, c, CUDA_C_64F, ldc, stride_c, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmBatchedEx(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const void *alpha,
    const void *const a_array[], cudaDataType a_type, int lda,
    const void *const b_array[], cudaDataType b_type, int ldb,
    const void *beta, void *const c_array[], cudaDataType c_type, int ldc,
    int batch_count, cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_batched_ex(handle, transa, transb, m, n, k, alpha,
                           a_array, a_type, lda, b_array, b_type, ldb,
                           beta, c_array, c_type, ldc, batch_count, compute_type, algorithm);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmBatchedEx_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const void *alpha,
    const void *const a_array[], cudaDataType a_type, int64_t lda,
    const void *const b_array[], cudaDataType b_type, int64_t ldb,
    const void *beta, void *const c_array[], cudaDataType c_type, int64_t ldc,
    int64_t batch_count, cublasComputeType_t compute_type, cublasGemmAlgo_t algorithm)
{
    return gemm_batched_ex(handle, transa, transb, m, n, k, alpha,
                           a_array, a_type, lda, b_array, b_type, ldb,
                           beta, c_array, c_type, ldc, batch_count, compute_type, algorithm);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const __half *alpha,
    const __half *const a_array[], int lda, const __half *const b_array[],
    int ldb, const __half *beta, __half *const c_array[], int ldc,
    int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_16F, lda,
        (const void *const *)b_array, CUDA_R_16F, ldb,
        beta, (void *const *)c_array, CUDA_R_16F, ldc, batch_count,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasHgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const __half *alpha,
    const __half *const a_array[], int64_t lda, const __half *const b_array[],
    int64_t ldb, const __half *beta, __half *const c_array[], int64_t ldc,
    int64_t batch_count)
{
    return cublasGemmBatchedEx_64(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_16F, lda,
        (const void *const *)b_array, CUDA_R_16F, ldb,
        beta, (void *const *)c_array, CUDA_R_16F, ldc, batch_count,
        CUBLAS_COMPUTE_16F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const float *alpha,
    const float *const a_array[], int lda, const float *const b_array[],
    int ldb, const float *beta, float *const c_array[], int ldc,
    int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_32F, lda,
        (const void *const *)b_array, CUDA_R_32F, ldb,
        beta, (void *const *)c_array, CUDA_R_32F, ldc, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const float *alpha,
    const float *const a_array[], int64_t lda, const float *const b_array[],
    int64_t ldb, const float *beta, float *const c_array[], int64_t ldc,
    int64_t batch_count)
{
    return cublasGemmBatchedEx_64(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_32F, lda,
        (const void *const *)b_array, CUDA_R_32F, ldb,
        beta, (void *const *)c_array, CUDA_R_32F, ldc, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const double *alpha,
    const double *const a_array[], int lda, const double *const b_array[],
    int ldb, const double *beta, double *const c_array[], int ldc,
    int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_64F, lda,
        (const void *const *)b_array, CUDA_R_64F, ldb,
        beta, (void *const *)c_array, CUDA_R_64F, ldc, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const double *alpha,
    const double *const a_array[], int64_t lda, const double *const b_array[],
    int64_t ldb, const double *beta, double *const c_array[], int64_t ldc,
    int64_t batch_count)
{
    return cublasGemmBatchedEx_64(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_R_64F, lda,
        (const void *const *)b_array, CUDA_R_64F, ldb,
        beta, (void *const *)c_array, CUDA_R_64F, ldc, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const cuComplex *alpha,
    const cuComplex *const a_array[], int lda, const cuComplex *const b_array[],
    int ldb, const cuComplex *beta, cuComplex *const c_array[], int ldc,
    int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_C_32F, lda,
        (const void *const *)b_array, CUDA_C_32F, ldb,
        beta, (void *const *)c_array, CUDA_C_32F, ldc, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuComplex *alpha,
    const cuComplex *const a_array[], int64_t lda, const cuComplex *const b_array[],
    int64_t ldb, const cuComplex *beta, cuComplex *const c_array[], int64_t ldc,
    int64_t batch_count)
{
    return cublasGemmBatchedEx_64(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_C_32F, lda,
        (const void *const *)b_array, CUDA_C_32F, ldb,
        beta, (void *const *)c_array, CUDA_C_32F, ldc, batch_count,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemmBatched(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int m, int n, int k, const cuDoubleComplex *alpha,
    const cuDoubleComplex *const a_array[], int lda, const cuDoubleComplex *const b_array[],
    int ldb, const cuDoubleComplex *beta, cuDoubleComplex *const c_array[], int ldc,
    int batch_count)
{
    return cublasGemmBatchedEx(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_C_64F, lda,
        (const void *const *)b_array, CUDA_C_64F, ldb,
        beta, (void *const *)c_array, CUDA_C_64F, ldc, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgemmBatched_64(
    cublasHandle_t handle, cublasOperation_t transa, cublasOperation_t transb,
    int64_t m, int64_t n, int64_t k, const cuDoubleComplex *alpha,
    const cuDoubleComplex *const a_array[], int64_t lda, const cuDoubleComplex *const b_array[],
    int64_t ldb, const cuDoubleComplex *beta, cuDoubleComplex *const c_array[], int64_t ldc,
    int64_t batch_count)
{
    return cublasGemmBatchedEx_64(handle, transa, transb, m, n, k, alpha,
        (const void *const *)a_array, CUDA_C_64F, lda,
        (const void *const *)b_array, CUDA_C_64F, ldb,
        beta, (void *const *)c_array, CUDA_C_64F, ldc, batch_count,
        CUBLAS_COMPUTE_64F, CUBLAS_GEMM_DEFAULT);
}

struct grouped_gemm_arrays {
    const cublasOperation_t *transa, *transb;
    const void *m, *n, *k, *lda, *ldb, *ldc;
    const void *alpha, *beta;
    const void *a_array, *b_array, *c_array;
    const void *group_size;
    int64_t group_count;
    bool wide;
};

static int64_t
grouped_gemm_dimension(const void *array, size_t group, bool wide)
{
    return wide ? ((const int64_t *)array)[group] : ((const int *)array)[group];
}

static cublasStatus_t
prepare_grouped_gemm(const struct grouped_gemm_arrays *groups, uint32_t type,
                     size_t element_size, nvk_cublas_gemm_grouped_params *plans,
                     size_t *plan_count)
{
    const bool double_scales = type == NVK_CUBLAS_GROUPED_TYPE_F64;
    const bool wide = groups->wide;
    size_t offset = 0;

    for (size_t group = 0; group < (size_t)groups->group_count; ++group) {
        const cublasOperation_t transa = groups->transa[group];
        const cublasOperation_t transb = groups->transb[group];
        const int64_t m = grouped_gemm_dimension(groups->m, group, wide);
        const int64_t n = grouped_gemm_dimension(groups->n, group, wide);
        const int64_t k = grouped_gemm_dimension(groups->k, group, wide);
        const int64_t lda = grouped_gemm_dimension(groups->lda, group, wide);
        const int64_t ldb = grouped_gemm_dimension(groups->ldb, group, wide);
        const int64_t ldc = grouped_gemm_dimension(groups->ldc, group, wide);
        const int64_t batch = grouped_gemm_dimension(groups->group_size, group, wide);
        const int64_t a_rows = transa == CUBLAS_OP_N ? m : k;
        const int64_t a_columns = transa == CUBLAS_OP_N ? k : m;
        const int64_t b_rows = transb == CUBLAS_OP_N ? k : n;
        const int64_t b_columns = transb == CUBLAS_OP_N ? n : k;
        size_t table_bytes;

        if ((transa != CUBLAS_OP_N && transa != CUBLAS_OP_T && transa != CUBLAS_OP_C) ||
            (transb != CUBLAS_OP_N && transb != CUBLAS_OP_T && transb != CUBLAS_OP_C) ||
            m < 0 || n < 0 || k < 0 || batch < 0 ||
            lda < (a_rows > 1 ? a_rows : 1) ||
            ldb < (b_rows > 1 ? b_rows : 1) ||
            ldc < (m > 1 ? m : 1) ||
            !size_multiply((size_t)batch, sizeof(CUdeviceptr), &table_bytes) ||
            table_bytes > SIZE_MAX - offset)
            return CUBLAS_STATUS_INVALID_VALUE;

        const size_t group_offset = offset;
        offset += table_bytes;
        if (batch == 0 || m == 0 || n == 0)
            continue;

        const double alpha = double_scales ? ((const double *)groups->alpha)[group]
                                           : ((const float *)groups->alpha)[group];
        const double beta = double_scales ? ((const double *)groups->beta)[group]
                                          : ((const float *)groups->beta)[group];
        const bool use_inputs = alpha != 0.0 && k != 0;
        nvk_cublas_gemm_grouped_params params = {0};
        size_t matrix_elements, output_elements, matrix_bytes;

        /* Only inspect the allocation backing each device table slice.
         * Member pointers are consumed on stream, including during replay. */
        if (!size_multiply((size_t)m, (size_t)n, &matrix_elements) ||
            !size_multiply(matrix_elements, (size_t)batch, &output_elements) ||
            !matrix_span(m, n, ldc, element_size, &matrix_bytes) ||
            !gemm_pointer_table_slice(groups->c_array, group_offset, table_bytes,
                                      &params.c_array) ||
            (use_inputs &&
             (!matrix_span(a_rows, a_columns, lda, element_size, &matrix_bytes) ||
              !matrix_span(b_rows, b_columns, ldb, element_size, &matrix_bytes) ||
              !gemm_pointer_table_slice(groups->a_array, group_offset, table_bytes,
                                        &params.a_array) ||
              !gemm_pointer_table_slice(groups->b_array, group_offset, table_bytes,
                                        &params.b_array))))
            return CUBLAS_STATUS_INVALID_VALUE;

        params.m = (uint64_t)m;
        params.k = (uint64_t)k;
        params.lda = (uint64_t)lda;
        params.ldb = (uint64_t)ldb;
        params.ldc = (uint64_t)ldc;
        params.matrix_elements = matrix_elements;
        params.output_elements = output_elements;
        params.alpha = alpha;
        params.beta = beta;
        params.transa = transa != CUBLAS_OP_N;
        params.transb = transb != CUBLAS_OP_N;
        params.type = type;
        plans[(*plan_count)++] = params;
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
submit_grouped_gemm(cublasHandle_t handle, nvk_cublas_gemm_grouped_params *plans,
                    size_t plan_count)
{
    int max_grid_x;
    cublasStatus_t status = gemm_max_grid_x(&max_grid_x);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    status = ensure_gemm_grouped_kernel(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    const unsigned int threads = 128;
    for (size_t i = 0; i < plan_count; ++i) {
        const uint64_t elements = plans[i].output_elements;
        const uint64_t blocks = (elements - 1) / threads + 1;
        const unsigned int grid = blocks > (uint64_t)max_grid_x
            ? (unsigned int)max_grid_x : (unsigned int)blocks;
        void *kernel_parameters[] = {&plans[i]};
        CUresult result = cuLaunchKernel(handle->gemm_grouped, grid, 1, 1, threads, 1, 1, 0,
                                         (CUstream)handle->stream, kernel_parameters, NULL);
        if (result != CUDA_SUCCESS)
            return map_driver_error(result);
    }
    return CUBLAS_STATUS_SUCCESS;
}

static cublasStatus_t
gemm_grouped(cublasHandle_t candidate, const struct grouped_gemm_arrays *groups,
             cudaDataType_t a_type, cudaDataType_t b_type, cudaDataType_t c_type,
             cublasComputeType_t compute_type)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope scope __attribute__((cleanup(release_handle_scope))) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (!groups->transa || !groups->transb || !groups->m || !groups->n ||
        !groups->k || !groups->lda || !groups->ldb || !groups->ldc ||
        !groups->alpha || !groups->beta || !groups->group_size ||
        groups->group_count < 0 || !known_cuda_data_type(a_type) ||
        !known_cuda_data_type(b_type) || !known_cuda_data_type(c_type) ||
        !known_compute_type(compute_type))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (handle->pointer_mode != CUBLAS_POINTER_MODE_HOST ||
        a_type != b_type || a_type != c_type)
        return CUBLAS_STATUS_NOT_SUPPORTED;

    uint32_t type;
    size_t element_size;
    switch (a_type) {
    case CUDA_R_64F:
        if (compute_type != CUBLAS_COMPUTE_64F && compute_type != CUBLAS_COMPUTE_64F_PEDANTIC)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        type = NVK_CUBLAS_GROUPED_TYPE_F64;
        element_size = sizeof(double);
        break;
    case CUDA_R_32F:
        if (compute_type != CUBLAS_COMPUTE_32F && compute_type != CUBLAS_COMPUTE_32F_PEDANTIC &&
            compute_type != CUBLAS_COMPUTE_32F_FAST_TF32)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        type = NVK_GEMM_TYPE_F32;
        element_size = sizeof(float);
        break;
    case CUDA_R_16F:
    case CUDA_R_16BF:
        if (compute_type != CUBLAS_COMPUTE_32F)
            return CUBLAS_STATUS_NOT_SUPPORTED;
        type = a_type == CUDA_R_16F ? NVK_GEMM_TYPE_F16 : NVK_GEMM_TYPE_BF16;
        element_size = sizeof(uint16_t);
        break;
    default:
        return CUBLAS_STATUS_NOT_SUPPORTED;
    }

    if (groups->group_count == 0)
        return CUBLAS_STATUS_SUCCESS;

    size_t plan_bytes;
    if (!size_multiply((size_t)groups->group_count, sizeof(nvk_cublas_gemm_grouped_params),
                       &plan_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    nvk_cublas_gemm_grouped_params *plans = malloc(plan_bytes);
    if (!plans)
        return CUBLAS_STATUS_ALLOC_FAILED;

    size_t plan_count = 0;
    status = prepare_grouped_gemm(groups, type, element_size, plans, &plan_count);
    if (status == CUBLAS_STATUS_SUCCESS && plan_count > 0)
        status = submit_grouped_gemm(handle, plans, plan_count);
    free(plans);
    return status;
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmGroupedBatchedEx(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int m_array[], const int n_array[], const int k_array[],
    const void *alpha_array, const void *const a_array[],
    cudaDataType_t a_type, const int lda_array[],
    const void *const b_array[], cudaDataType_t b_type, const int ldb_array[],
    const void *beta_array, void *const c_array[], cudaDataType_t c_type,
    const int ldc_array[], int group_count, const int group_size[],
    cublasComputeType_t compute_type)
{
    const struct grouped_gemm_arrays groups = {
        .transa = transa_array, .transb = transb_array,
        .m = m_array, .n = n_array, .k = k_array,
        .lda = lda_array, .ldb = ldb_array, .ldc = ldc_array,
        .alpha = alpha_array, .beta = beta_array,
        .a_array = a_array, .b_array = b_array, .c_array = c_array,
        .group_size = group_size, .group_count = group_count, .wide = false,
    };
    return gemm_grouped(handle, &groups, a_type, b_type, c_type, compute_type);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasGemmGroupedBatchedEx_64(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int64_t m_array[], const int64_t n_array[], const int64_t k_array[],
    const void *alpha_array, const void *const a_array[],
    cudaDataType_t a_type, const int64_t lda_array[],
    const void *const b_array[], cudaDataType_t b_type, const int64_t ldb_array[],
    const void *beta_array, void *const c_array[], cudaDataType_t c_type,
    const int64_t ldc_array[], int64_t group_count, const int64_t group_size[],
    cublasComputeType_t compute_type)
{
    const struct grouped_gemm_arrays groups = {
        .transa = transa_array, .transb = transb_array,
        .m = m_array, .n = n_array, .k = k_array,
        .lda = lda_array, .ldb = ldb_array, .ldc = ldc_array,
        .alpha = alpha_array, .beta = beta_array,
        .a_array = a_array, .b_array = b_array, .c_array = c_array,
        .group_size = group_size, .group_count = group_count, .wide = true,
    };
    return gemm_grouped(handle, &groups, a_type, b_type, c_type, compute_type);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmGroupedBatched(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int m_array[], const int n_array[], const int k_array[],
    const float alpha_array[], const float *const a_array[],
    const int lda_array[], const float *const b_array[],
    const int ldb_array[], const float beta_array[], float *const c_array[],
    const int ldc_array[], int group_count, const int group_size[])
{
    return cublasGemmGroupedBatchedEx(
        handle, transa_array, transb_array, m_array, n_array, k_array,
        alpha_array, (const void *const *)a_array, CUDA_R_32F, lda_array,
        (const void *const *)b_array, CUDA_R_32F, ldb_array,
        beta_array, (void *const *)c_array, CUDA_R_32F, ldc_array,
        group_count, group_size, CUBLAS_COMPUTE_32F);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgemmGroupedBatched_64(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int64_t m_array[], const int64_t n_array[], const int64_t k_array[],
    const float alpha_array[], const float *const a_array[],
    const int64_t lda_array[], const float *const b_array[],
    const int64_t ldb_array[], const float beta_array[], float *const c_array[],
    const int64_t ldc_array[], int64_t group_count, const int64_t group_size[])
{
    return cublasGemmGroupedBatchedEx_64(
        handle, transa_array, transb_array, m_array, n_array, k_array,
        alpha_array, (const void *const *)a_array, CUDA_R_32F, lda_array,
        (const void *const *)b_array, CUDA_R_32F, ldb_array,
        beta_array, (void *const *)c_array, CUDA_R_32F, ldc_array,
        group_count, group_size, CUBLAS_COMPUTE_32F);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemmGroupedBatched(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int m_array[], const int n_array[], const int k_array[],
    const double alpha_array[], const double *const a_array[],
    const int lda_array[], const double *const b_array[],
    const int ldb_array[], const double beta_array[], double *const c_array[],
    const int ldc_array[], int group_count, const int group_size[])
{
    return cublasGemmGroupedBatchedEx(
        handle, transa_array, transb_array, m_array, n_array, k_array,
        alpha_array, (const void *const *)a_array, CUDA_R_64F, lda_array,
        (const void *const *)b_array, CUDA_R_64F, ldb_array,
        beta_array, (void *const *)c_array, CUDA_R_64F, ldc_array,
        group_count, group_size, CUBLAS_COMPUTE_64F);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgemmGroupedBatched_64(
    cublasHandle_t handle, const cublasOperation_t transa_array[],
    const cublasOperation_t transb_array[],
    const int64_t m_array[], const int64_t n_array[], const int64_t k_array[],
    const double alpha_array[], const double *const a_array[],
    const int64_t lda_array[], const double *const b_array[],
    const int64_t ldb_array[], const double beta_array[], double *const c_array[],
    const int64_t ldc_array[], int64_t group_count, const int64_t group_size[])
{
    return cublasGemmGroupedBatchedEx_64(
        handle, transa_array, transb_array, m_array, n_array, k_array,
        alpha_array, (const void *const *)a_array, CUDA_R_64F, lda_array,
        (const void *const *)b_array, CUDA_R_64F, ldb_array,
        beta_array, (void *const *)c_array, CUDA_R_64F, ldc_array,
        group_count, group_size, CUBLAS_COMPUTE_64F);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasStrsmBatched(cublasHandle_t candidate,
                   cublasSideMode_t side,
                   cublasFillMode_t uplo,
                   cublasOperation_t trans,
                   cublasDiagType_t diag,
                   int m,
                   int n,
                   const float *alpha,
                   const float *const a_array[],
                   int lda,
                   float *const b_array[],
                   int ldb,
                   int batch_count)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    size_t pointer_array_bytes;
    size_t vector_count;
    size_t grid_blocks;
    size_t a_matrix_bytes;
    size_t b_matrix_bytes;
    uint32_t order;
    uint32_t rhs_count;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUresult driver_result;
    CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    CUdeviceptr b_array_address = (CUdeviceptr)(uintptr_t)b_array;
    nvk_cublas_strsm_batched_params parameters;
    nvk_cublas_strsm_batched_params_v2 parameters_v2;
    void *kernel_parameters[1];
    CUfunction function;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    const bool device_alpha = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE;
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) ||
        m < 0 || n < 0 || batch_count < 0 || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;

    order = (uint32_t)(side == CUBLAS_SIDE_LEFT ? m : n);
    rhs_count = (uint32_t)(side == CUBLAS_SIDE_LEFT ? n : m);
    if (lda < (order ? (int)order : 1) || ldb < (m ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_count == 0 || m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;

    const CUdeviceptr alpha_address = (CUdeviceptr)(uintptr_t)alpha;
    if (device_alpha && (alpha_address % _Alignof(float) ||
                         !gemm_range_accessible(alpha_address, sizeof(float), false)))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!matrix_span((int)order, (int)order, lda, sizeof(float),
                     &a_matrix_bytes) ||
        !matrix_span(m, n, ldb, sizeof(float), &b_matrix_bytes) ||
        a_matrix_bytes == 0 || b_matrix_bytes == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!a_array || !b_array ||
        ((uintptr_t)a_array & (uintptr_t)7) != 0 ||
        ((uintptr_t)b_array & (uintptr_t)7) != 0 ||
        !size_multiply((size_t)batch_count, sizeof(CUdeviceptr),
                       &pointer_array_bytes) ||
        !gemm_range_accessible(a_array_address, pointer_array_bytes, false) ||
        !gemm_range_accessible(b_array_address, pointer_array_bytes, false))
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!size_multiply((size_t)batch_count, (size_t)rhs_count, &vector_count) ||
        vector_count == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    grid_blocks = vector_count / 128 + (vector_count % 128 != 0);
    if (grid_blocks == 0 || grid_blocks > UINT_MAX)
        return CUBLAS_STATUS_INVALID_VALUE;

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_strsm_batched_kernel(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.b_array = (uint64_t)b_array_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.batch_count = (uint32_t)batch_count;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.side = (uint32_t)side;
    parameters.uplo = (uint32_t)uplo;
    parameters.trans = (uint32_t)trans;
    parameters.diag = (uint32_t)diag;
    function = handle->strsm_batched;
    if (device_alpha) {
        if (!handle->strsm_batched_v2) {
            driver_result = cuModuleGetFunction(&function, handle->strsm_module,
                                                "nvk_cublas_strsm_batched_v2");
            if (driver_result == CUDA_ERROR_NOT_FOUND)
                return CUBLAS_STATUS_NOT_SUPPORTED;
            if (driver_result != CUDA_SUCCESS)
                return map_driver_error(driver_result);
            handle->strsm_batched_v2 = function;
        }
        parameters_v2.base = parameters;
        parameters_v2.alpha_address = alpha_address;
        kernel_parameters[0] = &parameters_v2;
        function = handle->strsm_batched_v2;
    } else {
        parameters.alpha = *alpha;
        kernel_parameters[0] = &parameters;
    }

    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
cublas_geqrf_batched_impl(cublasHandle_t candidate,
                          int m,
                          int n,
                          const void *a_array,
                          int lda,
                          const void *tau_array,
                          int *info,
                          int batch_size,
                          unsigned int type)
{
    cublasHandle_t handle = NULL;
    cublasStatus_t status;
    CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    CUdeviceptr tau_array_address = (CUdeviceptr)(uintptr_t)tau_array;
    size_t pointer_array_bytes;
    int max_grid_x = 0;
    CUdevice device = 0;
    nvk_cublas_geqrf_batched_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    *info = 0;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (m < 0) {
        *info = -2;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) {
        *info = -3;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (lda < (m > 0 ? m : 1)) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size < 0) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size == 0 || m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!a_array) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!tau_array) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (type >= 4 || a_array_address % sizeof(CUdeviceptr) != 0 ||
        !size_multiply((size_t)batch_size, sizeof(CUdeviceptr),
                       &pointer_array_bytes) ||
        !device_range_contains(a_array_address, pointer_array_bytes)) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (tau_array_address % sizeof(CUdeviceptr) != 0 ||
        !device_range_contains(tau_array_address, pointer_array_bytes)) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || batch_size > max_grid_x) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    status = ensure_geqrf_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.tau_array = (uint64_t)tau_array_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.lda = (uint32_t)lda;
    parameters.batch_size = (uint32_t)batch_size;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->geqrf_batched[type],
                                   (unsigned int)batch_size, 1, 1,
                                   NVK_CUBLAS_GEQRF_BATCHED_THREADS, 1, 1,
                                   0, (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    float *const a_array[],
                    int lda,
                    float *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 0);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    double *const a_array[],
                    int lda,
                    double *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 1);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    cuComplex *const a_array[],
                    int lda,
                    cuComplex *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgeqrfBatched(cublasHandle_t handle,
                    int m,
                    int n,
                    cuDoubleComplex *const a_array[],
                    int lda,
                    cuDoubleComplex *const tau_array[],
                    int *info,
                    int batch_size)
{
    return cublas_geqrf_batched_impl(handle, m, n, a_array, lda, tau_array,
                                     info, batch_size, 3);
}

static cublasStatus_t
cublas_gels_batched_impl(cublasHandle_t candidate,
                         cublasOperation_t trans,
                         int m,
                         int n,
                         int nrhs,
                         const void *a_array,
                         int lda,
                         const void *c_array,
                         int ldc,
                         int *info,
                         int *dev_info_array,
                         int batch_size,
                         unsigned int type)
{
    cublasHandle_t handle = NULL;
    cublasStatus_t status;
    const size_t element_size = (type == 1 || type == 3 ? sizeof(double) :
                                 sizeof(float)) *
                                (type >= 2 ? 2u : 1u);
    const CUdeviceptr a_array_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr c_array_address = (CUdeviceptr)(uintptr_t)c_array;
    const CUdeviceptr dev_info_address =
        (CUdeviceptr)(uintptr_t)dev_info_array;
    size_t pointer_array_bytes = 0;
    size_t a_matrix_bytes = 0;
    size_t c_matrix_bytes = 0;
    size_t dev_info_bytes = 0;
    int max_grid_x = 0;
    CUdevice device = 0;
    nvk_cublas_gels_batched_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    *info = 0;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    if (trans != CUBLAS_OP_N)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (m < 0) {
        *info = -3;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) {
        *info = -4;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (nrhs < 0) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (lda < (m > 0 ? m : 1)) {
        *info = -7;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (ldc < (m > 0 ? m : 1)) {
        *info = -9;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size < 0) {
        *info = -12;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (m < n)
        return CUBLAS_STATUS_NOT_SUPPORTED;
    if (type >= 4) {
        *info = -1;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (batch_size == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (n == 0 && !dev_info_array)
        return CUBLAS_STATUS_SUCCESS;

    if (n > 0) {
        if (!a_array || ((uintptr_t)a_array & (uintptr_t)7) != 0 ||
            !size_multiply((size_t)batch_size, sizeof(CUdeviceptr),
                           &pointer_array_bytes) ||
            !device_range_contains(a_array_address, pointer_array_bytes)) {
            *info = -6;
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (!matrix_span(m, n, lda, element_size, &a_matrix_bytes) ||
            a_matrix_bytes == 0) {
            *info = -7;
            return CUBLAS_STATUS_INVALID_VALUE;
        }
        if (nrhs > 0) {
            if (!c_array || ((uintptr_t)c_array & (uintptr_t)7) != 0 ||
                !device_range_contains(c_array_address, pointer_array_bytes)) {
                *info = -8;
                return CUBLAS_STATUS_INVALID_VALUE;
            }
            if (!matrix_span(m, nrhs, ldc, element_size, &c_matrix_bytes) ||
                c_matrix_bytes == 0) {
                *info = -9;
                return CUBLAS_STATUS_INVALID_VALUE;
            }
        }
    }
    if (dev_info_array &&
        (((uintptr_t)dev_info_array & (uintptr_t)3) != 0 ||
         !size_multiply((size_t)batch_size, sizeof(int), &dev_info_bytes) ||
         !device_range_contains(dev_info_address, dev_info_bytes))) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || batch_size > max_grid_x) {
        *info = -12;
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    status = ensure_gels_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_array_address;
    parameters.c_array = (uint64_t)c_array_address;
    parameters.dev_info_array = (uint64_t)dev_info_address;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.nrhs = (uint32_t)nrhs;
    parameters.lda = (uint32_t)lda;
    parameters.ldc = (uint32_t)ldc;
    parameters.batch_size = (uint32_t)batch_size;
    kernel_parameters[0] = &parameters;

    driver_result = cuLaunchKernel(handle->gels_batched[type],
                                   (unsigned int)batch_size, 1, 1,
                                   NVK_CUBLAS_GELS_BATCHED_THREADS, 1, 1,
                                   0, (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasSgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs, float *const a_array[],
                   int lda, float *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 0);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs, double *const a_array[],
                   int lda, double *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 1);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs,
                   cuComplex *const a_array[], int lda,
                   cuComplex *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 2);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZgelsBatched(cublasHandle_t handle, cublasOperation_t trans,
                   int m, int n, int nrhs,
                   cuDoubleComplex *const a_array[], int lda,
                   cuDoubleComplex *const c_array[], int ldc, int *info,
                   int *dev_info_array, int batch_size)
{
    return cublas_gels_batched_impl(handle, trans, m, n, nrhs, a_array,
                                    lda, c_array, ldc, info, dev_info_array,
                                    batch_size, 3);
}

static cublasStatus_t
cublas_trsm_typed_impl(cublasHandle_t candidate,
                       cublasSideMode_t side,
                       cublasFillMode_t uplo,
                       cublasOperation_t trans,
                       cublasDiagType_t diag,
                       int m,
                       int n,
                       const void *alpha,
                       const void *a_source,
                       int lda,
                       const void *b_source,
                       int ldb,
                       int batch_count,
                       bool is_batched,
                       bool is_double,
                       bool is_complex)
{
    cublasHandle_t handle = NULL;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = (is_double ? sizeof(double) : sizeof(float)) *
                                (is_complex ? 2u : 1u);
    const CUdeviceptr alpha_address = (CUdeviceptr)(uintptr_t)alpha;
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_source;
    const CUdeviceptr b_address = (CUdeviceptr)(uintptr_t)b_source;
    double alpha_real = 0.0;
    double alpha_imag = 0.0;
    size_t pointer_array_bytes = 0;
    size_t a_matrix_bytes = 0;
    size_t b_matrix_bytes = 0;
    size_t vector_count;
    size_t grid_blocks;
    uint32_t order;
    uint32_t rhs_count;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    nvk_cublas_trsm_params parameters;
    void *kernel_parameters[1];
    CUresult driver_result;

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if ((side != CUBLAS_SIDE_LEFT && side != CUBLAS_SIDE_RIGHT) ||
        (uplo != CUBLAS_FILL_MODE_LOWER && uplo != CUBLAS_FILL_MODE_UPPER) ||
        (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) ||
        (diag != CUBLAS_DIAG_NON_UNIT && diag != CUBLAS_DIAG_UNIT) ||
        m < 0 || n < 0 || (is_batched && batch_count < 0) || !alpha)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (!is_batched)
        batch_count = 1;
    order = (uint32_t)(side == CUBLAS_SIDE_LEFT ? m : n);
    rhs_count = (uint32_t)(side == CUBLAS_SIDE_LEFT ? n : m);
    if (lda < (order ? (int)order : 1) || ldb < (m ? m : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (is_batched && batch_count == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (m == 0 || n == 0)
        return CUBLAS_STATUS_SUCCESS;

    if (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE) {
        if ((alpha_address & (element_size - 1u)) != 0 ||
            !device_range_contains(alpha_address, element_size))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else if (handle->pointer_mode == CUBLAS_POINTER_MODE_HOST) {
        if (is_complex && is_double) {
            cuDoubleComplex value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value.x;
            alpha_imag = value.y;
        } else if (is_complex) {
            cuComplex value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value.x;
            alpha_imag = value.y;
        } else if (is_double) {
            double value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value;
        } else {
            float value;
            memcpy(&value, alpha, sizeof(value));
            alpha_real = value;
        }
    } else {
        return CUBLAS_STATUS_INVALID_VALUE;
    }

    const bool use_a = order != 0 &&
        (handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ||
         alpha_real != 0.0 || alpha_imag != 0.0);
    if (!matrix_span(m, n, ldb, element_size, &b_matrix_bytes) ||
        b_matrix_bytes == 0)
        return CUBLAS_STATUS_INVALID_VALUE;

    if (is_batched) {
        if (!b_source || (b_address & 7u) != 0 ||
            !size_multiply((size_t)batch_count, sizeof(CUdeviceptr),
                           &pointer_array_bytes) ||
            !device_range_contains(b_address, pointer_array_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (use_a && (!a_source || (a_address & 7u) != 0 ||
                      !matrix_span((int)order, (int)order, lda, element_size,
                                   &a_matrix_bytes) ||
                      !device_range_contains(a_address, pointer_array_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    } else {
        if ((b_address & (element_size - 1u)) != 0 ||
            !device_range_contains(b_address, b_matrix_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (use_a && ((a_address & (element_size - 1u)) != 0 ||
                      !matrix_span((int)order, (int)order, lda, element_size,
                                   &a_matrix_bytes) ||
                      !device_range_contains(a_address, a_matrix_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    }

    if (!size_multiply((size_t)batch_count, (size_t)rhs_count, &vector_count) ||
        vector_count == 0)
        return CUBLAS_STATUS_INVALID_VALUE;
    grid_blocks = vector_count / 128u + (vector_count % 128u != 0);
    if (grid_blocks == 0 || grid_blocks > UINT_MAX)
        return CUBLAS_STATUS_INVALID_VALUE;

    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X,
                                         device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;

    status = ensure_trsm_typed_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;

    memset(&parameters, 0, sizeof(parameters));
    parameters.a_source = (uint64_t)a_address;
    parameters.b_source = (uint64_t)b_address;
    parameters.alpha_pointer = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE
        ? (uint64_t)alpha_address : 0;
    parameters.m = (uint32_t)m;
    parameters.n = (uint32_t)n;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.batch_count = (uint32_t)batch_count;
    parameters.side = (uint32_t)side;
    parameters.uplo = (uint32_t)uplo;
    parameters.trans = (uint32_t)trans;
    parameters.diag = (uint32_t)diag;
    parameters.is_batched = is_batched ? 1u : 0u;
    parameters.pointer_mode = handle->pointer_mode == CUBLAS_POINTER_MODE_DEVICE ? 1u : 0u;
    parameters.use_a = use_a ? 1u : 0u;
    parameters.alpha_real = alpha_real;
    parameters.alpha_imag = alpha_imag;
    kernel_parameters[0] = &parameters;

    if (is_double)
        function = is_complex ? handle->trsm_z64 : handle->trsm_d64;
    else
        function = is_complex ? handle->trsm_c32 : handle->trsm_s32;
    driver_result = cuLaunchKernel(function,
                                   (unsigned int)grid_blocks, 1, 1,
                                   128, 1, 1, 0,
                                   (CUstream)handle->stream,
                                   kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

#define NVK_CUBLAS_DEFINE_TRSM_DIRECT(NAME, TYPE, DOUBLE_FLAG, COMPLEX_FLAG) \
CUBLASAPI cublasStatus_t CUBLASWINAPI \
NAME(cublasHandle_t handle, cublasSideMode_t side, cublasFillMode_t uplo, \
     cublasOperation_t trans, cublasDiagType_t diag, int m, int n, \
     const TYPE *alpha, const TYPE *a, int lda, TYPE *b, int ldb) \
{ \
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n, \
                                  alpha, a, lda, b, ldb, 1, false, \
                                  DOUBLE_FLAG, COMPLEX_FLAG); \
}

NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasStrsm_v2, float, false, false)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasDtrsm_v2, double, true, false)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasCtrsm_v2, cuComplex, false, true)
NVK_CUBLAS_DEFINE_TRSM_DIRECT(cublasZtrsm_v2, cuDoubleComplex, true, true)

#undef NVK_CUBLAS_DEFINE_TRSM_DIRECT

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasDtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const double *alpha,
                   const double *const a_array[], int lda,
                   double *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, true, false);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasCtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const cuComplex *alpha,
                   const cuComplex *const a_array[], int lda,
                   cuComplex *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, false, true);
}

CUBLASAPI cublasStatus_t CUBLASWINAPI
cublasZtrsmBatched(cublasHandle_t handle,
                   cublasSideMode_t side, cublasFillMode_t uplo,
                   cublasOperation_t trans, cublasDiagType_t diag,
                   int m, int n, const cuDoubleComplex *alpha,
                   const cuDoubleComplex *const a_array[], int lda,
                   cuDoubleComplex *const b_array[], int ldb, int batch_count)
{
    return cublas_trsm_typed_impl(handle, side, uplo, trans, diag, m, n,
                                  alpha, a_array, lda, b_array, ldb,
                                  batch_count, true, true, true);
}

static cublasStatus_t
cublas_getrf_batched_common(cublasHandle_t candidate, int n, const void *a_array,
                            int lda, int *pivot_array, int *info_array,
                            int batch_size, bool double_precision,
                            bool complex_data)
{
    cublasHandle_t handle;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    cublasStatus_t status = validate_handle(candidate, &handle, &handle_scope);
    const size_t element_size = complex_data
        ? (double_precision ? sizeof(cuDoubleComplex) : sizeof(cuComplex))
        : (double_precision ? sizeof(double) : sizeof(float));
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr pivot_address = (CUdeviceptr)(uintptr_t)pivot_array;
    const CUdeviceptr info_address = (CUdeviceptr)(uintptr_t)info_array;
    size_t pointer_bytes, pivot_bytes, info_bytes, matrix_bytes;
    size_t grid_blocks;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    CUresult driver_result;
    nvk_cublas_lu_batched_params parameters;
    void *kernel_parameters[1];

    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (n < 0 || batch_size < 0 || lda < (n > 0 ? n : 1))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (batch_size == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!info_array || ((uintptr_t)info_array & 3u) != 0 ||
        !size_multiply((size_t)batch_size, sizeof(int32_t), &info_bytes) ||
        !device_range_contains(info_address, info_bytes))
        return CUBLAS_STATUS_INVALID_VALUE;
    if (n > 0) {
        if (!a_array || ((uintptr_t)a_array & 7u) != 0 ||
            !size_multiply((size_t)batch_size, sizeof(CUdeviceptr), &pointer_bytes) ||
            !device_range_contains(a_address, pointer_bytes) ||
            !matrix_span(n, n, lda, element_size, &matrix_bytes))
            return CUBLAS_STATUS_INVALID_VALUE;
        if (pivot_array &&
            (!size_multiply((size_t)n, (size_t)batch_size, &pivot_bytes) ||
             !size_multiply(pivot_bytes, sizeof(int32_t), &pivot_bytes) ||
             ((uintptr_t)pivot_array & 3u) != 0 ||
             !device_range_contains(pivot_address, pivot_bytes)))
            return CUBLAS_STATUS_INVALID_VALUE;
    }
    grid_blocks = (size_t)batch_size;
    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x)
        return CUBLAS_STATUS_INVALID_VALUE;
    status = ensure_lu_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    function = complex_data
        ? (double_precision ? handle->zgetrf_batched : handle->cgetrf_batched)
        : (double_precision ? handle->dgetrf_batched : handle->sgetrf_batched);
    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_address;
    parameters.pivots = (uint64_t)pivot_address;
    parameters.info_array = (uint64_t)info_address;
    parameters.n = (uint32_t)n;
    parameters.batch_size = (uint32_t)batch_size;
    parameters.lda = (uint32_t)lda;
    kernel_parameters[0] = &parameters;
    driver_result = cuLaunchKernel(function, (unsigned int)grid_blocks, 1, 1,
                                   NVK_CUBLAS_LU_THREADS, 1, 1, 0,
                                   (CUstream)handle->stream, kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

static cublasStatus_t
cublas_getrs_batched_common(cublasHandle_t candidate, cublasOperation_t trans,
                            int n, int nrhs, const void *a_array, int lda,
                            const int *pivot_array, const void *b_array, int ldb,
                            int *info, int batch_size, bool double_precision,
                            bool complex_data)
{
    cublasHandle_t handle;
    cublasStatus_t status;
    const size_t element_size = complex_data
        ? (double_precision ? sizeof(cuDoubleComplex) : sizeof(cuComplex))
        : (double_precision ? sizeof(double) : sizeof(float));
    const CUdeviceptr a_address = (CUdeviceptr)(uintptr_t)a_array;
    const CUdeviceptr b_address = (CUdeviceptr)(uintptr_t)b_array;
    const CUdeviceptr pivot_address = (CUdeviceptr)(uintptr_t)pivot_array;
    size_t pointer_bytes, pivot_bytes, a_matrix_bytes, b_matrix_bytes, work_items;
    size_t grid_blocks;
    int max_grid_x = 0;
    CUdevice device = 0;
    CUfunction function;
    CUresult driver_result;
    nvk_cublas_lu_batched_params parameters;
    void *kernel_parameters[1];

    if (info)
        *info = 0;
    if (!info)
        return CUBLAS_STATUS_INVALID_VALUE;
    cublas_handle_scope handle_scope __attribute__((cleanup(release_handle_scope), unused)) = {0};
    status = validate_handle(candidate, &handle, &handle_scope);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    if (trans != CUBLAS_OP_N && trans != CUBLAS_OP_T && trans != CUBLAS_OP_C) {
        *info = -2;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (n < 0) { *info = -3; return CUBLAS_STATUS_INVALID_VALUE; }
    if (nrhs < 0) { *info = -4; return CUBLAS_STATUS_INVALID_VALUE; }
    if (batch_size < 0) { *info = -11; return CUBLAS_STATUS_INVALID_VALUE; }
    if (lda < (n > 0 ? n : 1)) { *info = -6; return CUBLAS_STATUS_INVALID_VALUE; }
    if (ldb < (n > 0 ? n : 1)) { *info = -9; return CUBLAS_STATUS_INVALID_VALUE; }
    if (batch_size == 0 || n == 0 || nrhs == 0)
        return CUBLAS_STATUS_SUCCESS;
    if (!a_array || ((uintptr_t)a_array & 7u) != 0) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!b_array || ((uintptr_t)b_array & 7u) != 0) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!size_multiply((size_t)batch_size, sizeof(CUdeviceptr), &pointer_bytes) ||
        !device_range_contains(a_address, pointer_bytes)) {
        *info = -5;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!device_range_contains(b_address, pointer_bytes)) {
        *info = -8;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!matrix_span(n, n, lda, element_size, &a_matrix_bytes)) {
        *info = -6;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!matrix_span(n, nrhs, ldb, element_size, &b_matrix_bytes)) {
        *info = -9;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (pivot_array &&
        (!size_multiply((size_t)n, (size_t)batch_size, &pivot_bytes) ||
         !size_multiply(pivot_bytes, sizeof(int32_t), &pivot_bytes) ||
         ((uintptr_t)pivot_array & 3u) != 0 ||
         !device_range_contains(pivot_address, pivot_bytes))) {
        *info = -7;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    if (!size_multiply((size_t)batch_size, (size_t)nrhs, &work_items) ||
        work_items == 0) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    grid_blocks = work_items / NVK_CUBLAS_LU_THREADS +
                  (work_items % NVK_CUBLAS_LU_THREADS != 0);
    if (grid_blocks > UINT_MAX) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    driver_result = cuCtxGetDevice(&device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    driver_result = cuDeviceGetAttribute(&max_grid_x,
                                         CU_DEVICE_ATTRIBUTE_MAX_GRID_DIM_X, device);
    if (driver_result != CUDA_SUCCESS)
        return map_driver_error(driver_result);
    if (max_grid_x <= 0 || grid_blocks > (size_t)max_grid_x) {
        *info = -11;
        return CUBLAS_STATUS_INVALID_VALUE;
    }
    status = ensure_lu_batched_kernels(handle);
    if (status != CUBLAS_STATUS_SUCCESS)
        return status;
    function = complex_data
        ? (double_precision ? handle->zgetrs_batched : handle->cgetrs_batched)
        : (double_precision ? handle->dgetrs_batched : handle->sgetrs_batched);
    memset(&parameters, 0, sizeof(parameters));
    parameters.a_array = (uint64_t)a_address;
    parameters.b_array = (uint64_t)b_address;
    parameters.pivots = (uint64_t)pivot_address;
    parameters.n = (uint32_t)n;
    parameters.nrhs = (uint32_t)nrhs;
    parameters.batch_size = (uint32_t)batch_size;
    parameters.lda = (uint32_t)lda;
    parameters.ldb = (uint32_t)ldb;
    parameters.trans = (uint32_t)trans;
    kernel_parameters[0] = &parameters;
    driver_result = cuLaunchKernel(function, (unsigned int)grid_blocks, 1, 1,
                                   NVK_CUBLAS_LU_THREADS, 1, 1, 0,
                                   (CUstream)handle->stream, kernel_parameters, NULL);
    return map_driver_error(driver_result);
}

cublasStatus_t
cublasSgetrfBatched(cublasHandle_t handle, int n, float *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, false, false);
}

cublasStatus_t
cublasDgetrfBatched(cublasHandle_t handle, int n, double *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, true, false);
}

cublasStatus_t
cublasSgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const float *const a_array[], int lda,
                    const int *pivot_array, float *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, false, false);
}

cublasStatus_t
cublasDgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const double *const a_array[], int lda,
                    const int *pivot_array, double *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, true, false);
}


cublasStatus_t
cublasCgetrfBatched(cublasHandle_t handle, int n, cuComplex *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, false, true);
}

cublasStatus_t
cublasZgetrfBatched(cublasHandle_t handle, int n, cuDoubleComplex *const a_array[],
                    int lda, int *pivot_array, int *info_array, int batch_size)
{
    return cublas_getrf_batched_common(handle, n, a_array, lda, pivot_array,
                                       info_array, batch_size, true, true);
}

cublasStatus_t
cublasCgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuComplex *const a_array[], int lda,
                    const int *pivot_array, cuComplex *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, false, true);
}

cublasStatus_t
cublasZgetrsBatched(cublasHandle_t handle, cublasOperation_t trans, int n,
                    int nrhs, const cuDoubleComplex *const a_array[], int lda,
                    const int *pivot_array, cuDoubleComplex *const b_array[], int ldb,
                    int *info, int batch_size)
{
    return cublas_getrs_batched_common(handle, trans, n, nrhs, a_array, lda,
                                       pivot_array, b_array, ldb, info,
                                       batch_size, true, true);
}

const char *
cublasGetStatusName(cublasStatus_t status)
{
    return status_name(status);
}

const char *
cublasGetStatusString(cublasStatus_t status)
{
    switch (status) {
    case CUBLAS_STATUS_SUCCESS: return "the operation completed successfully";
    case CUBLAS_STATUS_NOT_INITIALIZED: return "cuBLAS handle or CUDA context is not initialized";
    case CUBLAS_STATUS_ALLOC_FAILED: return "host allocation failed";
    case CUBLAS_STATUS_INVALID_VALUE: return "an argument or device address is invalid";
    case CUBLAS_STATUS_ARCH_MISMATCH: return "the operation is unsupported by this architecture";
    case CUBLAS_STATUS_MAPPING_ERROR: return "the device allocation could not be mapped";
    case CUBLAS_STATUS_EXECUTION_FAILED: return "the GPU operation failed";
    case CUBLAS_STATUS_INTERNAL_ERROR: return "an internal error occurred";
    case CUBLAS_STATUS_NOT_SUPPORTED: return "the requested cuBLAS feature is unsupported";
    case CUBLAS_STATUS_LICENSE_ERROR: return "the requested feature requires a license";
    default: return "unknown cuBLAS status";
    }
}
