#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { \
    if (!(expr)) { \
        fprintf(stderr, "line %d: %s\n", __LINE__, #expr); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CHECK_STATUS(expr, expected) do { \
    const int status = (expr); \
    if (status != (expected)) { \
        fprintf(stderr, "line %d: %s returned %d, expected %d\n", \
                __LINE__, #expr, status, (int)(expected)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CUDA(expr) CHECK_STATUS(expr, cudaSuccess)
#define BLAS(expr) CHECK_STATUS(expr, CUBLAS_STATUS_SUCCESS)

enum { GROUPS = 6, BATCHES = 7, STRIDE = 192 };

static const cublasOperation_t trans_a[] = {
    CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_N, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C
};
static const cublasOperation_t trans_b[] = {
    CUBLAS_OP_T, CUBLAS_OP_N, CUBLAS_OP_C, CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_N
};
static const int m[] = {13, 3, 4, 0, 2, 5};
static const int n[] = {11, 5, 6, 2, 4, 3};
static const int k[] = {5, 2, 3, 3, 0, 2};
static const int lda[] = {16, 4, 5, 1, 2, 4};
static const int ldb[] = {12, 4, 7, 4, 5, 4};
static const int ldc[] = {16, 5, 6, 2, 5, 7};
static const int group_size[] = {2, 0, 1, 1, 1, 2};
static const double alpha_ref[] = {1.25, 2.0, 0.0, 1.0, NAN, -0.5};
static const double beta_ref[] = {0.0, 0.0, 0.5, 1.0, -2.0, 0.75};

static size_t
element_size(cudaDataType_t type)
{
    if (type == CUDA_R_64F)
        return sizeof(double);
    if (type == CUDA_R_32F)
        return sizeof(float);
    return sizeof(uint16_t);
}

static void
store_value(void *buffer, cudaDataType_t type, size_t index, double value)
{
    switch (type) {
    case CUDA_R_64F:
        ((double *)buffer)[index] = value;
        break;
    case CUDA_R_32F:
        ((float *)buffer)[index] = (float)value;
        break;
    case CUDA_R_16F:
        ((_Float16 *)buffer)[index] = (_Float16)value;
        break;
    case CUDA_R_16BF: {
        const float narrowed = (float)value;
        uint32_t bits;
        memcpy(&bits, &narrowed, sizeof(bits));
        if (!isnan(narrowed))
            bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
        ((uint16_t *)buffer)[index] = (uint16_t)(bits >> 16);
        break;
    }
    default:
        abort();
    }
}

static double
load_value(const void *buffer, cudaDataType_t type, size_t index)
{
    switch (type) {
    case CUDA_R_64F:
        return ((const double *)buffer)[index];
    case CUDA_R_32F:
        return ((const float *)buffer)[index];
    case CUDA_R_16F:
        return ((const _Float16 *)buffer)[index];
    case CUDA_R_16BF: {
        const uint32_t bits = (uint32_t)((const uint16_t *)buffer)[index] << 16;
        float value;
        memcpy(&value, &bits, sizeof(value));
        return value;
    }
    default:
        abort();
    }
}

static void *
upload(const void *buffer, size_t bytes)
{
    void *device;
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMemcpy(device, buffer, bytes, cudaMemcpyHostToDevice));
    return device;
}

static void
check_matrices(const void *host_a, const void *host_b, const void *initial_c,
               const void *device_c, cudaDataType_t type, int first_a)
{
    const size_t bytes = BATCHES * STRIDE * element_size(type);
    void *actual = malloc(bytes);
    void *expected = malloc(bytes);
    CHECK(actual && expected);
    memcpy(expected, initial_c, bytes);
    CUDA(cudaMemcpy(actual, device_c, bytes, cudaMemcpyDeviceToHost));

    for (int group = 0, batch = 0; group < GROUPS; ++group) {
        for (int j = 0; j < group_size[group]; ++j, ++batch) {
            const int a_base = (batch == 0 ? first_a : batch) * STRIDE;
            const int base = batch * STRIDE;
            for (int column = 0; column < n[group]; ++column) {
                for (int row = 0; row < m[group]; ++row) {
                    double result = 0.0;
                    if (alpha_ref[group] != 0.0 && k[group] != 0) {
                        for (int inner = 0; inner < k[group]; ++inner) {
                            const int ai = trans_a[group] == CUBLAS_OP_N
                                ? row + inner * lda[group] : inner + row * lda[group];
                            const int bi = trans_b[group] == CUBLAS_OP_N
                                ? inner + column * ldb[group] : column + inner * ldb[group];
                            result += load_value(host_a, type, a_base + ai) *
                                      load_value(host_b, type, base + bi);
                        }
                        result *= alpha_ref[group];
                    }
                    const size_t ci = base + row + column * ldc[group];
                    if (beta_ref[group] != 0.0)
                        result += beta_ref[group] * load_value(initial_c, type, ci);
                    store_value(expected, type, ci, result);
                }
            }
        }
    }
    for (size_t i = 0; i < BATCHES * STRIDE; ++i) {
        const double want = load_value(expected, type, i);
        const double got = load_value(actual, type, i);
        if (got != want) {
            fprintf(stderr, "type %d, A[0]=%d, C[%zu]: %.17g != %.17g\n",
                    type, first_a, i, got, want);
            exit(EXIT_FAILURE);
        }
    }

    free(expected);
    free(actual);
}

static void
check_rejection(cublasHandle_t handle, cudaStream_t stream, const float *alpha,
                const float *beta, const void *a_array, const void *b_array,
                void *c_array, void *const host_c_array[],
                const void *device_c, const void *initial_c, size_t bytes)
{
    int bad_ldc[GROUPS];
    memcpy(bad_ldc, ldc, sizeof(bad_ldc));
    bad_ldc[GROUPS - 1] = 1;
    void *short_c = upload(host_c_array, (BATCHES - 1) * sizeof(void *));
    CHECK_STATUS(cublasSgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
                 alpha, a_array, lda, b_array, ldb, beta, c_array, bad_ldc,
                 GROUPS, group_size), CUBLAS_STATUS_INVALID_VALUE);
    CHECK_STATUS(cublasSgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
                 alpha, a_array, lda, b_array, ldb, beta, short_c, ldc,
                 GROUPS, group_size), CUBLAS_STATUS_INVALID_VALUE);
    CHECK_STATUS(cublasSgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
                 alpha, a_array, lda, b_array, ldb, beta, (float *const *)host_c_array,
                 ldc, GROUPS, group_size), CUBLAS_STATUS_INVALID_VALUE);
    CHECK_STATUS(cublasGemmGroupedBatchedEx(handle, trans_a, trans_b, m, n, k,
                 alpha, a_array, CUDA_R_32F, lda, b_array, CUDA_R_32F, ldb,
                 beta, c_array, CUDA_R_16F, ldc, GROUPS, group_size,
                 CUBLAS_COMPUTE_32F), CUBLAS_STATUS_NOT_SUPPORTED);
    BLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_DEVICE));
    CHECK_STATUS(cublasSgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
                 alpha, a_array, lda, b_array, ldb, beta, c_array, ldc,
                 GROUPS, group_size), CUBLAS_STATUS_NOT_SUPPORTED);
    BLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    CUDA(cudaStreamSynchronize(stream));
    void *output = malloc(bytes);
    CHECK(output);
    CUDA(cudaMemcpy(output, device_c, bytes, cudaMemcpyDeviceToHost));
    CHECK(memcmp(initial_c, output, bytes) == 0);
    free(output);
    CUDA(cudaFree(short_c));
}

static void
run_groups(cublasHandle_t handle, cudaStream_t stream, cudaDataType_t type,
           cublasComputeType_t compute, bool typed, bool graph_test)
{
    const size_t slot_bytes = STRIDE * element_size(type);
    const size_t c_bytes = BATCHES * slot_bytes;
    void *host_a = malloc(c_bytes + slot_bytes);
    void *host_b = malloc(c_bytes);
    void *host_c = malloc(c_bytes);
    CHECK(host_a && host_b && host_c);

    for (int batch = 0; batch <= BATCHES; ++batch) {
        for (int i = 0; i < STRIDE; ++i) {
            const size_t index = batch * STRIDE + i;
            const double extra = type == CUDA_R_64F ? 0x1p-40 : 0;
            store_value(host_a, type, index, ((i * 3 + batch * 5) % 13 - 6) * 0.25 + extra);
            if (batch == BATCHES)
                continue;
            store_value(host_b, type, index, ((i * 7 + batch * 2) % 11 - 5) * 0.125);
            const bool poison = batch < 2 && i / ldc[0] < n[0] && i % ldc[0] < m[0];
            store_value(host_c, type, index, poison ? NAN : (i % 13 - 6) * 0.375);
        }
    }

    char *device_a = upload(host_a, c_bytes + slot_bytes);
    char *device_b = upload(host_b, c_bytes);
    char *device_c = upload(host_c, c_bytes);
    const void *host_a_array[BATCHES], *host_b_array[BATCHES];
    void *host_c_array[BATCHES];
    for (int batch = 0; batch < BATCHES; ++batch) {
        const bool uses_input = batch < 2 || batch > 4;
        host_a_array[batch] = uses_input ? device_a + batch * slot_bytes : NULL;
        host_b_array[batch] = uses_input ? device_b + batch * slot_bytes : NULL;
        host_c_array[batch] = batch == 3 ? NULL : device_c + batch * slot_bytes;
    }
    void *a_array = upload(host_a_array, sizeof(host_a_array));
    void *b_array = upload(host_b_array, sizeof(host_b_array));
    void *c_array = upload(host_c_array, sizeof(host_c_array));

    float alpha_f[GROUPS], beta_f[GROUPS];
    for (int i = 0; i < GROUPS; ++i) {
        alpha_f[i] = (float)alpha_ref[i];
        beta_f[i] = (float)beta_ref[i];
    }

    if (graph_test) {
        check_rejection(handle, stream, alpha_f, beta_f, a_array, b_array, c_array,
                        host_c_array, device_c, host_c, c_bytes);
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    }
    if (typed && type == CUDA_R_32F) {
        BLAS(cublasSgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
             alpha_f, a_array, lda, b_array, ldb, beta_f, c_array, ldc,
             GROUPS, group_size));
    } else if (typed && type == CUDA_R_64F) {
        BLAS(cublasDgemmGroupedBatched(handle, trans_a, trans_b, m, n, k,
             alpha_ref, a_array, lda, b_array, ldb, beta_ref, c_array, ldc,
             GROUPS, group_size));
    } else {
        const void *alpha = type == CUDA_R_64F ? (const void *)alpha_ref : alpha_f;
        const void *beta = type == CUDA_R_64F ? (const void *)beta_ref : beta_f;
        BLAS(cublasGemmGroupedBatchedEx(handle, trans_a, trans_b, m, n, k,
             alpha, a_array, type, lda, b_array, type, ldb,
             beta, c_array, type, ldc, GROUPS, group_size, compute));
    }

    if (graph_test) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaStream_t producer;
        cudaEvent_t ready;
        void **changed;
        size_t node_count = 0;
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphGetNodes(graph, NULL, &node_count));
        CHECK(node_count == 4);
        CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));
        CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA(cudaMallocHost((void **)&changed, sizeof(*changed)));
        alpha_f[0] = 100.0f;

        for (int replay = 0; replay < 2; ++replay) {
            const int first_a = replay == 0 ? BATCHES : 0;
            *changed = device_a + first_a * slot_bytes;
            CUDA(cudaMemcpyAsync(a_array, changed, sizeof(*changed),
                                 cudaMemcpyHostToDevice, producer));
            CUDA(cudaEventRecord(ready, producer));
            CUDA(cudaStreamWaitEvent(stream, ready, 0));
            CUDA(cudaMemcpyAsync(device_c, host_c, c_bytes, cudaMemcpyHostToDevice, stream));
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            check_matrices(host_a, host_b, host_c, device_c, type, first_a);
        }
        CUDA(cudaFreeHost(changed));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(producer));
        CUDA(cudaGraphExecDestroy(exec));
        CUDA(cudaGraphDestroy(graph));
    } else {
        CUDA(cudaStreamSynchronize(stream));
        check_matrices(host_a, host_b, host_c, device_c, type, 0);
    }

    CUDA(cudaFree(c_array));
    CUDA(cudaFree(b_array));
    CUDA(cudaFree(a_array));
    CUDA(cudaFree(device_c));
    CUDA(cudaFree(device_b));
    CUDA(cudaFree(device_a));
    free(host_c);
    free(host_b);
    free(host_a);
    printf("grouped type=%d compute=%d typed=%d graph=%d: PASS\n",
           type, compute, typed, graph_test);
}

static void
run_wide(cublasHandle_t handle, cudaStream_t stream, bool use_double)
{
    const int64_t wide = INT64_C(1) << 32;
    const int64_t dims[] = {1, 1}, inner[] = {1, wide}, ld[] = {wide, wide};
    const cublasOperation_t ops[] = {CUBLAS_OP_N, CUBLAS_OP_N};
    const double a_d = 1.0 + 0x1p-40, b_d = 2.0, c_d[] = {NAN, -4.0};
    const float a_f = 1.0f, b_f = 2.0f, c_f[] = {NAN, -4.0f};
    const double alpha_d[] = {3.0, 0.0}, beta_d[] = {0.0, -0.5};
    const float alpha_f[] = {3.0f, 0.0f}, beta_f[] = {0.0f, -0.5f};
    const cudaDataType_t type = use_double ? CUDA_R_64F : CUDA_R_32F;
    const size_t bytes = element_size(type);
    const void *initial_c = use_double ? (const void *)c_d : c_f;
    void *a = upload(use_double ? (const void *)&a_d : &a_f, bytes);
    void *b = upload(use_double ? (const void *)&b_d : &b_f, bytes);
    char *c = upload(initial_c, 2 * bytes);
    const void *host_a_array[] = {a}, *host_b_array[] = {b};
    void *host_c_array[] = {c, c + bytes};
    void *a_array = upload(host_a_array, sizeof(host_a_array));
    void *b_array = upload(host_b_array, sizeof(host_b_array));
    void *c_array = upload(host_c_array, sizeof(host_c_array));
    void *actual = malloc(2 * bytes);
    CHECK(actual);

    if (use_double) {
        BLAS(cublasDgemmGroupedBatched_64(handle, ops, ops, dims, dims, inner,
             alpha_d, a_array, ld, b_array, ld, beta_d, c_array, ld, 2, dims));
    } else {
        BLAS(cublasSgemmGroupedBatched_64(handle, ops, ops, dims, dims, inner,
             alpha_f, a_array, ld, b_array, ld, beta_f, c_array, ld, 2, dims));
    }
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(actual, c, 2 * bytes, cudaMemcpyDeviceToHost));
    CHECK(load_value(actual, type, 0) == (use_double ? 6.0 * a_d : 6.0));
    CHECK(load_value(actual, type, 1) == 2.0);

    CUDA(cudaMemcpy(c, initial_c, 2 * bytes, cudaMemcpyHostToDevice));
    const void *alpha = use_double ? (const void *)alpha_d : alpha_f;
    const void *beta = use_double ? (const void *)beta_d : beta_f;
    const cublasComputeType_t compute = use_double
        ? CUBLAS_COMPUTE_64F_PEDANTIC : CUBLAS_COMPUTE_32F_PEDANTIC;
    const int64_t invalid_size[] = {1, INT64_MAX};
    CHECK_STATUS(cublasGemmGroupedBatchedEx_64(handle, ops, ops, dims, dims, inner,
                 alpha, a_array, type, ld, b_array, type, ld, beta, c_array, type,
                 ld, 2, invalid_size, compute), CUBLAS_STATUS_INVALID_VALUE);
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(actual, c, 2 * bytes, cudaMemcpyDeviceToHost));
    CHECK(memcmp(actual, initial_c, 2 * bytes) == 0);

    BLAS(cublasGemmGroupedBatchedEx_64(handle, ops, ops, dims, dims, inner,
         alpha, a_array, type, ld, b_array, type, ld, beta, c_array, type,
         ld, 2, dims, compute));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(actual, c, 2 * bytes, cudaMemcpyDeviceToHost));
    CHECK(load_value(actual, type, 0) == (use_double ? 6.0 * a_d : 6.0));
    CHECK(load_value(actual, type, 1) == 2.0);

    free(actual);
    CUDA(cudaFree(c_array));
    CUDA(cudaFree(b_array));
    CUDA(cudaFree(a_array));
    CUDA(cudaFree(c));
    CUDA(cudaFree(b));
    CUDA(cudaFree(a));
    printf("grouped _64 type=%d leading dimensions and inactive K=2^32: PASS\n", type);
}

int
main(void)
{
    cublasHandle_t handle;
    cudaStream_t stream;
    int device;
    int major, minor;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    printf("grouped GEMM device %d, compute capability %d.%d\n", device, major, minor);
    BLAS(cublasCreate(&handle));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS(cublasSetStream(handle, stream));

    run_groups(handle, stream, CUDA_R_32F, CUBLAS_COMPUTE_32F, true, true);
    run_groups(handle, stream, CUDA_R_32F, CUBLAS_COMPUTE_32F_PEDANTIC, false, false);
    run_groups(handle, stream, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_TF32, false, false);
    run_groups(handle, stream, CUDA_R_64F, CUBLAS_COMPUTE_64F, true, false);
    run_groups(handle, stream, CUDA_R_64F, CUBLAS_COMPUTE_64F_PEDANTIC, false, false);
    run_groups(handle, stream, CUDA_R_16F, CUBLAS_COMPUTE_32F, false, false);
    run_groups(handle, stream, CUDA_R_16BF, CUBLAS_COMPUTE_32F, false, false);
    run_wide(handle, stream, false);
    run_wide(handle, stream, true);

    BLAS(cublasDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
    puts("PASS cuBLAS grouped GEMM");
    return EXIT_SUCCESS;
}
