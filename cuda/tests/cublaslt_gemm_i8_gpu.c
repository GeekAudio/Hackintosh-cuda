#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RT(call) do { \
    cudaError_t cuda_status = (call); \
    if (cuda_status != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(cuda_status)); \
        exit(1); \
    } \
} while (0)
#define BLAS_EXPECT(call, expected) do { \
    cublasStatus_t blas_status = (call); \
    if (blas_status != (expected)) { \
        fprintf(stderr, "%s: status %d, expected %d\n", #call, blas_status, (expected)); \
        exit(1); \
    } \
} while (0)
#define BLAS(call) BLAS_EXPECT(call, CUBLAS_STATUS_SUCCESS)

enum { M = 4, N = 5, K = 7, LD_INPUT = 8, LD_C = 8, LD_D = 12,
       BATCHES = 2, INPUT_STRIDE = 64, OUTPUT_STRIDE = 80, ALPHA_STRIDE = 6 };
static const int32_t guard = INT32_C(0x31405813);

struct fixture {
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t adesc, bdesc, cdesc, ddesc;
    cudaStream_t stream;
    int8_t a[INPUT_STRIDE];
    int8_t b[BATCHES * INPUT_STRIDE];
    int32_t c[BATCHES * INPUT_STRIDE];
    int8_t *da, *db;
    int32_t *dc, *dd, *scales;
    bool row_major;
};

static int
matrix_slot(bool row_major, int row, int column, int ld)
{
    return row_major ? row * ld + column : row + column * ld;
}

static cublasLtMatrixLayout_t
layout(cudaDataType type, uint64_t rows, uint64_t columns, int64_t ld,
       cublasLtOrder_t order, int32_t batches, int64_t stride)
{
    cublasLtMatrixLayout_t result;
    const int32_t raw_order = (int32_t)order;
    BLAS(cublasLtMatrixLayoutCreate(&result, type, rows, columns, ld));
    BLAS(cublasLtMatrixLayoutSetAttribute(result, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                          &raw_order, sizeof(raw_order)));
    BLAS(cublasLtMatrixLayoutSetAttribute(result, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &batches, sizeof(batches)));
    BLAS(cublasLtMatrixLayoutSetAttribute(result, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                          &stride, sizeof(stride)));
    return result;
}

static cublasLtMatmulAlgo_t
heuristic(const struct fixture *f, cublasLtMatrixLayout_t cdesc)
{
    cublasLtMatmulPreference_t preference;
    cublasLtMatmulHeuristicResult_t result;
    int count = 0;
    BLAS(cublasLtMatmulPreferenceCreate(&preference));
    BLAS(cublasLtMatmulAlgoGetHeuristic(f->handle, f->operation, f->adesc, f->bdesc,
                                       cdesc, f->ddesc, preference, 1, &result, &count));
    if (count != 1 || result.workspaceSize != 0 || result.state != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "integer cuBLASLt returned no usable zero-workspace algorithm\n");
        exit(1);
    }
    BLAS(cublasLtMatmulPreferenceDestroy(preference));
    return result.algo;
}

static void
reset_output(const struct fixture *f)
{
    int32_t values[BATCHES * OUTPUT_STRIDE];
    for (size_t i = 0; i < sizeof(values) / sizeof(values[0]); ++i)
        values[i] = guard;
    RT(cudaMemcpy(f->dd, values, sizeof(values), cudaMemcpyHostToDevice));
}

static void
verify(const struct fixture *f, const int32_t *alpha, int64_t alpha_stride,
       bool vector, int32_t beta, bool in_place, int ldc, const char *label)
{
    uint32_t expected[BATCHES * OUTPUT_STRIDE], actual[BATCHES * OUTPUT_STRIDE];
    for (size_t i = 0; i < sizeof(expected) / sizeof(expected[0]); ++i)
        expected[i] = (uint32_t)guard;
    for (int batch = 0; batch < BATCHES; ++batch) {
        for (int col = 0; col < N; ++col) {
            for (int row = 0; row < M; ++row) {
                int32_t dot = 0;
                for (int inner = 0; inner < K; ++inner) {
                    const int ai = matrix_slot(f->row_major, inner, row, LD_INPUT);
                    const int bi = batch * INPUT_STRIDE +
                                  matrix_slot(!f->row_major, inner, col, LD_INPUT);
                    dot += (int32_t)f->a[ai] * f->b[bi];
                }
                const int ci = batch * INPUT_STRIDE + matrix_slot(f->row_major, row, col, ldc);
                const int di = batch * OUTPUT_STRIDE + matrix_slot(f->row_major, row, col, LD_D);
                const int32_t scale = vector ? alpha[batch * alpha_stride + row] : alpha[0];
                const int32_t old_c = in_place ? guard : f->c[ci];
                expected[di] = (uint32_t)((int64_t)scale * dot + (int64_t)beta * old_c);
            }
        }
    }
    RT(cudaStreamSynchronize(f->stream));
    RT(cudaMemcpy(actual, f->dd, sizeof(actual), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < sizeof(actual) / sizeof(actual[0]); ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s slot %zu: %08" PRIx32 " expected %08" PRIx32 "\n",
                    label, i, actual[i], expected[i]);
            exit(1);
        }
    }
}

static cublasStatus_t
matmul(const struct fixture *f, const int32_t *alpha, const int32_t *beta,
       const int32_t *c, cublasLtMatrixLayout_t cdesc,
       const cublasLtMatmulAlgo_t *algo)
{
    return cublasLtMatmul(f->handle, f->operation, alpha, f->da, f->adesc,
                          f->db, f->bdesc, beta, c, cdesc, f->dd, f->ddesc,
                          algo, NULL, 0, f->stream);
}

static void
test_device_scales(const struct fixture *original, bool vector)
{
    struct fixture cold = *original;
    BLAS(cublasLtCreate(&cold.handle));
    const struct fixture *f = &cold;
    const cublasLtPointerMode_t mode = vector
        ? CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_HOST : CUBLASLT_POINTER_MODE_DEVICE;
    const int64_t alpha_stride = vector ? ALPHA_STRIDE : 0;
    const int32_t host_beta = -3;
    RT(cudaStreamSynchronize(f->stream));
    BLAS(cublasLtMatmulDescSetAttribute(f->operation, CUBLASLT_MATMUL_DESC_POINTER_MODE,
                                        &mode, sizeof(mode)));
    BLAS(cublasLtMatmulDescSetAttribute(f->operation, CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE,
                                        &alpha_stride, sizeof(alpha_stride)));
    int64_t returned_stride = -1;
    size_t written = 0;
    BLAS(cublasLtMatmulDescGetAttribute(f->operation, CUBLASLT_MATMUL_DESC_ALPHA_VECTOR_BATCH_STRIDE,
                                        &returned_stride, sizeof(returned_stride), &written));
    if (returned_stride != alpha_stride || written != sizeof(returned_stride))
        exit(1);
    const cublasLtMatmulAlgo_t algo = heuristic(f, f->cdesc);

    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaStream_t upload;
    cudaEvent_t ready;
    int32_t *scales;
    RT(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    RT(cudaMallocHost((void **)&scales, ALPHA_STRIDE * BATCHES * sizeof(*scales)));
    RT(cudaStreamBeginCapture(f->stream, cudaStreamCaptureModeThreadLocal));
    BLAS(matmul(f, f->scales, vector ? &host_beta : f->scales + 1,
                f->dc, f->cdesc, &algo));
    RT(cudaStreamEndCapture(f->stream, &graph));
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));

    for (int replay = 0; replay < 3; ++replay) {
        reset_output(f);
        const int32_t alpha = replay == 0 ? 16777217 : replay - 1;
        const int32_t beta = vector ? host_beta : replay - 1;
        for (int i = 0; i < ALPHA_STRIDE * BATCHES; ++i)
            scales[i] = alpha - i;
        if (!vector)
            scales[1] = beta;
        RT(cudaMemcpyAsync(f->scales, scales, ALPHA_STRIDE * BATCHES * sizeof(*scales),
                           cudaMemcpyHostToDevice, upload));
        RT(cudaEventRecord(ready, upload));
        RT(cudaStreamWaitEvent(f->stream, ready, 0));
        RT(cudaGraphLaunch(exec, f->stream));
        verify(f, scales, alpha_stride, vector, beta, false, LD_C, "device scale graph");
    }
    if (vector) {
        BLAS_EXPECT(matmul(f, f->scales + ALPHA_STRIDE, &host_beta, f->dc, f->cdesc, &algo),
                    CUBLAS_STATUS_INVALID_VALUE);
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(ready));
    RT(cudaStreamDestroy(upload));
    RT(cudaFreeHost(scales));
    BLAS(cublasLtDestroy(cold.handle));
}

static void
test_classic_handle(const struct fixture *f)
{
    const int32_t alpha = 3, beta = -2;
    cublasHandle_t classic;
    BLAS(cublasCreate(&classic));
    struct fixture alias = *f;
    alias.handle = (cublasLtHandle_t)classic;
    const cublasLtMatmulAlgo_t algo = heuristic(&alias, alias.cdesc);

    reset_output(f);
    BLAS(matmul(&alias, &alpha, &beta, alias.dc, alias.cdesc, &algo));
    BLAS_EXPECT(cublasLtDestroy(alias.handle), CUBLAS_STATUS_INVALID_VALUE);
    /* The owner must wait for work submitted through the cast handle. */
    BLAS(cublasDestroy(classic));
    verify(f, &alpha, 0, false, beta, false, LD_C, "classic handle cast");
    BLAS_EXPECT(matmul(&alias, &alpha, &beta, alias.dc, alias.cdesc, &algo),
                CUBLAS_STATUS_NOT_INITIALIZED);
}

static void
test_orders(bool row_major)
{
    struct fixture f = {.row_major = row_major};
    const cublasLtOrder_t order = row_major ? CUBLASLT_ORDER_ROW : CUBLASLT_ORDER_COL;
    const cublasLtOrder_t b_order = row_major ? CUBLASLT_ORDER_COL : CUBLASLT_ORDER_ROW;
    const cublasComputeType_t mode = row_major ? CUBLAS_COMPUTE_32I_PEDANTIC : CUBLAS_COMPUTE_32I;
    const cublasOperation_t transpose = CUBLAS_OP_T;
    const int32_t alpha = 16777217, beta = -2, zero = 0;
    RT(cudaStreamCreateWithFlags(&f.stream, cudaStreamNonBlocking));
    BLAS(cublasLtCreate(&f.handle));
    BLAS(cublasLtMatmulDescCreate(&f.operation, mode, CUDA_R_32I));
    BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_TRANSA,
                                        &transpose, sizeof(transpose)));
    f.adesc = layout(CUDA_R_8I, K, M, LD_INPUT, order, 1, 0);
    f.bdesc = layout(CUDA_R_8I, K, N, LD_INPUT, b_order, BATCHES, INPUT_STRIDE);
    f.cdesc = layout(CUDA_R_32I, M, N, LD_C, order, BATCHES, INPUT_STRIDE);
    f.ddesc = layout(CUDA_R_32I, M, N, LD_D, order, BATCHES, OUTPUT_STRIDE);
    cublasLtMatrixLayout_t broadcast_c =
        layout(CUDA_R_32I, M, N, 0, order, BATCHES, INPUT_STRIDE);

    for (size_t i = 0; i < sizeof(f.a); ++i)
        f.a[i] = (int8_t)((int)(i * 43 % 256) - 128);
    for (size_t i = 0; i < sizeof(f.b); ++i)
        f.b[i] = (int8_t)((int)((i * 29 + 137) % 256) - 128);
    for (int i = 0; i < BATCHES * INPUT_STRIDE; ++i)
        f.c[i] = 12347 - i * 29;
    RT(cudaMalloc((void **)&f.da, sizeof(f.a)));
    RT(cudaMalloc((void **)&f.db, sizeof(f.b)));
    RT(cudaMalloc((void **)&f.dc, sizeof(f.c)));
    RT(cudaMalloc((void **)&f.dd, BATCHES * OUTPUT_STRIDE * sizeof(*f.dd)));
    RT(cudaMalloc((void **)&f.scales, BATCHES * ALPHA_STRIDE * sizeof(*f.scales)));
    RT(cudaMemcpy(f.da, f.a, sizeof(f.a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.db, f.b, sizeof(f.b), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.dc, f.c, sizeof(f.c), cudaMemcpyHostToDevice));

    const cublasLtMatmulAlgo_t algo = heuristic(&f, f.cdesc);
    reset_output(&f);
    BLAS(matmul(&f, &alpha, &beta, f.dc, f.cdesc, &algo));
    verify(&f, &alpha, 0, false, beta, false, LD_C, "out-of-place");
    reset_output(&f);
    BLAS(matmul(&f, &alpha, &beta, f.dd, NULL, NULL));
    verify(&f, &alpha, 0, false, beta, true, LD_D, "in-place implicit algorithm");
    reset_output(&f);
    BLAS(matmul(&f, &alpha, &beta, f.dc, broadcast_c, NULL));
    verify(&f, &alpha, 0, false, beta, false, 0, "broadcast C");

    reset_output(&f);
    struct fixture misaligned = f;
    misaligned.da++;
    BLAS_EXPECT(matmul(&misaligned, &alpha, &beta, f.dc, f.cdesc, &algo),
                CUBLAS_STATUS_INVALID_VALUE);
    BLAS_EXPECT(matmul(&f, &alpha, &beta, f.dd, f.cdesc, &algo),
                CUBLAS_STATUS_INVALID_VALUE);
    BLAS(cublasLtMatmul(f.handle, f.operation, &zero, NULL, f.adesc, NULL, f.bdesc,
                       &beta, f.dc, f.cdesc, f.dd, f.ddesc, &algo, NULL, 0, f.stream));
    verify(&f, &zero, 0, false, beta, false, LD_C, "zero alpha");
    const cublasLtEpilogue_t relu = CUBLASLT_EPILOGUE_RELU;
    const cublasLtEpilogue_t default_epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                        &relu, sizeof(relu)));
    BLAS_EXPECT(matmul(&f, &alpha, &beta, f.dc, f.cdesc, &algo),
                CUBLAS_STATUS_NOT_SUPPORTED);
    verify(&f, &zero, 0, false, beta, false, LD_C, "unsupported epilogue preserves output");
    BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                                        &default_epilogue, sizeof(default_epilogue)));
    test_classic_handle(&f);
    test_device_scales(&f, false);
    test_device_scales(&f, true);

    int32_t c_after[BATCHES * INPUT_STRIDE];
    RT(cudaMemcpy(c_after, f.dc, sizeof(c_after), cudaMemcpyDeviceToHost));
    if (memcmp(c_after, f.c, sizeof(c_after)) != 0)
        exit(1);
    printf("PASS cuBLASLt INT8 %s-major: heuristic, strided batches, C broadcast, in-place, "
           "device scalars and batched alpha vectors across six graph replays\n",
           row_major ? "row" : "column");
    BLAS(cublasLtMatrixLayoutDestroy(broadcast_c));
    BLAS(cublasLtMatrixLayoutDestroy(f.ddesc));
    BLAS(cublasLtMatrixLayoutDestroy(f.cdesc));
    BLAS(cublasLtMatrixLayoutDestroy(f.bdesc));
    BLAS(cublasLtMatrixLayoutDestroy(f.adesc));
    BLAS(cublasLtMatmulDescDestroy(f.operation));
    BLAS(cublasLtDestroy(f.handle));
    RT(cudaStreamDestroy(f.stream));
    RT(cudaFree(f.scales));
    RT(cudaFree(f.dd));
    RT(cudaFree(f.dc));
    RT(cudaFree(f.db));
    RT(cudaFree(f.da));
}

int
main(void)
{
    test_orders(false);
    test_orders(true);
    puts("PASS cast classic cuBLAS handle executes through Lt and follows owner lifetime");
    return 0;
}
