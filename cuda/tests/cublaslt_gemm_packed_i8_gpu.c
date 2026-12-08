#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RT(call) do { \
    const cudaError_t status = (call); \
    if (status != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); \
        exit(1); \
    } \
} while (0)
#define BLAS_EXPECT(call, expected) do { \
    const cublasStatus_t status = (call); \
    if (status != (expected)) { \
        fprintf(stderr, "%s: status %d, expected %d\n", #call, status, (expected)); \
        exit(1); \
    } \
} while (0)
#define BLAS(call) BLAS_EXPECT(call, CUBLAS_STATUS_SUCCESS)
#define REQUIRE(condition) do { \
    if (!(condition)) { \
        fprintf(stderr, "failed: %s at line %d\n", #condition, __LINE__); \
        exit(1); \
    } \
} while (0)

enum { M = 35, N = 33, K = 37, BATCHES = 2, OUTPUTS = BATCHES * M * N, GUARD_BYTE = 0x67 };

union scales {
    int32_t i[M];
    float f[M];
};

struct matrix {
    cublasLtMatrixLayout_t desc;
    void *data;
    cublasLtOrder_t order;
    size_t ld, stride, bytes;
};

struct fixture {
    cublasLtHandle_t handle;
    cudaStream_t stream;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixTransformDescOpaque_t transform;
    struct matrix a, b, c, d;
    struct matrix input_a, input_b, input_c, output;
    bool quantized;
    int8_t host_a[M * K], host_b[BATCHES * N * K], host_c[OUTPUTS];
};

static struct matrix
matrix_create(cudaDataType type, size_t rows, size_t cols,
              cublasLtOrder_t order, int32_t batches, size_t extra)
{
    struct matrix m = {.order = order};
    if (order == CUBLASLT_ORDER_COL) {
        m.ld = rows + extra;
        m.stride = m.ld * cols;
        if (extra)
            m.stride = (m.stride + extra + 3) & ~(size_t)3;
    } else {
        const size_t tile_rows = order == CUBLASLT_ORDER_COL32_2R_4R4 ? 32 :
                                 order == CUBLASLT_ORDER_COL4_4R2_8C ? 8 : 1;
        const size_t padded = (rows + tile_rows - 1) / tile_rows * tile_rows;
        m.ld = (padded + extra) * 32;
        m.stride = m.ld * ((cols + 31) / 32) + 32;
    }
    m.bytes = m.stride * (size_t)batches * (type == CUDA_R_8I ? 1 : sizeof(int32_t));
    RT(cudaMalloc(&m.data, m.bytes));
    BLAS(cublasLtMatrixLayoutCreate(&m.desc, type, rows, cols, (int64_t)m.ld));
    BLAS(cublasLtMatrixLayoutSetAttribute(m.desc, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                          &order, sizeof(order)));
    BLAS(cublasLtMatrixLayoutSetAttribute(m.desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &batches, sizeof(batches)));
    const int64_t stride = (int64_t)m.stride;
    BLAS(cublasLtMatrixLayoutSetAttribute(m.desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                          &stride, sizeof(stride)));
    return m;
}

static void
matrix_destroy(struct matrix *matrix)
{
    BLAS(cublasLtMatrixLayoutDestroy(matrix->desc));
    RT(cudaFree(matrix->data));
}

static void
convert(struct fixture *f, const struct matrix *src, const struct matrix *dst)
{
    const int32_t one = 1;
    BLAS(cublasLtMatrixTransform(f->handle, &f->transform, &one, src->data, src->desc,
                                 NULL, NULL, NULL, dst->data, dst->desc, f->stream));
}

static cublasLtMatmulAlgo_t
select_algorithm(const struct fixture *f, cublasComputeType_t compute)
{
    const cudaDataType scale_type = f->quantized ? CUDA_R_32F : CUDA_R_32I;
    const cudaDataType out_type = f->quantized ? CUDA_R_8I : CUDA_R_32I;
    cublasLtMatmulHeuristicResult_t result = {0};
    int id = -1, count = 0;
    BLAS(cublasLtMatmulAlgoGetIds(f->handle, compute, scale_type, CUDA_R_8I, CUDA_R_8I,
                                  out_type, out_type, 1, &id, &count));
    REQUIRE(count == 1);
    BLAS(cublasLtMatmulAlgoInit(f->handle, compute, scale_type, CUDA_R_8I, CUDA_R_8I,
                                out_type, out_type, id, &result.algo));
    BLAS(cublasLtMatmulAlgoCheck(f->handle, f->operation, f->a.desc, f->b.desc, f->c.desc,
                                 f->d.desc, &result.algo, &result));
    REQUIRE(result.state == CUBLAS_STATUS_SUCCESS && result.workspaceSize == 0);
    cublasLtMatmulPreference_t preference;
    cublasLtMatmulHeuristicResult_t heuristic;
    BLAS(cublasLtMatmulPreferenceCreate(&preference));
    BLAS(cublasLtMatmulAlgoGetHeuristic(f->handle, f->operation, f->a.desc, f->b.desc,
                                        f->c.desc, f->d.desc, preference, 1, &heuristic, &count));
    REQUIRE(count == 1 && heuristic.state == CUBLAS_STATUS_SUCCESS &&
            heuristic.workspaceSize == 0 &&
            memcmp(&heuristic.algo, &result.algo, sizeof(result.algo)) == 0);
    BLAS(cublasLtMatmulPreferenceDestroy(preference));
    return result.algo;
}

static cublasStatus_t
matmul(const struct fixture *f, const void *alpha, const void *beta, bool use_c,
       const cublasLtMatmulAlgo_t *algorithm)
{
    return cublasLtMatmul(f->handle, f->operation, alpha, f->a.data, f->a.desc,
                          f->b.data, f->b.desc, beta, use_c ? f->c.data : NULL,
                          use_c ? f->c.desc : NULL, f->d.data, f->d.desc,
                          algorithm, NULL, 0, f->stream);
}

static int32_t
reference(const struct fixture *f, size_t batch, size_t row, size_t col,
          const union scales *alpha, const union scales *beta, bool vectors, bool use_c)
{
    int32_t sum = 0;
    for (size_t inner = 0; inner < K; ++inner)
        sum += (int32_t)f->host_a[row + inner * M] * f->host_b[batch * N * K + col + inner * N];
    const int32_t before = use_c ? f->host_c[batch * M * N + row + col * M] : 0;
    const size_t scale = vectors ? row : 0;
    if (!f->quantized)
        return alpha->i[scale] * sum + beta->i[scale] * before;
    const float rounded = nearbyintf(alpha->f[scale] * (float)sum + beta->f[scale] * (float)before);
    return (int32_t)(rounded < -128 ? -128 : rounded > 127 ? 127 : rounded);
}

static void
check_output(struct fixture *f, const union scales *alpha, const union scales *beta,
             bool vectors, bool use_c)
{
    convert(f, &f->d, &f->output);
    RT(cudaStreamSynchronize(f->stream));
    void *actual = malloc(f->output.bytes);
    unsigned char *packed = malloc(f->d.bytes);
    unsigned char *expected = malloc(f->d.bytes);
    REQUIRE(actual && packed && expected);
    RT(cudaMemcpy(actual, f->output.data, f->output.bytes, cudaMemcpyDeviceToHost));
    RT(cudaMemcpy(packed, f->d.data, f->d.bytes, cudaMemcpyDeviceToHost));
    memset(expected, GUARD_BYTE, f->d.bytes);
    const size_t width = f->quantized ? 1 : sizeof(int32_t);
    for (size_t batch = 0; batch < BATCHES; ++batch)
        for (size_t col = 0; col < N; ++col)
            for (size_t row = 0; row < M; ++row) {
                const size_t i = batch * f->output.stride + row + col * f->output.ld;
                const size_t dest = batch * f->d.stride +
                    (f->d.order == CUBLASLT_ORDER_COL ? row + col * f->d.ld :
                     row * 32 + col % 32 + col / 32 * f->d.ld);
                const int32_t want = reference(f, batch, row, col, alpha, beta, vectors, use_c);
                const int32_t value = f->quantized ? ((int8_t *)actual)[i] : ((int32_t *)actual)[i];
                if (value != want) {
                    fprintf(stderr, "batch %zu row %zu col %zu: %d expected %d\n",
                            batch, row, col, value, want);
                    exit(1);
                }
                if (f->quantized)
                    expected[dest] = (uint8_t)want;
                else
                    memcpy(expected + dest * width, &want, width);
            }
    REQUIRE(memcmp(packed, expected, f->d.bytes) == 0);
    free(expected);
    free(packed);
    free(actual);
}

static void
set_pointer_mode(const struct fixture *f, cublasLtPointerMode_t mode)
{
    BLAS(cublasLtMatmulDescSetAttribute(f->operation, CUBLASLT_MATMUL_DESC_POINTER_MODE,
                                        &mode, sizeof(mode)));
}

static void
device_graph(struct fixture *f, const cublasLtMatmulAlgo_t *algorithm)
{
    union scales *alpha, *beta;
    void *device_alpha, *device_beta;
    RT(cudaMallocHost((void **)&alpha, sizeof(*alpha)));
    RT(cudaMallocHost((void **)&beta, sizeof(*beta)));
    RT(cudaMalloc(&device_alpha, sizeof(*alpha)));
    RT(cudaMalloc(&device_beta, sizeof(*beta)));
    cudaStream_t upload;
    cudaEvent_t ready;
    RT(cudaStreamCreateWithFlags(&upload, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    set_pointer_mode(f, CUBLASLT_POINTER_MODE_DEVICE_VECTOR);
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    RT(cudaStreamBeginCapture(f->stream, cudaStreamCaptureModeThreadLocal));
    BLAS(matmul(f, device_alpha, device_beta, true, algorithm));
    RT(cudaStreamEndCapture(f->stream, &graph));
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    for (int replay = 0; replay < 3; ++replay) {
        for (int row = 0; row < M; ++row) {
            const int32_t a = (row + replay) % 2, b = (row / 2 + replay) % 2;
            if (f->quantized) {
                alpha->f[row] = (float)a * 0x1p-7f;
                beta->f[row] = (float)b * 0.5f;
            } else {
                alpha->i[row] = a;
                beta->i[row] = b;
            }
        }
        RT(cudaMemsetAsync(f->d.data, GUARD_BYTE, f->d.bytes, f->stream));
        RT(cudaMemcpyAsync(device_alpha, alpha, sizeof(*alpha), cudaMemcpyHostToDevice, upload));
        RT(cudaMemcpyAsync(device_beta, beta, sizeof(*beta), cudaMemcpyHostToDevice, upload));
        RT(cudaEventRecord(ready, upload));
        RT(cudaStreamWaitEvent(f->stream, ready, 0));
        RT(cudaGraphLaunch(exec, f->stream));
        check_output(f, alpha, beta, true, true);
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));

    set_pointer_mode(f, CUBLASLT_POINTER_MODE_ALPHA_DEVICE_VECTOR_BETA_ZERO);
    RT(cudaMemsetAsync(f->d.data, GUARD_BYTE, f->d.bytes, f->stream));
    BLAS(matmul(f, device_alpha, NULL, false, algorithm));
    memset(beta, 0, sizeof(*beta));
    check_output(f, alpha, beta, true, false);

    RT(cudaEventDestroy(ready));
    RT(cudaStreamDestroy(upload));
    RT(cudaFree(device_beta));
    RT(cudaFree(device_alpha));
    RT(cudaFreeHost(beta));
    RT(cudaFreeHost(alpha));
}

static void
test_layout(cublasLtHandle_t handle, cudaStream_t stream,
            cublasLtOrder_t b_order, bool quantized)
{
    const bool packed = b_order != CUBLASLT_ORDER_COL;
    struct fixture f = {.handle = handle, .stream = stream, .quantized = quantized};
    const cublasLtOrder_t a_order = packed ? CUBLASLT_ORDER_COL32 : CUBLASLT_ORDER_COL;
    const cudaDataType out = quantized ? CUDA_R_8I : CUDA_R_32I;
    const cublasComputeType_t compute = b_order == CUBLASLT_ORDER_COL32_2R_4R4
        ? CUBLAS_COMPUTE_32I_PEDANTIC : CUBLAS_COMPUTE_32I;
    BLAS(cublasLtMatmulDescCreate(&f.operation, compute, quantized ? CUDA_R_32F : CUDA_R_32I));
    BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                        &(cublasOperation_t){CUBLAS_OP_T}, sizeof(cublasOperation_t)));
    BLAS(cublasLtMatrixTransformDescInit(&f.transform, CUDA_R_32I));
    f.a = matrix_create(CUDA_R_8I, M, K, a_order, 1, 1);
    f.b = matrix_create(CUDA_R_8I, N, K, b_order, BATCHES, packed ? 1 : 3);
    f.c = matrix_create(out, M, N, a_order, BATCHES, 1);
    f.d = matrix_create(out, M, N, a_order, BATCHES, packed ? 2 : 5);
    f.input_a = matrix_create(CUDA_R_8I, M, K, CUBLASLT_ORDER_COL, 1, 0);
    f.input_b = matrix_create(CUDA_R_8I, N, K, CUBLASLT_ORDER_COL, BATCHES, 0);
    f.input_c = matrix_create(CUDA_R_8I, M, N, CUBLASLT_ORDER_COL, BATCHES, 0);
    f.output = matrix_create(out, M, N, CUBLASLT_ORDER_COL, BATCHES, 0);
    for (int i = 0; i < M * K; ++i)
        f.host_a[i] = (int8_t)((i * 43 + 3) % 255 - 127);
    for (int i = 0; i < BATCHES * N * K; ++i)
        f.host_b[i] = (int8_t)((i * 29 + i / N) % 255 - 127);
    for (int i = 0; i < OUTPUTS; ++i)
        f.host_c[i] = (int8_t)((i * 41 + 27) % 255 - 127);
    RT(cudaMemcpy(f.input_a.data, f.host_a, sizeof(f.host_a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.input_b.data, f.host_b, sizeof(f.host_b), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.input_c.data, f.host_c, sizeof(f.host_c), cudaMemcpyHostToDevice));
    convert(&f, &f.input_a, &f.a);
    convert(&f, &f.input_b, &f.b);
    convert(&f, &f.input_c, &f.c);
    const cublasLtMatmulAlgo_t algorithm = select_algorithm(&f, compute);
    if (packed) {
        cublasLtMatmulHeuristicResult_t check = {0};
        BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                            &(cublasOperation_t){CUBLAS_OP_N}, sizeof(cublasOperation_t)));
        BLAS_EXPECT(cublasLtMatmulAlgoCheck(handle, f.operation, f.a.desc, f.b.desc,
                                            f.c.desc, f.d.desc, &algorithm, &check),
                    CUBLAS_STATUS_NOT_SUPPORTED);
        BLAS(cublasLtMatmulDescSetAttribute(f.operation, CUBLASLT_MATMUL_DESC_TRANSB,
                                            &(cublasOperation_t){CUBLAS_OP_T}, sizeof(cublasOperation_t)));
    }
    union scales alpha = {0}, beta = {0};
    if (quantized) {
        alpha.f[0] = 0x1p-7f;
        beta.f[0] = 0.5f;
    } else {
        alpha.i[0] = beta.i[0] = 1;
    }
    RT(cudaMemsetAsync(f.d.data, GUARD_BYTE, f.d.bytes, stream));
    BLAS(matmul(&f, &alpha, &beta, true, &algorithm));
    check_output(&f, &alpha, &beta, false, true);
    if (packed)
        device_graph(&f, &algorithm);
    matrix_destroy(&f.a);
    matrix_destroy(&f.b);
    matrix_destroy(&f.c);
    matrix_destroy(&f.d);
    matrix_destroy(&f.input_a);
    matrix_destroy(&f.input_b);
    matrix_destroy(&f.input_c);
    matrix_destroy(&f.output);
    BLAS(cublasLtMatmulDescDestroy(f.operation));
    const char *name = !packed ? "regular" :
        b_order == CUBLASLT_ORDER_COL4_4R2_8C ? "COL4_4R2_8C" : "COL32_2R_4R4";
    printf("PASS cuBLASLt INT8 layout GEMM %s B, %s output, %s\n", name,
           quantized ? "INT8" : "INT32",
           packed ? "pack, multiply, unpack and vector graph replay" : "float-scale requantization");
}

int
main(void)
{
    cublasLtHandle_t handle;
    cudaStream_t stream;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS(cublasLtCreate(&handle));
    test_layout(handle, stream, CUBLASLT_ORDER_COL4_4R2_8C, false);
    test_layout(handle, stream, CUBLASLT_ORDER_COL32_2R_4R4, false);
    test_layout(handle, stream, CUBLASLT_ORDER_COL4_4R2_8C, true);
    test_layout(handle, stream, CUBLASLT_ORDER_COL32_2R_4R4, true);
    test_layout(handle, stream, CUBLASLT_ORDER_COL, true);
    BLAS(cublasLtDestroy(handle));
    RT(cudaStreamDestroy(stream));
    return 0;
}
