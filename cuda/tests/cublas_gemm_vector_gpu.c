/* Column-major GEMM vectors, with CPU references and stream-ordered replays. */
#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); \
} } while (0)
#define OK(expr) CHECK((expr) == 0)

static uint16_t pack(float x, cudaDataType_t type)
{
    if (type == CUDA_R_16F) {
        _Float16 h = (_Float16)x;
        uint16_t bits;
        memcpy(&bits, &h, sizeof(bits));
        return bits;
    }
    uint32_t bits;
    memcpy(&bits, &x, sizeof(bits));
    return (uint16_t)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}

enum { ROWS = 11, LD = 263, MATRIX = ROWS * LD + 3, CSTEP = 49, BATCH = 3 };

static void exercise(cublasHandle_t h, cudaStream_t stream, cudaDataType_t type,
                     int row, int k, int strided, int transpose_vector, int device_scale)
{
    const int batches = strided ? BATCH : 1;
    const int ldc = row ? 4 : ROWS + 2;
    const int vstep = transpose_vector == 2 ? 3 : 1;
    const int count = MATRIX * batches;
    const int outputs = CSTEP * batches + 2;
    uint16_t matrix[BATCH * MATRIX], expected[BATCH * CSTEP + 2], got[BATCH * CSTEP + 2];
    uint16_t *vector, *dm, *dv, *dc;
    float *scales;
    float alpha = 0.5f, beta = strided ? -0.25f : 0.0f;
    const float host_scales[] = {alpha, beta};
    const size_t vbytes = LD * vstep * batches * sizeof(*dv);
    OK(cudaMallocHost((void **)&vector, vbytes));
    OK(cudaMalloc((void **)&dm, count * sizeof(*dm)));
    OK(cudaMalloc((void **)&dv, vbytes));
    OK(cudaMalloc((void **)&dc, outputs * sizeof(*dc)));
    OK(cudaMalloc((void **)&scales, sizeof(host_scales)));
    OK(cudaMemcpy(scales, host_scales, sizeof(host_scales), cudaMemcpyHostToDevice));
    memset(matrix, 0xff, sizeof(matrix));
    for (int b = 0; b < batches; ++b)
        for (int i = 0; i < ROWS; ++i)
            for (int j = 0; j < k; ++j)
                matrix[b * MATRIX + i * LD + j] =
                    pack((float)((j * 3 + i * 7 + b) % 17 - 8) / 8, type);
    OK(cudaMemcpy(dm, matrix, count * sizeof(*dm), cudaMemcpyHostToDevice));

    const int m = row ? 1 : ROWS, n = row ? ROWS : 1;
    const cublasOperation_t ta = row && transpose_vector ? CUBLAS_OP_N : CUBLAS_OP_T;
    const cublasOperation_t tb = !row && transpose_vector ? CUBLAS_OP_T : CUBLAS_OP_N;
    const int vld = transpose_vector ? vstep : LD;
    const int lda = row ? vld : LD, ldb = row ? LD : vld;
    uint16_t *a = row ? dv : dm, *b = row ? dm : dv;
    const float *ap = device_scale ? scales : &alpha;
    const float *bp = device_scale ? scales + 1 : &beta;
    if (device_scale)
        OK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_DEVICE));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    cudaStream_t producer;
    cudaEvent_t ready;
    OK(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (strided) {
        OK(cublasGemmStridedBatchedEx_64(h, ta, tb, m, n, k, ap, a, type, lda,
            row ? LD : MATRIX, b, type, ldb, row ? MATRIX : LD, bp,
            dc + 1, type, ldc, CSTEP, batches, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else if (row) {
        OK(cublasGemmEx_64(h, ta, tb, m, n, k, ap, a, type, lda, b, type, ldb,
                           bp, dc + 1, type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    } else {
        OK(cublasGemmEx(h, ta, tb, m, n, k, ap, a, type, lda, b, type, ldb,
                        bp, dc + 1, type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }
    OK(cudaStreamEndCapture(stream, &graph));
    OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cudaGraphUpload(exec, stream));
    alpha = beta = 99.0f;
    OK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
    for (int pass = 0; pass < 2; ++pass) {
        memset(vector, 0xff, vbytes);
        for (int batch = 0; batch < batches; ++batch)
            for (int j = 0; j < k; ++j)
                vector[batch * LD + j * vstep] = pack((float)((j + pass * 3 + batch) % 11 - 5) / 4, type);
        for (int t = 0; t < outputs; ++t)
            expected[t] = strided ? pack(2.0f, type) : 0x7fffu;
        OK(cudaMemcpy(dc, expected, outputs * sizeof(*dc), cudaMemcpyHostToDevice));
        OK(cudaMemcpyAsync(dv, vector, vbytes, cudaMemcpyHostToDevice, producer));
        OK(cudaEventRecord(ready, producer));
        OK(cudaStreamWaitEvent(stream, ready, 0));
        OK(cudaGraphLaunch(exec, stream));
        OK(cudaStreamSynchronize(stream));
        OK(cudaMemcpy(got, dc, outputs * sizeof(*dc), cudaMemcpyDeviceToHost));
        for (int batch = 0; batch < batches; ++batch) {
            for (int i = 0; i < ROWS; ++i) {
                float sum = 0;
                for (int j = 0; j < k; ++j) {
                    float x = (float)((j * 3 + i * 7 + batch) % 17 - 8) / 8;
                    float y = (float)((j + pass * 3 + batch) % 11 - 5) / 4;
                    sum += x * y;
                }
                const int at = 1 + batch * CSTEP + i * (row ? ldc : 1);
                expected[at] = pack(host_scales[0] * sum + host_scales[1] * 2, type);
            }
        }
        for (int t = 0; t < outputs; ++t) {
            if (got[t] != expected[t]) {
                fprintf(stderr, "type=%d row=%d K=%d strided=%d pass=%d slot=%d: %04x vs %04x\n",
                        type, row, k, strided, pass, t, got[t], expected[t]);
                exit(1);
            }
        }
    }
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
    OK(cudaEventDestroy(ready));
    OK(cudaStreamDestroy(producer));
    alpha = 1.0f;
    beta = 0.0f;
    OK(cublasGemmEx(h, ta, tb, m, n, k, &alpha, a, type, lda, b, type, ldb,
                    &beta, dc + 1, type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    OK(cudaStreamSynchronize(stream));
    OK(cudaMemcpy(got, dc, outputs * sizeof(*dc), cudaMemcpyDeviceToHost));
    for (int i = 0; i < ROWS; ++i) {
        float sum = 0;
        for (int j = 0; j < k; ++j)
            sum += (float)((j * 3 + i * 7) % 17 - 8) * (float)((j + 3) % 11 - 5) / 32;
        CHECK(got[1 + i * (row ? ldc : 1)] == pack(sum, type));
    }
    CHECK(cublasGemmEx(h, ta, tb, m, n, k, &alpha, a, type, lda, b, type, ldb,
                       &beta, dc + outputs - 1, type, ldc, CUBLAS_COMPUTE_32F,
                       CUBLAS_GEMM_DEFAULT) == CUBLAS_STATUS_INVALID_VALUE);
    alpha = 0.0f;
    OK(cublasGemmEx(h, ta, tb, m, n, k, &alpha, NULL, type, lda, NULL, type, ldb,
                    &beta, dc + 1, type, ldc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    OK(cudaStreamSynchronize(stream));
    OK(cudaMemcpy(got, dc, outputs * sizeof(*dc), cudaMemcpyDeviceToHost));
    for (int i = 0; i < ROWS; ++i)
        CHECK(got[1 + i * (row ? ldc : 1)] == 0);
    OK(cudaFree(scales));
    OK(cudaFree(dc));
    OK(cudaFree(dv));
    OK(cudaFree(dm));
    OK(cudaFreeHost(vector));
}

/* Compare the short-prompt projection and its boundary fallbacks to the
 * increasing-K FP32 reference. Keep offset output guards across two replays. */
static void prefill(cublasHandle_t h, cudaStream_t stream, int m, int n, int k)
{
    const size_t ac = (size_t)m * k, bc = (size_t)n * k, cc = (size_t)m * n;
    _Float16 *a = malloc(ac * sizeof(*a)), *b = malloc(bc * sizeof(*b));
    _Float16 *c = malloc((cc + 2) * sizeof(*c)), *da, *db, *dc;
    float *af = malloc(ac * sizeof(*af)), *bf = malloc(bc * sizeof(*bf));
    CHECK(a && b && c && af && bf);
    OK(cudaMalloc((void **)&da, ac * sizeof(*a)));
    OK(cudaMalloc((void **)&db, bc * sizeof(*b)));
    OK(cudaMalloc((void **)&dc, (cc + 2) * sizeof(*c)));
    for (size_t i = 0; i < ac; ++i)
        a[i] = (_Float16)(((int)((i * 29 + i / 13) % 113) - 56) / 71.0f);
    for (size_t i = 0; i < ac; ++i)
        af[i] = (float)a[i];
    OK(cudaMemcpy(da, a, ac * sizeof(*a), cudaMemcpyHostToDevice));
    float alpha = 1, beta = 0;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    OK(cublasGemmEx(h, CUBLAS_OP_T, CUBLAS_OP_N, m, n, k, &alpha, da, CUDA_R_16F, k,
                    db, CUDA_R_16F, k, &beta, dc + 1, CUDA_R_16F, m,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    OK(cudaStreamEndCapture(stream, &graph));
    OK(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    OK(cudaGraphUpload(exec, stream));
    for (int pass = 0; pass < 2; ++pass) {
        for (size_t i = 0; i < bc; ++i)
            b[i] = (_Float16)(((int)((i * 11 + i / 17 + pass * 31) % 103) - 51) / 59.0f);
        for (size_t i = 0; i < bc; ++i)
            bf[i] = (float)b[i];
        memset(c, 0xff, (cc + 2) * sizeof(*c));
        c[0] = -77;
        c[cc + 1] = 93;
        OK(cudaMemcpy(db, b, bc * sizeof(*b), cudaMemcpyHostToDevice));
        OK(cudaMemcpy(dc, c, (cc + 2) * sizeof(*c), cudaMemcpyHostToDevice));
        OK(cudaGraphLaunch(exec, stream));
        OK(cudaStreamSynchronize(stream));
        OK(cudaMemcpy(c, dc, (cc + 2) * sizeof(*c), cudaMemcpyDeviceToHost));
        CHECK(c[0] == -77 && c[cc + 1] == 93);
        for (int col = 0; col < n; ++col)
            for (int row = 0; row < m; ++row) {
                float sum = 0;
                for (int j = 0; j < k; ++j)
                    sum = __builtin_fmaf(af[row * k + j], bf[col * k + j], sum);
                CHECK(c[1 + col * m + row] == (_Float16)sum);
            }
    }
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
    OK(cudaFree(dc));
    OK(cudaFree(db));
    OK(cudaFree(da));
    free(af);
    free(bf);
    free(c);
    free(b);
    free(a);
}

int main(void)
{
    cudaStream_t stream;
    cublasHandle_t h;
    OK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    OK(cublasCreate(&h));
    OK(cublasSetStream(h, stream));
    const cudaDataType_t types[] = {CUDA_R_16F, CUDA_R_16BF};
    for (int i = 0; i < 2; ++i) {
        for (int row = 0; row < 2; ++row) {
            exercise(h, stream, types[i], row, 257, 0, 0, 0);
            exercise(h, stream, types[i], row, 128, 1, 1, 0);
            exercise(h, stream, types[i], row, 259, 1, 0, 0);
            exercise(h, stream, types[i], row, 127, 0, 0, 0);
            exercise(h, stream, types[i], row, 129, 0, 2, 0);
            exercise(h, stream, types[i], row, 129, 0, 0, 1);
        }
    }
    const int widths[] = {7, 8, 15, 16, 17, 28, 35, 128, 129};
    for (size_t i = 0; i < sizeof(widths) / sizeof(widths[0]); ++i)
        prefill(h, stream, 64, widths[i], widths[i] == 28 ? 1024 : 128);
    prefill(h, stream, 63, 28, 128);
    prefill(h, stream, 64, 28, 129);
    /* Exercise both block sizes and the shapes on either side of each cutoff. */
    const int projections[][3] = {
        {1024, 8, 1024}, {1024, 28, 2048}, {1024, 35, 3072},
        {1024, 48, 1024}, {1024, 49, 1024}, {1024, 28, 1056},
        {2048, 32, 1024}, {2048, 33, 1024}, {3072, 28, 1024},
        {3072, 35, 1024}, {1024, 7, 1024}, {1024, 128, 1024},
    };
    for (size_t i = 0; i < sizeof(projections) / sizeof(projections[0]); ++i)
        prefill(h, stream, projections[i][0], projections[i][1], projections[i][2]);
    puts("PASS: FP16 prompt GEMM, 46 exact graph replays, tails, guards and boundary fallbacks");
    OK(cublasDestroy(h));
    OK(cudaStreamDestroy(stream));
    puts("PASS: FP16/BF16 vector GEMM, 48 graph replays, strided batches, guards and fallbacks");
    return 0;
}
