#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#define RT(call) do { \
    cudaError_t result = (call); \
    if (result != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(result)); \
        exit(1); \
    } \
} while (0)
#define BLAS_EXPECT(call, expected) do { \
    cublasStatus_t result = (call); \
    if (result != (expected)) { \
        fprintf(stderr, "%s: status %d, expected %d\n", #call, result, (expected)); \
        exit(1); \
    } \
} while (0)
#define BLAS(call) BLAS_EXPECT(call, CUBLAS_STATUS_SUCCESS)

enum { M = 3, N = 5, K = 7, LDAB = 8, LDC = 7, STRIDE = 64, BATCHES = 3 };

static const int32_t initial_c = INT32_C(0x58167423);

enum gemm_entry { SINGLE, STRIDED, POINTER_ARRAY };

struct fixture {
    cublasHandle_t handle;
    cudaStream_t stream;
    int8_t a[BATCHES * STRIDE];
    int8_t b[BATCHES * STRIDE];
    int8_t *da, *db;
    int32_t *dc, *scales;
    void *a_array, *b_array, *c_array;
};

static cublasStatus_t
gemm(const struct fixture *f, enum gemm_entry entry,
     cublasOperation_t ta, cublasOperation_t tb, int k,
     const int32_t *alpha, const int32_t *beta, cublasComputeType_t compute)
{
    switch (entry) {
    case SINGLE:
        return cublasGemmEx(f->handle, ta, tb, M, N, k, alpha,
                            f->da, CUDA_R_8I, LDAB, f->db, CUDA_R_8I, LDAB,
                            beta, f->dc, CUDA_R_32I, LDC, compute, CUBLAS_GEMM_DEFAULT);
    case STRIDED:
        return cublasGemmStridedBatchedEx(f->handle, ta, tb, M, N, k, alpha,
                                         f->da, CUDA_R_8I, LDAB, STRIDE,
                                         f->db, CUDA_R_8I, LDAB, STRIDE,
                                         beta, f->dc, CUDA_R_32I, LDC, STRIDE,
                                         BATCHES, compute, CUBLAS_GEMM_DEFAULT);
    case POINTER_ARRAY:
        return cublasGemmBatchedEx(f->handle, ta, tb, M, N, k, alpha,
                                   f->a_array, CUDA_R_8I, LDAB,
                                   f->b_array, CUDA_R_8I, LDAB,
                                   beta, f->c_array, CUDA_R_32I, LDC,
                                   BATCHES, compute, CUBLAS_GEMM_DEFAULT);
    }
    return CUBLAS_STATUS_INVALID_VALUE;
}

static void
reset_output(const struct fixture *f)
{
    int32_t c[BATCHES * STRIDE];
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); ++i)
        c[i] = initial_c;
    RT(cudaMemcpyAsync(f->dc, c, sizeof(c), cudaMemcpyHostToDevice, f->stream));
    RT(cudaStreamSynchronize(f->stream));
}

static void
verify(const struct fixture *f, enum gemm_entry entry, cublasOperation_t ta,
       cublasOperation_t tb, int k, int32_t alpha, int32_t beta)
{
    uint32_t actual[BATCHES * STRIDE];
    RT(cudaStreamSynchronize(f->stream));
    RT(cudaMemcpy(actual, f->dc, sizeof(actual), cudaMemcpyDeviceToHost));

    for (int batch = 0; batch < BATCHES; ++batch) {
        const int a_batch = entry == POINTER_ARRAY ? BATCHES - 1 - batch : batch;
        const int b_batch = entry == POINTER_ARRAY ? (batch + 1) % BATCHES : batch;
        for (int i = 0; i < STRIDE; ++i) {
            const int row = i % LDC;
            const int col = i / LDC;
            uint32_t expected = (uint32_t)initial_c;
            if (row < M && col < N && (entry != SINGLE || batch == 0)) {
                int32_t dot = 0;
                for (int inner = 0; inner < k; ++inner) {
                    const int ai = ta == CUBLAS_OP_N ? row + LDAB * inner : inner + LDAB * row;
                    const int bi = tb == CUBLAS_OP_N ? inner + LDAB * col : col + LDAB * inner;
                    dot += (int32_t)f->a[a_batch * STRIDE + ai] * f->b[b_batch * STRIDE + bi];
                }
                expected = (uint32_t)((int64_t)alpha * dot + (int64_t)beta * initial_c);
            }
            if (actual[batch * STRIDE + i] != expected) {
                fprintf(stderr, "entry %d op %d/%d k %d batch %d slot %d: %08" PRIx32
                        " expected %08" PRIx32 "\n", entry, ta, tb, k, batch, i,
                        actual[batch * STRIDE + i], expected);
                exit(1);
            }
        }
    }
}

static void
test_capture(const struct fixture *f, enum gemm_entry entry)
{
    cudaStream_t producer;
    cudaEvent_t ready;
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    int32_t *values = NULL;
    const int32_t replay_scales[][2] = {{-3, 0}, {0, -2}, {16777217, 1}};

    RT(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    RT(cudaMallocHost((void **)&values, sizeof(replay_scales[0])));
    BLAS(cublasSetPointerMode(f->handle, CUBLAS_POINTER_MODE_DEVICE));
    RT(cudaStreamBeginCapture(f->stream, cudaStreamCaptureModeThreadLocal));
    BLAS(gemm(f, entry, CUBLAS_OP_C, CUBLAS_OP_N, K,
              f->scales, f->scales + 1, CUBLAS_COMPUTE_32I_PEDANTIC));
    RT(cudaStreamEndCapture(f->stream, &graph));
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    BLAS(cublasSetPointerMode(f->handle, CUBLAS_POINTER_MODE_HOST));

    for (size_t replay = 0; replay < sizeof(replay_scales) / sizeof(replay_scales[0]); ++replay) {
        reset_output(f);
        values[0] = replay_scales[replay][0];
        values[1] = replay_scales[replay][1];
        RT(cudaMemcpyAsync(f->scales, values, sizeof(replay_scales[0]),
                           cudaMemcpyHostToDevice, producer));
        RT(cudaEventRecord(ready, producer));
        RT(cudaStreamWaitEvent(f->stream, ready, 0));
        RT(cudaGraphLaunch(exec, f->stream));
        verify(f, entry, CUBLAS_OP_C, CUBLAS_OP_N, K, values[0], values[1]);
    }

    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(ready));
    RT(cudaStreamDestroy(producer));
    RT(cudaFreeHost(values));
}

int
main(void)
{
    struct fixture f = {0};
    const int32_t alpha = 16777217, beta = -3, zero = 0;
    const cublasOperation_t operations[] = {CUBLAS_OP_N, CUBLAS_OP_T, CUBLAS_OP_C};
    const char *entries[] = {"GemmEx", "GemmStridedBatchedEx", "GemmBatchedEx"};

    for (int i = 0; i < BATCHES * STRIDE; ++i) {
        f.a[i] = (int8_t)((i * 43) % 256 - 128);
        f.b[i] = (int8_t)((i * 67 + 197) % 256 - 128);
    }
    RT(cudaMalloc((void **)&f.da, sizeof(f.a)));
    RT(cudaMalloc((void **)&f.db, sizeof(f.b)));
    RT(cudaMalloc((void **)&f.dc, BATCHES * STRIDE * sizeof(*f.dc)));
    RT(cudaMalloc((void **)&f.scales, 2 * sizeof(*f.scales)));
    RT(cudaMalloc(&f.a_array, BATCHES * sizeof(void *)));
    RT(cudaMalloc(&f.b_array, BATCHES * sizeof(void *)));
    RT(cudaMalloc(&f.c_array, BATCHES * sizeof(void *)));
    RT(cudaMemcpy(f.da, f.a, sizeof(f.a), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.db, f.b, sizeof(f.b), cudaMemcpyHostToDevice));
    void *a_ptrs[BATCHES], *b_ptrs[BATCHES], *c_ptrs[BATCHES];
    for (int batch = 0; batch < BATCHES; ++batch) {
        a_ptrs[batch] = f.da + (BATCHES - 1 - batch) * STRIDE;
        b_ptrs[batch] = f.db + ((batch + 1) % BATCHES) * STRIDE;
        c_ptrs[batch] = f.dc + batch * STRIDE;
    }
    RT(cudaMemcpy(f.a_array, a_ptrs, sizeof(a_ptrs), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.b_array, b_ptrs, sizeof(b_ptrs), cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.c_array, c_ptrs, sizeof(c_ptrs), cudaMemcpyHostToDevice));
    RT(cudaStreamCreateWithFlags(&f.stream, cudaStreamNonBlocking));
    BLAS(cublasCreate(&f.handle));
    BLAS(cublasSetStream(f.handle, f.stream));

    for (enum gemm_entry entry = SINGLE; entry <= POINTER_ARRAY; ++entry) {
        for (size_t a = 0; a < sizeof(operations) / sizeof(operations[0]); ++a) {
            for (size_t b = 0; b < sizeof(operations) / sizeof(operations[0]); ++b) {
                reset_output(&f);
                BLAS(gemm(&f, entry, operations[a], operations[b], K,
                          &alpha, &beta, CUBLAS_COMPUTE_32I));
                verify(&f, entry, operations[a], operations[b], K, alpha, beta);
            }
        }
        struct fixture without_inputs = f;
        without_inputs.da = NULL;
        without_inputs.db = NULL;
        without_inputs.a_array = NULL;
        without_inputs.b_array = NULL;

        reset_output(&f);
        BLAS(gemm(&without_inputs, entry, CUBLAS_OP_N, CUBLAS_OP_T, K,
                  &zero, &beta, CUBLAS_COMPUTE_32I_PEDANTIC));
        verify(&f, entry, CUBLAS_OP_N, CUBLAS_OP_T, K, zero, beta);
        reset_output(&f);
        BLAS(gemm(&without_inputs, entry, CUBLAS_OP_N, CUBLAS_OP_T, 0,
                  &alpha, &zero, CUBLAS_COMPUTE_32I));
        verify(&f, entry, CUBLAS_OP_N, CUBLAS_OP_T, 0, alpha, zero);
        test_capture(&f, entry);
        printf("%s INT8/INT32: 9 transpose pairs, zero alpha/K, 3 graph replays, guards PASS\n",
               entries[entry]);
    }

    reset_output(&f);
    struct fixture misaligned = f;
    misaligned.da++;
    BLAS_EXPECT(gemm(&misaligned, SINGLE, CUBLAS_OP_N, CUBLAS_OP_N, K,
                     &alpha, &beta, CUBLAS_COMPUTE_32I),
                CUBLAS_STATUS_INVALID_VALUE);
    BLAS_EXPECT(cublasGemmStridedBatchedEx(f.handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                                         &alpha, f.da, CUDA_R_8I, LDAB, STRIDE + 1,
                                         f.db, CUDA_R_8I, LDAB, STRIDE,
                                         &beta, f.dc, CUDA_R_32I, LDC, STRIDE,
                                         BATCHES, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
                CUBLAS_STATUS_INVALID_VALUE);
    BLAS_EXPECT(cublasGemmEx(f.handle, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K,
                            &alpha, f.da, CUDA_R_8I, LDAB - 1, f.db, CUDA_R_8I, LDAB,
                            &beta, f.dc, CUDA_R_32I, LDC,
                            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
                CUBLAS_STATUS_INVALID_VALUE);
    verify(&f, STRIDED, CUBLAS_OP_N, CUBLAS_OP_N, 0, 0, 1);
    puts("INT8 alignment rejection and strided validation before launch PASS");

    /* An exact odd result above 2^24 also exercises scale precision without
     * any overflow in the dot product or epilogue. */
    f.a[0] = 1;
    f.b[0] = 1;
    RT(cudaMemcpy(f.da, f.a, 1, cudaMemcpyHostToDevice));
    RT(cudaMemcpy(f.db, f.b, 1, cudaMemcpyHostToDevice));
    BLAS(gemm(&f, SINGLE, CUBLAS_OP_N, CUBLAS_OP_N, 1,
              &alpha, &zero, CUBLAS_COMPUTE_32I_PEDANTIC));
    verify(&f, SINGLE, CUBLAS_OP_N, CUBLAS_OP_N, 1, alpha, zero);
    puts("Exact 16777217 scale above FP32 integer precision PASS");

    BLAS(cublasDestroy(f.handle));
    RT(cudaStreamDestroy(f.stream));
    RT(cudaFree(f.c_array));
    RT(cudaFree(f.b_array));
    RT(cudaFree(f.a_array));
    RT(cudaFree(f.scales));
    RT(cudaFree(f.dc));
    RT(cudaFree(f.db));
    RT(cudaFree(f.da));
    return 0;
}
