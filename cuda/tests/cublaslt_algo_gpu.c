#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RT(call) do { \
    const cudaError_t rt_status = (call); \
    if (rt_status != cudaSuccess) { \
        fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(rt_status)); \
        exit(1); \
    } \
} while (0)
#define BLAS_EXPECT(call, expected) do { \
    const cublasStatus_t blas_status = (call); \
    if (blas_status != (expected)) { \
        fprintf(stderr, "%s: status %d, expected %d\n", #call, blas_status, (expected)); \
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

_Static_assert(sizeof(cublasLtMatmulAlgo_t) == 64, "CUDA 12.9 algorithm ABI");
_Static_assert(sizeof(cublasLtMatmulHeuristicResult_t) == 96, "CUDA 12.9 result ABI");
_Static_assert(offsetof(cublasLtMatmulHeuristicResult_t, workspaceSize) == 64,
               "CUDA 12.9 workspace offset");

enum { N = 4, ELEMENTS = N * N, INPUTS = ELEMENTS * 2 };

struct problem {
    cublasLtHandle_t handle;
    cublasLtMatmulDesc_t operation;
    cublasLtMatrixLayout_t input;
    cublasLtMatrixLayout_t output;
    void *a, *b, *d;
    cudaStream_t stream;
    bool integer;
};

static const int32_t alpha_i = 3, beta_i = -2;
static const float alpha_f = 3.0f, beta_f = -2.0f;

static cublasStatus_t
run_matmul(const struct problem *p, const cublasLtMatmulAlgo_t *algo)
{
    const void *alpha = p->integer ? (const void *)&alpha_i : &alpha_f;
    const void *beta = p->integer ? (const void *)&beta_i : &beta_f;
    return cublasLtMatmul(p->handle, p->operation,
                          alpha, p->a, p->input, p->b, p->input,
                          beta, p->d, p->output, p->d, p->output,
                          algo, NULL, 0, p->stream);
}

static void
check_caps(const cublasLtMatmulAlgo_t *algo, cudaDataType dtype, bool integer)
{
    uint32_t values[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    size_t bytes = 0;
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_TILE_IDS, NULL, 0, &bytes));
    REQUIRE(bytes == sizeof(values[0]));
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_TILE_IDS,
                                          values, sizeof(values), &bytes));
    REQUIRE(bytes == sizeof(values[0]) && values[0] == CUBLASLT_MATMUL_TILE_UNDEFINED &&
            values[1] == UINT32_MAX);
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_STAGES_IDS,
                                          values, sizeof(values), &bytes));
    REQUIRE(bytes == sizeof(values[0]) && values[0] == CUBLASLT_MATMUL_STAGES_UNDEFINED);
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES,
                                          values, sizeof(values[0]), &bytes));
    REQUIRE(values[0] == (dtype == CUDA_R_16F || dtype == CUDA_R_16BF ? 2u : 4u));
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_D_BYTES,
                                          values, sizeof(values[0]), NULL));
    REQUIRE(values[0] == 4u);
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_POINTER_MODE_MASK,
                                          values, sizeof(values[0]), NULL));
    const uint32_t extra = CUBLASLT_POINTER_MODE_MASK_DEVICE |
                           CUBLASLT_POINTER_MODE_MASK_DEVICE_VECTOR |
                           CUBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_ZERO |
                           CUBLASLT_POINTER_MODE_MASK_ALPHA_DEVICE_VECTOR_BETA_HOST;
    REQUIRE(values[0] == (CUBLASLT_POINTER_MODE_MASK_HOST | (integer ? extra : 0)));
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_CUSTOM_MEMORY_ORDER,
                                          values, sizeof(values[0]), NULL));
    REQUIRE(values[0] == (uint32_t)integer);
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                                          values, sizeof(values[0]), NULL));
    REQUIRE(values[0] == 0);
    uint64_t flags = 0;
    BLAS(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS,
                                          &flags, sizeof(flags), &bytes));
    REQUIRE(bytes == sizeof(flags));
    if (integer)
        REQUIRE(flags == (CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32I |
                          CUBLASLT_NUMERICAL_IMPL_FLAGS_INPUT_8I));
    else
        REQUIRE((flags & CUBLASLT_NUMERICAL_IMPL_FLAGS_ACCUMULATOR_32F) != 0);

    BLAS_EXPECT(cublasLtMatmulAlgoCapGetAttribute(algo, CUBLASLT_ALGO_CAP_MIN_ALIGNMENT_A_BYTES,
                                                 values, sizeof(values), NULL),
                CUBLAS_STATUS_INVALID_VALUE);
}

static void
verify_output(const struct problem *p, const int8_t input[INPUTS], bool calculated)
{
    union { int32_t i[ELEMENTS]; float f[ELEMENTS]; } result;
    RT(cudaStreamSynchronize(p->stream));
    RT(cudaMemcpy(&result, p->d, sizeof(result), cudaMemcpyDeviceToHost));
    for (int column = 0; column < N; ++column) {
        for (int row = 0; row < N; ++row) {
            int dot = 0;
            for (int inner = 0; inner < N; ++inner)
                dot += (int)input[row + inner * N] * input[ELEMENTS + inner + column * N];
            const int expected = calculated ? alpha_i * dot + beta_i * 13 : 13;
            const int index = row + column * N;
            if (p->integer)
                REQUIRE(result.i[index] == expected);
            else
                REQUIRE(result.f[index] == (float)expected);
        }
    }
}

static void
test_algorithm(cudaDataType dtype, cublasComputeType_t compute, const char *name)
{
    struct problem p = {.integer = dtype == CUDA_R_8I};
    const cudaDataType out = p.integer ? CUDA_R_32I : CUDA_R_32F;
    int ids[2] = {-1, -1};
    int count = -1;
    RT(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
    BLAS(cublasLtCreate(&p.handle));
    BLAS(cublasLtMatmulAlgoGetIds(p.handle, compute, out, dtype, dtype, out, out,
                                  2, ids, &count));
    REQUIRE(count == 1 && ids[0] >= 0 && ids[1] == -1);
    cublasLtMatmulAlgo_t original;
    BLAS(cublasLtMatmulAlgoInit(p.handle, compute, out, dtype, dtype, out, out,
                               ids[0], &original));
    check_caps(&original, dtype, p.integer);

    int32_t id = -1;
    BLAS(cublasLtMatmulAlgoConfigGetAttribute(&original, CUBLASLT_ALGO_CONFIG_ID,
                                             &id, sizeof(id), NULL));
    REQUIRE(id == ids[0]);
    cublasLtMatmulAlgo_t tuning = original;
    BLAS_EXPECT(cublasLtMatmulAlgoConfigSetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_ID,
                                                     &id, sizeof(id)),
                CUBLAS_STATUS_INVALID_VALUE);
    REQUIRE(memcmp(&tuning, &original, sizeof(tuning)) == 0);

    int32_t splits = 2;
    BLAS(cublasLtMatmulAlgoConfigSetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                             &splits, sizeof(splits)));
    splits = 0;
    BLAS(cublasLtMatmulAlgoConfigGetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                             &splits, sizeof(splits), NULL));
    REQUIRE(splits == 2);
    uint16_t cluster = 0;
    size_t size = 0;
    BLAS(cublasLtMatmulAlgoConfigGetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
                                             NULL, 0, &size));
    REQUIRE(size == sizeof(cluster));
    BLAS(cublasLtMatmulAlgoConfigSetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID,
                                             &cluster, sizeof(cluster)));

    BLAS(cublasLtMatmulDescCreate(&p.operation, compute, out));
    BLAS(cublasLtMatrixLayoutCreate(&p.input, dtype, N, N, N));
    BLAS(cublasLtMatrixLayoutCreate(&p.output, out, N, N, N));
    cublasLtMatmulHeuristicResult_t result = {.algo = original};
    BLAS(cublasLtMatmulAlgoCheck(p.handle, p.operation, p.input, p.input, p.output,
                                 p.output, &result.algo, &result));
    REQUIRE(result.workspaceSize == 0 && result.wavesCount > 0 &&
            result.state == CUBLAS_STATUS_SUCCESS &&
            memcmp(&result.algo, &original, sizeof(original)) == 0);
    BLAS_EXPECT(cublasLtMatmulAlgoCheck(p.handle, p.operation, p.input, p.input, p.output,
                                        p.output, &tuning, &result),
                CUBLAS_STATUS_NOT_SUPPORTED);

    cublasLtMatmulPreference_t preference;
    cublasLtMatmulHeuristicResult_t heuristic;
    BLAS(cublasLtMatmulPreferenceCreate(&preference));
    BLAS(cublasLtMatmulAlgoGetHeuristic(p.handle, p.operation, p.input, p.input, p.output,
                                        p.output, preference, 1, &heuristic, &count));
    REQUIRE(count == 1 && heuristic.state == CUBLAS_STATUS_SUCCESS &&
            heuristic.wavesCount == result.wavesCount &&
            memcmp(&heuristic.algo, &original, sizeof(original)) == 0);
    BLAS(cublasLtMatmulPreferenceDestroy(preference));

    if (dtype == CUDA_R_16F) {
        cublasLtMatmulAlgo_t different_types;
        BLAS(cublasLtMatmulAlgoInit(p.handle, compute, out, CUDA_R_32F, CUDA_R_32F,
                                   out, out, ids[0], &different_types));
        BLAS_EXPECT(cublasLtMatmulAlgoCheck(p.handle, p.operation, p.input, p.input,
                                            p.output, p.output, &different_types, &result),
                    CUBLAS_STATUS_INVALID_VALUE);
    }

    int8_t reference[INPUTS];
    float floats[INPUTS];
    uint16_t narrow[INPUTS];
    const uint16_t half[] = {0xc000, 0xbc00, 0, 0x3c00, 0x4000};
    const uint16_t bf16[] = {0xc000, 0xbf80, 0, 0x3f80, 0x4000};
    for (int i = 0; i < INPUTS; ++i) {
        const int index = (i * 7 + i / N) % 5;
        reference[i] = (int8_t)(index - 2);
        floats[i] = (float)reference[i];
        narrow[i] = dtype == CUDA_R_16F ? half[index] : bf16[index];
    }
    const void *input = dtype == CUDA_R_32F ? (const void *)floats : narrow;
    size_t bytes = dtype == CUDA_R_32F ? sizeof(floats) / 2 : sizeof(narrow) / 2;
    if (p.integer) {
        input = reference;
        bytes = sizeof(reference) / 2;
    }
    RT(cudaMalloc(&p.a, bytes));
    RT(cudaMalloc(&p.b, bytes));
    RT(cudaMalloc(&p.d, ELEMENTS * sizeof(int32_t)));
    RT(cudaMemcpy(p.a, input, bytes, cudaMemcpyHostToDevice));
    RT(cudaMemcpy(p.b, (const uint8_t *)input + bytes, bytes, cudaMemcpyHostToDevice));

    int32_t initial_i[ELEMENTS];
    float initial_f[ELEMENTS];
    for (int i = 0; i < ELEMENTS; ++i) {
        initial_i[i] = 13;
        initial_f[i] = 13.0f;
    }
    const void *initial = p.integer ? (const void *)initial_i : initial_f;
    RT(cudaMemcpy(p.d, initial, sizeof(initial_i), cudaMemcpyHostToDevice));
    BLAS_EXPECT(run_matmul(&p, &tuning), CUBLAS_STATUS_NOT_SUPPORTED);
    verify_output(&p, reference, false);
    splits = 1;
    BLAS(cublasLtMatmulAlgoConfigSetAttribute(&tuning, CUBLASLT_ALGO_CONFIG_SPLITK_NUM,
                                             &splits, sizeof(splits)));
    BLAS(cublasLtMatmulAlgoCheck(p.handle, p.operation, p.input, p.input, p.output,
                                 p.output, &tuning, &result));

    unsigned char serialized[sizeof(tuning)];
    cublasLtMatmulAlgo_t restored;
    memcpy(serialized, &tuning, sizeof(serialized));
    memcpy(&restored, serialized, sizeof(restored));
    BLAS(run_matmul(&p, &restored));
    verify_output(&p, reference, true);

    /* Older SDK releases serialized just the magic and kernel ID. */
    cublasLtMatmulAlgo_t legacy = {0};
    memcpy(&legacy, &restored, 2 * sizeof(uint64_t));
    RT(cudaMemcpy(p.d, initial, sizeof(initial_i), cudaMemcpyHostToDevice));
    BLAS(run_matmul(&p, &legacy));
    verify_output(&p, reference, true);

    count = -1;
    const int initialized_id = ids[0];
    BLAS(cublasLtMatmulAlgoGetIds(p.handle, compute, out, dtype, CUDA_C_32F, out, out,
                                  2, ids, &count));
    REQUIRE(count == 0 && ids[0] == initialized_id);
    BLAS_EXPECT(cublasLtMatmulAlgoGetIds(p.handle, compute, out, dtype, dtype, out, out,
                                         0, ids, &count), CUBLAS_STATUS_INVALID_VALUE);
    REQUIRE(count == 0);
    BLAS(cublasLtMatrixLayoutDestroy(p.output));
    BLAS(cublasLtMatrixLayoutDestroy(p.input));
    BLAS(cublasLtMatmulDescDestroy(p.operation));
    BLAS(cublasLtDestroy(p.handle));
    RT(cudaStreamDestroy(p.stream));
    RT(cudaFree(p.d));
    RT(cudaFree(p.b));
    RT(cudaFree(p.a));
    printf("PASS cuBLASLt %s algorithm discovery, config, check and serialized GPU launch\n", name);
}

int
main(void)
{
    test_algorithm(CUDA_R_32F, CUBLAS_COMPUTE_32F, "FP32");
    test_algorithm(CUDA_R_16F, CUBLAS_COMPUTE_32F, "FP16/F32");
    test_algorithm(CUDA_R_16BF, CUBLAS_COMPUTE_32F, "BF16/F32");
    test_algorithm(CUDA_R_8I, CUBLAS_COMPUTE_32I, "INT8/INT32");
    test_algorithm(CUDA_R_8I, CUBLAS_COMPUTE_32I_PEDANTIC, "INT8/INT32 pedantic");
    return 0;
}
