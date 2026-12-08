#include <cublasLt.h>
#include <cuda_runtime_api.h>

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

_Static_assert(sizeof(cublasLtMatrixTransformDescOpaque_t) == 64, "CUDA 12.9 transform ABI");

static void *
upload(const void *data, size_t bytes)
{
    void *device;
    RT(cudaMalloc(&device, bytes));
    if (data)
        RT(cudaMemcpy(device, data, bytes, cudaMemcpyHostToDevice));
    return device;
}

static cublasLtMatrixLayout_t
layout(cudaDataType dtype, uint64_t rows, uint64_t cols, int64_t ld,
       cublasLtOrder_t order, int32_t count, int64_t stride)
{
    cublasLtMatrixLayout_t desc;
    BLAS(cublasLtMatrixLayoutCreate(&desc, dtype, rows, cols, ld));
    BLAS(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_ORDER,
                                          &order, sizeof(order)));
    BLAS(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT,
                                          &count, sizeof(count)));
    BLAS(cublasLtMatrixLayoutSetAttribute(desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET,
                                          &stride, sizeof(stride)));
    return desc;
}

enum { M = 5, N = 3, LD_A = 6, LD_B = 7, LD_C = 9, STRIDE_B = 42, STRIDE_C = 54 };

static int a_value(int r, int c)
{
    return (r + 2 * c + 3) % 5 - 2;
}

static int b_value(int batch, int r, int c)
{
    return (3 * r + c + 2 * batch) % 5 - 2;
}

static void
verify_mixed(void *dc, float alpha, float beta, cudaStream_t stream)
{
    float actual[2 * STRIDE_C];
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(actual, dc, sizeof(actual), cudaMemcpyDeviceToHost));
    for (int batch = 0; batch < 2; ++batch) {
        for (int slot = 0; slot < STRIDE_C; ++slot) {
            const int row = slot / LD_C, col = slot % LD_C;
            const float expected = row < M && col < N
                ? alpha * a_value(row, col) + beta * b_value(batch, row, col)
                : 183.0f;
            REQUIRE(actual[batch * STRIDE_C + slot] == expected);
        }
    }
}

static void
test_mixed_graph(cublasLtHandle_t lt, cudaStream_t stream)
{
    const uint16_t f16[] = {0xc000, 0xbc00, 0, 0x3c00, 0x4000};
    const uint16_t bf16[] = {0xc000, 0xbf80, 0, 0x3f80, 0x4000};
    uint16_t a[LD_A * M] = {0}, b[2 * STRIDE_B] = {0};
    float c[2 * STRIDE_C];
    for (int row = 0; row < M; ++row)
        for (int col = 0; col < N; ++col) {
            a[row * LD_A + col] = f16[2 + a_value(row, col)];
            for (int batch = 0; batch < 2; ++batch)
                b[batch * STRIDE_B + row * LD_B + col] = bf16[2 + b_value(batch, row, col)];
        }
    for (int i = 0; i < 2 * STRIDE_C; ++i)
        c[i] = 183.0f;
    void *da = upload(a, sizeof(a));
    void *db = upload(b, sizeof(b));
    void *dc = upload(c, sizeof(c));
    float *scales = upload(NULL, 2 * sizeof(*scales));
    cublasLtMatrixTransformDescOpaque_t description;
    cublasLtMatrixLayout_t al = layout(CUDA_R_16F, N, M, LD_A, CUBLASLT_ORDER_COL, 1, 0);
    cublasLtMatrixLayout_t bl = layout(CUDA_R_16BF, M, N, LD_B, CUBLASLT_ORDER_ROW, 2, STRIDE_B);
    cublasLtMatrixLayout_t cl = layout(CUDA_R_32F, M, N, LD_C, CUBLASLT_ORDER_ROW, 2, STRIDE_C);

    BLAS(cublasLtMatrixTransformDescInit(&description, CUDA_R_32F));
    const cublasOperation_t transpose = CUBLAS_OP_T;
    BLAS(cublasLtMatrixTransformDescSetAttribute(&description, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
                                                 &transpose, sizeof(transpose)));
    cublasOperation_t returned = CUBLAS_OP_N;
    size_t returned_size = 0;
    BLAS(cublasLtMatrixTransformDescGetAttribute(&description, CUBLASLT_MATRIX_TRANSFORM_DESC_TRANSA,
                                                 &returned, sizeof(returned), &returned_size));
    REQUIRE(returned == transpose && returned_size == sizeof(returned));
    const float alpha = -2.0f, beta = 0.5f;
    BLAS(cublasLtMatrixTransform(lt, &description, &alpha, da, al, &beta, db, bl, dc, cl, stream));
    verify_mixed(dc, alpha, beta, stream);

    const cublasLtPointerMode_t device_mode = CUBLASLT_POINTER_MODE_DEVICE;
    BLAS(cublasLtMatrixTransformDescSetAttribute(&description, CUBLASLT_MATRIX_TRANSFORM_DESC_POINTER_MODE,
                                                 &device_mode, sizeof(device_mode)));
    cudaGraph_t graph;
    cudaGraphExec_t exec;
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    BLAS(cublasLtMatrixTransform(lt, &description, scales, da, al, scales + 1, db, bl, dc, cl, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    RT(cudaGraphInstantiateWithFlags(&exec, graph, 0));
    cudaStream_t producer;
    cudaEvent_t ready;
    float *host;
    RT(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    RT(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    RT(cudaMallocHost((void **)&host, 2 * sizeof(float)));

    for (int replay = 0; replay < 3; ++replay) {
        host[0] = (float)(replay - 1);
        host[1] = (float)(2 - replay);
        RT(cudaMemcpyAsync(scales, host, 2 * sizeof(float), cudaMemcpyHostToDevice, producer));
        RT(cudaEventRecord(ready, producer));
        RT(cudaStreamWaitEvent(stream, ready, 0));
        RT(cudaGraphLaunch(exec, stream));
        verify_mixed(dc, host[0], host[1], stream);
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(ready));
    RT(cudaStreamDestroy(producer));
    RT(cudaFreeHost(host));
    BLAS(cublasLtMatrixLayoutDestroy(al));
    BLAS(cublasLtMatrixLayoutDestroy(bl));
    BLAS(cublasLtMatrixLayoutDestroy(cl));
    RT(cudaFree(scales));
    RT(cudaFree(dc));
    RT(cudaFree(db));
    RT(cudaFree(da));
    puts("PASS cuBLASLt transform mixed FP16/BF16, transpose, padding and three event-ordered graph replays");
}

static size_t
packed_slot(cublasLtOrder_t order, size_t row, size_t col, size_t ld)
{
    const size_t base = (col >> 5) * ld;
    const size_t y = row & 31, x = col & 31;
    if (order == CUBLASLT_ORDER_COL32)
        return base + 32 * row + x;
    if (order == CUBLASLT_ORDER_COL32_2R_4R4) {
        const size_t group = 4 * ((y & 7) >> 1) + (y >> 3);
        return base + (row & ~(size_t)31) * 32 + group * 64 + (y & 1) * 32 + x;
    }
    return base + (row & ~(size_t)7) * 32 +
           ((row & 1) * 4 + (x >> 3)) * 32 +
           (x & 4) * 4 + ((row & 7) >> 1) * 4 + (x & 3);
}

static void
test_packed(cublasLtHandle_t lt, cudaStream_t stream)
{
    enum { R = 37, C = 35, COUNT = 2, COL_STRIDE = R * C, MAX_PACKED = 2 * (64 + 1) * 32 };
    const cublasLtOrder_t orders[] = {CUBLASLT_ORDER_COL32, CUBLASLT_ORDER_COL4_4R2_8C,
                                      CUBLASLT_ORDER_COL32_2R_4R4};
    const size_t tile_rows[] = {1, 8, 32};
    const char *names[] = {"COL32", "COL4_4R2_8C", "COL32_2R_4R4"};
    int8_t input[COUNT * COL_STRIDE], back[COUNT * COL_STRIDE];
    int32_t expected[COUNT * (MAX_PACKED + 32)], packed[COUNT * (MAX_PACKED + 32)];
    const int32_t multiplier = 16777217, zero = 0;
    for (int i = 0; i < COUNT * COL_STRIDE; ++i)
        input[i] = (int8_t)(i % 253 - 126);
    void *device_input = upload(input, sizeof(input));
    void *device_back = upload(NULL, sizeof(back));
    void *device_packed = upload(NULL, sizeof(packed));
    cublasLtMatrixTransformDesc_t desc;
    BLAS(cublasLtMatrixTransformDescCreate(&desc, CUDA_R_32I));
    cublasLtMatrixLayout_t linear = layout(CUDA_R_8I, R, C, R, CUBLASLT_ORDER_COL, COUNT, COL_STRIDE);

    for (size_t index = 0; index < sizeof(orders) / sizeof(orders[0]); ++index) {
        const size_t rows = ((R + tile_rows[index] - 1) / tile_rows[index]) * tile_rows[index];
        const size_t ld = 32 * (rows + 1), stride = 2 * ld + 32;
        cublasLtMatrixLayout_t swizzled = layout(CUDA_R_32I, R, C, (int64_t)ld,
                                                 orders[index], COUNT, (int64_t)stride);
        for (size_t i = 0; i < COUNT * stride; ++i)
            expected[i] = packed[i] = INT32_C(0x587123dd);
        RT(cudaMemcpy(device_packed, packed, COUNT * stride * sizeof(packed[0]), cudaMemcpyHostToDevice));
        BLAS(cublasLtMatrixTransform(lt, desc, &multiplier, device_input, linear, &zero,
                                     NULL, NULL, device_packed, swizzled, stream));
        RT(cudaStreamSynchronize(stream));
        RT(cudaMemcpy(packed, device_packed, COUNT * stride * sizeof(packed[0]), cudaMemcpyDeviceToHost));
        for (size_t batch = 0; batch < COUNT; ++batch)
            for (size_t col = 0; col < C; ++col)
                for (size_t row = 0; row < R; ++row)
                    expected[batch * stride + packed_slot(orders[index], row, col, ld)] =
                        (int32_t)((uint32_t)multiplier *
                                  (uint32_t)(int32_t)input[batch * COL_STRIDE + col * R + row]);
        REQUIRE(memcmp(packed, expected, COUNT * stride * sizeof(packed[0])) == 0);

        BLAS(cublasLtMatrixTransformDescSetAttribute(desc, CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE,
                                                     &(cudaDataType){CUDA_R_32F}, sizeof(cudaDataType)));
        const float inverse_scale = 1.0f / (float)multiplier;
        BLAS(cublasLtMatrixTransform(lt, desc, &inverse_scale, device_packed, swizzled, NULL,
                                     NULL, NULL, device_back, linear, stream));
        RT(cudaStreamSynchronize(stream));
        RT(cudaMemcpy(back, device_back, sizeof(back), cudaMemcpyDeviceToHost));
        REQUIRE(memcmp(back, input, sizeof(back)) == 0);
        BLAS(cublasLtMatrixTransformDescSetAttribute(desc, CUBLASLT_MATRIX_TRANSFORM_DESC_SCALE_TYPE,
                                                     &(cudaDataType){CUDA_R_32I}, sizeof(cudaDataType)));
        BLAS(cublasLtMatrixLayoutDestroy(swizzled));
        printf("PASS cuBLASLt transform %s tiled INT8/INT32 roundtrip with padding and batch guards\n",
               names[index]);
    }
    BLAS(cublasLtMatrixLayoutDestroy(linear));
    BLAS(cublasLtMatrixTransformDescDestroy(desc));
    RT(cudaFree(device_back));
    RT(cudaFree(device_packed));
    RT(cudaFree(device_input));
}

static void
test_rounding_and_overlap(cublasLtHandle_t lt, cudaStream_t stream)
{
    const double tie = 1.0 + 0x1p-8;
    const double input[] = {tie - 0x1p-30, tie, tie + 0x1p-30, -tie - 0x1p-30,
                            126.5, 127.5, -127.5, -129.0};
    const uint16_t bf16_expected[] = {0x3f80, 0x3f80, 0x3f81, 0xbf81};
    const int8_t int_expected[] = {1, 1, 1, -1, 126, 127, -128, -128};
    uint16_t bf16[8];
    int8_t ints[8];
    cublasLtMatrixTransformDescOpaque_t desc;
    BLAS(cublasLtMatrixTransformDescInit(&desc, CUDA_R_64F));
    cublasLtMatrixLayout_t a = layout(CUDA_R_64F, 2, 4, 2, CUBLASLT_ORDER_COL, 1, 0);
    cublasLtMatrixLayout_t b = layout(CUDA_R_16BF, 2, 4, 2, CUBLASLT_ORDER_COL, 1, 0);
    cublasLtMatrixLayout_t c = layout(CUDA_R_8I, 2, 4, 2, CUBLASLT_ORDER_COL, 1, 0);
    const double one = 1.0;
    void *data = upload(input, sizeof(input));
    void *output = upload(NULL, sizeof(bf16));
    BLAS(cublasLtMatrixTransform(lt, &desc, &one, data, a, NULL, NULL, NULL,
                                 output, b, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(bf16, output, sizeof(bf16), cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(bf16, bf16_expected, sizeof(bf16_expected)) == 0);
    BLAS(cublasLtMatrixTransform(lt, &desc, &one, data, a, NULL, NULL, NULL,
                                 output, c, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(ints, output, sizeof(ints), cudaMemcpyDeviceToHost));
    REQUIRE(memcmp(ints, int_expected, sizeof(ints)) == 0);

    const double two = 2.0;
    BLAS(cublasLtMatrixTransform(lt, &desc, &two, data, a, NULL, NULL, NULL,
                                 data, a, stream));
    cublasLtMatrixLayout_t alias = layout(CUDA_R_64F, 2, 4, 4, CUBLASLT_ORDER_ROW, 1, 0);
    BLAS_EXPECT(cublasLtMatrixTransform(lt, &desc, &two, data, a, NULL, NULL, NULL,
                                        data, alias, stream), CUBLAS_STATUS_INVALID_VALUE);
    RT(cudaStreamSynchronize(stream));
    double scaled[8];
    RT(cudaMemcpy(scaled, data, sizeof(scaled), cudaMemcpyDeviceToHost));
    for (int i = 0; i < 8; ++i)
        REQUIRE(scaled[i] == two * input[i]);

    BLAS(cublasLtMatrixLayoutDestroy(a));
    BLAS(cublasLtMatrixLayoutDestroy(b));
    BLAS(cublasLtMatrixLayoutDestroy(c));
    BLAS(cublasLtMatrixLayoutDestroy(alias));
    RT(cudaFree(data));
    RT(cudaFree(output));
    puts("PASS cuBLASLt transform FP64 rounding, INT8 saturation and in-place overlap checks");
}

static void
test_grid_stride(cublasLtHandle_t lt, cudaStream_t stream)
{
    const size_t columns = (size_t)65535 * 128 + 17;
    const int8_t guard = 63, input_value = 3, expected = -6;
    void *input = upload(NULL, columns + 2);
    void *output = upload(NULL, columns + 2);
    RT(cudaMemset(input, input_value, columns + 2));
    RT(cudaMemset(output, guard, columns + 2));

    cublasLtMatrixTransformDescOpaque_t desc;
    BLAS(cublasLtMatrixTransformDescInit(&desc, CUDA_R_32I));
    cublasLtMatrixLayout_t line = layout(CUDA_R_8I, 1, columns, 1, CUBLASLT_ORDER_COL, 1, 0);
    const int32_t scale = -2;
    BLAS(cublasLtMatrixTransform(lt, &desc, &scale, input, line, NULL, NULL, NULL,
                                 (int8_t *)output + 1, line, stream));
    RT(cudaStreamSynchronize(stream));
    int8_t *actual = malloc(columns + 2);
    REQUIRE(actual != NULL);
    RT(cudaMemcpy(actual, output, columns + 2, cudaMemcpyDeviceToHost));
    REQUIRE(actual[0] == guard && actual[columns + 1] == guard);
    for (size_t i = 1; i <= columns; ++i)
        REQUIRE(actual[i] == expected);
    free(actual);
    BLAS(cublasLtMatrixLayoutDestroy(line));
    RT(cudaFree(input));
    RT(cudaFree(output));
    puts("PASS cuBLASLt transform grid-stride tail beyond 65535 blocks");
}

int
main(void)
{
    cublasLtHandle_t lt;
    cudaStream_t stream;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS(cublasLtCreate(&lt));
    test_mixed_graph(lt, stream);
    test_packed(lt, stream);
    test_rounding_and_overlap(lt, stream);
    test_grid_stride(lt, stream);
    BLAS(cublasLtDestroy(lt));
    RT(cudaStreamDestroy(stream));
    return 0;
}
