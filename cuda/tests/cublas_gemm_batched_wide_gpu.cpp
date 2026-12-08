#include <cublas_v2.h>
#include <cuda.h>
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

#define STATUS(expr, expected) do { \
    const int actual_status = (expr); \
    if (actual_status != (expected)) { \
        fprintf(stderr, "line %d: %s returned %d, expected %d\n", \
                __LINE__, #expr, actual_status, (int)(expected)); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

#define CUDA(expr) STATUS(expr, cudaSuccess)
#define DRIVER(expr) STATUS(expr, CUDA_SUCCESS)
#define BLAS(expr) STATUS(expr, CUBLAS_STATUS_SUCCESS)

enum { BATCH = 3, STRIDE = 64, M = 5, N = 3, K = 4, LDA = 8, LDB = 8, LDC = 8 };

struct value {
    double real;
    double imag;
};

struct format {
    const char *name;
    cudaDataType input, output, scale;
    cublasComputeType_t compute;
    bool typed;
};

static const struct format cases[] = {
    {"FP32", CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, true},
    {"FP64", CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F, true},
    {"complex32", CUDA_C_32F, CUDA_C_32F, CUDA_C_32F, CUBLAS_COMPUTE_32F, true},
    {"complex64", CUDA_C_64F, CUDA_C_64F, CUDA_C_64F, CUBLAS_COMPUTE_64F, true},
    {"half-scale FP16", CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F, true},
    {"pedantic FP16", CUDA_R_16F, CUDA_R_16F, CUDA_R_16F, CUBLAS_COMPUTE_16F_PEDANTIC, false},
    {"FP16 to FP16", CUDA_R_16F, CUDA_R_16F, CUDA_R_32F, CUBLAS_COMPUTE_32F, false},
    {"FP16 to FP32", CUDA_R_16F, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_PEDANTIC, false},
    {"BF16 to BF16", CUDA_R_16BF, CUDA_R_16BF, CUDA_R_32F, CUBLAS_COMPUTE_32F_PEDANTIC, false},
    {"BF16 to FP32", CUDA_R_16BF, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, false},
    {"INT8 to FP32", CUDA_R_8I, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F, false},
    {"complex INT8 to complex32", CUDA_C_8I, CUDA_C_32F, CUDA_C_32F, CUBLAS_COMPUTE_32F, false},
    {"INT8 to INT32", CUDA_R_8I, CUDA_R_32I, CUDA_R_32I, CUBLAS_COMPUTE_32I_PEDANTIC, false},
    {"pedantic FP64", CUDA_R_64F, CUDA_R_64F, CUDA_R_64F, CUBLAS_COMPUTE_64F_PEDANTIC, false},
    {"pedantic complex64", CUDA_C_64F, CUDA_C_64F, CUDA_C_64F, CUBLAS_COMPUTE_64F_PEDANTIC, false},
    {"fast TF32 complex32", CUDA_C_32F, CUDA_C_32F, CUDA_C_32F, CUBLAS_COMPUTE_32F_FAST_TF32, false},
    {"fast half FP32", CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_FAST_16F, false},
    {"emulation option FP32", CUDA_R_32F, CUDA_R_32F, CUDA_R_32F, CUBLAS_COMPUTE_32F_EMULATED_16BFX9, false},
};

static cudaDataType
component_type(cudaDataType type)
{
    switch (type) {
    case CUDA_C_8I: return CUDA_R_8I;
    case CUDA_C_32F: return CUDA_R_32F;
    case CUDA_C_64F: return CUDA_R_64F;
    default: return type;
    }
}

static size_t
element_bytes(cudaDataType type)
{
    switch (type) {
    case CUDA_R_8I: return 1;
    case CUDA_C_8I: case CUDA_R_16F: case CUDA_R_16BF: return 2;
    case CUDA_R_32F: case CUDA_R_32I: return 4;
    case CUDA_C_32F: case CUDA_R_64F: return 8;
    case CUDA_C_64F: return 16;
    default: abort();
    }
}

static void
write_component(void *at, cudaDataType type, double value)
{
    switch (type) {
    case CUDA_R_8I: {
        const int8_t v = (int8_t)value;
        memcpy(at, &v, sizeof(v));
        break;
    }
    case CUDA_R_32I: {
        const int32_t v = (int32_t)value;
        memcpy(at, &v, sizeof(v));
        break;
    }
    case CUDA_R_16F: {
        const _Float16 v = (_Float16)value;
        memcpy(at, &v, sizeof(v));
        break;
    }
    case CUDA_R_16BF: {
        const float v = (float)value;
        uint32_t bits;
        memcpy(&bits, &v, sizeof(bits));
        if (!isnan(v))
            bits += UINT32_C(0x7fff) + ((bits >> 16) & 1u);
        const uint16_t high = (uint16_t)(bits >> 16);
        memcpy(at, &high, sizeof(high));
        break;
    }
    case CUDA_R_32F: {
        const float v = (float)value;
        memcpy(at, &v, sizeof(v));
        break;
    }
    case CUDA_R_64F:
        memcpy(at, &value, sizeof(value));
        break;
    default: abort();
    }
}

static double
read_component(const void *at, cudaDataType type)
{
    switch (type) {
    case CUDA_R_8I: {
        int8_t v;
        memcpy(&v, at, sizeof(v));
        return v;
    }
    case CUDA_R_32I: {
        int32_t v;
        memcpy(&v, at, sizeof(v));
        return v;
    }
    case CUDA_R_16F: {
        _Float16 v;
        memcpy(&v, at, sizeof(v));
        return v;
    }
    case CUDA_R_16BF: {
        uint16_t high;
        memcpy(&high, at, sizeof(high));
        const uint32_t bits = (uint32_t)high << 16;
        float v;
        memcpy(&v, &bits, sizeof(v));
        return v;
    }
    case CUDA_R_32F: {
        float v;
        memcpy(&v, at, sizeof(v));
        return v;
    }
    case CUDA_R_64F: {
        double v;
        memcpy(&v, at, sizeof(v));
        return v;
    }
    default: abort();
    }
}

static void
write_value(void *buffer, cudaDataType type, size_t index, struct value value)
{
    const cudaDataType component = component_type(type);
    char *at = (char *)buffer + index * element_bytes(type);
    write_component(at, component, value.real);
    if (component != type)
        write_component(at + element_bytes(component), component, value.imag);
}

static struct value
read_value(const void *buffer, cudaDataType type, size_t index)
{
    const cudaDataType component = component_type(type);
    const char *at = (const char *)buffer + index * element_bytes(type);
    const double imag = component == type ? 0 : read_component(at + element_bytes(component), component);
    return {read_component(at, component), imag};
}

static struct value
mul(struct value a, struct value b)
{
    return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
}

static struct value
add(struct value a, struct value b)
{
    return {a.real + b.real, a.imag + b.imag};
}

static void *
upload(const void *host, size_t bytes)
{
    void *device;
    CUDA(cudaMalloc(&device, bytes));
    CUDA(cudaMemcpy(device, host, bytes, cudaMemcpyHostToDevice));
    return device;
}

struct invocation {
    int64_t m, n, k, lda, ldb, ldc, batch;
    cublasOperation_t op_a, op_b;
    const void *alpha, *beta;
    const void *a_array, *b_array;
    void *c_array;
    bool wide;
};

template <typename T, typename Narrow, typename Wide>
static cublasStatus_t
submit_typed(cublasHandle_t handle, const invocation *p, Narrow narrow, Wide wide)
{
    const auto *alpha = static_cast<const T *>(p->alpha);
    const auto *beta = static_cast<const T *>(p->beta);
    const auto *a = static_cast<const T *const *>(p->a_array);
    const auto *b = static_cast<const T *const *>(p->b_array);
    const auto *c = static_cast<T *const *>(p->c_array);
    if (p->wide)
        return wide(handle, p->op_a, p->op_b, p->m, p->n, p->k, alpha,
                    a, p->lda, b, p->ldb, beta, c, p->ldc, p->batch);
    return narrow(handle, p->op_a, p->op_b, (int)p->m, (int)p->n, (int)p->k, alpha,
                  a, (int)p->lda, b, (int)p->ldb, beta, c, (int)p->ldc, (int)p->batch);
}

static cublasStatus_t
submit(cublasHandle_t handle, const struct format *format, const struct invocation *p)
{
    if (!format->typed) {
        const auto *a = static_cast<const void *const *>(p->a_array);
        const auto *b = static_cast<const void *const *>(p->b_array);
        const auto *c = static_cast<void *const *>(p->c_array);
        if (p->wide)
            return cublasGemmBatchedEx_64(handle, p->op_a, p->op_b, p->m, p->n, p->k,
                p->alpha, a, format->input, p->lda,
                b, format->input, p->ldb, p->beta,
                c, format->output, p->ldc, p->batch, format->compute, CUBLAS_GEMM_DEFAULT);
        return cublasGemmBatchedEx(handle, p->op_a, p->op_b, (int)p->m, (int)p->n, (int)p->k,
            p->alpha, a, format->input, (int)p->lda,
            b, format->input, (int)p->ldb, p->beta,
            c, format->output, (int)p->ldc, (int)p->batch, format->compute, CUBLAS_GEMM_DEFAULT);
    }

    switch (format->input) {
    case CUDA_R_16F:
        return submit_typed<__half>(handle, p, cublasHgemmBatched, cublasHgemmBatched_64);
    case CUDA_R_32F:
        return submit_typed<float>(handle, p, cublasSgemmBatched, cublasSgemmBatched_64);
    case CUDA_R_64F:
        return submit_typed<double>(handle, p, cublasDgemmBatched, cublasDgemmBatched_64);
    case CUDA_C_32F:
        return submit_typed<cuComplex>(handle, p, cublasCgemmBatched, cublasCgemmBatched_64);
    case CUDA_C_64F:
        return submit_typed<cuDoubleComplex>(handle, p, cublasZgemmBatched, cublasZgemmBatched_64);
    default: abort();
    }
}

template <typename T, typename Direct, typename Direct64, typename Strided, typename Strided64>
static cublasStatus_t
submit_linear_typed(cublasHandle_t handle, const invocation &p,
                    const void *a, const void *b, void *c,
                    long long stride_a, long long stride_b, long long stride_c,
                    bool strided, Direct direct, Direct64 direct64, Strided batch, Strided64 batch64)
{
    const auto *alpha = static_cast<const T *>(p.alpha);
    const auto *beta = static_cast<const T *>(p.beta);
    const auto *matrix_a = static_cast<const T *>(a);
    const auto *matrix_b = static_cast<const T *>(b);
    auto *matrix_c = static_cast<T *>(c);
    if (strided) {
        if (p.wide)
            return batch64(handle, p.op_a, p.op_b, p.m, p.n, p.k, alpha,
                           matrix_a, p.lda, stride_a, matrix_b, p.ldb, stride_b, beta,
                           matrix_c, p.ldc, stride_c, p.batch);
        return batch(handle, p.op_a, p.op_b, (int)p.m, (int)p.n, (int)p.k, alpha,
                     matrix_a, (int)p.lda, stride_a, matrix_b, (int)p.ldb, stride_b, beta,
                     matrix_c, (int)p.ldc, stride_c, (int)p.batch);
    }
    if (p.wide)
        return direct64(handle, p.op_a, p.op_b, p.m, p.n, p.k, alpha,
                        matrix_a, p.lda, matrix_b, p.ldb, beta, matrix_c, p.ldc);
    return direct(handle, p.op_a, p.op_b, (int)p.m, (int)p.n, (int)p.k, alpha,
                  matrix_a, (int)p.lda, matrix_b, (int)p.ldb, beta, matrix_c, (int)p.ldc);
}

static cublasStatus_t
submit_linear(cublasHandle_t handle, const format &fmt, const invocation &p,
              const void *a, const void *b, void *c, bool strided)
{
    const long long stride_a = -STRIDE;
    const long long stride_b = STRIDE;
    const long long stride_c = STRIDE;
    if (!fmt.typed) {
        if (strided && p.wide)
            return cublasGemmStridedBatchedEx_64(handle, p.op_a, p.op_b, p.m, p.n, p.k,
                p.alpha, a, fmt.input, p.lda, stride_a, b, fmt.input, p.ldb, stride_b,
                p.beta, c, fmt.output, p.ldc, stride_c, p.batch,
                fmt.compute, CUBLAS_GEMM_DEFAULT);
        if (strided)
            return cublasGemmStridedBatchedEx(handle, p.op_a, p.op_b, (int)p.m, (int)p.n,
                (int)p.k, p.alpha, a, fmt.input, (int)p.lda, stride_a,
                b, fmt.input, (int)p.ldb, stride_b, p.beta, c, fmt.output, (int)p.ldc,
                stride_c, (int)p.batch, fmt.compute, CUBLAS_GEMM_DEFAULT);
        if (p.wide)
            return cublasGemmEx_64(handle, p.op_a, p.op_b, p.m, p.n, p.k,
                p.alpha, a, fmt.input, p.lda, b, fmt.input, p.ldb,
                p.beta, c, fmt.output, p.ldc, fmt.compute, CUBLAS_GEMM_DEFAULT);
        return cublasGemmEx(handle, p.op_a, p.op_b, (int)p.m, (int)p.n, (int)p.k,
            p.alpha, a, fmt.input, (int)p.lda, b, fmt.input, (int)p.ldb,
            p.beta, c, fmt.output, (int)p.ldc, fmt.compute, CUBLAS_GEMM_DEFAULT);
    }

#define TEST_LINEAR(type, name) \
    submit_linear_typed<type>(handle, p, a, b, c, stride_a, stride_b, stride_c, strided, \
                              name, name##_64, name##StridedBatched, name##StridedBatched_64)
    switch (fmt.input) {
    case CUDA_R_16F: return TEST_LINEAR(__half, cublasHgemm);
    case CUDA_R_32F: return TEST_LINEAR(float, cublasSgemm);
    case CUDA_R_64F: return TEST_LINEAR(double, cublasDgemm);
    case CUDA_C_32F: return TEST_LINEAR(cuComplex, cublasCgemm);
    case CUDA_C_64F: return TEST_LINEAR(cuDoubleComplex, cublasZgemm);
    default: abort();
    }
#undef TEST_LINEAR
}

static void
check_outputs(const struct format *format, const void *a, const void *b,
              const void *c, const void *initial, struct value alpha, struct value beta,
              const int a_order[BATCH])
{
    auto *reference = static_cast<unsigned char *>(malloc(BATCH * STRIDE * element_bytes(format->output)));
    CHECK(reference);
    memcpy(reference, initial, BATCH * STRIDE * element_bytes(format->output));
    for (int batch = 0; batch < BATCH; ++batch) {
        for (int col = 0; col < N; ++col) {
            for (int row = 0; row < M; ++row) {
                struct value sum{};
                for (int inner = 0; inner < K; ++inner) {
                    struct value av = read_value(a, format->input,
                        a_order[batch] * STRIDE + inner + row * LDA);
                    av.imag = -av.imag;
                    const struct value bv = read_value(b, format->input,
                        batch * STRIDE + col + inner * LDB);
                    sum = add(sum, mul(av, bv));
                }
                const size_t ci = batch * STRIDE + row + col * LDC;
                const struct value initial_c = read_value(initial, format->output, ci);
                write_value(reference, format->output, ci, add(mul(alpha, sum), mul(beta, initial_c)));
            }
        }
    }
    for (size_t i = 0; i < BATCH * STRIDE; ++i) {
        const struct value expected = read_value(reference, format->output, i);
        const struct value actual = read_value(c, format->output, i);
        if (actual.real != expected.real || actual.imag != expected.imag) {
            fprintf(stderr, "%s C[%zu]: (%.17g, %.17g) != (%.17g, %.17g)\n", format->name, i,
                    actual.real, actual.imag, expected.real, expected.imag);
            exit(EXIT_FAILURE);
        }
    }
    free(reference);
}

static void
run_format(cublasHandle_t handle, cudaStream_t stream, const struct format *format,
           bool replay)
{
    const size_t input_slot = STRIDE * element_bytes(format->input);
    const size_t output_slot = STRIDE * element_bytes(format->output);
    const size_t scale_size = element_bytes(format->scale);
    unsigned char a[BATCH * STRIDE * 16], b[sizeof(a)];
    unsigned char c[sizeof(a)], initial[sizeof(a)];
    unsigned char alpha[16], beta[16];
    const bool integer_input = component_type(format->input) == CUDA_R_8I;
    const double unit = integer_input ? 1.0 : 0.25;
    const double extra = component_type(format->input) == CUDA_R_64F ? 0x1p-40 : 0;
    for (int i = 0; i < BATCH * STRIDE; ++i) {
        write_value(a, format->input, i, {(i % 13 - 6) * unit + extra, (i % 7 - 3) * unit});
        write_value(b, format->input, i, {(i % 11 - 5) * unit, (i % 5 - 2) * unit});
        write_value(initial, format->output, i, {i % 13 - 6.0, i % 7 - 3.0});
    }
    const struct value alpha_input = {1, -0.5};
    const struct value beta_input = {-1, 0.25};
    write_value(alpha, format->scale, 0, alpha_input);
    write_value(beta, format->scale, 0, beta_input);
    const struct value host_alpha = read_value(alpha, format->scale, 0);
    const struct value host_beta = read_value(beta, format->scale, 0);

    auto *a_storage = static_cast<char *>(upload(a, BATCH * input_slot));
    auto *b_storage = static_cast<char *>(upload(b, BATCH * input_slot));
    auto *c_storage = static_cast<char *>(upload(initial, BATCH * output_slot));
    int a_order[BATCH] = {2, 0, 1};
    const int reversed_a[BATCH] = {2, 1, 0};
    const void *a_entries[BATCH], *b_entries[BATCH];
    void *c_entries[BATCH];
    for (int i = 0; i < BATCH; ++i) {
        a_entries[i] = a_storage + a_order[i] * input_slot;
        b_entries[i] = b_storage + i * input_slot;
        c_entries[i] = c_storage + i * output_slot;
    }
    void *a_array = upload(a_entries, sizeof(a_entries));
    void *b_array = upload(b_entries, sizeof(b_entries));
    void *c_array = upload(c_entries, sizeof(c_entries));
    void *device_alpha = upload(alpha, scale_size);
    void *device_beta = upload(beta, scale_size);

    struct invocation call = {
        .m = M, .n = N, .k = K, .lda = LDA, .ldb = LDB, .ldc = LDC, .batch = BATCH,
        .op_a = CUBLAS_OP_C, .op_b = CUBLAS_OP_T,
        .a_array = a_array, .b_array = b_array, .c_array = c_array,
    };
    for (int device = 0; device < 2; ++device) {
        BLAS(cublasSetPointerMode(handle, device ? CUBLAS_POINTER_MODE_DEVICE : CUBLAS_POINTER_MODE_HOST));
        call.alpha = device ? device_alpha : alpha;
        call.beta = device ? device_beta : beta;
        call.wide = device;
        CUDA(cudaMemcpy(c_storage, initial, BATCH * output_slot, cudaMemcpyHostToDevice));
        BLAS(submit(handle, format, &call));
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(c, c_storage, BATCH * output_slot, cudaMemcpyDeviceToHost));
        check_outputs(format, a, b, c, initial, host_alpha, host_beta, a_order);

        CUDA(cudaMemcpy(c_storage, initial, BATCH * output_slot, cudaMemcpyHostToDevice));
        BLAS(submit_linear(handle, *format, call, a_entries[0], b_storage, c_storage, true));
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(c, c_storage, BATCH * output_slot, cudaMemcpyDeviceToHost));
        check_outputs(format, a, b, c, initial, host_alpha, host_beta, reversed_a);

        CUDA(cudaMemcpy(c_storage, initial, BATCH * output_slot, cudaMemcpyHostToDevice));
        for (int i = 0; i < BATCH; ++i)
            BLAS(submit_linear(handle, *format, call, a_entries[i], b_entries[i], c_entries[i], false));
        CUDA(cudaStreamSynchronize(stream));
        CUDA(cudaMemcpy(c, c_storage, BATCH * output_slot, cudaMemcpyDeviceToHost));
        check_outputs(format, a, b, c, initial, host_alpha, host_beta, a_order);
    }

    if (replay) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        cudaEvent_t ready;
        cudaStream_t producer;
        struct update { void *a; unsigned char alpha[16]; } *update;
        CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
        CUDA(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        CUDA(cudaMallocHost((void **)&update, sizeof(*update)));
        CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        BLAS(submit(handle, format, &call));
        CUDA(cudaStreamEndCapture(stream, &graph));
        CUDA(cudaGraphInstantiateWithFlags(&exec, graph, 0));

        for (int i = 0; i < 2; ++i) {
            const struct value scale = i == 0 ? value{0.0, 1.25} : value{};
            a_order[0] = 1;
            update->a = i == 0 ? a_storage + input_slot : NULL;
            write_value(update->alpha, format->scale, 0, scale);
            CUDA(cudaMemcpyAsync(a_array, &update->a, sizeof(update->a), cudaMemcpyHostToDevice, producer));
            CUDA(cudaMemcpyAsync(device_alpha, update->alpha, scale_size, cudaMemcpyHostToDevice, producer));
            CUDA(cudaEventRecord(ready, producer));
            CUDA(cudaStreamWaitEvent(stream, ready, 0));
            CUDA(cudaMemcpyAsync(c_storage, initial, BATCH * output_slot, cudaMemcpyHostToDevice, stream));
            CUDA(cudaGraphLaunch(exec, stream));
            CUDA(cudaStreamSynchronize(stream));
            CUDA(cudaMemcpy(c, c_storage, BATCH * output_slot, cudaMemcpyDeviceToHost));
            check_outputs(format, a, b, c, initial, scale, host_beta, a_order);
        }

        CUDA(cudaFreeHost(update));
        CUDA(cudaGraphExecDestroy(exec));
        CUDA(cudaGraphDestroy(graph));
        CUDA(cudaEventDestroy(ready));
        CUDA(cudaStreamDestroy(producer));
    }

    BLAS(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
    CUDA(cudaFree(device_beta));
    CUDA(cudaFree(device_alpha));
    CUDA(cudaFree(c_array));
    CUDA(cudaFree(b_array));
    CUDA(cudaFree(a_array));
    CUDA(cudaFree(c_storage));
    CUDA(cudaFree(b_storage));
    CUDA(cudaFree(a_storage));
    printf("PASS pointer-array %s, 32-bit host and 64-bit device scalars%s\n",
           format->name, replay ? ", two event-ordered graph replays" : "");
    printf("PASS direct and strided %s, 32-bit host and 64-bit device scalars\n", format->name);
}

static void
run_large_leading_dimensions(cublasHandle_t handle, cudaStream_t stream)
{
    const int64_t huge = INT64_C(1) << 32;
    const float a = 2, b = 3, alpha = 4, beta = 0, poison = NAN;
    const void *da = upload(&a, sizeof(a)), *db = upload(&b, sizeof(b));
    void *dc = upload(&poison, sizeof(poison));
    const void *aa = upload(&da, sizeof(da)), *ab = upload(&db, sizeof(db));
    void *ac = upload(&dc, sizeof(dc));
    struct invocation call = {
        .m = 1, .n = 1, .k = 1, .lda = huge, .ldb = huge, .ldc = huge, .batch = 1,
        .op_a = CUBLAS_OP_N, .op_b = CUBLAS_OP_N,
        .alpha = &alpha, .beta = &beta, .a_array = aa, .b_array = ab, .c_array = ac, .wide = true,
    };
    struct format fp32 = cases[0];
    BLAS(submit(handle, &fp32, &call));
    CUDA(cudaStreamSynchronize(stream));
    float value;
    CUDA(cudaMemcpy(&value, dc, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(value == 24);

    CUDA(cudaMemcpy(dc, &poison, sizeof(poison), cudaMemcpyHostToDevice));
    BLAS(cublasSgemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1, &alpha,
            da, CUDA_R_32F, huge, db, CUDA_R_32F, huge, &beta, dc, CUDA_R_32F, huge));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&value, dc, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(value == 24);

    fp32.typed = false;
    call.batch = INT64_MAX;
    STATUS(submit(handle, &fp32, &call), CUBLAS_STATUS_INVALID_VALUE);
    call.batch = 1;
    const float zero = 0;
    call.k = huge;
    call.alpha = &zero;
    call.beta = &b;
    call.a_array = NULL;
    call.b_array = NULL;
    BLAS(submit(handle, &fp32, &call));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&value, dc, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(value == 72);

    /* The installed legacy tiled image must never read a NULL pointer table. */
    call.wide = false;
    call.lda = call.ldb = call.ldc = 1;
    call.k = 1;
    BLAS(submit(handle, &fp32, &call));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&value, dc, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(value == 216);
    call.k = 0;
    call.alpha = &poison;
    BLAS(submit(handle, &fp32, &call));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&value, dc, sizeof(value), cudaMemcpyDeviceToHost));
    CHECK(value == 648);

    CUDA(cudaFree(ac));
    CUDA(cudaFree((void *)ab));
    CUDA(cudaFree((void *)aa));
    CUDA(cudaFree(dc));
    CUDA(cudaFree((void *)db));
    CUDA(cudaFree((void *)da));
    puts("PASS 64-bit leading dimensions, large K, table overflow and skipped input tables");
}

static void
run_half_precision_mode(cublasHandle_t handle, cudaStream_t stream)
{
    const _Float16 a[] = {2048, 1, 1}, b[] = {1, 1, 1};
    const _Float16 alpha = 1, beta = 0;
    const void *da = upload(a, sizeof(a)), *db = upload(b, sizeof(b));
    void *dc = upload(&beta, sizeof(beta));
    const void *aa = upload(&da, sizeof(da)), *ab = upload(&db, sizeof(db));
    void *ac = upload(&dc, sizeof(dc));
    const struct invocation call = {
        .m = 1, .n = 1, .k = 3, .lda = 1, .ldb = 3, .ldc = 1, .batch = 1,
        .op_a = CUBLAS_OP_N, .op_b = CUBLAS_OP_N,
        .alpha = &alpha, .beta = &beta, .a_array = aa, .b_array = ab, .c_array = ac,
    };
    struct format half = cases[4];
    half.typed = false;
    BLAS(submit(handle, &half, &call));
    CUDA(cudaStreamSynchronize(stream));
    _Float16 actual;
    CUDA(cudaMemcpy(&actual, dc, sizeof(actual), cudaMemcpyDeviceToHost));
    CHECK(actual == 2050);
    half.compute = CUBLAS_COMPUTE_16F_PEDANTIC;
    BLAS(submit(handle, &half, &call));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&actual, dc, sizeof(actual), cudaMemcpyDeviceToHost));
    CHECK(actual == 2048);
    BLAS(cublasGemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 3, &alpha,
        da, CUDA_R_16F, 1, db, CUDA_R_16F, 3, &beta, dc, CUDA_R_16F, 1,
        CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&actual, dc, sizeof(actual), cudaMemcpyDeviceToHost));
    CHECK(actual == 2048);
    BLAS(cublasGemmStridedBatchedEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 3, &alpha,
        da, CUDA_R_16F, 1, 3, db, CUDA_R_16F, 3, 3, &beta, dc, CUDA_R_16F, 1, 1,
        1, CUBLAS_COMPUTE_16F_PEDANTIC, CUBLAS_GEMM_DEFAULT));
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(&actual, dc, sizeof(actual), cudaMemcpyDeviceToHost));
    CHECK(actual == 2048);

    CUDA(cudaFree(ac));
    CUDA(cudaFree((void *)ab));
    CUDA(cudaFree((void *)aa));
    CUDA(cudaFree(dc));
    CUDA(cudaFree((void *)db));
    CUDA(cudaFree((void *)da));
    puts("PASS pedantic half accumulation rounds each multiply-add");
}

static void
run_sparse_wide_input(cublasHandle_t handle, cudaStream_t stream)
{
    CUdevice device;
    int supported;
    DRIVER(cuCtxGetDevice(&device));
    DRIVER(cuDeviceGetAttribute(&supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED,
                                device));
    if (!supported) {
        puts("SKIP sparse wide GEMM on a renderer without CUDA virtual memory");
        return;
    }

    const CUmemAllocationProp allocation = {
        .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = {.type = CU_MEM_LOCATION_TYPE_DEVICE, .id = device},
    };
    const CUmemAccessDesc access = {.location = allocation.location,
                                   .flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE};
    const size_t offset = UINT64_C(1) << 31;
    size_t page;
    CUdeviceptr a;
    CUmemGenericAllocationHandle first, second;
    DRIVER(cuMemGetAllocationGranularity(&page, &allocation, CU_MEM_ALLOC_GRANULARITY_MINIMUM));
    CHECK(offset % page == 0);
    DRIVER(cuMemAddressReserve(&a, offset + page, 0, 0, 0));
    DRIVER(cuMemCreate(&first, page, &allocation, 0));
    DRIVER(cuMemCreate(&second, page, &allocation, 0));
    DRIVER(cuMemMap(a, page, 0, first, 0));
    DRIVER(cuMemMap(a + offset, page, 0, second, 0));
    DRIVER(cuMemSetAccess(a, page, &access, 1));
    DRIVER(cuMemSetAccess(a + offset, page, &access, 1));

    const int8_t a0 = 2, a1 = -5, b[] = {3, 7, 0, 0, 11, 0, 0, 0, -1, 0, 0, 0};
    const int32_t alpha = 16777217, beta = 0;
    const int32_t initial_c[] = {0, 0, 0};
    DRIVER(cuMemcpyHtoD(a, &a0, sizeof(a0)));
    DRIVER(cuMemcpyHtoD(a + offset, &a1, sizeof(a1)));
    auto *db = upload(b, sizeof(b));
    auto *dc = static_cast<int32_t *>(upload(initial_c, sizeof(initial_c)));
    auto *aa = static_cast<const void *const *>(upload(&a, sizeof(a)));
    auto *ab = static_cast<const void *const *>(upload(&db, sizeof(db)));
    auto *ac = static_cast<void *const *>(upload(&dc, sizeof(dc)));
    BLAS(cublasGemmBatchedEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 2,
        &alpha, aa, CUDA_R_8I, (int64_t)offset, ab, CUDA_R_8I, 4,
        &beta, ac, CUDA_R_32I, 1, 1, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    CUDA(cudaStreamSynchronize(stream));
    int32_t result;
    CUDA(cudaMemcpy(&result, dc, sizeof(result), cudaMemcpyDeviceToHost));
    CHECK(result == (int32_t)(((int64_t)a0 * b[0] + (int64_t)a1 * b[1]) * alpha));

    const auto *matrix_a = (const void *)(uintptr_t)a;
    BLAS(cublasGemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 2, &alpha,
        matrix_a, CUDA_R_8I, (int64_t)offset, db, CUDA_R_8I, 4,
        &beta, dc, CUDA_R_32I, 1, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    CUDA(cudaStreamSynchronize(stream));
    int32_t direct;
    CUDA(cudaMemcpy(&direct, dc, sizeof(direct), cudaMemcpyDeviceToHost));
    CHECK(direct == result);

    const int64_t lda = INT64_C(1) << 32;
    BLAS(cublasGemmStridedBatchedEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1,
        &alpha, matrix_a, CUDA_R_8I, lda, (long long)offset, db, CUDA_R_8I, 4, 4,
        &beta, dc + 1, CUDA_R_32I, 1, -1, 2, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT));
    CUDA(cudaStreamSynchronize(stream));
    int32_t strided[3];
    CUDA(cudaMemcpy(strided, dc, sizeof(strided), cudaMemcpyDeviceToHost));
    CHECK(strided[0] == (int32_t)((int64_t)a1 * b[4] * alpha));
    CHECK(strided[1] == (int32_t)((int64_t)a0 * b[0] * alpha));
    CHECK(strided[2] == 0);
    STATUS(cublasGemmStridedBatchedEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 1,
        &alpha, matrix_a, CUDA_R_8I, lda, (long long)(offset / 2), db, CUDA_R_8I, 4, 4,
        &beta, dc, CUDA_R_32I, 1, 1, 3, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT),
        CUBLAS_STATUS_INVALID_VALUE);
    STATUS(cublasGemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 3, &alpha,
        matrix_a, CUDA_R_8I, (int64_t)(offset / 2), db, CUDA_R_8I, 4, &beta,
        dc, CUDA_R_32I, 1, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), CUBLAS_STATUS_INVALID_VALUE);
    const int32_t guard = 12345678;
    CUdeviceptr end_guard = a + page - sizeof(guard);
    DRIVER(cuMemcpyHtoD(end_guard, &guard, sizeof(guard)));
    STATUS(cublasGemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 2, 1, 0, &alpha,
        nullptr, CUDA_R_8I, 4, nullptr, CUDA_R_8I, 4, &beta, (void *)(uintptr_t)end_guard,
        CUDA_R_32I, 2, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), CUBLAS_STATUS_INVALID_VALUE);
    CUmemAccessDesc revoked = access;
    revoked.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    DRIVER(cuMemSetAccess(a + offset, page, &revoked, 1));
    STATUS(cublasGemmEx_64(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 2, &alpha,
        matrix_a, CUDA_R_8I, (int64_t)offset, db, CUDA_R_8I, 4, &beta,
        dc, CUDA_R_32I, 1, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT), CUBLAS_STATUS_INVALID_VALUE);
    int32_t after_rejection[3];
    CUDA(cudaStreamSynchronize(stream));
    CUDA(cudaMemcpy(after_rejection, dc, sizeof(after_rejection), cudaMemcpyDeviceToHost));
    CHECK(memcmp(strided, after_rejection, sizeof(strided)) == 0);
    int32_t actual_guard;
    DRIVER(cuMemcpyDtoH(&actual_guard, end_guard, sizeof(actual_guard)));
    CHECK(actual_guard == guard);

    DRIVER(cuMemSetAccess(a + offset, page, &access, 1));
    const cuDoubleComplex x[] = {{1, 2}, {-2, 3}}, y[] = {{2, -1}, {3, 0}, {0, 0}};
    const cuDoubleComplex one = {1, 0}, zero = {0, 0};
    DRIVER(cuMemcpyHtoD(a, x, sizeof(x[0])));
    DRIVER(cuMemcpyHtoD(a + offset, x + 1, sizeof(x[1])));
    auto *dy = static_cast<cuDoubleComplex *>(upload(y, sizeof(y)));
    auto *dz = static_cast<cuDoubleComplex *>(upload(&zero, sizeof(zero)));
    const auto *x_real = static_cast<const double *>(matrix_a);
    const auto *y_real = reinterpret_cast<const double *>(dy);
    auto *z_real = reinterpret_cast<double *>(dz);
    const int ld_real = (int)(offset / sizeof(double));
    BLAS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 2, &one.x,
        x_real, ld_real, y_real, 2, &zero.x, z_real, 1));
    STATUS(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 3, &one.x,
        x_real, ld_real / 2, y_real, 3, &zero.x, z_real, 1), CUBLAS_STATUS_INVALID_VALUE);
    CUDA(cudaStreamSynchronize(stream));
    double d_result;
    CUDA(cudaMemcpy(&d_result, dz, sizeof(d_result), cudaMemcpyDeviceToHost));
    CHECK(d_result == 4);
    const auto *x_complex = static_cast<const cuDoubleComplex *>(matrix_a);
    const int ld_complex = (int)(offset / sizeof(cuDoubleComplex));
    BLAS(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 2, &one,
        x_complex, ld_complex, dy, 2, &zero, dz, 1));
    STATUS(cublasZgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N, 1, 1, 3, &one,
        x_complex, ld_complex / 2, dy, 3, &zero, dz, 1), CUBLAS_STATUS_INVALID_VALUE);
    CUDA(cudaStreamSynchronize(stream));
    cuDoubleComplex z_result;
    CUDA(cudaMemcpy(&z_result, dz, sizeof(z_result), cudaMemcpyDeviceToHost));
    CHECK(z_result.x == -2 && z_result.y == 12);
    CUDA(cudaFree(dz));
    CUDA(cudaFree(dy));

    CUDA(cudaFree((void *)ac));
    CUDA(cudaFree((void *)ab));
    CUDA(cudaFree((void *)aa));
    CUDA(cudaFree(dc));
    CUDA(cudaFree(db));
    DRIVER(cuMemUnmap(a + offset, page));
    DRIVER(cuMemUnmap(a, page));
    DRIVER(cuMemRelease(second));
    DRIVER(cuMemRelease(first));
    DRIVER(cuMemAddressFree(a, offset + page));
    puts("PASS INT8 GEMM reads a second CUDA VMM page at byte offset 2^31");
    puts("PASS direct and strided GEMM at byte offset 2^31, with negative output stride and unmapped batch rejection");
    puts("PASS unmapped input column, partially mapped output and revoked access rejected before writes");
    puts("PASS typed FP64 and complex FP64 GEMM across mapped pages with an unmapped-column guard");
}

int
main(void)
{
    cublasHandle_t handle;
    cudaStream_t stream;
    int device, major, minor;
    CUDA(cudaGetDevice(&device));
    CUDA(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    CUDA(cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device));
    printf("batched GEMM device %d, compute capability %d.%d\n", device, major, minor);
    BLAS(cublasCreate(&handle));
    CUDA(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    BLAS(cublasSetStream(handle, stream));
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i)
        run_format(handle, stream, &cases[i], cases[i].input == CUDA_C_64F && cases[i].typed);
    run_large_leading_dimensions(handle, stream);
    run_half_precision_mode(handle, stream);
    run_sparse_wide_input(handle, stream);
    BLAS(cublasDestroy(handle));
    CUDA(cudaStreamDestroy(stream));
    puts("PASS cuBLAS pointer-array GEMM");
    puts("PASS cuBLAS direct and strided GEMM");
    return EXIT_SUCCESS;
}
