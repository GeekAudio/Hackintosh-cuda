#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { GUARD = 2, WORK_GUARD = 64 };
static const double sentinel = -317.25;

#define CHECK(call, expected) do { \
    const int status = (int)(call); \
    if (status != (int)(expected)) { \
        fprintf(stderr, "%s returned %d, expected %d\n", #call, status, (int)(expected)); \
        goto cleanup; \
    } \
} while (0)

static double load_real(const void *buffer, size_t index, bool fp64)
{
    return fp64 ? ((const double *)buffer)[index] : ((const float *)buffer)[index];
}

static void store_real(void *buffer, size_t index, bool fp64, double value)
{
    if (fp64)
        ((double *)buffer)[index] = value;
    else
        ((float *)buffer)[index] = (float)value;
}

struct layout {
    int embed_y, embed_z, stride, distance;
};

static size_t offset(struct layout layout, int batch, int x, int y, int z)
{
    return (size_t)batch * layout.distance +
           (((size_t)x * layout.embed_y + y) * layout.embed_z + z) * layout.stride;
}

static bool check_spectrum(const void *initial, const void *spectrum,
                           int nx, int ny, int depth, int batch, bool fp64,
                           struct layout time, struct layout frequency)
{
    const double tau = 6.283185307179586476925286766559;
    const double tolerance = fp64 ? 2.0e-11 : 5.0e-4;
    for (int kx = 0; kx < nx; ++kx) {
        for (int ky = 0; ky < ny; ++ky) {
            for (int kz = 0; kz <= depth / 2; ++kz) {
                double real = 0.0;
                double imaginary = 0.0;
                for (int x = 0; x < nx; ++x)
                    for (int y = 0; y < ny; ++y)
                        for (int z = 0; z < depth; ++z) {
                            const double angle = -tau * ((double)((kx * x) % nx) / nx +
                                (double)((ky * y) % ny) / ny +
                                (double)((kz * z) % depth) / depth);
                            const size_t index = GUARD + offset(time, batch, x, y, z);
                            const double value = load_real(initial, index, fp64);
                            real += value * cos(angle);
                            imaginary += value * sin(angle);
                        }
                const size_t bin = GUARD + 2u * offset(frequency, batch, kx, ky, kz);
                if (!(fabs(load_real(spectrum, bin, fp64) - real) <= tolerance) ||
                    !(fabs(load_real(spectrum, bin + 1, fp64) - imaginary) <= tolerance)) {
                    fprintf(stderr,
                        "packed DFT batch %d, bin (%d,%d,%d) expected (%.12g,%.12g), got (%.12g,%.12g)\n",
                        batch, kx, ky, kz, real, imaginary, load_real(spectrum, bin, fp64),
                        load_real(spectrum, bin + 1, fp64));
                    return false;
                }
            }
        }
    }
    return true;
}

static bool run_case(int rank, int depth, int batch_count, bool fp64,
                     bool in_place, bool embedded)
{
    const int nx = rank == 3 ? 2 : 1;
    const int ny = 3;
    const int first_axis = 3 - rank;
    const size_t scalar_bytes = fp64 ? sizeof(double) : sizeof(float);
    const int packed_depth = depth / 2 + 1;
    struct layout time = {ny, 2 * packed_depth, 1, nx * ny * 2 * packed_depth};
    struct layout frequency = {ny, packed_depth, 1, nx * ny * packed_depth};
    if (embedded && in_place) {
        time = (struct layout){ny + 1, 2 * (packed_depth + 2), 4, 2};
        frequency = (struct layout){ny + 1, packed_depth + 2, 4, 1};
    } else if (embedded) {
        time = (struct layout){ny + 2, depth + 1, 3, 3 * nx * (ny + 2) * (depth + 1) + 7};
        frequency = (struct layout){ny + 1, packed_depth + 2, 2, 1};
    }
    const int rows = nx * ny * batch_count;
    const size_t time_end = offset(time, batch_count - 1, nx - 1, ny - 1, depth - 1) + 1;
    const size_t frequency_end =
        2u * (offset(frequency, batch_count - 1, nx - 1, ny - 1, packed_depth - 1) + 1);
    const size_t count = 2u * GUARD + (time_end > frequency_end ? time_end : frequency_end);
    const size_t bytes = count * scalar_bytes;
    // Both long test depths fit the same 2048-point convolution.
    const size_t fft_length = depth > 512 ? 2048u : (size_t)depth;
    const size_t workspace_bytes = (size_t)rows *
        (4u * fft_length + 3u * (size_t)depth) * scalar_bytes;
    const size_t workspace_span = workspace_bytes + WORK_GUARD;
    const cufftType forward_type = fp64 ? CUFFT_D2Z : CUFFT_R2C;
    const cufftType inverse_type = fp64 ? CUFFT_Z2D : CUFFT_C2R;
    const cudaDataType real_type = fp64 ? CUDA_R_64F : CUDA_R_32F;
    const cudaDataType complex_type = fp64 ? CUDA_C_64F : CUDA_C_32F;
    long long dimensions[] = {nx, ny, depth};
    long long real_embed[] = {nx, time.embed_y, time.embed_z};
    long long packed_embed[] = {nx, frequency.embed_y, frequency.embed_z};
    cufftHandle forward = 0, inverse = 0;
    cudaStream_t stream = NULL;
    cudaGraph_t forward_graph = NULL, inverse_graph = NULL;
    cudaGraphExec_t forward_exec = NULL, inverse_exec = NULL;
    unsigned char *device_real = NULL, *device_spectrum = NULL;
    unsigned char *device_workspace = NULL;
    void *initial = malloc(bytes);
    void *spectrum = malloc(bytes);
    void *output = malloc(bytes);
    unsigned char *workspace = malloc(workspace_span);
    bool *real_written = calloc(count, sizeof(*real_written));
    bool *packed_written = calloc(count, sizeof(*packed_written));
    bool passed = false;
    if (!initial || !spectrum || !output || !workspace || !real_written || !packed_written)
        goto cleanup;
    for (size_t i = 0; i < count; ++i)
        store_real(spectrum, i, fp64, sentinel);
    for (int batch = 0; batch < batch_count; ++batch)
        for (int x = 0; x < nx; ++x)
            for (int y = 0; y < ny; ++y) {
                for (int z = 0; z < depth; ++z)
                    real_written[GUARD + offset(time, batch, x, y, z)] = true;
                for (int z = 0; z < packed_depth; ++z) {
                    const size_t bin = GUARD + 2u * offset(frequency, batch, x, y, z);
                    packed_written[bin] = packed_written[bin + 1] = true;
                }
            }
    memset(workspace, 0xa7, workspace_span);
    CHECK(cudaMalloc((void **)&device_real, bytes), cudaSuccess);
    if (in_place) {
        device_spectrum = device_real;
    } else {
        CHECK(cudaMalloc((void **)&device_spectrum, bytes), cudaSuccess);
        CHECK(cudaMemcpy(device_spectrum, spectrum, bytes, cudaMemcpyHostToDevice),
              cudaSuccess);
    }
    CHECK(cudaMalloc((void **)&device_workspace, workspace_span), cudaSuccess);
    CHECK(cudaMemcpy(device_workspace, workspace, workspace_span, cudaMemcpyHostToDevice),
          cudaSuccess);
    void *real = device_real + GUARD * scalar_bytes;
    void *packed = device_spectrum + GUARD * scalar_bytes;

    CHECK(cufftCreate(&inverse), CUFFT_SUCCESS);
    CHECK(cufftSetAutoAllocation(inverse, 0), CUFFT_SUCCESS);
    size_t work = 0;
    if (rank == 3 && batch_count == 1 && !embedded) {
        CHECK(cufftPlan3d(&forward, nx, ny, depth, forward_type), CUFFT_SUCCESS);
        CHECK(cufftMakePlan3d(inverse, nx, ny, depth, inverse_type, &work), CUFFT_SUCCESS);
    } else {
        CHECK(cufftCreate(&forward), CUFFT_SUCCESS);
        CHECK(cufftXtMakePlanMany(forward, rank, dimensions + first_axis,
                                  real_embed + first_axis, time.stride, time.distance, real_type,
                                  packed_embed + first_axis, frequency.stride, frequency.distance,
                                  complex_type, batch_count, &work, complex_type), CUFFT_SUCCESS);
        if (work != workspace_bytes) {
            fprintf(stderr, "forward workspace size %zu, expected %zu\n", work, workspace_bytes);
            goto cleanup;
        }
        CHECK(cufftGetSizeMany64(inverse, rank, dimensions + first_axis,
                                 packed_embed + first_axis, frequency.stride, frequency.distance,
                                 real_embed + first_axis, time.stride, time.distance, inverse_type,
                                 batch_count, &work), CUFFT_SUCCESS);
        if (work != workspace_bytes) {
            fprintf(stderr, "queried workspace size %zu, expected %zu\n", work, workspace_bytes);
            goto cleanup;
        }
        CHECK(cufftMakePlanMany64(inverse, rank, dimensions + first_axis,
                                  packed_embed + first_axis, frequency.stride, frequency.distance,
                                  real_embed + first_axis, time.stride, time.distance, inverse_type,
                                  batch_count, &work), CUFFT_SUCCESS);
    }
    if (work != workspace_bytes) {
        fprintf(stderr, "workspace size %zu, expected %zu\n", work, workspace_bytes);
        goto cleanup;
    }
    CHECK(cufftSetWorkArea(inverse, device_workspace), CUFFT_SUCCESS);
    CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    CHECK(cufftSetStream(forward, stream), CUFFT_SUCCESS);
    CHECK(cufftSetStream(inverse, stream), CUFFT_SUCCESS);

    if (in_place) {
        void *misaligned = device_real + scalar_bytes;
        void *undersized = device_real + 6u * scalar_bytes;
        CHECK(cufftXtExec(forward, misaligned, misaligned, CUFFT_FORWARD),
              CUFFT_INVALID_VALUE);
        CHECK(cufftXtExec(forward, undersized, undersized, CUFFT_FORWARD),
              CUFFT_INVALID_VALUE);
    }

    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    CHECK(cufftXtExec(forward, real, packed, CUFFT_FORWARD), CUFFT_SUCCESS);
    CHECK(cudaStreamEndCapture(stream, &forward_graph), cudaSuccess);
    CHECK(cudaGraphInstantiate(&forward_exec, forward_graph, 0), cudaSuccess);
    CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), cudaSuccess);
    CHECK(cufftXtExec(inverse, packed, real, CUFFT_INVERSE), CUFFT_SUCCESS);
    CHECK(cudaStreamEndCapture(stream, &inverse_graph), cudaSuccess);
    CHECK(cudaGraphInstantiate(&inverse_exec, inverse_graph, 0), cudaSuccess);

    for (int replay = 0; replay < 2; ++replay) {
        for (size_t i = 0; i < count; ++i)
            store_real(initial, i, fp64, sentinel);
        for (int batch = 0; batch < batch_count; ++batch)
            for (int x = 0; x < nx; ++x)
                for (int y = 0; y < ny; ++y)
                    for (int z = 0; z < depth; ++z) {
                        const int row = batch * nx * ny + x * ny + y;
                        store_real(initial, GUARD + offset(time, batch, x, y, z), fp64,
                            sin(0.4 * row + 0.7 * z + replay) + ((3 * row + z) % 13) / 8.0);
                    }
        CHECK(cudaMemcpy(device_real, initial, bytes, cudaMemcpyHostToDevice), cudaSuccess);
        CHECK(cudaGraphLaunch(forward_exec, stream), cudaSuccess);
        CHECK(cudaStreamSynchronize(stream), cudaSuccess);
        CHECK(cudaMemcpy(spectrum, device_spectrum, bytes, cudaMemcpyDeviceToHost),
              cudaSuccess);
        for (int batch = 0; batch < batch_count; ++batch)
            if (!check_spectrum(initial, spectrum, nx, ny, depth, batch, fp64, time, frequency))
                goto cleanup;
        for (size_t i = 0; i < count; ++i) {
            const double before = in_place ? load_real(initial, i, fp64) : sentinel;
            if (!packed_written[i] && load_real(spectrum, i, fp64) != before) {
                fprintf(stderr, "forward transform overwrote hole or guard at %zu\n", i);
                goto cleanup;
            }
        }

        CHECK(cudaGraphLaunch(inverse_exec, stream), cudaSuccess);
        CHECK(cudaStreamSynchronize(stream), cudaSuccess);
        CHECK(cudaMemcpy(output, device_real, bytes, cudaMemcpyDeviceToHost), cudaSuccess);
        const double transform_size = (double)nx * ny * depth;
        const double tolerance = fp64 ? fmax(2.0e-11, 1.0e-13 * transform_size)
                                     : fmax(1.0e-3, 3.0e-6 * transform_size);
        for (size_t i = 0; i < count; ++i) {
            const double actual = load_real(output, i, fp64);
            const double expected = real_written[i]
                ? load_real(initial, i, fp64) * nx * ny * depth
                : load_real(in_place ? spectrum : initial, i, fp64);
            if (!(fabs(actual - expected) <= (real_written[i] ? tolerance : 0.0))) {
                fprintf(stderr, "inverse transform or hole at %zu expected %.12g, got %.12g\n",
                        i, expected, actual);
                goto cleanup;
            }
        }
    }
    CHECK(cudaMemcpy(workspace, device_workspace, workspace_span, cudaMemcpyDeviceToHost),
          cudaSuccess);
    for (size_t i = workspace_bytes; i < workspace_span; ++i)
        if (workspace[i] != 0xa7)
            goto cleanup;

    printf("PASS rank-%d %s FP%d %s depth=%d batch=%d, CPU DFT, guarded workspace and repeated graph replay\n",
           rank, embedded ? "strided real" : "padded", fp64 ? 64 : 32,
           in_place ? "in-place" : "out-of-place", depth, batch_count);
    passed = true;

cleanup:
    if (forward_exec) (void)cudaGraphExecDestroy(forward_exec);
    if (inverse_exec) (void)cudaGraphExecDestroy(inverse_exec);
    if (forward_graph) (void)cudaGraphDestroy(forward_graph);
    if (inverse_graph) (void)cudaGraphDestroy(inverse_graph);
    if (forward) (void)cufftDestroy(forward);
    if (inverse) (void)cufftDestroy(inverse);
    if (stream) (void)cudaStreamDestroy(stream);
    if (device_spectrum && device_spectrum != device_real) (void)cudaFree(device_spectrum);
    if (device_real) (void)cudaFree(device_real);
    if (device_workspace) (void)cudaFree(device_workspace);
    free(initial);
    free(spectrum);
    free(output);
    free(workspace);
    free(real_written);
    free(packed_written);
    return passed;
}

int main(void)
{
    for (int precision = 0; precision < 2; ++precision) {
        const bool fp64 = precision != 0;
        if (!run_case(3, 5, 1, fp64, true, false) ||
            !run_case(3, 4, 2, fp64, true, false) ||
            !run_case(3, 5, 2, fp64, false, false) ||
            !run_case(2, 5, 2, fp64, false, true) ||
            !run_case(2, 4, 2, fp64, true, true) ||
            !run_case(3, 4, 2, fp64, false, true) ||
            !run_case(3, 5, 2, fp64, true, true) ||
            !run_case(2, 521, 2, fp64, false, true) ||
            !run_case(3, 600, 2, fp64, true, true))
            return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
