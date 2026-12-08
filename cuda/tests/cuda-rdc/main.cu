#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

extern __device__ int shared_counter;
extern __constant__ int shared_bias;
extern __device__ int host_visible_value;
__device__ int scale_counter(int value);
void launch_increment(cudaStream_t stream, int increment);
int read_counter();

// The provider has an internal kernel with the same C++ name and signature.
static __global__ void local_step(int *output, int offset)
{
    *output = scale_counter(shared_counter) + shared_bias + offset;
}

static void check(cudaError_t status, const char *call)
{
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s returned %s (%d)\n", call, cudaGetErrorName(status), status);
        std::exit(1);
    }
}

#define CHECK(call) check((call), #call)

int main()
{
    int host_value = 0;
    CHECK(cudaMemcpyFromSymbol(&host_value, host_visible_value, sizeof(host_value)));
    if (host_value != 39 || read_counter() != -1) {
        std::fputs("linked device initializers do not match\n", stderr);
        return 1;
    }
    const int initial = 7;
    const int bias = 19;
    CHECK(cudaMemcpyToSymbol(shared_counter, &initial, sizeof(initial)));
    CHECK(cudaMemcpyToSymbol(shared_bias, &bias, sizeof(bias)));

    cudaStream_t producer = nullptr, consumer = nullptr;
    cudaEvent_t ready = nullptr;
    int *output = nullptr;
    CHECK(cudaMalloc(&output, sizeof(*output)));
    CHECK(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
    CHECK(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
    CHECK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));

    for (int step = 1; step <= 2; ++step) {
        launch_increment(producer, 5);
        CHECK(cudaGetLastError());
        CHECK(cudaEventRecord(ready, producer));
        CHECK(cudaStreamWaitEvent(consumer, ready, 0));
        local_step<<<1, 1, 0, consumer>>>(output, step);
        CHECK(cudaGetLastError());
        CHECK(cudaStreamSynchronize(consumer));
        int actual = 0;
        CHECK(cudaMemcpy(&actual, output, sizeof(actual), cudaMemcpyDeviceToHost));
        const int expected_counter = initial + 5 * step;
        if (read_counter() != expected_counter || actual != 3 * expected_counter + bias + step) {
            std::fprintf(stderr, "shared device state mismatch at step %d, GPU output %d\n",
                         step, actual);
            return 1;
        }
    }

    CHECK(cudaEventDestroy(ready));
    CHECK(cudaStreamDestroy(consumer));
    CHECK(cudaStreamDestroy(producer));
    CHECK(cudaFree(output));
    std::puts("PASS native CUDA RDC links three translation units and shares device globals across streams");
}
