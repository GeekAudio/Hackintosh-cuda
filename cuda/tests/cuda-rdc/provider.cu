#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>

__device__ int shared_counter = -1;
__constant__ int shared_bias = 0;
__device__ int host_visible_value = 39;

static __global__ void local_step(int *, int increment)
{
    shared_counter += increment;
}

void launch_increment(cudaStream_t stream, int increment)
{
    local_step<<<1, 1, 0, stream>>>(nullptr, increment);
}

int read_counter()
{
    int value = 0;
    cudaError_t status = cudaMemcpyFromSymbol(&value, shared_counter, sizeof(value));
    if (status != cudaSuccess) {
        std::fprintf(stderr, "cudaMemcpyFromSymbol returned %s (%d)\n",
                     cudaGetErrorName(status), status);
        std::exit(1);
    }
    return value;
}
