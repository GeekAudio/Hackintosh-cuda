#include <cuda_runtime.h>

__device__ int scale_counter(int value)
{
    return 3 * value;
}
