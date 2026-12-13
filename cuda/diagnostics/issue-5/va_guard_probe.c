#define _DARWIN_C_SOURCE 1
#include "cuda.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { ALLOCATION_COUNT = 8 };
enum { ALLOCATION_BYTES = 16u * 1024u * 1024u };

static void check(CUresult result, const char *operation)
{
    const char *name = NULL;
    const char *description = NULL;
    (void)cuGetErrorName(result, &name);
    (void)cuGetErrorString(result, &description);
    if (result == CUDA_SUCCESS)
        return;
    fprintf(stderr, "FAIL %s: %s (%d): %s\n",
            operation,
            name ? name : "CUDA_ERROR_UNKNOWN",
            result,
            description ? description : "unknown error");
    exit(1);
}

int main(void)
{
    const char *guard = getenv("NVK_CUDA_VA_GUARD_RANGE");
    const char *icd = getenv("CUDA_VK_ICD_LIBRARY");
    int count = 0;
    CUdevice device = 0;
    CUcontext context = NULL;
    char name[256] = {0};
    int major = 0;
    int minor = 0;
    size_t total_memory = 0;
    CUdeviceptr allocations[ALLOCATION_COUNT] = {0};
    uint64_t minimum = UINT64_MAX;
    uint64_t maximum = 0;

    printf("CUDA VA guard: %s\n", guard ? guard : "(unset)");
    printf("NVK ICD: %s\n", icd ? icd : "(package default)");

    check(cuInit(0), "cuInit");
    check(cuDeviceGetCount(&count), "cuDeviceGetCount");
    printf("Device count: %d\n", count);
    if (count < 1) {
        fprintf(stderr, "FAIL no CUDA device is available\n");
        return 1;
    }

    check(cuDeviceGet(&device, 0), "cuDeviceGet");
    check(cuDeviceGetName(name, sizeof(name), device), "cuDeviceGetName");
    check(cuDeviceComputeCapability(&major, &minor, device),
          "cuDeviceComputeCapability");
    check(cuDeviceTotalMem_v2(&total_memory, device),
          "cuDeviceTotalMem_v2");
    printf("Device: %s\n", name);
    printf("Compute capability: %d.%d\n", major, minor);
    printf("Device-local memory: %zu MiB\n",
           total_memory / (1024u * 1024u));

    check(cuCtxCreate_v2(&context, 0, device), "cuCtxCreate_v2");
    for (size_t index = 0; index < ALLOCATION_COUNT; ++index) {
        check(cuMemAlloc_v2(&allocations[index], ALLOCATION_BYTES),
              "cuMemAlloc_v2");
        printf("Allocation %zu: 0x%016" PRIx64 " + %u bytes\n",
               index,
               (uint64_t)allocations[index],
               ALLOCATION_BYTES);
        if ((uint64_t)allocations[index] < minimum)
            minimum = (uint64_t)allocations[index];
        if ((uint64_t)allocations[index] + ALLOCATION_BYTES > maximum)
            maximum = (uint64_t)allocations[index] + ALLOCATION_BYTES;
    }
    printf("Observed device-address interval: [0x%" PRIx64 ",0x%" PRIx64 ")\n",
           minimum,
           maximum);

    for (size_t index = 0; index < ALLOCATION_COUNT; ++index)
        check(cuMemFree_v2(allocations[index]), "cuMemFree_v2");
    check(cuCtxDestroy_v2(context), "cuCtxDestroy_v2");
    puts("PASS CUDA initialization and device-address probe");
    return 0;
}
