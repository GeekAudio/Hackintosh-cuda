#include "cuda_runtime_api.h"
#include "cuda_subset.h"

#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MIB ((size_t)1024 * 1024)
#define PAGE_BYTES ((size_t)4096)

struct CopyCase {
    const char *name;
    size_t source_offset;
    size_t destination_offset;
    size_t bytes;
};

static bool runtime_ok(const char *stage, cudaError_t result)
{
    if (result != cudaSuccess)
        fprintf(stderr, "probe stage=%s runtime=%d (%s)\n",
                stage, result, cudaGetErrorName(result));
    return result == cudaSuccess;
}

static bool verify_copy(const struct CopyCase *test, const char *api,
                        uint8_t *readback, const uint8_t *source,
                        const uint8_t *destination)
{
    if (!runtime_ok("readback", cudaMemcpy(readback, destination, test->bytes,
                                          cudaMemcpyDeviceToHost)))
        return false;
    bool equal = memcmp(readback, source, test->bytes) == 0;
    printf("verify case=%s api=%s result=%s\n",
           test->name, api, equal ? "pass" : "mismatch");
    return equal;
}

static bool test_copy(const struct CopyCase *test, uint8_t *host,
                      uint8_t *device, uint8_t *readback)
{
    uint8_t *source = host + test->source_offset;
    uint8_t *destination = device + test->destination_offset;
    for (size_t k = 0; k < test->bytes; ++k)
        source[k] = (uint8_t)(k ^ (k >> 8) ^ (k >> 16) ^ 0x31u);

    printf("copy case=%s api=runtime source_offset=%zu destination_offset=%zu bytes=%zu\n",
           test->name, test->source_offset, test->destination_offset, test->bytes);
    cudaError_t runtime = cudaMemcpy(destination, source, test->bytes, cudaMemcpyHostToDevice);
    printf("copy case=%s api=runtime status=%d name=%s\n",
           test->name, runtime, cudaGetErrorName(runtime));
    bool runtime_pass = runtime == cudaSuccess &&
                        verify_copy(test, "runtime", readback, source, destination);
    if (runtime != cudaSuccess && runtime != cudaErrorInvalidValue &&
        runtime != cudaErrorInvalidDevicePointer)
        return false;

    /* Give the second upload different data so a stale first copy cannot pass. */
    for (size_t k = 0; k < test->bytes; ++k)
        source[k] ^= 0xffu;
    printf("copy case=%s api=driver-direct source_offset=%zu destination_offset=%zu bytes=%zu\n",
           test->name, test->source_offset, test->destination_offset, test->bytes);
    CUresult driver = cuMemcpyHtoD((CUdeviceptr)(uintptr_t)destination, source, test->bytes);
    const char *name = NULL;
    cuGetErrorName(driver, &name);
    printf("copy case=%s api=driver-direct status=%d name=%s\n",
           test->name, driver, name ? name : "unknown");
    bool driver_pass = driver == CUDA_SUCCESS &&
                       verify_copy(test, "driver-direct", readback, source, destination);
    return runtime_pass && driver_pass;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: h2d-copy-probe DEVICE {pinned|pageable} {1|820|1229}\n");
        return 64;
    }

    char *end = NULL;
    errno = 0;
    long selected = strtol(argv[1], &end, 10);
    bool pinned = strcmp(argv[2], "pinned") == 0;
    if (errno || end == argv[1] || *end || selected < 0 || selected > 255 ||
        (!pinned && strcmp(argv[2], "pageable") != 0))
        return 64;
    size_t pool = (size_t)strtoul(argv[3], &end, 10);
    if (*end || (pool != 1 && pool != 820 && pool != 1229))
        return 64;
    pool *= MIB;

    setvbuf(stdout, NULL, _IOLBF, 0);
    int device_id = (int)selected;
    if (!runtime_ok("select-device", cudaSetDevice(device_id)))
        return 1;
    struct cudaDeviceProp prop;
    size_t available;
    size_t total;
    if (!runtime_ok("device-properties", cudaGetDeviceProperties(&prop, device_id)) ||
        !runtime_ok("device-memory", cudaMemGetInfo(&available, &total)))
        return 1;
    printf("probe device=%d name=%s sm=%d%d memory_free=%zu memory_total=%zu host=%s pool=%zu\n",
           device_id, prop.name, prop.major, prop.minor, available, total, argv[2], pool);
    if (available < pool + 1024 * MIB) {
        puts("probe result=skip reason=insufficient-reported-vram-headroom");
        return 77;
    }

    size_t host_bytes = pool == MIB ? 4 * PAGE_BYTES : 64 * MIB;
    size_t large_bytes = pool == MIB ? 2 * PAGE_BYTES : 32 * MIB;
    void *device = NULL;
    void *host = NULL;
    uint8_t *readback = NULL;
    bool pass = false;
    if (!runtime_ok("device-allocation", cudaMalloc(&device, pool)))
        goto cleanup;
    if (pinned) {
        if (!runtime_ok("pinned-allocation", cudaMallocHost(&host, host_bytes)))
            goto cleanup;
    } else {
        host = malloc(host_bytes);
    }
    readback = malloc(large_bytes);
    if (!host || !readback) {
        fputs("probe stage=cpu-allocation failed\n", stderr);
        goto cleanup;
    }

    const struct CopyCase cases[] = {
        {"head-4k", 0, 0, PAGE_BYTES},
        {"tail-4k", host_bytes - PAGE_BYTES, pool - PAGE_BYTES, PAGE_BYTES},
        {"tail-window", host_bytes - large_bytes, pool - large_bytes, large_bytes},
    };
    pass = true;
    for (size_t k = 0; k < sizeof(cases) / sizeof(cases[0]); ++k) {
        if (!test_copy(&cases[k], host, device, readback)) {
            pass = false;
            break;
        }
    }

cleanup:
    if (host && pinned) {
        if (!runtime_ok("free-host", cudaFreeHost(host)))
            pass = false;
    } else {
        free(host);
    }
    if (device && !runtime_ok("free-device", cudaFree(device)))
        pass = false;
    free(readback);
    printf("probe result=%s\n", pass ? "pass" : "fail");
    return pass ? 0 : 1;
}
