/* Exercise both the host-visible fallback and staged device-local storage. */
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); \
} } while (0)
#define OK(expr) CHECK((expr) == cudaSuccess)

int main(void)
{
    const size_t n = 9 * 1024 * 1024 + 13;
    unsigned char *src, *dst, *pinned, *out = malloc(n), *ref = malloc(n);
    cudaStream_t a, b;
    cudaEvent_t ready;
    CHECK(out && ref);
    OK(cudaMalloc((void **)&src, n));
    OK(cudaMalloc((void **)&dst, n));
    OK(cudaMallocHost((void **)&pinned, n));
    OK(cudaStreamCreateWithFlags(&a, cudaStreamNonBlocking));
    OK(cudaStreamCreateWithFlags(&b, cudaStreamNonBlocking));
    OK(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
    for (size_t i = 0; i < n; ++i)
        ref[i] = (unsigned char)(i * 13 + i / 101);
    OK(cudaMemcpy(src, ref, n, cudaMemcpyHostToDevice));
    OK(cudaMemset(src + 3, 0x9a, 1003));
    memset(ref + 3, 0x9a, 1003);
    OK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToDevice));
    OK(cudaMemcpy(dst + 1, src + 32, 7, cudaMemcpyDeviceToDevice));
    memcpy(ref + 1, ref + 32, 7);
    OK(cudaMemcpy(out, dst, n, cudaMemcpyDeviceToHost));
    CHECK(!memcmp(out, ref, n));
    OK(cudaMemcpy(out, dst + n - 3, 3, cudaMemcpyDeviceToHost));
    CHECK(!memcmp(out, ref + n - 3, 3));

    /* Existing synchronous same-buffer extension, across the staging limit. */
    OK(cudaMemcpy(dst + 9, dst, n - 9, cudaMemcpyDeviceToDevice));
    memmove(ref + 9, ref, n - 9);
    OK(cudaMemcpy(out, dst, n, cudaMemcpyDeviceToHost));
    CHECK(!memcmp(out, ref, n));
    OK(cudaMemcpy(dst, dst + 7, n - 7, cudaMemcpyDeviceToDevice));
    memmove(ref, ref + 7, n - 7);
    OK(cudaMemcpy(out, dst, n, cudaMemcpyDeviceToHost));
    CHECK(!memcmp(out, ref, n));

    memcpy(pinned, ref, n);
    OK(cudaMemcpyAsync(src, pinned, n, cudaMemcpyHostToDevice, a));
    OK(cudaMemsetAsync(src + 1, 0x31, n - 3, a));
    memset(ref + 1, 0x31, n - 3);
    OK(cudaEventRecord(ready, a));
    OK(cudaStreamWaitEvent(b, ready, 0));
    OK(cudaMemcpyAsync(dst, src, n, cudaMemcpyDeviceToDevice, b));
    OK(cudaMemcpyAsync(pinned, dst, n, cudaMemcpyDeviceToHost, b));
    OK(cudaStreamSynchronize(b));
    CHECK(!memcmp(pinned, ref, n));
    OK(cudaEventDestroy(ready));
    OK(cudaStreamDestroy(b));
    OK(cudaStreamDestroy(a));
    OK(cudaFreeHost(pinned));
    OK(cudaFree(dst));
    OK(cudaFree(src));
    free(ref);
    free(out);
    puts("PASS: large device transfers, unaligned edges, overlapping moves and cross-stream events");
    return 0;
}
