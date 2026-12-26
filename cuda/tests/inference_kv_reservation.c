/* Test the private Qwen3 driver handoff without loading a GGUF. */
#include <cuda.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>

extern CUresult nvkCudaInferenceKV(unsigned operation, size_t bytes);
enum { reserve_kv = 0, arm_kv = 1, finish_kv = 2, bytes = 2 * 1024 * 1024 };
#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d: %s\n", __LINE__, #expr); exit(1); \
} } while (0)
#define OK(expr) CHECK((expr) == CUDA_SUCCESS)
#define BAD(expr) CHECK((expr) == CUDA_ERROR_INVALID_VALUE)

static void *other_thread(void *data)
{
    CUdeviceptr temp;
    OK(cuCtxSetCurrent(*(CUcontext *)data));
    BAD(nvkCudaInferenceKV(finish_kv, 0));
    OK(cuMemAlloc(&temp, bytes));
    OK(cuMemFree(temp));
    OK(cuCtxSetCurrent(NULL));
    return NULL;
}

int main(void)
{
    CUcontext ctx;
    CUdeviceptr weights, scratch, kv;
    pthread_t thread;
    OK(cuInit(0));
    OK(cuDevicePrimaryCtxRetain(&ctx, 0));
    OK(cuCtxSetCurrent(ctx));
    BAD(nvkCudaInferenceKV(arm_kv, 0));
    BAD(nvkCudaInferenceKV(reserve_kv, 0));
    OK(nvkCudaInferenceKV(reserve_kv, bytes));
    BAD(nvkCudaInferenceKV(reserve_kv, bytes));
    OK(cuMemAlloc(&weights, bytes));
    OK(nvkCudaInferenceKV(arm_kv, 0));
    BAD(nvkCudaInferenceKV(arm_kv, 0));
    OK(cuMemAlloc(&scratch, bytes / 2));
    CHECK(pthread_create(&thread, NULL, other_thread, &ctx) == 0);
    CHECK(pthread_join(thread, NULL) == 0);
    /* Mismatched sizes and allocations from a second thread cannot bind. */
    BAD(nvkCudaInferenceKV(finish_kv, 0));
    OK(nvkCudaInferenceKV(reserve_kv, bytes));
    OK(nvkCudaInferenceKV(arm_kv, 0));
    OK(cuMemAlloc(&kv, bytes));
    CHECK(kv && kv != scratch && kv != weights);
    OK(nvkCudaInferenceKV(finish_kv, 0));
    BAD(nvkCudaInferenceKV(finish_kv, 0));
    unsigned value = 0;
    OK(cuMemsetD32(kv, 123, bytes / sizeof(value)));
    OK(cuMemcpyDtoH(&value, kv + bytes - sizeof(value), sizeof(value)));
    CHECK(value == 123);
    OK(cuMemFree(kv));
    OK(cuMemFree(weights));
    OK(cuMemFree(scratch));
    OK(nvkCudaInferenceKV(reserve_kv, bytes));
    OK(cuCtxSetCurrent(NULL));
    OK(cuDevicePrimaryCtxRelease(0));
    puts("PASS inference KV reservation, owner, sizing, cancellation, transfer and teardown");
    return 0;
}
