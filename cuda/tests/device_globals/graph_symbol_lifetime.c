#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Use the compiler's registration ABI so the test can unload and re-register
 * the same image and host token while graph executables are still live. */
extern void **__cudaRegisterFatBinary(void *);
extern void __cudaRegisterVar(void **, char *, char *, const char *, int, size_t, int, int);
extern void __cudaRegisterFunction(void **, const char *, char *, const char *, int,
                                   uint3 *, uint3 *, dim3 *, dim3 *, int *);
extern void __cudaRegisterFatBinaryEnd(void **);
extern void __cudaUnregisterFatBinary(void **);

#define CHECK(expr) do { if (!(expr)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #expr); exit(1); \
} } while (0)
#define EXPECT(expr, status) do { cudaError_t rc_ = (expr); if (rc_ != (status)) { \
    fprintf(stderr, "line %d: %s returned %d, expected %d\n", __LINE__, #expr, \
            (int)rc_, (int)(status)); exit(1); \
} } while (0)
#define RT(expr) EXPECT(expr, cudaSuccess)
#define REJECT(expr, status) do { EXPECT(expr, status); EXPECT(cudaGetLastError(), status); } while (0)

static unsigned symbol[2];
static void probe_stub(void) {}
static const void *const entry = (const void *)(uintptr_t)&probe_stub;

static void **load_image(void *image)
{
    struct {
        uint32_t magic, version;
        const void *data, *filename;
    } wrapper = {UINT32_C(0x466243b1), 1, image, NULL};
    void **registration = __cudaRegisterFatBinary(&wrapper);
    RT(cudaGetLastError());
    CHECK(registration);
    __cudaRegisterVar(registration, (char *)symbol, NULL, "writable_value", 0, sizeof(symbol), 0, 0);
    RT(cudaGetLastError());
    __cudaRegisterFunction(registration, entry, (char *)"device_globals_probe",
                           "device_globals_probe", -1, NULL, NULL, NULL, NULL, NULL);
    RT(cudaGetLastError());
    __cudaRegisterFatBinaryEnd(registration);
    RT(cudaGetLastError());
    return registration;
}

static cudaFunction_t launch_by_symbol(cudaStream_t stream)
{
    cudaFunction_t function = NULL, again = NULL;
    REJECT(cudaGetFuncBySymbol(NULL, entry), cudaErrorInvalidValue);
    REJECT(cudaGetFuncBySymbol(&function, NULL), cudaErrorInvalidValue);
    REJECT(cudaGetFuncBySymbol(&function, symbol), cudaErrorInvalidDeviceFunction);
    CHECK(!function);
    RT(cudaGetFuncBySymbol(&function, entry));
    RT(cudaGetFuncBySymbol(&again, entry));
    CHECK(function && function == again);
    const char *name = NULL;
    CHECK(cuFuncGetName(&name, (CUfunction)function) == CUDA_SUCCESS);
    CHECK(!strcmp(name, "device_globals_probe"));
    CUmodule module;
    CUfunction direct;
    CHECK(cuFuncGetModule(&module, (CUfunction)function) == CUDA_SUCCESS);
    CHECK(cuModuleGetFunction(&direct, module, name) == CUDA_SUCCESS && direct == (CUfunction)function);
    unsigned *device = NULL, out[3];
    RT(cudaMalloc((void **)&device, sizeof(out)));
    void *args[] = {&device};
    CHECK(cuLaunchKernel((CUfunction)function, 1, 1, 1, 1, 1, 1, 0, stream, args, NULL) == CUDA_SUCCESS);
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(out, device, sizeof(out), cudaMemcpyDeviceToHost));
    CHECK(out[0] == 12 && out[1] == 10 && out[2] == 6);
    RT(cudaFree(device));
    puts("PASS cudaGetFuncBySymbol returns the Driver function, verified name, module and GPU output");
    return function;
}

static void check_rejected(cudaGraphExec_t exec, cudaStream_t stream, unsigned *p)
{
    p[1] = 0x98765432;
    p[2] = 0x12345678;
    REJECT(cudaGraphLaunch(exec, stream), cudaErrorInvalidResourceHandle);
    RT(cudaStreamSynchronize(stream));
    CHECK(p[1] == 0x98765432 && p[2] == 0x12345678);
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    FILE *file = fopen(argv[1], "rb");
    CHECK(file && !fseek(file, 0, SEEK_END));
    long n = ftell(file);
    CHECK(n > 0 && !fseek(file, 0, SEEK_SET));
    void *image = malloc((size_t)n);
    CHECK(image && fread(image, 1, (size_t)n, file) == (size_t)n);
    fclose(file);

    void **registration = load_image(image);
    cudaStream_t stream;
    unsigned *p;
    const size_t bytes = sizeof(*p);
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaFunction_t function = launch_by_symbol(stream);
    RT(cudaMallocHost((void **)&p, 4 * bytes));
    p[0] = 71;
    p[3] = 83;
    void *before, *after;
    RT(cudaGetSymbolAddress(&before, symbol));

    cudaGraph_t graph, clone, captured;
    cudaGraphExec_t exec, cloned, recorded;
    cudaGraphNode_t marker, write, read;
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddMemcpyNode1D(&marker, graph, NULL, 0, p + 1, p, bytes, cudaMemcpyHostToHost));
    RT(cudaGraphAddMemcpyNodeToSymbol(&write, graph, &marker, 1, symbol, p + 3, bytes, bytes,
                                      cudaMemcpyHostToDevice));
    RT(cudaGraphAddMemcpyNodeFromSymbol(&read, graph, &write, 1, p + 2, symbol, bytes, bytes,
                                        cudaMemcpyDeviceToHost));
    RT(cudaGraphInstantiate(&exec, graph, 0));
    RT(cudaGraphClone(&clone, graph));
    RT(cudaGraphInstantiate(&cloned, clone, 0));
    RT(cudaGraphDestroy(clone));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(p[1] == 71 && p[2] == 83);

    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    RT(cudaMemcpyFromSymbolAsync(p + 2, symbol, bytes, bytes, cudaMemcpyDeviceToHost, stream));
    RT(cudaStreamEndCapture(stream, &captured));
    RT(cudaGraphInstantiate(&recorded, captured, 0));
    RT(cudaGraphDestroy(captured));
    p[2] = 0;
    RT(cudaGraphLaunch(recorded, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(p[2] == 83);

    __cudaUnregisterFatBinary(registration);
    RT(cudaGetLastError());
    const char *name = NULL;
    CHECK(cuFuncGetName(&name, (CUfunction)function) != CUDA_SUCCESS);
    cudaFunction_t unloaded = NULL;
    REJECT(cudaGetFuncBySymbol(&unloaded, entry), cudaErrorInvalidDeviceFunction);
    CHECK(!unloaded);
    check_rejected(exec, stream, p);
    check_rejected(cloned, stream, p);
    check_rejected(recorded, stream, p);
    REJECT(cudaGraphMemcpyNodeSetParamsToSymbol(write, symbol, p, bytes, 0, cudaMemcpyDefault),
           cudaErrorInvalidSymbol);

    registration = load_image(image);
    RT(cudaGetSymbolAddress(&after, symbol));
    check_rejected(exec, stream, p);
    check_rejected(cloned, stream, p);
    check_rejected(recorded, stream, p);
    REJECT(cudaGraphExecMemcpyNodeSetParamsFromSymbol(exec, read, p + 2, symbol, bytes, 0,
                                                      cudaMemcpyDefault), cudaErrorInvalidValue);
    RT(cudaMemcpyFromSymbol(p + 2, symbol, bytes, bytes, cudaMemcpyDeviceToHost));
    CHECK(p[2] == 9);
    CHECK(launch_by_symbol(stream) != function);
    printf("PASS stale source, destination, clone and capture rejected before writes, device address reused=%s\n",
           before == after ? "yes" : "no");

    RT(cudaGraphMemcpyNodeSetParamsToSymbol(write, symbol, p, bytes, 0, cudaMemcpyDefault));
    RT(cudaGraphMemcpyNodeSetParamsFromSymbol(read, p + 2, symbol, bytes, 0, cudaMemcpyDefault));
    cudaGraphExecUpdateResultInfo update = {0};
    REJECT(cudaGraphExecUpdate(exec, graph, &update), cudaErrorGraphExecUpdateFailure);
    CHECK(update.result == cudaGraphExecUpdateErrorParametersChanged && update.errorNode == write);
    check_rejected(exec, stream, p);
    cudaGraphExec_t fresh;
    RT(cudaGraphInstantiate(&fresh, graph, 0));
    RT(cudaGraphLaunch(fresh, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(p[1] == 71 && p[2] == 71);
    /* Use a byte-granularity slice to distinguish byte offsets from indexes.
     * The neighbouring bytes in the output and symbol must not change. */
    p[0] = 0x12345678;
    p[2] = 0xfaceface;
    RT(cudaGraphMemcpyNodeSetParamsToSymbol(write, symbol, p, 2, 1, cudaMemcpyDefault));
    RT(cudaGraphMemcpyNodeSetParamsFromSymbol(read, (char *)(p + 2) + 1, symbol, 2, 1,
                                              cudaMemcpyDefault));
    RT(cudaGraphExecUpdate(fresh, graph, &update));
    CHECK(update.result == cudaGraphExecUpdateSuccess);
    RT(cudaGraphDestroy(graph));
    RT(cudaGraphLaunch(fresh, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(p[2] == 0xfa5678ce);
    RT(cudaMemcpyFromSymbol(p + 2, symbol, bytes, 0, cudaMemcpyDefault));
    CHECK(p[2] == 0x00567847);
    puts("PASS whole-graph update, stale mapping rejection and unaligned two-byte slice with guards");
    RT(cudaGraphExecDestroy(fresh));
    RT(cudaGraphExecDestroy(recorded));
    RT(cudaGraphExecDestroy(cloned));
    RT(cudaGraphExecDestroy(exec));
    RT(cudaFreeHost(p));
    RT(cudaStreamDestroy(stream));
    __cudaUnregisterFatBinary(registration);
    RT(cudaGetLastError());
    free(image);
    puts("PASS fresh symbol resolution and replay after module registration");
    return 0;
}
