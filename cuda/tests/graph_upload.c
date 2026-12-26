#include <stdatomic.h>
#include <stdbool.h>
#include <time.h>
#include <cuda.h>
#include <cuda_runtime_api.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(c) do { if (!(c)) { \
    fprintf(stderr, "line %d failed: %s\n", __LINE__, #c); exit(1); \
} } while (0)
#define EXPECT(call, want) do { int rc_ = (int)(call); if (rc_ != (int)(want)) { \
    fprintf(stderr, "line %d: %s returned %d, expected %d\n", __LINE__, #call, rc_, \
            (int)(want)); exit(1); \
} } while (0)
#define DR(call) EXPECT(call, CUDA_SUCCESS)
#define RT(call) EXPECT(call, cudaSuccess)
#define BAD(call) EXPECT(call, CUDA_ERROR_INVALID_VALUE)
static void resolve(const char *name, int version, void *direct, int stream)
{
    void *legacy, *per_thread, *rt;
    CUdriverProcAddressQueryResult status;
    enum cudaDriverEntryPointQueryResult rstatus;
    DR(cuGetProcAddress_v2(name, &legacy, version - 1, 0, &status));
    CHECK(!legacy && status == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress_v2(name, &legacy, version, CU_GET_PROC_ADDRESS_LEGACY_STREAM, &status));
    CHECK(legacy && status == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress_v2(name, &per_thread, 12090, CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &status));
    CHECK(per_thread && (per_thread != legacy) == stream);
    RT(cudaGetDriverEntryPointByVersion(name, &rt, 12090,
         CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM, &rstatus));
    CHECK(rt == per_thread && rstatus == cudaDriverEntryPointSuccess);
#ifdef CUDA_API_PER_THREAD_DEFAULT_STREAM
    CHECK(per_thread == direct);
#else
    CHECK(legacy == direct);
#endif
}


_Static_assert(sizeof(CUDA_GRAPH_INSTANTIATE_PARAMS) == 32 &&
    offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, hUploadStream) == 8 &&
    offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, hErrNode_out) == 16 &&
    offsetof(CUDA_GRAPH_INSTANTIATE_PARAMS, result_out) == 24, "Driver ABI");
_Static_assert(sizeof(cudaGraphInstantiateParams) == 32 &&
    offsetof(cudaGraphInstantiateParams, uploadStream) == 8 &&
    offsetof(cudaGraphInstantiateParams, errNode_out) == 16 &&
    offsetof(cudaGraphInstantiateParams, result_out) == 24, "Runtime ABI");

static atomic_uint calls;
static void CUDA_CB count_host(void *data)
{
    (void)data;
    atomic_fetch_add(&calls, 1);
}

struct Gate { atomic_bool entered, release, expired; };

static bool wait_flag(atomic_bool *flag)
{
    const struct timespec pause = {.tv_nsec = 1000000};
    for (unsigned i = 0; i < 5000; ++i) {
        if (atomic_load(flag))
            return true;
        nanosleep(&pause, NULL);
    }
    return false;
}

static void CUDA_CB hold_stream(void *data)
{
    struct Gate *gate = data;
    atomic_store(&gate->entered, true);
    if (!wait_flag(&gate->release))
        atomic_store(&gate->expired, true);
}

static void test_flags(CUstream stream)
{
    CUgraph graph;
    CUgraphNode host;
    DR(cuGraphCreate(&graph, 0));
    CUDA_HOST_NODE_PARAMS node = {.fn=count_host};
    DR(cuGraphAddHostNode(&host, graph, NULL, 0, &node));

    CUgraphExec exec = NULL;
    BAD(cuGraphInstantiateWithFlags(&exec, graph, CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD));
    CUDA_GRAPH_INSTANTIATE_PARAMS p = {.flags=UINT64_C(1)<<46, .hErrNode_out=host};
    BAD(cuGraphInstantiateWithParams(&exec, graph, &p));
    CHECK(!exec && p.result_out == CUDA_GRAPH_INSTANTIATE_ERROR && !p.hErrNode_out);
    p.flags = 0;
    BAD(cuGraphInstantiateWithParams(NULL, graph, &p));
    CHECK(p.result_out == CUDA_GRAPH_INSTANTIATE_ERROR && !p.hErrNode_out);
    BAD(cuGraphInstantiateWithParams(&exec, graph, NULL));
    CHECK(!exec);
    p.flags = CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH |
              CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
    BAD(cuGraphInstantiateWithParams(&exec, graph, &p));
    p.flags = CUDA_GRAPH_INSTANTIATE_FLAG_DEVICE_LAUNCH;
    EXPECT(cuGraphInstantiateWithParams(&exec, graph, &p), CUDA_ERROR_NOT_SUPPORTED);
    CHECK(!exec && p.hErrNode_out == host &&
          p.result_out == CUDA_GRAPH_INSTANTIATE_NODE_OPERATION_NOT_SUPPORTED);
    cudaGraphInstantiateParams rt = {.flags=cudaGraphInstantiateFlagDeviceLaunch};
    EXPECT(cudaGraphInstantiateWithParams(&exec, graph, &rt), cudaErrorNotSupported);
    EXPECT(cudaGetLastError(), cudaErrorNotSupported);
    CHECK(!exec && rt.errNode_out == host &&
          rt.result_out == cudaGraphInstantiateNodeOperationNotSupported);
    CUstream dead;
    DR(cuStreamCreate(&dead, CU_STREAM_NON_BLOCKING));
    DR(cuStreamDestroy(dead));
    rt.uploadStream = dead;
    rt.flags = cudaGraphInstantiateFlagUpload;
    EXPECT(cudaGraphInstantiateWithParams(&exec, graph, &rt), cudaErrorInvalidResourceHandle);
    EXPECT(cudaGetLastError(), cudaErrorInvalidResourceHandle);
    CHECK(!exec && !rt.errNode_out && rt.result_out == cudaGraphInstantiateError);
    rt.flags = cudaGraphInstantiateFlagUseNodePriority;
    RT(cudaGraphInstantiateWithParams(&exec, graph, &rt));
    CHECK(rt.uploadStream == dead && rt.result_out == cudaGraphInstantiateSuccess && !rt.errNode_out);
    unsigned long long flags = 0;
    RT(cudaGraphExecGetFlags(exec, &flags));
    CHECK(flags == cudaGraphInstantiateFlagUseNodePriority);
    EXPECT(cuGraphUpload(exec, dead), CUDA_ERROR_INVALID_HANDLE);
    DR(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_RELAXED));
    EXPECT(cuGraphUpload(exec, stream), CUDA_ERROR_STREAM_CAPTURE_UNSUPPORTED);
    CUgraph captured = NULL;
    EXPECT(cuStreamEndCapture(stream, &captured), CUDA_ERROR_STREAM_CAPTURE_INVALIDATED);
    CHECK(!captured);
    DR(cuGraphUpload(exec, NULL));
    RT(cudaGraphUpload(exec, stream));
    DR(cuCtxSynchronize());
    CHECK(!atomic_load(&calls));
    DR(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    CHECK(atomic_load(&calls) == 1);
    DR(cuGraphExecDestroy(exec));
    BAD(cuGraphUpload(exec, stream));
    flags = 0x55;
    EXPECT(cudaGraphExecGetFlags(exec, &flags), cudaErrorInvalidValue);
    EXPECT(cudaGetLastError(), cudaErrorInvalidValue);
    CHECK(flags == 0x55);
    DR(cuGraphDestroy(graph));
    puts("PASS flags, error node, rejected streams, capture invalidation and no host execution on upload");
}

static uint64_t used_memory(void)
{
    uint64_t bytes = UINT64_MAX;
    RT(cudaDeviceGetGraphMemAttribute(0, cudaGraphMemAttrUsedMemCurrent, &bytes));
    return bytes;
}

static void test_allocation(CUstream stream)
{
    cudaGraph_t graph;
    cudaGraphNode_t node, free_node;
    RT(cudaGraphCreate(&graph, 0));
    struct cudaMemAccessDesc access = {{cudaMemLocationTypeDevice, 0}, cudaMemAccessFlagsProtReadWrite};
    struct cudaMemAllocNodeParams alloc = {
        .poolProps = {.allocType = cudaMemAllocationTypePinned,
                      .location = {cudaMemLocationTypeDevice, 0}},
        .accessDescs = &access, .accessDescCount = 1, .bytesize = 4096
    };
    RT(cudaGraphAddMemAllocNode(&node, graph, NULL, 0, &alloc));
    cudaGraphInstantiateParams params = {
        .flags = cudaGraphInstantiateFlagAutoFreeOnLaunch | cudaGraphInstantiateFlagUpload,
        .uploadStream = stream
    };
    cudaGraphExec_t exec, second;
    CUstream stale;
    DR(cuStreamCreate(&stale, CU_STREAM_NON_BLOCKING));
    DR(cuStreamDestroy(stale));
    params.uploadStream = stale;
    EXPECT(cudaGraphInstantiateWithParams(&exec, graph, &params), cudaErrorInvalidResourceHandle);
    EXPECT(cudaGetLastError(), cudaErrorInvalidResourceHandle);
    CHECK(!exec && params.result_out == cudaGraphInstantiateError);
    params.uploadStream = stream;
    RT(cudaGraphInstantiateWithParams(&exec, graph, &params));
    CHECK(!used_memory());
    EXPECT(cudaGraphInstantiateWithParams(&second, graph, &params), cudaErrorNotSupported);
    EXPECT(cudaGetLastError(), cudaErrorNotSupported);
    CHECK(!second);
    unsigned long long flags = 0;
    RT(cudaGraphExecGetFlags(exec, &flags));
    CHECK(flags == cudaGraphInstantiateFlagAutoFreeOnLaunch);
    RT(cudaGraphLaunch(exec, stream));
    CHECK(used_memory() == 4096);
    RT(cudaGraphUpload(exec, stream));
    CHECK(used_memory() == 4096);
    RT(cudaGraphLaunch(exec, stream));
    CHECK(used_memory() == 4096);
    cudaGraph_t cleanup;
    RT(cudaGraphCreate(&cleanup, 0));
    RT(cudaGraphAddMemFreeNode(&free_node, cleanup, NULL, 0, alloc.dptr));
    RT(cudaGraphInstantiate(&second, cleanup, 0));
    RT(cudaGraphLaunch(second, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(!used_memory());
    RT(cudaGraphExecDestroy(second));
    RT(cudaGraphDestroy(cleanup));
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    puts("PASS upload rollback, allocation visibility, duplicate rejection and auto-free relaunch");
}

enum { N = 257, Words = N+2, Bytes = Words * sizeof(unsigned) };
static void read_result(CUdeviceptr base, unsigned value)
{
    unsigned host[Words];
    DR(cuMemcpyDtoH(host, base, Bytes));
    CHECK(host[0] == 777 && host[N+1] == 777);
    for (unsigned i=1; i<=N; ++i)
        CHECK(host[i] == value);
}

static void captured_chain(CUfunction fn, CUstream stream, CUstream other,
                           CUdeviceptr base, CUdeviceptr right)
{
    unsigned *input, *output;
    RT(cudaMallocHost((void **)&input,Bytes));
    RT(cudaMallocHost((void **)&output,Bytes));
    CUdeviceptr left = base + sizeof(unsigned);
    unsigned n = N;
    void *args[] = {&left,&right,&left,&n};
    CUgraph graph;
    DR(cuStreamBeginCapture(stream,CU_STREAM_CAPTURE_MODE_GLOBAL));
    DR(cuMemcpyHtoDAsync(base,input,Bytes,stream));
    DR(cuLaunchKernel(fn,5,1,1,64,1,1,0,stream,args,NULL));
    DR(cuLaunchKernel(fn,5,1,1,64,1,1,0,stream,args,NULL));
    DR(cuMemcpyDtoHAsync(output,base,Bytes,stream));
    DR(cuStreamEndCapture(stream,&graph));
    CUgraphNode nodes[4];
    size_t count = 4;
    DR(cuGraphGetNodes(graph,nodes,&count));
    CHECK(count == 4);
    CUgraphExec exec;
    DR(cuGraphInstantiateWithFlags(&exec,graph,0));
    DR(cuGraphUpload(exec,other));
    for (unsigned run=0;run<4;++run) {
        unsigned enabled = run != 1;
        DR(cuGraphNodeSetEnabled(exec,nodes[2],enabled));
        for (unsigned i=0;i<Words;++i)
            input[i] = 19*run + 3*i;
        DR(cuGraphLaunch(exec,stream));
        DR(cuStreamSynchronize(stream));
        CHECK(output[0] == input[0] && output[N+1] == input[N+1]);
        for (unsigned i=1;i<=N;++i)
            CHECK(output[i] == input[i] + 3*(1+enabled));
    }
    DR(cuGraphExecDestroy(exec));
    DR(cuGraphDestroy(graph));
    RT(cudaFreeHost(input));
    RT(cudaFreeHost(output));
    puts("PASS captured copies and dependent kernels, changing inputs, disabled and re-enabled node");
}

/* An uploaded group's arguments are immutable, but the function's shared
 * limit and the lifetime of its module can change between launches. */
static void test_revalidation(const char *path, CUstream stream)
{
    CUlibrary library;
    CUkernel kernel;
    CUfunction fn;
    DR(cuLibraryLoadFromFile(&library, path, NULL, NULL, 0, NULL, NULL, 0));
    DR(cuLibraryGetKernel(&kernel, library, "vector_add"));
    DR(cuKernelGetFunction(&fn, kernel));
    const CUfunction_attribute shared = CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES;
    DR(cuKernelSetAttribute(shared, 256, kernel, 0));
    unsigned *host;
    CUdeviceptr x, y;
    DR(cuMemAllocHost((void **)&host, Bytes));
    DR(cuMemAlloc(&x, Bytes));
    DR(cuMemAlloc(&y, Bytes));
    DR(cuMemsetD32(y, 3, Words));
    DR(cuMemsetD32(x, 777, Words));
    for (unsigned i = 0; i < Words; ++i)
        host[i] = (i == 0 || i == Words - 1) ? 777 : 10;
    CUdeviceptr middle = x + sizeof(unsigned);
    unsigned n = N;
    void *args[] = {&middle, &y, &middle, &n};
    CUgraph graph;
    CUgraphExec exec;
    DR(cuStreamBeginCapture(stream, CU_STREAM_CAPTURE_MODE_GLOBAL));
    DR(cuMemcpyHtoDAsync(x, host, Bytes, stream));
    DR(cuLaunchKernel(fn, 5,1,1, 64,1,1, 0, stream, args, NULL));
    DR(cuLaunchKernel(fn, 5,1,1, 64,1,1, 256, stream, args, NULL));
    DR(cuStreamEndCapture(stream, &graph));
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    DR(cuGraphUpload(exec, stream));
    DR(cuGraphDestroy(graph));
    DR(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    read_result(x, 16);

    for (unsigned i = 1; i <= N; ++i)
        host[i] = 20;
    DR(cuKernelSetAttribute(shared, 128, kernel, 0));
    BAD(cuGraphLaunch(exec, stream));
    BAD(cuGraphUpload(exec, stream));
    DR(cuStreamSynchronize(stream));
    read_result(x, 16);
    DR(cuKernelSetAttribute(shared, 256, kernel, 0));
    DR(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    read_result(x, 26);
    for (unsigned i = 1; i <= N; ++i)
        host[i] = 30;
    DR(cuFuncSetAttribute(fn, shared, 64));
    DR(cuKernelSetAttribute(shared, 512, kernel, 0));
    BAD(cuGraphUpload(exec, stream));
    BAD(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    read_result(x, 26);
    DR(cuFuncSetAttribute(fn, shared, 256));
    DR(cuGraphUpload(exec, stream));
    DR(cuGraphLaunch(exec, stream));
    DR(cuStreamSynchronize(stream));
    read_result(x, 36);
    DR(cuLibraryUnload(library));
    EXPECT(cuGraphLaunch(exec, stream), CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuGraphUpload(exec, stream), CUDA_ERROR_INVALID_HANDLE);
    DR(cuStreamSynchronize(stream));
    read_result(x, 36);
    DR(cuGraphExecDestroy(exec));
    DR(cuMemFreeHost(host));
    DR(cuMemFree(y));
    DR(cuMemFree(x));
    puts("PASS cached group revalidates dynamic shared limits and library lifetime before any writes");
}

static void test_kernels(const char *path, CUstream stream, CUstream other)
{
    CUmodule module;
    CUfunction fn;
    DR(cuModuleLoad(&module,path));
    DR(cuModuleGetFunction(&fn,module,"vector_add"));
    CUdeviceptr base, right;
    DR(cuMemAlloc(&base, Bytes));
    DR(cuMemAlloc(&right, Bytes));
    CUdeviceptr left = base + sizeof(unsigned);
    unsigned n = N;
    void *args[] = {&left,&right,&left,&n};
    CUDA_KERNEL_NODE_PARAMS kernel = {
        .func=fn, .gridDimX=5, .gridDimY=1, .gridDimZ=1,
        .blockDimX=64, .blockDimY=1, .blockDimZ=1, .kernelParams=args
    };
    CUgraph graph;
    CUgraphNode node;
    DR(cuGraphCreate(&graph,0));
    DR(cuGraphAddKernelNode(&node,graph,NULL,0,&kernel));
    DR(cuMemsetD32(right,3,Words));
    captured_chain(fn,stream,other,base,right);
    /* Exercise the 64-command boundary and invalidate an interior kernel
     * while the previous launch still holds the prepared commands. */
    CUgraph chain;
    CUgraphNode links[65];
    CUgraphExec long_exec;
    DR(cuGraphCreate(&chain,0));
    for (size_t i=0;i<65;++i)
        DR(cuGraphAddKernelNode(&links[i],chain,i ? &links[i-1] : NULL,i ? 1 : 0,&kernel));
    /* Inference plugins can launch and update without ever calling Upload.
     * Check both sides of the first-use group boundary, including a live
     * snapshot replaced while earlier launches are still outstanding. */
    DR(cuGraphInstantiateWithFlags(&long_exec,chain,0));
    DR(cuMemsetD32(base,777,Words));
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphLaunch(long_exec,stream));
    CUgraphExecUpdateResultInfo refresh = {0};
    DR(cuGraphExecUpdate_v2(long_exec,chain,&refresh));
    CHECK(refresh.result == CU_GRAPH_EXEC_UPDATE_SUCCESS);
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphNodeSetEnabled(long_exec,links[17],0));
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphExecDestroy(long_exec));
    DR(cuStreamSynchronize(stream));
    read_result(base,777 + (65*3+64)*3);
    puts("PASS 65 kernels without upload, replay, live update and partial invalidation");
    DR(cuGraphInstantiateWithFlags(&long_exec,chain,0));
    DR(cuMemsetD32(base,777,Words));
    DR(cuGraphUpload(long_exec,stream));
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphNodeSetEnabled(long_exec,links[17],0));
    DR(cuGraphUpload(long_exec,stream));
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphNodeSetEnabled(long_exec,links[17],1));
    DR(cuGraphUpload(long_exec,stream));
    DR(cuGraphLaunch(long_exec,stream));
    DR(cuGraphExecDestroy(long_exec));
    DR(cuGraphDestroy(chain));
    DR(cuStreamSynchronize(stream));
    read_result(base,777 + (65+64+65)*3);
    puts("PASS 65 dependent kernels, group boundary, in-flight invalidation and re-enable");
    DR(cuMemsetD32(base,777,Words));

    struct Gate gate = {0};
    DR(cuLaunchHostFunc(stream,hold_stream,&gate));
    CHECK(wait_flag(&gate.entered));
    CUDA_GRAPH_INSTANTIATE_PARAMS p = {
        .flags=CUDA_GRAPH_INSTANTIATE_FLAG_UPLOAD | CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY,
        .hUploadStream=stream, .hErrNode_out=node
    };
    CUgraphExec exec;
    DR(cuGraphInstantiateWithParams(&exec,graph,&p));
    CHECK(p.result_out == CUDA_GRAPH_INSTANTIATE_SUCCESS && !p.hErrNode_out &&
          p.hUploadStream == stream && p.flags == 10);
    cuuint64_t flags = 0;
    DR(cuGraphExecGetFlags(exec,&flags));
    CHECK(flags == CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY);
    CUevent ready;
    DR(cuEventCreate(&ready, CU_EVENT_DISABLE_TIMING));
    DR(cuEventRecord(ready,stream));
    EXPECT(cuEventQuery(ready),CUDA_ERROR_NOT_READY);
    RT(cudaGraphUpload(exec,other));
    EXPECT(cuStreamQuery(other),CUDA_ERROR_NOT_READY);
    CHECK(!atomic_load(&gate.expired));
    atomic_store(&gate.release,true);
    DR(cuEventSynchronize(ready));
    DR(cuStreamSynchronize(other));
    read_result(base,777);
    puts("PASS ordered nonblocking upload behind host gate, second stream pending, data untouched");

    for (int i=0;i<16;++i)
        DR(cuGraphLaunch(exec,i%2 ? stream : other));
    DR(cuCtxSynchronize());
    read_result(base,825);
    /* Changing device contents must remain visible without re-uploading. */
    DR(cuMemsetD32(right,5,Words));
    RT(cudaGraphLaunch(exec,other));
    RT(cudaStreamSynchronize(other));
    read_result(base,830);

    CUdeviceptr alternate;
    DR(cuMemAlloc(&alternate,Bytes));
    DR(cuMemsetD32(alternate,11,Words));
    CUdeviceptr previous = right;
    right = alternate;
    DR(cuGraphExecKernelNodeSetParams(exec,node,&kernel));
    DR(cuGraphLaunch(exec,stream));
    DR(cuStreamSynchronize(stream));
    read_result(base,841);
    RT(cudaGraphUpload(exec,other));
    DR(cuGraphLaunch(exec,stream));
    DR(cuStreamSynchronize(stream));
    read_result(base,852);
    cudaGraphExecUpdateResultInfo update = {0};
    RT(cudaGraphExecUpdate(exec,graph,&update));
    CHECK(update.result == cudaGraphExecUpdateSuccess);
    DR(cuGraphExecGetFlags(exec,&flags));
    CHECK(flags == CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY);
    DR(cuGraphUpload(exec,stream));
    DR(cuGraphLaunch(exec,other));
    DR(cuStreamSynchronize(other));
    read_result(base,857);
    puts("PASS 16 queued launches, changed buffer contents, kernel edit, re-upload and whole graph update");

    CUgraph parent;
    CUgraphNode child;
    DR(cuGraphCreate(&parent,0));
    DR(cuGraphAddChildGraphNode(&child,parent,NULL,0,graph));
    cudaGraphInstantiateParams rt = {.flags=cudaGraphInstantiateFlagUpload};
    CUgraphExec nested;
    RT(cudaGraphInstantiateWithParams(&nested,parent,&rt));
    CHECK(!rt.uploadStream && rt.result_out == cudaGraphInstantiateSuccess);
    DR(cuGraphDestroy(parent));
    RT(cudaGraphLaunch(nested,stream));
    RT(cudaGraphExecDestroy(nested));
    DR(cuStreamSynchronize(stream));
    read_result(base,862);
    /* A failed upload after one good command must release its staging
     * references without launching that command or disturbing other execs. */
    CUmodule temporary;
    CUgraphNode second;
    DR(cuModuleLoad(&temporary,path));
    DR(cuModuleGetFunction(&kernel.func,temporary,"vector_add"));
    DR(cuGraphAddKernelNode(&second,graph,&node,1,&kernel));
    CUgraphExec broken;
    DR(cuGraphInstantiateWithFlags(&broken,graph,0));
    DR(cuModuleUnload(temporary));
    EXPECT(cuGraphUpload(broken,stream),CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuGraphLaunch(broken,stream),CUDA_ERROR_INVALID_HANDLE);
    DR(cuGraphExecDestroy(broken));
    DR(cuStreamSynchronize(stream));
    read_result(base,862);
    DR(cuGraphDestroy(graph));
    DR(cuModuleUnload(module));
    EXPECT(cuGraphUpload(exec,stream),CUDA_ERROR_INVALID_HANDLE);
    EXPECT(cuGraphLaunch(exec,stream),CUDA_ERROR_INVALID_HANDLE);
    DR(cuGraphExecDestroy(exec));
    DR(cuEventDestroy(ready));
    DR(cuMemFree(alternate));
    DR(cuMemFree(previous));
    DR(cuMemFree(base));
    puts("PASS nested upload, in-flight exec destruction and stale module rejection");
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    DR(cuInit(0));
    CUcontext primary;
    DR(cuDevicePrimaryCtxRetain(&primary,0));
    DR(cuCtxSetCurrent(primary));
    resolve("cuGraphInstantiateWithParams",12000,(void *)cuGraphInstantiateWithParams,1);
    resolve("cuGraphExecGetFlags",12000,(void *)cuGraphExecGetFlags,0);
    resolve("cuGraphUpload",11010,(void *)cuGraphUpload,1);
    CUstream stream,other;
    DR(cuStreamCreate(&stream,CU_STREAM_NON_BLOCKING));
    DR(cuStreamCreate(&other,CU_STREAM_NON_BLOCKING));
    test_flags(stream);
    test_allocation(stream);
    test_revalidation(argv[1],stream);
    test_kernels(argv[1],stream,other);
    DR(cuStreamDestroy(other));
    DR(cuStreamDestroy(stream));
    DR(cuCtxSetCurrent(NULL));
    DR(cuDevicePrimaryCtxRelease(0));
    return 0;
}
