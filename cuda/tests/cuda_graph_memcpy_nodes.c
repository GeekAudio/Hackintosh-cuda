#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d: %s failed\n", __LINE__, #test); \
        return 1; \
    } \
} while (0)

#define RT(call) CHECK((call) == cudaSuccess)
#define DR(call) CHECK((call) == CUDA_SUCCESS)

static int linear_nodes(cudaStream_t stream, cudaStream_t observer)
{
    enum { bytes = 97 };
    unsigned char source[bytes], replacement[bytes];
    unsigned char *staging = NULL, *output = NULL, *a = NULL, *b = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL, edited = NULL;
    cudaGraphNode_t host = NULL, input = NULL, copy = NULL, read = NULL;
    cudaEvent_t copied = NULL;
    RT(cudaMallocHost((void **)&staging, bytes));
    RT(cudaMallocHost((void **)&output, bytes));
    RT(cudaMalloc((void **)&a, bytes));
    RT(cudaMalloc((void **)&b, bytes));
    RT(cudaEventCreateWithFlags(&copied, cudaEventDisableTiming));
    for (size_t i = 0; i < bytes; ++i) {
        source[i] = (unsigned char)(i * 17u + 9u);
        replacement[i] = (unsigned char)(i * 11u + 5u);
    }
    memset(staging, 0, bytes);
    memset(output, 0, bytes);
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphAddMemcpyNode1D(&host, graph, NULL, 0, staging, source, bytes, cudaMemcpyHostToHost));
    RT(cudaGraphAddMemcpyNode1D(&input, graph, &host, 1, a, staging, bytes, cudaMemcpyDefault));
    RT(cudaGraphAddMemcpyNode1D(&copy, graph, &input, 1, b, a, bytes, cudaMemcpyDeviceToDevice));
    RT(cudaGraphAddMemcpyNode1D(&read, graph, &copy, 1, output, b, bytes, cudaMemcpyDeviceToHost));
    RT(cudaGraphInstantiate(&exec, graph, 0));

    /* An edit of the source graph and a later executable update are separate. */
    RT(cudaGraphMemcpyNodeSetParams1D(host, staging, replacement, bytes, cudaMemcpyHostToHost));
    RT(cudaGraphInstantiate(&edited, graph, 0));
    CHECK(cudaGraphExecMemcpyNodeSetParams1D(exec, host, staging, replacement, 0,
                                             cudaMemcpyHostToHost) == cudaErrorInvalidValue);
    CHECK(cudaGraphExecMemcpyNodeSetParams1D(exec, host, a, staging, bytes,
                                             cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
    CHECK(cudaGraphMemcpyNodeSetParams1D(copy, a + 1, a, bytes - 1,
                                         cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue);
    CHECK(cudaGraphMemcpyNodeSetParams1D(copy, b + 1, a, bytes,
                                         cudaMemcpyDeviceToDevice) == cudaErrorInvalidValue);
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaEventRecord(copied, stream));
    RT(cudaStreamWaitEvent(observer, copied, 0));
    RT(cudaStreamSynchronize(observer));
    CHECK(memcmp(output, source, bytes) == 0);
    RT(cudaGraphLaunch(edited, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(memcmp(output, replacement, bytes) == 0);

    cudaGraphExecUpdateResultInfo update = {0};
    RT(cudaGraphExecUpdate(exec, graph, &update));
    CHECK(update.result == cudaGraphExecUpdateSuccess);
    RT(cudaGraphExecMemcpyNodeSetParams1D(exec, host, staging, source, bytes, cudaMemcpyHostToHost));
    struct cudaMemcpy3DParms reported = {0};
    RT(cudaGraphMemcpyNodeGetParams(host, &reported));
    CHECK(reported.kind == cudaMemcpyHostToHost && reported.srcPtr.ptr == replacement);
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(memcmp(output, source, bytes) == 0);
    RT(cudaGraphExecDestroy(edited));
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaEventDestroy(copied));
    RT(cudaFree(a));
    RT(cudaFree(b));
    RT(cudaFreeHost(staging));
    RT(cudaFreeHost(output));
    puts("PASS explicit HtoH/HtoD/DtoD/DtoH, cross-stream wait, graph and exec updates, error rollback");
    return 0;
}

static int volume_nodes(cudaStream_t stream)
{
    enum { pitch = 16, rows = 5, slices = 3, bytes = pitch * rows * slices };
    unsigned char *source = NULL, *output = NULL, *device = NULL;
    unsigned char expected[bytes];
    memset(expected, 0x9b, sizeof(expected));
    CUcontext context = NULL;
    CUgraph graph = NULL, clone = NULL;
    CUgraphNode upload = NULL, download = NULL, cloned_upload = NULL;
    CUgraphExec exec = NULL;
    DR(cuCtxGetCurrent(&context));
    RT(cudaMallocHost((void **)&source, bytes));
    RT(cudaMallocHost((void **)&output, bytes));
    RT(cudaMalloc((void **)&device, bytes));
    for (size_t i = 0; i < bytes; ++i)
        source[i] = (unsigned char)(i * 7 + 23);
    memset(output, 0x9b, bytes);
    const CUDA_MEMCPY3D write = {
        .srcXInBytes = 3, .srcY = 1, .srcZ = 1, .srcMemoryType = CU_MEMORYTYPE_HOST,
        .srcHost = source, .srcPitch = pitch, .srcHeight = rows,
        .dstXInBytes = 5, .dstY = 2, .dstMemoryType = CU_MEMORYTYPE_DEVICE,
        .dstDevice = (CUdeviceptr)(uintptr_t)device, .dstPitch = pitch, .dstHeight = rows,
        .WidthInBytes = 7, .Height = 2, .Depth = 2
    };
    struct cudaMemcpy3DParms read = {
        .srcPos = {5, 2, 0}, .srcPtr = {device, pitch, pitch, rows},
        .dstPos = {2, 1, 1}, .dstPtr = {output, pitch, pitch, rows},
        .extent = {7, 2, 2}, .kind = cudaMemcpyDeviceToHost
    };
    DR(cuGraphCreate(&graph, 0));
    DR(cuGraphAddMemcpyNode(&upload, graph, NULL, 0, &write, context));
    RT(cudaGraphAddMemcpyNode(&download, graph, &upload, 1, &read));
    DR(cuGraphClone(&clone, graph));
    DR(cuGraphNodeFindInClone(&cloned_upload, upload, clone));
    CUDA_MEMCPY3D got = {0};
    DR(cuGraphMemcpyNodeGetParams(cloned_upload, &got));
    CHECK(got.srcZ == 1 && got.dstXInBytes == 5 && got.Depth == 2 && got.srcHost == source);
    DR(cuGraphDestroy(clone));
    DR(cuGraphInstantiateWithFlags(&exec, graph, 0));
    CHECK(cuGraphExecMemcpyNodeSetParams(exec, upload, &write, context) == CUDA_ERROR_INVALID_VALUE);

    CUDA_MEMCPY3D update = write;
    update.srcXInBytes = 4;
    DR(cuGraphMemcpyNodeSetParams(upload, &update));
    read.dstPos.x = 3;
    RT(cudaGraphMemcpyNodeSetParams(download, &read));
    DR(cuGraphMemcpyNodeGetParams(upload, &got));
    CHECK(got.srcXInBytes == 4);
    for (size_t z = 0; z < 2; ++z)
        for (size_t y = 0; y < 2; ++y)
            memcpy(expected + ((z + 1) * rows + y + 1) * pitch + 2,
                   source + ((z + 1) * rows + y + 1) * pitch + 3, 7);
    DR(cuGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(memcmp(output, expected, bytes) == 0);

    CUgraphExecUpdateResultInfo info = {0};
    DR(cuGraphExecUpdate(exec, graph, &info));
    CHECK(info.result == CU_GRAPH_EXEC_UPDATE_SUCCESS);
    memset(output, 0x9b, bytes);
    memset(expected, 0x9b, bytes);
    for (size_t z = 0; z < 2; ++z)
        for (size_t y = 0; y < 2; ++y)
            memcpy(expected + ((z + 1) * rows + y + 1) * pitch + 3,
                   source + ((z + 1) * rows + y + 1) * pitch + 4, 7);
    DR(cuGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(memcmp(output, expected, bytes) == 0);
    DR(cuGraphExecDestroy(exec));
    DR(cuGraphDestroy(graph));
    RT(cudaFree(device));
    RT(cudaFreeHost(source));
    RT(cudaFreeHost(output));
    puts("PASS pitched 3D Driver and Runtime nodes, offsets, padding, clone and multidimensional graph update");
    return 0;
}

static int captured_node(cudaStream_t stream)
{
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    cudaGraphNode_t upload = NULL;
    void *device = NULL;
    unsigned char *input = NULL;
    unsigned char output[48];
    RT(cudaMalloc(&device, sizeof(output)));
    RT(cudaMallocHost((void **)&input, sizeof(output)));
    memset(input, 0xc9, sizeof(output));
    RT(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    RT(cudaMemcpyAsync(device, input, sizeof(output), cudaMemcpyHostToDevice, stream));
    RT(cudaStreamEndCapture(stream, &graph));
    size_t count = 1;
    RT(cudaGraphGetNodes(graph, &upload, &count));
    CHECK(count == 1 && upload);
    struct cudaMemcpy3DParms params = {0};
    RT(cudaGraphMemcpyNodeGetParams(upload, &params));
    CHECK(params.srcPtr.ptr == input && params.dstPtr.ptr == device &&
          params.extent.width == sizeof(output) && params.kind == cudaMemcpyHostToDevice);
    RT(cudaGraphInstantiate(&exec, graph, 0));
    RT(cudaGraphExecMemcpyNodeSetParams(exec, upload, &params));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    RT(cudaMemcpy(output, device, sizeof(output), cudaMemcpyDeviceToHost));
    CHECK(memcmp(input, output, sizeof(output)) == 0);
    RT(cudaGraphExecDestroy(exec));
    RT(cudaGraphDestroy(graph));
    RT(cudaFree(device));
    RT(cudaFreeHost(input));
    puts("PASS captured linear node query and executable update");
    return 0;
}

static int graph_allocation_copy(cudaStream_t stream)
{
    enum { bytes = 1024 };
    cudaGraph_t graph = NULL, foreign = NULL;
    cudaGraphExec_t exec = NULL;
    cudaGraphNode_t alloc = NULL, upload = NULL, download = NULL, release = NULL;
    unsigned char *input = NULL, *output = NULL;
    RT(cudaMallocHost((void **)&input, bytes));
    RT(cudaMallocHost((void **)&output, bytes));
    memset(input, 0x76, bytes);
    memset(output, 0, bytes);
    RT(cudaGraphCreate(&graph, 0));
    struct cudaMemAllocNodeParams allocation = {
        .poolProps = {
            .allocType = cudaMemAllocationTypePinned, .location = {cudaMemLocationTypeDevice, 0}
        },
        .bytesize = bytes
    };
    RT(cudaGraphAddMemAllocNode(&alloc, graph, NULL, 0, &allocation));
    CHECK(cudaMemset(allocation.dptr, 0, bytes) != cudaSuccess);
    (void)cudaGetLastError();
    RT(cudaGraphCreate(&foreign, 0));
    CHECK(cudaGraphAddMemcpyNode1D(&upload, foreign, NULL, 0, allocation.dptr, input,
                                    bytes, cudaMemcpyHostToDevice) == cudaErrorInvalidValue);
    RT(cudaGraphDestroy(foreign));
    RT(cudaGraphAddMemcpyNode1D(&upload, graph, &alloc, 1, allocation.dptr, input,
                                bytes, cudaMemcpyHostToDevice));
    RT(cudaGraphAddMemcpyNode1D(&download, graph, &upload, 1, output, allocation.dptr,
                                bytes, cudaMemcpyDeviceToHost));
    RT(cudaGraphAddMemFreeNode(&release, graph, &download, 1, allocation.dptr));
    RT(cudaGraphInstantiate(&exec, graph, 0));
    RT(cudaGraphDestroy(graph));
    for (unsigned char pattern = 1; pattern <= 2; ++pattern) {
        memset(input, pattern, bytes);
        RT(cudaGraphLaunch(exec, stream));
        RT(cudaStreamSynchronize(stream));
        CHECK(memcmp(input, output, bytes) == 0);
    }
    RT(cudaGraphExecDestroy(exec));
    RT(cudaFreeHost(input));
    RT(cudaFreeHost(output));
    puts("PASS memcpy nodes replay across graph-owned allocation and free after source graph deletion");
    return 0;
}

int main(void)
{
    RT(cudaSetDevice(0));
    void *entry = NULL;
    CUdriverProcAddressQueryResult query;
    DR(cuGetProcAddress("cuGraphAddMemcpyNode", &entry, 10000, 0, &query));
    CHECK(query == CU_GET_PROC_ADDRESS_SUCCESS && entry);
    DR(cuGetProcAddress("cuGraphExecMemcpyNodeSetParams", &entry, 10010, 0, &query));
    CHECK(query == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT && !entry);
    DR(cuGetProcAddress("cuGraphExecMemcpyNodeSetParams", &entry, 10020, 0, &query));
    CHECK(query == CU_GET_PROC_ADDRESS_SUCCESS && entry);
    cudaStream_t stream = NULL, observer = NULL;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    RT(cudaStreamCreateWithFlags(&observer, cudaStreamNonBlocking));
    CHECK(linear_nodes(stream, observer) == 0);
    CHECK(volume_nodes(stream) == 0);
    CHECK(captured_node(stream) == 0);
    CHECK(graph_allocation_copy(stream) == 0);
    RT(cudaStreamDestroy(observer));
    RT(cudaStreamDestroy(stream));
    return 0;
}
