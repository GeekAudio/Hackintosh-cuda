#include <cuda.h>
#include <cuda_runtime_api.h>

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(CUgraphNodeParams) == 256, "CUDA Driver generic descriptor size");
_Static_assert(sizeof(struct cudaGraphNodeParams) == 256, "CUDA Runtime generic descriptor size");
_Static_assert(offsetof(CUgraphNodeParams, memcpy.copyParams) == 32, "Driver copy descriptor offset");
_Static_assert(offsetof(struct cudaGraphNodeParams, memcpy.copyParams) == 32, "Runtime copy descriptor offset");
_Static_assert(sizeof(CUDA_KERNEL_NODE_PARAMS_v3) == 72, "Driver kernel V3 size");
_Static_assert(sizeof(struct cudaKernelNodeParamsV2) == 56, "Runtime kernel V2 size");
_Static_assert(offsetof(CUgraphNodeParams, alloc.dptr) == 128, "Driver graph allocation output offset");
_Static_assert(offsetof(struct cudaGraphNodeParams, alloc.dptr) == 128, "Runtime graph allocation output offset");

#define CHECK(test) do { \
    if (!(test)) { \
        fprintf(stderr, "line %d: %s failed\n", __LINE__, #test); \
        return 1; \
    } \
} while (0)
#define RT(call) CHECK((call) == cudaSuccess)
#define DR(call) CHECK((call) == CUDA_SUCCESS)

enum { elements = 8, guarded_elements = elements + 2 };

struct Observation {
    const uint32_t *data;
    unsigned int calls;
    uint32_t first;
};

static void CUDART_CB observe(void *opaque)
{
    struct Observation *observation = opaque;
    observation->first = observation->data[1];
    ++observation->calls;
}

static void CUDART_CB increment(void *opaque)
{
    ++*(unsigned int *)opaque;
}

static struct cudaGraphNodeParams runtime_copy(void *dst, const void *src, size_t bytes,
                                               enum cudaMemcpyKind kind)
{
    return (struct cudaGraphNodeParams){
        .type = cudaGraphNodeTypeMemcpy,
        .memcpy = {.copyParams = {
            .srcPtr = {(void *)src, bytes, bytes, 1},
            .dstPtr = {dst, bytes, bytes, 1}, .extent = {bytes, 1, 1}, .kind = kind
        }}
    };
}

static int verify(cudaGraphExec_t exec, cudaStream_t stream, const uint32_t *actual,
                  const uint32_t *a, const uint32_t *b, size_t count, uint32_t guard)
{
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    CHECK(actual[0] == guard);
    for (size_t i = 0; i < guarded_elements - 1; ++i) {
        const uint32_t expected = i < count ? a[i] + b[i] : guard;
        CHECK(actual[i + 1] == expected);
    }
    return 0;
}

static int mixed_graph(const char *cubin, cudaStream_t stream)
{
    const size_t input_bytes = elements * sizeof(uint32_t);
    const size_t output_bytes = guarded_elements * sizeof(uint32_t);
    const uint32_t base_guard = UINT32_C(0xabababab), exec_guard = UINT32_C(0x74747474);
    uint32_t *a = NULL, *alt = NULL, *actual = NULL, *dev_a = NULL, *dev_b = NULL, *dev_out = NULL;
    uint32_t b[elements];
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction function = NULL;
    cudaLibrary_t library = NULL;
    cudaKernel_t runtime_kernel = NULL;
    DR(cuCtxGetCurrent(&context));
    DR(cuModuleLoad(&module, cubin));
    DR(cuModuleGetFunction(&function, module, "vector_add"));
    RT(cudaLibraryLoadFromFile(&library, cubin, NULL, NULL, 0, NULL, NULL, 0));
    RT(cudaLibraryGetKernel(&runtime_kernel, library, "vector_add"));
    RT(cudaMallocHost((void **)&a, input_bytes));
    RT(cudaMallocHost((void **)&alt, input_bytes));
    RT(cudaMallocHost((void **)&actual, output_bytes));
    RT(cudaMalloc((void **)&dev_a, input_bytes));
    RT(cudaMalloc((void **)&dev_b, input_bytes));
    RT(cudaMalloc((void **)&dev_out, output_bytes));
    for (size_t i = 0; i < elements; ++i) {
        a[i] = (uint32_t)(i * 10 + 3);
        alt[i] = (uint32_t)(i * 7 + 199);
        b[i] = (uint32_t)(i * 13 + 26);
    }
    RT(cudaMemcpy(dev_b, b, input_bytes, cudaMemcpyHostToDevice));
    cudaEvent_t original_event = NULL, exec_event = NULL, source_event = NULL;
    RT(cudaEventCreateWithFlags(&original_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&exec_event, cudaEventDisableTiming));
    RT(cudaEventCreateWithFlags(&source_event, cudaEventDisableTiming));
    cudaGraph_t graph = NULL, first_child = NULL, updated_child = NULL;
    RT(cudaGraphCreate(&graph, 0));
    RT(cudaGraphCreate(&first_child, 0));
    RT(cudaGraphCreate(&updated_child, 0));
    unsigned int original_child_calls = 0, updated_child_calls = 0;
    cudaGraphNode_t child_host = NULL, root = NULL, fill_node = NULL, upload = NULL;
    cudaGraphNode_t record = NULL, wait = NULL, kernel = NULL, download = NULL, host = NULL, child = NULL;
    struct cudaGraphNodeParams callback_params = {
        .type = cudaGraphNodeTypeHost, .host = {increment, &original_child_calls}
    };
    RT(cudaGraphAddNode(&child_host, first_child, NULL, 0, &callback_params));
    callback_params.host.userData = &updated_child_calls;
    RT(cudaGraphAddNode(&child_host, updated_child, NULL, 0, &callback_params));

    CUgraphNodeParams driver = {.type = CU_GRAPH_NODE_TYPE_EMPTY};
    DR(cuGraphAddNode(&root, graph, NULL, 0, &driver));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_MEMSET, .memset = {
        .dst = (CUdeviceptr)(uintptr_t)dev_out, .value = base_guard,
        .elementSize = sizeof(base_guard), .width = guarded_elements,
        .height = 1, .ctx = context
    }};
    DR(cuGraphAddNode_v2(&fill_node, graph, &root, NULL, 1, &driver));
    struct cudaGraphNodeParams runtime = runtime_copy(dev_a, a, input_bytes, cudaMemcpyDefault);
    RT(cudaGraphAddNode(&upload, graph, &root, 1, &runtime));
    runtime = (struct cudaGraphNodeParams){
        .type = cudaGraphNodeTypeEventRecord, .eventRecord = {original_event}
    };
    RT(cudaGraphAddNode(&record, graph, &upload, 1, &runtime));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_WAIT_EVENT, .eventWait = {original_event}};
    DR(cuGraphAddNode(&wait, graph, &record, 1, &driver));

    CUdeviceptr A = (CUdeviceptr)(uintptr_t)dev_a;
    CUdeviceptr B = (CUdeviceptr)(uintptr_t)dev_b;
    CUdeviceptr C = (CUdeviceptr)(uintptr_t)(dev_out + 1);
    unsigned int elements_to_add = elements;
    void *arguments[] = {&A, &B, &C, &elements_to_add};
    runtime = (struct cudaGraphNodeParams){.type = cudaGraphNodeTypeKernel, .kernel = {
        .func = (void *)runtime_kernel, .gridDim = {1, 1, 1}, .blockDim = {32, 1, 1},
        .kernelParams = arguments
    }};
    cudaGraphNode_t kernel_deps[] = {wait, fill_node};
    const cudaGraphEdgeData default_edges[2] = {0};
    RT(cudaGraphAddNode_v2(&kernel, graph, kernel_deps, default_edges, 2, &runtime));
    struct cudaKernelNodeParams queried_kernel = {0};
    RT(cudaGraphKernelNodeGetParams(kernel, &queried_kernel));
    CHECK(queried_kernel.func == (void *)runtime_kernel);
    runtime = runtime_copy(actual, dev_out, output_bytes, cudaMemcpyDeviceToHost);
    RT(cudaGraphAddNode(&download, graph, &kernel, 1, &runtime));

    struct Observation observe_source = {.data = actual}, observe_exec = {.data = actual};
    runtime = (struct cudaGraphNodeParams){
        .type = cudaGraphNodeTypeHost, .host = {observe, &observe_source}
    };
    RT(cudaGraphAddNode(&host, graph, &download, 1, &runtime));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_GRAPH,
        .graph = {.graph = first_child, .ownership = CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE}};
    DR(cuGraphAddNode(&child, graph, &host, 1, &driver));
    cudaGraphExec_t first = NULL, edited = NULL;
    RT(cudaGraphInstantiate(&first, graph, 0));

    runtime = runtime_copy(dev_a, alt, input_bytes, cudaMemcpyHostToDevice);
    runtime.memcpy.reserved[2] = 1;
    CHECK(cudaGraphNodeSetParams(upload, &runtime) == cudaErrorInvalidValue);
    runtime.memcpy.reserved[2] = 0;
    RT(cudaGraphNodeSetParams(upload, &runtime));
    runtime = (struct cudaGraphNodeParams){
        .type = cudaGraphNodeTypeEventRecord, .eventRecord = {source_event}
    };
    RT(cudaGraphNodeSetParams(record, &runtime));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_WAIT_EVENT, .eventWait = {source_event}};
    DR(cuGraphNodeSetParams(wait, &driver));
    RT(cudaGraphInstantiate(&edited, graph, 0));
    CHECK(verify(first, stream, actual, a, b, elements, base_guard) == 0);
    CHECK(observe_source.calls == 1 && observe_source.first == a[0] + b[0]);
    CHECK(verify(edited, stream, actual, alt, b, elements, base_guard) == 0);
    CHECK(observe_source.calls == 2 && observe_source.first == alt[0] + b[0]);
    CHECK(original_child_calls == 2 && updated_child_calls == 0);

    runtime = runtime_copy(dev_a, alt, input_bytes, cudaMemcpyDefault);
    RT(cudaGraphExecNodeSetParams(first, upload, &runtime));
    runtime = (struct cudaGraphNodeParams){.type = cudaGraphNodeTypeMemset, .memset = {
        .dst = dev_out, .value = exec_guard, .elementSize = sizeof(exec_guard),
        .width = guarded_elements, .height = 1
    }};
    RT(cudaGraphExecNodeSetParams(first, fill_node, &runtime));
    elements_to_add = 5;
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_KERNEL, .kernel = {
        .func = function, .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1, .kernelParams = arguments
    }};
    DR(cuGraphExecNodeSetParams(first, kernel, &driver));
    runtime = (struct cudaGraphNodeParams){
        .type = cudaGraphNodeTypeHost, .host = {observe, &observe_exec}
    };
    RT(cudaGraphExecNodeSetParams(first, host, &runtime));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_EVENT_RECORD, .eventRecord = {exec_event}};
    DR(cuGraphExecNodeSetParams(first, record, &driver));
    runtime = (struct cudaGraphNodeParams){.type = cudaGraphNodeTypeWaitEvent, .eventWait = {exec_event}};
    RT(cudaGraphExecNodeSetParams(first, wait, &runtime));
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_GRAPH,
        .graph = {.graph = updated_child, .ownership = CU_GRAPH_CHILD_GRAPH_OWNERSHIP_CLONE}};
    DR(cuGraphExecNodeSetParams(first, child, &driver));
    cudaEvent_t queried = NULL;
    RT(cudaGraphEventRecordNodeGetEvent(record, &queried));
    CHECK(queried == source_event);
    CHECK(verify(first, stream, actual, alt, b, elements_to_add, exec_guard) == 0);
    CHECK(observe_exec.calls == 1 && observe_exec.first == alt[0] + b[0]);
    CHECK(original_child_calls == 2 && updated_child_calls == 1);
    CHECK(verify(edited, stream, actual, alt, b, elements, base_guard) == 0);
    CHECK(original_child_calls == 3 && updated_child_calls == 1);

    /* Keep dependency annotation metadata even when launch cannot schedule it. */
    const CUgraphEdgeData annotated = {.type = CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC,
                                       .from_port = CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC};
    CUgraphNode another_kernel = NULL;
    CHECK(cuGraphAddNode_v2(&another_kernel, graph, &host, &annotated, 1, &driver) ==
          CUDA_ERROR_INVALID_VALUE);
    driver = (CUgraphNodeParams){.type = CU_GRAPH_NODE_TYPE_KERNEL, .kernel = {
        .func = function, .gridDimX = 1, .gridDimY = 1, .gridDimZ = 1,
        .blockDimX = 32, .blockDimY = 1, .blockDimZ = 1, .kernelParams = arguments
    }};
    size_t node_count = 0;
    DR(cuGraphGetNodes(graph, NULL, &node_count));
    CHECK(node_count == 9);
    DR(cuGraphAddNode_v2(&another_kernel, graph, &kernel, &annotated, 1, &driver));
    CUgraphNode from = NULL;
    CUgraphEdgeData reported = {0};
    size_t count = 1;
    DR(cuGraphNodeGetDependencies_v2(another_kernel, &from, &reported, &count));
    CHECK(count == 1 && from == kernel && memcmp(&reported, &annotated, sizeof(reported)) == 0);
    CUgraphExec rejected = NULL;
    CHECK(cuGraphInstantiateWithFlags(&rejected, graph, 0) == CUDA_ERROR_NOT_SUPPORTED);
    CHECK(!rejected);

    RT(cudaGraphExecDestroy(edited));
    RT(cudaGraphExecDestroy(first));
    RT(cudaGraphDestroy(graph));
    RT(cudaGraphDestroy(updated_child));
    RT(cudaGraphDestroy(first_child));
    RT(cudaEventDestroy(source_event));
    RT(cudaEventDestroy(exec_event));
    RT(cudaEventDestroy(original_event));
    RT(cudaFree(dev_out));
    RT(cudaFree(dev_b));
    RT(cudaFree(dev_a));
    RT(cudaFreeHost(actual));
    RT(cudaFreeHost(alt));
    RT(cudaFreeHost(a));
    RT(cudaLibraryUnload(library));
    DR(cuModuleUnload(module));
    puts("PASS Driver/Runtime generic creation, kernel tokens, source and executable updates, child callbacks and GPU guards");
    puts("PASS generic edge metadata round-trips and invalid creation leaves dependencies unchanged");
    return 0;
}

static int graph_alloc_nodes(cudaStream_t stream)
{
    enum { bytes = 64 };
    unsigned char *host = NULL;
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    cudaGraphNode_t alloc, fill, copy, release;
    RT(cudaMallocHost((void **)&host, bytes));
    memset(host, 0, bytes);
    RT(cudaGraphCreate(&graph, 0));
    struct cudaGraphNodeParams allocation = {.type = cudaGraphNodeTypeMemAlloc, .alloc = {
        .poolProps = {
            .allocType = cudaMemAllocationTypePinned, .location = {cudaMemLocationTypeDevice, 0}
        },
        .bytesize = bytes
    }};
    RT(cudaGraphAddNode(&alloc, graph, NULL, 0, &allocation));
    CHECK(allocation.alloc.dptr);
    CHECK(cudaMemset(allocation.alloc.dptr, 0, bytes) != cudaSuccess);
    (void)cudaGetLastError();
    struct cudaGraphNodeParams runtime = {.type = cudaGraphNodeTypeMemset, .memset = {
        .dst = allocation.alloc.dptr, .value = 0x79, .elementSize = 1, .width = bytes, .height = 1
    }};
    RT(cudaGraphAddNode_v2(&fill, graph, &alloc, NULL, 1, &runtime));
    runtime = runtime_copy(host, allocation.alloc.dptr, bytes, cudaMemcpyDeviceToHost);
    RT(cudaGraphAddNode(&copy, graph, &fill, 1, &runtime));
    CUgraphNodeParams free_params = {.type = CU_GRAPH_NODE_TYPE_MEM_FREE,
                                    .free = {(CUdeviceptr)(uintptr_t)allocation.alloc.dptr}};
    DR(cuGraphAddNode(&release, graph, &copy, 1, &free_params));
    CHECK(cuGraphNodeSetParams(release, &free_params) == CUDA_ERROR_NOT_SUPPORTED);
    RT(cudaGraphInstantiate(&exec, graph, 0));
    CHECK(cudaGraphExecNodeSetParams(exec, alloc, &allocation) == cudaErrorNotSupported);
    RT(cudaGraphDestroy(graph));
    RT(cudaGraphLaunch(exec, stream));
    RT(cudaStreamSynchronize(stream));
    for (size_t i = 0; i < bytes; ++i)
        CHECK(host[i] == 0x79);
    RT(cudaGraphExecDestroy(exec));
    RT(cudaFreeHost(host));
    puts("PASS generic allocation writes back its address and replays with free after source graph destruction");
    return 0;
}

static int driver_lookup(void)
{
    void *old_entry = NULL, *new_entry = NULL;
    CUdriverProcAddressQueryResult query;
    DR(cuGetProcAddress("cuGraphAddNode", &old_entry, 12010, 0, &query));
    CHECK(!old_entry && query == CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT);
    DR(cuGetProcAddress("cuGraphAddNode", &old_entry, 12020, 0, &query));
    CHECK(old_entry && query == CU_GET_PROC_ADDRESS_SUCCESS);
    DR(cuGetProcAddress("cuGraphAddNode", &new_entry, 12030, 0, &query));
    CHECK(new_entry && new_entry != old_entry && query == CU_GET_PROC_ADDRESS_SUCCESS);
    typedef CUresult (*LegacyAdd)(CUgraphNode *, CUgraph, const CUgraphNode *, size_t,
                                  CUgraphNodeParams *);
    typedef CUresult (*EdgeDataAdd)(CUgraphNode *, CUgraph, const CUgraphNode *,
                                   const CUgraphEdgeData *, size_t, CUgraphNodeParams *);
    _Static_assert(sizeof(LegacyAdd) == sizeof(void *) &&
                   sizeof(EdgeDataAdd) == sizeof(void *), "Driver lookup pointer ABI");
    LegacyAdd add_legacy;
    EdgeDataAdd add_edges;
    memcpy(&add_legacy, &old_entry, sizeof(add_legacy));
    memcpy(&add_edges, &new_entry, sizeof(add_edges));
    CUgraph graph;
    CUgraphNode first, second, dependency = NULL;
    CUgraphNodeParams params = {.type = CU_GRAPH_NODE_TYPE_EMPTY};
    const CUgraphEdgeData edges = {0};
    DR(cuGraphCreate(&graph, 0));
    DR(add_legacy(&first, graph, NULL, 0, &params));
    DR(add_edges(&second, graph, &first, &edges, 1, &params));
    size_t count = 1;
    DR(cuGraphNodeGetDependencies(second, &dependency, &count));
    CHECK(count == 1 && dependency == first);
    DR(cuGraphDestroy(graph));
    puts("PASS Driver resolver dispatches the CUDA 12.2 and 12.3 graph-add ABIs");
    return 0;
}

int main(int argc, char **argv)
{
    CHECK(argc == 2);
    RT(cudaSetDevice(0));
    CHECK(driver_lookup() == 0);
    cudaStream_t stream = NULL;
    RT(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CHECK(mixed_graph(argv[1], stream) == 0);
    CHECK(graph_alloc_nodes(stream) == 0);
    RT(cudaStreamDestroy(stream));
    return 0;
}
