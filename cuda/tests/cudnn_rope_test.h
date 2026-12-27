#ifndef NVK_CUDNN_ROPE_TEST_H
#define NVK_CUDNN_ROPE_TEST_H
#ifdef __cplusplus
#define ROPE_ASSERT static_assert
#else
#define ROPE_ASSERT _Static_assert
#endif
#include <cudnn.h>
#include <cudnn_backend.h>
#include <cuda_runtime_api.h>
#include "cudnn_test_float16.h"
#include <float.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(expr) do { if (!(expr)) { fprintf(stderr,"line %d: %s\n",__LINE__,#expr); exit(1); } } while (0)
#define OK(call) do { int rc_ = (call); if (rc_) { fprintf(stderr,"line %d: %s returned %d\n",__LINE__,#call,rc_); exit(1); } } while (0)
#define SET(desc, attr, type, value) OK(cudnnBackendSetAttribute(desc, CUDNN_ATTR_##attr, CUDNN_TYPE_##type, 1, &(value)))
ROPE_ASSERT(CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR == 49, "descriptor ABI");
ROPE_ASSERT(CUDNN_ATTR_OPERATION_ROPE_FWD_XDESC == 3400, "X ABI");
ROPE_ASSERT(CUDNN_ATTR_OPERATION_ROPE_FWD_YDESC == 3401, "Y ABI");
ROPE_ASSERT(CUDNN_ATTR_OPERATION_ROPE_FWD_FREQSDESC == 3402, "angles ABI");
ROPE_ASSERT(CUDNN_ATTR_OPERATION_ROPE_FWD_OUTPUT_SCALE == 3403, "scale ABI");
ROPE_ASSERT(CUDNN_ATTR_OPERATION_ROPE_FWD_ROPE_DIM == 3404, "rotation ABI");

typedef cudnnBackendDescriptor_t Desc;
static Desc descriptors[24];
static size_t used;

static Desc create(cudnnBackendDescriptorType_t type)
{
    CHECK(used < sizeof(descriptors)/sizeof(*descriptors));
    Desc d = NULL;
    OK(cudnnBackendCreateDescriptor(type, &d));
    descriptors[used++] = d;
    return d;
}

static void release_all(void)
{
    while (used)
        OK(cudnnBackendDestroyDescriptor(descriptors[--used]));
}

static Desc tensor(int64_t uid, cudnnDataType_t type, int64_t *dims, int64_t *strides)
{
    Desc d = create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    int64_t align = 4;
    SET(d, TENSOR_DATA_TYPE, DATA_TYPE, type);
    SET(d, TENSOR_UNIQUE_ID, INT64, uid);
    SET(d, TENSOR_BYTE_ALIGNMENT, INT64, align);
    OK(cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims));
    OK(cudnnBackendSetAttribute(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides));
    OK(cudnnBackendFinalize(d));
    return d;
}

static Desc make_plan(cudnnHandle_t h, Desc op, bool dynamic)
{
    Desc graph = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    SET(graph, OPERATIONGRAPH_HANDLE, HANDLE, h);
    SET(graph, OPERATIONGRAPH_OPS, BACKEND_DESCRIPTOR, op);
    if (dynamic) {
        SET(graph, OPERATIONGRAPH_IS_DYNAMIC_SHAPE_ENABLED, BOOLEAN, dynamic);
        SET(graph, OPERATIONGRAPH_IS_OVERRIDE_SHAPE_ENABLED, BOOLEAN, dynamic);
    }
    OK(cudnnBackendFinalize(graph));
    Desc engine = create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    int64_t index = 0;
    SET(engine, ENGINE_OPERATION_GRAPH, BACKEND_DESCRIPTOR, graph);
    SET(engine, ENGINE_GLOBAL_INDEX, INT64, index);
    OK(cudnnBackendFinalize(engine));
    Desc config = create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    SET(config, ENGINECFG_ENGINE, BACKEND_DESCRIPTOR, engine);
    OK(cudnnBackendFinalize(config));
    Desc plan = create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    SET(plan, EXECUTION_PLAN_HANDLE, HANDLE, h);
    SET(plan, EXECUTION_PLAN_ENGINE_CONFIG, BACKEND_DESCRIPTOR, config);
    OK(cudnnBackendFinalize(plan));
    int64_t bytes = -1, count = 0;
    OK(cudnnBackendGetAttribute(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                CUDNN_TYPE_INT64, 1, &count, &bytes));
    CHECK(count == 1 && bytes == 0);
    return plan;
}

#undef ROPE_ASSERT
#endif
