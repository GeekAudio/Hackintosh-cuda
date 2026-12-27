/* Public cuDNN Backend RoPE forward. The reference uses double-precision
 * host trigonometry on the original FP32 angles, independent of device code. */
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
_Static_assert(CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR == 49, "descriptor ABI");
_Static_assert(CUDNN_ATTR_OPERATION_ROPE_FWD_XDESC == 3400, "X ABI");
_Static_assert(CUDNN_ATTR_OPERATION_ROPE_FWD_YDESC == 3401, "Y ABI");
_Static_assert(CUDNN_ATTR_OPERATION_ROPE_FWD_FREQSDESC == 3402, "angles ABI");
_Static_assert(CUDNN_ATTR_OPERATION_ROPE_FWD_OUTPUT_SCALE == 3403, "scale ABI");
_Static_assert(CUDNN_ATTR_OPERATION_ROPE_FWD_ROPE_DIM == 3404, "rotation ABI");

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

static Desc make_plan(cudnnHandle_t h, Desc op)
{
    Desc graph = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    SET(graph, OPERATIONGRAPH_HANDLE, HANDLE, h);
    SET(graph, OPERATIONGRAPH_OPS, BACKEND_DESCRIPTOR, op);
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

static Desc bind_data(void *x, void *freqs, void *y)
{
    Desc pack = create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    int64_t uids[] = {13, 11, 12};
    void *ptrs[] = {y, x, freqs}, *workspace = NULL;
    OK(cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, uids));
    OK(cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, ptrs));
    SET(pack, VARIANT_PACK_WORKSPACE, VOID_PTR, workspace);
    OK(cudnnBackendFinalize(pack));
    return pack;
}

static void run(cudnnHandle_t h, cudaStream_t stream, cudnnDataType_t type,
                int64_t d, int64_t rot, float scale, bool padded)
{
    enum { B = 2, H = 3, S = 7, Guard = 8 };
    int64_t shape[4] = {B,H,S,d}, fshape[4] = {S,1,1,rot};
    const int64_t pitch = d + (padded ? 4 : 0), fs = padded ? 2 : 1;
    int64_t xs[4] = {H*S*pitch,S*pitch,pitch,1};
    int64_t ys[4] = {H*S*d*fs,S*d*fs,d*fs,fs};
    int64_t as[4] = {rot*fs,rot*fs,rot*fs,fs};
    Desc x = tensor(11,type,shape,xs), angles = tensor(12,CUDNN_DATA_FLOAT,fshape,as);
    Desc y = tensor(13,type,shape,ys), op = create(CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR);
    SET(op, OPERATION_ROPE_FWD_XDESC, BACKEND_DESCRIPTOR, x);
    SET(op, OPERATION_ROPE_FWD_YDESC, BACKEND_DESCRIPTOR, y);
    SET(op, OPERATION_ROPE_FWD_FREQSDESC, BACKEND_DESCRIPTOR, angles);
    if (rot != d || padded) {
        int64_t width = rot == d ? 0 : rot;
        SET(op, OPERATION_ROPE_FWD_ROPE_DIM, INT64, width);
    }
    if (scale != 1.0f)
        SET(op, OPERATION_ROPE_FWD_OUTPUT_SCALE, FLOAT, scale);
    OK(cudnnBackendFinalize(op));
    Desc plan = make_plan(h,op);
    const size_t nx = B*xs[0], ny = B*ys[0] + 2*Guard, nf = S*as[0];
    uint16_t *src = malloc(nx*2), *dst = malloc(ny*2), *dx, *dy;
    float *freqs = malloc(nf*4), *df;
    CHECK(src && dst && freqs);
    OK(cudaMalloc((void**)&dx,nx*2));
    OK(cudaMalloc((void**)&dy,ny*2));
    OK(cudaMalloc((void**)&df,nf*4));
    Desc pack = bind_data(dx,df,dy+Guard);
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    double worst = 0;
    for (int pass=0;pass<3;pass++) {
        for (size_t i=0;i<nx;i++)
            src[i] = cudnn_test_encode16(type,(float)((int)((i*31+pass*13)%101)-50)/39.0f);
        const float special[] = {0.0f, 1.57079633f, -3.14159265f, 65536.0f, -65537.0f,
                                 1.0e9f, -1.0e20f, FLT_MAX};
        for (size_t i=0;i<nf;i++)
            freqs[i] = i/fs < 8 ? special[i/fs] : (float)sin((double)i+pass)*12345.0f;
        OK(cudaMemcpy(dx,src,nx*2,cudaMemcpyHostToDevice));
        OK(cudaMemcpy(df,freqs,nf*4,cudaMemcpyHostToDevice));
        OK(cudaMemset(dy,0xa5,ny*2));
        if (!pass) {
            OK(cudnnBackendExecute(h,plan,pack));
        } else {
            if (pass==1) {
                OK(cudaStreamBeginCapture(stream,cudaStreamCaptureModeGlobal));
                OK(cudnnBackendExecute(h,plan,pack));
                OK(cudaStreamEndCapture(stream,&graph));
                OK(cudaGraphInstantiateWithFlags(&exec,graph,0));
                OK(cudaGraphUpload(exec,stream));
            }
            OK(cudaGraphLaunch(exec,stream));
        }
        OK(cudaStreamSynchronize(stream));
        OK(cudaMemcpy(dst,dy,ny*2,cudaMemcpyDeviceToHost));
        for (size_t i=0;i<ny;i++) {
            if (i<Guard || i>=ny-Guard || (i-Guard)%fs) {
                CHECK(dst[i]==0xa5a5);
                continue;
            }
            const size_t row=(i-Guard)/(d*fs), col=(i-Guard)/fs%d;
            const uint16_t *input=src+row*pitch;
            double v=cudnn_test_decode16(type,input[col]);
            if (col >= (size_t)(d-rot)) {
                const size_t j=col-(d-rot);
                const bool low=j<(size_t)(rot/2);
                const size_t other=low ? col+rot/2 : col-rot/2;
                const double a=freqs[((row%S)*rot+j)*fs];
                v=v*cos(a)+(low?-1:1)*cudnn_test_decode16(type,input[other])*sin(a);
            }
            const double target=scale*v;
            const double error=fabs(cudnn_test_decode16(type,dst[i])-target);
            CHECK(isfinite(error) && error <= (type==CUDNN_DATA_HALF ? 0.0006 : 0.0041)*fabs(target)+2e-6);
            if (error>worst) worst=error;
        }
    }
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
    CHECK(cudnnBackendExecute(h,plan,bind_data(dx,df,dx)) != CUDNN_STATUS_SUCCESS);
    void *snapshot = malloc(nx*2 > nf*4 ? nx*2 : nf*4);
    CHECK(snapshot);
    OK(cudaMemcpy(snapshot,dx,nx*2,cudaMemcpyDeviceToHost));
    CHECK(memcmp(snapshot,src,nx*2) == 0);
    OK(cudaMemcpy(snapshot,df,nf*4,cudaMemcpyDeviceToHost));
    CHECK(memcmp(snapshot,freqs,nf*4) == 0);
    free(snapshot);
    release_all();
    OK(cudaFree(dx)); OK(cudaFree(df)); OK(cudaFree(dy));
    free(src); free(dst); free(freqs);
    printf("PASS RoPE type=%d D=%lld rotation=%lld scale=%g padded=%d max_abs=%.9g\n",
           (int)type,(long long)d,(long long)rot,scale,padded,worst);
}

static void reject_invalid(cudnnHandle_t h)
{
    enum { Missing, Negative, Odd, Excess, Narrowing, AngleWidth, AngleType, OutputType,
           OutputShape, Overlap, Scale, BadCount };
    for (int kind = 0; kind < BadCount; ++kind) {
        int64_t dims[] = {1,2,3,8}, freq_dims[] = {3,1,1,8};
        int64_t strides[] = {48,24,8,1}, freq_strides[] = {8,8,8,1};
        Desc x = tensor(11, CUDNN_DATA_HALF, dims, strides);
        if (kind == OutputShape) dims[2] = 2;
        if (kind == Overlap) strides[2] = 1;
        if (kind == AngleWidth) freq_dims[3] = 4;
        Desc y = tensor(13, kind == OutputType ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_HALF,
                        dims, strides);
        Desc f = tensor(12, kind == AngleType ? CUDNN_DATA_HALF : CUDNN_DATA_FLOAT,
                        freq_dims, freq_strides);
        Desc op = create(CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR);
        SET(op, OPERATION_ROPE_FWD_XDESC, BACKEND_DESCRIPTOR, x);
        SET(op, OPERATION_ROPE_FWD_YDESC, BACKEND_DESCRIPTOR, y);
        if (kind != Missing)
            SET(op, OPERATION_ROPE_FWD_FREQSDESC, BACKEND_DESCRIPTOR, f);
        int64_t width = kind == Negative ? -2 : kind == Odd ? 7 : kind == Excess ? 10 : 8;
        if (kind == Narrowing)
            width = (INT64_C(1) << 32) + 8;  /* Must not truncate to a valid width. */
        CHECK(cudnnBackendSetAttribute(op, CUDNN_ATTR_OPERATION_ROPE_FWD_ROPE_DIM,
                CUDNN_TYPE_FLOAT, 1, &width) == CUDNN_STATUS_BAD_PARAM_ATTRIBUTE_TYPE);
        SET(op, OPERATION_ROPE_FWD_ROPE_DIM, INT64, width);
        if (kind == Scale) {
            float scale = NAN;
            SET(op, OPERATION_ROPE_FWD_OUTPUT_SCALE, FLOAT, scale);
        }
        if (kind == Missing || kind == Negative || kind == Odd) {
            CHECK(cudnnBackendFinalize(op) == CUDNN_STATUS_BAD_PARAM);
        } else {
            OK(cudnnBackendFinalize(op));
            Desc graph = create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
            SET(graph, OPERATIONGRAPH_HANDLE, HANDLE, h);
            SET(graph, OPERATIONGRAPH_OPS, BACKEND_DESCRIPTOR, op);
            cudnnStatus_t status = cudnnBackendFinalize(graph);
            if (kind == Scale)
                CHECK(status == CUDNN_STATUS_BAD_PARAM);
            else if (kind == OutputType || kind == AngleType)
                CHECK(status == CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE);
            else
                CHECK(status == CUDNN_STATUS_NOT_SUPPORTED_SHAPE);
        }
        release_all();
    }
    printf("PASS %d rejected RoPE descriptors and graphs, attribute type checks\n", BadCount);
}

int main(void)
{
    cudnnHandle_t h;
    cudaStream_t stream;
    OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    OK(cudnnCreate(&h));
    OK(cudnnSetStream(h,stream));
    reject_invalid(h);
    run(h,stream,CUDNN_DATA_HALF,128,128,1,false);
    run(h,stream,CUDNN_DATA_HALF,192,64,0.375f,true);
    run(h,stream,CUDNN_DATA_BFLOAT16,64,64,-1.25f,true);
    run(h,stream,CUDNN_DATA_BFLOAT16,256,128,1,false);
    OK(cudnnDestroy(h));
    OK(cudaStreamDestroy(stream));
    return 0;
}
