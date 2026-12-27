// Reuse one RoPE execution plan across prompt lengths and position windows.
#include "cudnn_rope_test.h"
#include <vector>

namespace {
constexpr int64_t B = 2, H = 3, Max = 17, D = 128, R = 64, Positions = 4096;
constexpr int64_t Guard = 16, Total = B * H * Max * D + 2 * Guard;
constexpr float Scale = 0.75f;
using Rows = std::vector<std::vector<int64_t>>;

Desc window(uint16_t *x, float *angle, uint16_t *y, int64_t length, int64_t offset,
            int64_t angle_length)
{
    const int64_t ids[] = {11, 12, 13};
    void *ptrs[] = {x + Guard, angle + offset * R, y + Guard};
    void *workspace = nullptr;
    Rows dims{{B,H,length,D}, {angle_length,1,1,R}, {B,H,length,D}};
    Rows strides{{H*length*D,length*D,D,1}, {R,R,R,1}, {H*length*D,length*D,D,1}};
    Desc pack = create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    OK(cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, ids));
    OK(cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, 3, ptrs));
    OK(cudnnBackendSetAttribute(pack, CUDNN_ATTR_VARIANT_PACK_OVERRIDE_UNIQUE_IDS, CUDNN_TYPE_INT64, 3, ids));
    SET(pack, VARIANT_PACK_OVERRIDE_SHAPES, VOID_PTR, dims);
    SET(pack, VARIANT_PACK_OVERRIDE_STRIDES, VOID_PTR, strides);
    SET(pack, VARIANT_PACK_WORKSPACE, VOID_PTR, workspace);
    OK(cudnnBackendFinalize(pack));
    return pack; // The descriptor owns the shape and stride snapshots.
}

void run(cudnnHandle_t h, cudaStream_t stream, cudaStream_t producer, cudnnDataType_t type)
{
    // Run both fewer and more rows than the base grid.
    constexpr int64_t initial = 5;
    int64_t shape[] = {B,H,initial,D}, xs[] = {H*initial*D,initial*D,D,1};
    int64_t freq_shape[] = {initial,1,1,R}, fs[] = {R,R,R,1};
    Desc x = tensor(11,type,shape,xs), angle = tensor(12,CUDNN_DATA_FLOAT,freq_shape,fs);
    Desc y = tensor(13,type,shape,xs);
    Desc op = create(CUDNN_BACKEND_OPERATION_ROPE_FWD_DESCRIPTOR);
    SET(op, OPERATION_ROPE_FWD_XDESC, BACKEND_DESCRIPTOR, x);
    SET(op, OPERATION_ROPE_FWD_FREQSDESC, BACKEND_DESCRIPTOR, angle);
    SET(op, OPERATION_ROPE_FWD_YDESC, BACKEND_DESCRIPTOR, y);
    SET(op, OPERATION_ROPE_FWD_ROPE_DIM, INT64, R);
    SET(op, OPERATION_ROPE_FWD_OUTPUT_SCALE, FLOAT, Scale);
    OK(cudnnBackendFinalize(op));
    Desc plan = make_plan(h,op,true);
    uint16_t *dx, *dy;
    float *da;
    std::vector<uint16_t> input(Total), output(Total);
    std::vector<float> angles(Positions*R);
    OK(cudaMalloc((void**)&dx,Total*2));
    OK(cudaMalloc((void**)&dy,Total*2));
    OK(cudaMalloc((void**)&da,angles.size()*4));
    for (int64_t p=0; p<Positions; ++p)
        for (int64_t j=0; j<R; ++j)
            angles[p*R+j] = float(p*pow(10000.0, -2.0*(j%(R/2))/R));
    OK(cudaMemcpy(da,angles.data(),angles.size()*4,cudaMemcpyHostToDevice));
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaEvent_t ready;
    OK(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    OK(cudaGraphCreate(&graph,0));
    cudaGraphNode_t node = nullptr;
    const struct {int64_t len, offset;} cases[] = {
        {Max,0}, {1,127}, {5,Positions-5}, {1,Positions-1},
        {1,0}, {9,7}, {9,Positions-9}, {Max,0}
    };
    const auto check = [&](int64_t len,int64_t offset) {
        OK(cudaGraphLaunch(exec,stream));
        OK(cudaStreamSynchronize(stream));
        OK(cudaMemcpy(output.data(),dy,Total*2,cudaMemcpyDeviceToHost));
        for (int64_t i=0;i<Total;i++) {
            const int64_t index=i-Guard;
            if (index<0 || index>=B*H*len*D) {
                CHECK(output[i]==0xa5a5);
                continue;
            }
            const int64_t col=index%D, j=col-(D-R), pos=offset+(index/D)%len;
            double v=cudnn_test_decode16(type,input[i]);
            if (j>=0) {
                double a=angles[pos*R+j];
                double other=cudnn_test_decode16(type,input[i+(j<R/2 ? R/2 : -R/2)]);
                v=v*cos(a)+(j<R/2 ? -other : other)*sin(a);
            }
            double target=v*Scale, err=fabs(cudnn_test_decode16(type,output[i])-target);
            CHECK(err<=(type==CUDNN_DATA_HALF ? 0.0006 : 0.0041)*fabs(target)+2e-6);
        }
    };
    for (size_t t=0;t<sizeof(cases)/sizeof(cases[0]);t++) {
        const int64_t len=cases[t].len, pos=cases[t].offset;
        for (int64_t i=0;i<Total;i++)
            input[i]=cudnn_test_encode16(type,float((31*i+3*int64_t(t))%127-63)/61.0f);
        OK(cudaMemcpyAsync(dx,input.data(),Total*2,cudaMemcpyHostToDevice,producer));
        OK(cudaMemsetAsync(dy,0xa5,Total*2,producer));
        OK(cudaEventRecord(ready,producer));
        OK(cudaStreamWaitEvent(stream,ready,0));
        Desc pack=window(dx,da,dy,len,pos,len);
        if (t==0) {
            OK(cudnnBackendPopulateCudaGraph(h,plan,pack,graph));
            OK(cudaGraphInstantiateWithFlags(&exec,graph,0));
        } else {
            OK(cudnnBackendUpdateCudaGraph(h,plan,pack,graph));
            if (t == 4) {
                // The source graph has changed but the executable must still
                // read the old single-token window until cudaGraphExecUpdate.
                check(len, cases[t-1].offset);
                OK(cudaMemsetAsync(dy,0xa5,Total*2,stream));
            }
            cudaGraphExecUpdateResultInfo info = {};
            OK(cudaGraphExecUpdate(exec,graph,&info));
            CHECK(info.result==cudaGraphExecUpdateSuccess);
        }
        size_t count=0;
        OK(cudaGraphGetNodes(graph,nullptr,&count));
        CHECK(count==1);
        cudaGraphNode_t current=nullptr;
        OK(cudaGraphGetNodes(graph,&current,&count));
        if (t) CHECK(node==current);
        node=current;
        cudaKernelNodeParams params{};
        OK(cudaGraphKernelNodeGetParams(node,&params));
        CHECK(params.gridDim.x == B*H*initial && params.gridDim.y == 1 &&
              params.gridDim.z == 1 && params.blockDim.x == 128);
        OK(cudaGraphUpload(exec,stream));
        check(len,pos);
        if (t==3) {
            Desc bad=window(dx,da,dy,len,pos,len+1);
            CHECK(cudnnBackendUpdateCudaGraph(h,plan,bad,graph)!=CUDNN_STATUS_SUCCESS);
            Desc overflow=window(dx,da,dy,2,Positions-1,2);
            CHECK(cudnnBackendUpdateCudaGraph(h,plan,overflow,graph)!=CUDNN_STATUS_SUCCESS);
            OK(cudaMemsetAsync(dy,0xa5,Total*2,stream));
            cudaGraphExecUpdateResultInfo info = {};
            OK(cudaGraphExecUpdate(exec,graph,&info));
            CHECK(info.result==cudaGraphExecUpdateSuccess);
            check(len,pos);
        }
    }
    OK(cudaGraphExecDestroy(exec));
    OK(cudaGraphDestroy(graph));
    OK(cudaEventDestroy(ready));
    release_all();
    OK(cudaFree(da)); OK(cudaFree(dy)); OK(cudaFree(dx));
    printf("PASS dynamic RoPE type=%d, eight windows, atomic invalid updates, ten replays\n",int(type));
}
}
int main()
{
    cudnnHandle_t h;
    cudaStream_t stream, producer;
    OK(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    OK(cudaStreamCreateWithFlags(&producer,cudaStreamNonBlocking));
    OK(cudnnCreate(&h));
    OK(cudnnSetStream(h,stream));
    run(h,stream,producer,CUDNN_DATA_HALF);
    run(h,stream,producer,CUDNN_DATA_BFLOAT16);
    OK(cudnnDestroy(h));
    OK(cudaStreamDestroy(producer)); OK(cudaStreamDestroy(stream));
}
