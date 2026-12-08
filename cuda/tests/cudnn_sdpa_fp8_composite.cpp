#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_graph.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check(cudaError_t status, const char *where) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(where) + ": " + cudaGetErrorString(status));
}

void check(cudnnStatus_t status, const char *where) {
    if (status != CUDNN_STATUS_SUCCESS)
        throw std::runtime_error(std::string(where) + ": " + cudnnGetErrorString(status));
}

struct DeviceBuffer {
    void *data{};
    size_t bytes{};

    explicit DeviceBuffer(size_t count) : bytes(count) {
        check(cudaMalloc(&data, count), "cudaMalloc");
    }
    ~DeviceBuffer() {
        if (data)
            (void)cudaFree(data);
    }
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;

    void upload(const void *source) {
        check(cudaMemcpy(data, source, bytes, cudaMemcpyHostToDevice),
              "copy host input to device");
    }
    template <typename T>
    T read() const {
        T value{};
        check(cudaMemcpy(&value, data, sizeof(value), cudaMemcpyDeviceToHost),
              "copy device result to host");
        return value;
    }
};

struct Session {
    cudaStream_t stream{};
    cudnnHandle_t handle{};

    Session() {
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking),
              "cudaStreamCreateWithFlags");
        try {
            check(cudnnCreate(&handle), "cudnnCreate");
            check(cudnnSetStream(handle, stream), "cudnnSetStream");
        } catch (...) {
            if (handle)
                (void)cudnnDestroy(handle);
            (void)cudaStreamDestroy(stream);
            throw;
        }
    }
    ~Session() {
        if (handle)
            (void)cudnnDestroy(handle);
        if (stream)
            (void)cudaStreamDestroy(stream);
    }
    Session(const Session &) = delete;
    Session &operator=(const Session &) = delete;
};

struct BackendDescriptor {
    cudnnBackendDescriptor_t value{};

    BackendDescriptor() = default;
    explicit BackendDescriptor(cudnnBackendDescriptorType_t type) {
        create(type);
    }
    ~BackendDescriptor() {
        if (value)
            (void)cudnnBackendDestroyDescriptor(value);
    }
    BackendDescriptor(const BackendDescriptor &) = delete;
    BackendDescriptor &operator=(const BackendDescriptor &) = delete;

    void create(cudnnBackendDescriptorType_t type) {
        check(cudnnBackendCreateDescriptor(type, &value),
              "cudnnBackendCreateDescriptor");
    }
    void set(cudnnBackendAttributeName_t name,
             cudnnBackendAttributeType_t type, const void *data,
             int64_t count = 1) {
        check(cudnnBackendSetAttribute(value, name, type, count, data),
              "cudnnBackendSetAttribute");
    }
    void finalize() {
        check(cudnnBackendFinalize(value), "cudnnBackendFinalize");
    }
};

struct TensorDescriptor : BackendDescriptor {
    cudnnDataType_t type{};
    std::array<int64_t, 4> dimensions{};
    std::array<int64_t, 4> strides{};
    int64_t uid{};
    bool is_virtual{};

    TensorDescriptor(cudnnDataType_t data_type,
                     std::array<int64_t, 4> shape, int64_t unique_id,
                     bool virtual_value = false)
        : type(data_type), dimensions(shape), uid(unique_id),
          is_virtual(virtual_value) {
        create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
        strides[3] = 1;
        strides[2] = dimensions[3];
        strides[1] = dimensions[2] * strides[2];
        strides[0] = dimensions[1] * strides[1];
        set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
        set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64,
            dimensions.data(), dimensions.size());
        set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
            strides.data(), strides.size());
        set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
        if (is_virtual)
            set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, &is_virtual);
        finalize();
    }
};

struct VariantPack : BackendDescriptor {
    std::vector<int64_t> uids;
    std::vector<void *> pointers;

    VariantPack(const std::vector<int64_t> &unique_ids,
                const std::vector<void *> &data_pointers, void *workspace)
        : uids(unique_ids), pointers(data_pointers) {
        if (uids.size() != pointers.size())
            throw std::runtime_error("variant pack UID/pointer count mismatch");
        create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
        set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
            uids.data(), static_cast<int64_t>(uids.size()));
        set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
            pointers.data(), static_cast<int64_t>(pointers.size()));
        set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
            &workspace);
        finalize();
    }
};

struct CudaGraph {
    cudaGraph_t value{};
    CudaGraph() { check(cudaGraphCreate(&value, 0), "cudaGraphCreate"); }
    ~CudaGraph() { if (value) (void)cudaGraphDestroy(value); }
    CudaGraph(const CudaGraph &) = delete;
    CudaGraph &operator=(const CudaGraph &) = delete;
};

struct CudaGraphExec {
    cudaGraphExec_t value{};
    CudaGraphExec() = default;
    ~CudaGraphExec() {
        if (value)
            (void)cudaGraphExecDestroy(value);
    }
    CudaGraphExec(const CudaGraphExec &) = delete;
    CudaGraphExec &operator=(const CudaGraphExec &) = delete;
};

void set_scale_attribute(BackendDescriptor &operation,
                         cudnnBackendAttributeName_t name,
                         const TensorDescriptor &tensor) {
    operation.set(name, CUDNN_TYPE_BACKEND_DESCRIPTOR, &tensor.value);
}

void expect_close(float actual, float expected, float tolerance,
                  const char *label) {
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tolerance)
        throw std::runtime_error(std::string(label) + " mismatch: got " +
                                 std::to_string(actual) + ", expected " +
                                 std::to_string(expected));
}

void run_virtual_amax_graph_update() {
    Session session;

    DeviceBuffer q(2), k(4), v(2), o_a(1), o_b(1);
    DeviceBuffer attention_a(sizeof(float)), attention_b(sizeof(float));
    DeviceBuffer descale_q(sizeof(float)), descale_k(sizeof(float));
    DeviceBuffer descale_v(sizeof(float)), descale_s(sizeof(float));
    DeviceBuffer scale_s(sizeof(float)), scale_o(sizeof(float));
    DeviceBuffer copy_s_a(sizeof(float)), copy_o_a(sizeof(float));
    DeviceBuffer copy_s_b(sizeof(float)), copy_o_b(sizeof(float));

    const uint8_t q_values[] = {0x38, 0x00};      // E4M3: [1, 0]
    const uint8_t k_values[] = {0x00, 0x00,      // [0, 0]
                                0x38, 0x00};     // [1, 0]
    const uint8_t v_values[] = {0x38, 0x44};     // [1, 3]
    q.upload(q_values);
    k.upload(k_values);
    v.upload(v_values);
    const float one = 1.0f;
    const float zero = 0.0f;
    attention_a.upload(&one);
    attention_b.upload(&zero);
    descale_q.upload(&one);
    descale_k.upload(&one);
    descale_v.upload(&one);
    descale_s.upload(&one);
    scale_s.upload(&one);
    scale_o.upload(&one);
    const uint8_t output_canary = 0xa5;
    const float scalar_canary = -99.0f;
    o_a.upload(&output_canary);
    o_b.upload(&output_canary);
    copy_s_a.upload(&scalar_canary);
    copy_o_a.upload(&scalar_canary);
    copy_s_b.upload(&scalar_canary);
    copy_o_b.upload(&scalar_canary);

    TensorDescriptor qd(CUDNN_DATA_FP8_E4M3, {1, 1, 1, 2}, 100);
    TensorDescriptor kd(CUDNN_DATA_FP8_E4M3, {1, 1, 2, 2}, 101);
    TensorDescriptor vd(CUDNN_DATA_FP8_E4M3, {1, 1, 2, 1}, 102);
    TensorDescriptor od(CUDNN_DATA_FP8_E4M3, {1, 1, 1, 1}, 103);
    TensorDescriptor attention_d(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 104);
    TensorDescriptor descale_qd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 105);
    TensorDescriptor descale_kd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 106);
    TensorDescriptor descale_vd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 107);
    TensorDescriptor descale_sd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 108);
    TensorDescriptor scale_sd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 109);
    TensorDescriptor scale_od(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 110);
    TensorDescriptor amax_sd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 111, true);
    TensorDescriptor amax_od(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 112, true);
    TensorDescriptor copy_sd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 113);
    TensorDescriptor copy_od(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 114);
    TensorDescriptor copy_sout_ad(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 115);
    TensorDescriptor copy_oout_ad(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 116);
    TensorDescriptor copy_sout_bd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 117);
    TensorDescriptor copy_oout_bd(CUDNN_DATA_FLOAT, {1, 1, 1, 1}, 118);

    BackendDescriptor sdpa(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
    sdpa.set(CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &qd.value);
    sdpa.set(CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &kd.value);
    sdpa.set(CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &vd.value);
    sdpa.set(CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, &od.value);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, attention_d);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_QDESC, descale_qd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_KDESC, descale_kd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_VDESC, descale_vd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_DESCALE_SDESC, descale_sd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_SDESC, scale_sd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALE_ODESC, scale_od);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_SDESC, amax_sd);
    set_scale_attribute(sdpa, CUDNN_ATTR_OPERATION_SDPA_FWD_AMAX_ODESC, amax_od);
    sdpa.finalize();

    const cudnnPointwiseMode_t identity = CUDNN_POINTWISE_IDENTITY;
    const cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    BackendDescriptor pointwise(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    pointwise.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, &identity);
    pointwise.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, &compute_type);
    pointwise.finalize();

    BackendDescriptor copy_s_op(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    copy_s_op.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &pointwise.value);
    copy_s_op.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_sd.value);
    copy_s_op.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &copy_sout_ad.value);
    copy_s_op.finalize();
    BackendDescriptor copy_o_op(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    copy_o_op.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &pointwise.value);
    copy_o_op.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &amax_od.value);
    copy_o_op.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &copy_oout_ad.value);
    copy_o_op.finalize();

    BackendDescriptor graph(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    /* Deliberately reverse producer/consumer order: planning must derive both
       AmaxS and AmaxO dependencies from UIDs before capture. */
    const cudnnBackendDescriptor_t operations[] = {
        copy_o_op.value, sdpa.value, copy_s_op.value};
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
              operations, 3);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
              &session.handle);
    graph.finalize();

    BackendDescriptor engine(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    const int64_t engine_index = 0;
    engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &graph.value);
    engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64,
               &engine_index);
    engine.finalize();
    BackendDescriptor config(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    config.set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
               &engine.value);
    config.finalize();
    BackendDescriptor plan(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
             CUDNN_TYPE_BACKEND_DESCRIPTOR, &config.value);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE,
             &session.handle);
    plan.finalize();

    int64_t returned = 0, workspace_size = 0;
    check(cudnnBackendGetAttribute(plan.value,
                                   CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                   CUDNN_TYPE_INT64, 1, &returned,
                                   &workspace_size),
          "query FP8 composite workspace");
    if (returned != 1 || workspace_size <= 1)
        throw std::runtime_error("virtual AmaxS/AmaxO did not allocate workspace");
    DeviceBuffer workspace(static_cast<size_t>(workspace_size));
    DeviceBuffer short_workspace(static_cast<size_t>(workspace_size - 1));

    const std::vector<int64_t> uids{
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
        115, 116};
    auto make_pack = [&](void *output, void *attention, void *copy_s,
                         void *copy_o) {
        return std::vector<void *>{
            q.data, k.data, v.data, output, attention, descale_q.data,
            descale_k.data, descale_v.data, descale_s.data, scale_s.data,
            scale_o.data, copy_s, copy_o};
    };
    VariantPack pack_a(uids, make_pack(o_a.data, attention_a.data,
                                      copy_s_a.data, copy_o_a.data),
                       workspace.data);
    VariantPack pack_b(uids, make_pack(o_b.data, attention_b.data,
                                      copy_s_b.data, copy_o_b.data),
                       workspace.data);

    CudaGraph graph_a;
    check(cudnnBackendPopulateCudaGraph(session.handle, plan.value, pack_a.value,
                                       graph_a.value),
          "populate FP8 virtual-Amax graph");
    size_t graph_nodes = 0;
    check(cudaGraphGetNodes(graph_a.value, nullptr, &graph_nodes),
          "count populated FP8 graph nodes");
    if (graph_nodes < 4)
        throw std::runtime_error("populated FP8 graph omitted SDPA, amax reset, or consumers");
    if (o_a.read<uint8_t>() != output_canary ||
        copy_s_a.read<float>() != scalar_canary ||
        copy_o_a.read<float>() != scalar_canary)
        throw std::runtime_error("PopulateCudaGraph executed its nodes before graph launch");

    CudaGraphExec executable;
    check(cudaGraphInstantiate(&executable.value, graph_a.value, 0),
          "instantiate populated FP8 graph");
    check(cudaGraphLaunch(executable.value, session.stream),
          "launch populated FP8 graph");
    check(cudaStreamSynchronize(session.stream), "synchronize populated FP8 graph");
    const float first_amax_s = copy_s_a.read<float>();
    const float first_amax_o = copy_o_a.read<float>();
    expect_close(first_amax_s, 0.7310586f, 0.02f, "first AmaxS");
    expect_close(first_amax_o, 2.53125f, 0.08f, "first AmaxO");
    if (o_a.read<uint8_t>() == output_canary)
        throw std::runtime_error("populated graph did not write its first O destination");

    check(cudnnBackendUpdateCudaGraph(session.handle, plan.value, pack_b.value,
                                     graph_a.value),
          "update FP8 graph with new output bindings");
    cudaGraphExecUpdateResultInfo update_info{};
    check(cudaGraphExecUpdate(executable.value, graph_a.value, &update_info),
          "update executable with new FP8 graph parameters");
    if (update_info.result != cudaGraphExecUpdateSuccess)
        throw std::runtime_error("CUDA Graph executable rejected updated FP8 destinations");
    if (o_b.read<uint8_t>() != output_canary ||
        copy_s_b.read<float>() != scalar_canary ||
        copy_o_b.read<float>() != scalar_canary)
        throw std::runtime_error("UpdateCudaGraph executed replacement nodes eagerly");

    check(cudaGraphLaunch(executable.value, session.stream),
          "launch updated FP8 graph");
    check(cudaStreamSynchronize(session.stream), "synchronize updated FP8 graph");
    const float updated_amax_s = copy_s_b.read<float>();
    const float updated_amax_o = copy_o_b.read<float>();
    expect_close(updated_amax_s, 0.5f, 0.01f, "updated AmaxS");
    expect_close(updated_amax_o, 2.0f, 0.02f, "updated AmaxO");
    if (o_b.read<uint8_t>() == output_canary ||
        o_a.read<uint8_t>() == output_canary ||
        std::fabs(updated_amax_s - first_amax_s) < 0.1f ||
        std::fabs(updated_amax_o - first_amax_o) < 0.2f)
        throw std::runtime_error("updated graph missed new destinations or retained stale amax values");
    if (copy_s_a.read<float>() != first_amax_s ||
        copy_o_a.read<float>() != first_amax_o)
        throw std::runtime_error("UpdateCudaGraph wrote to the previous pack's destinations");

    /* A failed update with a one-byte-short workspace must not execute its
       nodes or disturb the already populated graph. */
    o_b.upload(&output_canary);
    copy_s_b.upload(&scalar_canary);
    copy_o_b.upload(&scalar_canary);
    VariantPack short_workspace_pack(
        uids, make_pack(o_b.data, attention_b.data, copy_s_b.data,
                        copy_o_b.data),
        short_workspace.data);
    const cudnnStatus_t short_workspace_status = cudnnBackendUpdateCudaGraph(
        session.handle, plan.value, short_workspace_pack.value,
        graph_a.value);
    if (short_workspace_status != CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND)
        throw std::runtime_error(
            std::string("short-workspace graph update returned ") +
            cudnnGetErrorString(short_workspace_status) +
            " instead of BAD_PARAM_OUT_OF_BOUND");
    if (o_b.read<uint8_t>() != output_canary ||
        copy_s_b.read<float>() != scalar_canary ||
        copy_o_b.read<float>() != scalar_canary)
        throw std::runtime_error("rejected UpdateCudaGraph wrote output data eagerly");

    check(cudaGraphExecUpdate(executable.value, graph_a.value, &update_info),
          "retain graph after rejected short-workspace update");
    if (update_info.result != cudaGraphExecUpdateSuccess)
        throw std::runtime_error("rejected update changed the existing CUDA graph");
    check(cudaGraphLaunch(executable.value, session.stream),
          "replay graph after rejected short-workspace update");
    check(cudaStreamSynchronize(session.stream),
          "synchronize graph after rejected short-workspace update");
    expect_close(copy_s_b.read<float>(), 0.5f, 0.01f,
                 "AmaxS after rejected update");
    expect_close(copy_o_b.read<float>(), 2.0f, 0.02f,
                 "AmaxO after rejected update");
    if (o_b.read<uint8_t>() == output_canary ||
        copy_s_a.read<float>() != first_amax_s ||
        copy_o_a.read<float>() != first_amax_o)
        throw std::runtime_error("replay after rejected update lost valid destinations");

    std::printf("PASS FP8 SDPA virtual AmaxS/AmaxO consumers, UID dependency ordering, PopulateCudaGraph, UpdateCudaGraph destination rebinding, fresh replay reductions, and short-workspace rejection\n");
}

} // namespace

int main() {
    try {
        run_virtual_amax_graph_update();
        return 0;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "FP8 SDPA composite graph regression failed: %s\n",
                     error.what());
        return 1;
    }
}
