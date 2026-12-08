#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
using Shape = std::array<int64_t, 4>;
constexpr int kBatch = 2;
constexpr int kHeads = 1;
constexpr int kQueries = 3;
constexpr int kKeys = 5;
constexpr int64_t kUidX = 100;
constexpr int64_t kUidMiddle = 101;
constexpr int64_t kUidY = 102;
constexpr int64_t kUidFillRight = 103;
constexpr int64_t kUidBoundRight = 104;
constexpr int64_t kUidFillLeft = 105;
constexpr int64_t kUidBoundLeft = 106;
constexpr int64_t kUidQueryLengths = 107;
constexpr int64_t kUidKvLengths = 108;
constexpr unsigned char kCanary = 0xa5;

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

void check(cudnnStatus_t status) {
  require(status == CUDNN_STATUS_SUCCESS, cudnnGetErrorString(status));
}

struct Buffer {
  void *ptr{};
  explicit Buffer(size_t bytes) {
    if (bytes)
      check(cudaMalloc(&ptr, bytes));
  }
  ~Buffer() {
    if (ptr)
      (void)cudaFree(ptr);
  }
  Buffer(const Buffer &) = delete;
  Buffer &operator=(const Buffer &) = delete;
};

struct Tensor {
  Shape dimensions;
  Shape strides;
  cudnnDataType_t type;
  size_t width;
  size_t guard = 32;
  std::vector<unsigned char> host;
  std::vector<unsigned char> expected;
  Buffer buffer;

  Tensor(Shape shape, cudnnDataType_t data_type, size_t element_width,
         int64_t row_stride = 0)
      : dimensions(shape),
        strides{shape[1] * shape[2] * (row_stride ? row_stride : padded_stride(shape[3])),
                shape[2] * (row_stride ? row_stride : padded_stride(shape[3])),
                row_stride ? row_stride : padded_stride(shape[3]), 1},
        type(data_type), width(element_width),
        host(2 * guard + extent_bytes(), kCanary), expected(host),
        buffer(host.size()) {}

  static int64_t padded_stride(int64_t width) {
    return ((width + 7) / 8) * 8 + 8;
  }

  size_t extent_bytes() const {
    uint64_t last = 0;
    for (size_t axis = 0; axis < 4; ++axis)
      last += (uint64_t)(dimensions[axis] - 1) * (uint64_t)strides[axis];
    return (size_t)(last + 1) * width;
  }

  size_t offset(int batch, int head, int query, int key) const {
    return guard + width * (batch * strides[0] + head * strides[1] +
                            query * strides[2] + key * strides[3]);
  }

  void *data() const {
    return static_cast<unsigned char *>(buffer.ptr) + guard;
  }

  void upload() const {
    check(cudaMemcpy(buffer.ptr, host.data(), host.size(), cudaMemcpyHostToDevice));
  }

  void write_float(std::vector<unsigned char> &bytes, size_t at, float value) const {
    std::memcpy(bytes.data() + at, &value, sizeof(value));
  }

  float read_float(const std::vector<unsigned char> &bytes, size_t at) const {
    float value = 0;
    std::memcpy(&value, bytes.data() + at, sizeof(value));
    return value;
  }

  void verify(bool compare_expected, const char *label) const {
    std::vector<unsigned char> actual(host.size());
    check(cudaMemcpy(actual.data(), buffer.ptr, actual.size(), cudaMemcpyDeviceToHost));
    if (!compare_expected) {
      require(actual == host, label);
      return;
    }
    for (int batch = 0; batch < dimensions[0]; ++batch)
      for (int head = 0; head < dimensions[1]; ++head)
        for (int query = 0; query < dimensions[2]; ++query)
          for (int key = 0; key < dimensions[3]; ++key) {
            const size_t at = offset(batch, head, query, key);
            const float got = read_float(actual, at);
            const float want = read_float(expected, at);
            require((std::isinf(got) && std::isinf(want) && std::signbit(got) == std::signbit(want)) ||
                        got == want,
                    label);
          }
    auto logical_only = actual;
    for (int batch = 0; batch < dimensions[0]; ++batch)
      for (int head = 0; head < dimensions[1]; ++head)
        for (int query = 0; query < dimensions[2]; ++query)
          for (int key = 0; key < dimensions[3]; ++key) {
            const size_t at = offset(batch, head, query, key);
            std::copy_n(expected.begin() + at, width, logical_only.begin() + at);
          }
    require(logical_only == expected, "output pitch or guard bytes were overwritten");
  }
};

struct Session {
  cudaStream_t stream{};
  cudnnHandle_t handle{};
  Session() {
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudnnCreate(&handle));
    check(cudnnSetStream(handle, stream));
  }
  ~Session() {
    if (handle)
      (void)cudnnDestroy(handle);
    if (stream)
      (void)cudaStreamDestroy(stream);
  }
};

struct Descriptor {
  cudnnBackendDescriptor_t value{};
  ~Descriptor() {
    if (value)
      (void)cudnnBackendDestroyDescriptor(value);
  }
  Descriptor() = default;
  Descriptor(const Descriptor &) = delete;
  Descriptor &operator=(const Descriptor &) = delete;
  void create(cudnnBackendDescriptorType_t type) {
    check(cudnnBackendCreateDescriptor(type, &value));
  }
  void set(cudnnBackendAttributeName_t name, cudnnBackendAttributeType_t type,
           const void *element, int64_t count = 1) {
    check(cudnnBackendSetAttribute(value, name, type, count, element));
  }
  void finalize() { check(cudnnBackendFinalize(value)); }
};

void describe_tensor(Descriptor &descriptor, const Shape &dimensions,
                     const Shape &strides, cudnnDataType_t type, int64_t uid,
                     bool is_virtual, bool by_value) {
  const int64_t alignment = 16;
  descriptor.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
  descriptor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
  descriptor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64,
                 dimensions.data(), dimensions.size());
  descriptor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
                 strides.data(), strides.size());
  descriptor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
  descriptor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, &alignment);
  if (is_virtual)
    descriptor.set(CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, &is_virtual);
  if (by_value)
    descriptor.set(CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, &by_value);
  descriptor.finalize();
}

struct Plan {
  Descriptor engine;
  Descriptor config;
  Descriptor plan;

  Plan(const Session &session, const Descriptor &graph) {
    const int64_t global_index = 0;
    engine.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR,
               &graph.value);
    engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &global_index);
    engine.finalize();
    config.create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
    config.set(CUDNN_ATTR_ENGINECFG_ENGINE, CUDNN_TYPE_BACKEND_DESCRIPTOR,
               &engine.value);
    config.finalize();
    plan.create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG,
             CUDNN_TYPE_BACKEND_DESCRIPTOR, &config.value);
    plan.set(CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE,
             &session.handle);
    plan.finalize();
  }
};

struct CapturedGraph {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  ~CapturedGraph() {
    if (executable)
      (void)cudaGraphExecDestroy(executable);
    if (graph)
      (void)cudaGraphDestroy(graph);
  }
};

struct LengthPair {
  std::array<int32_t, kBatch> q;
  std::array<int64_t, kBatch> kv;
};

void set_lengths(Tensor &q, Tensor &kv, const LengthPair &lengths) {
  for (int batch = 0; batch < kBatch; ++batch) {
    std::memcpy(q.host.data() + q.offset(batch, 0, 0, 0), &lengths.q[batch], sizeof(int32_t));
    std::memcpy(kv.host.data() + kv.offset(batch, 0, 0, 0), &lengths.kv[batch], sizeof(int64_t));
  }
}

void prepare_expected(const Tensor &x, Tensor &middle, Tensor &y,
                      const LengthPair &lengths, int32_t right_bound,
                      float left_bound, float right_fill, float left_fill) {
  middle.expected = middle.host;
  y.expected = y.host;
  for (int batch = 0; batch < kBatch; ++batch) {
    const int64_t q_length = std::min<int64_t>(kQueries, std::max<int64_t>(0, lengths.q[batch]));
    const int64_t kv_length = std::min<int64_t>(kKeys, std::max<int64_t>(0, lengths.kv[batch]));
    const int64_t shift = kv_length - q_length;
    for (int query = 0; query < kQueries; ++query) {
      for (int key = 0; key < kKeys; ++key) {
        const float score = x.read_float(x.host, x.offset(batch, 0, query, key));
        const bool right_keep = key <= query + shift + right_bound;
        const bool left_keep = key > query + shift - left_bound;
        const float after_right = right_keep ? score : right_fill;
        const float after_both = left_keep ? after_right : left_fill;
        middle.write_float(middle.expected, middle.offset(batch, 0, query, key), after_right);
        y.write_float(y.expected, y.offset(batch, 0, query, key), after_both);
      }
    }
  }
}

void run() {
  Session session;
  Tensor x({kBatch, kHeads, kQueries, kKeys}, CUDNN_DATA_FLOAT, sizeof(float));
  Tensor middle({kBatch, kHeads, kQueries, kKeys}, CUDNN_DATA_FLOAT, sizeof(float));
  Tensor y({kBatch, kHeads, kQueries, kKeys}, CUDNN_DATA_FLOAT, sizeof(float), kKeys + 3);
  Tensor query_lengths({kBatch, 1, 1, 1}, CUDNN_DATA_INT32, sizeof(int32_t));
  Tensor kv_lengths({kBatch, 1, 1, 1}, CUDNN_DATA_INT64, sizeof(int64_t));

  for (int batch = 0; batch < kBatch; ++batch)
    for (int query = 0; query < kQueries; ++query)
      for (int key = 0; key < kKeys; ++key)
        x.write_float(x.host, x.offset(batch, 0, query, key),
                      (float)(100 * batch + 10 * query + key));

  const Shape x_shape = x.dimensions, x_stride = x.strides;
  const Shape middle_shape = middle.dimensions, middle_stride = middle.strides;
  const Shape y_shape = y.dimensions, y_stride = y.strides;
  const Shape scalar_shape{1, 1, 1, 1}, scalar_stride{1, 1, 1, 1};
  Descriptor x_desc, middle_desc, y_desc, fill_right_desc, bound_right_desc;
  Descriptor fill_left_desc, bound_left_desc, q_lengths_desc, kv_lengths_desc;
  describe_tensor(x_desc, x_shape, x_stride, CUDNN_DATA_FLOAT, kUidX, false, false);
  describe_tensor(middle_desc, middle_shape, middle_stride, CUDNN_DATA_FLOAT,
                  kUidMiddle, false, false);
  describe_tensor(y_desc, y_shape, y_stride, CUDNN_DATA_FLOAT, kUidY, false, false);

  float fill_right = -std::numeric_limits<float>::infinity();
  int32_t right_bound = 1;
  float fill_left = -std::numeric_limits<float>::infinity();
  float left_bound = 2.5f;
  describe_tensor(fill_right_desc, scalar_shape, scalar_stride, CUDNN_DATA_FLOAT,
                  kUidFillRight, false, true);
  describe_tensor(bound_right_desc, scalar_shape, scalar_stride, CUDNN_DATA_INT32,
                  kUidBoundRight, false, true);
  describe_tensor(fill_left_desc, scalar_shape, scalar_stride, CUDNN_DATA_FLOAT,
                  kUidFillLeft, false, true);
  describe_tensor(bound_left_desc, scalar_shape, scalar_stride, CUDNN_DATA_FLOAT,
                  kUidBoundLeft, false, true);
  const Shape lengths_shape{kBatch, 1, 1, 1};
  const Shape lengths_stride{query_lengths.strides[0], 1, 1, 1};
  describe_tensor(q_lengths_desc, lengths_shape, lengths_stride, CUDNN_DATA_INT32,
                  kUidQueryLengths, false, false);
  const Shape kv_stride{kv_lengths.strides[0], 1, 1, 1};
  describe_tensor(kv_lengths_desc, lengths_shape, kv_stride, CUDNN_DATA_INT64,
                  kUidKvLengths, false, false);

  Descriptor right_op, left_op, graph;
  const cudnnPointwiseMode_t right_mode = CUDNN_POINTWISE_CMP_GE;
  right_op.create(CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &x_desc.value);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &middle_desc.value);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &fill_right_desc.value);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE,
               CUDNN_TYPE_POINTWISE_MODE, &right_mode);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SHIFT_RIGHT_BOUND_DESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &bound_right_desc.value);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &q_lengths_desc.value);
  right_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC,
               CUDNN_TYPE_BACKEND_DESCRIPTOR, &kv_lengths_desc.value);
  right_op.finalize();

  const cudnnPointwiseMode_t left_mode = CUDNN_POINTWISE_CMP_GT;
  left_op.create(CUDNN_BACKEND_OPERATION_DIAGONAL_BAND_MASK_DESCRIPTOR);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_XDESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &middle_desc.value);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_YDESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &y_desc.value);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_BDESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &fill_left_desc.value);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_COMPARISON_MODE,
              CUDNN_TYPE_POINTWISE_MODE, &left_mode);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_LEFT_BOUND_DESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &bound_left_desc.value);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_QDESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &q_lengths_desc.value);
  left_op.set(CUDNN_ATTR_OPERATION_DIAGONAL_BAND_MASK_SEQ_LEN_KVDESC,
              CUDNN_TYPE_BACKEND_DESCRIPTOR, &kv_lengths_desc.value);
  left_op.finalize();

  const cudnnBackendDescriptor_t operations[] = {right_op.value, left_op.value};
  graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            operations, 2);
  graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, &session.handle);
  graph.finalize();
  Plan built(session, graph);

  int64_t workspace_bytes = 0, returned = 0;
  check(cudnnBackendGetAttribute(built.plan.value,
      CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64,
      1, &returned, &workspace_bytes));
  require(returned == 1 && workspace_bytes >= 0, "invalid diagonal mask workspace size");
  Buffer workspace((size_t)workspace_bytes);

  const std::array<int64_t, 9> uids{
      kUidX, kUidMiddle, kUidY, kUidFillRight, kUidBoundRight,
      kUidFillLeft, kUidBoundLeft, kUidQueryLengths, kUidKvLengths};
  const auto make_pack = [&](Descriptor &pack) {
    void *pointers[] = {x.data(), middle.data(), y.data(), &fill_right,
                        &right_bound, &fill_left, &left_bound,
                        query_lengths.data(), kv_lengths.data()};
    pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
             pointers, (int64_t)uids.size());
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
             uids.data(), (int64_t)uids.size());
    if (workspace_bytes)
      pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
               &workspace.ptr);
    pack.finalize();
  };
  Descriptor pack;
  make_pack(pack);

  x.upload();
  middle.upload();
  y.upload();
  const LengthPair warm_lengths{{3, 2}, {3, 4}};
  set_lengths(query_lengths, kv_lengths, warm_lengths);
  query_lengths.upload();
  kv_lengths.upload();

  /* A NaN bound on the second node must fail before either graph node writes
     to the externally visible intermediate or output. */
  left_bound = std::numeric_limits<float>::quiet_NaN();
  require(cudnnBackendExecute(session.handle, built.plan.value, pack.value) ==
              CUDNN_STATUS_BAD_PARAM,
          "NaN band bound was not rejected");
  check(cudaStreamSynchronize(session.stream));
  middle.verify(false, "invalid bound wrote the intermediate");
  y.verify(false, "invalid bound wrote the output");
  left_bound = 2.5f;

  const int32_t right = right_bound;
  fill_right = -7.25f;
  fill_left = 3.5f;
  prepare_expected(x, middle, y, warm_lengths, right, left_bound,
                   fill_right, fill_left);
  check(cudnnBackendExecute(session.handle, built.plan.value, pack.value));
  check(cudaStreamSynchronize(session.stream));
  middle.verify(true, "finite right fill numeric mismatch");
  y.verify(true, "finite left/right fill numeric mismatch");

  fill_right = -std::numeric_limits<float>::infinity();
  fill_left = -std::numeric_limits<float>::infinity();
  prepare_expected(x, middle, y, warm_lengths, right, left_bound,
                   fill_right, fill_left);
  check(cudnnBackendExecute(session.handle, built.plan.value, pack.value));
  check(cudaStreamSynchronize(session.stream));
  middle.verify(true, "right band mask numeric mismatch");
  y.verify(true, "combined left/right band mask numeric mismatch");

  CapturedGraph captured;
  check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeThreadLocal));
  check(cudnnBackendExecute(session.handle, built.plan.value, pack.value));
  check(cudaStreamEndCapture(session.stream, &captured.graph));
  require(captured.graph != nullptr, "diagonal band mask capture returned no graph");
  check(cudaGraphInstantiate(&captured.executable, captured.graph, 0));

  const std::array<LengthPair, 2> replay_lengths{{
      LengthPair{{1, 3}, {5, 2}},
      LengthPair{{2, 1}, {4, 1}}}};
  for (size_t replay = 0; replay < replay_lengths.size(); ++replay) {
    const LengthPair &lengths = replay_lengths[replay];
    set_lengths(query_lengths, kv_lengths, lengths);
    query_lengths.upload();
    kv_lengths.upload();
    middle.upload();
    y.upload();
    prepare_expected(x, middle, y, lengths, right, left_bound,
                     fill_right, fill_left);
    check(cudaGraphLaunch(captured.executable, session.stream));
    check(cudaStreamSynchronize(session.stream));
    middle.verify(true, "right band mask replay mismatch");
    y.verify(true, "left/right band mask replay mismatch");
  }
  x.verify(false, "band mask modified input scores");
  std::puts("PASS cuDNN standalone diagonal band: bounds, fills, dynamic lengths, pitch, pre-write validation, 2 graph replays");
}
} // namespace

int main() {
  try {
    run();
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "cudnn_diagonal_band: %s\n", error.what());
    return 1;
  }
}
