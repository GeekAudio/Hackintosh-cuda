#include <cuda_runtime_api.h>
#include <cudnn.h>
#include <cudnn_backend.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using Shape = std::array<int64_t, 4>;
constexpr int kRows = 16;
constexpr int kColumns = 16;
constexpr int64_t kInputRowStride = 21;
constexpr int64_t kOutputRowStride = 23;
constexpr size_t kGuardBytes = 64;
constexpr unsigned char kCanary = 0xa7;
constexpr int64_t kInputUid = 1801;
constexpr int64_t kOutputUid = 1802;
constexpr int64_t kAuxiliaryUid = 1803;

void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(cudaError_t status) {
  require(status == cudaSuccess, cudaGetErrorString(status));
}

void check(cudnnStatus_t status) {
  require(status == CUDNN_STATUS_SUCCESS, cudnnGetErrorString(status));
}

struct DeviceBuffer {
  void *pointer{};
  size_t bytes{};

  DeviceBuffer() = default;

  explicit DeviceBuffer(size_t size) { allocate(size); }

  ~DeviceBuffer() {
    if (pointer)
      (void)cudaFree(pointer);
  }

  DeviceBuffer(const DeviceBuffer &) = delete;
  DeviceBuffer &operator=(const DeviceBuffer &) = delete;

  void allocate(size_t size) {
    if (size == 0)
      return;
    require(pointer == nullptr, "device buffer was already allocated");
    check(cudaMalloc(&pointer, size));
    bytes = size;
  }
};

struct PinnedBuffer {
  unsigned char *pointer{};
  size_t bytes{};

  explicit PinnedBuffer(size_t size) : bytes(size) {
    check(cudaHostAlloc(reinterpret_cast<void **>(&pointer), bytes,
                        cudaHostAllocPortable));
  }

  ~PinnedBuffer() {
    if (pointer)
      (void)cudaFreeHost(pointer);
  }

  PinnedBuffer(const PinnedBuffer &) = delete;
  PinnedBuffer &operator=(const PinnedBuffer &) = delete;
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
           const void *data, int64_t count = 1) {
    check(cudnnBackendSetAttribute(value, name, type, count, data));
  }

  void finalize() { check(cudnnBackendFinalize(value)); }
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

  Session(const Session &) = delete;
  Session &operator=(const Session &) = delete;
};

struct Capture {
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};

  ~Capture() {
    if (executable)
      (void)cudaGraphExecDestroy(executable);
    if (graph)
      (void)cudaGraphDestroy(graph);
  }

  Capture(const Capture &) = delete;
  Capture &operator=(const Capture &) = delete;
  Capture() = default;
};

size_t input_extent_bytes() {
  const int64_t last = (kRows - 1) * kInputRowStride + kColumns;
  return static_cast<size_t>(last);
}

size_t output_extent_bytes() {
  const int64_t last = (kRows - 1) * kOutputRowStride + kColumns;
  return static_cast<size_t>(last) * sizeof(float);
}

size_t input_offset(int row, int column) {
  return kGuardBytes + static_cast<size_t>(row * kInputRowStride + column);
}

size_t output_offset(int row, int column) {
  return kGuardBytes + static_cast<size_t>(row * kOutputRowStride + column) *
                            sizeof(float);
}

float decode_e4m3fn(unsigned char bits) {
  const bool negative = (bits & 0x80u) != 0;
  const unsigned exponent = (bits >> 3) & 0x0fu;
  const unsigned mantissa = bits & 0x07u;
  if (exponent == 0 && mantissa == 0)
    return std::copysign(0.0f, negative ? -1.0f : 1.0f);
  if (exponent == 0 && mantissa != 0) {
    const float value = std::ldexp(static_cast<float>(mantissa), -9);
    return negative ? -value : value;
  }
  if (exponent == 15 && mantissa == 7)
    return std::numeric_limits<float>::quiet_NaN();
  const float significand = 1.0f + static_cast<float>(mantissa) * 0.125f;
  const float value = std::ldexp(significand, static_cast<int>(exponent) - 7);
  return negative ? -value : value;
}

float decode_e5m2(unsigned char bits) {
  const bool negative = (bits & 0x80u) != 0;
  const unsigned exponent = (bits >> 2) & 0x1fu;
  const unsigned mantissa = bits & 0x03u;
  if (exponent == 0 && mantissa == 0)
    return std::copysign(0.0f, negative ? -1.0f : 1.0f);
  if (exponent == 0 && mantissa != 0) {
    const float value = std::ldexp(static_cast<float>(mantissa), -16);
    return negative ? -value : value;
  }
  if (exponent == 31) {
    if (mantissa != 0)
      return std::numeric_limits<float>::quiet_NaN();
    return std::copysign(std::numeric_limits<float>::infinity(),
                         negative ? -1.0f : 1.0f);
  }
  const float significand = 1.0f + static_cast<float>(mantissa) * 0.25f;
  const float value = std::ldexp(significand, static_cast<int>(exponent) - 15);
  return negative ? -value : value;
}

uint32_t float_bits(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

struct Fp8DecodeCase {
  cudnnDataType_t type;
  const char *name;
  float (*decode)(unsigned char);
};

void set_tensor(Descriptor &descriptor, cudnnDataType_t type,
                const Shape &dimensions, const Shape &strides, int64_t uid,
                int64_t byte_alignment) {
  descriptor.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
  descriptor.set(CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, &type);
  descriptor.set(CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64,
                 dimensions.data(), dimensions.size());
  descriptor.set(CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64,
                 strides.data(), strides.size());
  descriptor.set(CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, &uid);
  descriptor.set(CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64,
                 &byte_alignment);
  descriptor.finalize();
}

cudnnStatus_t finalize_pointwise_graph(const Session &session,
                                       cudnnPointwiseMode_t mode,
                                       cudnnDataType_t input_type,
                                       cudnnDataType_t output_type,
                                       bool with_b) {
  const Shape dimensions{1, 1, 2, 4};
  const Shape strides{16, 16, 8, 1};
  const int64_t input_uid = kInputUid;
  const int64_t output_uid = kOutputUid;
  const int64_t auxiliary_uid = kAuxiliaryUid;
  const int64_t input_alignment = input_type == CUDNN_DATA_FLOAT ? 4 : 1;
  const int64_t output_alignment = output_type == CUDNN_DATA_FLOAT ? 4 : 1;
  Descriptor input, output, auxiliary, pointwise, operation, graph;
  set_tensor(input, input_type, dimensions, strides, input_uid,
             input_alignment);
  set_tensor(output, output_type, dimensions, strides, output_uid,
             output_alignment);
  if (with_b)
    set_tensor(auxiliary, input_type, dimensions, strides, auxiliary_uid,
               input_alignment);

  const cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
  pointwise.create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
  pointwise.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, &mode);
  pointwise.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE,
                &compute_type);
  pointwise.finalize();

  operation.create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
  operation.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, &pointwise.value);
  operation.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, &input.value);
  if (with_b)
    operation.set(CUDNN_ATTR_OPERATION_POINTWISE_BDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &auxiliary.value);
  operation.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                CUDNN_TYPE_BACKEND_DESCRIPTOR, &output.value);
  operation.finalize();

  cudnnBackendDescriptor_t operations[] = {operation.value};
  graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
  graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
            operations, 1);
  graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
            &session.handle);
  return cudnnBackendFinalize(graph.value);
}

void require_fp8_rejections(const Session &session) {
  const cudnnStatus_t expected = CUDNN_STATUS_NOT_SUPPORTED_DATA_TYPE;
  struct RejectedGraph {
    const char *name;
    cudnnPointwiseMode_t mode;
    cudnnDataType_t input;
    cudnnDataType_t output;
    bool with_b;
  };
  const RejectedGraph cases[] = {
      {"E4M3 to E5M2 IDENTITY", CUDNN_POINTWISE_IDENTITY,
       CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E5M2, false},
      {"FP32 to E4M3 IDENTITY", CUDNN_POINTWISE_IDENTITY,
       CUDNN_DATA_FLOAT, CUDNN_DATA_FP8_E4M3, false},
      {"E4M3 ADD", CUDNN_POINTWISE_ADD,
       CUDNN_DATA_FP8_E4M3, CUDNN_DATA_FP8_E4M3, true},
  };
  for (const RejectedGraph &test : cases) {
    const cudnnStatus_t actual = finalize_pointwise_graph(
        session, test.mode, test.input, test.output, test.with_b);
    require(actual == expected,
            std::string("FP8 ") + test.name + " returned " +
                cudnnGetErrorString(actual) + ", expected " +
                cudnnGetErrorString(expected));
  }
  std::puts("PASS cuDNN Backend FP8 graph rejects E4M3 to E5M2 IDENTITY, FP32 encode and FP8 ADD as NOT_SUPPORTED_DATA_TYPE");
}

struct BackendPlan {
  Descriptor input;
  Descriptor output;
  Descriptor pointwise;
  Descriptor operation;
  Descriptor graph;
  Descriptor engine;
  Descriptor config;
  Descriptor plan;
  Descriptor pack;
  DeviceBuffer input_buffer;
  DeviceBuffer output_buffer;
  DeviceBuffer workspace;
  int64_t workspace_bytes{};

  explicit BackendPlan(const Session &session, const Fp8DecodeCase &format)
      : input_buffer(2 * kGuardBytes + input_extent_bytes()),
        output_buffer(2 * kGuardBytes + output_extent_bytes()) {
    const Shape dimensions{1, 1, kRows, kColumns};
    const Shape input_strides{static_cast<int64_t>(UINT32_MAX) + 4097,
                              kRows * kInputRowStride,
                              kInputRowStride, 1};
    const Shape output_strides{static_cast<int64_t>(UINT32_MAX) + 8193,
                               kRows * kOutputRowStride,
                               kOutputRowStride, 1};
    set_tensor(input, format.type, dimensions, input_strides, kInputUid, 1);
    set_tensor(output, CUDNN_DATA_FLOAT, dimensions, output_strides,
               kOutputUid, alignof(float));

    const cudnnPointwiseMode_t mode = CUDNN_POINTWISE_IDENTITY;
    const cudnnDataType_t compute_type = CUDNN_DATA_FLOAT;
    pointwise.create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    pointwise.set(CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, &mode);
    pointwise.set(CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE,
                  &compute_type);
    pointwise.finalize();

    operation.create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    operation.set(CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &pointwise.value);
    operation.set(CUDNN_ATTR_OPERATION_POINTWISE_XDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &input.value);
    operation.set(CUDNN_ATTR_OPERATION_POINTWISE_YDESC,
                  CUDNN_TYPE_BACKEND_DESCRIPTOR, &output.value);
    operation.finalize();

    cudnnBackendDescriptor_t operations[] = {operation.value};
    graph.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR,
              operations, 1);
    graph.set(CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE,
              &session.handle);
    graph.finalize();

    const int64_t engine_index = 0;
    engine.create(CUDNN_BACKEND_ENGINE_DESCRIPTOR);
    engine.set(CUDNN_ATTR_ENGINE_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR,
               &graph.value);
    engine.set(CUDNN_ATTR_ENGINE_GLOBAL_INDEX, CUDNN_TYPE_INT64, &engine_index);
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

    int64_t returned = 0;
    check(cudnnBackendGetAttribute(plan.value,
                                   CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE,
                                   CUDNN_TYPE_INT64, 1, &returned,
                                   &workspace_bytes));
    require(returned == 1 && workspace_bytes >= 0,
            "invalid FP8 identity workspace size");
    workspace.allocate(static_cast<size_t>(workspace_bytes));

    const std::array<int64_t, 2> uids{kInputUid, kOutputUid};
    void *pointers[] = {static_cast<unsigned char *>(input_buffer.pointer) +
                            kGuardBytes,
                        static_cast<unsigned char *>(output_buffer.pointer) +
                            kGuardBytes};
    pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
             pointers, uids.size());
    pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
             uids.data(), uids.size());
    if (workspace_bytes > 0) {
      pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
               &workspace.pointer);
    }
    pack.finalize();
  }
};

void fill_input(const Fp8DecodeCase &format, int replay,
                std::vector<unsigned char> &input,
                std::vector<unsigned char> &output) {
  input.assign(2 * kGuardBytes + input_extent_bytes(), kCanary);
  output.assign(2 * kGuardBytes + output_extent_bytes(), kCanary);
  for (int row = 0; row < kRows; ++row) {
    for (int column = 0; column < kColumns; ++column) {
      const unsigned index = static_cast<unsigned>(row * kColumns + column);
      const unsigned char encoded = replay == 0
                                        ? static_cast<unsigned char>(index)
                                        : static_cast<unsigned char>(index * 73u + 19u);
      input[input_offset(row, column)] = encoded;
      const float expected = format.decode(encoded);
      std::memcpy(output.data() + output_offset(row, column), &expected,
                  sizeof(expected));
    }
  }
}

void upload_output_canaries(const Session &session, BackendPlan &test,
                            const std::vector<unsigned char> &host_output) {
  check(cudaMemcpyAsync(test.output_buffer.pointer, host_output.data(),
                        host_output.size(), cudaMemcpyHostToDevice,
                        session.stream));
  check(cudaStreamSynchronize(session.stream));
}

void upload_input(const Session &session, const BackendPlan &test,
                  const std::vector<unsigned char> &host_input,
                  PinnedBuffer &staging) {
  std::memcpy(staging.pointer, host_input.data(), host_input.size());
  check(cudaMemcpyAsync(test.input_buffer.pointer, staging.pointer,
                        staging.bytes, cudaMemcpyHostToDevice, session.stream));
  check(cudaStreamSynchronize(session.stream));
}

void verify_undersized_output_binding(const Session &session,
                                      const BackendPlan &test,
                                      const std::vector<unsigned char> &
                                          expected_input,
                                      const std::vector<unsigned char> &
                                          expected_output) {
  constexpr size_t short_extent = 1;
  const size_t short_bytes = kGuardBytes + short_extent;
  DeviceBuffer short_output(short_bytes);
  std::vector<unsigned char> short_host(short_bytes, kCanary);
  check(cudaMemcpy(short_output.pointer, short_host.data(), short_host.size(),
                   cudaMemcpyHostToDevice));

  const std::array<int64_t, 2> uids{kInputUid, kOutputUid};
  void *pointers[] = {
      static_cast<unsigned char *>(test.input_buffer.pointer) + kGuardBytes,
      static_cast<unsigned char *>(short_output.pointer) + kGuardBytes};
  Descriptor short_pack;
  short_pack.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
  short_pack.set(CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR,
                 pointers, uids.size());
  short_pack.set(CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64,
                 uids.data(), uids.size());
  if (test.workspace_bytes > 0)
    short_pack.set(CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR,
                   &test.workspace.pointer);
  short_pack.finalize();

  const cudnnStatus_t status =
      cudnnBackendExecute(session.handle, test.plan.value, short_pack.value);
  require(status == CUDNN_STATUS_BAD_PARAM_OUT_OF_BOUND,
          std::string("FP8 to FP32 identity accepted a one-byte output binding: ") +
              cudnnGetErrorString(status));
  check(cudaStreamSynchronize(session.stream));

  std::vector<unsigned char> short_actual(short_bytes);
  check(cudaMemcpy(short_actual.data(), short_output.pointer,
                   short_actual.size(), cudaMemcpyDeviceToHost));
  require(short_actual == short_host,
          "undersized FP8 identity output binding wrote before rejection");
  std::vector<unsigned char> input_actual(expected_input.size());
  check(cudaMemcpy(input_actual.data(), test.input_buffer.pointer,
                   input_actual.size(), cudaMemcpyDeviceToHost));
  require(input_actual == expected_input,
          "undersized FP8 identity output binding modified its input");
  std::vector<unsigned char> output_actual(expected_output.size());
  check(cudaMemcpy(output_actual.data(), test.output_buffer.pointer,
                   output_actual.size(), cudaMemcpyDeviceToHost));
  require(output_actual == expected_output,
          "undersized FP8 identity output binding modified the valid output");
  std::puts("PASS cuDNN Backend FP8 to FP32 IDENTITY rejects a one-byte output binding before writes");
}

void verify_output(const BackendPlan &test,
                   const std::vector<unsigned char> &expected,
                   const char *format_name) {
  std::vector<unsigned char> actual(expected.size());
  check(cudaMemcpy(actual.data(), test.output_buffer.pointer, actual.size(),
                   cudaMemcpyDeviceToHost));
  std::vector<bool> logical(actual.size(), false);
  for (int row = 0; row < kRows; ++row) {
    for (int column = 0; column < kColumns; ++column) {
      const size_t offset = output_offset(row, column);
      for (size_t byte = 0; byte < sizeof(float); ++byte)
        logical[offset + byte] = true;
      float got = 0.0f;
      float want = 0.0f;
      std::memcpy(&got, actual.data() + offset, sizeof(got));
      std::memcpy(&want, expected.data() + offset, sizeof(want));
      if (std::isnan(want)) {
        require(std::isnan(got), std::string(format_name) +
                                    " FP8 NaN did not decode as NaN");
      } else if (std::isinf(want)) {
        require(std::isinf(got) && std::signbit(got) == std::signbit(want),
                std::string(format_name) +
                    " FP8 infinity did not preserve its sign");
      } else {
        require(float_bits(got) == float_bits(want),
                std::string(format_name) +
                    " FP8 finite value or signed zero did not decode exactly");
      }
    }
  }
  for (size_t byte = 0; byte < actual.size(); ++byte) {
    if (!logical[byte])
      require(actual[byte] == kCanary,
              std::string(format_name) +
                  " FP8 decode wrote to output padding or a guard");
  }
}

void run_format(const Session &session, const Fp8DecodeCase &format) {
  BackendPlan test(session, format);
  const size_t input_bytes = 2 * kGuardBytes + input_extent_bytes();
  PinnedBuffer staging(input_bytes);
  std::vector<unsigned char> host_input;
  std::vector<unsigned char> host_output;

  fill_input(format, 0, host_input, host_output);
  upload_output_canaries(session, test, host_output);
  upload_input(session, test, host_input, staging);
  verify_undersized_output_binding(session, test, host_input, host_output);
  check(cudnnBackendExecute(session.handle, test.plan.value, test.pack.value));
  check(cudaStreamSynchronize(session.stream));
  verify_output(test, host_output, format.name);
  Capture capture;
  check(cudaStreamBeginCapture(session.stream, cudaStreamCaptureModeGlobal));
  const cudnnStatus_t execute_status =
      cudnnBackendExecute(session.handle, test.plan.value, test.pack.value);
  const cudaError_t capture_status = cudaStreamEndCapture(session.stream,
                                                           &capture.graph);
  check(capture_status);
  check(execute_status);
  require(capture.graph != nullptr,
          std::string(format.name) + " FP8 identity capture returned no graph");
  check(cudaGraphInstantiate(&capture.executable, capture.graph, 0));

  cudaStream_t producer{};
  cudaEvent_t input_ready{};
  check(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  check(cudaEventCreateWithFlags(&input_ready, cudaEventDisableTiming));

  for (int replay = 1; replay <= 2; ++replay) {
    fill_input(format, replay, host_input, host_output);
    std::memcpy(staging.pointer, host_input.data(), host_input.size());
    check(cudaMemcpyAsync(test.input_buffer.pointer, staging.pointer,
                          staging.bytes, cudaMemcpyHostToDevice, producer));
    check(cudaEventRecord(input_ready, producer));
    check(cudaStreamWaitEvent(session.stream, input_ready, 0));
    check(cudaGraphLaunch(capture.executable, session.stream));
    check(cudaStreamSynchronize(session.stream));
    check(cudaStreamSynchronize(producer));
    verify_output(test, host_output, format.name);
  }

  check(cudaEventDestroy(input_ready));
  check(cudaStreamDestroy(producer));
  std::printf("PASS cuDNN Backend FP8 %s IDENTITY to FP32: all 256 encodings, exact finite bits and signed zero, signed infinity and NaN classification, padded byte/float strides, guards, 64-bit singleton strides, direct execution and two event-ordered CUDA Graph replays with changed inputs\n",
              format.name);
}

} // namespace

int main() {
  try {
    int device_count = 0;
    check(cudaGetDeviceCount(&device_count));
    require(device_count > 0, "no CUDA device is visible");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, 0));
    std::printf("FP8 decode test device %d, compute capability %d.%d\n", 0,
                properties.major, properties.minor);

    const Fp8DecodeCase formats[] = {
        {CUDNN_DATA_FP8_E4M3, "E4M3FN", decode_e4m3fn},
        {CUDNN_DATA_FP8_E5M2, "E5M2", decode_e5m2},
    };
    Session session;
    require_fp8_rejections(session);
    for (const Fp8DecodeCase &format : formats)
      run_format(session, format);
  } catch (const std::exception &error) {
    std::fprintf(stderr, "FAIL cuDNN FP8 decode: %s\n", error.what());
    return 1;
  }
  return 0;
}
