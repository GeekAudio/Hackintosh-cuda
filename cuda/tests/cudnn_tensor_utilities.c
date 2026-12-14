#include "cuda_runtime_api.h"
#include "cudnn.h"
#include "cudnn_test_float16.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { kN = 2, kC = 2, kH = 2, kW = 3, kOutputStorage = 31 };
static const int kADims[4] = {1, kC, 1, kW};
static const int kAStrides[4] = {8, 3, 3, 1};
static const int kYDims[4] = {kN, kC, kH, kW};
static const int kYStrides[4] = {16, 8, 4, 1};
static const float kGuard = -9127.5f;

#define CHECK_CUDA(call)                                                       \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed: %s (%d)\n", #call,                       \
              cudaGetErrorString(error_), (int)error_);                        \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

#define CHECK_CUDNN(call)                                                      \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed: %s (%d)\n", #call,                       \
              cudnnGetErrorString(status_), (int)status_);                     \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

static size_t offset4(const int strides[4], int n, int c, int h, int w) {
  return (size_t)n * (size_t)strides[0] + (size_t)c * (size_t)strides[1] +
         (size_t)h * (size_t)strides[2] + (size_t)w * (size_t)strides[3];
}

static int compare_value(float actual, float expected) {
  if (isnan(expected))
    return isnan(actual);
  if (isinf(expected))
    return actual == expected;
  return isfinite(actual) && fabsf(actual - expected) <= 1.0e-6f;
}

static int make_tensor(cudnnTensorDescriptor_t *descriptor, int rank,
                       const int *dimensions, const int *strides,
                       cudnnDataType_t data_type) {
  return cudnnCreateTensorDescriptor(descriptor) == CUDNN_STATUS_SUCCESS &&
         cudnnSetTensorNdDescriptor(*descriptor, data_type, rank, dimensions,
                                    strides) == CUDNN_STATUS_SUCCESS;
}

static int run_low_precision_add_case(cudnnHandle_t handle, cudaStream_t stream,
                                      cudnnDataType_t type, const char *name) {
  cudnnTensorDescriptor_t a_desc = NULL, c_desc = NULL;
  uint16_t host_a[6], host_c[kOutputStorage], expected[kOutputStorage];
  uint16_t actual[kOutputStorage];
  uint16_t *device_a = NULL, *device_c = NULL;
  const float alpha = 0.75f, beta_zero = 0.0f, beta = -0.25f;
  const uint16_t guard = cudnn_test_encode16(type, -37.25f);
  const uint16_t nan_value = cudnn_test_encode16(type, NAN);
  int passed = 0;

  if (!make_tensor(&a_desc, 4, kADims, kAStrides, type) ||
      !make_tensor(&c_desc, 4, kYDims, kYStrides, type))
    goto cleanup;
  for (int i = 0; i < 6; ++i)
    host_a[i] = cudnn_test_encode16(type, (float)(i - 2) * 0.375f);
  for (size_t i = 0; i < kOutputStorage; ++i)
    host_c[i] = expected[i] = guard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t ci = offset4(kYStrides, n, c, h, w);
          host_c[ci] = nan_value;
          expected[ci] = cudnn_test_encode16(
              type, alpha * cudnn_test_decode16(type, host_a[ai]));
        }

  CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
  CHECK_CUDA(cudaMalloc((void **)&device_c, sizeof(host_c)));
  CHECK_CUDA(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDA(cudaMemcpyAsync(device_c, host_c, sizeof(host_c),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &alpha, a_desc, device_a, &beta_zero,
                             c_desc, device_c));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_c, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  for (size_t i = 0; i < kOutputStorage; ++i) {
    if (actual[i] != expected[i]) {
      fprintf(stderr, "%s cudnnAddTensor beta=0 mismatch at storage %zu\n",
              name, i);
      goto cleanup;
    }
  }

  for (size_t i = 0; i < kOutputStorage; ++i)
    host_c[i] = expected[i] = guard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t ci = offset4(kYStrides, n, c, h, w);
          const float old_c = (float)(ci + 1u) * 0.125f;
          host_c[ci] = cudnn_test_encode16(type, old_c);
          const float scaled_a = alpha * cudnn_test_decode16(type, host_a[ai]);
          const float rounded_c = cudnn_test_decode16(type, host_c[ci]);
          expected[ci] = cudnn_test_encode16(type,
                                             fmaf(beta, rounded_c, scaled_a));
        }
  CHECK_CUDA(cudaMemcpyAsync(device_c, host_c, sizeof(host_c),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &alpha, a_desc, device_a, &beta, c_desc,
                             device_c));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_c, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  for (size_t i = 0; i < kOutputStorage; ++i) {
    if (actual[i] != expected[i]) {
      fprintf(stderr, "%s cudnnAddTensor beta!=0 mismatch at storage %zu\n",
              name, i);
      goto cleanup;
    }
  }
  printf("PASS cudnnAddTensor %s broadcast, FP32 math, exact low-precision rounding, guards, beta=0 NaN suppression\n",
         name);
  passed = 1;

cleanup:
  if (device_c)
    cudaFree(device_c);
  if (device_a)
    cudaFree(device_a);
  if (c_desc)
    cudnnDestroyTensorDescriptor(c_desc);
  if (a_desc)
    cudnnDestroyTensorDescriptor(a_desc);
  return passed;
}

static int run_low_precision_set_case(cudnnHandle_t handle, cudaStream_t stream,
                                      cudnnDataType_t type, const char *name) {
  enum { kGuardElements = 4 };
  cudnnTensorDescriptor_t y_desc = NULL;
  uint16_t host_y[kOutputStorage + 2 * kGuardElements];
  uint16_t expected[kOutputStorage + 2 * kGuardElements];
  uint16_t actual[kOutputStorage + 2 * kGuardElements];
  uint16_t *device_y_storage = NULL;
  uint16_t *device_y = NULL;
  const uint16_t guard = cudnn_test_encode16(type, -9127.5f);
  const uint16_t scalar_values[] = {
      0x0000u, 0x8000u,
      type == CUDNN_DATA_HALF ? 0x7e35u : 0x7fc5u,
  };
  const char *case_names[] = {"positive zero", "negative zero",
                              "NaN payload"};
  int passed = 0;

  if (!make_tensor(&y_desc, 4, kYDims, kYStrides, type))
    goto cleanup;
  if (cudaMalloc((void **)&device_y_storage, sizeof(host_y)) != cudaSuccess)
    goto cleanup;
  device_y = device_y_storage + kGuardElements;

  for (size_t test = 0; test < sizeof(scalar_values) / sizeof(scalar_values[0]);
       ++test) {
    const uint16_t scalar_with_poison[2] = {scalar_values[test], 0x3f80u};
    for (size_t i = 0; i < sizeof(host_y) / sizeof(host_y[0]); ++i)
      host_y[i] = expected[i] = guard;
    for (int n = 0; n < kN; ++n)
      for (int c = 0; c < kC; ++c)
        for (int h = 0; h < kH; ++h)
          for (int w = 0; w < kW; ++w) {
            const size_t offset = offset4(kYStrides, n, c, h, w);
            expected[kGuardElements + offset] = scalar_values[test];
          }

    if (cudaMemcpyAsync(device_y_storage, host_y, sizeof(host_y),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess)
      goto cleanup;
    if (cudnnSetTensor(handle, y_desc, device_y, scalar_with_poison) !=
        CUDNN_STATUS_SUCCESS) {
      fprintf(stderr, "%s cudnnSetTensor %s failed\n", name,
              case_names[test]);
      goto cleanup;
    }
    if (cudaMemcpyAsync(actual, device_y_storage, sizeof(actual),
                        cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess)
      goto cleanup;
    for (size_t i = 0; i < sizeof(actual) / sizeof(actual[0]); ++i) {
      if (actual[i] != expected[i]) {
        fprintf(stderr,
                "%s cudnnSetTensor %s mismatch at storage %zu: "
                "0x%04x != 0x%04x\n",
                name, case_names[test], i, actual[i], expected[i]);
        goto cleanup;
      }
    }
  }
  printf("PASS cudnnSetTensor %s exact scalar bits, signed zero, NaN payload, stride gaps, and guards\n",
         name);
  passed = 1;

cleanup:
  if (device_y_storage)
    cudaFree(device_y_storage);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  return passed;
}

static int run_low_precision_scale_case(cudnnHandle_t handle,
                                        cudaStream_t stream,
                                        cudnnDataType_t type,
                                        const char *name) {
  cudnnTensorDescriptor_t y_desc = NULL;
  uint16_t host_y[kOutputStorage], expected[kOutputStorage];
  uint16_t actual[kOutputStorage];
  uint16_t *device_y = NULL;
  const float scale = -0.5f;
  const uint16_t guard = cudnn_test_encode16(type, -9127.5f);
  int passed = 0;

  if (!make_tensor(&y_desc, 4, kYDims, kYStrides, type))
    goto cleanup;
  for (size_t i = 0; i < kOutputStorage; ++i)
    host_y[i] = expected[i] = guard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t offset = offset4(kYStrides, n, c, h, w);
          const float value = 0.75f + (float)offset * 0.125f;
          host_y[offset] = cudnn_test_encode16(type, value);
          expected[offset] = cudnn_test_encode16(
              type, scale * cudnn_test_decode16(type, host_y[offset]));
        }

  if (cudaMalloc((void **)&device_y, sizeof(host_y)) != cudaSuccess)
    goto cleanup;
  if (cudaMemcpyAsync(device_y, host_y, sizeof(host_y),
                      cudaMemcpyHostToDevice, stream) != cudaSuccess ||
      cudnnScaleTensor(handle, y_desc, device_y, &scale) !=
          CUDNN_STATUS_SUCCESS ||
      cudaMemcpyAsync(actual, device_y, sizeof(actual),
                      cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    goto cleanup;
  for (size_t i = 0; i < kOutputStorage; ++i) {
    if (actual[i] != expected[i]) {
      fprintf(stderr, "%s cudnnScaleTensor mismatch at storage %zu\n", name,
              i);
      goto cleanup;
    }
  }
  printf("PASS cudnnScaleTensor %s low-precision numeric values and stride gaps\n",
         name);
  passed = 1;

cleanup:
  if (device_y)
    cudaFree(device_y);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  return passed;
}

static int check_storage(const float actual[kOutputStorage],
                         const float expected[kOutputStorage],
                         const char *operation) {
  for (size_t i = 0; i < kOutputStorage; ++i) {
    if (!compare_value(actual[i], expected[i])) {
      fprintf(stderr, "%s mismatch at storage offset %zu: %.9g != %.9g\n",
              operation, i, actual[i], expected[i]);
      return 0;
    }
  }
  printf("PASS %s\n", operation);
  return 1;
}

enum { kNdRankMax = 8, kNdCount = 256, kNdGuard = 16, kNdBytes = 8192 };

typedef struct {
  void *allocation;
  unsigned char *device;
  unsigned char *host;
  size_t span;
  size_t width;
} NdBuffer;

static size_t nd_offset(const int strides[kNdRankMax], int rank,
                        size_t logical) {
  size_t offset = 0;
  for (int axis = rank - 1; axis >= 0; --axis) {
    offset += logical % 2u * (size_t)strides[axis];
    logical /= 2u;
  }
  return offset;
}

static size_t nd_strides(int rank, int variant, int strides[kNdRankMax]) {
  size_t covered = 1;
  for (int axis = rank - 1; axis >= 0; --axis) {
    strides[axis] = (int)(covered +
        (axis == rank - 1 ? 0u : (size_t)((axis + variant) % 3 + 1)));
    covered += (size_t)strides[axis];
  }
  return covered;
}

static size_t nd_width(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT ? sizeof(uint32_t) : sizeof(uint16_t);
}

static void nd_store(unsigned char *data, size_t index, cudnnDataType_t type,
                     float value) {
  if (type == CUDNN_DATA_FLOAT)
    memcpy(data + index * sizeof(float), &value, sizeof(value));
  else {
    const uint16_t bits = cudnn_test_encode16(type, value);
    memcpy(data + index * sizeof(bits), &bits, sizeof(bits));
  }
}

static float nd_load(const unsigned char *data, size_t index,
                     cudnnDataType_t type) {
  if (type == CUDNN_DATA_FLOAT) {
    float value;
    memcpy(&value, data + index * sizeof(value), sizeof(value));
    return value;
  }
  uint16_t bits;
  memcpy(&bits, data + index * sizeof(bits), sizeof(bits));
  return cudnn_test_decode16(type, bits);
}

static int nd_buffer_create(NdBuffer *buffer, size_t span, size_t width,
                            const unsigned char *data) {
  memset(buffer, 0, sizeof(*buffer));
  buffer->span = span;
  buffer->width = width;
  const size_t bytes = span * width + 2u * kNdGuard;
  buffer->host = malloc(bytes);
  if (!buffer->host)
    return 0;
  memset(buffer->host, 0xc7, bytes);
  if (data)
    memcpy(buffer->host + kNdGuard, data, span * width);
  if (cudaMalloc(&buffer->allocation, bytes) != cudaSuccess)
    return 0;
  buffer->device = (unsigned char *)buffer->allocation + kNdGuard;
  return cudaMemcpy(buffer->allocation, buffer->host, bytes,
                    cudaMemcpyHostToDevice) == cudaSuccess;
}

static int nd_buffer_copy(NdBuffer *buffer, int upload) {
  const size_t bytes = buffer->span * buffer->width + 2u * kNdGuard;
  if (upload)
    return cudaMemcpy(buffer->allocation, buffer->host, bytes,
                      cudaMemcpyHostToDevice) == cudaSuccess;
  return cudaMemcpy(buffer->host, buffer->allocation, bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess;
}

static int nd_buffer_guards(const NdBuffer *buffer) {
  const size_t bytes = buffer->span * buffer->width + 2u * kNdGuard;
  for (size_t index = 0; index < kNdGuard; ++index)
    if (buffer->host[index] != 0xc7 ||
        buffer->host[bytes - kNdGuard + index] != 0xc7)
      return 0;
  return 1;
}

static void nd_buffer_destroy(NdBuffer *buffer) {
  if (buffer->allocation)
    (void)cudaFree(buffer->allocation);
  free(buffer->host);
  memset(buffer, 0, sizeof(*buffer));
}

static int nd_run_type(cudnnHandle_t handle, cudaStream_t stream, int rank,
                       cudnnDataType_t type, const char *name) {
  const int dimensions[kNdRankMax] = {2, 2, 2, 2, 2, 2, 2, 2};
  int source_strides[kNdRankMax] = {0}, destination_strides[kNdRankMax] = {0};
  const size_t source_span = nd_strides(rank, 0, source_strides);
  const size_t destination_span = nd_strides(rank, 2, destination_strides);
  const size_t logical_count = (size_t)1 << rank;
  const size_t width = nd_width(type);
  const size_t source_bytes = source_span * width;
  const size_t destination_bytes = destination_span * width;
  unsigned char source_data[kNdBytes], destination_data[kNdBytes];
  unsigned char expected[kNdBytes];
  cudnnTensorDescriptor_t source_desc = NULL, destination_desc = NULL, bad_desc = NULL;
  NdBuffer source = {0}, destination = {0}, short_buffer = {0};
  uint32_t fill_f32 = UINT32_C(0x80000000);
  uint16_t fill_f16 = UINT16_C(0x8000);
  const void *fill = type == CUDNN_DATA_FLOAT ? (const void *)&fill_f32
                                               : (const void *)&fill_f16;
  const float zero = 0.0f, scale = -0.5f, alpha = 0.75f, beta = -0.25f;
  int passed = 0;
  if (source_bytes > sizeof(source_data) ||
      destination_bytes > sizeof(destination_data))
    goto cleanup;
  memset(source_data, 0xa5, sizeof(source_data));
  memset(destination_data, 0xa5, sizeof(destination_data));
  memset(expected, 0xa5, sizeof(expected));
  for (size_t logical = 0; logical < logical_count; ++logical) {
    nd_store(source_data, nd_offset(source_strides, rank, logical), type,
             (float)((int)(logical * 7u % 29u) - 14) * 0.125f);
    nd_store(destination_data, nd_offset(destination_strides, rank, logical),
             type, NAN);
  }
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&source_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&destination_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(source_desc, type, rank, dimensions,
                                          source_strides));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(destination_desc, type, rank, dimensions,
                                          destination_strides));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  if (!nd_buffer_create(&source, source_span, width, source_data) ||
      !nd_buffer_create(&destination, destination_span, width, destination_data))
    goto cleanup;

  for (size_t logical = 0; logical < logical_count; ++logical) {
    const size_t index = nd_offset(destination_strides, rank, logical);
    memcpy(expected + index * width, fill, width);
  }
  CHECK_CUDNN(cudnnSetTensor(handle, destination_desc, destination.device, fill));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!nd_buffer_copy(&destination, 0) || !nd_buffer_guards(&destination) ||
      memcmp(destination.host + kNdGuard, expected, destination_bytes))
    goto cleanup;

  for (size_t logical = 0; logical < logical_count; ++logical) {
    const size_t index = nd_offset(destination_strides, rank, logical);
    nd_store(destination_data, index, type, (float)(logical + 1) * 0.25f);
    nd_store(expected, index, type, scale * nd_load(destination_data, index, type));
  }
  memcpy(destination.host + kNdGuard, destination_data, destination_bytes);
  if (!nd_buffer_copy(&destination, 1))
    goto cleanup;
  CHECK_CUDNN(cudnnScaleTensor(handle, destination_desc, destination.device, &scale));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!nd_buffer_copy(&destination, 0) || !nd_buffer_guards(&destination) ||
      memcmp(destination.host + kNdGuard, expected, destination_bytes))
    goto cleanup;

  for (size_t logical = 0; logical < logical_count; ++logical)
    nd_store(destination_data, nd_offset(destination_strides, rank, logical),
             type, NAN);
  memcpy(destination.host + kNdGuard, destination_data, destination_bytes);
  if (!nd_buffer_copy(&destination, 1))
    goto cleanup;
  CHECK_CUDNN(cudnnTransformTensor(handle, &alpha, source_desc, source.device,
                                   &zero, destination_desc, destination.device));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!nd_buffer_copy(&destination, 0) || !nd_buffer_copy(&source, 0) ||
      !nd_buffer_guards(&destination) || !nd_buffer_guards(&source) ||
      memcmp(source.host + kNdGuard, source_data, source_bytes))
    goto cleanup;
  memset(expected, 0xa5, sizeof(expected));
  for (size_t logical = 0; logical < logical_count; ++logical)
    nd_store(expected, nd_offset(destination_strides, rank, logical), type,
             alpha * nd_load(source_data, nd_offset(source_strides, rank, logical), type));
  if (memcmp(destination.host + kNdGuard, expected, destination_bytes))
    goto cleanup;

  if (cudnnTransformTensor(handle, &alpha, source_desc, source.device, &beta,
                           destination_desc, source.device) != CUDNN_STATUS_BAD_PARAM ||
      cudnnTransformTensor(handle, &alpha, source_desc, source.device, &beta,
                           source_desc, source.device) != CUDNN_STATUS_BAD_PARAM ||
      cudnnTransformTensor(handle, &alpha, source_desc, source.device, &beta,
                           source_desc, source.device + width) != CUDNN_STATUS_BAD_PARAM ||
      !nd_buffer_copy(&source, 0) ||
      memcmp(source.host + kNdGuard, source_data, source_bytes))
    goto cleanup;
  int overlap[kNdRankMax];
  memcpy(overlap, destination_strides, sizeof(overlap));
  overlap[0] = overlap[1];
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&bad_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(bad_desc, type, rank, dimensions, overlap));
  if (cudnnTransformTensor(handle, &alpha, source_desc, source.device, &beta,
                           bad_desc, destination.device) != CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, bad_desc, destination.device, &scale) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetTensor(handle, bad_desc, destination.device, fill) != CUDNN_STATUS_BAD_PARAM ||
      !nd_buffer_copy(&destination, 0) ||
      memcmp(destination.host + kNdGuard, expected, destination_bytes))
    goto cleanup;

  const size_t short_span = destination_span - kNdGuard / width - 1u;
  if (!nd_buffer_create(&short_buffer, short_span, width, expected))
    goto cleanup;
  if (cudnnTransformTensor(handle, &alpha, source_desc, source.device, &beta,
                           destination_desc, short_buffer.device) != CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, destination_desc, short_buffer.device, &scale) != CUDNN_STATUS_BAD_PARAM ||
      cudnnSetTensor(handle, destination_desc, short_buffer.device, fill) != CUDNN_STATUS_BAD_PARAM ||
      !nd_buffer_copy(&short_buffer, 0) || !nd_buffer_guards(&short_buffer) ||
      memcmp(short_buffer.host + kNdGuard, expected,
             short_span * width))
    goto cleanup;
  printf("PASS cuDNN %s rank-%d Set/Scale/Transform strides, beta-zero NaNs, overlap and bounds\n",
         name, rank);
  passed = 1;
cleanup:
  nd_buffer_destroy(&short_buffer);
  nd_buffer_destroy(&destination);
  nd_buffer_destroy(&source);
  if (bad_desc)
    (void)cudnnDestroyTensorDescriptor(bad_desc);
  if (destination_desc)
    (void)cudnnDestroyTensorDescriptor(destination_desc);
  if (source_desc)
    (void)cudnnDestroyTensorDescriptor(source_desc);
  return passed;
}

static int nd_graph_replay(cudnnHandle_t handle, cudaStream_t stream,
                           cudnnDataType_t type) {
  const int rank = 8;
  const int dimensions[kNdRankMax] = {2, 2, 2, 2, 2, 2, 2, 2};
  int x_strides[kNdRankMax] = {0}, y_strides[kNdRankMax] = {0};
  const size_t x_span = nd_strides(rank, 0, x_strides);
  const size_t y_span = nd_strides(rank, 1, y_strides);
  const size_t width = nd_width(type), xb = x_span * width, yb = y_span * width;
  unsigned char x_initial[kNdBytes], expected[kNdBytes];
  const float set_value = 0.5f, scale = 0.75f, alpha = 1.25f, beta = -0.5f;
  uint16_t set_f16 = cudnn_test_encode16(type, set_value);
  const void *fill = type == CUDNN_DATA_FLOAT ? (const void *)&set_value
                                               : (const void *)&set_f16;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL;
  NdBuffer x = {0}, y = {0};
  cudaGraph_t graph = NULL;
  cudaGraphExec_t graph_exec = NULL;
  int capturing = 0, passed = 0;
  memset(x_initial, 0xa5, sizeof(x_initial));
  memset(expected, 0xa5, sizeof(expected));
  if (xb > sizeof(x_initial) || yb > sizeof(expected))
    goto cleanup;
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  CHECK_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, rank, dimensions,
                                          x_strides));
  CHECK_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, rank, dimensions,
                                          y_strides));
  for (size_t logical = 0; logical < kNdCount; ++logical)
    nd_store(x_initial, nd_offset(x_strides, rank, logical), type, 0.0f);
  if (!nd_buffer_create(&x, x_span, width, x_initial) ||
      !nd_buffer_create(&y, y_span, width, expected))
    goto cleanup;

  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDA(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  capturing = 1;
  CHECK_CUDNN(cudnnSetTensor(handle, y_desc, y.device, fill));
  CHECK_CUDNN(cudnnScaleTensor(handle, y_desc, y.device, &scale));
  CHECK_CUDNN(cudnnTransformTensor(handle, &alpha, x_desc, x.device, &beta,
                                   y_desc, y.device));
  CHECK_CUDA(cudaStreamEndCapture(stream, &graph));
  capturing = 0;
  size_t node_count = 0;
  CHECK_CUDA(cudaGraphGetNodes(graph, NULL, &node_count));
  if (node_count != 3)
    goto cleanup;
  CHECK_CUDA(cudaGraphInstantiate(&graph_exec, graph, 0));
  CHECK_CUDA(cudaGraphDestroy(graph));
  graph = NULL;
  CHECK_CUDNN(cudnnDestroyTensorDescriptor(x_desc));
  x_desc = NULL;
  CHECK_CUDNN(cudnnDestroyTensorDescriptor(y_desc));
  y_desc = NULL;

  const float rounded_fill = nd_load(
      (const unsigned char *)(type == CUDNN_DATA_FLOAT
          ? (const void *)&set_value : (const void *)&set_f16), 0, type);
  const float rounded_scale =
      type == CUDNN_DATA_FLOAT
          ? scale * rounded_fill
          : cudnn_test_decode16(type, cudnn_test_encode16(type, scale * rounded_fill));
  for (int replay = 0; replay < 2; ++replay) {
    unsigned char x_expected[kNdBytes];
    memset(expected, 0xa5, yb);
    for (size_t logical = 0; logical < kNdCount; ++logical) {
      const float input = (float)((int)(logical * 13u + (size_t)replay * 7u) - 31) * 0.0625f;
      const size_t xi = nd_offset(x_strides, rank, logical);
      const size_t yi = nd_offset(y_strides, rank, logical);
      nd_store(x.host + kNdGuard, xi, type, input);
      nd_store(expected, yi, type,
               fmaf(beta, rounded_scale, alpha * nd_load(x.host + kNdGuard, xi, type)));
    }
    memcpy(x_expected, x.host + kNdGuard, xb);
    if (!nd_buffer_copy(&x, 1))
      goto cleanup;
    CHECK_CUDA(cudaGraphLaunch(graph_exec, stream));
    CHECK_CUDA(cudaStreamSynchronize(stream));
    if (!nd_buffer_copy(&x, 0) || !nd_buffer_copy(&y, 0) ||
        !nd_buffer_guards(&x) || !nd_buffer_guards(&y) ||
        memcmp(x.host + kNdGuard, x_expected, xb) != 0 ||
        memcmp(y.host + kNdGuard, expected, yb) != 0) {
      fprintf(stderr, "rank-8 %s graph replay %d mismatch\n",
              type == CUDNN_DATA_FLOAT ? "FP32" :
              type == CUDNN_DATA_HALF ? "FP16" : "BF16", replay);
      goto cleanup;
    }
  }
  printf("PASS cuDNN rank-8 %s Set/Scale/Transform graph with two input updates and descriptor destruction\n",
         type == CUDNN_DATA_FLOAT ? "FP32" :
         type == CUDNN_DATA_HALF ? "FP16" : "BF16");
  passed = 1;
cleanup:
  if (capturing)
    (void)cudaStreamEndCapture(stream, &graph);
  if (graph_exec)
    (void)cudaGraphExecDestroy(graph_exec);
  if (graph)
    (void)cudaGraphDestroy(graph);
  nd_buffer_destroy(&y);
  nd_buffer_destroy(&x);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  return passed;
}

int main(void) {
  cudnnHandle_t handle = NULL;
  cudnnTensorDescriptor_t a_desc = NULL, y_desc = NULL, unsupported_desc = NULL;
  cudaStream_t stream = NULL;
  float *device_a = NULL, *device_y = NULL;
  const float host_a[6] = {1.0f, 2.0f, INFINITY, 4.0f, 5.0f, 6.0f};
  float host_y[kOutputStorage], expected[kOutputStorage];
  float actual[kOutputStorage];
  int passed = 0;
  int runtime_version = 0;
  const float add_alpha = 2.0f, add_beta_zero = 0.0f;
  const float add_beta = -0.25f, add_alpha_scaled = 0.5f;
  const float scale_alpha = -2.0f, set_value = 3.25f;

  if (cudaRuntimeGetVersion(&runtime_version) != cudaSuccess ||
      runtime_version <= 0 || cudnnGetCudartVersion() != (size_t)runtime_version) {
    fprintf(stderr, "cudnnGetCudartVersion does not match CUDA Runtime ABI\n");
    goto cleanup;
  }
  printf("PASS cudnnGetCudartVersion=%d\n", runtime_version);
  CHECK_CUDNN(cudnnCreate(&handle));
  if (!make_tensor(&a_desc, 4, kADims, kAStrides, CUDNN_DATA_FLOAT) ||
      !make_tensor(&y_desc, 4, kYDims, kYStrides, CUDNN_DATA_FLOAT) ||
      !make_tensor(&unsupported_desc, 4, kYDims, kYStrides, CUDNN_DATA_HALF))
    goto cleanup;

  if (cudnnAddTensor(handle, NULL, a_desc, NULL, &add_beta_zero, y_desc, NULL) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, y_desc, NULL, &scale_alpha) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnSetTensor(handle, y_desc, NULL, &set_value) != CUDNN_STATUS_BAD_PARAM ||
      cudnnScaleTensor(handle, unsupported_desc, &host_y[0], &scale_alpha) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnAddTensor(handle, &add_alpha, unsupported_desc, &host_a[0],
                     &add_beta_zero, y_desc, &host_y[0]) !=
          CUDNN_STATUS_BAD_PARAM)
    goto cleanup;

  CHECK_CUDA(cudaStreamCreate(&stream));
  CHECK_CUDNN(cudnnSetStream(handle, stream));
  CHECK_CUDA(cudaMalloc((void **)&device_a, sizeof(host_a)));
  CHECK_CUDA(cudaMalloc((void **)&device_y, sizeof(host_y)));
  CHECK_CUDA(cudaMemcpyAsync(device_a, host_a, sizeof(host_a),
                             cudaMemcpyHostToDevice, stream));

  for (size_t i = 0; i < kOutputStorage; ++i)
    host_y[i] = expected[i] = NAN;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t yi = offset4(kYStrides, n, c, h, w);
          expected[yi] = add_alpha * host_a[ai];
        }
  CHECK_CUDA(cudaMemcpyAsync(device_y, host_y, sizeof(host_y),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &add_alpha, a_desc, device_a,
                             &add_beta_zero, y_desc, device_y));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnAddTensor beta=0 ignores old C"))
    goto cleanup;

  for (size_t i = 0; i < kOutputStorage; ++i)
    host_y[i] = expected[i] = kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t ai = offset4(kAStrides, 0, c, 0, w);
          const size_t yi = offset4(kYStrides, n, c, h, w);
          const float old = 0.5f + (float)yi * 0.125f;
          host_y[yi] = old;
          expected[yi] = add_alpha_scaled * host_a[ai] + add_beta * old;
        }
  CHECK_CUDA(cudaMemcpyAsync(device_y, host_y, sizeof(host_y),
                             cudaMemcpyHostToDevice, stream));
  CHECK_CUDNN(cudnnAddTensor(handle, &add_alpha_scaled, a_desc, device_a,
                             &add_beta, y_desc, device_y));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnAddTensor broadcast with beta"))
    goto cleanup;

  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w) {
          const size_t yi = offset4(kYStrides, n, c, h, w);
          expected[yi] *= scale_alpha;
        }
  CHECK_CUDNN(cudnnScaleTensor(handle, y_desc, device_y, &scale_alpha));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnScaleTensor in place"))
    goto cleanup;

  for (size_t i = 0; i < kOutputStorage; ++i)
    expected[i] = kGuard;
  for (int n = 0; n < kN; ++n)
    for (int c = 0; c < kC; ++c)
      for (int h = 0; h < kH; ++h)
        for (int w = 0; w < kW; ++w)
          expected[offset4(kYStrides, n, c, h, w)] = set_value;
  CHECK_CUDNN(cudnnSetTensor(handle, y_desc, device_y, &set_value));
  CHECK_CUDA(cudaMemcpyAsync(actual, device_y, sizeof(actual),
                             cudaMemcpyDeviceToHost, stream));
  CHECK_CUDA(cudaStreamSynchronize(stream));
  if (!check_storage(actual, expected, "cudnnSetTensor pitched FP32"))
    goto cleanup;

  if (!run_low_precision_add_case(handle, stream, CUDNN_DATA_HALF, "FP16") ||
      !run_low_precision_add_case(handle, stream, CUDNN_DATA_BFLOAT16, "BF16") ||
      !run_low_precision_set_case(handle, stream, CUDNN_DATA_HALF, "FP16") ||
      !run_low_precision_set_case(handle, stream, CUDNN_DATA_BFLOAT16, "BF16") ||
      !run_low_precision_scale_case(handle, stream, CUDNN_DATA_HALF, "FP16") ||
      !run_low_precision_scale_case(handle, stream, CUDNN_DATA_BFLOAT16, "BF16"))
    goto cleanup;
  for (int rank = 6; rank <= 8; ++rank)
    if (!nd_run_type(handle, stream, rank, CUDNN_DATA_FLOAT, "FP32") ||
        !nd_run_type(handle, stream, rank, CUDNN_DATA_HALF, "FP16") ||
        !nd_run_type(handle, stream, rank, CUDNN_DATA_BFLOAT16, "BF16"))
      goto cleanup;
  if (!nd_graph_replay(handle, stream, CUDNN_DATA_FLOAT) ||
      !nd_graph_replay(handle, stream, CUDNN_DATA_HALF) ||
      !nd_graph_replay(handle, stream, CUDNN_DATA_BFLOAT16))
    goto cleanup;

  passed = 1;
cleanup:
  if (device_y)
    cudaFree(device_y);
  if (device_a)
    cudaFree(device_a);
  if (stream)
    cudaStreamDestroy(stream);
  if (unsupported_desc)
    cudnnDestroyTensorDescriptor(unsupported_desc);
  if (y_desc)
    cudnnDestroyTensorDescriptor(y_desc);
  if (a_desc)
    cudnnDestroyTensorDescriptor(a_desc);
  if (handle && cudnnDestroy(handle) != CUDNN_STATUS_SUCCESS)
    passed = 0;
  return passed ? 0 : 1;
}
