#include <cuda_runtime_api.h>
#include <cudnn.h>

#include "cudnn_test_float16.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
  kN = 1,
  kC = 2,
  kD = 2,
  kH = 2,
  kW = 2,
  kElements = kN * kC * kD * kH * kW,
  kGuardBytes = 16
};

typedef struct {
  unsigned char *base;
  unsigned char *data;
  size_t bytes;
} GuardedBuffer;

static size_t element_bytes(cudnnDataType_t type) {
  return type == CUDNN_DATA_FLOAT ? sizeof(float) : sizeof(uint16_t);
}

static void store_value(void *buffer, cudnnDataType_t type, size_t index,
                        float value) {
  if (type == CUDNN_DATA_FLOAT)
    ((float *)buffer)[index] = value;
  else
    ((uint16_t *)buffer)[index] = cudnn_test_encode16(type, value);
}

static float load_value(const void *buffer, cudnnDataType_t type,
                        size_t index) {
  if (type == CUDNN_DATA_FLOAT)
    return ((const float *)buffer)[index];
  return cudnn_test_decode16(type, ((const uint16_t *)buffer)[index]);
}

static int allocate_guarded(GuardedBuffer *buffer, size_t bytes) {
  buffer->base = NULL;
  buffer->data = NULL;
  buffer->bytes = bytes;
  if (cudaMalloc((void **)&buffer->base, bytes + 2u * kGuardBytes) !=
      cudaSuccess)
    return 0;
  buffer->data = buffer->base + kGuardBytes;
  return cudaMemset(buffer->base, 0xa5, bytes + 2u * kGuardBytes) ==
         cudaSuccess;
}

static void release_guarded(GuardedBuffer *buffer) {
  if (buffer->base)
    (void)cudaFree(buffer->base);
  memset(buffer, 0, sizeof(*buffer));
}

static int guards_are_intact(const GuardedBuffer *buffer) {
  unsigned char *host = malloc(buffer->bytes + 2u * kGuardBytes);
  if (!host)
    return 0;
  int valid = cudaMemcpy(host, buffer->base,
                         buffer->bytes + 2u * kGuardBytes,
                         cudaMemcpyDeviceToHost) == cudaSuccess;
  for (size_t i = 0; valid && i < kGuardBytes; ++i)
    valid = host[i] == 0xa5 &&
            host[kGuardBytes + buffer->bytes + i] == 0xa5;
  free(host);
  return valid;
}

static float activation_reference(cudnnActivationMode_t mode, float x,
                                  float parameter) {
  switch (mode) {
  case CUDNN_ACTIVATION_SIGMOID:
    return 1.0f / (1.0f + expf(-x));
  case CUDNN_ACTIVATION_TANH:
    return tanhf(x);
  case CUDNN_ACTIVATION_RELU:
    return x > 0.0f ? x : 0.0f;
  case CUDNN_ACTIVATION_CLIPPED_RELU:
    return x > 0.0f ? fminf(x, parameter) : 0.0f;
  case CUDNN_ACTIVATION_ELU:
    return x >= 0.0f ? x : parameter * expm1f(x);
  case CUDNN_ACTIVATION_SWISH:
    return x / (1.0f + expf(-parameter * x));
  default:
    return NAN;
  }
}

static float activation_backward_reference(cudnnActivationMode_t mode,
                                            float x, float y, float dy,
                                            float parameter) {
  switch (mode) {
  case CUDNN_ACTIVATION_SIGMOID:
    return y * (1.0f - y) * dy;
  case CUDNN_ACTIVATION_TANH:
    return (1.0f - y * y) * dy;
  case CUDNN_ACTIVATION_RELU:
    return x > 0.0f ? dy : 0.0f;
  case CUDNN_ACTIVATION_CLIPPED_RELU:
    return x > 0.0f && x < parameter ? dy : 0.0f;
  case CUDNN_ACTIVATION_ELU:
    return x >= 0.0f ? dy : parameter * expf(x) * dy;
  case CUDNN_ACTIVATION_SWISH: {
    const float z = parameter * x;
    const float sigmoid = 1.0f / (1.0f + expf(-z));
    return (sigmoid + z * sigmoid * (1.0f - sigmoid)) * dy;
  }
  default:
    return NAN;
  }
}

static int run_case(cudnnDataType_t type, const char *name,
                    cudnnActivationMode_t mode, float parameter,
                    const char *mode_name) {
  int result = 1;
  cudnnHandle_t handle = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudnnTensorDescriptor_t x_desc = NULL, y_desc = NULL, dy_desc = NULL,
                         dx_desc = NULL;
  GuardedBuffer x = {0}, y = {0}, dy = {0}, dx = {0};
  const int dimensions[5] = {kN, kC, kD, kH, kW};
  const int strides[5] = {kC * kD * kH * kW, kD * kH * kW,
                          kH * kW, kW, 1};
  const float alpha = 1.0f, beta = 0.0f;
  const size_t bytes = (size_t)kElements * element_bytes(type);
  unsigned char host_x[sizeof(float) * kElements] = {0};
  unsigned char host_dy[sizeof(float) * kElements] = {0};
  float expected_y[kElements] = {0};
  float expected_dx[kElements] = {0};
  const float tolerance = type == CUDNN_DATA_FLOAT
                              ? 2.0e-4f
                              : type == CUDNN_DATA_HALF ? 0.01f : 0.05f;

  for (size_t i = 0; i < kElements; ++i) {
    const float value = (float)((int)(i % 7u) - 3) * 0.375f;
    const float upstream = (float)((int)(i % 5u) - 2) * 0.25f;
    store_value(host_x, type, i, value);
    store_value(host_dy, type, i, upstream);
    expected_y[i] = activation_reference(mode, value, parameter);
    expected_dx[i] = activation_backward_reference(
        mode, value, expected_y[i], upstream, parameter);
  }

#define REQUIRE_CUDA(call)                                                     \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed with CUDA status %d\n", #call,             \
              (int)error_);                                                    \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)
#define REQUIRE_CUDNN(call)                                                    \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed with cuDNN status %d\n", #call,            \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

  REQUIRE_CUDNN(cudnnCreate(&handle));
  REQUIRE_CUDNN(cudnnCreateActivationDescriptor(&activation));
  REQUIRE_CUDNN(cudnnSetActivationDescriptor(
      activation, mode, CUDNN_NOT_PROPAGATE_NAN, parameter));
  if (mode == CUDNN_ACTIVATION_SWISH)
    REQUIRE_CUDNN(cudnnSetActivationDescriptorSwishBeta(
        activation, parameter));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&x_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&y_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dy_desc));
  REQUIRE_CUDNN(cudnnCreateTensorDescriptor(&dx_desc));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(x_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(y_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dy_desc, type, 5, dimensions,
                                           strides));
  REQUIRE_CUDNN(cudnnSetTensorNdDescriptor(dx_desc, type, 5, dimensions,
                                           strides));
  if (!allocate_guarded(&x, bytes) || !allocate_guarded(&y, bytes) ||
      !allocate_guarded(&dy, bytes) || !allocate_guarded(&dx, bytes)) {
    fprintf(stderr, "rank-5 activation guard allocation failed\n");
    goto cleanup;
  }
  REQUIRE_CUDA(cudaMemcpy(x.data, host_x, bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDA(cudaMemcpy(dy.data, host_dy, bytes, cudaMemcpyHostToDevice));
  REQUIRE_CUDNN(cudnnActivationForward(handle, activation, &alpha, x_desc,
                                       x.data, &beta, y_desc, y.data));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  unsigned char *host_output = malloc(bytes);
  if (!host_output || cudaMemcpy(host_output, y.data, bytes,
                                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host_output);
    goto cleanup;
  }
  for (size_t i = 0; i < kElements; ++i) {
    if (fabsf(load_value(host_output, type, i) - expected_y[i]) > tolerance) {
      fprintf(stderr, "%s %s rank-5 activation forward differs at %zu\n",
              name, mode_name, i);
      free(host_output);
      goto cleanup;
    }
  }
  free(host_output);
  if (!guards_are_intact(&x) || !guards_are_intact(&y))
    goto cleanup;

  REQUIRE_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, y_desc, y.data, dy_desc, dy.data, x_desc,
      x.data, &beta, dx_desc, dx.data));
  REQUIRE_CUDA(cudaDeviceSynchronize());
  host_output = malloc(bytes);
  if (!host_output || cudaMemcpy(host_output, dx.data, bytes,
                                 cudaMemcpyDeviceToHost) != cudaSuccess) {
    free(host_output);
    goto cleanup;
  }
  for (size_t i = 0; i < kElements; ++i) {
    if (fabsf(load_value(host_output, type, i) - expected_dx[i]) > tolerance) {
      fprintf(stderr, "%s %s rank-5 activation backward differs at %zu\n",
              name, mode_name, i);
      free(host_output);
      goto cleanup;
    }
  }
  free(host_output);
  if (!guards_are_intact(&dy) || !guards_are_intact(&dx))
    goto cleanup;
  printf("PASS cuDNN %s rank-5 %s Activation forward/backward\n", name,
         mode_name);
  result = 0;

cleanup:
  if (handle)
    (void)cudnnDestroy(handle);
  if (activation)
    (void)cudnnDestroyActivationDescriptor(activation);
  if (x_desc)
    (void)cudnnDestroyTensorDescriptor(x_desc);
  if (y_desc)
    (void)cudnnDestroyTensorDescriptor(y_desc);
  if (dy_desc)
    (void)cudnnDestroyTensorDescriptor(dy_desc);
  if (dx_desc)
    (void)cudnnDestroyTensorDescriptor(dx_desc);
  release_guarded(&x);
  release_guarded(&y);
  release_guarded(&dy);
  release_guarded(&dx);
  return result;
}

enum { kNdCapacity = 8 };

typedef struct {
  int rank;
  int dimensions[kNdCapacity];
  int strides[kNdCapacity];
  size_t logical_count;
  size_t storage_count;
  cudnnDataType_t type;
} NdActivationLayout;

static size_t nd_storage_index(const NdActivationLayout *layout,
                               size_t logical_index) {
  size_t storage_index = 0;
  for (int axis = layout->rank - 1; axis >= 0; --axis) {
    const size_t extent = (size_t)layout->dimensions[axis];
    const size_t coordinate = logical_index % extent;
    logical_index /= extent;
    storage_index += coordinate * (size_t)layout->strides[axis];
  }
  return storage_index;
}

static int nd_activation_layout_init(NdActivationLayout *layout, int rank,
                                     cudnnDataType_t type,
                                     int channels_last, int padded) {
  static const int dimensions[kNdCapacity] = {2, 3, 2, 2, 3, 2, 2, 2};
  memset(layout, 0, sizeof(*layout));
  if (rank < 6 || rank > kNdCapacity)
    return 0;
  layout->rank = rank;
  layout->type = type;
  layout->logical_count = 1;
  for (int axis = 0; axis < rank; ++axis) {
    layout->dimensions[axis] = dimensions[axis];
    layout->logical_count *= (size_t)dimensions[axis];
  }

  size_t spatial_count = 1;
  for (int axis = 2; axis < rank; ++axis)
    spatial_count *= (size_t)dimensions[axis];
  const size_t spatial_cell_stride = channels_last
      ? (size_t)(dimensions[1] + padded) : 1u;
  size_t spatial_stride = spatial_cell_stride;
  for (int axis = rank - 1; axis >= 2; --axis) {
    layout->strides[axis] = (int)spatial_stride;
    spatial_stride *= (size_t)dimensions[axis];
  }

  if (channels_last) {
    layout->strides[1] = 1;
    layout->strides[0] = (int)(spatial_count * spatial_cell_stride) + padded;
  } else {
    layout->strides[1] = (int)(spatial_count * spatial_cell_stride +
                               (size_t)padded);
    layout->strides[0] = dimensions[1] * layout->strides[1] + padded;
  }
  size_t last = 0;
  for (int axis = 0; axis < rank; ++axis)
    last += (size_t)(dimensions[axis] - 1) *
            (size_t)layout->strides[axis];
  layout->storage_count = last + 1;
  return layout->storage_count <= 2u * layout->logical_count;
}

static int nd_make_tensor(cudnnTensorDescriptor_t *descriptor,
                          const NdActivationLayout *layout) {
  cudnnStatus_t status = cudnnCreateTensorDescriptor(descriptor);
  if (status != CUDNN_STATUS_SUCCESS)
    return 0;
  status = cudnnSetTensorNdDescriptor(*descriptor, layout->type, layout->rank,
                                      layout->dimensions, layout->strides);
  if (status != CUDNN_STATUS_SUCCESS) {
    fprintf(stderr, "rank-%d activation descriptor failed with cuDNN status %d\n",
            layout->rank, (int)status);
    (void)cudnnDestroyTensorDescriptor(*descriptor);
    *descriptor = NULL;
    return 0;
  }
  return 1;
}

static void nd_make_host_data(const NdActivationLayout *layout,
                              unsigned char *storage,
                              const float *logical_values) {
  for (size_t index = 0; index < layout->storage_count; ++index)
    store_value(storage, layout->type, index, 47.125f);
  for (size_t index = 0; index < layout->logical_count; ++index)
    store_value(storage, layout->type, nd_storage_index(layout, index),
                logical_values[index]);
}

static float nd_round_to_storage(cudnnDataType_t type, float value) {
  if (type == CUDNN_DATA_FLOAT)
    return value;
  return cudnn_test_decode16(type, cudnn_test_encode16(type, value));
}

static int nd_padding_is_unchanged(const NdActivationLayout *layout,
                                   const unsigned char *actual,
                                   const unsigned char *initial) {
  const size_t width = element_bytes(layout->type);
  for (size_t index = 0; index < layout->storage_count; ++index) {
    int logical = 0;
    for (size_t item = 0; item < layout->logical_count; ++item)
      logical |= nd_storage_index(layout, item) == index;
    if (!logical &&
        memcmp(actual + index * width, initial + index * width, width) != 0)
      return 0;
  }
  return 1;
}

static int nd_read_buffer(const GuardedBuffer *buffer,
                          unsigned char *host_storage) {
  return cudaMemcpy(host_storage, buffer->data, buffer->bytes,
                    cudaMemcpyDeviceToHost) == cudaSuccess &&
         guards_are_intact(buffer);
}

static int nd_values_match(const NdActivationLayout *layout,
                           const unsigned char *actual,
                           const float *expected, const char *name) {
  const float tolerance = layout->type == CUDNN_DATA_FLOAT
                              ? 3.0e-4f
                              : layout->type == CUDNN_DATA_HALF ? 0.012f : 0.055f;
  for (size_t index = 0; index < layout->logical_count; ++index) {
    const float value = load_value(actual, layout->type,
                                   nd_storage_index(layout, index));
    if (!isfinite(value) || !isfinite(expected[index]) ||
        fabsf(value - expected[index]) > tolerance) {
      fprintf(stderr,
              "%s rank-%d logical=%zu expected %.8g got %.8g limit %.5g\n",
              name, layout->rank, index, expected[index], value, tolerance);
      return 0;
    }
  }
  return 1;
}

static int run_nd_case(cudnnDataType_t type, int rank, const char *type_name,
                       const char *activation_name,
                       cudnnActivationMode_t mode, float parameter) {
  cudnnHandle_t handle = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudnnTensorDescriptor_t descriptors[4] = {0};
  NdActivationLayout layouts[4];
  GuardedBuffer buffers[4] = {0};
  unsigned char *host[4] = {0};
  unsigned char *original_y = NULL, *original_dx = NULL;
  float *x_values = NULL, *dy_values = NULL;
  float *expected_y = NULL, *expected_dx = NULL;
  const float alpha = 0.75f, beta = 0.125f;
  const size_t width = element_bytes(type);
  const int channels_last[4] = {0, 1, 0, 1};
  const int padded[4] = {1, 1, 0, 1};
  int result = 1;

#define ND_TRY_CUDA(call)                                                       \
  do {                                                                          \
    cudaError_t error_ = (call);                                                \
    if (error_ != cudaSuccess) {                                                \
      fprintf(stderr, "%s failed with CUDA status %d\n", #call, (int)error_); \
      goto cleanup;                                                             \
    }                                                                           \
  } while (0)
#define ND_TRY_CUDNN(call)                                                    \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed with cuDNN status %d\n", #call,             \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

  for (size_t i = 0; i < 4; ++i) {
    if (!nd_activation_layout_init(&layouts[i], rank, type, channels_last[i],
                                   padded[i])) {
      fprintf(stderr, "Invalid rank-%d test layout %zu\n", rank, i);
      goto cleanup;
    }
  }
  const size_t logical_count = layouts[0].logical_count;
  x_values = calloc(logical_count, sizeof(*x_values));
  dy_values = calloc(logical_count, sizeof(*dy_values));
  expected_y = calloc(logical_count, sizeof(*expected_y));
  expected_dx = calloc(logical_count, sizeof(*expected_dx));
  if (!x_values || !dy_values || !expected_y || !expected_dx)
    goto cleanup;
  for (size_t item = 0; item < logical_count; ++item) {
    x_values[item] = (float)((int)(item * 7u % 31u) - 15) * 0.25f;
    dy_values[item] = (float)((int)(item * 11u % 19u) - 9) * 0.125f;
  }

  ND_TRY_CUDNN(cudnnCreate(&handle));
  ND_TRY_CUDNN(cudnnCreateActivationDescriptor(&activation));
  ND_TRY_CUDNN(cudnnSetActivationDescriptor(
      activation, mode, CUDNN_NOT_PROPAGATE_NAN, parameter));
  if (mode == CUDNN_ACTIVATION_SWISH)
    ND_TRY_CUDNN(cudnnSetActivationDescriptorSwishBeta(activation, parameter));
  for (size_t index = 0; index < 4; ++index) {
    if (!nd_make_tensor(&descriptors[index], &layouts[index]))
      goto cleanup;
    const size_t buffer_size = layouts[index].storage_count * width;
    host[index] = malloc(buffer_size);
    if (!host[index] || !allocate_guarded(&buffers[index], buffer_size))
      goto cleanup;
  }
  nd_make_host_data(&layouts[0], host[0], x_values);
  nd_make_host_data(&layouts[1], host[1], dy_values);
  nd_make_host_data(&layouts[2], host[2], dy_values);
  nd_make_host_data(&layouts[3], host[3], dy_values);
  original_y = malloc(layouts[1].storage_count * width);
  original_dx = malloc(layouts[3].storage_count * width);
  if (!original_y || !original_dx)
    goto cleanup;
  memcpy(original_y, host[1], layouts[1].storage_count * width);
  memcpy(original_dx, host[3], layouts[3].storage_count * width);

  for (size_t item = 0; item < logical_count; ++item) {
    const float input = nd_round_to_storage(type, x_values[item]);
    const float prior = nd_round_to_storage(type, dy_values[item]);
    const float output = activation_reference(mode, input, parameter);
    expected_y[item] = nd_round_to_storage(type, alpha * output + beta * prior);
    expected_dx[item] = nd_round_to_storage(type,
        alpha * activation_backward_reference(mode, input, expected_y[item],
                                              prior, parameter) +
        beta * prior);
  }
  for (size_t index = 0; index < 4; ++index)
    ND_TRY_CUDA(cudaMemcpy(buffers[index].data, host[index],
                           buffers[index].bytes, cudaMemcpyHostToDevice));

  ND_TRY_CUDNN(cudnnActivationForward(handle, activation, &alpha,
      descriptors[0], buffers[0].data, &beta, descriptors[1], buffers[1].data));
  ND_TRY_CUDA(cudaDeviceSynchronize());
  if (!nd_read_buffer(&buffers[0], host[0]) ||
      !nd_read_buffer(&buffers[1], host[1]) ||
      !nd_values_match(&layouts[1], host[1], expected_y, "ND forward") ||
      !nd_padding_is_unchanged(&layouts[1], host[1], original_y))
    goto cleanup;

  ND_TRY_CUDNN(cudnnActivationBackward(handle, activation, &alpha,
      descriptors[1], buffers[1].data, descriptors[2], buffers[2].data,
      descriptors[0], buffers[0].data, &beta, descriptors[3], buffers[3].data));
  ND_TRY_CUDA(cudaDeviceSynchronize());
  if (!nd_read_buffer(&buffers[2], host[2]) ||
      !nd_read_buffer(&buffers[3], host[3]) ||
      !nd_values_match(&layouts[3], host[3], expected_dx, "ND backward") ||
      !nd_padding_is_unchanged(&layouts[3], host[3], original_dx))
    goto cleanup;

  nd_make_host_data(&layouts[0], host[0], x_values);
  ND_TRY_CUDA(cudaMemcpy(buffers[0].data, host[0], buffers[0].bytes,
                         cudaMemcpyHostToDevice));
  const float one = 1.0f, zero = 0.0f;
  ND_TRY_CUDNN(cudnnActivationForward(handle, activation, &one, descriptors[0],
      buffers[0].data, &zero, descriptors[0], buffers[0].data));
  ND_TRY_CUDA(cudaDeviceSynchronize());
  if (!nd_read_buffer(&buffers[0], host[0]))
    goto cleanup;
  for (size_t item = 0; item < logical_count; ++item) {
    const float input = nd_round_to_storage(type, x_values[item]);
    expected_y[item] = nd_round_to_storage(
        type, activation_reference(mode, input, parameter));
  }
  if (!nd_values_match(&layouts[0], host[0], expected_y, "ND exact in-place forward"))
    goto cleanup;

  /* Keep the device-computed y in the first buffer. Restore x in the
   * second buffer for the dy == dx case. */
  nd_make_host_data(&layouts[1], host[1], x_values);
  ND_TRY_CUDA(cudaMemcpy(buffers[1].data, host[1], buffers[1].bytes,
                         cudaMemcpyHostToDevice));
  for (size_t item = 0; item < logical_count; ++item)
    expected_dx[item] = nd_round_to_storage(type,
        activation_backward_reference(mode,
            nd_round_to_storage(type, x_values[item]),
            expected_y[item], nd_round_to_storage(type, dy_values[item]), parameter));
  nd_make_host_data(&layouts[2], host[2], dy_values);
  ND_TRY_CUDA(cudaMemcpy(buffers[2].data, host[2], buffers[2].bytes,
                         cudaMemcpyHostToDevice));
  ND_TRY_CUDNN(cudnnActivationBackward(handle, activation, &one,
      descriptors[0], buffers[0].data, descriptors[2], buffers[2].data,
      descriptors[1], buffers[1].data, &zero, descriptors[2], buffers[2].data));
  ND_TRY_CUDA(cudaDeviceSynchronize());
  if (!nd_read_buffer(&buffers[2], host[2]) ||
      !nd_values_match(&layouts[2], host[2], expected_dx, "ND exact in-place gradient"))
    goto cleanup;

  printf("PASS cuDNN %s %s activation rank-%d channel-first/last strides, "
         "forward/backward and exact in-place aliases\n", type_name,
         activation_name, rank);
  result = 0;
cleanup:
  free(original_dx);
  free(original_y);
  for (size_t index = 0; index < 4; ++index) {
    release_guarded(&buffers[index]);
    free(host[index]);
    if (descriptors[index])
      (void)cudnnDestroyTensorDescriptor(descriptors[index]);
  }
  free(expected_dx);
  free(expected_y);
  free(dy_values);
  free(x_values);
  if (activation)
    (void)cudnnDestroyActivationDescriptor(activation);
  if (handle)
    (void)cudnnDestroy(handle);
  return result;
#undef ND_TRY_CUDA
#undef ND_TRY_CUDNN
}

static size_t nd_storage_span(const int dimensions[], const int strides[],
                              int rank) {
  size_t last = 0;
  for (int axis = 0; axis < rank; ++axis)
    last += (size_t)(dimensions[axis] - 1) * (size_t)strides[axis];
  return last + 1;
}

static int check_nd_activation_rejections(cudnnHandle_t handle,
                                          cudaStream_t stream) {
  const int rank = 6;
  const int dimensions[kNdCapacity] = {2, 3, 2, 2, 3, 2, 1, 1};
  const int packed[kNdCapacity] = {288, 96, 48, 24, 8, 4, 4, 4};
  const int nonpacked[kNdCapacity] = {432, 144, 72, 36, 12, 4, 4, 4};
  const int mismatch[kNdCapacity] = {2, 3, 2, 2, 2, 2, 1, 1};
  const size_t padded_span = nd_storage_span(dimensions, nonpacked, rank);
  const float alpha = 1.0f, beta = 0.0f, sentinel = 47.125f;
  float logical[144], before[1024], input_storage[1024];
  float gradient_storage[1024];
  unsigned char output[sizeof(float) * 1024];
  cudnnTensorDescriptor_t tight_desc = NULL, padded_desc = NULL;
  cudnnTensorDescriptor_t mismatch_desc = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  GuardedBuffer x = {0}, y = {0}, dy = {0}, dx = {0}, short_x = {0};
  NdActivationLayout input_layout = {0};
  int passed = 0;
  input_layout.rank = rank;
  memcpy(input_layout.dimensions, dimensions, sizeof(dimensions));
  memcpy(input_layout.strides, packed, sizeof(packed));
  for (size_t index = 0; index < 144; ++index) {
    logical[index] = (float)((int)(index % 23u) - 11) * 0.25f;
  }
  for (size_t index = 0; index < 1024; ++index) {
    before[index] = input_storage[index] = gradient_storage[index] =
        sentinel;
  }
  for (size_t index = 0; index < 144; ++index) {
    const size_t physical = nd_storage_index(&input_layout, index);
    input_storage[physical] = logical[index];
    gradient_storage[physical] = (float)((int)(index % 13u) - 6) * 0.125f;
  }

  if (cudnnCreateTensorDescriptor(&tight_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateTensorDescriptor(&padded_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnCreateTensorDescriptor(&mismatch_desc) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensorNdDescriptor(tight_desc, CUDNN_DATA_FLOAT, rank,
                                  dimensions, packed) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensorNdDescriptor(padded_desc, CUDNN_DATA_FLOAT, rank,
                                  dimensions, nonpacked) != CUDNN_STATUS_SUCCESS ||
      cudnnSetTensorNdDescriptor(mismatch_desc, CUDNN_DATA_FLOAT, rank,
                                  mismatch, packed) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  const size_t bytes = padded_span * sizeof(float);
  if (!allocate_guarded(&x, bytes) || !allocate_guarded(&y, bytes) ||
      !allocate_guarded(&dy, bytes) || !allocate_guarded(&dx, bytes))
    goto cleanup;
  if (cudaMemcpy(x.data, input_storage, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(y.data, before, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(dy.data, gradient_storage, bytes, cudaMemcpyHostToDevice) != cudaSuccess ||
      cudaMemcpy(dx.data, before, bytes, cudaMemcpyHostToDevice) != cudaSuccess)
    goto cleanup;
  const size_t short_bytes = nd_storage_span(dimensions, packed, rank) *
                                 sizeof(float) - kGuardBytes - 1u;
  if (!allocate_guarded(&short_x, short_bytes))
    goto cleanup;
  if (cudnnCreateActivationDescriptor(&activation) != CUDNN_STATUS_SUCCESS ||
      cudnnSetActivationDescriptor(activation, CUDNN_ACTIVATION_RELU,
                                   CUDNN_NOT_PROPAGATE_NAN, 0.0) !=
          CUDNN_STATUS_SUCCESS ||
      cudnnSetStream(handle, stream) != CUDNN_STATUS_SUCCESS)
    goto cleanup;
  if (cudnnActivationForward(handle, activation, &alpha, padded_desc, x.data,
                             &beta, tight_desc, y.data) !=
          CUDNN_STATUS_NOT_SUPPORTED_LAYOUT ||
      cudnnActivationBackward(handle, activation, &alpha, padded_desc, x.data,
                              padded_desc, dy.data, padded_desc, x.data,
                              &beta, tight_desc, dx.data) !=
          CUDNN_STATUS_NOT_SUPPORTED_LAYOUT ||
      cudnnActivationForward(handle, activation, &alpha, tight_desc, x.data,
                             &beta, mismatch_desc, y.data) !=
          CUDNN_STATUS_BAD_PARAM ||
      cudnnActivationForward(handle, activation, &alpha, tight_desc, short_x.data,
                             &beta, tight_desc, y.data) != CUDNN_STATUS_BAD_PARAM ||
      cudnnActivationForward(handle, activation, &alpha, tight_desc, x.data,
                             &beta, tight_desc, x.data + sizeof(float)) !=
          CUDNN_STATUS_BAD_PARAM)
    goto cleanup;
  if (cudaStreamSynchronize(stream) != cudaSuccess ||
      !nd_read_buffer(&x, output) ||
      memcmp(output, input_storage, bytes) != 0 ||
      !nd_read_buffer(&y, output) ||
      memcmp(output, before, bytes) != 0 ||
      !nd_read_buffer(&dy, output) ||
      memcmp(output, gradient_storage, bytes) != 0 ||
      !nd_read_buffer(&dx, output) ||
      memcmp(output, before, bytes) != 0 ||
      !guards_are_intact(&short_x))
    goto cleanup;
  puts("PASS rank-6 activation rejects unpacked spatial strides and mismatched dimensions without writes");
  passed = 1;
cleanup:
  release_guarded(&short_x);
  release_guarded(&dx);
  release_guarded(&dy);
  release_guarded(&y);
  release_guarded(&x);
  if (mismatch_desc) (void)cudnnDestroyTensorDescriptor(mismatch_desc);
  if (padded_desc) (void)cudnnDestroyTensorDescriptor(padded_desc);
  if (tight_desc) (void)cudnnDestroyTensorDescriptor(tight_desc);
  if (activation) (void)cudnnDestroyActivationDescriptor(activation);
  return passed;
}

static int check_nd_graph_replay(cudnnDataType_t type,
                                 cudnnActivationMode_t mode) {
  const int dimensions[kNdCapacity] = {1, 2, 2, 2, 2, 2, 1, 1};
  const int strides[kNdCapacity] = {32, 1, 16, 8, 4, 2, 2, 2};
  NdActivationLayout layout = {0};
  cudnnHandle_t handle = NULL;
  cudnnActivationDescriptor_t activation = NULL;
  cudnnTensorDescriptor_t descriptor = NULL;
  cudaStream_t producer = NULL, consumer = NULL;
  cudaEvent_t dependency = NULL;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t executable = NULL;
  GuardedBuffer input = {0}, output = {0}, gradient = {0}, dx = {0};
  float input_values[32], gradient_values[32], expected_y[32], expected_dx[32];
  unsigned char *host_input = NULL, *host_output = NULL;
  unsigned char *host_gradient = NULL, *host_dx = NULL;
  const size_t count = 32;
  const size_t bytes = count * element_bytes(type);
  const float alpha = 1.0f, beta = 0.0f;
  const float parameter = 0.75f;
  int capture_active = 0;
  int passed = 0;

  layout.rank = 6;
  layout.type = type;
  layout.logical_count = count;
  layout.storage_count = count;
  memcpy(layout.dimensions, dimensions, sizeof(dimensions));
  memcpy(layout.strides, strides, sizeof(strides));

#define ND_GRAPH_CUDA(call)                                                    \
  do {                                                                         \
    cudaError_t error_ = (call);                                               \
    if (error_ != cudaSuccess) {                                               \
      fprintf(stderr, "%s failed with CUDA status %d\n", #call, (int)error_); \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)
#define ND_GRAPH_CUDNN(call)                                                   \
  do {                                                                         \
    cudnnStatus_t status_ = (call);                                            \
    if (status_ != CUDNN_STATUS_SUCCESS) {                                     \
      fprintf(stderr, "%s failed with cuDNN status %d\n", #call,             \
              (int)status_);                                                   \
      goto cleanup;                                                            \
    }                                                                          \
  } while (0)

  host_input = malloc(bytes);
  host_output = malloc(bytes);
  host_gradient = malloc(bytes);
  host_dx = malloc(bytes);
  if (!host_input || !host_output || !host_gradient || !host_dx)
    goto cleanup;
  ND_GRAPH_CUDNN(cudnnCreate(&handle));
  ND_GRAPH_CUDNN(cudnnCreateActivationDescriptor(&activation));
  ND_GRAPH_CUDNN(cudnnSetActivationDescriptor(
      activation, mode, CUDNN_NOT_PROPAGATE_NAN, parameter));
  if (mode == CUDNN_ACTIVATION_SWISH)
    ND_GRAPH_CUDNN(cudnnSetActivationDescriptorSwishBeta(activation, parameter));
  ND_GRAPH_CUDNN(cudnnCreateTensorDescriptor(&descriptor));
  ND_GRAPH_CUDNN(cudnnSetTensorNdDescriptor(descriptor, type, 6, dimensions,
                                            strides));
  ND_GRAPH_CUDA(cudaStreamCreateWithFlags(&producer, cudaStreamNonBlocking));
  ND_GRAPH_CUDA(cudaStreamCreateWithFlags(&consumer, cudaStreamNonBlocking));
  ND_GRAPH_CUDA(cudaEventCreateWithFlags(&dependency, cudaEventDisableTiming));
  if (!allocate_guarded(&input, bytes) || !allocate_guarded(&output, bytes) ||
      !allocate_guarded(&gradient, bytes) || !allocate_guarded(&dx, bytes))
    goto cleanup;
  ND_GRAPH_CUDNN(cudnnSetStream(handle, producer));
  ND_GRAPH_CUDA(cudaStreamBeginCapture(producer, cudaStreamCaptureModeGlobal));
  capture_active = 1;
  ND_GRAPH_CUDNN(cudnnActivationForward(handle, activation, &alpha, descriptor,
      input.data, &beta, descriptor, output.data));
  ND_GRAPH_CUDNN(cudnnActivationBackward(
      handle, activation, &alpha, descriptor, output.data, descriptor,
      gradient.data, descriptor, input.data, &beta, descriptor, dx.data));
  ND_GRAPH_CUDA(cudaStreamEndCapture(producer, &graph));
  capture_active = 0;
  size_t node_count = 0;
  ND_GRAPH_CUDA(cudaGraphGetNodes(graph, NULL, &node_count));
  if (node_count != 2) {
    fprintf(stderr, "rank-6 activation graph has %zu nodes, expected 2\n",
            node_count);
    goto cleanup;
  }
  ND_GRAPH_CUDA(cudaGraphInstantiate(&executable, graph, 0));
  ND_GRAPH_CUDA(cudaGraphDestroy(graph));
  graph = NULL;
  ND_GRAPH_CUDNN(cudnnDestroyTensorDescriptor(descriptor));
  descriptor = NULL;
  (void)cudnnDestroyActivationDescriptor(activation);
  activation = NULL;

  for (int replay = 0; replay < 2; ++replay) {
    for (size_t index = 0; index < count; ++index) {
      input_values[index] =
          (float)((int)((index * 7u + (unsigned)replay * 3u) % 19u) - 9) *
          0.125f;
      gradient_values[index] =
          (float)((int)((index * 5u + (unsigned)replay * 7u) % 17u) - 8) *
          0.0625f;
    }
    for (size_t index = 0; index < count; ++index) {
      const float x_value = nd_round_to_storage(type, input_values[index]);
      const float dy_value = nd_round_to_storage(type, gradient_values[index]);
      expected_y[index] = nd_round_to_storage(
          type, activation_reference(mode, x_value, parameter));
      expected_dx[index] = nd_round_to_storage(type,
          activation_backward_reference(mode, x_value, expected_y[index],
                                        dy_value, parameter));
    }
    nd_make_host_data(&layout, host_input, input_values);
    memset(host_output, 0xff, bytes);
    nd_make_host_data(&layout, host_gradient, gradient_values);
    memset(host_dx, 0xff, bytes);
    ND_GRAPH_CUDA(cudaMemcpy(input.data, host_input, bytes, cudaMemcpyHostToDevice));
    ND_GRAPH_CUDA(cudaMemcpy(gradient.data, host_gradient, bytes,
                             cudaMemcpyHostToDevice));
    ND_GRAPH_CUDA(cudaMemcpy(output.data, host_output, bytes, cudaMemcpyHostToDevice));
    ND_GRAPH_CUDA(cudaMemcpy(dx.data, host_dx, bytes, cudaMemcpyHostToDevice));
    ND_GRAPH_CUDA(cudaGraphLaunch(executable, producer));
    ND_GRAPH_CUDA(cudaEventRecord(dependency, producer));
    ND_GRAPH_CUDA(cudaStreamWaitEvent(consumer, dependency, 0));
    ND_GRAPH_CUDA(cudaStreamSynchronize(consumer));
    if (!nd_read_buffer(&output, host_output) ||
        !nd_read_buffer(&dx, host_dx))
      goto cleanup;
    if (!nd_values_match(&layout, host_output, expected_y,
                         "rank-6 graph forward") ||
        !nd_values_match(&layout, host_dx, expected_dx,
                         "rank-6 graph backward"))
      goto cleanup;
  }
  printf("PASS rank-6 %s graph activation mode=%d, descriptor destroyed, "
         "updated inputs on replay and cross-stream event\n",
         type == CUDNN_DATA_HALF ? "FP16" : "BF16", (int)mode);
  passed = 1;

cleanup:
  if (capture_active)
    (void)cudaStreamEndCapture(producer, &graph);
  if (executable) (void)cudaGraphExecDestroy(executable);
  if (graph) (void)cudaGraphDestroy(graph);
  if (dependency) (void)cudaEventDestroy(dependency);
  if (consumer) (void)cudaStreamDestroy(consumer);
  if (producer) (void)cudaStreamDestroy(producer);
  release_guarded(&dx);
  release_guarded(&gradient);
  release_guarded(&output);
  release_guarded(&input);
  if (descriptor) (void)cudnnDestroyTensorDescriptor(descriptor);
  if (activation) (void)cudnnDestroyActivationDescriptor(activation);
  if (handle) (void)cudnnDestroy(handle);
  free(host_dx);
  free(host_gradient);
  free(host_output);
  free(host_input);
#undef ND_GRAPH_CUDA
#undef ND_GRAPH_CUDNN
  return passed;
}

int main(void) {
  const struct {
    cudnnActivationMode_t mode;
    float parameter;
    const char *name;
  } cases[] = {
      {CUDNN_ACTIVATION_SIGMOID, 0.0f, "Sigmoid"},
      {CUDNN_ACTIVATION_TANH, 0.0f, "Tanh"},
      {CUDNN_ACTIVATION_RELU, 0.0f, "ReLU"},
      {CUDNN_ACTIVATION_CLIPPED_RELU, 1.25f, "ClippedReLU"},
      {CUDNN_ACTIVATION_ELU, 1.5f, "ELU"},
      {CUDNN_ACTIVATION_SWISH, 1.0f, "Swish"},
  };
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    if (run_case(CUDNN_DATA_FLOAT, "FP32", cases[i].mode,
                 cases[i].parameter, cases[i].name) ||
        run_case(CUDNN_DATA_HALF, "FP16", cases[i].mode,
                 cases[i].parameter, cases[i].name) ||
        run_case(CUDNN_DATA_BFLOAT16, "BF16", cases[i].mode,
                 cases[i].parameter, cases[i].name))
      return EXIT_FAILURE;
    for (int rank = 6; rank <= CUDNN_DIM_MAX; ++rank) {
      if (run_nd_case(CUDNN_DATA_FLOAT, rank, "FP32", cases[i].name,
                      cases[i].mode, cases[i].parameter) ||
          run_nd_case(CUDNN_DATA_HALF, rank, "FP16", cases[i].name,
                      cases[i].mode, cases[i].parameter) ||
          run_nd_case(CUDNN_DATA_BFLOAT16, rank, "BF16", cases[i].name,
                      cases[i].mode, cases[i].parameter))
        return EXIT_FAILURE;
    }
  }
  {
    cudnnHandle_t handle = NULL;
    if (cudnnCreate(&handle) != CUDNN_STATUS_SUCCESS)
      return EXIT_FAILURE;
    const int passed = check_nd_activation_rejections(handle, NULL);
    (void)cudnnDestroy(handle);
    if (!passed ||
        !check_nd_graph_replay(CUDNN_DATA_HALF, CUDNN_ACTIVATION_SWISH) ||
        !check_nd_graph_replay(CUDNN_DATA_BFLOAT16,
                               CUDNN_ACTIVATION_SIGMOID))
      return EXIT_FAILURE;
  }
  return EXIT_SUCCESS;
}
