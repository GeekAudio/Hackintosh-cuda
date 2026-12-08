#ifndef NVK_CUDNN_POINTWISE_INTERNAL_H
#define NVK_CUDNN_POINTWISE_INTERNAL_H

#include "cuda_subset.h"
#include "include/cudnn.h"
#include "kernels/cudnn/pointwise_abi.h"

#include <stdbool.h>

typedef enum nvk_cudnn_pointwise_kernel_kind {
  NVK_CUDNN_POINTWISE_DENSE_KERNEL,
  NVK_CUDNN_POINTWISE_STRIDED_KERNEL,
  NVK_CUDNN_POINTWISE_HOST_VALUE_KERNEL,
  NVK_CUDNN_POINTWISE_SOFTMAX_KERNEL,
  NVK_CUDNN_POINTWISE_PREDICATE_KERNEL,
  NVK_CUDNN_POINTWISE_BERNOULLI_KERNEL,
  NVK_CUDNN_POINTWISE_GELU_KERNEL,
  NVK_CUDNN_POINTWISE_GELU_BACKWARD_KERNEL,
  NVK_CUDNN_POINTWISE_ACTIVATION_KERNEL,
  NVK_CUDNN_POINTWISE_FP8_IDENTITY_KERNEL,
  NVK_CUDNN_POINTWISE_KERNEL_COUNT
} nvk_cudnn_pointwise_kernel_kind;

static inline bool nvk_cudnn_pointwise_is_gelu(uint32_t kind)
{
  return kind == NVK_CUDNN_POINTWISE_GELU_FWD ||
         kind == NVK_CUDNN_POINTWISE_GELU_APPROX_TANH_FWD;
}

static inline bool nvk_cudnn_pointwise_is_gelu_backward(uint32_t kind)
{
  return kind == NVK_CUDNN_POINTWISE_GELU_BWD ||
         kind == NVK_CUDNN_POINTWISE_GELU_APPROX_TANH_BWD;
}

static inline bool nvk_cudnn_pointwise_uses_activation_kernel(uint32_t kind)
{
  return kind >= NVK_CUDNN_POINTWISE_SOFTPLUS_FWD &&
         kind <= NVK_CUDNN_POINTWISE_SWISH_BWD;
}

static inline bool nvk_cudnn_pointwise_is_backward(uint32_t kind)
{
  return nvk_cudnn_pointwise_is_gelu_backward(kind) ||
         (kind >= NVK_CUDNN_POINTWISE_RELU_BWD &&
          kind <= NVK_CUDNN_POINTWISE_SWISH_BWD);
}

typedef struct nvk_cudnn_pointwise_kernel {
  CUfunction function;
  uint32_t max_grid_x;
} nvk_cudnn_pointwise_kernel;

cudnnStatus_t nvk_cudnn_resolve_pointwise_kernel(
    nvk_cudnn_pointwise_kernel_kind kind, nvk_cudnn_pointwise_kernel *kernel);
cudnnStatus_t nvk_cudnn_pointwise_image_digest(
    unsigned char digest[NVK_CUDA_MODULE_SHA256_SIZE]);
cudnnStatus_t nvk_cudnn_pointwise_execute(nvk_cudnn_pointwise_params *params,
                                        bool strided, cudaStream_t stream,
                                        const nvk_cudnn_pointwise_kernel *kernel);
cudnnStatus_t nvk_cudnn_pointwise_predicate_execute(
    nvk_cudnn_pointwise_predicate_params *params, cudaStream_t stream,
    const nvk_cudnn_pointwise_kernel *kernel);
cudnnStatus_t nvk_cudnn_rng_bernoulli_execute(
    nvk_cudnn_rng_bernoulli_params *params, cudaStream_t stream,
    const nvk_cudnn_pointwise_kernel *kernel);
cudnnStatus_t nvk_cudnn_pointwise_fp8_identity_execute(
    nvk_cudnn_pointwise_fp8_identity_params *params, cudaStream_t stream,
    const nvk_cudnn_pointwise_kernel *kernel);

#endif
