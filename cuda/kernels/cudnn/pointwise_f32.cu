#include "pointwise_abi.h"
#include "../cublaslt/gemm_device_helpers.h"
#include "../philox4x32.h"

NVK_DEVICE_INLINE float pointwise_relu(float x, float lower, float upper,
                                      float slope, uint32_t propagate_nan)
{
    if (x != x)
        return propagate_nan ? x : lower;
    if (x < lower)
        return slope == 0.0f ? lower : nvk_gemm_fma(slope, x - lower, lower);
    return x > upper ? upper : x;
}

NVK_DEVICE_INLINE float pointwise_log(float x)
{
    float log2_x;
    asm volatile("lg2.approx.f32 %0, %1;" : "=f"(log2_x) : "f"(x));
    return log2_x * 0.6931471805599453f;
}

NVK_DEVICE_INLINE float pointwise_minmax(float x, float y, uint32_t kind,
                                         uint32_t propagate_nan)
{
    float result;
    if (kind == NVK_CUDNN_POINTWISE_MAX) {
        if (propagate_nan)
            asm volatile("max.NaN.f32 %0, %1, %2;"
                         : "=f"(result) : "f"(x), "f"(y));
        else
            asm volatile("max.f32 %0, %1, %2;"
                         : "=f"(result) : "f"(x), "f"(y));
    } else if (propagate_nan) {
        asm volatile("min.NaN.f32 %0, %1, %2;"
                     : "=f"(result) : "f"(x), "f"(y));
    } else {
        asm volatile("min.f32 %0, %1, %2;"
                     : "=f"(result) : "f"(x), "f"(y));
    }
    return result;
}

NVK_DEVICE_INLINE float pointwise_tanh(float x)
{
    if (x == 0.0f)
        return x;
    if (x > -0.001f && x < 0.001f) {
        const float x2 = x * x;
        return x * (1.0f + x2 * (-0.3333333432674408f +
                                  x2 * 0.13333334028720856f));
    }
    float magnitude;
    asm volatile("abs.f32 %0, %1;" : "=f"(magnitude) : "f"(x));
    const float exponent = nvk_gemm_exp(-2.0f * magnitude);
    const float numerator = 1.0f - exponent;
    const float denominator = 1.0f + exponent;
    float result;
    asm volatile("div.rn.f32 %0, %1, %2;"
                 : "=f"(result) : "f"(numerator), "f"(denominator));
    return x < 0.0f ? -result : result;
}

NVK_DEVICE_INLINE float pointwise_sigmoid(float x)
{
    const float exponent = nvk_gemm_exp(-x);
    const float denominator = 1.0f + exponent;
    const float one = 1.0f;
    float result;
    asm volatile("div.rn.f32 %0, %1, %2;"
                 : "=f"(result) : "f"(one), "f"(denominator));
    return result;
}

NVK_DEVICE_INLINE float pointwise_unary(float x, uint32_t kind,
                                        float elu_alpha, float swish_beta)
{
    float result;
    switch (kind) {
    case NVK_CUDNN_POINTWISE_ABS:
        asm volatile("abs.f32 %0, %1;" : "=f"(result) : "f"(x));
        return result;
    case NVK_CUDNN_POINTWISE_NEG:
        asm volatile("neg.f32 %0, %1;" : "=f"(result) : "f"(x));
        return result;
    case NVK_CUDNN_POINTWISE_SQRT:
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(result) : "f"(x));
        return result;
    case NVK_CUDNN_POINTWISE_RSQRT: {
        float root;
        const float one = 1.0f;
        asm volatile("sqrt.rn.f32 %0, %1;" : "=f"(root) : "f"(x));
        asm volatile("div.rn.f32 %0, %1, %2;"
                     : "=f"(result) : "f"(one), "f"(root));
        return result;
    }
    case NVK_CUDNN_POINTWISE_RECIPROCAL: {
        const float one = 1.0f;
        asm volatile("div.rn.f32 %0, %1, %2;"
                     : "=f"(result) : "f"(one), "f"(x));
        return result;
    }
    case NVK_CUDNN_POINTWISE_TANH_FWD:
        return pointwise_tanh(x);
    case NVK_CUDNN_POINTWISE_SIGMOID_FWD:
        return pointwise_sigmoid(x);
    case NVK_CUDNN_POINTWISE_ELU_FWD:
        return x < 0.0f ? elu_alpha * (nvk_gemm_exp(x) - 1.0f) : x;
    case NVK_CUDNN_POINTWISE_SWISH_FWD: {
        const float scaled = swish_beta * x;
        const float exponent = nvk_gemm_exp(-scaled);
        const float denominator = 1.0f + exponent;
        float result;
        asm volatile("div.rn.f32 %0, %1, %2;"
                     : "=f"(result) : "f"(x), "f"(denominator));
        return result;
    }
    case NVK_CUDNN_POINTWISE_IDENTITY:
    default:
        return x;
    }
}

extern "C" __global__ void nvk_cudnn_pointwise_f32(
    const float *x,
    const float *b,
    float *z,
    uint32_t element_count,
    uint32_t dim_n,
    uint32_t dim_c,
    uint32_t dim_h,
    uint32_t dim_w,
    uint32_t x_stride_n,
    uint32_t x_stride_c,
    uint32_t x_stride_h,
    uint32_t x_stride_w,
    uint32_t b_stride_n,
    uint32_t b_stride_c,
    uint32_t b_stride_h,
    uint32_t b_stride_w,
    uint32_t mode,
    float alpha1,
    float alpha2,
    float relu_lower_clip,
    float relu_upper_clip,
    float relu_lower_slope,
    uint32_t propagate_nan,
    float elu_alpha,
    float swish_beta)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= element_count)
        return;

    uint32_t coordinate_w = index % dim_w;
    uint32_t remaining = index / dim_w;
    uint32_t coordinate_h = remaining % dim_h;
    remaining /= dim_h;
    uint32_t coordinate_c = remaining % dim_c;
    uint32_t coordinate_n = remaining / dim_c;

    const uint32_t x_index = coordinate_n * x_stride_n +
                             coordinate_c * x_stride_c +
                             coordinate_h * x_stride_h +
                             coordinate_w * x_stride_w;
    float x_value = alpha1 * x[x_index];

    if (mode == NVK_CUDNN_POINTWISE_ADD) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        z[index] = nvk_gemm_fma(alpha2, b[b_index], x_value);
        return;
    }

    if (mode == NVK_CUDNN_POINTWISE_MUL ||
        mode == NVK_CUDNN_POINTWISE_SUB ||
        mode == NVK_CUDNN_POINTWISE_DIV ||
        mode == NVK_CUDNN_POINTWISE_MIN ||
        mode == NVK_CUDNN_POINTWISE_MAX) {
        const uint32_t b_index = coordinate_n * b_stride_n +
                                 coordinate_c * b_stride_c +
                                 coordinate_h * b_stride_h +
                                 coordinate_w * b_stride_w;
        const float b_value = alpha2 * b[b_index];
        if (mode == NVK_CUDNN_POINTWISE_MUL)
            z[index] = x_value * b_value;
        else if (mode == NVK_CUDNN_POINTWISE_SUB)
            z[index] = nvk_gemm_fma(-alpha2, b[b_index], x_value);
        else if (mode == NVK_CUDNN_POINTWISE_DIV) {
            float quotient;
            asm volatile("div.rn.f32 %0, %1, %2;"
                         : "=f"(quotient) : "f"(x_value), "f"(b_value));
            z[index] = quotient;
        } else
            z[index] = pointwise_minmax(x_value, b_value, mode,
                                        propagate_nan);
        return;
    }

    if (mode == NVK_CUDNN_POINTWISE_EXP) {
        z[index] = nvk_gemm_exp(x_value);
        return;
    }

    if (mode == NVK_CUDNN_POINTWISE_LOG) {
        z[index] = pointwise_log(x_value);
        return;
    }

    if (mode != NVK_CUDNN_POINTWISE_RELU_FWD) {
        z[index] = pointwise_unary(x_value, mode, elu_alpha, swish_beta);
        return;
    }

    z[index] = pointwise_relu(x_value, relu_lower_clip, relu_upper_clip,
                             relu_lower_slope, propagate_nan);
}

NVK_DEVICE_INLINE float pointwise_load_host_value(uint64_t raw_bits)
{
    const uint32_t bits = (uint32_t)raw_bits;
    float value;
    asm volatile("mov.b32 %0, %1;" : "=f"(value) : "r"(bits));
    return value;
}

NVK_DEVICE_INLINE void pointwise_strided_element(
    const nvk_cudnn_pointwise_params p, uint32_t index,
    uint32_t allow_host_value)
{
    if (index >= p.count)
        return;

    uint64_t x_offset = 0, b_offset = 0, z_offset = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t coordinate = index % p.dimensions[axis];
        index /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        b_offset += (uint64_t)coordinate * p.b_strides[axis];
        z_offset += (uint64_t)coordinate * p.z_strides[axis];
    }
    const float x_value = allow_host_value &&
                                  p.x_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32
                              ? pointwise_load_host_value(p.x)
                              : nvk_gemm_load(p.x, x_offset, p.x_type);
    const float x = p.alpha1 * x_value;
    float value;
    if (p.kind == NVK_CUDNN_POINTWISE_RELU_FWD) {
        value = pointwise_relu(x, p.relu_lower, p.relu_upper,
                               p.relu_slope, p.propagate_nan);
    } else if (p.kind == NVK_CUDNN_POINTWISE_ADD ||
               p.kind == NVK_CUDNN_POINTWISE_MUL ||
               p.kind == NVK_CUDNN_POINTWISE_SUB ||
               p.kind == NVK_CUDNN_POINTWISE_DIV ||
               p.kind == NVK_CUDNN_POINTWISE_MIN ||
               p.kind == NVK_CUDNN_POINTWISE_MAX) {
        const float b = allow_host_value &&
                                p.b_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32
                            ? pointwise_load_host_value(p.b)
                            : nvk_gemm_load(p.b, b_offset, p.b_type);
        const float scaled_b = p.alpha2 * b;
        if (p.kind == NVK_CUDNN_POINTWISE_ADD)
            value = nvk_gemm_fma(p.alpha2, b, x);
        else if (p.kind == NVK_CUDNN_POINTWISE_MUL)
            value = x * scaled_b;
        else if (p.kind == NVK_CUDNN_POINTWISE_SUB)
            value = nvk_gemm_fma(-p.alpha2, b, x);
        else if (p.kind == NVK_CUDNN_POINTWISE_DIV) {
            asm volatile("div.rn.f32 %0, %1, %2;"
                         : "=f"(value) : "f"(x), "f"(scaled_b));
        } else
            value = pointwise_minmax(x, scaled_b, p.kind, p.propagate_nan);
    } else if (p.kind == NVK_CUDNN_POINTWISE_EXP) {
        value = nvk_gemm_exp(x);
    } else if (p.kind == NVK_CUDNN_POINTWISE_LOG) {
        value = pointwise_log(x);
    } else {
        value = pointwise_unary(x, p.kind, p.elu_alpha, p.swish_beta);
    }
    nvk_gemm_store(p.z, z_offset, p.z_type, value);
}

extern "C" __global__ void nvk_cudnn_pointwise_strided_v3(
    const nvk_cudnn_pointwise_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    pointwise_strided_element(p, index, 0);
}

/* Separate symbol so a cached/overridden pre-scalar cubin cannot accidentally
 * interpret host scalar bits as a device address. The parameter layout stays
 * identical to v3; only this entry accepts the reserved F32 value type. */
extern "C" __global__ void nvk_cudnn_pointwise_strided_value_v1(
    const nvk_cudnn_pointwise_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    pointwise_strided_element(p, index, 1);
}

// The reciprocal of the Gaussian Mills ratio. Used only for z >= 3.
NVK_DEVICE_INLINE float pointwise_gaussian_tail_denominator(float z)
{
    float fraction = 0.0f;
    #pragma unroll
    for (int order = 10; order > 0; --order) {
        float reciprocal;
        asm volatile("rcp.approx.f32 %0, %1;"
                     : "=f"(reciprocal) : "f"(z + fraction));
        fraction = (float)order * reciprocal;
    }
    return z + fraction;
}

NVK_DEVICE_INLINE float pointwise_gaussian_density(float x)
{
    return 0.3989422804014327f * nvk_gemm_exp(-0.5f * x * x);
}

NVK_DEVICE_INLINE float pointwise_gelu_tanh_argument(float x)
{
    return 1.5957691216057308f * x * nvk_gemm_fma(0.044715f, x * x, 1.0f);
}

NVK_DEVICE_INLINE float pointwise_gelu(float x, uint32_t kind)
{
    if (x > 20.0f)
        return x;
    if (x < -20.0f)
        return -0.0f;
    if (kind == NVK_CUDNN_POINTWISE_GELU_FWD) {
        if (!(x <= -3.0f))
            return nvk_gemm_gelu(x);
        // Directly evaluate the negative tail to avoid cancellation in 1 + erf.
        return (x / pointwise_gaussian_tail_denominator(-x)) * pointwise_gaussian_density(x);
    }
    // (1 + tanh(t)) / 2 equals sigmoid(2t). Keep the small negative tail.
    const float scaled = pointwise_gelu_tanh_argument(x);
    if (scaled >= 0.0f)
        return x * pointwise_sigmoid(scaled);
    const float exponential = nvk_gemm_exp(scaled);
    return x * (exponential / (1.0f + exponential));
}

// A versioned symbol prevents older overrides from treating GELU as identity.
extern "C" __global__ void nvk_cudnn_pointwise_gelu_v1(
    const nvk_cudnn_pointwise_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= p.count)
        return;

    uint32_t remainder = index;
    uint64_t x_offset = 0, z_offset = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t coordinate = remainder % p.dimensions[axis];
        remainder /= p.dimensions[axis];
        x_offset += (uint64_t)coordinate * p.x_strides[axis];
        z_offset += (uint64_t)coordinate * p.z_strides[axis];
    }
    const float x = p.alpha1 * nvk_gemm_load(p.x, x_offset, p.x_type);
    nvk_gemm_store(p.z, z_offset, p.z_type, pointwise_gelu(x, p.kind));
}

NVK_DEVICE_INLINE bool pointwise_strided_offsets(
    const nvk_cudnn_pointwise_params p, uint32_t logical_index,
    uint64_t *x_offset, uint64_t *b_offset, uint64_t *z_offset)
{
    *x_offset = 0;
    *b_offset = 0;
    *z_offset = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t dimension = p.dimensions[axis];
        if (dimension == 0)
            return false;
        const uint32_t coordinate = logical_index % dimension;
        logical_index /= dimension;
        *x_offset += (uint64_t)coordinate * p.x_strides[axis];
        *b_offset += (uint64_t)coordinate * p.b_strides[axis];
        *z_offset += (uint64_t)coordinate * p.z_strides[axis];
    }
    return true;
}

NVK_DEVICE_INLINE float pointwise_gelu_derivative(float x, uint32_t kind)
{
    if (x > 20.0f)
        return 1.0f;
    if (x < -20.0f)
        return 0.0f;
    if (kind == NVK_CUDNN_POINTWISE_GELU_BWD) {
        const float density = pointwise_gaussian_density(x);
        const float cdf = x <= -3.0f ? density / pointwise_gaussian_tail_denominator(-x)
            : 0.5f * (1.0f + nvk_gemm_erf(x * 0.7071067811865475f));
        return nvk_gemm_fma(x, density, cdf);
    }

    const float scaled = pointwise_gelu_tanh_argument(x);
    const float exponent = nvk_gemm_exp(scaled < 0.0f ? scaled : -scaled);
    const float small_probability = exponent / (1.0f + exponent);
    const float cdf = scaled < 0.0f ? small_probability : 1.0f - small_probability;
    const float slope = 1.5957691216057308f *
                        nvk_gemm_fma(0.134145f, x * x, 1.0f);
    return nvk_gemm_fma(x * slope, small_probability * (1.0f - small_probability), cdf);
}

// X, dY and dX occupy the three data slots of the strided pointwise ABI.
extern "C" __global__ void nvk_cudnn_pointwise_gelu_backward_v1(
    const nvk_cudnn_pointwise_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= p.count)
        return;
    uint64_t x_offset, dy_offset, dx_offset;
    if (!pointwise_strided_offsets(p, index, &x_offset, &dy_offset, &dx_offset))
        return;
    const float x = p.alpha1 * nvk_gemm_load(p.x, x_offset, p.x_type);
    const float dy = p.alpha2 * nvk_gemm_load(p.b, dy_offset, p.b_type);
    nvk_gemm_store(p.z, dx_offset, p.z_type, dy * pointwise_gelu_derivative(x, p.kind));
}

NVK_DEVICE_INLINE float pointwise_softplus(float x, float beta)
{
    const float scaled = beta * x;
    const float exponent = nvk_gemm_exp(-__builtin_fabsf(scaled));
    // Compensate for rounding in 1 + exponent, including when it rounds to 1.
    const float sum = 1.0f + exponent;
    const float correction = sum == 1.0f ? exponent
        : pointwise_log(sum) * (exponent / (sum - 1.0f));
    return scaled > 0.0f ? x + correction / beta : correction / beta;
}

NVK_DEVICE_INLINE float pointwise_activation_derivative(
    const nvk_cudnn_pointwise_params &p, float x)
{
    switch (p.kind) {
    case NVK_CUDNN_POINTWISE_RELU_BWD:
        if (x != x)
            return p.propagate_nan ? x : 0.0f;
        if (x <= p.relu_lower)
            return p.relu_slope;
        return x < p.relu_upper ? 1.0f : 0.0f;
    case NVK_CUDNN_POINTWISE_ELU_BWD:
        return x >= 0.0f ? 1.0f : p.elu_alpha * nvk_gemm_exp(x);
    case NVK_CUDNN_POINTWISE_TANH_BWD: {
        const float exponent = nvk_gemm_exp(-2.0f * __builtin_fabsf(x));
        const float inv = 1.0f / (1.0f + exponent);
        return 4.0f * exponent * inv * inv;
    }
    case NVK_CUDNN_POINTWISE_SIGMOID_BWD:
    case NVK_CUDNN_POINTWISE_SOFTPLUS_BWD:
    case NVK_CUDNN_POINTWISE_SWISH_BWD: {
        float scaled = x;
        if (p.kind == NVK_CUDNN_POINTWISE_SOFTPLUS_BWD)
            scaled = p.softplus_beta * x;
        if (p.kind == NVK_CUDNN_POINTWISE_SWISH_BWD)
            scaled = p.swish_beta == 0.0f ? 0.0f : p.swish_beta * x;

        const float exponent = nvk_gemm_exp(-__builtin_fabsf(scaled));
        const float inv = 1.0f / (1.0f + exponent);
        const float probability = scaled < 0.0f ? exponent * inv : inv;
        const float derivative = exponent * inv * inv;
        if (p.kind == NVK_CUDNN_POINTWISE_SIGMOID_BWD)
            return derivative;
        if (p.kind == NVK_CUDNN_POINTWISE_SOFTPLUS_BWD || __builtin_isinf(scaled))
            return probability;
        return nvk_gemm_fma(scaled, derivative, probability);
    }
    default:
        return 0.0f;
    }
}

// Keep the three strided tensor slots: X, optional dY, and Y or dX.
extern "C" __global__ void nvk_cudnn_pointwise_activation_v1(
    const nvk_cudnn_pointwise_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= p.count)
        return;
    uint64_t x_offset, dy_offset, output_offset;
    if (!pointwise_strided_offsets(p, index, &x_offset, &dy_offset, &output_offset))
        return;
    const float x = p.alpha1 * nvk_gemm_load(p.x, x_offset, p.x_type);
    float result;
    if (p.kind == NVK_CUDNN_POINTWISE_SOFTPLUS_FWD) {
        result = pointwise_softplus(x, p.softplus_beta);
    } else {
        const float dy = p.alpha2 * nvk_gemm_load(p.b, dy_offset, p.b_type);
        result = dy * pointwise_activation_derivative(p, x);
    }
    nvk_gemm_store(p.z, output_offset, p.z_type, result);
}

NVK_DEVICE_INLINE void pointwise_softmax_element(
    const nvk_cudnn_pointwise_softmax_params p, uint32_t index)
{
    if (index >= p.count ||
        (p.kind != NVK_CUDNN_POINTWISE_SOFTMAX_SUB &&
         p.kind != NVK_CUDNN_POINTWISE_SOFTMAX_DIV) ||
        p.x_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32 ||
        p.b_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32)
        return;

    uint64_t x_offset, b_offset, z_offset;
    if (!pointwise_strided_offsets(p, index, &x_offset, &b_offset, &z_offset))
        return;

    const float x_value = nvk_gemm_load(p.x, x_offset, p.x_type);
    const float b_value = nvk_gemm_load(p.b, b_offset, p.b_type);
    float value;
    if (p.kind == NVK_CUDNN_POINTWISE_SOFTMAX_SUB &&
        x_value == -__builtin_inff() && b_value == -__builtin_inff()) {
        value = -__builtin_inff();
    } else if (p.kind == NVK_CUDNN_POINTWISE_SOFTMAX_DIV &&
               x_value == 0.0f && b_value == 0.0f) {
        value = 0.0f;
    } else {
        const float x = p.alpha1 * x_value;
        const float scaled_b = p.alpha2 * b_value;
        if (p.kind == NVK_CUDNN_POINTWISE_SOFTMAX_SUB)
            value = nvk_gemm_fma(-p.alpha2, b_value, x);
        else
            asm volatile("div.rn.f32 %0, %1, %2;"
                         : "=f"(value) : "f"(x), "f"(scaled_b));
    }
    nvk_gemm_store(p.z, z_offset, p.z_type, value);
}

/* Composite-attention-only semantics for undefined all-masked rows. The
 * generic strided pointwise entry retains its regular SUB and DIV behavior. */
extern "C" __global__ void nvk_cudnn_pointwise_softmax_v1(
    const nvk_cudnn_pointwise_softmax_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    pointwise_softmax_element(p, index);
}

NVK_DEVICE_INLINE bool pointwise_predicate_offsets(
    const nvk_cudnn_pointwise_predicate_params p, uint32_t logical_index,
    uint64_t *x_offset, uint64_t *b_offset, uint64_t *t_offset,
    uint64_t *z_offset, uint32_t *axis_coordinate)
{
    *x_offset = 0;
    *b_offset = 0;
    *t_offset = 0;
    *z_offset = 0;
    *axis_coordinate = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t dimension = p.dimensions[axis];
        if (dimension == 0)
            return false;
        const uint32_t coordinate = logical_index % dimension;
        logical_index /= dimension;
        *x_offset += (uint64_t)coordinate * p.x_strides[axis];
        *b_offset += (uint64_t)coordinate * p.b_strides[axis];
        *t_offset += (uint64_t)coordinate * p.t_strides[axis];
        *z_offset += (uint64_t)coordinate * p.z_strides[axis];
        if ((uint32_t)axis == p.axis)
            *axis_coordinate = coordinate;
    }
    return true;
}

NVK_DEVICE_INLINE int64_t pointwise_load_integer(uint64_t address, uint64_t offset, uint32_t width)
{
    if (width == sizeof(int64_t))
        return ((const int64_t *)(uintptr_t)address)[offset];
    return ((const int32_t *)(uintptr_t)address)[offset];
}

NVK_DEVICE_INLINE bool pointwise_integer_compare(int64_t x, int64_t b, uint32_t kind)
{
    switch (kind) {
    case NVK_CUDNN_POINTWISE_CMP_EQ: return x == b;
    case NVK_CUDNN_POINTWISE_CMP_NEQ: return x != b;
    case NVK_CUDNN_POINTWISE_CMP_GT: return x > b;
    case NVK_CUDNN_POINTWISE_CMP_GE: return x >= b;
    case NVK_CUDNN_POINTWISE_CMP_LT: return x < b;
    case NVK_CUDNN_POINTWISE_CMP_LE: return x <= b;
    default: return false;
    }
}

NVK_DEVICE_INLINE uint32_t pointwise_load_packed_bool(uint64_t address,
                                                       uint64_t bit_offset)
{
    const uint8_t packed = ((const uint8_t *)(uintptr_t)address)[bit_offset >> 3];
    return (packed >> (bit_offset & 7u)) & 1u;
}

NVK_DEVICE_INLINE void pointwise_select_store(
    uint64_t source, uint64_t source_offset, uint32_t source_type,
    uint64_t destination, uint64_t destination_offset, uint32_t destination_type)
{
    if (source_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32) {
        if (destination_type == NVK_GEMM_TYPE_F32) {
            ((uint32_t *)(uintptr_t)destination)[destination_offset] =
                (uint32_t)source;
            return;
        }
    } else if (source_type == destination_type) {
        if (source_type == NVK_GEMM_TYPE_F32) {
            ((uint32_t *)(uintptr_t)destination)[destination_offset] =
                ((const uint32_t *)(uintptr_t)source)[source_offset];
            return;
        }
        if (source_type == NVK_GEMM_TYPE_F16 ||
            source_type == NVK_GEMM_TYPE_BF16) {
            ((uint16_t *)(uintptr_t)destination)[destination_offset] =
                ((const uint16_t *)(uintptr_t)source)[source_offset];
            return;
        }
    }

    const float value = source_type == NVK_CUDNN_POINTWISE_HOST_VALUE_F32
                            ? pointwise_load_host_value(source)
                            : nvk_gemm_load(source, source_offset, source_type);
    nvk_gemm_store(destination, destination_offset, destination_type, value);
}

extern "C" __global__ void nvk_cudnn_pointwise_predicate_v1(
    const nvk_cudnn_pointwise_predicate_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const bool logical_and = p.kind == NVK_CUDNN_POINTWISE_LOGICAL_AND;
    if (logical_and || (p.kind >= NVK_CUDNN_POINTWISE_CMP_EQ && p.kind <= NVK_CUDNN_POINTWISE_CMP_LE)) {
        const uint32_t byte_count = (uint32_t)(((uint64_t)p.count + 7u) / 8u);
        if (index >= byte_count)
            return;
        const uint32_t first_element = index * 8u;
        uint8_t packed = 0;
        #pragma unroll 1
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t logical_index = first_element + lane;
            if (logical_index >= p.count)
                break;
            uint64_t x_offset, b_offset, t_offset, z_offset;
            uint32_t axis_coordinate;
            if (!pointwise_predicate_offsets(p, logical_index,
                                             &x_offset, &b_offset, &t_offset,
                                             &z_offset, &axis_coordinate))
                return;
            const bool bit = logical_and
                ? pointwise_load_packed_bool(p.x, x_offset) && pointwise_load_packed_bool(p.b, b_offset)
                : pointwise_integer_compare(pointwise_load_integer(p.x, x_offset, p.x_type),
                                            pointwise_load_integer(p.b, b_offset, p.b_type), p.kind);
            if (bit)
                packed |= (uint8_t)(1u << lane);
        }
        ((uint8_t *)(uintptr_t)p.z)[index] = packed;
        return;
    }

    if (index >= p.count)
        return;
    uint64_t x_offset, b_offset, t_offset, z_offset;
    uint32_t axis_coordinate;
    if (!pointwise_predicate_offsets(p, index, &x_offset, &b_offset,
                                     &t_offset, &z_offset, &axis_coordinate))
        return;

    if (p.kind == NVK_CUDNN_POINTWISE_GEN_INDEX) {
        if (p.axis < 5)
            ((int32_t *)(uintptr_t)p.z)[z_offset] = (int32_t)axis_coordinate;
        return;
    }

    if (p.kind == NVK_CUDNN_POINTWISE_BINARY_SELECT) {
        const bool select_x = pointwise_load_packed_bool(p.t, t_offset) != 0;
        if (select_x)
            pointwise_select_store(p.x, x_offset, p.x_type, p.z, z_offset,
                                   p.z_type);
        else
            pointwise_select_store(p.b, b_offset, p.b_type, p.z, z_offset,
                                   p.z_type);
    }
}

NVK_DEVICE_INLINE uint64_t cudnn_rng_load_scalar(uint64_t address,
                                                uint32_t int32_value)
{
    if (int32_value)
        return (uint64_t)*(const int32_t *)(uintptr_t)address;
    return *(const uint64_t *)(uintptr_t)address;
}

NVK_DEVICE_INLINE bool cudnn_rng_bernoulli_keep(
    uint64_t seed, uint64_t offset, uint32_t logical_index,
    uint32_t threshold, uint32_t flags)
{
    if (flags & NVK_CUDNN_RNG_ALWAYS_ZERO)
        return false;
    if (threshold == 0)
        return true;

    const uint64_t draw = offset + logical_index;
    const nvk_philox_words words = nvk_philox4x32(draw >> 2, 0, seed);
    uint32_t value;
    switch (draw & 3u) {
    case 0: value = words.x; break;
    case 1: value = words.y; break;
    case 2: value = words.z; break;
    default: value = words.w; break;
    }
    return value >= threshold;
}

extern "C" __global__ void nvk_cudnn_rng_bernoulli_v1(
    const nvk_cudnn_rng_bernoulli_params p)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= p.count)
        return;

    uint64_t seed = p.seed;
    if (!(p.flags & NVK_CUDNN_RNG_SEED_IMMEDIATE))
        seed = cudnn_rng_load_scalar(p.seed, p.flags & NVK_CUDNN_RNG_SEED_INT32);
    const uint64_t offset = p.offset
                                ? cudnn_rng_load_scalar(
                                      p.offset, p.flags & NVK_CUDNN_RNG_OFFSET_INT32)
                                : 0;

    uint32_t remainder = index;
    uint64_t output_offset = 0;
    #pragma unroll
    for (int axis = 4; axis >= 0; --axis) {
        const uint32_t dimension = p.dimensions[axis];
        if (dimension == 0)
            return;
        const uint32_t coordinate = remainder % dimension;
        remainder /= dimension;
        output_offset += (uint64_t)coordinate * p.strides[axis];
    }

    const float value = cudnn_rng_bernoulli_keep(
                            seed, offset, index, p.threshold, p.flags)
                            ? 1.0f
                            : 0.0f;
    nvk_gemm_store(p.y, output_offset, p.y_type, value);
}

NVK_DEVICE_INLINE uint32_t pointwise_fp8_float_bits(uint8_t bits, uint32_t format)
{
    const uint32_t sign = (uint32_t)(bits & 0x80u) << 24;
    const uint32_t exponent = format == NVK_CUDNN_FP8_E4M3
        ? ((bits >> 3) & 0x0fu) : ((bits >> 2) & 0x1fu);
    const uint32_t mantissa = format == NVK_CUDNN_FP8_E4M3
        ? (bits & 0x07u) : (bits & 0x03u);
    uint32_t float_exponent;
    uint32_t float_mantissa;

    if (exponent == 0) {
        if (mantissa == 0)
            return sign;
        uint32_t leading_bit;
        if (format == NVK_CUDNN_FP8_E4M3)
            leading_bit = mantissa >= 4 ? 2u : mantissa >= 2 ? 1u : 0u;
        else
            leading_bit = mantissa >= 2 ? 1u : 0u;
        const uint32_t subnormal_exponent = format == NVK_CUDNN_FP8_E4M3 ? 9u : 16u;
        const uint32_t leading_one = 1u << leading_bit;
        float_exponent = (127u - subnormal_exponent + leading_bit) << 23;
        float_mantissa = (mantissa - leading_one) << (23u - leading_bit);
        return sign | float_exponent | float_mantissa;
    }

    if (format == NVK_CUDNN_FP8_E4M3) {
        /* E4M3FN uses exponent 15 for finite values, except mantissa 7. */
        if (exponent == 15 && mantissa == 7)
            return sign | 0x7fc00000u;
        float_exponent = (127u + exponent - 7u) << 23;
        float_mantissa = mantissa << 20;
        return sign | float_exponent | float_mantissa;
    }

    if (exponent == 31) {
        if (mantissa == 0)
            return sign | 0x7f800000u;
        return sign | 0x7fc00000u | (mantissa << 21);
    }

    float_exponent = (127u + exponent - 15u) << 23;
    float_mantissa = mantissa << 21;
    return sign | float_exponent | float_mantissa;
}

extern "C" __global__ void nvk_cudnn_pointwise_fp8_identity_v1(
    nvk_cudnn_pointwise_fp8_identity_params p)
{
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < p.count; index += step) {
        uint64_t remaining = index;
        uint64_t input_offset = 0;
        uint64_t output_offset = 0;
        bool valid_shape = true;
        #pragma unroll
        for (int axis = 4; axis >= 0; --axis) {
            const uint64_t dimension = p.dimensions[axis];
            if (dimension == 0) {
                valid_shape = false;
                break;
            }
            const uint64_t coordinate = remaining % dimension;
            remaining /= dimension;
            input_offset += coordinate * p.x_strides[axis];
            output_offset += coordinate * p.z_strides[axis];
        }
        if (!valid_shape)
            return;

        const uint8_t encoded = ((const uint8_t *)p.x)[input_offset];
        if (p.output_f32) {
            const uint32_t result = pointwise_fp8_float_bits(encoded, p.format);
            union { uint32_t bits; float value; } converted = {result};
            ((float *)p.z)[output_offset] = converted.value;
        } else {
            ((uint8_t *)p.z)[output_offset] = encoded;
        }
    }
}
