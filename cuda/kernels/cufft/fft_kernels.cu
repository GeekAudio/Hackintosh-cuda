#include "fft32_abi.h"
#include "fft64_abi.h"
#include "fft_embedded_abi.h"
#include "fft_lowp_abi.h"

#include <stdint.h>

static __device__ nvk_cufft_complex complex_add(nvk_cufft_complex left,
                                                nvk_cufft_complex right)
{
    return {left.x + right.x, left.y + right.y};
}

static __device__ nvk_cufft_complex complex_subtract(nvk_cufft_complex left,
                                                     nvk_cufft_complex right)
{
    return {left.x - right.x, left.y - right.y};
}

static __device__ nvk_cufft_complex complex_multiply(nvk_cufft_complex left,
                                                     nvk_cufft_complex right)
{
    return {left.x * right.x - left.y * right.y,
            left.x * right.y + left.y * right.x};
}

static __device__ nvk_cufft_complex conjugate(nvk_cufft_complex value)
{
    return {value.x, -value.y};
}

static __device__ uint32_t reverse_bits(uint32_t value, uint32_t bit_count)
{
    uint32_t result = 0;
    for (uint32_t bit = 0; bit < bit_count; ++bit) {
        result = (result << 1) | (value & 1u);
        value >>= 1;
    }
    return result;
}

extern "C" __global__ void nvk_cufft_bit_reverse(
    const nvk_cufft_complex *input,
    nvk_cufft_complex *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;

    uint32_t bit_count = 0;
    for (uint32_t value = length; value > 1; value >>= 1)
        ++bit_count;

    const uint32_t batch = index / length;
    const uint32_t element = index % length;
    const uint32_t reversed = reverse_bits(element, bit_count);
    output[batch * length + element] =
        input[batch * length + reversed];
}

/* stage is one-based. forward_roots[j] = exp(-2*pi*i*j/length), generated
 * once by the host. The inverse transform conjugates each selected root. */
extern "C" __global__ void nvk_cufft_radix2_stage(
    const nvk_cufft_complex *input,
    nvk_cufft_complex *output,
    const nvk_cufft_complex *forward_roots,
    uint32_t length,
    uint32_t batch_count,
    uint32_t stage,
    uint32_t inverse)
{
    const uint32_t butterfly = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                               (uint32_t)threadIdx.x;
    const uint32_t butterflies_per_batch = length / 2u;
    const uint32_t butterfly_count = butterflies_per_batch * batch_count;
    if (butterfly >= butterfly_count || stage == 0)
        return;

    const uint32_t half_span = 1u << (stage - 1u);
    const uint32_t span = half_span << 1u;
    const uint32_t batch = butterfly / butterflies_per_batch;
    const uint32_t local = butterfly % butterflies_per_batch;
    const uint32_t group = local / half_span;
    const uint32_t offset = local % half_span;
    const uint32_t lower = batch * length + group * span + offset;
    const uint32_t upper = lower + half_span;
    nvk_cufft_complex twiddle = forward_roots[offset * (length / span)];
    if (inverse)
        twiddle = conjugate(twiddle);

    const nvk_cufft_complex left = input[lower];
    const nvk_cufft_complex right = complex_multiply(input[upper], twiddle);
    output[lower] = complex_add(left, right);
    output[upper] = complex_subtract(left, right);
}

/* Small non-power-of-two fallback. One thread computes one output using a
 * host-generated n-element table of forward roots. */
extern "C" __global__ void nvk_cufft_dft_fallback(
    const nvk_cufft_complex *input,
    nvk_cufft_complex *output,
    const nvk_cufft_complex *forward_roots,
    uint32_t length,
    uint32_t batch_count,
    uint32_t inverse)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / length;
    const uint32_t output_index = index % length;
    uint32_t twiddle_index = 0;
    double sum_real = 0.0;
    double sum_imaginary = 0.0;
    const uint32_t input_base = batch * length;
    for (uint32_t input_index = 0; input_index < length; ++input_index) {
        const nvk_cufft_complex value = input[input_base + input_index];
        const nvk_cufft_complex root = forward_roots[twiddle_index];
        const double root_real = (double)root.x;
        const double root_imaginary = inverse ? -(double)root.y : (double)root.y;
        sum_real += (double)value.x * root_real -
                    (double)value.y * root_imaginary;
        sum_imaginary += (double)value.x * root_imaginary +
                         (double)value.y * root_real;

        /* output_index < length, so one subtraction wraps the next index. */
        twiddle_index += output_index;
        if (twiddle_index >= length)
            twiddle_index -= length;
    }
    output[index] = {(float)sum_real, (float)sum_imaginary};
}

extern "C" __global__ void nvk_cufft_expand_real(
    const float *input,
    nvk_cufft_complex *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;
    output[index] = {input[index], 0.0f};
}

extern "C" __global__ void nvk_cufft_pack_hermitian(
    const nvk_cufft_complex *full,
    nvk_cufft_complex *half,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t half_length = length / 2u + 1u;
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = half_length * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / half_length;
    const uint32_t element = index % half_length;
    half[index] = full[batch * length + element];
}

extern "C" __global__ void nvk_cufft_expand_hermitian(
    const nvk_cufft_complex *half,
    nvk_cufft_complex *full,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t half_length = length / 2u + 1u;
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / length;
    const uint32_t element = index % length;
    const uint32_t half_element =
        element <= length / 2u ? element : length - element;
    nvk_cufft_complex value = half[batch * half_length + half_element];
    full[index] = element <= length / 2u ? value : conjugate(value);
}

/* Expand the packed [x][y][z/2+1] rank-3 Hermitian spectrum into [x][y][z].
 * Negative z frequencies also mirror x and y; row-wise expansion alone is
 * incorrect for a multidimensional real transform. */
extern "C" __global__ void nvk_cufft_expand_hermitian3d(
    const nvk_cufft_complex *half,
    nvk_cufft_complex *full,
    uint32_t x_size,
    uint32_t y_size,
    uint32_t z_size,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t plane_size = x_size * y_size;
    const uint32_t volume = plane_size * z_size;
    const uint32_t element_count = volume * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / volume;
    const uint32_t element = index % volume;
    const uint32_t z = element % z_size;
    const uint32_t y = (element / z_size) % y_size;
    const uint32_t x = element / (y_size * z_size);
    const uint32_t half_z = z_size / 2u + 1u;
    if (z < half_z) {
        full[index] = half[batch * plane_size * half_z +
                           (x * y_size + y) * half_z + z];
        return;
    }

    const uint32_t mirrored_x = (x_size - x) % x_size;
    const uint32_t mirrored_y = (y_size - y) % y_size;
    const uint32_t mirrored_z = z_size - z;
    const uint32_t source = batch * plane_size * half_z +
        (mirrored_x * y_size + mirrored_y) * half_z + mirrored_z;
    nvk_cufft_complex value = half[source];
    full[index] = conjugate(value);
}

/* Double-precision counterpart of the packed rank-3 Hermitian expansion. */
extern "C" __global__ void nvk_cufft_expand_hermitian3d_z(
    const nvk_cufft_double_complex *half,
    nvk_cufft_double_complex *full,
    uint32_t x_size,
    uint32_t y_size,
    uint32_t z_size,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t plane_size = x_size * y_size;
    const uint32_t volume = plane_size * z_size;
    const uint32_t element_count = volume * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / volume;
    const uint32_t element = index % volume;
    const uint32_t z = element % z_size;
    const uint32_t y = (element / z_size) % y_size;
    const uint32_t x = element / (y_size * z_size);
    const uint32_t half_z = z_size / 2u + 1u;
    if (z < half_z) {
        full[index] = half[batch * plane_size * half_z +
                           (x * y_size + y) * half_z + z];
        return;
    }

    const uint32_t mirrored_x = (x_size - x) % x_size;
    const uint32_t mirrored_y = (y_size - y) % y_size;
    const uint32_t mirrored_z = z_size - z;
    const uint32_t source = batch * plane_size * half_z +
        (mirrored_x * y_size + mirrored_y) * half_z + mirrored_z;
    nvk_cufft_double_complex value = half[source];
    full[index] = {value.x, -value.y};
}

extern "C" __global__ void nvk_cufft_extract_real(
    const nvk_cufft_complex *input,
    float *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;
    output[index] = input[index].x;
}

static __device__ nvk_cufft_double_complex double_complex_add(
    nvk_cufft_double_complex left,
    nvk_cufft_double_complex right)
{
    return {left.x + right.x, left.y + right.y};
}

static __device__ nvk_cufft_double_complex double_complex_subtract(
    nvk_cufft_double_complex left,
    nvk_cufft_double_complex right)
{
    return {left.x - right.x, left.y - right.y};
}

static __device__ nvk_cufft_double_complex double_complex_multiply(
    nvk_cufft_double_complex left,
    nvk_cufft_double_complex right)
{
    return {left.x * right.x - left.y * right.y,
            left.x * right.y + left.y * right.x};
}

static __device__ nvk_cufft_double_complex double_conjugate(
    nvk_cufft_double_complex value)
{
    return {value.x, -value.y};
}

extern "C" __global__ void nvk_cufft_bit_reverse_z(
    const nvk_cufft_double_complex *input,
    nvk_cufft_double_complex *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;

    uint32_t bit_count = 0;
    for (uint32_t value = length; value > 1; value >>= 1)
        ++bit_count;
    const uint32_t batch = index / length;
    const uint32_t element = index % length;
    const uint32_t reversed = reverse_bits(element, bit_count);
    output[batch * length + element] = input[batch * length + reversed];
}

extern "C" __global__ void nvk_cufft_radix2_stage_z(
    const nvk_cufft_double_complex *input,
    nvk_cufft_double_complex *output,
    const nvk_cufft_double_complex *forward_roots,
    uint32_t length,
    uint32_t batch_count,
    uint32_t stage,
    uint32_t inverse)
{
    const uint32_t butterfly = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                               (uint32_t)threadIdx.x;
    const uint32_t butterflies_per_batch = length / 2u;
    const uint32_t butterfly_count = butterflies_per_batch * batch_count;
    if (butterfly >= butterfly_count || stage == 0)
        return;

    const uint32_t half_span = 1u << (stage - 1u);
    const uint32_t span = half_span << 1u;
    const uint32_t batch = butterfly / butterflies_per_batch;
    const uint32_t local = butterfly % butterflies_per_batch;
    const uint32_t group = local / half_span;
    const uint32_t offset = local % half_span;
    const uint32_t lower = batch * length + group * span + offset;
    const uint32_t upper = lower + half_span;
    nvk_cufft_double_complex twiddle =
        forward_roots[offset * (length / span)];
    if (inverse)
        twiddle = double_conjugate(twiddle);

    const nvk_cufft_double_complex left = input[lower];
    const nvk_cufft_double_complex right =
        double_complex_multiply(input[upper], twiddle);
    output[lower] = double_complex_add(left, right);
    output[upper] = double_complex_subtract(left, right);
}

extern "C" __global__ void nvk_cufft_dft_fallback_z(
    const nvk_cufft_double_complex *input,
    nvk_cufft_double_complex *output,
    const nvk_cufft_double_complex *forward_roots,
    uint32_t length,
    uint32_t batch_count,
    uint32_t inverse)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t element_count = length * batch_count;
    if (index >= element_count)
        return;

    const uint32_t batch = index / length;
    const uint32_t output_index = index % length;
    uint32_t twiddle_index = 0;
    double sum_real = 0.0;
    double sum_imaginary = 0.0;
    const uint32_t input_base = batch * length;
    for (uint32_t input_index = 0; input_index < length; ++input_index) {
        const nvk_cufft_double_complex value = input[input_base + input_index];
        const nvk_cufft_double_complex root = forward_roots[twiddle_index];
        const double root_imaginary = inverse ? -root.y : root.y;
        sum_real += value.x * root.x - value.y * root_imaginary;
        sum_imaginary += value.x * root_imaginary + value.y * root.x;
        twiddle_index += output_index;
        if (twiddle_index >= length)
            twiddle_index -= length;
    }
    output[index] = {sum_real, sum_imaginary};
}

extern "C" __global__ void nvk_cufft_expand_real_z(
    const double *input,
    nvk_cufft_double_complex *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= length * batch_count)
        return;
    output[index] = {input[index], 0.0};
}

extern "C" __global__ void nvk_cufft_pack_hermitian_z(
    const nvk_cufft_double_complex *full,
    nvk_cufft_double_complex *half,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t half_length = length / 2u + 1u;
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= half_length * batch_count)
        return;
    const uint32_t batch = index / half_length;
    const uint32_t element = index % half_length;
    half[index] = full[batch * length + element];
}

extern "C" __global__ void nvk_cufft_expand_hermitian_z(
    const nvk_cufft_double_complex *half,
    nvk_cufft_double_complex *full,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t half_length = length / 2u + 1u;
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= length * batch_count)
        return;
    const uint32_t batch = index / length;
    const uint32_t element = index % length;
    const uint32_t half_element =
        element <= length / 2u ? element : length - element;
    const nvk_cufft_double_complex value =
        half[batch * half_length + half_element];
    full[index] = element <= length / 2u ? value : double_conjugate(value);
}

extern "C" __global__ void nvk_cufft_extract_real_z(
    const nvk_cufft_double_complex *input,
    double *output,
    uint32_t length,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    if (index >= length * batch_count)
        return;
    output[index] = input[index].x;
}

/* Transpose each row-major matrix independently. The output keeps the batch
 * axis first and swaps the two matrix axes, so columns become contiguous for
 * the second one-dimensional FFT pass. */
extern "C" __global__ void nvk_cufft_transpose(
    const nvk_cufft_complex *input,
    nvk_cufft_complex *output,
    uint32_t rows,
    uint32_t columns,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t matrix_size = rows * columns;
    const uint32_t element_count = matrix_size * batch_count;
    if (index >= element_count)
        return;
    const uint32_t batch = index / matrix_size;
    const uint32_t local = index % matrix_size;
    const uint32_t row = local / columns;
    const uint32_t column = local % columns;
    output[batch * matrix_size + column * rows + row] = input[index];
}

extern "C" __global__ void nvk_cufft_transpose_z(
    const nvk_cufft_double_complex *input,
    nvk_cufft_double_complex *output,
    uint32_t rows,
    uint32_t columns,
    uint32_t batch_count)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t matrix_size = rows * columns;
    const uint32_t element_count = matrix_size * batch_count;
    if (index >= element_count)
        return;
    const uint32_t batch = index / matrix_size;
    const uint32_t local = index % matrix_size;
    const uint32_t row = local / columns;
    const uint32_t column = local % columns;
    output[batch * matrix_size + column * rows + row] = input[index];
}

/* Reorder a packed [x,y,z] volume according to output_axis -> input_axis.
 * Rank-3 plans use this to make each transform axis contiguous between the
 * existing batched one-dimensional FFT passes. */
extern "C" __global__ void nvk_cufft_permute3d(
    const nvk_cufft_complex *input,
    nvk_cufft_complex *output,
    uint32_t x,
    uint32_t y,
    uint32_t z,
    uint32_t batch_count,
    uint32_t order0,
    uint32_t order1,
    uint32_t order2)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t volume = x * y * z;
    const uint32_t element_count = volume * batch_count;
    if (index >= element_count)
        return;

    const uint32_t output_x = order0 == 0 ? x : order0 == 1 ? y : z;
    const uint32_t output_y = order1 == 0 ? x : order1 == 1 ? y : z;
    const uint32_t output_z = order2 == 0 ? x : order2 == 1 ? y : z;
    const uint32_t batch = index / volume;
    const uint32_t output_local = index % volume;
    const uint32_t output_coordinate_z = output_local % output_z;
    const uint32_t output_coordinate_y =
        (output_local / output_z) % output_y;
    const uint32_t output_coordinate_x =
        output_local / (output_y * output_z);

    uint32_t input_coordinate[3] = {0, 0, 0};
    input_coordinate[order0] = output_coordinate_x;
    input_coordinate[order1] = output_coordinate_y;
    input_coordinate[order2] = output_coordinate_z;
    const uint32_t input_index = batch * volume +
        (input_coordinate[0] * y + input_coordinate[1]) * z +
        input_coordinate[2];
    output[index] = input[input_index];
}

extern "C" __global__ void nvk_cufft_permute3d_z(
    const nvk_cufft_double_complex *input,
    nvk_cufft_double_complex *output,
    uint32_t x,
    uint32_t y,
    uint32_t z,
    uint32_t batch_count,
    uint32_t order0,
    uint32_t order1,
    uint32_t order2)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t volume = x * y * z;
    const uint32_t element_count = volume * batch_count;
    if (index >= element_count)
        return;

    const uint32_t output_x = order0 == 0 ? x : order0 == 1 ? y : z;
    const uint32_t output_y = order1 == 0 ? x : order1 == 1 ? y : z;
    const uint32_t output_z = order2 == 0 ? x : order2 == 1 ? y : z;
    const uint32_t batch = index / volume;
    const uint32_t output_local = index % volume;
    const uint32_t output_coordinate_z = output_local % output_z;
    const uint32_t output_coordinate_y =
        (output_local / output_z) % output_y;
    const uint32_t output_coordinate_x =
        output_local / (output_y * output_z);

    uint32_t input_coordinate[3] = {0, 0, 0};
    input_coordinate[order0] = output_coordinate_x;
    input_coordinate[order1] = output_coordinate_y;
    input_coordinate[order2] = output_coordinate_z;
    const uint32_t input_index = batch * volume +
        (input_coordinate[0] * y + input_coordinate[1]) * z +
        input_coordinate[2];
    output[index] = input[input_index];
}

/* Checked element-index arithmetic keeps malformed or oversized launch
 * parameters from wrapping into another part of either allocation. */
static __device__ bool nvk_cufft_copy_mul_u64(
    uint64_t left, uint64_t right, uint64_t *result)
{
    if (left != 0 && right > UINT64_MAX / left)
        return false;
    *result = left * right;
    return true;
}

static __device__ bool nvk_cufft_copy_add_u64(
    uint64_t left, uint64_t right, uint64_t *result)
{
    if (right > UINT64_MAX - left)
        return false;
    *result = left + right;
    return true;
}

/* Copy a logical [batch][x][y][z] box between an arbitrary element-strided
 * embedded layout and a dense row-major buffer. Each element is 1, 2, or 4
 * uint32 words; scalar word accesses require only uint32 alignment, not a
 * 16-byte vector alignment. The grid-stride loop and all logical indices are
 * 64-bit so a uint32 batch count cannot wrap the launch index. */
extern "C" __global__ void nvk_cufft_copy_embedded(
    const nvk_cufft_copy_embedded_params params)
{
    if (params.nx == 0 || params.ny == 0 || params.nz == 0 ||
        params.count == 0 ||
        (params.words != 1 && params.words != 2 && params.words != 4) ||
        params.to_dense > 1)
        return;

    uint64_t plane_size;
    uint64_t volume;
    uint64_t total;
    if (!nvk_cufft_copy_mul_u64(params.ny, params.nz, &plane_size) ||
        !nvk_cufft_copy_mul_u64(params.nx, plane_size, &volume) ||
        !nvk_cufft_copy_mul_u64(params.count, volume, &total))
        return;

    const uint64_t first = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                           (uint64_t)threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    if (step == 0)
        return;

    const uint32_t *embedded =
        (const uint32_t *)(uintptr_t)params.embedded;
    const uint32_t *dense = (const uint32_t *)(uintptr_t)params.dense;
    for (uint64_t dense_element = first; dense_element < total;) {
        const uint64_t batch = dense_element / volume;
        const uint64_t local = dense_element % volume;
        const uint64_t x = local / plane_size;
        const uint64_t y = (local / params.nz) % params.ny;
        const uint64_t z = local % params.nz;

        uint64_t embedded_element;
        uint64_t term;
        if (!nvk_cufft_copy_mul_u64(batch, params.batch_distance,
                                     &embedded_element) ||
            !nvk_cufft_copy_mul_u64(x, params.x_stride, &term) ||
            !nvk_cufft_copy_add_u64(embedded_element, term,
                                     &embedded_element) ||
            !nvk_cufft_copy_mul_u64(y, params.y_stride, &term) ||
            !nvk_cufft_copy_add_u64(embedded_element, term,
                                     &embedded_element) ||
            !nvk_cufft_copy_mul_u64(z, params.z_stride, &term) ||
            !nvk_cufft_copy_add_u64(embedded_element, term,
                                     &embedded_element)) {
            if (total - dense_element <= step)
                break;
            dense_element += step;
            continue;
        }

        uint64_t embedded_word;
        uint64_t dense_word;
        if (!nvk_cufft_copy_mul_u64(embedded_element, params.words,
                                     &embedded_word) ||
            !nvk_cufft_copy_mul_u64(dense_element, params.words,
                                     &dense_word)) {
            if (total - dense_element <= step)
                break;
            dense_element += step;
            continue;
        }

        const uint32_t *source = params.to_dense ? embedded : dense;
        uint32_t *destination = params.to_dense
            ? (uint32_t *)(uintptr_t)params.dense
            : (uint32_t *)(uintptr_t)params.embedded;
        const uint64_t source_word = params.to_dense ? embedded_word : dense_word;
        const uint64_t destination_word = params.to_dense ? dense_word : embedded_word;
        for (uint32_t word = 0; word < params.words; ++word) {
            uint64_t source_index;
            uint64_t destination_index;
            if (!nvk_cufft_copy_add_u64(source_word, word, &source_index) ||
                !nvk_cufft_copy_add_u64(destination_word, word,
                                         &destination_index))
                break;
            destination[destination_index] = source[source_index];
        }

        if (total - dense_element <= step)
            break;
        dense_element += step;
    }
}

static __device__ float nvk_cufft_half_to_float(uint16_t value)
{
    float converted;
    asm("cvt.f32.f16 %0, %1;" : "=f"(converted) : "h"(value));
    return converted;
}

static __device__ uint16_t nvk_cufft_float_to_half(float value)
{
    uint16_t converted;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(converted) : "f"(value));
    return converted;
}

static __device__ float nvk_cufft_bfloat16_to_float(uint16_t value)
{
    union {
        uint32_t bits;
        float value;
    } converted = {(uint32_t)value << 16};
    return converted.value;
}

static __device__ uint16_t nvk_cufft_float_to_bfloat16(float value)
{
    union {
        uint32_t bits;
        float value;
    } source = {0};
    source.value = value;

    const uint32_t exponent = source.bits & 0x7f800000u;
    const uint32_t fraction = source.bits & 0x007fffffu;
    if (exponent == 0x7f800000u && fraction != 0) {
        uint32_t payload = source.bits >> 16;
        payload |= 0x0040u;
        return (uint16_t)payload;
    }

    const uint32_t round_to_even = 0x7fffu + ((source.bits >> 16) & 1u);
    return (uint16_t)((source.bits + round_to_even) >> 16);
}

static __device__ float nvk_cufft_decode_lowp(uint16_t value,
                                              uint32_t lowp_type)
{
    return lowp_type == NVK_CUFFT_LOWP_TYPE_FP16
        ? nvk_cufft_half_to_float(value)
        : nvk_cufft_bfloat16_to_float(value);
}

static __device__ uint16_t nvk_cufft_encode_lowp(float value,
                                                 uint32_t lowp_type)
{
    return lowp_type == NVK_CUFFT_LOWP_TYPE_FP16
        ? nvk_cufft_float_to_half(value)
        : nvk_cufft_float_to_bfloat16(value);
}

static __device__ void nvk_cufft_lowp_copy(
    const nvk_cufft_lowp_convert_params params, bool gather)
{
    if (params.src == 0 || params.dst == 0 || params.batch_count == 0 ||
        params.src_nx == 0 || params.src_ny == 0 || params.src_nz == 0 ||
        params.src_nx != params.dst_nx ||
        params.src_ny != params.dst_ny ||
        params.src_nz != params.dst_nz ||
        (params.lowp_type != NVK_CUFFT_LOWP_TYPE_FP16 &&
         params.lowp_type != NVK_CUFFT_LOWP_TYPE_BF16) ||
        (params.src_components != 1 && params.src_components != 2) ||
        params.src_components != params.dst_components ||
        params.reserved[0] != 0 || params.reserved[1] != 0)
        return;

    uint64_t plane_size;
    uint64_t volume;
    uint64_t total;
    if (!nvk_cufft_copy_mul_u64(params.src_ny, params.src_nz, &plane_size) ||
        !nvk_cufft_copy_mul_u64(params.src_nx, plane_size, &volume) ||
        !nvk_cufft_copy_mul_u64(params.batch_count, volume, &total))
        return;

    const uint64_t first = (uint64_t)blockIdx.x * (uint64_t)blockDim.x +
                           (uint64_t)threadIdx.x;
    const uint64_t step = (uint64_t)gridDim.x * (uint64_t)blockDim.x;
    if (step == 0)
        return;

    const uint16_t *src_lowp = (const uint16_t *)(uintptr_t)params.src;
    uint16_t *dst_lowp = (uint16_t *)(uintptr_t)params.dst;
    const float *src_float = (const float *)(uintptr_t)params.src;
    float *dst_float = (float *)(uintptr_t)params.dst;
    const uint32_t components = params.src_components;

    for (uint64_t element = first; element < total;) {
        const uint64_t batch = element / volume;
        const uint64_t local = element % volume;
        const uint64_t x = local / plane_size;
        const uint64_t y = (local / params.src_nz) % params.src_ny;
        const uint64_t z = local % params.src_nz;

        uint64_t src_element;
        uint64_t dst_element;
        uint64_t term;
        if (!nvk_cufft_copy_mul_u64(batch, params.src_batch_distance,
                                     &src_element) ||
            !nvk_cufft_copy_mul_u64(x, params.src_x_stride, &term) ||
            !nvk_cufft_copy_add_u64(src_element, term, &src_element) ||
            !nvk_cufft_copy_mul_u64(y, params.src_y_stride, &term) ||
            !nvk_cufft_copy_add_u64(src_element, term, &src_element) ||
            !nvk_cufft_copy_mul_u64(z, params.src_z_stride, &term) ||
            !nvk_cufft_copy_add_u64(src_element, term, &src_element) ||
            !nvk_cufft_copy_mul_u64(batch, params.dst_batch_distance,
                                     &dst_element) ||
            !nvk_cufft_copy_mul_u64(x, params.dst_x_stride, &term) ||
            !nvk_cufft_copy_add_u64(dst_element, term, &dst_element) ||
            !nvk_cufft_copy_mul_u64(y, params.dst_y_stride, &term) ||
            !nvk_cufft_copy_add_u64(dst_element, term, &dst_element) ||
            !nvk_cufft_copy_mul_u64(z, params.dst_z_stride, &term) ||
            !nvk_cufft_copy_add_u64(dst_element, term, &dst_element)) {
            if (total - element <= step)
                break;
            element += step;
            continue;
        }

        uint64_t src_component;
        uint64_t dst_component;
        if (!nvk_cufft_copy_mul_u64(src_element, components, &src_component) ||
            !nvk_cufft_copy_mul_u64(dst_element, components, &dst_component)) {
            if (total - element <= step)
                break;
            element += step;
            continue;
        }

        for (uint32_t component = 0; component < components; ++component) {
            uint64_t src_index;
            uint64_t dst_index;
            if (!nvk_cufft_copy_add_u64(src_component, component, &src_index) ||
                !nvk_cufft_copy_add_u64(dst_component, component, &dst_index))
                break;
            if (gather) {
                dst_float[dst_index] = nvk_cufft_decode_lowp(
                    src_lowp[src_index], params.lowp_type);
            } else {
                dst_lowp[dst_index] = nvk_cufft_encode_lowp(
                    src_float[src_index], params.lowp_type);
            }
        }

        if (total - element <= step)
            break;
        element += step;
    }
}

extern "C" __global__ void nvk_cufft_gather_lowp(
    const nvk_cufft_lowp_convert_params params)
{
    nvk_cufft_lowp_copy(params, true);
}

extern "C" __global__ void nvk_cufft_scatter_lowp(
    const nvk_cufft_lowp_convert_params params)
{
    nvk_cufft_lowp_copy(params, false);
}

// Bluestein's chirp tables are immutable across executions of a plan.
// Conjugate the forward chirp and the reversed spectrum for inverse DFTs.
template <typename Complex, typename Real>
static __device__ void bluestein_stage(
    const Complex *input, Complex *output, const Complex *tables,
    uint32_t length, uint32_t padded, uint32_t batch,
    uint32_t inverse, uint32_t phase)
{
    const uint32_t index = (uint32_t)blockIdx.x * (uint32_t)blockDim.x +
                           (uint32_t)threadIdx.x;
    const uint32_t width = phase == 2u ? length : padded;
    if (index >= width * batch)
        return;
    const uint32_t row = index / width;
    const uint32_t column = index % width;
    Complex sample, factor;
    if (phase == 0u) {
        if (column >= length) {
            output[index] = {};
            return;
        }
        sample = input[row * length + column];
        factor = tables[column];
    } else if (phase == 1u) {
        const uint32_t bin = inverse ? (padded - column) % padded : column;
        sample = input[index];
        factor = tables[length + bin];
    } else {
        sample = input[row * padded + column];
        factor = tables[column];
        const Real scale = (Real)1 / (Real)padded;
        sample.x *= scale;
        sample.y *= scale;
    }
    if (inverse)
        factor.y = -factor.y;
    output[index] = {
        sample.x * factor.x - sample.y * factor.y,
        sample.x * factor.y + sample.y * factor.x,
    };
}

extern "C" __global__ void nvk_cufft_bluestein(
    const nvk_cufft_complex *input, nvk_cufft_complex *output,
    const nvk_cufft_complex *tables, uint32_t length, uint32_t padded,
    uint32_t batch, uint32_t inverse, uint32_t phase)
{
    bluestein_stage<nvk_cufft_complex, float>(
        input, output, tables, length, padded, batch, inverse, phase);
}

extern "C" __global__ void nvk_cufft_bluestein_z(
    const nvk_cufft_double_complex *input, nvk_cufft_double_complex *output,
    const nvk_cufft_double_complex *tables, uint32_t length, uint32_t padded,
    uint32_t batch, uint32_t inverse, uint32_t phase)
{
    bluestein_stage<nvk_cufft_double_complex, double>(
        input, output, tables, length, padded, batch, inverse, phase);
}
