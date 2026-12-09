#include "cufft_estimate_internal.h"

#include "cufft_rank3_internal.h"

#include <limits.h>
#include <string.h>

#define CUFFT_MAX_FALLBACK_LENGTH 512

static bool is_double_precision(cufftType type)
{
    return type == CUFFT_Z2Z || type == CUFFT_D2Z || type == CUFFT_Z2D;
}

static bool is_complex_type(cufftType type)
{
    return type == CUFFT_C2C || type == CUFFT_Z2Z;
}

static bool is_real_type(cufftType type)
{
    return type == CUFFT_R2C || type == CUFFT_C2R ||
           type == CUFFT_D2Z || type == CUFFT_Z2D;
}

static bool is_real_forward(cufftType type)
{
    return type == CUFFT_R2C || type == CUFFT_D2Z;
}

static bool is_real_inverse(cufftType type)
{
    return type == CUFFT_C2R || type == CUFFT_Z2D;
}

static bool is_supported_type(cufftType type)
{
    return is_complex_type(type) || is_real_type(type);
}

uint32_t nvk_cufft_bluestein_length(int length)
{
    const uint32_t n = (uint32_t)length;
    if (length <= CUFFT_MAX_FALLBACK_LENGTH || (n & (n - 1u)) == 0)
        return 0;
    const uint64_t required = 2ull * n - 1u;
    uint64_t padded = 1;
    while (padded < required)
        padded <<= 1;
    return padded <= INT_MAX ? (uint32_t)padded : 0;
}

bool nvk_cufft_valid_length(int length)
{
    if (length <= 0)
        return false;
    const uint32_t value = (uint32_t)length;
    return (value & (value - 1u)) == 0 ||
           value <= CUFFT_MAX_FALLBACK_LENGTH ||
           nvk_cufft_bluestein_length(length) != 0;
}

cufftResult nvk_cufft_checked_transform_geometry(
    int length, int batch, bool double_precision,
    uint32_t *elements_out, size_t *complex_bytes_out,
    size_t *real_bytes_out)
{
    if (!elements_out || !complex_bytes_out || !real_bytes_out)
        return CUFFT_INVALID_VALUE;
    *elements_out = 0;
    *complex_bytes_out = 0;
    *real_bytes_out = 0;
    if (length <= 0 || batch <= 0 || !nvk_cufft_valid_length(length))
        return CUFFT_INVALID_SIZE;

    const uint64_t elements = (uint64_t)(unsigned int)length *
                              (uint64_t)(unsigned int)batch;
    const size_t complex_element_bytes = double_precision
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    const size_t real_element_bytes = double_precision
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    if (elements > UINT32_MAX ||
        elements > SIZE_MAX / complex_element_bytes ||
        elements > SIZE_MAX / real_element_bytes)
        return CUFFT_INVALID_SIZE;
    *elements_out = (uint32_t)elements;
    *complex_bytes_out = (size_t)elements * complex_element_bytes;
    *real_bytes_out = (size_t)elements * real_element_bytes;
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_rank2_geometry(
    const int dimensions[2], int batch, bool double_precision,
    struct nvk_cufft_estimate_geometry *geometry)
{
    if (!geometry)
        return CUFFT_INVALID_VALUE;
    memset(geometry, 0, sizeof(*geometry));
    if (!dimensions)
        return CUFFT_INVALID_VALUE;
    const int nx = dimensions[0];
    const int ny = dimensions[1];
    if (!nvk_cufft_valid_length(nx) || !nvk_cufft_valid_length(ny))
        return CUFFT_INVALID_SIZE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;

    const uint64_t matrix_elements = (uint64_t)(unsigned int)nx *
                                    (uint64_t)(unsigned int)ny;
    if (matrix_elements > UINT32_MAX / (uint64_t)(unsigned int)batch)
        return CUFFT_INVALID_SIZE;
    const uint64_t elements = matrix_elements * (uint64_t)(unsigned int)batch;
    const uint64_t row_batch = (uint64_t)(unsigned int)nx *
                               (uint64_t)(unsigned int)batch;
    const uint64_t column_batch = (uint64_t)(unsigned int)ny *
                                  (uint64_t)(unsigned int)batch;
    if (elements > UINT32_MAX || row_batch > INT_MAX ||
        column_batch > INT_MAX)
        return CUFFT_INVALID_SIZE;

    uint32_t checked_elements = 0;
    cufftResult status = nvk_cufft_checked_transform_geometry(
        nx, (int)column_batch, double_precision, &checked_elements,
        &geometry->complex_bytes, &geometry->real_bytes);
    if (status != CUFFT_SUCCESS || checked_elements != elements) {
        memset(geometry, 0, sizeof(*geometry));
        return status != CUFFT_SUCCESS ? status : CUFFT_INVALID_SIZE;
    }
    geometry->dimensions[0] = nx;
    geometry->dimensions[1] = ny;
    geometry->axis_batches[0] = (int)column_batch;
    geometry->axis_batches[1] = (int)row_batch;
    geometry->elements = (uint32_t)elements;
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_work_area_size(
    int rank, const int dimensions[3], cufftType type,
    size_t complex_bytes, size_t real_bytes, size_t *work_area_bytes,
    size_t *fft_buffer_bytes)
{
    if (!work_area_bytes)
        return CUFFT_INVALID_VALUE;
    *work_area_bytes = 0;
    if (fft_buffer_bytes)
        *fft_buffer_bytes = 0;
    if (!dimensions || rank < 1 || rank > 3)
        return CUFFT_INVALID_VALUE;
    const bool unit_complex = is_complex_type(type) &&
        ((rank == 1 && dimensions[0] == 1) ||
         (rank == 2 && dimensions[0] == 1 && dimensions[1] == 1) ||
         (rank == 3 && dimensions[0] == 1 && dimensions[1] == 1 &&
          dimensions[2] == 1));
    if (unit_complex)
        return CUFFT_SUCCESS;

    const size_t element_bytes = is_double_precision(type)
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    const size_t elements = complex_bytes / element_bytes;
    size_t fft_elements = elements;
    for (int axis = 0; axis < rank; ++axis) {
        const int length = dimensions[axis];
        if (!nvk_cufft_valid_length(length))
            return CUFFT_INVALID_SIZE;
        const uint32_t padded = nvk_cufft_bluestein_length(length);
        if (padded == 0)
            continue;
        const size_t batches = elements / (size_t)length;
        if (batches > UINT32_MAX / padded)
            return CUFFT_INVALID_SIZE;
        const size_t expanded = batches * padded;
        if (expanded > fft_elements)
            fft_elements = expanded;
    }
    if (fft_elements > SIZE_MAX / element_bytes)
        return CUFFT_INVALID_SIZE;
    const size_t fft_bytes = fft_elements * element_bytes;
    const size_t permutation_bytes = rank > 1 ? complex_bytes : 0;
    if (fft_bytes > (SIZE_MAX - permutation_bytes) / 2u)
        return CUFFT_INVALID_SIZE;
    size_t bytes = 2u * fft_bytes + permutation_bytes;
    if (is_real_type(type)) {
        if (real_bytes > SIZE_MAX - bytes)
            return CUFFT_INVALID_SIZE;
        bytes += real_bytes;
    }
    *work_area_bytes = bytes;
    if (fft_buffer_bytes)
        *fft_buffer_bytes = fft_bytes;
    return CUFFT_SUCCESS;
}

static bool layout_span_elements(int batch, int distance, int count,
                                 int stride, uint64_t *span_out)
{
    if (batch <= 0 || distance <= 0 || count <= 0 || stride <= 0)
        return false;
    const uint64_t row_span = (uint64_t)(unsigned int)(count - 1) *
                              (uint64_t)(unsigned int)stride + 1u;
    if (batch > 1 && (uint64_t)(unsigned int)distance < row_span)
        return false;
    const uint64_t last_batch = (uint64_t)(unsigned int)(batch - 1) *
                                (uint64_t)(unsigned int)distance;
    if (last_batch > UINT64_MAX - row_span)
        return false;
    *span_out = last_batch + row_span;
    return true;
}

static cufftResult validate_rank1_layout(
    int length, int batch, cufftType type, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance)
{
    if (!input_embed || !output_embed)
        return CUFFT_SUCCESS;
    const int half = length / 2 + 1;
    const int input_count = is_real_inverse(type) ? half : length;
    const int output_count = is_real_forward(type) ? half : length;
    if (input_embed[0] < input_count || output_embed[0] < output_count)
        return CUFFT_INVALID_SIZE;

    uint64_t input_span = 0, output_span = 0;
    if (!layout_span_elements(batch, input_distance, input_count,
                              input_stride, &input_span) ||
        !layout_span_elements(batch, output_distance, output_count,
                              output_stride, &output_span))
        return CUFFT_INVALID_SIZE;
    const bool double_precision = is_double_precision(type);
    const size_t complex_element_bytes = double_precision
        ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
    const size_t real_element_bytes = double_precision
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    const size_t input_element_bytes = is_real_inverse(type)
        ? complex_element_bytes
        : (is_real_forward(type) ? real_element_bytes : complex_element_bytes);
    const size_t output_element_bytes = is_real_forward(type)
        ? complex_element_bytes
        : (is_real_inverse(type) ? real_element_bytes : complex_element_bytes);
    if (input_span > SIZE_MAX / input_element_bytes ||
        output_span > SIZE_MAX / output_element_bytes)
        return CUFFT_INVALID_SIZE;
    return CUFFT_SUCCESS;
}

static bool add_extent(uint64_t *offset, uint64_t stride, uint64_t count)
{
    if (count && stride > (UINT64_MAX - *offset) / count)
        return false;
    *offset += stride * count;
    return true;
}

static uint64_t greatest_common_divisor(uint64_t left, uint64_t right)
{
    while (right) {
        const uint64_t remainder = left % right;
        left = right;
        right = remainder;
    }
    return left;
}

static cufftResult embedded_layout(
    int rank, const int *dimensions, const int *embed,
    int stride, int distance, int batch, size_t element_bytes,
    bool output, struct nvk_cufft_embedded_layout *layout)
{
    if (!dimensions || !embed || !layout || (rank != 2 && rank != 3) ||
        !element_bytes || stride <= 0 || distance <= 0)
        return CUFFT_INVALID_VALUE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;
    for (int axis = 0; axis < rank; ++axis) {
        if (embed[axis] <= 0)
            return CUFFT_INVALID_VALUE;
        if (embed[axis] < dimensions[axis])
            return CUFFT_INVALID_SIZE;
    }

    const uint64_t nx = rank == 3 ? (uint64_t)dimensions[0] : 1u;
    const uint64_t ny = (uint64_t)dimensions[rank - 2];
    const uint64_t nz = (uint64_t)dimensions[rank - 1];
    const uint64_t z_stride = (uint64_t)stride;
    const uint64_t y_stride = (uint64_t)embed[rank - 1] * z_stride;
    const uint64_t batch_distance = (uint64_t)distance;
    uint64_t x_stride = 0;
    if (nx > 1 && !add_extent(&x_stride, y_stride, (uint64_t)embed[1]))
        return CUFFT_INVALID_SIZE;
    uint64_t row_span = 1;
    if (!add_extent(&row_span, x_stride, nx - 1) ||
        !add_extent(&row_span, y_stride, ny - 1) ||
        !add_extent(&row_span, z_stride, nz - 1))
        return CUFFT_INVALID_SIZE;
    if (output && batch > 1) {
        /* Distinct stride residues cannot alias. For equal residues, demand
         * disjoint spans so separate batches cannot write the same element. */
        const uint64_t period = z_stride /
            greatest_common_divisor(z_stride, batch_distance);
        if (period < (uint64_t)batch && period * batch_distance < row_span)
            return CUFFT_NOT_SUPPORTED;
    }
    uint64_t span = row_span;
    if (!add_extent(&span, batch_distance, (uint64_t)(batch - 1)) ||
        span > SIZE_MAX / element_bytes)
        return CUFFT_INVALID_SIZE;
    *layout = (struct nvk_cufft_embedded_layout){
        .x_stride = x_stride,
        .y_stride = y_stride,
        .z_stride = z_stride,
        .batch_distance = batch_distance,
        .span_bytes = (size_t)span * element_bytes,
        .nx = (uint32_t)nx,
        .ny = (uint32_t)ny,
        .nz = (uint32_t)nz,
        .packed = (nz == 1 || z_stride == 1) &&
                  (ny == 1 || y_stride == nz) &&
                  (nx == 1 || x_stride == ny * nz) &&
                  (batch == 1 || batch_distance == row_span),
    };
    return CUFFT_SUCCESS;
}

cufftResult nvk_cufft_plan_embedded_layouts(
    int rank, const int *dimensions, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance, cufftType type, int batch,
    struct nvk_cufft_embedded_layout *input,
    struct nvk_cufft_embedded_layout *output)
{
    if (rank != 2 && rank != 3)
        return CUFFT_INVALID_VALUE;
    if (!is_supported_type(type))
        return CUFFT_INVALID_TYPE;

    int input_shape[3] = {0}, output_shape[3] = {0};
    for (int axis = 0; axis < rank; ++axis) {
        if (!nvk_cufft_valid_length(dimensions[axis]))
            return CUFFT_INVALID_SIZE;
        input_shape[axis] = dimensions[axis];
        output_shape[axis] = dimensions[axis];
    }
    const size_t real_bytes = is_double_precision(type)
        ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
    size_t input_bytes = 2 * real_bytes, output_bytes = 2 * real_bytes;
    if (is_real_forward(type)) {
        output_shape[rank - 1] = dimensions[rank - 1] / 2 + 1;
        input_bytes = real_bytes;
    } else if (is_real_inverse(type)) {
        input_shape[rank - 1] = dimensions[rank - 1] / 2 + 1;
        output_bytes = real_bytes;
    }

    cufftResult status = embedded_layout(rank, input_shape, input_embed,
        input_stride, input_distance, batch, input_bytes, false, input);
    if (status != CUFFT_SUCCESS)
        return status;
    return embedded_layout(rank, output_shape, output_embed, output_stride,
        output_distance, batch, output_bytes, true, output);
}

cufftResult nvk_cufft_estimate_many(
    int rank, const int *dimensions, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance, cufftType type, int batch,
    size_t *work_area_bytes)
{
    if (!work_area_bytes)
        return CUFFT_INVALID_VALUE;
    *work_area_bytes = 0;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!dimensions)
        return CUFFT_INVALID_VALUE;
    if (!is_supported_type(type))
        return CUFFT_INVALID_TYPE;

    struct nvk_cufft_estimate_geometry geometry;
    memset(&geometry, 0, sizeof(geometry));
    cufftResult status;
    if (rank >= 2 && input_embed && output_embed) {
        struct nvk_cufft_embedded_layout input, output;
        status = nvk_cufft_plan_embedded_layouts(rank, dimensions,
            input_embed, input_stride, input_distance,
            output_embed, output_stride, output_distance, type, batch,
            &input, &output);
        if (status != CUFFT_SUCCESS)
            return status;
    }
    if (rank == 1) {
        geometry.dimensions[0] = dimensions[0];
        status = nvk_cufft_checked_transform_geometry(
            dimensions[0], batch, is_double_precision(type),
            &geometry.elements, &geometry.complex_bytes,
            &geometry.real_bytes);
        if (status != CUFFT_SUCCESS)
            return status;
        status = validate_rank1_layout(
            dimensions[0], batch, type, input_embed, input_stride,
            input_distance, output_embed, output_stride, output_distance);
        if (status != CUFFT_SUCCESS)
            return status;
    } else if (rank == 2) {
        status = nvk_cufft_rank2_geometry(
            dimensions, batch, is_double_precision(type), &geometry);
        if (status != CUFFT_SUCCESS)
            return status;
    } else {
        struct nvk_cufft_rank3_geometry rank3;
        const size_t element_bytes = is_double_precision(type)
            ? sizeof(cufftDoubleComplex) : sizeof(cufftComplex);
        status = nvk_cufft_rank3_geometry(
            dimensions, batch, element_bytes, &rank3);
        if (status != CUFFT_SUCCESS)
            return status;
        memcpy(geometry.dimensions, rank3.dimensions,
               sizeof(rank3.dimensions));
        geometry.elements = rank3.elements;
        geometry.complex_bytes = rank3.complex_bytes;
        if (is_real_type(type)) {
            const size_t real_element_bytes = is_double_precision(type)
                ? sizeof(cufftDoubleReal) : sizeof(cufftReal);
            if ((size_t)geometry.elements > SIZE_MAX / real_element_bytes)
                return CUFFT_INVALID_SIZE;
            geometry.real_bytes =
                (size_t)geometry.elements * real_element_bytes;
        }
        return nvk_cufft_work_area_size(
            rank, geometry.dimensions, type, geometry.complex_bytes,
            geometry.real_bytes, work_area_bytes, NULL);
    }

    return nvk_cufft_work_area_size(
        rank, geometry.dimensions, type, geometry.complex_bytes,
        geometry.real_bytes, work_area_bytes, NULL);
}

cufftResult nvk_cufft_estimate_lowp_stage(
    int rank, const int *dimensions, const int *input_embed,
    int input_stride, int input_distance, const int *output_embed,
    int output_stride, int output_distance, cufftType type, int batch,
    size_t *stage_bytes)
{
    if (!stage_bytes)
        return CUFFT_INVALID_VALUE;
    *stage_bytes = 0;
    if (rank <= 0)
        return CUFFT_INVALID_VALUE;
    if (rank > 3)
        return CUFFT_NOT_SUPPORTED;
    if (!dimensions)
        return CUFFT_INVALID_VALUE;
    if (!is_supported_type(type))
        return CUFFT_INVALID_TYPE;
    if (batch <= 0)
        return CUFFT_INVALID_SIZE;

    if (rank < 2)
        return CUFFT_SUCCESS;

    if (is_real_type(type)) {
        size_t elements = (size_t)batch;
        for (int axis = 0; axis < rank; ++axis) {
            if (dimensions[axis] <= 0 ||
                elements > SIZE_MAX / (size_t)dimensions[axis])
                return CUFFT_INVALID_SIZE;
            elements *= (size_t)dimensions[axis];
        }
        const size_t last = (size_t)dimensions[rank - 1];
        const size_t packed_per_row = last / 2u + 1u;
        if (!last || elements % last)
            return CUFFT_INVALID_SIZE;
        const size_t rows = elements / last;
        if (rows > SIZE_MAX / packed_per_row ||
            rows * packed_per_row > SIZE_MAX / sizeof(cufftComplex))
            return CUFFT_INVALID_SIZE;
        *stage_bytes = rows * packed_per_row * sizeof(cufftComplex);
        return CUFFT_SUCCESS;
    }

    if (type != CUFFT_C2C || !input_embed || !output_embed)
        return CUFFT_SUCCESS;

    bool unit_transform = true;
    size_t elements = (size_t)batch;
    for (int axis = 0; axis < rank; ++axis) {
        if (dimensions[axis] <= 0 ||
            elements > SIZE_MAX / (size_t)dimensions[axis])
            return CUFFT_INVALID_SIZE;
        unit_transform = unit_transform && dimensions[axis] == 1;
        elements *= (size_t)dimensions[axis];
    }
    if (!unit_transform)
        return CUFFT_SUCCESS;

    struct nvk_cufft_embedded_layout input, output;
    cufftResult status = nvk_cufft_plan_embedded_layouts(
        rank, dimensions, input_embed, input_stride, input_distance,
        output_embed, output_stride, output_distance, type, batch,
        &input, &output);
    if (status != CUFFT_SUCCESS)
        return status;
    if (input.packed && output.packed)
        return CUFFT_SUCCESS;
    if (elements > SIZE_MAX / 4u)
        return CUFFT_INVALID_SIZE;
    *stage_bytes = elements * 4u;
    return CUFFT_SUCCESS;
}
