#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr size_t kGuardBytes = 64;
constexpr uint8_t kGuardByte = 0xa5;
constexpr uint8_t kSentinelByte = 0x5a;

enum class Format { f32, f64, fp16, bf16 };
enum class Transform { c2c, r2c, c2r };

struct XtCase {
    const char *name;
    Format format;
    Transform transform;
    cudaDataType input_type;
    cudaDataType output_type;
    cudaDataType execution_type;
};

constexpr std::array<XtCase, 12> kCases{{
    {"C2C-F32", Format::f32, Transform::c2c, CUDA_C_32F, CUDA_C_32F, CUDA_C_32F},
    {"R2C-F32", Format::f32, Transform::r2c, CUDA_R_32F, CUDA_C_32F, CUDA_C_32F},
    {"C2R-F32", Format::f32, Transform::c2r, CUDA_C_32F, CUDA_R_32F, CUDA_C_32F},
    {"C2C-F64", Format::f64, Transform::c2c, CUDA_C_64F, CUDA_C_64F, CUDA_C_64F},
    {"R2C-F64", Format::f64, Transform::r2c, CUDA_R_64F, CUDA_C_64F, CUDA_C_64F},
    {"C2R-F64", Format::f64, Transform::c2r, CUDA_C_64F, CUDA_R_64F, CUDA_C_64F},
    {"C2C-FP16", Format::fp16, Transform::c2c, CUDA_C_16F, CUDA_C_16F, CUDA_C_16F},
    {"R2C-FP16", Format::fp16, Transform::r2c, CUDA_R_16F, CUDA_C_16F, CUDA_C_16F},
    {"C2R-FP16", Format::fp16, Transform::c2r, CUDA_C_16F, CUDA_R_16F, CUDA_C_16F},
    {"C2C-BF16", Format::bf16, Transform::c2c, CUDA_C_16BF, CUDA_C_16BF, CUDA_C_16BF},
    {"R2C-BF16", Format::bf16, Transform::r2c, CUDA_R_16BF, CUDA_C_16BF, CUDA_C_16BF},
    {"C2R-BF16", Format::bf16, Transform::c2r, CUDA_C_16BF, CUDA_R_16BF, CUDA_C_16BF},
}};

using XtGetSizeManySignature = cufftResult (*)(
    cufftHandle, int, long long int *, long long int *, long long int,
    long long int, cudaDataType, long long int *, long long int,
    long long int, cudaDataType, long long int, size_t *, cudaDataType);
static_assert(std::is_same<decltype(&cufftXtGetSizeMany),
                           XtGetSizeManySignature>::value,
              "cuFFT XtGetSizeMany must match the CUDA 12.9 public ABI");

void require(bool condition, const std::string &message)
{
    if (!condition)
        throw std::runtime_error(message);
}

void check_cuda(cudaError_t status, const char *operation)
{
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " +
                                 cudaGetErrorString(status));
}

void check_cufft(cufftResult status, const char *operation)
{
    if (status != CUFFT_SUCCESS)
        throw std::runtime_error(std::string(operation) +
                                 " returned cuFFT status " +
                                 std::to_string(static_cast<int>(status)));
}

class Plan {
public:
    Plan()
    {
        check_cufft(cufftCreate(&handle_), "cufftCreate");
        check_cufft(cufftSetAutoAllocation(handle_, 0),
                    "cufftSetAutoAllocation");
    }

    ~Plan()
    {
        if (handle_)
            (void)cufftDestroy(handle_);
    }

    Plan(const Plan &) = delete;
    Plan &operator=(const Plan &) = delete;
    cufftHandle get() const { return handle_; }

private:
    cufftHandle handle_ = 0;
};

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes)
    {
        require(bytes_ > 0, "zero-byte device allocation");
        check_cuda(cudaMalloc(&data_, bytes_), "cudaMalloc");
    }

    ~DeviceBuffer()
    {
        if (data_)
            (void)cudaFree(data_);
    }

    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    void *data() const { return data_; }
    size_t size() const { return bytes_; }

private:
    void *data_ = nullptr;
    size_t bytes_ = 0;
};

class Stream {
public:
    Stream()
    {
        check_cuda(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking),
                   "cudaStreamCreateWithFlags");
    }
    ~Stream()
    {
        if (stream_)
            (void)cudaStreamDestroy(stream_);
    }
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    cudaStream_t get() const { return stream_; }

private:
    cudaStream_t stream_ = nullptr;
};

size_t scalar_bytes(Format format)
{
    return format == Format::f64 ? sizeof(double)
        : (format == Format::f32 ? sizeof(float) : sizeof(uint16_t));
}

size_t element_bytes(Format format, bool complex)
{
    return scalar_bytes(format) * (complex ? 2u : 1u);
}

uint16_t float_to_bf16(float value)
{
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>(bits >> 16);
}

void store_scalar(uint8_t *payload, size_t index, Format format, double value)
{
    uint8_t *address = payload + index * scalar_bytes(format);
    switch (format) {
    case Format::f32: {
        const float narrowed = static_cast<float>(value);
        std::memcpy(address, &narrowed, sizeof(narrowed));
        return;
    }
    case Format::f64:
        std::memcpy(address, &value, sizeof(value));
        return;
    case Format::fp16: {
        const _Float16 narrowed = static_cast<_Float16>(value);
        std::memcpy(address, &narrowed, sizeof(narrowed));
        return;
    }
    case Format::bf16: {
        const uint16_t narrowed = float_to_bf16(static_cast<float>(value));
        std::memcpy(address, &narrowed, sizeof(narrowed));
        return;
    }
    }
}

double load_scalar(const uint8_t *payload, size_t index, Format format)
{
    const uint8_t *address = payload + index * scalar_bytes(format);
    switch (format) {
    case Format::f32: {
        float value = 0.0f;
        std::memcpy(&value, address, sizeof(value));
        return value;
    }
    case Format::f64: {
        double value = 0.0;
        std::memcpy(&value, address, sizeof(value));
        return value;
    }
    case Format::fp16: {
        _Float16 value = 0;
        std::memcpy(&value, address, sizeof(value));
        return static_cast<float>(value);
    }
    case Format::bf16: {
        uint16_t bits = 0;
        std::memcpy(&bits, address, sizeof(bits));
        const uint32_t float_bits = static_cast<uint32_t>(bits) << 16;
        float value = 0.0f;
        std::memcpy(&value, &float_bits, sizeof(value));
        return value;
    }
    }
    return 0.0;
}

double round_to_format(double value, Format format)
{
    uint8_t temporary[sizeof(double)] = {};
    store_scalar(temporary, 0, format, value);
    return load_scalar(temporary, 0, format);
}

double tolerance(Format format)
{
    switch (format) {
    case Format::f64: return 1.0e-9;
    case Format::f32: return 1.0e-4;
    case Format::fp16: return 2.0e-2;
    case Format::bf16: return 5.0e-2;
    }
    return 1.0e-4;
}

size_t element_count(const std::vector<long long int> &dimensions)
{
    size_t count = 1;
    for (long long int dimension : dimensions) {
        require(dimension > 0, "test shape contains a nonpositive dimension");
        count *= static_cast<size_t>(dimension);
    }
    return count;
}

size_t packed_count(const std::vector<long long int> &dimensions)
{
    const size_t full = element_count(dimensions);
    const size_t last = static_cast<size_t>(dimensions.back());
    return (full / last) * (last / 2u + 1u);
}

size_t span_elements(int batch, size_t count, long long int stride,
                     long long int distance, bool advanced)
{
    if (!advanced)
        return static_cast<size_t>(batch) * count;
    require(batch > 0 && count > 0 && stride > 0 && distance > 0,
            "invalid strided test layout");
    return static_cast<size_t>(batch - 1) * static_cast<size_t>(distance) +
           (count - 1) * static_cast<size_t>(stride) + 1;
}

std::vector<uint8_t> guarded_buffer(size_t payload_bytes, uint8_t fill)
{
    std::vector<uint8_t> bytes(payload_bytes + 2 * kGuardBytes, kGuardByte);
    std::fill(bytes.begin() + static_cast<ptrdiff_t>(kGuardBytes),
              bytes.end() - static_cast<ptrdiff_t>(kGuardBytes), fill);
    return bytes;
}

void verify_guards(const std::vector<uint8_t> &bytes, size_t payload_bytes,
                   const char *label)
{
    require(bytes.size() == payload_bytes + 2 * kGuardBytes,
            std::string(label) + " host allocation size mismatch");
    for (size_t index = 0; index < kGuardBytes; ++index) {
        require(bytes[index] == kGuardByte,
                std::string(label) + " prefix guard changed");
        require(bytes[kGuardBytes + payload_bytes + index] == kGuardByte,
                std::string(label) + " suffix guard changed");
    }
}

std::vector<long long int> real_dimensions(const XtCase &test,
                                          const std::vector<long long int> &n,
                                          bool input)
{
    std::vector<long long int> result = n;
    const bool packed = (test.transform == Transform::r2c && !input) ||
                        (test.transform == Transform::c2r && input);
    if (packed)
        result.back() = result.back() / 2 + 1;
    return result;
}

void call_get_size(cufftHandle plan, const XtCase &test,
                   const std::vector<long long int> &n,
                   const std::vector<long long int> *input_embed,
                   long long int input_stride, long long int input_distance,
                   const std::vector<long long int> *output_embed,
                   long long int output_stride, long long int output_distance,
                   long long int batch, size_t *work_size)
{
    check_cufft(cufftXtGetSizeMany(
                    plan, static_cast<int>(n.size()),
                    const_cast<long long int *>(n.data()),
                    input_embed ? const_cast<long long int *>(input_embed->data())
                                : nullptr,
                    input_stride, input_distance, test.input_type,
                    output_embed ? const_cast<long long int *>(output_embed->data())
                                 : nullptr,
                    output_stride, output_distance, test.output_type, batch,
                    work_size, test.execution_type),
                "cufftXtGetSizeMany");
}

void call_make_plan(cufftHandle plan, const XtCase &test,
                    const std::vector<long long int> &n,
                    const std::vector<long long int> *input_embed,
                    long long int input_stride, long long int input_distance,
                    const std::vector<long long int> *output_embed,
                    long long int output_stride, long long int output_distance,
                    long long int batch, size_t *work_size)
{
    check_cufft(cufftXtMakePlanMany(
                    plan, static_cast<int>(n.size()),
                    const_cast<long long int *>(n.data()),
                    input_embed ? const_cast<long long int *>(input_embed->data())
                                : nullptr,
                    input_stride, input_distance, test.input_type,
                    output_embed ? const_cast<long long int *>(output_embed->data())
                                 : nullptr,
                    output_stride, output_distance, test.output_type, batch,
                    work_size, test.execution_type),
                "cufftXtMakePlanMany");
}

void run_case(const XtCase &test, const std::vector<long long int> &n,
              int batch, bool strided = false, bool dimension_api = false)
{
    require(!strided || n.size() == 1,
            "strided fixture is restricted to rank one");
    const size_t full_count = element_count(n);
    const size_t half_count = packed_count(n);
    const size_t input_count = test.transform == Transform::c2r
        ? half_count : full_count;
    const size_t output_count = test.transform == Transform::r2c
        ? half_count : full_count;
    const bool input_complex = test.transform != Transform::r2c;
    const bool output_complex = test.transform != Transform::c2r;
    const size_t in_element_bytes = element_bytes(test.format, input_complex);
    const size_t out_element_bytes = element_bytes(test.format, output_complex);
    const long long int input_stride = strided ? 2 : 1;
    const long long int output_stride = strided ? 3 : 1;
    const long long int input_distance = strided
        ? static_cast<long long int>(input_count) * input_stride + 1
        : static_cast<long long int>(input_count);
    const long long int output_distance = strided
        ? static_cast<long long int>(output_count) * output_stride + 1
        : static_cast<long long int>(output_count);
    const std::vector<long long int> input_embed = real_dimensions(test, n, true);
    const std::vector<long long int> output_embed = real_dimensions(test, n, false);
    const auto *input_embed_ptr = strided ? &input_embed : nullptr;
    const auto *output_embed_ptr = strided ? &output_embed : nullptr;
    const size_t input_span = span_elements(batch, input_count, input_stride,
                                            input_distance, strided);
    const size_t output_span = span_elements(batch, output_count, output_stride,
                                             output_distance, strided);
    const size_t input_payload_bytes = input_span * in_element_bytes;
    const size_t output_payload_bytes = output_span * out_element_bytes;

    Plan plan;
    size_t queried_size = SIZE_MAX;
    call_get_size(plan.get(), test, n, input_embed_ptr, input_stride,
                  input_distance, output_embed_ptr, output_stride,
                  output_distance, batch, &queried_size);
    size_t planned_size = SIZE_MAX;
    if (dimension_api) {
        require(!strided && (n.size() == 1 || (n.size() == 2 && batch == 1)),
                "invalid convenience API fixture geometry");
        require(test.format == Format::f32 || test.format == Format::f64,
                "convenience APIs require FP32 or FP64");
        const std::array<cufftType, 3> types = test.format == Format::f32
            ? std::array<cufftType, 3>{CUFFT_C2C, CUFFT_R2C, CUFFT_C2R}
            : std::array<cufftType, 3>{CUFFT_Z2Z, CUFFT_D2Z, CUFFT_Z2D};
        const cufftType type = types[static_cast<size_t>(test.transform)];
        const int nx = static_cast<int>(n[0]);
        size_t dimension_size = SIZE_MAX;
        if (n.size() == 1) {
            check_cufft(cufftGetSize1d(plan.get(), nx, type, batch, &dimension_size),
                        "cufftGetSize1d");
            check_cufft(cufftMakePlan1d(plan.get(), nx, type, batch, &planned_size),
                        "cufftMakePlan1d");
        } else {
            const int ny = static_cast<int>(n[1]);
            check_cufft(cufftGetSize2d(plan.get(), nx, ny, type, &dimension_size),
                        "cufftGetSize2d");
            check_cufft(cufftMakePlan2d(plan.get(), nx, ny, type, &planned_size),
                        "cufftMakePlan2d");
        }
        require(dimension_size == queried_size,
                "dimension query and XtGetSizeMany differ");
    } else {
        call_make_plan(plan.get(), test, n, input_embed_ptr, input_stride,
                       input_distance, output_embed_ptr, output_stride,
                       output_distance, batch, &planned_size);
    }
    size_t configured_size = SIZE_MAX;
    check_cufft(cufftGetSize(plan.get(), &configured_size), "cufftGetSize");
    require(queried_size == planned_size && planned_size == configured_size,
            std::string(test.name) + " rank-" + std::to_string(n.size()) +
                " query/make/get sizes differ: " +
                std::to_string(queried_size) + "/" +
                std::to_string(planned_size) + "/" +
                std::to_string(configured_size));

    std::unique_ptr<DeviceBuffer> workspace;
    if (planned_size) {
        workspace.reset(new DeviceBuffer(planned_size));
        check_cufft(cufftSetWorkArea(plan.get(), workspace->data()),
                    "bind exact Xt work area");
    } else {
        check_cufft(cufftSetWorkArea(plan.get(), nullptr),
                    "bind empty Xt work area");
    }

    /* A different batch estimate on the configured handle must not replace
     * its plan or caller-owned work area. The original plan is executed below. */
    size_t configured_query = SIZE_MAX;
    call_get_size(plan.get(), test, n, input_embed_ptr, input_stride,
                  input_distance, output_embed_ptr, output_stride,
                  output_distance, batch + 1, &configured_query);
    size_t size_after_query = SIZE_MAX;
    check_cufft(cufftGetSize(plan.get(), &size_after_query),
                "cufftGetSize after configured Xt query");
    require(size_after_query == configured_size,
            std::string(test.name) + " configured size query mutated its plan");
    require(configured_query > 0,
            "nontrivial configured Xt query unexpectedly reported no workspace");

    std::vector<uint8_t> host_input = guarded_buffer(input_payload_bytes, 0);
    std::vector<uint8_t> host_output =
        guarded_buffer(output_payload_bytes, kSentinelByte);
    uint8_t *input_payload = host_input.data() + kGuardBytes;
    const double real_impulse = round_to_format(0.25, test.format);
    const double imag_impulse = round_to_format(-0.5, test.format);
    const double dc_input = round_to_format(
        static_cast<double>(full_count) * real_impulse, test.format);
    for (int item = 0; item < batch; ++item) {
        const size_t base = static_cast<size_t>(item) *
                            static_cast<size_t>(input_distance);
        if (test.transform == Transform::c2c) {
            store_scalar(input_payload, 2 * base, test.format, real_impulse);
            store_scalar(input_payload, 2 * base + 1, test.format, imag_impulse);
        } else if (test.transform == Transform::r2c) {
            store_scalar(input_payload, base, test.format, real_impulse);
        } else {
            store_scalar(input_payload, 2 * base, test.format, dc_input);
        }
    }

    DeviceBuffer input_device(input_payload_bytes + 2 * kGuardBytes);
    DeviceBuffer output_device(output_payload_bytes + 2 * kGuardBytes);
    check_cuda(cudaMemcpy(input_device.data(), host_input.data(), host_input.size(),
                          cudaMemcpyHostToDevice), "upload Xt test input");
    check_cuda(cudaMemcpy(output_device.data(), host_output.data(), host_output.size(),
                          cudaMemcpyHostToDevice), "initialize Xt test output");
    Stream stream;
    check_cufft(cufftSetStream(plan.get(), stream.get()), "cufftSetStream");
    void *device_input = static_cast<uint8_t *>(input_device.data()) + kGuardBytes;
    void *device_output = static_cast<uint8_t *>(output_device.data()) + kGuardBytes;
    const int direction = test.transform == Transform::c2r
        ? CUFFT_INVERSE : CUFFT_FORWARD;
    check_cufft(cufftXtExec(plan.get(), device_input, device_output, direction),
                "cufftXtExec numeric oracle");
    check_cuda(cudaStreamSynchronize(stream.get()), "synchronize Xt stream");

    std::vector<uint8_t> input_after(host_input.size());
    std::vector<uint8_t> output_after(host_output.size());
    check_cuda(cudaMemcpy(input_after.data(), input_device.data(), input_after.size(),
                          cudaMemcpyDeviceToHost), "download Xt test input");
    check_cuda(cudaMemcpy(output_after.data(), output_device.data(), output_after.size(),
                          cudaMemcpyDeviceToHost), "download Xt test output");
    require(input_after == host_input,
            std::string(test.name) + " out-of-place transform modified input");
    verify_guards(input_after, input_payload_bytes, "Xt input");
    verify_guards(output_after, output_payload_bytes, "Xt output");
    const uint8_t *actual = output_after.data() + kGuardBytes;
    const double epsilon = tolerance(test.format);
    std::vector<bool> written(output_span, false);
    for (int item = 0; item < batch; ++item) {
        for (size_t index = 0; index < output_count; ++index) {
            const size_t slot = static_cast<size_t>(item) *
                static_cast<size_t>(output_distance) +
                index * static_cast<size_t>(output_stride);
            written[slot] = true;
            const size_t scalar = slot * (output_complex ? 2u : 1u);
            double expected_real = real_impulse;
            double expected_imag = 0.0;
            if (test.transform == Transform::c2c)
                expected_imag = imag_impulse;
            else if (test.transform == Transform::c2r)
                expected_real = dc_input;
            const double real = load_scalar(actual, scalar, test.format);
            require(std::abs(real - expected_real) <= epsilon,
                    std::string(test.name) + " real numeric result mismatch");
            if (output_complex) {
                const double imag = load_scalar(actual, scalar + 1, test.format);
                require(std::abs(imag - expected_imag) <= epsilon,
                        std::string(test.name) + " imaginary numeric result mismatch");
            }
        }
    }
    for (size_t slot = 0; slot < output_span; ++slot) {
        if (written[slot])
            continue;
        const size_t offset = kGuardBytes + slot * out_element_bytes;
        require(std::memcmp(output_after.data() + offset,
                            host_output.data() + offset,
                            out_element_bytes) == 0,
                std::string(test.name) + " wrote a strided-layout hole");
    }
    std::cout << (dimension_api ? "PASS cuFFT MakePlan/GetSize1d or 2d "
                               : "PASS cuFFT XtGetSizeMany ")
              << test.name << " rank-"
              << n.size() << " batch=" << batch
              << (strided ? " strided" : " packed")
              << " query=make=get=" << planned_size << " bytes, exact workspace, "
                 "numeric oracle and stream\n";
}

void expect_query_error(Plan &plan, int rank,
                        const std::vector<long long int> &shape,
                        cudaDataType input_type, cudaDataType output_type,
                        cudaDataType execution_type, cufftResult expected,
                        const char *label)
{
    size_t work_size = SIZE_MAX;
    const XtCase test{"invalid", Format::f32, Transform::c2c,
                      input_type, output_type, execution_type};
    const cufftResult status = cufftXtGetSizeMany(
        plan.get(), rank, const_cast<long long int *>(shape.data()),
        nullptr, 1, 1, test.input_type, nullptr, 1, 1, test.output_type,
        1, &work_size, test.execution_type);
    require(status == expected,
            std::string(label) + " returned cuFFT status " +
                std::to_string(static_cast<int>(status)));
    require(work_size == 0,
            std::string(label) + " did not clear the size output on failure");
}

void run_error_cases()
{
    Plan plan;
    const std::vector<long long int> valid_shape{8};
    expect_query_error(plan, 0, valid_shape,
                       CUDA_C_32F, CUDA_C_32F, CUDA_C_32F,
                       CUFFT_INVALID_VALUE, "zero-rank query");
    const std::vector<long long int> rank4_shape{2, 2, 2, 2};
    expect_query_error(plan, 4, rank4_shape,
                       CUDA_C_32F, CUDA_C_32F, CUDA_C_32F,
                       CUFFT_NOT_SUPPORTED, "rank-four query");
    expect_query_error(plan, 1, valid_shape,
                       CUDA_R_32F, CUDA_C_64F, CUDA_C_32F,
                       CUFFT_INVALID_TYPE, "mixed type query");

    size_t work_size = SIZE_MAX;
    const cufftResult null_output = cufftXtGetSizeMany(
        plan.get(), 1, const_cast<long long int *>(valid_shape.data()),
        nullptr, 1, 1, CUDA_C_32F, nullptr, 1, 1, CUDA_C_32F, 1,
        nullptr, CUDA_C_32F);
    require(null_output == CUFFT_INVALID_VALUE,
            "NULL XtGetSizeMany workSize was not rejected");
    const cufftResult invalid_plan = cufftXtGetSizeMany(
        0, 1, const_cast<long long int *>(valid_shape.data()),
        nullptr, 1, 1, CUDA_C_32F, nullptr, 1, 1, CUDA_C_32F, 1,
        &work_size, CUDA_C_32F);
    require(invalid_plan == CUFFT_INVALID_PLAN && work_size == 0,
            "invalid-plan query status/output mismatch");
    std::cout << "PASS cuFFT XtGetSizeMany invalid plan, rank, type and output cases\n";
}

void run_non_power_of_two_cases()
{
    for (const XtCase &test : kCases) {
        if (test.format != Format::f32 && test.format != Format::f64)
            continue;
        run_case(test, {7}, 2);
    }
}

} // namespace

int main()
{
    try {
        const std::array<std::vector<long long int>, 3> shapes{{
            {8}, {2, 4}, {2, 2, 2},
        }};
        for (const XtCase &test : kCases) {
            for (size_t rank = 0; rank < shapes.size(); ++rank)
                run_case(test, shapes[rank], static_cast<int>(rank) + 2);
            if (test.transform == Transform::c2c ||
                test.format == Format::f32 || test.format == Format::f64)
                run_case(test, {8}, 2, true);
        }
        run_non_power_of_two_cases();
        for (const XtCase &test : kCases) {
            if (test.format == Format::f32 || test.format == Format::f64) {
                run_case(test, {7}, 2, false, true);
                run_case(test, {3, 4}, 1, false, true);
            }
        }
        run_error_cases();
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL cuFFT XtGetSizeMany probe: " << error.what() << '\n';
        return 1;
    }
}
