#include <cufft.h>
#include <cufftXt.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr size_t kGuardBytes = 64;
constexpr uint8_t kGuardByte = 0xa5;
constexpr uint16_t kSentinel = 0x3555;
constexpr double kPi = 3.14159265358979323846264338327950288;

enum class Precision { fp16, bf16 };
enum class Transform { c2c, r2c, c2r };

struct Complex64 {
    double real;
    double imag;
};

const char *precision_name(Precision precision)
{
    return precision == Precision::fp16 ? "FP16" : "BF16";
}

const char *transform_name(Transform transform)
{
    switch (transform) {
    case Transform::c2c: return "C2C";
    case Transform::r2c: return "R2C";
    case Transform::c2r: return "C2R";
    }
    return "unknown";
}

cudaDataType real_type(Precision precision)
{
    return precision == Precision::fp16 ? CUDA_R_16F : CUDA_R_16BF;
}

cudaDataType complex_type(Precision precision)
{
    return precision == Precision::fp16 ? CUDA_C_16F : CUDA_C_16BF;
}

uint16_t encode16(Precision precision, float value)
{
    if (precision == Precision::fp16) {
        const _Float16 half = static_cast<_Float16>(value);
        uint16_t bits = 0;
        std::memcpy(&bits, &half, sizeof(bits));
        return bits;
    }

    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding) >> 16);
}

float decode16(Precision precision, uint16_t bits)
{
    if (precision == Precision::fp16) {
        _Float16 half = 0;
        std::memcpy(&half, &bits, sizeof(bits));
        return static_cast<float>(half);
    }

    const uint32_t float_bits = static_cast<uint32_t>(bits) << 16;
    float value = 0.0f;
    std::memcpy(&value, &float_bits, sizeof(value));
    return value;
}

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

class DeviceBuffer {
public:
    explicit DeviceBuffer(size_t bytes) : bytes_(bytes)
    {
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

class Plan {
public:
    Plan()
    {
        check_cufft(cufftCreate(&handle_), "cufftCreate");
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

class Graph {
public:
    ~Graph()
    {
        if (exec_)
            (void)cudaGraphExecDestroy(exec_);
        if (graph_)
            (void)cudaGraphDestroy(graph_);
    }

    Graph(const Graph &) = delete;
    Graph &operator=(const Graph &) = delete;
    Graph() = default;

    void capture(cudaStream_t stream, cufftHandle plan, void *input,
                 void *output, int direction)
    {
        check_cuda(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal),
                   "cudaStreamBeginCapture");
        const cufftResult status = cufftXtExec(plan, input, output, direction);
        if (status != CUFFT_SUCCESS) {
            cudaGraph_t discarded = nullptr;
            (void)cudaStreamEndCapture(stream, &discarded);
            if (discarded)
                (void)cudaGraphDestroy(discarded);
            check_cufft(status, "cufftXtExec during graph capture");
        }
        check_cuda(cudaStreamEndCapture(stream, &graph_), "cudaStreamEndCapture");
        check_cuda(cudaGraphInstantiate(&exec_, graph_, 0), "cudaGraphInstantiate");
    }

    void launch(cudaStream_t stream) const
    {
        check_cuda(cudaGraphLaunch(exec_, stream), "cudaGraphLaunch");
    }

private:
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t exec_ = nullptr;
};

size_t element_count(const std::vector<int> &dimensions)
{
    size_t count = 1;
    for (int dimension : dimensions)
        count *= static_cast<size_t>(dimension);
    return count;
}

size_t packed_count(const std::vector<int> &dimensions)
{
    size_t count = 1;
    for (size_t axis = 0; axis < dimensions.size(); ++axis)
        count *= static_cast<size_t>(axis + 1 == dimensions.size()
                                         ? dimensions[axis] / 2 + 1
                                         : dimensions[axis]);
    return count;
}

size_t payload_offset(size_t batch, size_t index, size_t distance,
                      size_t stride)
{
    return batch * distance + index * stride;
}

std::vector<uint8_t> guarded_bytes(size_t payload_bytes, uint8_t fill)
{
    std::vector<uint8_t> bytes(payload_bytes + 2 * kGuardBytes, kGuardByte);
    std::fill(bytes.begin() + static_cast<ptrdiff_t>(kGuardBytes),
              bytes.begin() + static_cast<ptrdiff_t>(kGuardBytes + payload_bytes),
              fill);
    return bytes;
}

void verify_guards(const std::vector<uint8_t> &bytes, size_t payload_bytes,
                   const char *label)
{
    require(bytes.size() == payload_bytes + 2 * kGuardBytes,
            std::string(label) + " host allocation size mismatch");
    for (size_t index = 0; index < bytes.size(); ++index) {
        if (index >= kGuardBytes && index < kGuardBytes + payload_bytes)
            continue;
        require(bytes[index] == kGuardByte,
                std::string(label) + " guard changed at byte " +
                    std::to_string(index));
    }
}

void verify_workspace(DeviceBuffer &workspace, size_t work_bytes,
                      const char *label)
{
    std::vector<uint8_t> inspected(workspace.size());
    check_cuda(cudaMemcpy(inspected.data(), workspace.data(), inspected.size(),
                          cudaMemcpyDeviceToHost), "inspect caller workspace");
    for (size_t index = 0; index < kGuardBytes; ++index)
        require(inspected[index] == kGuardByte,
                std::string(label) + " workspace prefix guard changed");
    for (size_t index = kGuardBytes + work_bytes; index < inspected.size(); ++index)
        require(inspected[index] == kGuardByte,
                std::string(label) + " workspace suffix guard changed");
}

double tolerance(Precision precision, double expected)
{
    const double absolute = precision == Precision::fp16 ? 0.025 : 0.10;
    const double relative = precision == Precision::fp16 ? 0.02 : 0.06;
    return absolute + relative * std::abs(expected);
}

std::vector<double> make_real_values(Precision precision,
                                     const std::vector<int> &dimensions,
                                     int batch, int seed)
{
    const size_t count = element_count(dimensions);
    std::vector<double> values(static_cast<size_t>(batch) * count);
    for (int item = 0; item < batch; ++item) {
        for (size_t index = 0; index < count; ++index) {
            const float value = static_cast<float>(
                ((item * 7 + static_cast<int>(index) * 5 + seed * 3) % 19) - 9) *
                0.125f;
            values[static_cast<size_t>(item) * count + index] =
                decode16(precision, encode16(precision, value));
        }
    }
    return values;
}

std::vector<uint16_t> pack_real_values(Precision precision,
                                      const std::vector<double> &values)
{
    std::vector<uint16_t> packed(values.size());
    for (size_t index = 0; index < values.size(); ++index)
        packed[index] = encode16(precision, static_cast<float>(values[index]));
    return packed;
}

std::vector<Complex64> cpu_dft_real(const std::vector<double> &input,
                                    const std::vector<int> &dimensions,
                                    int direction)
{
    const size_t count = element_count(dimensions);
    const size_t packed = packed_count(dimensions);
    std::vector<Complex64> output(packed);
    std::vector<int> input_coordinate(dimensions.size());
    std::vector<int> frequency_coordinate(dimensions.size());
    std::vector<int> packed_dimensions = dimensions;
    packed_dimensions.back() = packed_dimensions.back() / 2 + 1;
    for (size_t bin = 0; bin < packed; ++bin) {
        size_t remainder = bin;
        for (size_t axis = packed_dimensions.size(); axis-- > 0;) {
            frequency_coordinate[axis] =
                static_cast<int>(remainder % static_cast<size_t>(packed_dimensions[axis]));
            remainder /= static_cast<size_t>(packed_dimensions[axis]);
        }
        double sum_real = 0.0;
        double sum_imag = 0.0;
        for (size_t sample = 0; sample < count; ++sample) {
            size_t input_remainder = sample;
            for (size_t axis = dimensions.size(); axis-- > 0;) {
                input_coordinate[axis] =
                    static_cast<int>(input_remainder % static_cast<size_t>(dimensions[axis]));
                input_remainder /= static_cast<size_t>(dimensions[axis]);
            }
            double turns = 0.0;
            for (size_t axis = 0; axis < dimensions.size(); ++axis)
                turns += static_cast<double>(input_coordinate[axis]) *
                         frequency_coordinate[axis] / dimensions[axis];
            const double angle = direction * 2.0 * kPi * turns;
            const double value = input[sample];
            sum_real += value * std::cos(angle);
            sum_imag += value * std::sin(angle);
        }
        output[bin] = {sum_real, sum_imag};
    }
    return output;
}

std::vector<Complex64> cpu_dft_complex(Precision precision,
                                       const std::vector<uint16_t> &input,
                                       const std::vector<int> &dimensions,
                                       size_t input_distance,
                                       size_t input_stride, int batches,
                                       int direction)
{
    const size_t count = element_count(dimensions);
    std::vector<Complex64> output(static_cast<size_t>(batches) * count);
    std::vector<int> input_coordinate(dimensions.size());
    std::vector<int> frequency_coordinate(dimensions.size());
    for (int item = 0; item < batches; ++item) {
        for (size_t bin = 0; bin < count; ++bin) {
            size_t remainder = bin;
            for (size_t axis = dimensions.size(); axis-- > 0;) {
                frequency_coordinate[axis] =
                    static_cast<int>(remainder % static_cast<size_t>(dimensions[axis]));
                remainder /= static_cast<size_t>(dimensions[axis]);
            }
            double sum_real = 0.0;
            double sum_imag = 0.0;
            for (size_t sample = 0; sample < count; ++sample) {
                size_t input_remainder = sample;
                for (size_t axis = dimensions.size(); axis-- > 0;) {
                    input_coordinate[axis] =
                        static_cast<int>(input_remainder % static_cast<size_t>(dimensions[axis]));
                    input_remainder /= static_cast<size_t>(dimensions[axis]);
                }
                double turns = 0.0;
                for (size_t axis = 0; axis < dimensions.size(); ++axis)
                    turns += static_cast<double>(input_coordinate[axis]) *
                             frequency_coordinate[axis] / dimensions[axis];
                const double angle = direction * 2.0 * kPi * turns;
                const size_t offset =
                    2 * payload_offset(static_cast<size_t>(item), sample,
                                       input_distance, input_stride);
                const double real = decode16(precision, input[offset]);
                const double imag = decode16(precision, input[offset + 1]);
                const double cosine = std::cos(angle);
                const double sine = std::sin(angle);
                sum_real += real * cosine - imag * sine;
                sum_imag += real * sine + imag * cosine;
            }
            output[static_cast<size_t>(item) * count + bin] =
                {sum_real, sum_imag};
        }
    }
    return output;
}

void make_plan(Plan &plan, const std::vector<int> &dimensions, int batches,
               Transform transform, Precision precision, size_t *work_size,
               bool strided_complex = false)
{
    require(work_size != nullptr, "work-size pointer is null");
    check_cufft(cufftSetAutoAllocation(plan.get(), 0), "cufftSetAutoAllocation");
    std::vector<long long int> shape(dimensions.begin(), dimensions.end());
    const cudaDataType input_type = transform == Transform::c2r
        ? complex_type(precision)
        : (transform == Transform::r2c ? real_type(precision)
                                       : complex_type(precision));
    const cudaDataType output_type = transform == Transform::c2c
        ? complex_type(precision)
        : (transform == Transform::r2c ? complex_type(precision)
                                       : real_type(precision));
    const cudaDataType execution_type = complex_type(precision);
    if (strided_complex) {
        require(transform == Transform::c2c && dimensions.size() == 1,
                "strided fixture is only defined for rank-1 C2C");
        long long int input_embed[] = {dimensions[0]};
        long long int output_embed[] = {dimensions[0]};
        const long long int input_stride = 2;
        const long long int input_distance = dimensions[0] * input_stride + 3;
        const long long int output_stride = 3;
        const long long int output_distance = dimensions[0] * output_stride + 2;
        check_cufft(cufftXtMakePlanMany(
                        plan.get(), 1, shape.data(), input_embed,
                        input_stride, input_distance, input_type, output_embed,
                        output_stride, output_distance, output_type, batches,
                        work_size, execution_type),
                    "cufftXtMakePlanMany strided C2C");
    } else {
        check_cufft(cufftXtMakePlanMany(
                        plan.get(), static_cast<int>(dimensions.size()),
                        shape.data(), nullptr, 1, 1, input_type, nullptr, 1, 1,
                        output_type, batches, work_size, execution_type),
                    "cufftXtMakePlanMany low-precision");
    }
}

void bind_workspace(Plan &plan, size_t work_size,
                    DeviceBuffer &workspace_storage)
{
    check_cuda(cudaMemset(workspace_storage.data(), kGuardByte,
                          workspace_storage.size()), "initialize workspace guard");
    if (work_size == 0)
        return;
    check_cufft(cufftSetWorkArea(
                    plan.get(), static_cast<uint8_t *>(workspace_storage.data()) +
                                    kGuardBytes),
                "cufftSetWorkArea");
}

void check_c2c_typed_rejection(Plan &plan, uint8_t *input, uint8_t *output,
                               size_t output_bytes, Precision precision)
{
    const cufftResult status = cufftExecC2C(
        plan.get(), reinterpret_cast<cufftComplex *>(input),
        reinterpret_cast<cufftComplex *>(output), CUFFT_FORWARD);
    require(status == CUFFT_INVALID_TYPE,
            std::string(precision_name(precision)) +
                " plan accepted the FP32 cufftExecC2C entry point");
    std::vector<uint16_t> inspected(output_bytes / sizeof(uint16_t));
    check_cuda(cudaMemcpy(inspected.data(), output, output_bytes,
                          cudaMemcpyDeviceToHost), "inspect typed C2C rejection");
    for (uint16_t value : inspected)
        require(value == kSentinel,
                "typed cufftExecC2C rejection modified output");
}

void run_c2c(Precision precision, std::vector<int> dimensions, int batches,
             bool strided, bool graph_replay)
{
    const size_t count = element_count(dimensions);
    const size_t input_stride = strided ? 2 : 1;
    const size_t input_distance = strided ? count * input_stride + 3 : count;
    const size_t output_stride = strided ? 3 : 1;
    const size_t output_distance = strided ? count * output_stride + 2 : count;
    const size_t input_complex_count =
        payload_offset(static_cast<size_t>(batches - 1), count - 1,
                       input_distance, input_stride) + 1;
    const size_t output_complex_count =
        payload_offset(static_cast<size_t>(batches - 1), count - 1,
                       output_distance, output_stride) + 1;
    const size_t input_payload_bytes = input_complex_count * 2 * sizeof(uint16_t);
    const size_t output_payload_bytes = output_complex_count * 2 * sizeof(uint16_t);
    const size_t input_bytes = input_payload_bytes + 2 * kGuardBytes;
    const size_t output_bytes = output_payload_bytes + 2 * kGuardBytes;

    Plan plan;
    size_t work_size = 0;
    make_plan(plan, dimensions, batches, Transform::c2c, precision, &work_size,
              strided);
    DeviceBuffer input_device(input_bytes);
    DeviceBuffer output_device(output_bytes);
    DeviceBuffer workspace(work_size + 2 * kGuardBytes);
    Stream stream;
    check_cufft(cufftSetStream(plan.get(), stream.get()), "cufftSetStream");
    bind_workspace(plan, work_size, workspace);

    uint8_t *input = static_cast<uint8_t *>(input_device.data()) + kGuardBytes;
    uint8_t *output = static_cast<uint8_t *>(output_device.data()) + kGuardBytes;
    std::vector<uint8_t> host_input = guarded_bytes(input_payload_bytes, 0);
    std::vector<uint8_t> host_output = guarded_bytes(output_payload_bytes, 0);
    std::fill(host_input.begin() + static_cast<ptrdiff_t>(kGuardBytes),
              host_input.end() - static_cast<ptrdiff_t>(kGuardBytes), 0);
    uint16_t *input_words = reinterpret_cast<uint16_t *>(
        host_input.data() + kGuardBytes);
    uint16_t *output_words = reinterpret_cast<uint16_t *>(
        host_output.data() + kGuardBytes);
    std::fill(output_words, output_words + output_payload_bytes / sizeof(uint16_t),
              kSentinel);

    auto prepare_input = [&](int seed) {
        std::fill(input_words,
                  input_words + input_payload_bytes / sizeof(uint16_t), 0);
        for (int batch = 0; batch < batches; ++batch) {
            for (size_t index = 0; index < count; ++index) {
                const float real = static_cast<float>(
                    ((batch * 3 + static_cast<int>(index) * 5 + seed * 7) % 17) - 8) *
                    0.125f;
                const float imag = static_cast<float>(
                    ((batch * 5 + static_cast<int>(index) * 2 + seed * 3) % 13) - 6) *
                    0.125f;
                const size_t offset = 2 * payload_offset(
                    static_cast<size_t>(batch), index, input_distance,
                    input_stride);
                input_words[offset] = encode16(precision, real);
                input_words[offset + 1] = encode16(precision, imag);
            }
        }
    };

    check_cuda(cudaMemcpy(output_device.data(), host_output.data(), output_bytes,
                          cudaMemcpyHostToDevice), "initialize C2C output guard");
    prepare_input(0);
    check_cuda(cudaMemcpy(input_device.data(), host_input.data(), input_bytes,
                          cudaMemcpyHostToDevice), "initialize C2C input guard");
    check_c2c_typed_rejection(plan, input, output, output_payload_bytes, precision);

    Graph graph;
    if (graph_replay)
        graph.capture(stream.get(), plan.get(), input, output, CUFFT_FORWARD);
    const int replay_count = graph_replay ? 2 : 1;
    for (int replay = 0; replay < replay_count; ++replay) {
        prepare_input(replay);
        check_cuda(cudaMemcpyAsync(input_device.data(), host_input.data(), input_bytes,
                                   cudaMemcpyHostToDevice, stream.get()),
                   "upload C2C input");
        if (graph_replay)
            graph.launch(stream.get());
        else
            check_cufft(cufftXtExec(plan.get(), input, output, CUFFT_FORWARD),
                        "cufftXtExec C2C");
        check_cuda(cudaStreamSynchronize(stream.get()), "synchronize C2C stream");

        std::vector<uint16_t> physical_input(
            input_payload_bytes / sizeof(uint16_t));
        std::memcpy(physical_input.data(), input_words, input_payload_bytes);
        const std::vector<Complex64> reference = cpu_dft_complex(
            precision, physical_input, dimensions, input_distance,
            input_stride, batches, -1);
        std::vector<uint8_t> output_inspected(output_bytes);
        check_cuda(cudaMemcpy(output_inspected.data(), output_device.data(),
                              output_bytes, cudaMemcpyDeviceToHost),
                   "download C2C output");
        verify_guards(output_inspected, output_payload_bytes, "C2C output");
        const uint16_t *actual_words = reinterpret_cast<const uint16_t *>(
            output_inspected.data() + kGuardBytes);
        std::vector<bool> written(output_payload_bytes / sizeof(uint16_t), false);
        for (int batch = 0; batch < batches; ++batch) {
            for (size_t index = 0; index < count; ++index) {
                const size_t slot = payload_offset(
                    static_cast<size_t>(batch), index, output_distance,
                    output_stride);
                written[2 * slot] = written[2 * slot + 1] = true;
                const Complex64 expected =
                    reference[static_cast<size_t>(batch) * count + index];
                const double actual_real = decode16(precision, actual_words[2 * slot]);
                const double actual_imag = decode16(precision, actual_words[2 * slot + 1]);
                require(std::abs(actual_real - expected.real) <=
                            tolerance(precision, expected.real) &&
                            std::abs(actual_imag - expected.imag) <=
                            tolerance(precision, expected.imag),
                        std::string(precision_name(precision)) +
                            " C2C CPU DFT mismatch at batch " +
                            std::to_string(batch) + ", index " +
                            std::to_string(index));
            }
        }
        for (size_t word = 0; word < written.size(); ++word)
            if (!written[word])
                require(actual_words[word] == kSentinel,
                        "C2C execution modified a stride hole");

        std::vector<uint8_t> input_inspected(input_bytes);
        check_cuda(cudaMemcpy(input_inspected.data(), input_device.data(),
                              input_bytes, cudaMemcpyDeviceToHost),
                   "inspect C2C input guards");
        verify_guards(input_inspected, input_payload_bytes, "C2C input");
        verify_workspace(workspace, work_size, "C2C");
    }
    std::cout << "PASS cuFFT Xt " << precision_name(precision) << " rank-"
              << dimensions.size() << " batched " << (strided ? "strided " : "")
              << "C2C, CPU DFT, caller workspace, stream, "
              << (graph_replay ? "changing-input graph replay" : "direct execution")
              << " and guards\n";
}

void check_typed_real_rejection(Plan &plan, Transform transform,
                                uint8_t *input, uint8_t *output,
                                size_t output_payload_bytes,
                                Precision precision)
{
    cufftResult status = CUFFT_INVALID_TYPE;
    if (transform == Transform::r2c) {
        status = cufftExecR2C(plan.get(), reinterpret_cast<cufftReal *>(input),
                              reinterpret_cast<cufftComplex *>(output));
    } else {
        status = cufftExecC2R(plan.get(), reinterpret_cast<cufftComplex *>(input),
                              reinterpret_cast<cufftReal *>(output));
    }
    require(status == CUFFT_INVALID_TYPE,
            std::string(precision_name(precision)) + " " +
                transform_name(transform) +
                " plan accepted a typed FP32 execution entry point");
    std::vector<uint16_t> inspected(output_payload_bytes / sizeof(uint16_t));
    check_cuda(cudaMemcpy(inspected.data(), output, output_payload_bytes,
                          cudaMemcpyDeviceToHost), "inspect typed real rejection");
    for (uint16_t value : inspected)
        require(value == kSentinel,
                std::string("typed ") + transform_name(transform) +
                    " rejection modified output");
}

void run_real(Precision precision, const std::vector<int> &dimensions,
              int batches, Transform transform,
              bool check_undersized_workspace = false)
{
    require(transform == Transform::r2c || transform == Transform::c2r,
            "run_real requires R2C or C2R");
    const size_t count = element_count(dimensions);
    const size_t half_count = packed_count(dimensions);
    const size_t input_elements = static_cast<size_t>(batches) *
        (transform == Transform::r2c ? count : half_count);
    const size_t output_elements = static_cast<size_t>(batches) *
        (transform == Transform::r2c ? half_count : count);
    const size_t input_payload_bytes = input_elements * sizeof(uint16_t) *
        (transform == Transform::r2c ? 1 : 2);
    const size_t output_payload_bytes = output_elements * sizeof(uint16_t) *
        (transform == Transform::r2c ? 2 : 1);
    const size_t input_bytes = input_payload_bytes + 2 * kGuardBytes;
    const size_t output_bytes = output_payload_bytes + 2 * kGuardBytes;

    const std::vector<double> original = make_real_values(
        precision, dimensions, batches, 1);
    const std::vector<uint16_t> real_input = pack_real_values(precision, original);
    std::vector<uint16_t> complex_input(input_payload_bytes / sizeof(uint16_t),
                                        kSentinel);
    if (transform == Transform::c2r) {
        for (int batch = 0; batch < batches; ++batch) {
            const auto begin = original.begin() +
                static_cast<ptrdiff_t>(static_cast<size_t>(batch) * count);
            const std::vector<double> one_batch(begin,
                begin + static_cast<ptrdiff_t>(count));
            const std::vector<Complex64> spectrum =
                cpu_dft_real(one_batch, dimensions, -1);
            for (size_t bin = 0; bin < half_count; ++bin) {
                const size_t offset = 2 *
                    (static_cast<size_t>(batch) * half_count + bin);
                complex_input[offset] = encode16(
                    precision, static_cast<float>(spectrum[bin].real));
                complex_input[offset + 1] = encode16(
                    precision, static_cast<float>(spectrum[bin].imag));
            }
        }
    }

    std::vector<uint8_t> host_input = guarded_bytes(input_payload_bytes, 0);
    std::vector<uint8_t> host_output = guarded_bytes(output_payload_bytes, 0);
    if (transform == Transform::r2c) {
        std::memcpy(host_input.data() + kGuardBytes, real_input.data(),
                    input_payload_bytes);
    } else {
        std::memcpy(host_input.data() + kGuardBytes, complex_input.data(),
                    input_payload_bytes);
    }
    std::fill(host_output.begin() + static_cast<ptrdiff_t>(kGuardBytes),
              host_output.end() - static_cast<ptrdiff_t>(kGuardBytes), 0);
    uint16_t *output_words = reinterpret_cast<uint16_t *>(
        host_output.data() + kGuardBytes);
    std::fill(output_words,
              output_words + output_payload_bytes / sizeof(uint16_t), kSentinel);

    Plan plan;
    size_t work_size = 0;
    make_plan(plan, dimensions, batches, transform, precision, &work_size);
    DeviceBuffer input_device(input_bytes);
    DeviceBuffer output_device(output_bytes);
    DeviceBuffer workspace(work_size + 2 * kGuardBytes);
    Stream stream;
    check_cufft(cufftSetStream(plan.get(), stream.get()), "cufftSetStream");
    uint8_t *input = static_cast<uint8_t *>(input_device.data()) + kGuardBytes;
    uint8_t *output = static_cast<uint8_t *>(output_device.data()) + kGuardBytes;
    const int direction = transform == Transform::r2c ? CUFFT_FORWARD
                                                       : CUFFT_INVERSE;
    if (check_undersized_workspace) {
        require(work_size > 1, "fixture has no workspace to undersize");
        DeviceBuffer undersized_workspace(work_size - 1);
        const cufftResult bind_status = cufftSetWorkArea(
            plan.get(), undersized_workspace.data());
        require(bind_status == CUFFT_INVALID_VALUE,
                std::string(precision_name(precision)) + " " +
                    transform_name(transform) +
                    " accepted an undersized caller workspace");
        const cufftResult execute_status = cufftXtExec(
            plan.get(), input, output, direction);
        require(execute_status == CUFFT_NO_WORKSPACE,
                "rejected workspace changed the plan's unbound state");
    }
    bind_workspace(plan, work_size, workspace);
    check_cuda(cudaMemcpy(input_device.data(), host_input.data(), input_bytes,
                          cudaMemcpyHostToDevice), "upload low-precision real input");
    check_cuda(cudaMemcpy(output_device.data(), host_output.data(), output_bytes,
                          cudaMemcpyHostToDevice), "initialize real output sentinel");
    check_typed_real_rejection(plan, transform, input, output,
                               output_payload_bytes, precision);

    check_cufft(cufftXtExec(plan.get(), input, output, direction),
                transform == Transform::r2c ? "cufftXtExec R2C"
                                             : "cufftXtExec C2R");
    check_cuda(cudaStreamSynchronize(stream.get()), "synchronize real transform");

    std::vector<uint8_t> output_inspected(output_bytes);
    check_cuda(cudaMemcpy(output_inspected.data(), output_device.data(), output_bytes,
                          cudaMemcpyDeviceToHost), "download low-precision real output");
    verify_guards(output_inspected, output_payload_bytes, "real output");
    const uint16_t *actual = reinterpret_cast<const uint16_t *>(
        output_inspected.data() + kGuardBytes);
    if (transform == Transform::r2c) {
        for (int batch = 0; batch < batches; ++batch) {
            const auto begin = original.begin() +
                static_cast<ptrdiff_t>(static_cast<size_t>(batch) * count);
            const std::vector<double> one_batch(begin,
                begin + static_cast<ptrdiff_t>(count));
            const std::vector<Complex64> reference =
                cpu_dft_real(one_batch, dimensions, -1);
            for (size_t bin = 0; bin < half_count; ++bin) {
                const size_t offset =
                    2 * (static_cast<size_t>(batch) * half_count + bin);
                const double actual_real = decode16(precision, actual[offset]);
                const double actual_imag = decode16(precision, actual[offset + 1]);
                require(std::abs(actual_real - reference[bin].real) <=
                            tolerance(precision, reference[bin].real) &&
                            std::abs(actual_imag - reference[bin].imag) <=
                            tolerance(precision, reference[bin].imag),
                        std::string(precision_name(precision)) +
                            " R2C CPU DFT mismatch at batch " +
                            std::to_string(batch) + ", bin " +
                            std::to_string(bin));
            }
        }
    } else {
        for (size_t index = 0; index < output_elements; ++index) {
            const size_t batch = index / count;
            const size_t sample = index % count;
            const double expected = original[index] * static_cast<double>(count);
            const double value = decode16(precision, actual[index]);
            require(std::abs(value - expected) <= tolerance(precision, expected),
                    std::string(precision_name(precision)) +
                        " C2R unnormalized inverse mismatch at batch " +
                        std::to_string(batch) + ", sample " +
                        std::to_string(sample));
        }
    }

    std::vector<uint8_t> input_inspected(input_bytes);
    check_cuda(cudaMemcpy(input_inspected.data(), input_device.data(), input_bytes,
                          cudaMemcpyDeviceToHost), "inspect real input guard");
    verify_guards(input_inspected, input_payload_bytes, "real input");
    verify_workspace(workspace, work_size, transform_name(transform));
    std::cout << "PASS cuFFT Xt " << precision_name(precision) << " rank-"
              << dimensions.size() << " batch=" << batches << " "
              << transform_name(transform)
              << ", CPU DFT, unnormalized inverse, caller workspace, stream and guards\n";
}

void run_padded_inplace(Precision precision,
                        const std::vector<int> &dimensions)
{
    constexpr int kBatches = 2;
    require(!dimensions.empty() && dimensions.size() <= 3,
            "padded in-place fixture rank must be 1 to 3");
    const size_t count = element_count(dimensions);
    const size_t last = static_cast<size_t>(dimensions.back());
    const size_t rows = count / last;
    const size_t half = last / 2 + 1;
    const size_t row_scalars = 2 * half;
    const size_t payload_bytes =
        static_cast<size_t>(kBatches) * rows * row_scalars * sizeof(uint16_t);
    const size_t allocation_bytes = payload_bytes + 2 * kGuardBytes;
    const std::vector<double> original = make_real_values(
        precision, dimensions, kBatches, 4);
    const std::vector<uint16_t> real_input = pack_real_values(precision, original);
    std::vector<uint8_t> host_buffer = guarded_bytes(payload_bytes, 0);
    uint16_t *words = reinterpret_cast<uint16_t *>(
        host_buffer.data() + kGuardBytes);
    std::fill(words, words + payload_bytes / sizeof(uint16_t), kSentinel);
    for (int batch = 0; batch < kBatches; ++batch) {
        for (size_t sample = 0; sample < count; ++sample) {
            const size_t row = sample / last;
            const size_t z = sample % last;
            const size_t offset =
                static_cast<size_t>(batch) * rows * row_scalars +
                row * row_scalars + z;
            words[offset] = real_input[static_cast<size_t>(batch) * count + sample];
        }
    }

    Plan forward;
    Plan inverse;
    size_t forward_work_size = 0;
    size_t inverse_work_size = 0;
    make_plan(forward, dimensions, kBatches, Transform::r2c, precision,
              &forward_work_size);
    make_plan(inverse, dimensions, kBatches, Transform::c2r, precision,
              &inverse_work_size);
    DeviceBuffer buffer(allocation_bytes);
    DeviceBuffer forward_workspace(forward_work_size + 2 * kGuardBytes);
    DeviceBuffer inverse_workspace(inverse_work_size + 2 * kGuardBytes);
    Stream stream;
    check_cufft(cufftSetStream(forward.get(), stream.get()), "set forward stream");
    check_cufft(cufftSetStream(inverse.get(), stream.get()), "set inverse stream");
    bind_workspace(forward, forward_work_size, forward_workspace);
    bind_workspace(inverse, inverse_work_size, inverse_workspace);
    check_cuda(cudaMemcpy(buffer.data(), host_buffer.data(), allocation_bytes,
                          cudaMemcpyHostToDevice), "upload padded in-place input");
    uint8_t *device_payload = static_cast<uint8_t *>(buffer.data()) + kGuardBytes;
    check_cufft(cufftXtExec(forward.get(), device_payload, device_payload,
                            CUFFT_FORWARD), "in-place padded R2C");
    check_cuda(cudaStreamSynchronize(stream.get()), "synchronize in-place R2C");

    std::vector<uint8_t> spectrum_bytes(allocation_bytes);
    check_cuda(cudaMemcpy(spectrum_bytes.data(), buffer.data(), allocation_bytes,
                          cudaMemcpyDeviceToHost), "download padded spectrum");
    verify_guards(spectrum_bytes, payload_bytes, "padded spectrum");
    const uint16_t *spectrum = reinterpret_cast<const uint16_t *>(
        spectrum_bytes.data() + kGuardBytes);
    for (int batch = 0; batch < kBatches; ++batch) {
        const auto begin = original.begin() +
            static_cast<ptrdiff_t>(static_cast<size_t>(batch) * count);
        const std::vector<double> one_batch(
            begin, begin + static_cast<ptrdiff_t>(count));
        const std::vector<Complex64> reference =
            cpu_dft_real(one_batch, dimensions, -1);
        for (size_t bin = 0; bin < reference.size(); ++bin) {
            const size_t row = bin / half;
            const size_t column = bin % half;
            const size_t offset =
                static_cast<size_t>(batch) * rows * row_scalars +
                row * row_scalars + 2 * column;
            const double actual_real = decode16(precision, spectrum[offset]);
            const double actual_imag = decode16(precision, spectrum[offset + 1]);
            require(std::abs(actual_real - reference[bin].real) <=
                        tolerance(precision, reference[bin].real) &&
                        std::abs(actual_imag - reference[bin].imag) <=
                        tolerance(precision, reference[bin].imag),
                    std::string(precision_name(precision)) +
                        " padded rank-" + std::to_string(dimensions.size()) +
                        " in-place R2C CPU DFT mismatch");
        }
    }

    check_cufft(cufftXtExec(inverse.get(), device_payload, device_payload,
                            CUFFT_INVERSE), "in-place padded C2R");
    check_cuda(cudaStreamSynchronize(stream.get()), "synchronize in-place C2R");
    std::vector<uint8_t> inverse_bytes(allocation_bytes);
    check_cuda(cudaMemcpy(inverse_bytes.data(), buffer.data(), allocation_bytes,
                          cudaMemcpyDeviceToHost), "download padded inverse");
    verify_guards(inverse_bytes, payload_bytes, "padded inverse");
    const uint16_t *inverse_words = reinterpret_cast<const uint16_t *>(
        inverse_bytes.data() + kGuardBytes);
    for (int batch = 0; batch < kBatches; ++batch) {
        for (size_t index = 0; index < count; ++index) {
            const size_t row = index / last;
            const size_t z = index % last;
            const size_t offset =
                static_cast<size_t>(batch) * rows * row_scalars +
                row * row_scalars + z;
            const double expected =
                original[static_cast<size_t>(batch) * count + index] * count;
            const double value = decode16(precision, inverse_words[offset]);
            require(std::abs(value - expected) <= tolerance(precision, expected),
                    std::string(precision_name(precision)) +
                        " padded rank-" + std::to_string(dimensions.size()) +
                        " in-place C2R inverse mismatch");
        }
        for (size_t row = 0; row < rows; ++row) {
            for (size_t z = last; z < row_scalars; ++z) {
                const size_t offset =
                    static_cast<size_t>(batch) * rows * row_scalars +
                    row * row_scalars + z;
                require(inverse_words[offset] == spectrum[offset],
                        "C2R overwrote an unused padded real slot");
            }
        }
    }
    verify_workspace(forward_workspace, forward_work_size,
                     "padded forward");
    verify_workspace(inverse_workspace, inverse_work_size,
                     "padded inverse");
    std::cout << "PASS cuFFT Xt " << precision_name(precision) << " rank-"
              << dimensions.size()
              << " batched in-place padded R2C/C2R, CPU DFT, unnormalized inverse, "
                 "unchanged padded slots and exact-bound guards\n";
}

void expect_same_plan_retry_after_invalid_shape(Precision precision)
{
    Plan plan;
    check_cufft(cufftSetAutoAllocation(plan.get(), 0),
                "disable allocation for retry fixture");
    long long int invalid_shape[] = {7};
    long long int valid_shape[] = {8};
    size_t work_size = SIZE_MAX;
    const cudaDataType type = complex_type(precision);
    cufftResult status = cufftXtMakePlanMany(
        plan.get(), 1, invalid_shape, nullptr, 1, 1, type, nullptr, 1, 1,
        type, 1, &work_size, type);
    require(status == CUFFT_INVALID_SIZE,
            std::string(precision_name(precision)) +
                " invalid shape returned unexpected status " +
                std::to_string(static_cast<int>(status)));
    require(work_size == 0, "invalid-shape planning left a nonzero workspace size");

    status = cufftXtMakePlanMany(
        plan.get(), 1, valid_shape, nullptr, 1, 1, type, nullptr, 1, 1,
        type, 1, &work_size, type);
    require(status == CUFFT_SUCCESS,
            std::string(precision_name(precision)) +
                " same-plan retry failed with status " +
                std::to_string(static_cast<int>(status)));
    require(work_size > 0, "successful same-plan retry reported no workspace");
    std::cout << "PASS cuFFT Xt " << precision_name(precision)
              << " retries same plan after invalid shape\n";
}

void expect_fp16_unit_c2c_strided_rejection(bool nonunit_input)
{
    Plan plan;
    check_cufft(cufftSetAutoAllocation(plan.get(), 0),
                "disable allocation for unit-stride rejection");
    long long int shape[] = {1};
    long long int embed[] = {1};
    const long long int input_stride = nonunit_input ? 2 : 1;
    const long long int output_stride = nonunit_input ? 1 : 2;
    size_t work_size = SIZE_MAX;
    const cudaDataType type = complex_type(Precision::fp16);
    const cufftResult status = cufftXtMakePlanMany(
        plan.get(), 1, shape, embed, input_stride, 1, type, embed,
        output_stride, 1, type, 1, &work_size, type);
    require(status == CUFFT_NOT_SUPPORTED,
            std::string("FP16 length-1 advanced C2C with ") +
                (nonunit_input ? "nonunit input" : "nonunit output") +
                " stride returned status " +
                std::to_string(static_cast<int>(status)));
    require(work_size == 0,
            "rejected FP16 unit C2C plan left a nonzero workspace size");
    std::cout << "PASS cuFFT Xt FP16 rejects length-1 advanced C2C with "
              << (nonunit_input ? "nonunit input" : "nonunit output")
              << " stride\n";
}

void expect_plan_rejection(Precision precision, const std::vector<int> &dimensions,
                           Transform transform, bool nonunit_real_stride,
                           cufftResult expected_status, const char *label)
{
    Plan plan;
    check_cufft(cufftSetAutoAllocation(plan.get(), 0), "disable auto allocation");
    std::vector<long long int> shape(dimensions.begin(), dimensions.end());
    size_t work_size = SIZE_MAX;
    cufftResult status = CUFFT_SUCCESS;
    if (nonunit_real_stride) {
        require(dimensions.size() == 1 &&
                    (transform == Transform::r2c || transform == Transform::c2r),
                "nonunit real stride fixture must be rank-1 R2C/C2R");
        long long int input_embed[] = {
            transform == Transform::r2c ? dimensions[0] : dimensions[0] / 2 + 1};
        long long int output_embed[] = {
            transform == Transform::r2c ? dimensions[0] / 2 + 1 : dimensions[0]};
        const long long int input_stride = transform == Transform::r2c ? 2 : 1;
        const long long int output_stride = transform == Transform::c2r ? 2 : 1;
        const long long int input_distance =
            input_embed[0] * input_stride + 1;
        const long long int output_distance =
            output_embed[0] * output_stride + 1;
        const cudaDataType input_type = transform == Transform::r2c
            ? real_type(precision) : complex_type(precision);
        const cudaDataType output_type = transform == Transform::r2c
            ? complex_type(precision) : real_type(precision);
        status = cufftXtMakePlanMany(
            plan.get(), 1, shape.data(), input_embed, input_stride,
            input_distance, input_type, output_embed, output_stride,
            output_distance, output_type, 1, &work_size,
            complex_type(precision));
    } else {
        const cudaDataType input_type = transform == Transform::r2c
            ? real_type(precision) : complex_type(precision);
        const cudaDataType output_type = transform == Transform::c2r
            ? real_type(precision) : complex_type(precision);
        status = cufftXtMakePlanMany(
            plan.get(), static_cast<int>(dimensions.size()), shape.data(),
            nullptr, 1, 1, input_type, nullptr, 1, 1, output_type, 1,
            &work_size, complex_type(precision));
    }
    require(status == expected_status,
            std::string(precision_name(precision)) + " " + label +
                " returned cuFFT status " +
                std::to_string(static_cast<int>(status)) +
                ", expected " +
                std::to_string(static_cast<int>(expected_status)));
    require(work_size == 0, std::string(label) +
                " rejection left a nonzero workspace size");
    std::cout << "PASS cuFFT Xt " << precision_name(precision)
              << " rejects " << label << " during planning\n";
}

void run_negative_cases(Precision precision)
{
    expect_plan_rejection(precision, {7}, Transform::c2c, false,
                          CUFFT_INVALID_SIZE, "non-power-of-two length");
    expect_plan_rejection(precision, {8}, Transform::r2c, true,
                          CUFFT_NOT_SUPPORTED, "R2C nonunit real input stride");
    expect_plan_rejection(precision, {8}, Transform::c2r, true,
                          CUFFT_NOT_SUPPORTED, "C2R nonunit real output stride");
}

} // namespace

int main()
{
    try {
        for (Precision precision : {Precision::fp16, Precision::bf16}) {
            run_c2c(precision, {8}, 2, true, true);
            run_c2c(precision, {2, 4}, 2, false, false);
            run_c2c(precision, {2, 2, 2}, 2, false, false);
            run_c2c(precision, {1}, 2, false, false);
            run_c2c(precision, {1, 1}, 2, false, false);
            run_c2c(precision, {1, 1, 1}, 2, false, false);
            if (precision == Precision::bf16)
                run_c2c(precision, {1}, 2, true, false);
            run_real(precision, {8}, 2, Transform::r2c);
            run_real(precision, {2, 4}, 2, Transform::r2c, true);
            run_real(precision, {2, 2, 2}, 1, Transform::r2c);
            run_real(precision, {8}, 2, Transform::c2r);
            run_real(precision, {2, 4}, 2, Transform::c2r);
            run_real(precision, {2, 2, 2}, 1, Transform::c2r);
            run_padded_inplace(precision, {8});
            run_padded_inplace(precision, {2, 4});
            run_padded_inplace(precision, {2, 2, 2});
            run_negative_cases(precision);
            expect_same_plan_retry_after_invalid_shape(precision);
        }
        expect_fp16_unit_c2c_strided_rejection(true);
        expect_fp16_unit_c2c_strided_rejection(false);
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "FAIL cuFFT Xt low-precision probe: " << error.what() << '\n';
        return 1;
    }
}
