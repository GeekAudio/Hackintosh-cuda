#include "gemm_batched_wide_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

template <typename T, typename Bits>
NVK_DEVICE_INLINE T batched_scale(uint64_t address, Bits bits)
{
    /* Keep the kernel parameter load distinct from the device scalar load. */
    if (address)
        return *(const volatile T *)(uintptr_t)address;
    return __builtin_bit_cast(T, bits);
}

template <typename T>
NVK_DEVICE_INLINE T batched_fma(T a, T b, T c)
{
    if constexpr (__is_same(T, float)) {
        return nvk_gemm_fma(a, b, c);
    } else if constexpr (__is_same(T, double)) {
        double result;
        asm volatile("fma.rn.f64 %0, %1, %2, %3;"
                     : "=d"(result) : "d"(a), "d"(b), "d"(c));
        return result;
    } else if constexpr (__is_same(T, uint16_t)) {
        uint16_t result;
        asm volatile("fma.rn.f16 %0, %1, %2, %3;"
                     : "=h"(result) : "h"(a), "h"(b), "h"(c));
        return result;
    } else {
        return a * b + c;
    }
}

template <typename T, bool HalfScale = false>
struct RealGemm {
    using Value = T;

    NVK_DEVICE_INLINE T scale(uint64_t address, uint64_t low, uint64_t)
    {
        if constexpr (HalfScale) {
            const uint16_t bits = batched_scale<uint16_t>(address, (uint16_t)low);
            float result;
            asm volatile("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
            return result;
        } else if constexpr (sizeof(T) == sizeof(uint64_t)) {
            return batched_scale<T>(address, low);
        } else if constexpr (sizeof(T) == sizeof(uint32_t)) {
            return batched_scale<T>(address, (uint32_t)low);
        } else {
            return batched_scale<T>(address, (uint16_t)low);
        }
    }

    NVK_DEVICE_INLINE bool nonzero(T value)
    {
        if constexpr (__is_same(T, uint16_t))
            return (value & 0x7fffu) != 0;
        else
            return value != 0;
    }

    NVK_DEVICE_INLINE T input(uint64_t address, uint64_t index,
                              uint32_t type, bool)
    {
        if constexpr (__is_same(T, float) || __is_same(T, uint32_t)) {
            if (type == NVK_BATCHED_INPUT_I8)
                return (T)((const int8_t *)(uintptr_t)address)[index];
        }
        return output(address, index, type);
    }

    NVK_DEVICE_INLINE T output(uint64_t address, uint64_t index, uint32_t type)
    {
        if constexpr (__is_same(T, float))
            return nvk_gemm_load(address, index, type);
        else
            return ((const T *)(uintptr_t)address)[index];
    }

    NVK_DEVICE_INLINE T mul(T a, T b)
    {
        if constexpr (__is_same(T, uint16_t)) {
            uint16_t result;
            asm volatile("mul.rn.f16 %0, %1, %2;" : "=h"(result) : "h"(a), "h"(b));
            return result;
        } else {
            return a * b;
        }
    }

    NVK_DEVICE_INLINE T madd(T a, T b, T c)
    {
        return batched_fma(a, b, c);
    }

    NVK_DEVICE_INLINE void store(uint64_t address, uint64_t index, uint32_t type, T value)
    {
        if constexpr (__is_same(T, float))
            nvk_gemm_store(address, index, type, value);
        else
            ((T *)(uintptr_t)address)[index] = value;
    }
};

template <typename T>
struct ComplexGemm {
    struct Value {
        T real;
        T imag;
    };

    NVK_DEVICE_INLINE Value scale(uint64_t address, uint64_t low, uint64_t high)
    {
        if (address) {
            const volatile T *scalar = (const volatile T *)(uintptr_t)address;
            return {scalar[0], scalar[1]};
        }
        if constexpr (sizeof(T) == sizeof(double)) {
            return {__builtin_bit_cast(T, low), __builtin_bit_cast(T, high)};
        } else {
            return {__builtin_bit_cast(T, (uint32_t)low),
                    __builtin_bit_cast(T, (uint32_t)(low >> 32))};
        }
    }

    NVK_DEVICE_INLINE bool nonzero(Value value)
    {
        return value.real != 0 || value.imag != 0;
    }

    NVK_DEVICE_INLINE Value input(uint64_t address, uint64_t index,
                                  uint32_t type, bool conjugate)
    {
        Value value;
        if (type == NVK_BATCHED_INPUT_I8) {
            const int8_t *matrix = (const int8_t *)(uintptr_t)address;
            value = {(T)matrix[2 * index], (T)matrix[2 * index + 1]};
        } else {
            value = output(address, index, 0);
        }
        if (conjugate)
            value.imag = -value.imag;
        return value;
    }

    NVK_DEVICE_INLINE Value output(uint64_t address, uint64_t index, uint32_t)
    {
        const T *matrix = (const T *)(uintptr_t)address;
        return {matrix[2 * index], matrix[2 * index + 1]};
    }

    NVK_DEVICE_INLINE Value mul(Value a, Value b)
    {
        return {batched_fma(-a.imag, b.imag, a.real * b.real),
                batched_fma(a.imag, b.real, a.real * b.imag)};
    }

    NVK_DEVICE_INLINE Value madd(Value a, Value b, Value c)
    {
        return {batched_fma(-a.imag, b.imag, batched_fma(a.real, b.real, c.real)),
                batched_fma(a.imag, b.real, batched_fma(a.real, b.imag, c.imag))};
    }

    NVK_DEVICE_INLINE void store(uint64_t address, uint64_t index, uint32_t, Value value)
    {
        T *matrix = (T *)(uintptr_t)address;
        matrix[2 * index] = value.real;
        matrix[2 * index + 1] = value.imag;
    }
};

template <bool Strided>
NVK_DEVICE_INLINE uint64_t matrix_address(uint64_t address, uint64_t batch, uint64_t stride)
{
    if constexpr (Strided)
        return address + batch * stride;
    else
        return ((const uint64_t *)(uintptr_t)address)[batch];
}

template <typename Math, bool Strided>
NVK_DEVICE_INLINE void batched_gemm(const nvk_cublas_gemm_batched_wide_params &p,
                                    uint64_t stride_a, uint64_t stride_b, uint64_t stride_c)
{
    using Value = typename Math::Value;
    const Value alpha = Math::scale(p.device_alpha, p.alpha[0], p.alpha[1]);
    const Value beta = Math::scale(p.device_beta, p.beta[0], p.beta[1]);
    const bool use_inputs = p.k != 0 && Math::nonzero(alpha);
    const uint64_t step = (uint64_t)gridDim.x * blockDim.x;

    for (uint64_t index = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
         index < p.output_elements;) {
        const uint64_t batch = index / p.matrix_elements;
        const uint64_t element = index % p.matrix_elements;
        const uint64_t row = element % p.m;
        const uint64_t column = element / p.m;
        Value result{};

        if (use_inputs) {
            const uint64_t a = matrix_address<Strided>(p.a_array, batch, stride_a);
            const uint64_t b = matrix_address<Strided>(p.b_array, batch, stride_b);
            Value sum{};
            for (uint64_t inner = 0; inner < p.k; ++inner) {
                const uint64_t a_index = p.op_a == 0
                    ? row + inner * p.lda : inner + row * p.lda;
                const uint64_t b_index = p.op_b == 0
                    ? inner + column * p.ldb : column + inner * p.ldb;
                const Value av = Math::input(a, a_index, p.input_type, p.op_a == 2);
                const Value bv = Math::input(b, b_index, p.input_type, p.op_b == 2);
                sum = Math::madd(av, bv, sum);
            }
            result = Math::mul(alpha, sum);
        }

        const uint64_t c = matrix_address<Strided>(p.c_array, batch, stride_c);
        const uint64_t c_index = row + column * p.ldc;
        if (Math::nonzero(beta)) {
            const Value old_c = Math::output(c, c_index, p.output_type);
            result = use_inputs ? Math::madd(beta, old_c, result) : Math::mul(beta, old_c);
        }
        Math::store(c, c_index, p.output_type, result);

        if (p.output_elements - index <= step)
            break;
        index += step;
    }
}

#define NVK_BATCHED_ENTRY(name, ...) \
    extern "C" __attribute__((global)) void \
    nvk_cublas_gemm_batched_##name(nvk_cublas_gemm_batched_wide_params params) \
    { \
        batched_gemm<__VA_ARGS__, false>(params, 0, 0, 0); \
    } \
    extern "C" __attribute__((global)) void \
    nvk_cublas_gemm_strided_##name(nvk_cublas_gemm_strided_wide_params params) \
    { \
        batched_gemm<__VA_ARGS__, true>(params.matrix, params.step_a, params.step_b, params.step_c); \
    }

NVK_BATCHED_ENTRY(f32, RealGemm<float>)
NVK_BATCHED_ENTRY(f32_half_scale, RealGemm<float, true>)
NVK_BATCHED_ENTRY(f16, RealGemm<uint16_t>)
NVK_BATCHED_ENTRY(i32, RealGemm<uint32_t>)
NVK_BATCHED_ENTRY(f64, RealGemm<double>)
NVK_BATCHED_ENTRY(c32, ComplexGemm<float>)
NVK_BATCHED_ENTRY(c64, ComplexGemm<double>)
