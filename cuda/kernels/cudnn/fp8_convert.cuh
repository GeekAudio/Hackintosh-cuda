#ifndef NVK_CUDNN_FP8_CONVERT_CUH
#define NVK_CUDNN_FP8_CONVERT_CUH

#include <stdint.h>

#define NVK_FP8_DEVICE_INLINE static __attribute__((device, always_inline)) inline

NVK_FP8_DEVICE_INLINE uint32_t
nvk_cudnn_fp8_to_f32_bits(uint8_t encoded, uint32_t format)
{
    const uint32_t sign = (uint32_t)(encoded & 0x80u) << 24;
    const uint32_t exponent = format == 0u
        ? ((encoded >> 3) & 0x0fu) : ((encoded >> 2) & 0x1fu);
    const uint32_t mantissa = format == 0u
        ? (encoded & 0x07u) : (encoded & 0x03u);
    uint32_t float_exponent;
    uint32_t float_mantissa;

    if (exponent == 0u) {
        if (mantissa == 0u)
            return sign;
        uint32_t leading_bit;
        if (format == 0u)
            leading_bit = mantissa >= 4u ? 2u : mantissa >= 2u ? 1u : 0u;
        else
            leading_bit = mantissa >= 2u ? 1u : 0u;
        const uint32_t subnormal_exponent = format == 0u ? 9u : 16u;
        const uint32_t leading_one = 1u << leading_bit;
        float_exponent = (127u - subnormal_exponent + leading_bit) << 23;
        float_mantissa = (mantissa - leading_one) << (23u - leading_bit);
        return sign | float_exponent | float_mantissa;
    }

    if (format == 0u) {
        /* E4M3FN uses exponent 15 for finite values, except mantissa 7. */
        if (exponent == 15u && mantissa == 7u)
            return sign | 0x7fc00000u;
        float_exponent = (127u + exponent - 7u) << 23;
        float_mantissa = mantissa << 20;
        return sign | float_exponent | float_mantissa;
    }

    if (exponent == 31u) {
        if (mantissa == 0u)
            return sign | 0x7f800000u;
        return sign | 0x7fc00000u | (mantissa << 21);
    }

    float_exponent = (127u + exponent - 15u) << 23;
    float_mantissa = mantissa << 21;
    return sign | float_exponent | float_mantissa;
}

NVK_FP8_DEVICE_INLINE float
nvk_cudnn_fp8_to_f32(uint8_t encoded, uint32_t format)
{
    union {
        uint32_t bits;
        float value;
    } converted = {nvk_cudnn_fp8_to_f32_bits(encoded, format)};
    return converted.value;
}

NVK_FP8_DEVICE_INLINE uint8_t
nvk_cudnn_f32_to_fp8(float value, uint32_t format)
{
    union {
        float value;
        uint32_t bits;
    } input = {value};
    const uint32_t sign = input.bits >> 31;

    /* CUDA's FP32 helper canonicalizes NaNs before its FP8 conversion. */
    if ((input.bits & 0x7fffffffu) > 0x7f800000u)
        return 0x7fu;

    const double widened = (double)value;
    union {
        double value;
        uint64_t bits;
    } wide = {widened};

    const uint32_t e4m3 = format == 0u;
    const uint32_t exponent_bias = e4m3 ? 7u : 15u;
    const uint32_t significand_bits = e4m3 ? 4u : 3u;
    const uint32_t mantissa_mask = e4m3 ? 0x7u : 0x3u;
    const uint64_t min_denormal_half = e4m3
        ? 0x3f50000000000000ull : 0x3ee0000000000000ull;
    const uint64_t overflow_threshold = e4m3
        ? 0x407d000000000000ull : 0x40ee000000000000ull - 1ull;
    const uint64_t min_normal = e4m3
        ? 0x3f90000000000000ull : 0x3f10000000000000ull;
    const uint32_t max_normal = e4m3 ? 0x7eu : 0x7bu;
    const uint64_t half_ulp = 1ull << (53u - significand_bits - 1u);
    const uint64_t absolute = wide.bits & 0x7fffffffffffffffull;

    uint32_t result;
    if (absolute <= min_denormal_half) {
        result = 0u;
    } else if (absolute > 0x7ff0000000000000ull) {
        /* E4M3FN has one canonical NaN. E5M2 uses a quiet NaN payload. */
        result = 0x7fu;
    } else if (absolute > overflow_threshold) {
        result = max_normal;
    } else {
        const uint32_t encoded_exponent =
            (uint32_t)((wide.bits >> 52) & 0x7ffu) - 1023u + exponent_bias;
        uint32_t mantissa = (uint32_t)(wide.bits >> (53u - significand_bits)) &
            mantissa_mask;
        if (absolute >= min_normal) {
            result = (encoded_exponent << (significand_bits - 1u)) | mantissa;
            const uint64_t discarded = wide.bits & ((half_ulp << 1u) - 1u);
            if (discarded > half_ulp ||
                (discarded == half_ulp && (mantissa & 1u)))
                ++result;
        } else {
            const uint32_t shift = (uint8_t)(1u - encoded_exponent);
            mantissa |= 1u << (significand_bits - 1u);
            result = mantissa >> shift;
            const uint64_t discarded =
                (wide.bits | (1ull << 52)) & ((half_ulp << (shift + 1u)) - 1u);
            const uint64_t denormal_half_ulp = half_ulp << shift;
            if (discarded > denormal_half_ulp ||
                (discarded == denormal_half_ulp && (result & 1u)))
                ++result;
        }
    }

    return (uint8_t)(result | (sign << 7));
}

#undef NVK_FP8_DEVICE_INLINE

#endif
