// Inference only. Input angles are FP32 radians. The rotated portion is
// the trailing pair of equal halves of each head, not alternating lanes.
#include "rope_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

// For large angles compute just two quadrant bits and 32 fractional bits
// of |x| * (2/pi). Multiply the significand by floor(2^192 * 2/pi) in
// little-endian order. Explicit limbs avoid a device table and helper calls.
NVK_DEVICE_INLINE void accumulate(uint32_t limb, int shift, uint32_t m,
                                  uint64_t &carry, uint64_t &window)
{
    carry += uint64_t(limb) * m;
    const uint32_t word = uint32_t(carry);
    if (shift >= 0 && shift < 34)
        window |= uint64_t(word) << shift;
    else if (shift < 0 && shift > -32)
        window |= word >> -shift;
    carry >>= 32;
}

NVK_DEVICE_INLINE void angle_sincos(float angle, float &s, float &c)
{
    const float x = __builtin_fabsf(angle);
    uint32_t quadrant;
    float r;
    if (x <= 65536.0f) {
        int n;
        asm("cvt.rni.s32.f32 %0, %1;" : "=r"(n) : "f"(x * 0x1.45f306p-1f));
        quadrant = uint32_t(n);
        r = nvk_gemm_fma(-float(n), 0x1.921fb6p+0f, x);
        r = nvk_gemm_fma(float(n), 0x1.777a5cp-25f, r);
    } else {
        uint32_t bits;
        asm("mov.b32 %0, %1;" : "=r"(bits) : "f"(x));
        const int exponent = int(bits >> 23) - 127;
        if (exponent == 128) {
            s = c = angle - angle;
            return;
        }
        const uint32_t mantissa = (bits & 0x7fffffu) | 0x800000u;
        const int shift = exponent - 23 - 192 + 32;
        uint64_t carry = 0, w = 0;
        accumulate(0x3c439041u, shift,       mantissa, carry, w);
        accumulate(0xdb629599u, shift + 32,  mantissa, carry, w);
        accumulate(0xf534ddc0u, shift + 64,  mantissa, carry, w);
        accumulate(0xfc2757d1u, shift + 96,  mantissa, carry, w);
        accumulate(0x4e441529u, shift + 128, mantissa, carry, w);
        accumulate(0xa2f9836eu, shift + 160, mantissa, carry, w);
        accumulate(0,           shift + 192, mantissa, carry, w);
        const uint32_t fraction = uint32_t(w);
        quadrant = uint32_t(w >> 32) + (fraction >> 31);
        r = float(int32_t(fraction)) * 0x1.921fb6p-32f;
    }
    float sr, cr;
    asm("sin.approx.f32 %0, %1;" : "=f"(sr) : "f"(r));
    asm("cos.approx.f32 %0, %1;" : "=f"(cr) : "f"(r));
    s = (quadrant & 1) ? cr : sr;
    c = (quadrant & 1) ? -sr : cr;
    if (quadrant & 2) { s = -s; c = -c; }
    if (angle < 0.0f) s = -s;
}

extern "C" __attribute__((global)) void nvk_cudnn_rope_fwd_v1(nvk_rope_params p)
{
    for (uint32_t row = blockIdx.x; row < p.rows; row += gridDim.x) {
        const uint32_t pos = row % p.sequence;
        const uint32_t h = (row / p.sequence) % p.heads;
        const uint32_t b = row / p.sequence / p.heads;
        const uint64_t in = b * p.xs[0] + h * p.xs[1] + pos * p.xs[2];
        const uint64_t out = b * p.ys[0] + h * p.ys[1] + pos * p.ys[2];
        const uint32_t prefix = p.width - p.rotation;
        for (uint32_t i = threadIdx.x; i < p.width; i += NVK_ROPE_THREADS) {
            const float x = nvk_gemm_load(p.x, in + i * p.xs[3], p.storage);
            float y = x;
            if (i >= prefix) {
                const uint32_t j = i - prefix;
                const uint32_t half = p.rotation / 2;
                const uint32_t pair = j < half ? i + half : i - half;
                const float other = nvk_gemm_load(p.x, in + pair * p.xs[3], p.storage);
                float s, c;
                angle_sincos(((const float *)(uintptr_t)p.angles)
                             [pos * p.position_stride + j * p.angle_stride], s, c);
                y = nvk_gemm_fma(j < half ? -other : other, s, x * c);
            }
            nvk_gemm_store(p.y, out + i * p.ys[3], p.storage, p.scale * y);
        }
    }
}
