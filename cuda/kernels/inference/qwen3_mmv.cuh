#pragma once

// Shared Q4_K decoding and FP32 arithmetic for sm_86 single-vector kernels.
D int dot(unsigned a, unsigned b, int v) {
    int d;
    asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(d) : "r"(a), "r"(b), "r"(v));
    return d;
}
D float halfv(unsigned x) {
    float f;
    asm("cvt.f32.f16 %0,%1;" : "=f"(f) : "h"((uint16_t)x));
    return f;
}
D float madd(float a, float b, float c) {
    float f;
    asm("fma.rn.f32 %0,%1,%2,%3;" : "=f"(f) : "f"(a), "f"(b), "f"(c));
    return f;
}
struct Input {
    float d0, d1;
    unsigned a, b, c, d;
    int s0, s1;
};
D Input activation(const unsigned *y, unsigned lane) {
    Input h;
    y += (lane >> 2) * 18;
    h.d0 = halfv(y[0]);
    h.d1 = halfv(y[9]);
    y += (lane & 3);
    h.a = y[1];
    h.b = y[5];
    h.c = y[10];
    h.d = y[14];
    h.s0 = dot(0x01010101, h.b, dot(0x01010101, h.a, 0));
    h.s1 = dot(0x01010101, h.d, dot(0x01010101, h.c, 0));
    return h;
}
D float accum(const unsigned *x, unsigned lane, const Input &h, float acc) {
    unsigned dm, sc, mn, hi;
    dm = x[0];
    sc = x[1];
    mn = x[2];
    hi = x[3];
    // Each pair of 32-value groups has two 6-bit scales and minima.
    unsigned shift = (lane & 4) * 4;
    sc >>= shift;
    mn >>= shift;
    hi >>= shift;
    unsigned scale = lane < 8 ? (sc & 0x3f3f) : ((hi & 0x0f0f) | ((sc >> 2) & 0x3030));
    unsigned minv = lane < 8 ? (mn & 0x3f3f) : (((hi >> 4) & 0x0f0f) | ((mn >> 2) & 0x3030));
    const unsigned i = 4 + (lane >> 2) * 8 + (lane & 3);
    unsigned v = x[i], w = x[i + 4];
    constexpr unsigned mask = 0x0f0f0f0f;
    int lo = dot(w & mask, h.b, dot(v & mask, h.a, 0));
    int high = dot((w >> 4) & mask, h.d, dot((v >> 4) & mask, h.c, 0));
    float data = madd(h.d1, float(high * int(scale >> 8)), h.d0 * float(lo * int(scale & 255)));
    float off = madd(h.d1, float(h.s1 * int(minv >> 8)), h.d0 * float(h.s0 * int(minv & 255)));
    return acc + madd(data, halfv(dm), -off * halfv(dm >> 16));
}
D float reduce(float a) {
    for (unsigned i = 16; i; i >>= 1) {
        float b;
        asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=f"(b) : "f"(a), "r"(i));
        a += b;
    }
    return a;
}
