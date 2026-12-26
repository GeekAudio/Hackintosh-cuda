// Single-vector Q4_K by Q8_1 for the b12921 decode layout on sm_86.
// The four warps process eight 256-value blocks per iteration. The gate
// shares activation loads, byte sums and the reduction barrier with up.
// Preserve the reference's FP32 accumulation and warp reduction order.
#include <stdint.h>
#define D static __attribute__((device, always_inline)) inline
struct Args {
    const unsigned *x, *y, *gate;
    float *out;
    const float *bias;
};
static_assert(sizeof(Args) == 40, "wrong graph parameter layout");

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
D float swiglu(float up, float g) {
    // Use the same range reduction and FP32 rounding points as the pinned
    // b12921 device build for up * (g / (1 + exp(-g))).
    float e, out;
    asm("{ .reg .f32 a,b,c,d; .reg .b32 m;"
        "fma.rn.sat.f32 a,%1,0fBBBB989D,0f3F000000;"
        "fma.rm.f32 b,a,0f437C0000,0f4B400001;"
        "sub.f32 c,0f4B40007F,b;"
        "fma.rn.f32 c,%1,0fBFB8AA3B,c;"
        "fma.rn.f32 c,%1,0fB2A57060,c;"
        "ex2.approx.ftz.f32 d,c;"
        "shl.b32 m,b,23;"
        "fma.rn.f32 %0,d,m,0f3F800000; }"
        : "=f"(e)
        : "f"(g));
    asm("div.rn.f32 %0,%1,%2;" : "=f"(out) : "f"(g), "f"(e));
    return up * out;
}
template <int K, bool Gate> D void run(Args p) {
    unsigned lane = threadIdx.x & 15u;
    unsigned warp = threadIdx.x >> 5;
    unsigned row = blockIdx.x;
    constexpr unsigned blocks = K / 256;
    float ax = 0, ag = 0;
#pragma unroll
    for (unsigned bx = threadIdx.x >> 4; bx < blocks; bx += 8) {
        Input h = activation(p.y + bx * 72, lane);
        unsigned off = (row * blocks + bx) * 36;
        ax = accum(p.x + off, lane, h, ax);
        if (Gate)
            ag = accum(p.gate + off, lane, h, ag);
    }
    __attribute__((shared)) float buf[Gate ? 192 : 96];
    if (warp) {
        buf[threadIdx.x - 32] = ax;
        if (Gate)
            buf[threadIdx.x - 32 + 96] = ag;
    }
    __syncthreads();
    if (!warp) {
        for (int i = 0; i < 96; i += 32) {
            ax += buf[threadIdx.x + i];
            if (Gate)
                ag += buf[threadIdx.x + i + 96];
        }
        ax = reduce(ax);
        if (Gate)
            ag = reduce(ag);
        if (!threadIdx.x) {
            if (p.bias)
                ax += p.bias[row];
            p.out[row] = Gate ? swiglu(ax, ag) : ax;
        }
    }
}
extern "C" __attribute__((global)) void q4k_4096(Args p) {
    run<4096, false>(p);
}
extern "C" __attribute__((global)) void q4k_12288(Args p) {
    run<12288, false>(p);
}
extern "C" __attribute__((global)) void q4k_gate(Args p) {
    run<4096, true>(p);
}
