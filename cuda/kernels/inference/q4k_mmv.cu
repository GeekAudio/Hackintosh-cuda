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

#include "qwen3_mmv.cuh"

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
