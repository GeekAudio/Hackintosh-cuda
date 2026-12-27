// Qwen3-8B single-vector projections for b12921 sm_86. No weight repack.
// Preserve the b12921 order of DP4A, fused scale accumulation and warp sums.
#include <stdint.h>
#define D static __attribute__((device, always_inline)) inline
struct Args {
    const uint16_t *x;
    const unsigned *y;
    float *out;
    const float *bias;
};
static_assert(sizeof(Args) == 32, "wrong graph parameter layout");

#include "qwen3_mmv.cuh"

D unsigned u32(const uint16_t *p) {
    return unsigned(p[0]) | (unsigned(p[1]) << 16);
}

D void finish(const Args &p, float sum, unsigned row) {
    const unsigned t = threadIdx.x;
    __attribute__((shared)) float partial[96];
    if (t >= 32)
        partial[t - 32] = sum;
    __syncthreads();
    if (t < 32) {
        sum += partial[t];
        sum += partial[t + 32];
        sum += partial[t + 64];
        sum = reduce(sum);
        if (!t) {
            p.out[row] = p.bias ? sum + p.bias[row] : sum;
        }
    }
}

// A 210-byte Q6_K block packs 128 low-nibble bytes, 64 high-bit bytes,
// 16 signed scales and one FP16 multiplier. Each half warp consumes a block.
template <unsigned K> D float dot6(Args p, unsigned row) {
    const unsigned t = threadIdx.x, lane = t & 15;
    constexpr unsigned blocks = K / 256;
    const unsigned part = (lane >> 3) * 4 + ((lane >> 2) & 1);
    const unsigned scale = (lane >> 3) * 8 + ((lane & 7) >> 1);
    const unsigned shift = (lane & 4) >> 1;
    float acc = 0;
// Full unrolling of the down projection increases register pressure.
#pragma unroll 1
    for (unsigned block = t / 16; block < blocks; block += 8) {
        const uint16_t *w = p.x + (row * blocks + block) * 105;
        const unsigned *y = p.y + (block * 8 + part) * 9;
        const uint16_t *high = w + 64 + ((lane >> 3) * 16) + (lane & 3) * 4;
        const uint16_t *low = w + lane * 4;
        unsigned a = u32(low), b = u32(low + 2);
        unsigned c = u32(high) >> shift, e = u32(high + 2) >> shift;
        const signed char *s = (const signed char *)(w + 96) + scale;
        float sum = 0;
#pragma unroll
        for (unsigned k = 0; k < 2; k++) {
            unsigned v = ((a >> (k * 4)) & 0x0f0f0f0f) | (((c >> (k * 4)) << 4) & 0x30303030);
            unsigned z = ((b >> (k * 4)) & 0x0f0f0f0f) | (((e >> (k * 4)) << 4) & 0x30303030);
            const unsigned *u = y + 18 * k + (lane & 3) * 2 + 1;
            int prod = dot(v, u[0], dot(z, u[1], 0));
            int corr = dot(0xe0e0e0e0, u[0], dot(0xe0e0e0e0, u[1], prod));
            sum = madd(halfv(y[18 * k]), float(corr * int(s[4 * k])), sum);
        }
        acc = madd(halfv(w[104]), sum, acc);
    }
    return acc;
}

extern "C" __attribute__((global)) void q6k_4096(Args p) {
    finish(p, dot6<4096>(p, blockIdx.x), blockIdx.x);
}
extern "C" __attribute__((global)) void q6k_12288(Args p) {
    finish(p, dot6<12288>(p, blockIdx.x), blockIdx.x);
}

// Q8_0 rows use 128 blocks, each with a half scale and 32 signed bytes.
// Four lanes share each scale. Pair loads need only two-byte alignment.
extern "C" __attribute__((global)) void q8_0_4096(Args p) {
    const unsigned t = threadIdx.x, lane = t & 3;
    float acc = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
        const unsigned block = t / 4 + j * 32;
        const unsigned *y = p.y + block * 9;
        const unsigned *u = y + 1 + lane * 2;
        const uint16_t *x = p.x + (blockIdx.x * 128 + block) * 17;
        unsigned a = u32(x + 1 + lane * 4), b = u32(x + 3 + lane * 4);
        int prod = dot(b, u[1], dot(a, u[0], 0));
        float d = halfv(x[0]) * halfv(y[0]);
        acc = madd(d, float(prod), acc);
    }
    finish(p, acc, blockIdx.x);
}
// The dense sampler has exactly one row. Scan in increasing order per
// lane and compare indices on equality across lanes, including signed zero.
struct SelectArgs {
    const float *logits;
    int *token;
};
static_assert(sizeof(SelectArgs) == 16, "wrong selection ABI");
D void merge(float &v, unsigned &i, float b, unsigned j) {
    if (b > v || (b == v && j < i)) {
        v = b;
        i = j;
    }
}
D void best_in_warp(float &v, unsigned &i) {
    for (unsigned x = 16; x; x >>= 1) {
        float b;
        unsigned j;
        asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=f"(b) : "f"(v), "r"(x));
        asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=r"(j) : "r"(i), "r"(x));
        merge(v, i, b, j);
    }
}
extern "C" __attribute__((global)) void qwen3_greedy(SelectArgs a) {
    constexpr unsigned n = 151936;
    const unsigned t = threadIdx.x;
    float v = -__builtin_inff();
    unsigned id = n;
// The scalar sampler never replaces an initial NaN. Other NaNs are skipped.
#pragma unroll 4
    for (unsigned k = t; k < n; k += 1024) {
        const float value = a.logits[k];
        merge(v, id, value, k);
    }
    best_in_warp(v, id);
    __attribute__((shared)) float values[32];
    __attribute__((shared)) unsigned indices[32];
    if (!(t & 31)) {
        values[t >> 5] = v;
        indices[t >> 5] = id;
    }
    __syncthreads();
    if (t < 32) {
        v = values[t];
        id = indices[t];
        best_in_warp(v, id);
        if (!t)
            *a.token = __builtin_isnan(a.logits[0]) ? 0 : int(id);
    }
}

// Single-row RMS multiply into the original F32 and Q8_1 outputs.
struct Norm {
    const float *x;
    const float *weight;
    float *out;
    unsigned *q;
    float eps;
};
static_assert(sizeof(Norm) == 40, "wrong norm ABI");
D unsigned halff(float f) {
    uint16_t h;
    asm("cvt.rn.f16.f32 %0,%1;" : "=h"(h) : "f"(f));
    return h;
}
D float absx(float f) {
    return __builtin_fabsf(f);
}
D float maxx(float a, float b) {
    float d;
    asm("max.f32 %0,%1,%2;" : "=f"(d) : "f"(a), "f"(b));
    return d;
}
D float sqrtinv(float v) {
    float r;
    asm("rsqrt.approx.f32 %0,%1;" : "=f"(r) : "f"(v));
    return r;
}
D float divide(float v, float d) {
    float f;
    asm("div.rn.f32 %0,%1,%2;" : "=f"(f) : "f"(v), "f"(d));
    return f;
}
D int quantval(float val, float step) {
    const float f = divide(val, step);
    int trunc = (int)f;
    return trunc + (absx(f - float(trunc)) >= 0.5f ? (f >= 0 ? 1 : -1) : 0);
}
// Every thread writes four contiguous F32 values and one packed Q8_1 word.
D void write_row(float *out_row, unsigned *row_q, float (&data)[4], float maxi) {
    unsigned tid = threadIdx.x;
    asm volatile("st.global.v4.f32 [%0],{%1,%2,%3,%4};" ::"l"(out_row + tid * 4), "f"(data[0]),
                 "f"(data[1]), "f"(data[2]), "f"(data[3])
                 : "memory");
#pragma unroll
    for (unsigned k = 4; k; k >>= 1) {
        float other;
        asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=f"(other) : "f"(maxi), "r"(k));
        maxi = maxx(maxi, other);
    }
    // Each contiguous group of eight lanes supplies one 32-value block.
    float step = divide(maxi, 127.f);
    unsigned bytes = 0;
#pragma unroll
    for (unsigned j = 0; j < 4; j++) {
        int q = maxi == 0 ? 0 : quantval(data[j], step);
        bytes |= (unsigned(q) & 255) << (j * 8);
    }
    unsigned *out = row_q + 9 * (tid / 8);
    out[1 + (tid & 7)] = bytes;
    int total = dot(0x01010101, bytes, 0);
#pragma unroll
    for (unsigned k = 4; k; k >>= 1) {
        int other;
        asm("shfl.sync.bfly.b32 %0,%1,%2,31,0xffffffff;" : "=r"(other) : "r"(total), "r"(k));
        total += other;
    }
    if (!(tid & 7))
        out[0] = halff(step) | (halff(step * total) << 16);
}

extern "C" __attribute__((global)) void qwen3_norm_q8(Norm p) {
    __attribute__((shared)) float sum[32];
    const unsigned tid = threadIdx.x;
    const float *x = p.x + tid * 4;
    const float *w = p.weight + tid * 4;
    float data[4], weight[4];
    asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(data[0]), "=f"(data[1]), "=f"(data[2]), "=f"(data[3])
        : "l"(x));
    asm("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
        : "=f"(weight[0]), "=f"(weight[1]), "=f"(weight[2]), "=f"(weight[3])
        : "l"(w));
    // Preserve the exact FMA operand order and divide by 127 with RN.
    float a = data[0], b = data[1], c = data[2], d = data[3];
    float v = madd(a, a, b * b);
    v = madd(c, c, v);
    v = madd(d, d, v);
    v = reduce(v);
    if ((tid & 31) == 0)
        sum[tid >> 5] = v;
    __syncthreads();
    const float s = reduce(sum[tid & 31]);
    const float scale = sqrtinv(madd(s, 1.0f / 4096.0f, p.eps));
    float maxi = 0;
#pragma unroll
    for (int j = 0; j < 4; j++) {
        data[j] = (data[j] * scale) * weight[j];
        maxi = maxx(maxi, absx(data[j]));
    }
    write_row(p.out, p.q, data, maxi);
}

// Merge two or four attention partitions (32 heads, 128 channels).
struct Combine {
    const float *parts;
    const float *meta;
    float *out;
    unsigned *q;
};
// Match the pinned expf range reduction for non-positive logit differences.
D float expo(float x) {
    float v;
    asm("{ .reg .f32 a,b,c,d; .reg .b32 m;"
        "fma.rn.sat.f32 a,%1,0f3BBB989D,0f3F000000;"
        "fma.rm.f32 b,a,0f437C0000,0f4B400001;"
        "sub.f32 c,0f4B40007F,b;"
        "fma.rn.f32 c,%1,0f3FB8AA3B,c;"
        "fma.rn.f32 c,%1,0f32A57060,c;"
        "ex2.approx.ftz.f32 d,c;"
        "shl.b32 m,b,23;"
        "mul.rn.f32 %0,d,m; }"
        : "=f"(v)
        : "f"(x));
    return v;
}
template <unsigned N> D void combine_q8(Combine p) {
    unsigned tid = threadIdx.x;
    unsigned h = tid / 32;
    float data[4] = {};
    const float *maxima = p.meta + 2 * N * h;
    float m = maxima[0], denom = 0;
#pragma unroll
    for (unsigned j = 1; j < N; j++)
        m = maxx(m, maxima[2 * j]);
#pragma unroll
    for (unsigned j = 0; j < N; j++) {
        const float *x = p.parts + (h * N + j) * 128 + (tid & 31) * 4;
        float vals[4];
        asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                     : "=f"(vals[0]), "=f"(vals[1]), "=f"(vals[2]), "=f"(vals[3])
                     : "l"(x)
                     : "memory");
        float t = expo(maxima[2 * j] - m);
        denom = madd(t, maxima[2 * j + 1], denom);
#pragma unroll
        for (int k = 0; k < 4; ++k)
            data[k] = madd(t, vals[k], data[k]);
    }
    float maxi = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        data[k] = data[k] == 0 && denom == 0 ? 0 : divide(data[k], denom);
        maxi = maxx(maxi, absx(data[k]));
    }
    // The allocator can reuse the partial-result buffer for the quantized row.
    __syncthreads();
    write_row(p.out, p.q, data, maxi);
}
extern "C" __attribute__((global)) void qwen3_fa2_q8(Combine p) {
    combine_q8<2>(p);
}
extern "C" __attribute__((global)) void qwen3_fa4_q8(Combine p) {
    combine_q8<4>(p);
}

struct Pair {
    const unsigned *first;
    const unsigned *second;
    const unsigned *y;
    float *left;
    float *right;
};
D float project4(const unsigned *x, const unsigned *y, unsigned row) {
    const unsigned lane = threadIdx.x & 15;
    float r = 0;
#pragma unroll
    for (unsigned block = threadIdx.x / 16; block < 16; block += 8) {
        Input a = activation(y + block * 72, lane);
        r = accum(x + (row * 16 + block) * 36, lane, a, r);
    }
    return r;
}

// Both dense projections consume the same quantized activations. One block
// still computes one row in the original reduction order.
template <bool FirstQ6> D void pair_mm(Pair p) {
    const bool left = blockIdx.x < 1024;
    const unsigned row = blockIdx.x & 1023;
    const unsigned *weights = left ? p.first : p.second;
    Args a{(const uint16_t *)weights, p.y, left ? p.left : p.right, nullptr};
    const float result = FirstQ6 && left ? dot6<4096>(a, row) : project4(weights, p.y, row);
    finish(a, result, row);
}
extern "C" __attribute__((global)) void qwen3_kv44(Pair p) {
    pair_mm<false>(p);
}
extern "C" __attribute__((global)) void qwen3_kv64(Pair p) {
    pair_mm<true>(p);
}
