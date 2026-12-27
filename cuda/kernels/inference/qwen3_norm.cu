// Inference only. A block normalizes one contiguous FP16 row. With KV
// heads present it also rotates one head and writes [batch, head, seq, dim].
#include <stdint.h>
#include "../cublaslt/gemm_device_helpers.h"

struct Params {
    uint64_t x, scale, y;
    uint64_t key, key_scale, key_out, cos, sin;
    uint32_t tokens, seq, width, heads, kv_heads;
    float epsilon;
};
static_assert(sizeof(Params) == 88, "Qwen3 normalization ABI");

NVK_DEVICE_INLINE float round_half(float v)
{
    uint16_t bits = nvk_gemm_float_to_f16(v);
    float result;
    asm("cvt.f32.f16 %0, %1;" : "=f"(result) : "h"(bits));
    return result;
}

NVK_DEVICE_INLINE float warp_sum(float v)
{
    for (unsigned delta = 16; delta; delta >>= 1) {
        float t;
        asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                     : "=f"(t) : "f"(v), "r"(delta));
        v += t;
    }
    return v;
}

struct Decode {
    Params norm;
    uint64_t value, value_out, slot;
    uint32_t capacity, reserved;
};
static_assert(sizeof(Decode) == 120, "Qwen3 decode ABI");

template<bool cache>
NVK_DEVICE_INLINE void normalize(Params p, float *shared, const Decode *decode)
{
    const unsigned tid = threadIdx.x;
    const unsigned heads = p.heads + p.kv_heads;
    const uint64_t rows = cache ? heads : uint64_t(p.tokens) * heads;
    for (uint64_t row = blockIdx.x; row < rows; row += gridDim.x) {
        const unsigned token = cache ? 0 : row / heads;
        const unsigned index = cache ? unsigned(row) : row % heads;
        const bool key = index >= p.heads;
        const unsigned count = key ? p.kv_heads : p.heads;
        const unsigned head = key ? index - p.heads : index;
        const uint64_t x = key ? p.key : p.x;
        const uint64_t scale = key ? p.key_scale : p.scale;
        const uint64_t base = (uint64_t(token) * count + head) * p.width;
        float ss = 0;
        for (unsigned i = tid; i < p.width; i += 128) {
            const float v = nvk_gemm_load_f16(x, base + i);
            ss += v * v;
        }
        ss = warp_sum(ss);
        if (!(tid & 31))
            shared[tid / 32] = ss;
        __syncthreads();
        if (tid < 32) {
            const float total = warp_sum(tid < 4 ? shared[tid] : 0.0f);
            if (!tid) {
                // Host restricts widths to powers of two. Avoid a device
                // division helper and preserve the FP32 epsilon addition.
                float reciprocal, inv;
                asm("rcp.approx.f32 %0, %1;" : "=f"(reciprocal) : "f"(float(p.width)));
                asm("rsqrt.approx.f32 %0, %1;" : "=f"(inv) : "f"(total * reciprocal + p.epsilon));
                shared[4] = inv;
            }
        }
        __syncthreads();
        const float inv = shared[4];
        if (p.kv_heads) {
            // Transformers rounds after normalization, scaling, and each
            // rotary product before adding the two FP16 terms.
            const float v = round_half(nvk_gemm_load_f16(x, base + tid) * inv);
            __syncthreads();
            shared[tid] = round_half(v * nvk_gemm_load_f16(scale, tid));
            __syncthreads();
            const float other = tid < 64 ? -shared[tid + 64] : shared[tid - 64];
            const uint64_t angle = uint64_t(token) * 128 + tid;
            const float a = round_half(shared[tid] * nvk_gemm_load_f16(p.cos, angle));
            const float b = round_half(other * nvk_gemm_load_f16(p.sin, angle));
            uint64_t out = cache ? head
                : (uint64_t(token / p.seq) * count + head) * p.seq + token % p.seq;
            if (cache && key) {
                // One token, one block per head. Keep the slot on-device so
                // each graph replay can select a different destination.
                const uint64_t pos = *(const uint64_t *)(uintptr_t)decode->slot;
                if (pos >= decode->capacity)
                    return;
                out = uint64_t(head) * decode->capacity + pos;
                ((uint16_t *)(uintptr_t)decode->value_out)[out * 128 + tid] =
                    ((const uint16_t *)(uintptr_t)decode->value)[base + tid];
            }
            nvk_gemm_store(key ? p.key_out : p.y, out * 128 + tid, NVK_GEMM_TYPE_F16, a + b);
        } else {
            for (unsigned i = tid; i < p.width; i += 128) {
                const float v = round_half(nvk_gemm_load_f16(x, base + i) * inv);
                nvk_gemm_store(p.y, base + i, NVK_GEMM_TYPE_F16, v * nvk_gemm_load_f16(scale, i));
            }
        }
        __syncthreads();
    }
}

extern "C" __attribute__((global)) void nvk_qwen3_norm_v1(Params p)
{
    __attribute__((shared)) float shared[128];
    normalize<false>(p, shared, nullptr);
}

extern "C" __attribute__((global)) void nvk_qwen3_decode_kv_v1(Decode p)
{
    __attribute__((shared)) float shared[128];
    normalize<true>(p.norm, shared, &p);
}
