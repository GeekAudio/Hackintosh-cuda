#ifndef NVK_CUBLAS_GEMM_I8_DEVICE_H
#define NVK_CUBLAS_GEMM_I8_DEVICE_H

#include <stdint.h>

static __device__ inline uint32_t
pack_bytes(const int8_t *source, uint64_t stride)
{
    if (stride == 1 && ((uintptr_t)source & 3u) == 0) {
        uint32_t packed;
        __builtin_memcpy(&packed, __builtin_assume_aligned(source, 4), sizeof(packed));
        return packed;
    }
    return (uint32_t)(uint8_t)source[0] |
           (uint32_t)(uint8_t)source[stride] << 8 |
           (uint32_t)(uint8_t)source[2 * stride] << 16 |
           (uint32_t)(uint8_t)source[3 * stride] << 24;
}

static __device__ inline uint32_t
dot_i8(const int8_t *a, const int8_t *b, uint64_t a_stride, uint64_t b_stride,
       uint32_t k)
{
    uint32_t sum = 0;
    uint32_t inner = 0;
    for (; k - inner >= 4; inner += 4) {
        const uint32_t a4 = pack_bytes(a + (uint64_t)inner * a_stride, a_stride);
        const uint32_t b4 = pack_bytes(b + (uint64_t)inner * b_stride, b_stride);
        asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(sum) : "r"(a4), "r"(b4), "r"(sum));
    }
    for (; inner < k; ++inner) {
        const int32_t product = (int32_t)a[(uint64_t)inner * a_stride] *
                                (int32_t)b[(uint64_t)inner * b_stride];
        sum += (uint32_t)product;
    }
    return sum;
}

static __device__ inline uint32_t
read_scale(uint64_t device_address, uint32_t host_value)
{
    if (device_address == 0)
        return host_value;
    uint32_t value;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(value) : "l"(device_address));
    return value;
}

#endif
