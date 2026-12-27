#ifndef NVK_CUDNN_ROPE_ABI_H
#define NVK_CUDNN_ROPE_ABI_H
#include <stdint.h>

#define NVK_ROPE_THREADS 128u
typedef struct {
    uint64_t x, angles, y;
    uint64_t xs[4], ys[4], position_stride, angle_stride;
    uint32_t rows, heads, sequence, width, rotation, storage;
    float scale;
    uint32_t reserved;
} nvk_rope_params;

#ifdef __cplusplus
static_assert(sizeof(nvk_rope_params) == 136, "RoPE launch ABI");
#else
_Static_assert(sizeof(nvk_rope_params) == 136, "RoPE launch ABI");
#endif
#endif
