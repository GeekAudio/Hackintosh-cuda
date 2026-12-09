#ifndef NVK_CUFFT_FFT_LOWP_ABI_H
#define NVK_CUFFT_FFT_LOWP_ABI_H

#include <stdint.h>

enum nvk_cufft_lowp_type {
    NVK_CUFFT_LOWP_TYPE_FP16 = 0,
    NVK_CUFFT_LOWP_TYPE_BF16 = 1,
};

/* Shared by the cuFFT host executor and low-precision gather/scatter kernels.
 * All strides and distances count logical elements (a complex element is one
 * element with two interleaved components), not bytes or scalar components. */
typedef struct __attribute__((aligned(8))) nvk_cufft_lowp_convert_params {
    uint64_t src;
    uint64_t dst;
    uint64_t src_x_stride;
    uint64_t src_y_stride;
    uint64_t src_z_stride;
    uint64_t src_batch_distance;
    uint64_t dst_x_stride;
    uint64_t dst_y_stride;
    uint64_t dst_z_stride;
    uint64_t dst_batch_distance;
    uint32_t src_nx;
    uint32_t src_ny;
    uint32_t src_nz;
    uint32_t dst_nx;
    uint32_t dst_ny;
    uint32_t dst_nz;
    uint32_t batch_count;
    uint32_t lowp_type;
    uint32_t src_components;
    uint32_t dst_components;
    uint32_t reserved[2];
} nvk_cufft_lowp_convert_params;

#if defined(__cplusplus)
static_assert(sizeof(nvk_cufft_lowp_convert_params) == 128,
              "cuFFT low-precision conversion ABI size changed");
static_assert(alignof(nvk_cufft_lowp_convert_params) == 8,
              "cuFFT low-precision conversion ABI alignment changed");
#else
_Static_assert(sizeof(nvk_cufft_lowp_convert_params) == 128,
               "cuFFT low-precision conversion ABI size changed");
_Static_assert(_Alignof(nvk_cufft_lowp_convert_params) == 8,
               "cuFFT low-precision conversion ABI alignment changed");
#endif

#endif
