#include "gemm_vector_abi.h"
#include "../cublaslt/gemm_device_helpers.h"

// Each warp owns one output. Lanes read consecutive elements of both
// operands and reduce in FP32. The tail is masked before any memory access.
template <unsigned Type>
NVK_DEVICE_INLINE void gemm_vector(const nvk_cublas_gemm_vector_params &p)
{
    const unsigned lane = threadIdx.x & 31u;
    const uint64_t warps = NVK_GEMM_VECTOR_THREADS / 32u;
    const uint64_t step = gridDim.x * warps;
    for (uint64_t row = blockIdx.x * warps + threadIdx.x / 32u; row < p.rows; row += step) {
        const uint64_t offset = row * p.matrix_stride;
        float sum = 0.0f;
        for (uint32_t i = lane; i < p.inner; i += 32u) {
            const float a = nvk_gemm_load(p.matrix, offset + i, Type);
            const float b = nvk_gemm_load(p.vector, i, Type);
            sum = nvk_gemm_fma(a, b, sum);
        }
        for (unsigned delta = 16; delta; delta >>= 1) {
            float partial;
            asm volatile("shfl.sync.down.b32 %0, %1, %2, 31, 0xffffffff;"
                         : "=f"(partial) : "f"(sum), "r"(delta));
            sum += partial;
        }
        if (!lane) {
            const uint64_t target = row * p.output_stride;
            float result = p.alpha * sum;
            if (p.beta != 0.0f) {
                const float old = nvk_gemm_load(p.output, target, Type);
                result = nvk_gemm_fma(p.beta, old, result);
            }
            nvk_gemm_store(p.output, target, Type, result);
        }
    }
}

extern "C" __attribute__((global)) void
nvk_cublas_gemm_vector_v1(nvk_cublas_gemm_vector_params p)
{
    if (p.type == NVK_GEMM_TYPE_F16)
        gemm_vector<NVK_GEMM_TYPE_F16>(p);
    else if (p.type == NVK_GEMM_TYPE_BF16)
        gemm_vector<NVK_GEMM_TYPE_BF16>(p);
}

// Packed FP16 A^T B. Both block sizes traverse K in exactly the same
// order, changing only the number of output columns owned by each warp.
template <unsigned Warps>
NVK_DEVICE_INLINE void prefill(const nvk_cublas_gemm_prefill_params &p)
{
    static_assert(Warps == 4 || Warps == 8, "unexpected prefill block size");
    constexpr unsigned columns = NVK_GEMM_PREFILL_COLS / Warps;
    __attribute__((shared)) float left[32][33];
    __attribute__((shared)) float right[16][32];
    const unsigned lane = threadIdx.x & 31u;
    const unsigned warp = threadIdx.x / 32u;
    const unsigned row = blockIdx.x * NVK_GEMM_PREFILL_ROWS;
    const unsigned col = blockIdx.y * NVK_GEMM_PREFILL_COLS;
    float sum[columns] = {};
    for (unsigned base = 0; base < p.k; base += 32) {
        #pragma unroll
        for (unsigned i = warp; i < 32; i += Warps)
            left[i][lane] = nvk_gemm_load_f16(p.a, (row + i) * p.k + base + lane);
        #pragma unroll
        for (unsigned i = warp; i < 16; i += Warps)
            right[i][lane] = col + i < p.n
                ? nvk_gemm_load_f16(p.b, (col + i) * p.k + base + lane) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (unsigned i = 0; i < 32; ++i) {
            const float x = left[lane][i];
            #pragma unroll
            for (unsigned j = 0; j < columns; ++j)
                sum[j] = nvk_gemm_fma(x, right[warp + j * Warps][i], sum[j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (unsigned j = 0; j < columns; ++j) {
        const unsigned c = col + warp + j * Warps;
        if (c < p.n)
            nvk_gemm_store(p.c, c * p.m + row + lane, NVK_GEMM_TYPE_F16, sum[j]);
    }
}

extern "C" __attribute__((global)) void
nvk_cublas_gemm_prefill_v1(nvk_cublas_gemm_prefill_params p)
{
    prefill<4>(p);
}

extern "C" __attribute__((global)) void
nvk_cublas_gemm_prefill_256_v1(nvk_cublas_gemm_prefill_params p)
{
    prefill<8>(p);
}
