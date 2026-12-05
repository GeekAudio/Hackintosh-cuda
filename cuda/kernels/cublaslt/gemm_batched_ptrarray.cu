#include "gemm_batched_ptrarray_abi.h"
#include "gemm_device_helpers.h"

#include <stdint.h>

extern "C" __global__ void
nvk_cublas_gemm_batched_ptrarray(
    nvk_cublas_gemm_batched_ptrarray_params params)
{
    const uint64_t matrix_size = (uint64_t)params.m * params.n;
    const uint64_t output_count = matrix_size * params.batch_count;
    const uint64_t flat = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (flat >= output_count || matrix_size == 0)
        return;

    const uint64_t batch = flat / matrix_size;
    const uint64_t matrix_index = flat - batch * matrix_size;
    const uint64_t row = matrix_index % params.m;
    const uint64_t col = matrix_index / params.m;
    const uint64_t *a_addresses = (const uint64_t *)(uintptr_t)params.a_array;
    const uint64_t *b_addresses = (const uint64_t *)(uintptr_t)params.b_array;
    const uint64_t *c_addresses = (const uint64_t *)(uintptr_t)params.c_array;

    float sum = 0.0f;
    if (params.alpha != 0.0f && params.k != 0) {
        const uint64_t a = a_addresses[batch];
        const uint64_t b = b_addresses[batch];
        for (uint64_t inner = 0; inner < params.k; ++inner) {
            const uint64_t a_index = params.op_a == 0
                ? row + inner * params.lda
                : inner + row * params.lda;
            const uint64_t b_index = params.op_b == 0
                ? inner + col * params.ldb
                : col + inner * params.ldb;
            const float av = nvk_gemm_load(a, a_index, params.input_type);
            const float bv = nvk_gemm_load(b, b_index, params.input_type);
            sum = nvk_gemm_fma(av, bv, sum);
        }
    }

    const uint64_t c = c_addresses[batch];
    const uint64_t c_index = row + col * params.ldc;
    float result = params.alpha * sum;
    if (params.beta != 0.0f) {
        const float old_c = nvk_gemm_load(c, c_index, params.output_type);
        result = nvk_gemm_fma(params.beta, old_c, result);
    }
    nvk_gemm_store(c, c_index, params.output_type, result);
}

/*
 * Tiled form of the same GEMM, chosen by the host when the module has it.
 * The per-element kernel above re-read A and B from global memory for every
 * output and ran llama.cpp's attention products (cublasGemmBatchedEx, no
 * flash attention) at ~0.14 TFLOP/s on an RTX 5060: 83% of a 604-token
 * prompt. Each 256-thread block here computes a 64x64 tile of one batch
 * entry from 16-deep shared-memory slices, 4x4 outputs per thread. Loads
 * walk the contiguous axis of each operand (it differs by op_a/op_b), and
 * arithmetic, types and the alpha/beta epilogue are those of the kernel above.
 * Grid: (ceil(m/64), ceil(n/64), batch_count), block: 256.
 */
/* Built without the CUDA headers (-nocudainc): spell the attributes directly. */
#define NVK_SHARED __attribute__((shared))
#define NVK_LAUNCH_BOUNDS_256 __attribute__((launch_bounds(256)))
#define nvk_block_sync() __nvvm_barrier_sync(0)
#define NVK_TILE_M 64
#define NVK_TILE_N 64
#define NVK_TILE_K 16

extern "C" __global__ void NVK_LAUNCH_BOUNDS_256
nvk_cublas_gemm_batched_ptrarray_tiled(
    nvk_cublas_gemm_batched_ptrarray_params params)
{
    NVK_SHARED float a_tile[NVK_TILE_K][NVK_TILE_M + 4];
    NVK_SHARED float b_tile[NVK_TILE_K][NVK_TILE_N + 4];
    const uint32_t batch = blockIdx.z;
    const uint32_t row0 = blockIdx.x * NVK_TILE_M;
    const uint32_t col0 = blockIdx.y * NVK_TILE_N;
    const uint32_t tid = threadIdx.x;
    const uint32_t thread_row = (tid / 16u) * 4u;
    const uint32_t thread_col = (tid % 16u) * 4u;
    if (batch >= params.batch_count)
        return;
    const uint64_t a = ((const uint64_t *)(uintptr_t)params.a_array)[batch];
    const uint64_t b = ((const uint64_t *)(uintptr_t)params.b_array)[batch];
    const uint64_t c = ((const uint64_t *)(uintptr_t)params.c_array)[batch];

    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = 0.0f;

    if (params.alpha != 0.0f && params.k != 0) {
        for (uint32_t k0 = 0; k0 < params.k; k0 += NVK_TILE_K) {
            for (uint32_t i = tid; i < NVK_TILE_M * NVK_TILE_K; i += 256u) {
                /* op_a == 0: rows are contiguous; op_a != 0: k is contiguous. */
                const uint32_t r = params.op_a == 0 ? i % NVK_TILE_M : i / NVK_TILE_K;
                const uint32_t kk = params.op_a == 0 ? i / NVK_TILE_M : i % NVK_TILE_K;
                const uint64_t row = row0 + r, inner = k0 + kk;
                float value = 0.0f;
                if (row < params.m && inner < params.k)
                    value = nvk_gemm_load(a, params.op_a == 0 ? row + inner * params.lda
                                                              : inner + row * params.lda,
                                          params.input_type);
                a_tile[kk][r] = value;
            }
            for (uint32_t i = tid; i < NVK_TILE_K * NVK_TILE_N; i += 256u) {
                /* op_b == 0: k is contiguous; op_b != 0: columns are contiguous. */
                const uint32_t kk = params.op_b == 0 ? i % NVK_TILE_K : i / NVK_TILE_N;
                const uint32_t cc = params.op_b == 0 ? i / NVK_TILE_K : i % NVK_TILE_N;
                const uint64_t col = col0 + cc, inner = k0 + kk;
                float value = 0.0f;
                if (col < params.n && inner < params.k)
                    value = nvk_gemm_load(b, params.op_b == 0 ? inner + col * params.ldb
                                                              : col + inner * params.ldb,
                                          params.input_type);
                b_tile[kk][cc] = value;
            }
            nvk_block_sync();
            for (uint32_t kk = 0; kk < NVK_TILE_K; ++kk) {
                float av[4], bv[4];
                for (int i = 0; i < 4; ++i)
                    av[i] = a_tile[kk][thread_row + i];
                for (int j = 0; j < 4; ++j)
                    bv[j] = b_tile[kk][thread_col + j];
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        acc[i][j] = nvk_gemm_fma(av[i], bv[j], acc[i][j]);
            }
            nvk_block_sync();
        }
    }

    for (int i = 0; i < 4; ++i) {
        const uint64_t row = row0 + thread_row + i;
        if (row >= params.m)
            continue;
        for (int j = 0; j < 4; ++j) {
            const uint64_t col = col0 + thread_col + j;
            if (col >= params.n)
                continue;
            const uint64_t c_index = row + col * params.ldc;
            float result = params.alpha * acc[i][j];
            if (params.beta != 0.0f) {
                const float old_c = nvk_gemm_load(c, c_index, params.output_type);
                result = nvk_gemm_fma(params.beta, old_c, result);
            }
            nvk_gemm_store(c, c_index, params.output_type, result);
        }
    }
}
