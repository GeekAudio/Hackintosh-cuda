#ifndef NVK_CUBLASLT_CLASSIC_H
#define NVK_CUBLASLT_CLASSIC_H

#include "cuda_subset.h"
#include "include/cublas_v2.h"

#include <stdbool.h>

/* The SDK loads both libraries together. Weak imports keep classic-only
 * clients usable with older packages that lack the matching Lt side. */
#ifdef NVK_CUBLASLT_CLASSIC_WEAK_IMPORT
#define NVK_CUBLASLT_BRIDGE __attribute__((weak_import))
#else
#define NVK_CUBLASLT_BRIDGE
#endif

NVK_CUBLASLT_BRIDGE cublasStatus_t
nvkCublasLtRegisterClassic(cublasHandle_t owner, CUcontext context);

/* Prepare waits for leased Lt calls, synchronizes the owner context, and
 * releases Lt modules. Finish either removes the alias or reopens it if the
 * classic handle could not be destroyed. */
NVK_CUBLASLT_BRIDGE cublasStatus_t
nvkCublasLtPrepareClassicDestroy(cublasHandle_t owner, CUcontext context);

NVK_CUBLASLT_BRIDGE void
nvkCublasLtFinishClassicDestroy(cublasHandle_t owner, bool commit);

#undef NVK_CUBLASLT_BRIDGE

#endif
