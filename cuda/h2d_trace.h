#ifndef NVK_CUDA_H2D_TRACE_H
#define NVK_CUDA_H2D_TRACE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Return the original status so trace points cannot change CUDA results. */
static inline int h2d_trace(const char *layer, const char *stage,
                            size_t bytes, int status)
{
    const char *mode = getenv("NVK_CUDA_H2D_TRACE");
    if (mode && (strcmp(mode, "all") == 0 ||
                 (status != 0 && strcmp(mode, "errors") == 0)))
        fprintf(stderr, "[h2d] layer=%s stage=%s bytes=%zu status=%d\n",
                layer, stage, bytes, status);
    return status;
}

#endif
