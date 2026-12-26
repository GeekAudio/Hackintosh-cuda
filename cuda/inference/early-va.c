/* b12921 ggml entry points for the inference package. Load only this small
 * image and the selected CUDA driver before reserving NVK's VA range. */
#include <dlfcn.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int cuInit(unsigned int flags);
struct ggml_backend_reg;
struct ggml_backend;

static pthread_once_t once = PTHREAD_ONCE_INIT;
static struct ggml_backend_reg *(*backend_init)(void);
static struct ggml_backend *(*cuda_init)(int);

static void load_backend(void)
{
    const char *mode = getenv("NVK_INFERENCE_BACKEND");
    const char *path = NULL;
    if (mode && !strcmp(mode, "libggml-cuda.so"))
        path = "@loader_path/libggml-cuda.so";
    else if (mode && !strcmp(mode, "libggml-cuda-fa.so"))
        path = "@loader_path/libggml-cuda-fa.so";
    else if (mode && !strcmp(mode, "libggml-cuda-dspark.so"))
        path = "@loader_path/libggml-cuda-dspark.so";
    if (!path || !getenv("NVK_CUDA_VA_GUARD_RANGE")) {
        fprintf(stderr, "CUDA launcher needs a selected backend and VA guard\n");
        return;
    }

    /* A candidate package requesting an entry reservation must not silently
     * skip it, e.g. by mixing in the unmodified completion executable. */
    const char *entry = getenv("NVK_INFERENCE_PREMAIN_VA");
    const char *ready = getenv("NVK_INFERENCE_ENTRY_READY");
    if (entry && !strcmp(entry, "1") && (!ready || strcmp(ready, "1"))) {
        fprintf(stderr, "CUDA executable entry VA reservation was not performed\n");
        return;
    }
    /* cuInit owns or shares the process-wide reservation. The entry keeps
     * its reference; never release and reacquire before backend init. */
    int status = cuInit(0);
    if (status != 0) {
        fprintf(stderr, "CUDA initialization failed before loading %s (%d)\n", mode, status);
        return;
    }
    if (getenv("NVK_INFERENCE_TRACE"))
        fprintf(stderr, "CUDA initialized before loading %s (VA guard %s)\n",
                mode, getenv("NVK_CUDA_VA_GUARD_RANGE"));

    /* The backend owns registered kernels and callbacks for the lifetime of
     * this process. Look up its own exports only, never the wrapper's. */
    void *image = dlopen(path, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!image) {
        fprintf(stderr, "Cannot load %s: %s\n", mode, dlerror());
        return;
    }
    backend_init = dlsym(image, "ggml_backend_init");
    cuda_init = dlsym(image, "ggml_backend_cuda_init");
    if (!backend_init || !cuda_init) {
        fprintf(stderr, "Missing CUDA backend entry point in %s\n", mode);
        backend_init = NULL;
        cuda_init = NULL;
    }
}

struct ggml_backend_reg *ggml_backend_init(void)
{
    pthread_once(&once, load_backend);
    return backend_init ? backend_init() : NULL;
}

struct ggml_backend *ggml_backend_cuda_init(int device)
{
    pthread_once(&once, load_backend);
    return cuda_init ? cuda_init(device) : NULL;
}
