/* Only for the dedicated llama executables' main() before any application
 * logic. Never call this from a plugin, a server request, or after input. */
#ifndef NVK_INFERENCE_VA_ENTRY_H
#define NVK_INFERENCE_VA_ENTRY_H

#ifdef __APPLE__
#include <dlfcn.h>
#include <errno.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static inline int nvk_inference_va_entry(char **argv)
{
    const char *enabled = getenv("NVK_INFERENCE_PREMAIN_VA");
    if (!enabled || strcmp(enabled, "1"))
        return 0;
    unsetenv("NVK_INFERENCE_ENTRY_READY");
    const char *driver = getenv("NVK_INFERENCE_ENTRY_DRIVER");
    /* The package launcher supplies an absolute path to its own signed
     * driver. Keep the handle alive; the normal backend uses this same image. */
    const char *name = driver ? strrchr(driver, '/') : NULL;
    if (!driver || driver[0] != '/' || !name ||
        strcmp(name, "/libcuda_nvk.dylib")) {
        fputs("CUDA entry VA: missing packaged driver path\n", stderr);
        return 1;
    }
    void *image = dlopen(driver, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!image) {
        fprintf(stderr, "CUDA entry VA: driver load failed: %s\n", dlerror());
        return 1;
    }
    typedef int (*reserve_fn)(void);
    reserve_fn reserve = (reserve_fn)dlsym(image, "nvkCudaReserveInferenceVA");
    if (!reserve) {
        fputs("CUDA entry VA: driver has no entry-reservation API\n", stderr);
        return 1;
    }
    int result = reserve();
    if (result == 0) {
        unsetenv("NVK_INFERENCE_ENTRY_RETRY");
        if (setenv("NVK_INFERENCE_ENTRY_READY", "1", 1) != 0)
            return 1;
        if (getenv("NVK_INFERENCE_TRACE"))
            fputs("CUDA entry VA: reserved before application main\n", stderr);
        return 0;
    }
    /* Only the driver returning the exact fixed-reservation KERN_NO_SPACE
     * disposition is eligible, never a generic CUDA error. Retrying here
     * replaces the executable image BEFORE invoking the application's main
     * logic; do not pass through exit status as an instruction to retry. */
    if (result != 2)
        return 1;
    const char *previous = getenv("NVK_INFERENCE_ENTRY_RETRY");
    const char *next = !previous ? "1" :
                       !strcmp(previous, "1") ? "2" : NULL;
    if (!next) {
        fputs("CUDA entry VA: conflict after three entry attempts\n", stderr);
        return 1;
    }
    char executable[PATH_MAX];
    uint32_t length = sizeof(executable);
    if (_NSGetExecutablePath(executable, &length) != 0 || executable[0] != '/' ||
        setenv("NVK_INFERENCE_ENTRY_RETRY", next, 1) != 0) {
        fputs("CUDA entry VA: could not prepare bounded entry retry\n", stderr);
        return 1;
    }
    fprintf(stderr, "CUDA entry VA: conflict, retrying before model (%d/3)\n",
            next[0] - '0' + 1);
    execv(executable, argv);
    fprintf(stderr, "CUDA entry VA: exec failed: %s\n", strerror(errno));
    return 1;
}
#else
static inline int nvk_inference_va_entry(char **argv)
{
    (void)argv;
    return 0;
}
#endif

#endif
