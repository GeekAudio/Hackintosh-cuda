#ifndef NVK_NVJITLINK_PIC_H
#define NVK_NVJITLINK_PIC_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define NVK_NVJITLINK_PIC_OPTION "-Xptxas=-pic=true"

static inline bool nvk_nvjitlink_default_pic(const char *const *options,
                                             size_t count)
{
    const char *setting = getenv("NVK_CUDA_PTXAS_PIC");
    if (!options || (setting && strcmp(setting, "0") == 0))
        return false;

    bool sm86 = false;
    for (size_t index = 0; index < count; ++index) {
        const char *option = options[index];
        if (!option)
            return false;
        if (strncmp(option, "-arch=", 6) == 0)
            sm86 = strcmp(option, "-arch=sm_86") == 0;
        if (strncmp(option, "-Xptxas=", 8) == 0 &&
            (strstr(option + 8, "-pic") ||
             strstr(option + 8, "--position-independent-code")))
            return false;
    }
    return sm86;
}

#endif
