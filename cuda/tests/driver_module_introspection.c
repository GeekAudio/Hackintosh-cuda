#include <cuda.h>

#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

static int check(CUresult result, const char *operation)
{
    if (result == CUDA_SUCCESS)
        return 1;
    fprintf(stderr, "FAIL %s returned %d\n", operation, (int)result);
    return 0;
}

static int read_image(const char *path, void **image, size_t *size)
{
    FILE *file = fopen(path, "rb");
    if (!file)
        return 0;
    if (fseek(file, 0, SEEK_END) != 0) {
        fclose(file);
        return 0;
    }
    long end = ftell(file);
    if (end <= 0 || fseek(file, 0, SEEK_SET) != 0) {
        fclose(file);
        return 0;
    }
    void *bytes = malloc((size_t)end);
    if (!bytes) {
        fclose(file);
        return 0;
    }
    if (fread(bytes, 1, (size_t)end, file) != (size_t)end) {
        free(bytes);
        fclose(file);
        return 0;
    }
    fclose(file);
    *image = bytes;
    *size = (size_t)end;
    return 1;
}

static int check_resolver(const char *name, int version, void *expected)
{
    void *address = NULL;
    CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
    if (!check(cuGetProcAddress_v2(name, &address, version, 0, &status),
               "cuGetProcAddress_v2"))
        return 0;
    if (address != expected || status != CU_GET_PROC_ADDRESS_SUCCESS) {
        fprintf(stderr, "FAIL resolver entry %s at version %d\n", name, version);
        return 0;
    }
    return 1;
}

static int check_module(const char *path, int target, size_t *total_functions)
{
    CUmodule module = NULL;
    CUfunction *entries = NULL;
    unsigned int count = 0;
    int passed = 0;
    if (!check(cuModuleLoad(&module, path), "cuModuleLoad") ||
        !check(cuModuleGetFunctionCount(&count, module), "cuModuleGetFunctionCount") ||
        count == 0)
        goto cleanup;
    entries = calloc(count, sizeof(*entries));
    if (!entries || !check(cuModuleEnumerateFunctions(entries, count, module),
                           "cuModuleEnumerateFunctions"))
        goto cleanup;
    for (unsigned int index = 0; index < count; ++index) {
        const char *name = NULL;
        CUmodule owner = NULL;
        CUfunction named = NULL;
        int binary_version = 0;
        if (!check(cuFuncGetName(&name, entries[index]), "cuFuncGetName") ||
            !name || !name[0] ||
            !check(cuFuncGetModule(&owner, entries[index]), "cuFuncGetModule") ||
            owner != module ||
            !check(cuModuleGetFunction(&named, module, name), "cuModuleGetFunction") ||
            named != entries[index] ||
            !check(cuFuncGetAttribute(&binary_version, CU_FUNC_ATTRIBUTE_BINARY_VERSION,
                                      named), "cuFuncGetAttribute(BINARY_VERSION)") ||
            binary_version != target) {
            fprintf(stderr, "invalid entry %u (%s), binary version %d, expected %d\n",
                    index, name ? name : "unknown", binary_version, target);
            goto cleanup;
        }
    }
    *total_functions += count;
    passed = 1;
cleanup:
    free(entries);
    if (module && !check(cuModuleUnload(module), "cuModuleUnload"))
        passed = 0;
    if (!passed)
        fprintf(stderr, "FAIL module import or enumeration for %s\n", path);
    return passed;
}

int main(int argc, char **argv)
{
    CUdevice device = 0;
    CUcontext context = NULL;
    CUmodule module = NULL;
    CUfunction enumerated = NULL;
    CUfunction named = NULL;
    CUfunction zero_capacity = (CUfunction)(uintptr_t)1;
    CUmodule function_module = NULL;
    const char *function_name = NULL;
    void *unavailable = (void *)(uintptr_t)1;
    CUdriverProcAddressQueryResult query_status = CU_GET_PROC_ADDRESS_SUCCESS;
    void *image = NULL;
    size_t image_size = 0;
    unsigned int count = UINT32_MAX;
    int passed = 0;

    const int catalog = argc >= 2 && strcmp(argv[1], "--catalog") == 0;
    if (catalog ? argc < 3 : argc != 2) {
        fprintf(stderr, "usage: %s vector_add.sm_86.cubin | --catalog image.cubin [...]\n",
                argv[0]);
        return EXIT_FAILURE;
    }
    if (!catalog && !read_image(argv[1], &image, &image_size)) {
        perror(argv[1]);
        goto cleanup;
    }
    if (!check(cuInit(0), "cuInit") ||
        !check(cuDeviceGet(&device, 0), "cuDeviceGet") ||
        !check(cuDevicePrimaryCtxRetain(&context, device),
               "cuDevicePrimaryCtxRetain") ||
        !check(cuCtxSetCurrent(context), "cuCtxSetCurrent"))
        goto cleanup;

    if (catalog) {
        int major = 0, minor = 0;
        size_t total_functions = 0;
        if (!check(cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                                        device), "compute capability major") ||
            !check(cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                                        device), "compute capability minor"))
            goto cleanup;
        const int target = major * 10 + minor;
        int loaded = 0;
        for (int index = 2; index < argc; ++index)
            loaded += check_module(argv[index], target, &total_functions);
        passed = loaded == argc - 2;
        printf("%s sm_%d module import and enumeration: %d/%d images, %zu kernel entries\n",
               passed ? "PASS" : "FAIL", target, loaded, argc - 2, total_functions);
        goto cleanup;
    }
    if (!check(cuModuleLoadData(&module, image), "cuModuleLoadData"))
        goto cleanup;

    if (!check_resolver("cuModuleGetFunctionCount", 12040,
                        (void *)cuModuleGetFunctionCount) ||
        !check_resolver("cuModuleEnumerateFunctions", 12040,
                        (void *)cuModuleEnumerateFunctions) ||
        !check_resolver("cuFuncGetModule", 11000, (void *)cuFuncGetModule) ||
        !check_resolver("cuFuncGetName", 12030, (void *)cuFuncGetName))
        goto cleanup;
    if (!check(cuGetProcAddress_v2("cuModuleGetFunctionCount", &unavailable,
                                  12030, 0, &query_status),
               "cuGetProcAddress_v2 older module query") || unavailable ||
        query_status != CU_GET_PROC_ADDRESS_VERSION_NOT_SUFFICIENT) {
        fprintf(stderr, "FAIL resolver rejected older query version\n");
        goto cleanup;
    }

    if (!check(cuModuleGetFunctionCount(&count, module),
               "cuModuleGetFunctionCount") || count != 1) {
        fprintf(stderr, "FAIL function count is %u, expected 1\n", count);
        goto cleanup;
    }
    if (cuModuleGetFunctionCount(NULL, module) != CUDA_ERROR_INVALID_VALUE ||
        cuModuleEnumerateFunctions(NULL, 1, module) != CUDA_ERROR_INVALID_VALUE ||
        !check(cuModuleEnumerateFunctions(&zero_capacity, 0, module),
               "cuModuleEnumerateFunctions zero capacity") ||
        zero_capacity != (CUfunction)(uintptr_t)1) {
        fprintf(stderr, "FAIL module function query argument validation\n");
        goto cleanup;
    }
    if (!check(cuModuleEnumerateFunctions(&enumerated, 1, module),
               "cuModuleEnumerateFunctions") ||
        !check(cuModuleGetFunction(&named, module, "vector_add"),
               "cuModuleGetFunction") || enumerated != named)
        goto cleanup;
    if (!check(cuFuncGetName(&function_name, enumerated), "cuFuncGetName") ||
        !function_name || strcmp(function_name, "vector_add") != 0 ||
        !check(cuFuncGetModule(&function_module, enumerated), "cuFuncGetModule") ||
        function_module != module) {
        fprintf(stderr, "FAIL function name/module query result\n");
        goto cleanup;
    }
    puts("PASS CUDA 12.9 module function count/enumeration, function name/module, and resolver versions");
    passed = 1;

cleanup:
    if (module && !check(cuModuleUnload(module), "cuModuleUnload"))
        passed = 0;
    if (context) {
        (void)cuCtxSetCurrent(NULL);
        if (!check(cuDevicePrimaryCtxRelease(device), "cuDevicePrimaryCtxRelease"))
            passed = 0;
    }
    free(image);
    return passed ? EXIT_SUCCESS : EXIT_FAILURE;
}
