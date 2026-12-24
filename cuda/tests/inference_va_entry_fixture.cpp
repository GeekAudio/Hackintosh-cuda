#include "../inference/va-entry.h"
#include "../va_guard.h"

#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static constexpr uint64_t base = 0x200000000;
static constexpr uint64_t span = 0x1000000000;
static constexpr uint64_t occupation = 0x201064000;
static constexpr uint64_t occupation_size = 0x28000;

static bool inaccessible(uint64_t address)
{
    mach_vm_address_t start = address;
    mach_vm_size_t size = 0;
    vm_region_basic_info_data_64_t info = {};
    mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object = MACH_PORT_NULL;
    kern_return_t kr = mach_vm_region(mach_task_self(), &start, &size, VM_REGION_BASIC_INFO_64,
                                      reinterpret_cast<vm_region_info_t>(&info), &info_count, &object);
    if (object != MACH_PORT_NULL)
        mach_port_deallocate(mach_task_self(), object);
    return kr == KERN_SUCCESS && start <= address && size > address - start &&
           info.protection == VM_PROT_NONE && info.max_protection == VM_PROT_NONE;
}

int main(int argc, char **argv)
{
    const char *simulate = getenv("TEST_COLLISION_MODE");
    if (simulate && (!strcmp(simulate, "always") ||
        (!strcmp(simulate, "once") && !getenv("NVK_INFERENCE_ENTRY_RETRY")))) {
        mach_vm_address_t map = occupation;
        if (mach_vm_allocate(mach_task_self(), &map, occupation_size, VM_FLAGS_FIXED) != KERN_SUCCESS ||
            map != occupation) {
            fputs("fixture could not acquire synthetic occupation\n", stderr);
            return 99;
        }
    }

    if (nvk_inference_va_entry(argv))
        return 1;
    if (getenv("NVK_INFERENCE_ENTRY_RETRY"))
        return 3;

    /* Model stand-in from here: verify same driver's context reservation
     * shares the complete startup mapping and cannot drop its protections. */
    const char *driver = getenv("NVK_INFERENCE_ENTRY_DRIVER");
    void *same_handle = dlopen(driver, RTLD_NOW | RTLD_LOCAL | RTLD_FIRST);
    if (!same_handle) return 4;
    using reserve_fn = int (*)(nvkCudaVaGuard *, uint64_t, uint64_t, char *, size_t);
    using release_fn = int (*)(nvkCudaVaGuard *, char *, size_t);
    auto reserve = (reserve_fn)dlsym(same_handle, "nvkCudaVaGuardReserve");
    auto release = (release_fn)dlsym(same_handle, "nvkCudaVaGuardRelease");
    if (!reserve || !release) return 5;
    nvkCudaVaGuard guard = {};
    char error[256] = {};
    if (!inaccessible(base) || !inaccessible(occupation) || !inaccessible(base + span - 1) ||
        reserve(&guard, base, span, error, sizeof(error)) || release(&guard, error, sizeof(error)) ||
        !inaccessible(base) || !inaccessible(occupation) || !inaccessible(base + span - 1)) {
        fprintf(stderr, "shared guard/protection failure: %s\n", error);
        return 6;
    }

    // A real program only enters the model after the start guard. Input
    // and stdout from that stage must never be replayed on re-exec.
    char input[64];
    if (argc != 2 || strcmp(argv[1], "arg with spaces") ||
        !fgets(input, sizeof(input), stdin) || strcmp(input, "unique input\n"))
        return 7;
    fputs("MODEL_ONCE\n", stdout);
    return getenv("TEST_MODEL_FAILURE") ? 42 : 0;
}
