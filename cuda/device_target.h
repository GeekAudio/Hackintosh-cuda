#ifndef NVK_CUDA_DEVICE_TARGET_H
#define NVK_CUDA_DEVICE_TARGET_H

#include <stdint.h>
#include <string.h>

/* NVIDIA publishes distinct PCI IDs for the supported board variants. */
static inline unsigned nvk_cuda_device_sm(uint32_t vendor, uint32_t device)
{
    if (vendor != 0x10de)
        return 0;
    switch (device) {
    case 0x1e87: return 75; /* GeForce RTX 2080 (TU104) */
    case 0x2206: return 86; /* GeForce RTX 3080 10 GB (GA102) */
    case 0x2803:
    case 0x2805: return 89; /* GeForce RTX 4060 Ti (AD106) */
    case 0x28a0: return 89; /* GeForce RTX 4060 Laptop (AD107) */
    case 0x2c02: return 120; /* GeForce RTX 5080 (GB203) */
    case 0x2d05:
    case 0x2f06: return 120; /* GeForce RTX 5060 */
    default: return 0;
    }
}

/* CUDA SM 8.6, 8.9 and 12.0 allow at most 99 KiB per block after opt-in.
 * The active NVK implementation can expose a lower workgroup limit. */
static inline uint32_t nvk_cuda_device_optin_shared_limit(
    unsigned sm, uint32_t backend_limit)
{
    if (sm != 75 && sm != 86 && sm != 89 && sm != 120)
        return 0;
    /* Turing hardware lets one block address 64 KiB, but NVK launches above
     * 48 KiB never complete on TU104, so the opt-in stays at the default. */
    const uint32_t architectural_limit = sm == 75 ? 48u * 1024u : 99u * 1024u;
    return backend_limit < architectural_limit ? backend_limit : architectural_limit;
}

/* NVK names every device "<marketing name> (NVK <chip>)", for example
 * "NVIDIA GeForce RTX 5060 (NVK GB206)". The chip family fixes the compute
 * capability, so boards missing from the PCI table above (other RTX 5060
 * variants such as 10de:2d05, RTX 5070/5090, other GA10x/AD10x boards)
 * still resolve without a new release. */
static inline unsigned nvk_cuda_chip_sm(const char *name)
{
    const char *chip = name ? strstr(name, "(NVK ") : NULL;
    if (!chip)
        return 0;
    chip += 5;
    if (!strncmp(chip, "TU1", 3))
        return 75;
    if (!strncmp(chip, "GA10", 4))
        return chip[4] == '0' ? 80 : 86;
    if (!strncmp(chip, "AD10", 4))
        return 89;
    if (!strncmp(chip, "GB20", 4))
        return 120;
    return 0;
}

static inline unsigned nvk_cuda_device_sm_named(uint32_t vendor, uint32_t device,
                                                const char *name)
{
    if (vendor != 0x10de)
        return 0;
    const unsigned sm = nvk_cuda_device_sm(vendor, device);
    return sm ? sm : nvk_cuda_chip_sm(name);
}

#endif
