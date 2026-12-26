#include "../cubin_elf.h"
#include "../cubin_entries.h"
#include "../device_target.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void make_cubin_header(uint8_t image[64], uint8_t abi_version,
                              uint32_t flags)
{
    memset(image, 0, 64);
    image[0] = 0x7f;
    image[1] = 'E';
    image[2] = 'L';
    image[3] = 'F';
    image[4] = 2; /* ELFCLASS64 */
    image[5] = 1; /* ELFDATA2LSB */
    image[6] = 1; /* EV_CURRENT */
    image[8] = abi_version; /* EI_ABIVERSION */
    image[0x10] = 2; /* ET_EXEC */
    image[0x12] = 190; /* EM_CUDA */
    image[0x30] = (uint8_t)flags;
    image[0x31] = (uint8_t)(flags >> 8);
    image[0x32] = (uint8_t)(flags >> 16);
    image[0x33] = (uint8_t)(flags >> 24);
}

static void write_le32(uint8_t *bytes, uint32_t value)
{
    for (size_t offset = 0; offset < 4; ++offset)
        bytes[offset] = (uint8_t)(value >> (offset * 8));
}

static bool test_nvk_import_sm(void)
{
    enum { header_bytes = 64, section_count = 2, names_offset = 192 };
    uint8_t image[names_offset + 1] = {0};
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x00340556));
    image[7] = 0x33;
    write_le32(image + 0x28, header_bytes);
    image[0x3a] = header_bytes;
    image[0x3c] = section_count;
    image[0x3e] = 1;
    uint8_t *strings = image + 2 * header_bytes;
    write_le32(strings + 4, 3);
    write_le32(strings + 24, names_offset);
    write_le32(strings + 32, 1);
    uint8_t original[sizeof(image)];
    memcpy(original, image, sizeof(image));
    uint8_t *view = NULL;
    bool passed = nvk_cuda_cubin_nvk_import_view(image, sizeof(image), &view) == CUDA_SUCCESS &&
                  view && view[0x32] == 86 &&
                  memcmp(image, original, sizeof(image)) == 0 &&
                  memcmp(view, image, 0x32) == 0 &&
                  memcmp(view + 0x33, image + 0x33, sizeof(image) - 0x33) == 0;
    free(view);
    view = NULL;
    image[0x32] = 86;
    passed = passed &&
             nvk_cuda_cubin_nvk_import_view(image, sizeof(image), &view) == CUDA_SUCCESS &&
             !view;
    free(view);
    view = NULL;
    image[0x30] = 52;
    passed = passed && !nvk_cubin_elf_has_native_target(image, sizeof(image)) &&
             nvk_cuda_cubin_nvk_import_view(image, sizeof(image), &view) == CUDA_SUCCESS &&
             !view;
    free(view);
    return passed;
}

static bool test_nvk_import_mercury_suffix(void)
{
    enum { section_count = 4097, header_size = 64, native_count = 4 };
    static const char names[] = "\0.shstrtab\0.text.test\0.symtab\0.nv.merc.test";
    const size_t names_offset = (section_count + 1) * header_size;
    const size_t symbols_offset = names_offset + sizeof(names);
    const size_t image_size = symbols_offset + 24;
    uint8_t *image = calloc(1, image_size);
    if (!image)
        return false;
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06007802));
    write_le32(image + 0x28, header_size);
    image[0x3a] = header_size;
    image[0x3c] = (uint8_t)section_count;
    image[0x3d] = section_count >> 8;
    image[0x3e] = 1;
    uint8_t *sections = image + header_size;
    uint8_t *strings = sections + header_size;
    uint8_t *code = sections + 2 * header_size;
    uint8_t *symbols = sections + 3 * header_size;
    write_le32(strings, 1);
    write_le32(strings + 4, 3);
    write_le32(strings + 24, (uint32_t)names_offset);
    write_le32(strings + 32, sizeof(names));
    write_le32(code, sizeof("\0.shstrtab"));
    write_le32(code + 4, 1);
    write_le32(code + 8, 6);
    write_le32(symbols, sizeof("\0.shstrtab\0.text.test"));
    write_le32(symbols + 4, 2);
    write_le32(symbols + 24, (uint32_t)symbols_offset);
    write_le32(symbols + 32, 24);
    write_le32(symbols + 40, 1);
    write_le32(symbols + 56, 24);
    memcpy(image + names_offset, names, sizeof(names));
    for (size_t index = native_count; index < section_count; ++index) {
        uint8_t *tail = sections + index * header_size;
        write_le32(tail, sizeof("\0.shstrtab\0.text.test\0.symtab"));
        write_le32(tail + 4, 1);
    }

    uint8_t *view = NULL;
    bool passed = nvk_cuda_cubin_nvk_import_view(image, image_size, &view) == CUDA_SUCCESS &&
                  view && view[0x3c] == native_count && view[0x3d] == 0 &&
                  image[0x3d] == section_count >> 8 &&
                  memcmp(image, view, 0x3c) == 0 &&
                  memcmp(image + 0x3e, view + 0x3e, image_size - 0x3e) == 0;
    free(view);
    view = NULL;

    /* Keep the original view when a native symbol refers to the suffix. */
    image[symbols_offset + 6] = native_count;
    passed = passed &&
             nvk_cuda_cubin_nvk_import_view(image, image_size, &view) == CUDA_SUCCESS &&
             !view;
    free(view);
    free(image);
    return passed;
}

int main(int argc, char **argv)
{
    uint8_t image[64];

    /* ABI 7: low-byte EF_CUDA_SM86, virtual SM 52 in bits 16-23. */
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x00340556));
    if (!nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 physical sm_86 / virtual sm_52 was rejected\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x00560534));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 physical sm_52 / virtual sm_86 was accepted\n", stderr);
        return 1;
    }

    /* ABI 8: physical-SM field moves to bits 8-15; virtual SM stays high. */
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06345604));
    if (!nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 physical sm_86 / virtual sm_52 was rejected\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06563404));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 physical sm_52 / virtual sm_86 was accepted\n", stderr);
        return 1;
    }

    make_cubin_header(image, 6, UINT32_C(0x00560556));
    if (nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("unsupported ELF ABI version was accepted\n", stderr);
        return 1;
    }

    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V1, UINT32_C(0x004b0559));
    if (nvk_cubin_elf_physical_sm(image, sizeof(image)) != 89 ||
        !nvk_cubin_elf_has_native_target(image, sizeof(image)) ||
        nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 7 sm_89 Gist header was misidentified\n", stderr);
        return 1;
    }
    make_cubin_header(image, NVK_CUDA_ELF_ABI_VERSION_V2, UINT32_C(0x06565904));
    if (nvk_cubin_elf_physical_sm(image, sizeof(image)) != 89 ||
        !nvk_cubin_elf_has_native_target(image, sizeof(image)) ||
        nvk_cubin_elf_is_sm86(image, sizeof(image))) {
        fputs("ABI 8 sm_89 with an sm_86 PTX marker was misidentified\n", stderr);
        return 1;
    }
    if (nvk_cuda_device_sm(0x10de, 0x1e87) != 75 ||
        nvk_cuda_device_sm_named(0x10de, 0x1e07, "NVIDIA GeForce RTX 2080 Ti (NVK TU102)") != 75 ||
        nvk_cuda_device_sm(0x10de, 0x2206) != 86 ||
        nvk_cuda_device_sm(0x10de, 0x2803) != 89 ||
        nvk_cuda_device_sm(0x10de, 0x2805) != 89 ||
        nvk_cuda_device_sm_named(0x10de, 0x28a0, "GeForce RTX 4060 Laptop GPU") != 89 ||
        nvk_cuda_device_sm(0x10de, 0x2c02) != 120 ||
        nvk_cuda_device_sm(0x10de, 0x2d05) != 120 ||
        nvk_cuda_device_sm(0x10de, 0x2f06) != 120 ||
        nvk_cuda_device_sm(0x10de, 0x2804) != 0 ||
        nvk_cuda_device_sm(0x1002, 0x2803) != 0 ||
        nvk_cuda_device_sm_named(0x8086, 0x28a0, "GeForce RTX 4060 Laptop GPU") != 0 ||
        nvk_cuda_device_sm(0x1002, 0x2d05) != 0 ||
        nvk_cuda_device_sm(0x1002, 0x2f06) != 0) {
        fputs("PCI-to-SM mapping mismatch\n", stderr);
        return 1;
    }
    puts("PASS ABI 7/8 physical and virtual SM selection and PCI mapping");
    if (nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2803),
                                          96u * 1024u) != 96u * 1024u ||
        nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2805),
                                          128u * 1024u) != 99u * 1024u ||
        nvk_cuda_device_optin_shared_limit(86, 128u * 1024u) != 99u * 1024u ||
        nvk_cuda_device_optin_shared_limit(75, 128u * 1024u) != 48u * 1024u ||
        nvk_cuda_device_optin_shared_limit(75, 32u * 1024u) != 32u * 1024u ||
        nvk_cuda_device_optin_shared_limit(89, 0) != 0 ||
        nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2f06),
                                          48u * 1024u) != 48u * 1024u ||
        nvk_cuda_device_optin_shared_limit(nvk_cuda_device_sm(0x10de, 0x2c02),
                                          128u * 1024u) != 99u * 1024u ||
        nvk_cuda_device_optin_shared_limit(120, 0) != 0 ||
        nvk_cuda_device_optin_shared_limit(0, 48u * 1024u) != 0) {
        fputs("device opt-in shared-memory limit mismatch\n", stderr);
        return 1;
    }
    puts("PASS Ampere, Ada and Blackwell opt-in limits respect NVK and architecture");
    if (!test_nvk_import_sm()) {
        fputs("legacy NVK import view lost the physical CUDA target\n", stderr);
        return 1;
    }
    puts("PASS legacy NVK import exposes the physical SM only in the renderer copy");
    if (!test_nvk_import_mercury_suffix()) {
        fputs("NVK import view did not preserve native section references\n", stderr);
        return 1;
    }
    puts("PASS NVK import trims only a self-contained Mercury suffix");
    if (argc == 2) {
        FILE *input = fopen(argv[1], "rb");
        if (!input) {
            perror(argv[1]);
            return 1;
        }
        size_t count = fread(image, 1, sizeof(image), input);
        fclose(input);
        if (nvk_cubin_elf_physical_sm(image, count) != 89) {
            fputs("expected a native sm_89 cubin\n", stderr);
            return 1;
        }
        puts("PASS sample ELF header reports native sm_89");
    }
    return 0;
}
