#include "ptx_address_windows.h"

#include <stdio.h>

static int check(const char *source, const char *expected)
{
    const size_t length = strlen(source);
    const size_t required = strlen(expected);
    for (size_t nul = 0; nul <= 1; ++nul) {
        unsigned char *out = NULL;
        size_t size;
        if (!nvk_ptx_address_windows((const unsigned char *)source, length + nul,
                                     length + required + 1, &out, &size) ||
            (!!out != (strcmp(source, expected) != 0)) ||
            size != required + nul ||
            memcmp(out ? out : (const unsigned char *)source, expected, size)) {
            fprintf(stderr, "Unexpected PTX conversion of %s\n", source);
            free(out);
            return 0;
        }
        free(out);
        if (required > length &&
            (nvk_ptx_address_windows((const unsigned char *)source, length + nul,
                                     required + nul - 1, &out, &size) || out)) {
            fprintf(stderr, "PTX expansion exceeded its limit for %s\n", source);
            free(out);
            return 0;
        }
    }
    return 1;
}

int main(void)
{
    const char *unchanged[] = {
        "", "mov.u32 %x, %tid.x;",
        "// cvta.local.u64 %q, %r;\n/* cvta.to.shared.u32 a, b; */",
        ".file 1 \"a\\\" cvta.shared.u64 d, x;\"",
        "cvta.global.u64 a, b; cvta.to.const.u64 a, b;",
        "cvta.shared::cluster.u64 %x, %y; cvta.param::entry.u64 a, b;",
        "%cvta.local.u64 %x, %y; not_cvta.local.u64 %x, %y;",
        "cvta.local.u64 ; cvta.shared.u64 %dst, ; cvta.local.u64 d, %a",
        "cvta.local.f32 a, b; cvta.to.local.u32 a, b + 8;",
        "/* cvta.local.u64 %q, %r;", "\"cvta.local.u64 x, y;",
    };
    for (size_t i = 0; i < sizeof(unchanged) / sizeof(unchanged[0]); ++i)
        if (!check(unchanged[i], unchanged[i]))
            return 1;
    if (!check("L: @!%p1 cvta.local.u64 %SP, %SPL;",
               "L: @!%p1 add.u64 %SP, %SPL, 0xff000000;") ||
        !check("cvta.shared::cta.u32 %d, %s; cvta.to.shared.u32 %s, %d;",
               "add.u32 %d, %s, 0xfe000000; sub.u32 %s, %d, 0xfe000000;") ||
        !check("cvta.to.local.u64 /*dest*/ a, //src\n b;",
               "sub.u64 /*dest*/ a, //src\n b, 0xff000000;") ||
        !check("@p cvta.shared.u64 d, array;",
               "@p mov.u64 d, array; @p add.u64 d, d, 0xfe000000;") ||
        !check("@!%q cvta.local.u32 %d, buf + 0x10;",
               "@!%q mov.u32 %d, buf + 0x10; @!%q add.u32 %d, %d, 0xff000000;") ||
        !check(".file 2 \"cvta.shared.u64 d, s;\"\ncvta.shared.u64 %a, %b;",
               ".file 2 \"cvta.shared.u64 d, s;\"\nadd.u64 %a, %b, 0xfe000000;"))
        return 1;
    puts("PASS PTX local/shared conversions, predicates, symbol offsets, "
         "comments, strings, bounds and optional NUL");
    return 0;
}
