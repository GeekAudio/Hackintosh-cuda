#ifndef NVK_CUDA_PTX_ADDRESS_WINDOWS_H
#define NVK_CUDA_PTX_ADDRESS_WINDOWS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

static bool skip_space_and_comments(const unsigned char *data, size_t size,
                                    size_t *offset) {
    for (;;) {
        while (*offset < size &&
               (data[*offset] == ' ' || data[*offset] == '\t' ||
                data[*offset] == '\r' || data[*offset] == '\n' ||
                data[*offset] == '\f' || data[*offset] == '\v'))
            ++*offset;
        if (*offset + 1u < size && data[*offset] == '/' &&
            data[*offset + 1u] == '/') {
            *offset += 2u;
            while (*offset < size && data[*offset] != '\n')
                ++*offset;
            continue;
        }
        if (*offset + 1u < size && data[*offset] == '/' &&
            data[*offset + 1u] == '*') {
            *offset += 2u;
            while (*offset + 1u < size &&
                   !(data[*offset] == '*' && data[*offset + 1u] == '/'))
                ++*offset;
            if (*offset + 1u >= size)
                return false;
            *offset += 2u;
            continue;
        }
        return true;
    }
}

static bool ascii_alpha(unsigned char value) {
    return (value >= 'a' && value <= 'z') ||
           (value >= 'A' && value <= 'Z');
}

static bool ptx_identifier_start(unsigned char value) {
    return ascii_alpha(value) || value == '_' || value == '$';
}

static bool ptx_identifier_continue(unsigned char value) {
    return ptx_identifier_start(value) || (value >= '0' && value <= '9');
}

static bool skip_ptx_string(const unsigned char *data, size_t size,
                            size_t *offset) {
    if (!data || !offset || *offset >= size || data[*offset] != '"')
        return false;
    ++*offset;
    while (*offset < size) {
        if (data[*offset] == '\\') {
            ++*offset;
            if (*offset >= size)
                return false;
            ++*offset;
        } else if (data[*offset] == '"') {
            ++*offset;
            return true;
        } else {
            ++*offset;
        }
    }
    return false;
}

/* NVK on sm_86 programs the shared and local windows at these bases. Some
 * renderers do not populate the CUDA constants used by ptxas for cvta. Lower
 * the conversion in PTX so the binary also works with those renderers. */
struct ptx_window_op {
    const char *opcode;
    const char *base;
    size_t dest, dest_size, terminator;
    bool symbol;
};

static bool ptx_operand(const unsigned char *source, size_t size, size_t *offset)
{
    if (*offset < size && source[*offset] == '%')
        ++*offset;
    if (*offset >= size || !ptx_identifier_start(source[*offset]))
        return false;
    do {
        ++*offset;
    } while (*offset < size && ptx_identifier_continue(source[*offset]));
    return true;
}

static bool ptx_window_conversion(const unsigned char *source, size_t size,
                                  size_t start, size_t end,
                                  struct ptx_window_op *op)
{
    const unsigned char *token = source + start;
    const size_t length = end - start;
    if (length < 14 || memcmp(token, "cvta.", 5))
        return false;
    const bool reverse = !memcmp(token + 5, "to.", 3);
    const size_t space_start = reverse ? 8 : 5;
    const size_t space_length = length - space_start - 4;
    const unsigned char *space = token + space_start;
    if (space_length == 5 && !memcmp(space, "local", 5))
        op->base = ", 0xff000000";
    else if ((space_length == 6 && !memcmp(space, "shared", 6)) ||
             (space_length == 11 && !memcmp(space, "shared::cta", 11)))
        op->base = ", 0xfe000000";
    else
        return false;
    if (!memcmp(source + end - 4, ".u64", 4))
        op->opcode = reverse ? "sub.u64" : "add.u64";
    else if (!memcmp(source + end - 4, ".u32", 4))
        op->opcode = reverse ? "sub.u32" : "add.u32";
    else
        return false;

    size_t pos = end;
    if (!skip_space_and_comments(source, size, &pos))
        return false;
    op->dest = pos;
    if (!ptx_operand(source, size, &pos))
        return false;
    op->dest_size = pos - op->dest;
    if (!skip_space_and_comments(source, size, &pos) ||
        pos >= size || source[pos++] != ',' ||
        !skip_space_and_comments(source, size, &pos) || pos >= size)
        return false;
    op->symbol = !reverse && source[pos] != '%';
    if (!ptx_operand(source, size, &pos) ||
        !skip_space_and_comments(source, size, &pos))
        return false;
    if (op->symbol && pos < size && source[pos] == '+') {
        ++pos;
        if (!skip_space_and_comments(source, size, &pos) || pos >= size ||
            source[pos] < '0' || source[pos] > '9')
            return false;
        while (pos < size && ptx_identifier_continue(source[pos]))
            ++pos;
        if (!skip_space_and_comments(source, size, &pos))
            return false;
    }
    op->terminator = pos;
    return pos < size && source[pos] == ';';
}

struct ptx_buffer {
    unsigned char *data;
    size_t size, capacity, limit;
};

static bool ptx_append(struct ptx_buffer *out, const void *data, size_t count)
{
    if (!count)
        return true;
    if (count > out->limit - out->size)
        return false;
    const size_t required = out->size + count;
    if (required > out->capacity) {
        const size_t growth = out->capacity / 2 + 4096;
        out->capacity = growth > out->limit - required
                      ? out->limit : required + growth;
        unsigned char *new_data = realloc(out->data, out->capacity);
        if (!new_data)
            return false;
        out->data = new_data;
    }
    memcpy(out->data + out->size, data, count);
    out->size += count;
    return true;
}

static bool nvk_ptx_address_windows(const unsigned char *source, size_t length,
                                    size_t limit, unsigned char **replacement,
                                    size_t *replacement_size)
{
    *replacement = NULL;
    *replacement_size = length;
    if (!source || !length)
        return true;
    if (length > limit)
        return false;

    /* Avoid a full tokenization of common modules with no conversions. */
    size_t pos = 0;
    while (length - pos >= 5) {
        const unsigned char *c = memchr(source + pos, 'c', length - pos - 4);
        if (!c)
            return true;
        if (!memcmp(c, "cvta.", 5))
            break;
        pos = (size_t)(c - source) + 1;
    }
    if (length - pos < 5)
        return true;

    pos = 0;
    size_t copied = 0;
    struct ptx_buffer output = {.limit = limit};
    while (pos < length) {
        if (!skip_space_and_comments(source, length, &pos) || pos == length)
            break;
        if (source[pos] == '"') {
            if (!skip_ptx_string(source, length, &pos))
                break;
            continue;
        }
        const size_t predicate = pos;
        if (source[pos] == '@') {
            ++pos;
            if (pos < length && source[pos] == '!')
                ++pos;
            if (!ptx_operand(source, length, &pos) ||
                !skip_space_and_comments(source, length, &pos) || pos == length)
                continue;
        }
        if (source[pos] == '"')
            continue;
        if (!ptx_identifier_continue(source[pos]) && source[pos] != '.' &&
            source[pos] != '%') {
            ++pos;
            continue;
        }
        const size_t start = pos++;
        while (pos < length && (ptx_identifier_continue(source[pos]) ||
               source[pos] == '.' || (source[pos] == ':' && pos + 1 < length &&
               (source[pos + 1] == ':' || source[pos - 1] == ':'))))
            ++pos;
        struct ptx_window_op op;
        if (source[start] != 'c' ||
            !ptx_window_conversion(source, length, start, pos, &op))
            continue;

        /* A named object or object+offset must first be materialized by mov.
         * Predicate both instructions, including when the destination is live. */
        if (!ptx_append(&output, source + copied, start - copied))
            goto fail;
        if (op.symbol &&
            (!ptx_append(&output, "mov", 3) ||
             !ptx_append(&output, source + pos - 4, op.terminator - pos + 4) ||
             !ptx_append(&output, "; ", 2) ||
             !ptx_append(&output, source + predicate, start - predicate)))
            goto fail;
        if (!ptx_append(&output, op.opcode, strlen(op.opcode)))
            goto fail;
        if (op.symbol) {
            if (!ptx_append(&output, " ", 1) ||
                !ptx_append(&output, source + op.dest, op.dest_size) ||
                !ptx_append(&output, ", ", 2) ||
                !ptx_append(&output, source + op.dest, op.dest_size))
                goto fail;
        } else if (!ptx_append(&output, source + pos, op.terminator - pos)) {
            goto fail;
        }
        if (!ptx_append(&output, op.base, strlen(op.base)))
            goto fail;
        copied = op.terminator;
        pos = op.terminator + 1;
    }
    if (output.data) {
        if (!ptx_append(&output, source + copied, length - copied))
            goto fail;
        *replacement_size = output.size;
        *replacement = output.data;
    }
    return true;
fail:
    free(output.data);
    return false;
}

#endif
