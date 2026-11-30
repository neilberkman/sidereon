#ifndef RTKLIB_BITS_H
#define RTKLIB_BITS_H
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void print_bits_vector(const double *values, int length)
{
    putchar('[');
    for (int i = 0; i < length; i++) {
        if (i) putchar(',');
        print_bits(values[i]);
    }
    putchar(']');
}
#ifdef ORACLE_COMPILER_FLAGS
#define RTKLIB_BUILD_PROVENANCE \
    "\"compiler_flags\":\"" ORACLE_COMPILER_FLAGS "\",\"libm\":\"0.2.16\""
#endif
#endif
