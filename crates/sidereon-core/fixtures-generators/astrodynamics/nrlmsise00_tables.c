#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* The pinned definitions themselves, compiled only here, so each table's
   dimensions are those of its definition (ptm is defined with 50 elements
   although nrlmsise-00.c declares it with 10). */
#include "nrlmsise-00_data.c"

static size_t emitted;

/* One header record with the dimensions, then every element of the storage in
   row-major order, implicit zero fill included, as its binary64 word. */
static void emit_table(const char *name, size_t rows, size_t columns, int matrix,
                       const double *first, size_t bytes) {
    if (rows * columns * sizeof(double) != bytes) exit(EXIT_FAILURE);
    printf("table %s %zu", name, rows);
    if (matrix) printf(" %zu", columns);
    putchar('\n');
    const unsigned char *storage = (const unsigned char *)first;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t column = 0; column < columns; ++column) {
            uint64_t word;
            memcpy(&word, storage + (row * columns + column) * sizeof word, sizeof word);
            printf("%s %zu", name, row);
            if (matrix) printf(" %zu", column);
            printf(" %016" PRIx64 "\n", word);
            ++emitted;
        }
    }
}

#define VECTOR(t) emit_table(#t, sizeof(t) / sizeof((t)[0]), 1, 0, &(t)[0], sizeof(t))
#define MATRIX(t)                                                                  \
    emit_table(#t, sizeof(t) / sizeof((t)[0]), sizeof((t)[0]) / sizeof((t)[0][0]), 1, \
               &(t)[0][0], sizeof(t))

void emit_coefficients(void) {
    puts("# NRLMSISE-00 release 20041227, a5f81be6c8802e9014f94457b41d3484673e0bfb");
    puts("# nrlmsise-00_data.c definitions in declaration order, read before any evaluation");
    puts("# table <name> <dimensions>, then <name> <indices> <binary64 word> per element");
    VECTOR(pt);
    MATRIX(pd);
    VECTOR(ps);
    MATRIX(pdl);
    VECTOR(ptm);
    MATRIX(pdm);
    MATRIX(ptl);
    MATRIX(pma);
    VECTOR(sam);
    VECTOR(pavgm);
    printf("end %zu\n", emitted);
}
