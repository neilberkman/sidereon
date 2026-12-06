/*
 * CSPICE N0067 SPKR02/SPKE02 and SPKR03/SPKE03 states for the type 2 and
 * type 3 test segments of gen_chebyshev_coverage.py, whose descriptor covers
 * -11 s through 25 s. Each input line holds an SPK type and an ET in
 * hexadecimal binary64 bits. Each output line repeats them, followed by the
 * position in AU and velocity in AU/day, or by "refused" when CSPICE would
 * read a record outside the segment.
 *
 * Build with contraction disabled and the portable libm header:
 *
 *   for name in spkr02 spkr03 spke02 spke03 chbint chbval; do
 *       cc -O2 -ffp-contract=off -fno-fast-math -include <portable-math>/math.h \
 *           -I <cspice>/include -c <cspice>/src/cspice/$name.c -o $name.o
 *   done
 *   cc -O2 -ffp-contract=off -fno-fast-math -include <portable-math>/math.h \
 *       -I <cspice>/include gen_chebyshev_coverage.c spk*.o chb*.o \
 *       <libgeometry_oracle_math.so> -lm -o gen_chebyshev_coverage
 */
#include "f2c.h"
#undef abs
#include <inttypes.h>
#include <setjmp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern int spkr02_(integer *, doublereal *, doublereal *, doublereal *);
extern int spkr03_(integer *, doublereal *, doublereal *, doublereal *);
extern int spke02_(doublereal *, doublereal *, doublereal *);
extern int spke03_(doublereal *, doublereal *, doublereal *);

static const double type2[] = {5, 5, 1, 2, 3, -4, .5, -1, 7, 0, 0,
                               15, 5, 10, -1, 0, 20, 2, 1, -3, 4, -2,
                               0, 10, 11, 2};
static const double type3[] = {5, 5, 1, 2, 3, -4, 5, .5, .1, .2, -.3, 0, 1, -1,
                               15, 5, 10, 1, 20, -2, -5, 3, 1, 1, 2, -3, 4, .25,
                               0, 10, 14, 2};
static const doublereal *words;
static integer last;
static jmp_buf outside;

int dafus_(doublereal *packed, integer *nd, integer *ni, doublereal *d, integer *i) {
    (void)packed;
    if (*nd != 2 || *ni != 6) abort();
    d[0] = -11;
    d[1] = 25;
    i[4] = 1;
    i[5] = last;
    return 0;
}

int dafgda_(integer *handle, integer *first, integer *end, doublereal *dest) {
    (void)handle;
    if (*first < 1 || *end > last || *end < *first) longjmp(outside, 1);
    memcpy(dest, words + *first - 1, (size_t)(*end - *first + 1) * sizeof(*dest));
    return 0;
}

int chkin_(char *f, ftnlen n) { (void)f; (void)n; return 0; }
int chkout_(char *f, ftnlen n) { (void)f; (void)n; return 0; }
logical return_(void) { return FALSE_; }
int setmsg_(char *f, ftnlen n) { (void)f; (void)n; abort(); }
int sigerr_(char *f, ftnlen n) { (void)f; (void)n; abort(); }
int errdp_(char *f, doublereal *d, ftnlen n) { (void)f; (void)d; (void)n; abort(); }
int errint_(char *f, integer *i, ftnlen n) { (void)f; (void)i; (void)n; abort(); }

static uint64_t bits(double x) {
    uint64_t u;
    memcpy(&u, &x, sizeof(u));
    return u;
}

int main(void) {
    const double au = 149597870.7, day = 86400.0;
    int type;
    uint64_t et_bits;
    while (scanf("%d %" SCNx64, &type, &et_bits) == 2) {
        integer handle = 1;
        doublereal descriptor[5] = {0}, record[64], state[6], et;
        memcpy(&et, &et_bits, sizeof(et));
        words = type == 2 ? type2 : type3;
        last = type == 2 ? (integer)(sizeof(type2) / sizeof(*words))
                         : (integer)(sizeof(type3) / sizeof(*words));
        printf("%d %016" PRIx64, type, et_bits);
        if (setjmp(outside)) {
            puts(" refused");
            continue;
        }
        if (type == 2) {
            spkr02_(&handle, descriptor, &et, record);
            spke02_(&et, record, state);
        } else {
            spkr03_(&handle, descriptor, &et, record);
            spke03_(&et, record, state);
        }
        for (int i = 0; i < 6; i++)
            printf(" %016" PRIx64, bits(i < 3 ? state[i] / au : (state[i] * day) / au));
        puts("");
    }
    return 0;
}
