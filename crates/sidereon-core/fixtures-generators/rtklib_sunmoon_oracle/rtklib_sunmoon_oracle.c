/* RTKLIB demo5 sunpos_eci and moonpos_eci at century arguments from 1950 to
 * 2100. rtkcmn.c is compiled into this translation unit, which reaches its
 * static functions. See README.md. */

/* The forced math header includes <math.h>, whose feature macros define
 * _POSIX_C_SOURCE before rtkcmn.c defines its own value. */
#undef _POSIX_C_SOURCE
#include "rtkcmn.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(SUNPOS_SOFA) || defined(MOONPOS_SOFA)
#error "The analytic Sun and Moon branches are required"
#endif

static uint64_t bits(double value) {
    uint64_t result;
    memcpy(&result, &value, sizeof(result));
    return result;
}

static void print_vector(const double v[3]) {
    printf("[\"%016" PRIx64 "\", \"%016" PRIx64 "\", \"%016" PRIx64 "\"]",
           bits(v[0]), bits(v[1]), bits(v[2]));
}

/* sunpos_eci and moonpos_eci form t from a UTC epoch and UT1-UTC. With
 * UT1-UTC = 0 the epoch is J2000.0 plus t Julian centuries, split into whole
 * and fractional seconds; the sample is refused unless RTKLIB's own t is the
 * requested value bit for bit. */
static void print_sample(double t) {
    const double ep2000[] = {2000, 1, 1, 12, 0, 0};
    const double erpv[4] = {0};
    const gtime_t j2000 = epoch2time(ep2000);
    const double dt = t * 36525.0 * 86400.0;
    const double seconds = floor(dt);
    const gtime_t utc = {j2000.time + (time_t)seconds, dt - seconds};
    const gtime_t ut1 = timeadd(utc, erpv[2]);
    if (bits(timediff(ut1, j2000) / 86400.0 / 36525.0) != bits(t)) {
        fprintf(stderr, "RTKLIB epoch does not represent t=%a exactly\n", t);
        exit(EXIT_FAILURE);
    }

    double sun[3], moon[3];
    sunpos_eci(utc, erpv, sun);
    moonpos_eci(utc, erpv, moon);
    printf("  {\"t\": \"%016" PRIx64 "\", \"sun_m\": ", bits(t));
    print_vector(sun);
    printf(", \"moon_m\": ");
    print_vector(moon);
    printf("}");
}

static int ascending(const void *a, const void *b) {
    const double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(void) {
    /* Every 1/64 century from 1950 to 2100, and dyadic arguments a few days
     * either side of J2000.0. Before J2000.0, fmod leaves F negative from
     * -0x1p-12 on, l and F from -0x1p-11, l, F and D from -0x1p-10, and all
     * four lunar arguments from -0x1p-6. */
    /* At 91/128 and 99/128 century the solar coordinates distinguish
     * portable libm from fdlibm. */
    static const double extra[] = {
        -0x1p-10, -0x1p-11, -0x1p-12, -0x1p-16, 0x1p-16, 91.0 / 128.0, 99.0 / 128.0
    };
    enum { GRID = 97, EXTRA = sizeof(extra) / sizeof(extra[0]) };
    double t[GRID + EXTRA];
    for (int i = 0; i < GRID; ++i) t[i] = (i - 32) / 64.0;
    for (int i = 0; i < EXTRA; ++i) t[GRID + i] = extra[i];
    qsort(t, GRID + EXTRA, sizeof(t[0]), ascending);

    printf(" \"as2r\": \"%016" PRIx64 "\",\n", bits(AS2R));
    printf(" \"samples\": [\n");
    for (int i = 0; i < GRID + EXTRA; ++i) {
        if (i > 0) printf(",\n");
        print_sample(t[i]);
    }
    printf("\n ]\n");
    return 0;
}
