#include "geodesic.h"
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct case_input {
    const char *name;
    double args[4];
};

static void print_bits(const double values[], size_t count) {
    for (size_t i = 0; i < count; ++i) {
        uint64_t bits;
        memcpy(&bits, &values[i], sizeof bits);
        printf(" %016" PRIx64, bits);
    }
}

static void print_row(const char *kind, const char *name, const double args[4],
                      const double outputs[], size_t count) {
    printf("%s %s", kind, name);
    print_bits(args, 4);
    print_bits(outputs, count);
    putchar('\n');
}

static void direct(const struct geod_geodesic *g, const char *kind, const char *name,
                   const double args[4]) {
    double lat, lon, azi, distance, reduced, scale12, scale21;
    geod_direct(g, args[0], args[1], args[2], args[3], &lat, &lon, &azi);
    const double arc = geod_gendirect(g, args[0], args[1], args[2], GEOD_NOFLAGS, args[3],
                                     NULL, NULL, NULL, &distance, &reduced, &scale12, &scale21, NULL);
    const double outputs[] = {lat, lon, azi, distance, arc, reduced, scale12, scale21};
    print_row(kind, name, args, outputs, sizeof outputs / sizeof outputs[0]);
}

static void inverse(const struct geod_geodesic *g, const char *kind, const char *name,
                    const double args[4], int close_line) {
    double distance, azi1, azi2, reduced, scale12, scale21;
    const double arc = geod_geninverse(g, args[0], args[1], args[2], args[3],
                                      &distance, NULL, NULL, &reduced, &scale12, &scale21, NULL);
    geod_inverse(g, args[0], args[1], args[2], args[3], &distance, &azi1, &azi2);
    const double outputs[] = {distance, azi1, azi2, arc, reduced, scale12, scale21};
    print_row(kind, name, args, outputs, sizeof outputs / sizeof outputs[0]);
    if (close_line) {
        const double direct_args[] = {args[0], args[1], azi1, distance};
        direct(g, "C", name, direct_args);
    }
}

int main(void) {
    const struct case_input direct_cases[] = {
        {"jfk", {40.64, -73.78, 45, 10000000}},
        {"equator-east", {0, 179, 90, 400000}},
        {"equator-west", {-0.0, -179, -90, 400000}},
        {"meridian", {45, -180, -0.0, 6000000}},
        {"south-pole", {-90, 173, 180, 1e-8}},
        {"north-pole", {90, -180, -180, 0}},
        {"reverse", {-33, 26, 130, -650000}},
        {"signed-zero", {-0.0, -0.0, -0.0, -0.0}},
        {"zero-distance", {27, 180, -180, 0}},
        {"loop", {-11, 15, 69, 123000000}},
        {"huge-angles", {33, -DBL_MAX, DBL_MAX, 250000}},
        {"huge-distance", {-12, 24, 72, DBL_MAX}},
        {"over-pole", {89.99999999, 0, 0, 1000}},
        {"north-pole-south", {90, 0, 180, 20003931.4586}},
        {"south-pole-north", {-90, -45, 0, 10000000}},
        {"half-meridian", {0, 0, 0, 20003931.4586}},
        {"equator-around", {0, 0, 90, 30000000}},
    };
    const struct case_input inverse_cases[] = {
        {"antipodal-east", {0, 0, 0, 180}},
        {"antipodal-west", {-0.0, 0, -0.0, -180}},
        {"oblique-antipodal", {36, 0, -36, 180}},
        {"opposite-poles", {-90, 30, 90, 150}},
        {"same-pole", {90, 0, 90, 180}},
        {"pole-to-midlatitude", {90, 45, -30, -100}},
        {"equator-to-pole", {0, 10, 90, -170}},
        {"equator-east", {0, -170, 0, 40}},
        {"equator-west", {0, 140, 0, 0}},
        {"equator-threshold-below", {0, 0, 0, 0x1.66cb0145a8485p+7}},
        {"equator-threshold", {0, 0, 0, 0x1.66cb0145a8486p+7}},
        /* (180 - lon12) - error equals f * 180 and its two neighbours. */
        {"equator-supplement-at-cutoff", {0, -0x1.6p-46, 0, 0x1.66cb0145a8485p+7}},
        {"equator-supplement-below-cutoff", {0, -0x1.62p-46, 0, 0x1.66cb0145a8485p+7}},
        {"equator-supplement-above-cutoff", {0, -0x1.5ep-46, 0, 0x1.66cb0145a8485p+7}},
        {"equator-nearly-antipodal", {0, 0, 0, 179.9}},
        {"near-equator-bisection", {-1e-17, 0, 2e-17, 179.396487}},
        {"near-pole-bisection", {-86, 0, -82, 179.99999999999997}},
        {"nearly-antipodal-slow", {-64, 0, 63.995, 179}},
        {"pole-short", {89.99999999, 0, 89.99999999, 120}},
        {"meridian", {-23, -12, 57, -12}},
        {"near-coincident", {32, -71, 32.00000000000001, -70.99999999999999}},
        {"near-coincident-meridian", {46.21131144230901, 0, 46.211311442309004, 0}},
        {"near-coincident-equator", {0, 10, 0, 10.000000000000002}},
        {"near-coincident-pole", {90, 0, 89.99999999999999, 33}},
        {"signed-zero", {-0.0, 0, 0, -0.0}},
        {"coincident", {20.001, 34, 20.001, 34}},
        {"coincident-wrapped", {10, -180, 10, 180}},
        {"longitude-roundoff", {22, 1e-14, -22, 180}},
        {"nearly-antipodal-meridian", {30, 0, -29.99999, 180}},
        {"wrapped", {7, 181, 8, -539}},
        {"huge-angles", {3, DBL_MAX, 4, -DBL_MAX}},
        {"geofence-dateline", {0, 179, 0, 170}},
        {"geofence-equator", {0, 1.01, 0, 1}},
        {"geofence-planar", {45, -121.9995, 45, -121.999}},
        {"geofence-half-space", {0, 0.00027, 0, 0}},
    };
    const struct case_input undefined_direct[] = {
        {"lat1-nan", {NAN, 0, 30, 1000}},
        {"lat1-infinite", {INFINITY, 0, 30, 1000}},
        {"lat1-above-pole", {0x1.6800000000001p+6, 0, 30, 1000}},
        {"lat1-below-pole", {-91, 0, 30, 1000}},
        {"lon1-nan", {10, NAN, 30, 1000}},
        {"lon1-infinite", {10, -INFINITY, 30, 1000}},
        {"azi1-nan", {10, 20, NAN, 1000}},
        {"azi1-infinite", {10, 20, INFINITY, 1000}},
        {"s12-nan", {10, 20, 30, NAN}},
        {"s12-infinite", {10, 20, 30, INFINITY}},
        {"s12-negative-infinite", {10, 20, 30, -INFINITY}},
    };
    const struct case_input undefined_inverse[] = {
        {"lat1-nan", {NAN, 0, 10, 20}},
        {"lat1-infinite", {-INFINITY, 0, 10, 20}},
        {"lat1-above-pole", {0x1.6800000000001p+6, 0, 10, 20}},
        {"lon1-nan", {5, NAN, 10, 20}},
        {"lon1-infinite", {5, INFINITY, 10, 20}},
        {"lat2-nan", {5, 0, NAN, 20}},
        {"lat2-infinite", {5, 0, INFINITY, 20}},
        {"lat2-below-pole", {5, 0, -0x1.6800000000001p+6, 20}},
        {"lon2-nan", {5, 0, 10, NAN}},
        {"lon2-infinite", {5, 0, 10, -INFINITY}},
    };
    struct geod_geodesic g;
    char line[512];
    unsigned row = 0;
    geod_init(&g, 6378137, 1 / 298.257223563);

    while (fgets(line, sizeof line, stdin)) {
        char name[32];
        double lat1, lon1, azi1, lat2, lon2, azi2, distance;
        if (sscanf(line, "%lf %lf %lf %lf %lf %lf %lf",
                   &lat1, &lon1, &azi1, &lat2, &lon2, &azi2, &distance) != 7) {
            return EXIT_FAILURE;
        }
        snprintf(name, sizeof name, "table-%02u", ++row);
        const double direct_args[] = {lat1, lon1, azi1, distance};
        const double inverse_args[] = {lat1, lon1, lat2, lon2};
        direct(&g, "D", name, direct_args);
        inverse(&g, "I", name, inverse_args, 1);
    }
    if (ferror(stdin) || row != 90)
        return EXIT_FAILURE;
    for (size_t i = 0; i < sizeof direct_cases / sizeof direct_cases[0]; ++i)
        direct(&g, "D", direct_cases[i].name, direct_cases[i].args);
    for (size_t i = 0; i < sizeof inverse_cases / sizeof inverse_cases[0]; ++i)
        inverse(&g, "I", inverse_cases[i].name, inverse_cases[i].args, 0);
    for (size_t i = 0; i < sizeof undefined_direct / sizeof undefined_direct[0]; ++i)
        direct(&g, "DU", undefined_direct[i].name, undefined_direct[i].args);
    for (size_t i = 0; i < sizeof undefined_inverse / sizeof undefined_inverse[0]; ++i)
        inverse(&g, "IU", undefined_inverse[i].name, undefined_inverse[i].args, 0);
    return ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
