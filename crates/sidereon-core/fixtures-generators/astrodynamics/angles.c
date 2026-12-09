#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "erfa.h"
#include "erfam.h"

static void emit(double value) {
    uint64_t word;
    memcpy(&word, &value, sizeof word);
    printf(" %016" PRIx64, word);
}

int main(void) {
    const double coords[][4] = {
        {101.287155333, -16.716115861, 114.825493028, 5.224993306},
        {101.287155333, -16.716115861, 95.987958333, -52.695661111},
        {37.954561667, 89.264108889, 279.234734792, 38.783688958},
        {10, 20, 10.0000001, 20.0000001},
        {359.9, -5, 0.1, 5},
        {15, 20, 75, -10},
        {0, 0, 0, 10}, {0, 0, 10, 0}, {0, 0, 0, -10}, {0, 0, -10, 0},
        {123, 45, 123, 45}, {0, 0, -0.0, 10},
        {-0.0, -0.0, 0.0, 0.0}, {719.9, -5, -359.9, 5}
    };
    puts("# ERFA 2.0.1 eraSeps, eraPas, eraSepp");
    for (size_t i = 0; i < sizeof coords / sizeof *coords; ++i) {
        const double *c = coords[i];
        double a = c[0] * ERFA_DD2R, b = c[1] * ERFA_DD2R;
        double d = c[2] * ERFA_DD2R, e = c[3] * ERFA_DD2R;
        printf("s %.17g %.17g %.17g %.17g", c[0], c[1], c[2], c[3]);
        emit(eraSeps(a, b, d, e) * ERFA_DR2D);
        emit(eraAnp(eraPas(a, b, d, e)) * ERFA_DR2D);
        putchar('\n');
    }
    double vectors[][6] = {
        {1, 2, 3, -4, 5, 6}, {1, 0, 0, 1, 1e-8, 0},
        {1, 2, 3, 1, 2, 3}, {1, 2, 3, -1, -2, -3},
        {1, 2, 3, 1.0 * 0.3, 2.0 * 0.3, 3.0 * 0.3},
        {1000, 3, 2, 0.1, -1, 7}, {1, -0.0, 0, 1, 0.0, -0.0}
    };
    for (size_t i = 0; i < sizeof vectors / sizeof *vectors; ++i) {
        double *v = vectors[i];
        printf("v");
        for (int j = 0; j < 6; ++j) printf(" %.17g", v[j]);
        emit(eraSepp(v, v + 3) * ERFA_DR2D);
        putchar('\n');
    }

    // The original cross product underflows. Direction is invariant under
    // positive power-of-two rescaling, which introduces no rounding error.
    double tiny[][6] = {
        {2e-162, 0, 0, 2e-162, 1e-163, 0},
        {3e-162, 5e-162, 7e-162, 3e-162, 5e-162, 7.1e-162},
    };
    for (size_t i = 0; i < sizeof tiny / sizeof *tiny; ++i) {
        double *v = tiny[i];
        if (eraSepp(v, v + 3) != 0) return 1;
        double scaled[6];
        for (int k = 0; k < 2; ++k) {
            double *src = v + 3 * k;
            double m = fabs(src[0]);
            if (fabs(src[1]) > m) m = fabs(src[1]);
            if (fabs(src[2]) > m) m = fabs(src[2]);
            int exp;
            (void)frexp(m, &exp);
            for (int j = 0; j < 3; ++j) scaled[3 * k + j] = ldexp(src[j], -exp);
        }
        printf("v");
        for (int j = 0; j < 6; ++j) printf(" %.17g", v[j]);
        emit(eraSepp(scaled, scaled + 3) * ERFA_DR2D);
        putchar('\n');
    }

    // Site latitude, hour angle and declination in degrees. Meridian rows
    // carry both signs of a zero hour angle, zenith rows make both atan2
    // arguments exactly zero, and pole rows put the site or the target at
    // declination +-90.
    const double sites[][3] = {
        {45, 45, 0}, {40, 30, 20}, {40, -30, 20}, {-33.865, 75, -60},
        {19.8207, -120, 45}, {52, 170, 80}, {52, -179.9, 80},
        {45, 720.5, 10}, {45, -359.9, 10},
        {45, 0, 10}, {45, -0.0, 10}, {45, 0, 60}, {45, -0.0, 60},
        {45, 180, 60}, {45, -180, 60}, {-30, 0, -60}, {-30, -0.0, 10},
        {45, 0, 45}, {45, -0.0, 45}, {-20, 0, -20}, {0, 0, 0}, {0, -0.0, 0},
        {37.5, 0, 37.5}, {45, 1e-320, 45}, {89.9999, 1e-4, 89.9999},
        {90, 30, 40}, {90, 0, 40}, {90, 0, 90}, {90, 45, 90}, {90, 180, -30},
        {-90, 30, -40}, {-90, 0, -90}, {-90, -0.0, 20},
        {45, 30, 90}, {45, 0, 90}, {45, 180, 90}, {45, 90, -90},
        {0, 90, 90}, {0, 90, 0}, {0, -90, -45}
    };
    puts("# ERFA 2.0.1 eraHd2pa");
    for (size_t i = 0; i < sizeof sites / sizeof *sites; ++i) {
        const double *c = sites[i];
        printf("p %.17g %.17g %.17g", c[0], c[1], c[2]);
        emit(eraHd2pa(c[1] * ERFA_DD2R, c[2] * ERFA_DD2R, c[0] * ERFA_DD2R) * ERFA_DR2D);
        putchar('\n');
    }
}
