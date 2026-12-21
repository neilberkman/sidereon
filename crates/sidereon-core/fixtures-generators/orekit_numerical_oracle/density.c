#include <math.h>
#include <stdint.h>
#include <stdio.h>

extern void gtd7d_(const int32_t *iyd, const double *sec, const double *alt,
                   const double *glat, const double *glong, const double *stl,
                   const double *f107a, const double *f107, const double *ap,
                   const int32_t *mass, double *d, double *t);
extern void meters_(const int32_t *meter);
extern void tselec_(const double *sv);

int main(void) {
    double sv[25];
    for (int i = 0; i < 25; ++i) {
        sv[i] = 1.0;
    }
    tselec_(sv);
    int32_t metric = 1;
    meters_(&metric);

    int32_t doy = 0;
    int32_t mass = 48;
    double sec = 0.0, alt = 0.0, g_lat = 0.0, g_long = 0.0, lst = 0.0;
    double f107 = 150.0, f107a = 150.0;
    double ap[7] = {4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    double d[9] = {0.0};
    double t[2] = {0.0};

    while (scanf("%d %lf %lf %lf %lf %lf", &doy, &sec, &alt,
                 &g_lat, &g_long, &lst) == 6) {
        /* A full turn is one day. Compare the clock and longitude as
           fractions of a turn, including wrap at midnight. */
        long double turns = (long double)sec / 86400.0L
            + (long double)g_long / 360.0L;
        long double discrepancy = remainderl((long double)lst / 24.0L - turns, 1.0L);
        if (!(0.0 <= lst && lst <= 24.0 && fabsl(discrepancy) <= 4.0e-16L)) {
            fprintf(stderr, "inconsistent local mean solar time\n");
            return 1;
        }
        gtd7d_(&doy, &sec, &alt, &g_lat, &g_long, &lst,
               &f107a, &f107, ap, &mass, d, t);
        printf("%a\n", d[5]);
        fflush(stdout);
    }
    return ferror(stdin) || ferror(stdout);
}
