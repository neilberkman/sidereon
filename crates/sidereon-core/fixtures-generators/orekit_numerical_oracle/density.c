#include <stdio.h>
#include "nrlmsise-00.h"

int main(void) {
    struct nrlmsise_input input = {0};
    struct nrlmsise_flags flags = {0};
    struct nrlmsise_output output;
    for (int i = 0; i < 24; ++i) {
        flags.switches[i] = 1;
    }
    input.f107 = 150.0;
    input.f107A = 150.0;
    input.ap = 4.0;
    while (scanf("%d %lf %lf %lf %lf %lf", &input.doy, &input.sec, &input.alt,
                 &input.g_lat, &input.g_long, &input.lst) == 6) {
        /* A full turn is one day. Compare the clock and longitude as
           fractions of a turn, including wrap at midnight. */
        long double turns = (long double)input.sec / 86400.0L
            + (long double)input.g_long / 360.0L;
        long double discrepancy = remainderl((long double)input.lst / 24.0L - turns, 1.0L);
        if (!(0.0 <= input.lst && input.lst <= 24.0 && fabsl(discrepancy) <= 4.0e-16L)) {
            fprintf(stderr, "inconsistent local mean solar time\n");
            return 1;
        }
        gtd7d(&input, &flags, &output);
        printf("%a\n", output.d[5]);
        fflush(stdout);
    }
    return ferror(stdin) || ferror(stdout);
}
