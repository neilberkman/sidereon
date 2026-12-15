/* Read "arc index L1 L2 P1 P2" lines of binary64 bits and print RTKLIB demo5
 * `corr_meas` ionosphere-free code and phase as "arc index Pc Lc". The first
 * line gives the GPS L1 C/A and L2 P(Y) frequencies RTKLIB uses. */
#include "rtklib.h"
#include <inttypes.h>

void hatch_ionosphere_free(const obsd_t *, const nav_t *, double *, double *);

static nav_t nav;

static double value(const char *hex)
{
    uint64_t bits = strtoull(hex, NULL, 16);
    double v;
    memcpy(&v, &bits, sizeof(v));
    return v;
}

static void print_bits(double v)
{
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    printf(" %016" PRIx64, bits);
}

int main(void)
{
    char arc[64], hex[4][32];
    int index, sat = satno(SYS_GPS, 5);

    printf("frequencies");
    print_bits(sat2freq(sat, CODE_L1C, &nav));
    print_bits(sat2freq(sat, CODE_L2W, &nav));
    putchar('\n');
    while (scanf("%63s %d %31s %31s %31s %31s", arc, &index, hex[0], hex[1], hex[2],
                 hex[3]) == 6) {
        obsd_t obs = {0};
        double code, phase;
        obs.sat = sat;
        obs.code[0] = CODE_L1C;
        obs.code[1] = CODE_L2W;
        for (int j = 0; j < 2; ++j) {
            obs.L[j] = value(hex[j]);
            obs.P[j] = value(hex[2 + j]);
        }
        hatch_ionosphere_free(&obs, &nav, &code, &phase);
        if (code == 0.0 || phase == 0.0) return 1;
        printf("%s %d", arc, index);
        print_bits(code);
        print_bits(phase);
        putchar('\n');
    }
    return 0;
}
