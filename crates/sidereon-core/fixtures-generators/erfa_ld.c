#include <stdio.h>
#include <string.h>
#include "erfa.h"

/* Reads one test case per line using C99 hexadecimal floats:
 *   ldsun PX PY PZ EX EY EZ EM
 *   ld    BM PX PY PZ QX QY QZ EX EY EZ EM DLIM
 * Calls eraLdsun or eraLd from ERFA 2.0.1 and prints the three deflected
 * direction components P1[0], P1[1], P1[2] as C99 hexadecimal floats. */
int main(void)
{
    char mode[16];
    while (scanf("%15s", mode) == 1) {
        double p[3], q[3], e[3], p1[3];
        double bm, em, dlim;
        if (strcmp(mode, "ldsun") == 0) {
            if (scanf("%la %la %la %la %la %la %la",
                      &p[0], &p[1], &p[2], &e[0], &e[1], &e[2], &em) != 7) {
                return 2;
            }
            eraLdsun(p, e, em, p1);
        } else if (strcmp(mode, "ld") == 0) {
            if (scanf("%la %la %la %la %la %la %la %la %la %la %la %la",
                      &bm, &p[0], &p[1], &p[2], &q[0], &q[1], &q[2],
                      &e[0], &e[1], &e[2], &em, &dlim) != 12) {
                return 2;
            }
            eraLd(bm, p, q, e, em, dlim, p1);
        } else {
            return 3;
        }
        printf("%a %a %a\n", p1[0], p1[1], p1[2]);
    }
    return 0;
}
