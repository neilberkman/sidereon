#include <stdio.h>
#include "erfa.h"

/* Reads one UTC label per line,
 *   IY IM ID IHR IMN SEC
 * with SEC a C99 hexadecimal float, and prints
 *   eraDtf2d status, UTC1, UTC2,
 *   eraUtctai status, TAI1, TAI2,
 *   eraTaitt status, TT1, TT2, TT1 + TT2
 * with every double as a C99 hexadecimal float. The last value is the one
 * binary64 sum of the two TT parts eraTaitt returns. */
int main(void)
{
    int iy, im, id, ihr, imn;
    double sec;
    while (scanf("%d %d %d %d %d %la", &iy, &im, &id, &ihr, &imn, &sec) == 6) {
        double utc1, utc2, tai1, tai2, tt1, tt2;
        int dtf = eraDtf2d("UTC", iy, im, id, ihr, imn, sec, &utc1, &utc2);
        int utc = eraUtctai(utc1, utc2, &tai1, &tai2);
        int tai = eraTaitt(tai1, tai2, &tt1, &tt2);
        double jd_tt = tt1 + tt2;
        printf("%d %a %a %d %a %a %d %a %a %a\n",
               dtf, utc1, utc2, utc, tai1, tai2, tai, tt1, tt2, jd_tt);
    }
    return 0;
}
