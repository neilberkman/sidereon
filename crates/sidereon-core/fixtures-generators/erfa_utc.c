#include <stdio.h>
#include "erfa.h"
#include "erfam.h"

/* Reads one request per line and prints it back with ERFA's status and
 * results as C99 hexadecimal floats:
 *   d IY IM ID FD      -> eraDat, also the day's MJD from eraCal2jd
 *   u UTC1 UTC2        -> eraUtctai
 *   t TAI1 TAI2        -> eraTaiutc
 */
int main(void)
{
    char kind;
    while (scanf(" %c", &kind) == 1) {
        if (kind == 'd') {
            int iy, im, id;
            double fd, djm0, djm, dat;
            if (scanf("%d %d %d %la", &iy, &im, &id, &fd) != 4) return 1;
            if (eraCal2jd(iy, im, id, &djm0, &djm)) return 1;
            int status = eraDat(iy, im, id, fd, &dat);
            printf("d %d %d %d %a %d %a %a\n", iy, im, id, fd, status, djm, dat);
        } else if (kind == 'u' || kind == 't') {
            double a, b, c, d;
            if (scanf("%la %la", &a, &b) != 2) return 1;
            int status = kind == 'u' ? eraUtctai(a, b, &c, &d)
                                     : eraTaiutc(a, b, &c, &d);
            printf("%c %a %a %d %a %a\n", kind, a, b, status, c, d);
        } else {
            return 1;
        }
    }
    return 0;
}
