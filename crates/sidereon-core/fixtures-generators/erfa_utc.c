#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include "erfa.h"
#include "erfam.h"
#include "erfaextra.h"

/* The smallest second eraDtf2d flags with status +2 in minute 23:59 of a UTC
 * day: the end of the day's last minute. Bisects the bit patterns of the
 * non-negative doubles below 62, which order as the values do. Returns -1 if
 * eraDtf2d fails or the flag does not split [0, 62). */
static double day_end_second(int iy, int im, int id)
{
    double d1, d2, x = 62.0;
    uint64_t lo = 0, hi;
    memcpy(&hi, &x, sizeof hi);
    if (eraDtf2d("UTC", iy, im, id, 23, 59, 0.0, &d1, &d2) != 0) return -1.0;
    if (eraDtf2d("UTC", iy, im, id, 23, 59, x, &d1, &d2) != 2) return -1.0;
    while (hi - lo > 1) {
        uint64_t mid = lo + (hi - lo) / 2;
        double sec;
        memcpy(&sec, &mid, sizeof sec);
        int status = eraDtf2d("UTC", iy, im, id, 23, 59, sec, &d1, &d2);
        if (status < 0) return -1.0;
        if (status == 2) hi = mid; else lo = mid;
    }
    memcpy(&x, &hi, sizeof x);
    return x;
}

/* The table eraDat reads, extended by the `s` requests. */
static eraLEAPSECOND extended[256];

/* Appends a step in TAI-UTC to the table eraDat reads, through
 * eraSetLeapSeconds. Returns the new number of entries, or -1. */
static int append_step(int iy, int im, double delat)
{
    eraLEAPSECOND *current;
    int n = eraGetLeapSeconds(&current);
    if (n <= 0 || n >= (int) (sizeof extended / sizeof extended[0])) return -1;
    if (current != extended) memcpy(extended, current, (size_t) n * sizeof *extended);
    extended[n].iyear = iy;
    extended[n].month = im;
    extended[n].delat = delat;
    eraSetLeapSeconds(extended, n + 1);
    return n + 1;
}

/* Reads one request per line and prints it back with ERFA's status and
 * results as C99 hexadecimal floats:
 *   d IY IM ID FD      -> eraDat, also the day's MJD from eraCal2jd
 *   u UTC1 UTC2        -> eraUtctai
 *   t TAI1 TAI2        -> eraTaiutc
 *   r UTC1 UTC2        -> eraUtctai, then eraTaiutc of its TAI
 *   l IY IM ID         -> the eraDtf2d end of the day's 23:59 minute
 *   s IY IM DELAT      -> append a step to TAI-UTC DELAT from the first of
 *                         month IM of year IY to the table eraDat reads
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
        } else if (kind == 'l') {
            int iy, im, id;
            if (scanf("%d %d %d", &iy, &im, &id) != 3) return 1;
            double end = day_end_second(iy, im, id);
            if (end < 0.0) return 1;
            printf("l %d %d %d %a\n", iy, im, id, end);
        } else if (kind == 's') {
            int iy, im;
            double delat;
            if (scanf("%d %d %la", &iy, &im, &delat) != 3) return 1;
            int count = append_step(iy, im, delat);
            if (count < 0) return 1;
            printf("s %d %d %a %d\n", iy, im, delat, count);
        } else if (kind == 'r') {
            double a, b, c, d, e, f;
            if (scanf("%la %la", &a, &b) != 2) return 1;
            int forward = eraUtctai(a, b, &c, &d);
            int back = eraTaiutc(c, d, &e, &f);
            printf("r %a %a %d %a %a %d %a %a\n", a, b, forward, c, d, back, e, f);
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
