/* Evaluate the type 9 GEO cancellation case with RTKLIB sbsupdatecorr and ephpos. */
#include "ephemeris.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

int main(void)
{
    static seph_t records[2 * NSATSBS];
    static nav_t nav;
    sbsmsg_t msg = {.week = 2400, .tow = 16, .prn = 120};
    const double offset_s = 49.9995;
    const double light_time_s = 0.07;
    double rs[6], dts[2], variance;
    int health;

    setbitu(msg.msg, 0, 8, 0x9a);
    setbitu(msg.msg, 8, 6, 9);
    setbitu(msg.msg, 22, 13, 1);     /* reference time in 16 s units */
    setbitu(msg.msg, 35, 4, 3);      /* URA index */
    setbits(msg.msg, 39, 30, 1);     /* X position in 0.08 m units */
    setbits(msg.msg, 124, 17, -2);   /* X rate in 0.000625 m/s units */
    setbits(msg.msg, 176, 10, 2);    /* X acceleration in 0.0000125 m/s² units */

    nav.seph = records;
    nav.ns = 2 * NSATSBS;
    if (sbsupdatecorr(&msg, &nav) != 9) {
        fprintf(stderr, "type 9 navigation decode failed\n");
        return 1;
    }
    const seph_t *record = &records[msg.prn - MINPRNSBS];
    const gtime_t tx = timeadd(record->t0, offset_s);
    const gtime_t rx = timeadd(tx, light_time_s);
    if (!ephpos(tx, rx, record->sat, &nav, -1, rs, dts, &variance, &health)) {
        fprintf(stderr, "GEO ephemeris evaluation failed\n");
        return 1;
    }

    printf("\"gps_week\":%d,\"tow_s\":%d,\"prn\":%d,\n", msg.week, msg.tow, msg.prn);
    printf("\"offset_bits\":");
    print_bits(offset_s);
    printf(",\"light_time_bits\":");
    print_bits(light_time_s);
    printf(",\n");
    printf("\"message\":[");
    for (size_t i = 0; i < sizeof(msg.msg); i++) {
        printf("%s%u", i == 0 ? "" : ",", (unsigned)msg.msg[i]);
    }
    printf("],\n\"velocity_bits\":[");
    for (int i = 3; i < 6; i++) {
        if (i > 3) putchar(',');
        print_bits(rs[i]);
    }
    printf("]\n");
    return 0;
}
