/*
 * RTKLIB demo5 `ephpos` for a GPS satellite whose two LNAV records straddle the
 * selection epoch, the later one 40 ns past the midpoint.
 *
 * The records match `gps_selection_record` in `src/rinex_nav/store.rs`: GPS PRN 30,
 * week 2111, sqrt(A) 5153 m^1/2, e 0.001, i0 0.9 rad, every other orbit and clock
 * term zero, toe = toc at 0 s and 7200.00000004 s of week. `gpst2time` holds the
 * second toe as a whole second plus the binary64 fraction, as the RINEX reader
 * does. The selection epoch `teph` is week 2111, 3600 s, so `seleph` finds the
 * first record 3600 s away and the second 3600.00000004 s away and keeps the
 * first. The transmission epoch is `timeadd(teph, -0.07)`, as `satposs` forms it
 * from a pseudorange; the fixture records its whole second and its `time.sec`
 * bits. The unmodified static `ephpos` (this translation unit includes
 * `ephemeris.c`) evaluates the selected record at that epoch and at
 * `timeadd(time, 1E-3)` and differences the two positions over 1 ms.
 */
#include "ephemeris.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define WEEK 2111
#define PRN 30

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void fill_record(eph_t *eph, int sat, int iode, double toes)
{
    memset(eph, 0, sizeof(*eph));
    eph->sat = sat;
    eph->iode = iode;
    eph->iodc = iode;
    eph->week = WEEK;
    eph->toes = toes;
    eph->toe = gpst2time(WEEK, toes);
    eph->toc = eph->toe;
    eph->ttr = eph->toe;
    eph->A = SQR(5153.0);
    eph->e = 0.001;
    eph->i0 = 0.9;
}

int main(void)
{
    static eph_t records[2];
    static nav_t nav;
    const double toes[2] = {0.0, 7200.00000004};
    const double receive_tow_s = 3600.0;
    const double light_time_s = 0.07;
    const int sat = satno(SYS_GPS, PRN);
    double rs[6], dts[2], variance, whole_tow_s;
    int health, whole_week;

    for (int i = 0; i < 2; i++) fill_record(&records[i], sat, i + 1, toes[i]);
    nav.eph = records;
    nav.n = nav.nmax = 2;

    const gtime_t teph = gpst2time(WEEK, receive_tow_s);
    const gtime_t time = timeadd(teph, -light_time_s);
    const eph_t *selected = seleph(teph, sat, -1, &nav);
    if (!selected) {
        fprintf(stderr, "no record selected\n");
        return 1;
    }
    if (!ephpos(time, teph, sat, &nav, -1, rs, dts, &variance, &health)) {
        fprintf(stderr, "GPS ephemeris evaluation failed\n");
        return 1;
    }
    gtime_t whole = time;
    whole.sec = 0.0;
    whole_tow_s = time2gpst(whole, &whole_week);

    printf("\"gps_week\":%d,\"prn\":%d,\"toe_sow_bits\":[", WEEK, PRN);
    print_bits(toes[0]);
    putchar(',');
    print_bits(toes[1]);
    printf("],\"receive_tow_s\":%.1f,\"light_time_bits\":", receive_tow_s);
    print_bits(light_time_s);
    printf(",\n\"transmit_week\":%d,\"transmit_whole_tow_s\":%.1f,\"transmit_fraction_bits\":",
           whole_week, whole_tow_s);
    print_bits(time.sec);
    printf(",\n\"selected_issue\":%d,\"velocity_bits\":[", selected->iode);
    for (int i = 3; i < 6; i++) {
        if (i > 3) putchar(',');
        print_bits(rs[i]);
    }
    printf("]\n");
    return 0;
}
