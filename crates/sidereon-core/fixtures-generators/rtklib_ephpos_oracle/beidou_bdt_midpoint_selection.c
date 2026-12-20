/*
 * RTKLIB demo5 `seleph`, `ephclk` and `ephpos` for BeiDou satellites across
 * the 14 s GPST/BDT offset between consecutive hourly BDT ephemerides.
 *
 * Each satellite has two BDT records in week 755 (2020-06-25) with
 * toe = toc = 349200 s (01:00:00 BDT, 01:00:14 GPST, issue 1) and
 * toe = toc = 352800 s (02:00:00 BDT, 02:00:14 GPST, issue 2).
 * Queries are evaluated for both a BeiDou MEO satellite (C11) and a BeiDou
 * GEO satellite (C01) at three GPST receive epochs:
 *   1. 01:30:00 GPST (01:29:46 BDT): 1786 s from issue 1 and 1814 s from
 *      issue 2, so `seleph` selects issue 1;
 *   2. 01:30:14 GPST - 20 ns: 20 ns before the exact BDT midpoint, so
 *      `seleph` selects issue 1;
 *   3. 01:30:14 GPST (01:30:00 BDT): exact midpoint (1800 s == 1800 s), so
 *      `seleph` breaks the tie in favor of the later record, issue 2.
 *
 * Each query follows `satposs` with a 22 000 000 m pseudorange: `ephclk` at
 * `teph - P/c`, then `ephpos` at `teph - P/c - dts` with record selection at
 * `teph`. The unmodified static `seleph`, `ephclk` and `ephpos` are reached by
 * including `ephemeris.c`.
 */
#include "ephemeris.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BDT_WEEK 755
#define GPS_WEEK 2111
#define PSEUDORANGE_M 22000000.0

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void fill_beidou_record(eph_t *eph, int sat, int iode, double toes,
                               double m0, double af0, double af1)
{
    memset(eph, 0, sizeof(*eph));
    eph->sat = sat;
    eph->iode = iode;
    eph->iodc = iode;
    eph->week = BDT_WEEK;
    eph->toes = toes;
    eph->toe = bdt2gpst(bdt2time(BDT_WEEK, toes));
    eph->toc = eph->toe;
    eph->ttr = eph->toe;
    eph->A = (sat == satno(SYS_CMP, 1)) ? SQR(6493.0) : SQR(5282.6);
    eph->e = 0.002;
    eph->i0 = (sat == satno(SYS_CMP, 1)) ? 0.03 : 0.96;
    eph->M0 = m0;
    eph->OMG0 = 1.1;
    eph->omg = 0.5;
    eph->f0 = af0;
    eph->f1 = af1;
}

static void emit_case(int first, const char *label, int prn,
                      const nav_t *nav, gtime_t teph,
                      double receive_tow_s, double receive_offset_s)
{
    const int sat = satno(SYS_CMP, prn);
    const eph_t *selected = seleph(teph, sat, -1, nav);
    double clk = 0.0, rs[6] = {0}, dts[2] = {0}, variance = 0.0;
    int health = 0;

    if (!selected) {
        fprintf(stderr, "no record selected for %s\n", label);
        exit(1);
    }
    gtime_t clock_epoch = timeadd(teph, -PSEUDORANGE_M / CLIGHT);
    if (!ephclk(clock_epoch, teph, sat, nav, &clk)) {
        fprintf(stderr, "ephclk failed for %s\n", label);
        exit(1);
    }
    gtime_t tx = timeadd(clock_epoch, -clk);
    if (!ephpos(tx, teph, sat, nav, -1, rs, dts, &variance, &health)) {
        fprintf(stderr, "ephpos failed for %s\n", label);
        exit(1);
    }

    printf("%s{\"label\":\"%s\",\"prn\":%d,\"receive_gps_week\":%d,"
           "\"receive_tow_s\":%.1f,\"receive_offset_s_bits\":",
           first ? "" : ",\n", label, prn, GPS_WEEK, receive_tow_s);
    print_bits(receive_offset_s);
    printf(",\"selected_issue\":%d,\"transmit_clock_bits\":", selected->iode);
    print_bits(clk);
    printf(",\"position_bits\":[");
    for (int i = 0; i < 3; i++) {
        if (i > 0) putchar(',');
        print_bits(rs[i]);
    }
    printf("],\"velocity_bits\":[");
    for (int i = 3; i < 6; i++) {
        if (i > 3) putchar(',');
        print_bits(rs[i]);
    }
    printf("],\"clock_bits\":");
    print_bits(dts[0]);
    printf("}");
}

int main(void)
{
    static eph_t records[4];
    static nav_t nav;
    const double toes[2] = {349200.0, 352800.0};
    const int prns[2] = {11, 1};
    const struct {
        const char *suffix;
        double tow_s;
        double offset_s;
    } queries[3] = {
        {"half_hour_gpst", 351000.0, 0.0},
        {"20ns_before_bdt_midpoint", 351014.0, -20.0e-9},
        {"exact_bdt_midpoint", 351014.0, 0.0},
    };

    fill_beidou_record(&records[0], satno(SYS_CMP, 11), 1, toes[0], 0.25, 1.0e-4, 2.0e-12);
    fill_beidou_record(&records[1], satno(SYS_CMP, 11), 2, toes[1], 0.85, -3.0e-4, -1.0e-12);
    fill_beidou_record(&records[2], satno(SYS_CMP, 1), 1, toes[0], 0.15, 2.5e-4, 1.5e-12);
    fill_beidou_record(&records[3], satno(SYS_CMP, 1), 2, toes[1], 0.55, -1.5e-4, -2.5e-12);

    nav.eph = records;
    nav.n = nav.nmax = 4;

    printf("\"bdt_week\":%d,\"gps_week\":%d,\"pseudorange_m\":%.1f,\n"
           "\"toe_sow_bdt\":[%.1f,%.1f],\n\"cases\":[\n",
           BDT_WEEK, GPS_WEEK, PSEUDORANGE_M, toes[0], toes[1]);

    int first = 1;
    for (int p = 0; p < 2; p++) {
        for (int q = 0; q < 3; q++) {
            char label[64];
            snprintf(label, sizeof(label), "C%02d_%s", prns[p], queries[q].suffix);
            gtime_t teph = timeadd(gpst2time(GPS_WEEK, queries[q].tow_s), queries[q].offset_s);
            emit_case(first, label, prns[p], &nav, teph, queries[q].tow_s, queries[q].offset_s);
            first = 0;
        }
    }
    printf("\n]\n");
    return 0;
}
