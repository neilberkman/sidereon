/*
 * RTKLIB demo5 broadcast GLONASS and SBAS states at split transmission epochs.
 *
 *   rtklib_ephpos_oracle <rinex-nav-file>
 *
 * Reads the navigation file with the unmodified `readrnx` and sorts it with
 * `uniqnav`, as `postpos` does. For every GLONASS and SBAS satellite and each
 * selection epoch `teph` (a whole GPST second every 900 s of 2020-06-24), it forms
 * a transmission epoch `time = timeadd(teph, -tau)` with `tau` between 67.5 and
 * 80 ms, so `time.sec` carries a binary64 fraction as `satposs` leaves it, and
 * calls the unmodified static `ephpos` (this translation unit includes
 * `ephemeris.c`) with no issue (`iode = -1`, the broadcast selection). `ephpos`
 * evaluates the selected record at `time` and at `timeadd(time, 1E-3)` and
 * differences the two positions over 1 ms for the velocity.
 *
 * `timeadd(time, 1E-3)` adds the step to `time.sec`, rounding once, and
 * `timediff` then rounds the whole seconds plus that fraction. Stepping the exact
 * epoch by 1 ms and rounding its time from `t0` once differs from that by at most
 * one unit in the last place of the time from `t0`, which at the few metres per
 * second of an SBAS record's velocity seldom reaches a bit of the position. So,
 * for every SBAS record in `uniqnav` order that `satexclude` keeps, it also tries
 * `teph` from 40 s before to 40 s after `t0`, with 250 values of `tau` each, and
 * keeps up to three cases per record where `selseph` selects that record and the
 * velocity from the once-rounded step, `seph2pos`'s formula evaluated at the exact
 * `timediff(time, t0) + 1E-3` rounded to binary64 (formed in IEEE binary128, which
 * holds that sum exactly), differs from `ephpos`'s. The case records `ephpos`'s
 * state.
 *
 * For a GLONASS satellite it also calls `ephpos` with the selected record's issue
 * (`geph.iode`, its `tb`), as `satpos_ssr` does for an SSR correction naming that
 * issue. `selgeph` then takes the first record of that issue in `uniqnav` order
 * within 1800 s of `teph`, where the broadcast selection takes the record whose
 * `toe` is nearest `teph`, the later of equally near ones; `uniqnav` keeps two
 * records of one `toe` that differ in health. `selseph` takes no issue, so an
 * SBAS SSR correction reaches the same `ephpos` call as the broadcast selection.
 *
 * Each case is one JSON array:
 *   [satellite, teph J2000 whole seconds, time J2000 whole seconds,
 *    time.sec bits, record reference epoch J2000 whole seconds, record reference
 *    epoch fraction bits, issue (GLONASS tb, -1 for SBAS), svh, excluded,
 *    x, y, z, vx, vy, vz, clock, issue_state]
 * with every binary64 as its 16 hexadecimal digits. J2000 whole seconds are
 * `gtime_t.time - 946728000`. `excluded` is the unmodified `satexclude` with no
 * processing options for the state's `svh` and `ephpos` variance: 1 where
 * `satposs` callers drop the satellite for its health or URA. `issue_state` is null
 * where `ephpos` with the issue selects the same record, and otherwise
 * `[svh, excluded, x, y, z, vx, vy, vz, clock]` of the record it selects.
 */
#include "ephemeris.c"

#include <float.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* postpos.c calls these interface hooks; the oracle shows no progress. */
extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

#define J2000_UNIX_S INT64_C(946728000)

/* The once-rounded step below needs `long double` to hold a sum of a whole number
 * of seconds and two binary64 fractions exactly. */
_Static_assert(LDBL_MANT_DIG >= 113, "long double must be IEEE binary128");

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static int64_t j2000_whole(gtime_t t) { return (int64_t)t.time - J2000_UNIX_S; }

static void print_state(const double *rs, double clock)
{
    int i;
    for (i = 0; i < 6; i++) {
        putchar(',');
        print_bits(rs[i]);
    }
    putchar(',');
    print_bits(clock);
}

static void print_case(int first, int sat, gtime_t teph, gtime_t time, gtime_t reference,
                       int issue, int svh, double var, const double *rs, double clock,
                       const int *issue_svh, double issue_var, const double *issue_rs,
                       double issue_clock)
{
    char id[8];
    satno2id(sat, id);
    printf("%s\n[\"%s\",%" PRId64 ",%" PRId64 ",", first ? "" : ",", id, j2000_whole(teph),
           j2000_whole(time));
    print_bits(time.sec);
    printf(",%" PRId64 ",", j2000_whole(reference));
    print_bits(reference.sec);
    printf(",%d,%d,%d", issue, svh, satexclude(sat, var, svh, NULL));
    print_state(rs, clock);
    if (issue_svh) {
        printf(",[%d,%d", *issue_svh, satexclude(sat, issue_var, *issue_svh, NULL));
        print_state(issue_rs, issue_clock);
        printf("]]");
    } else {
        printf(",null]");
    }
}

int main(int argc, char **argv)
{
    static nav_t nav;
    static const double day[] = {2020, 6, 24, 0, 0, 0};
    const double golden = 0.6180339887498949;
    gtime_t start, teph, time;
    double rs[6], dts[2], var, rs_issue[6], dts_issue[2], var_issue, tau;
    int k, prn, sat, svh, svh_issue, first = 1, count = 0, differing = 0, stepped = 0;
    geph_t *geph;
    seph_t *seph;

    if (argc != 2 || readrnx(argv[1], 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "usage: rtklib_ephpos_oracle <rinex-nav-file>\n");
        return 1;
    }
    uniqnav(&nav);
    start = epoch2time(day);
    printf("[");
    for (k = 0; k < 96; k++) {
        teph = timeadd(start, 900.0 * k);
        tau = 0.0675 + 0.0125 * fmod(golden * (k + 1), 1.0);
        time = timeadd(teph, -tau);
        for (sat = 1; sat <= MAXSAT; sat++) {
            int sys = satsys(sat, &prn);
            if (sys != SYS_GLO && sys != SYS_SBS) continue;
            if (!ephpos(time, teph, sat, &nav, -1, rs, dts, &var, &svh)) continue;
            if (sys == SYS_GLO) {
                geph = selgeph(teph, sat, -1, &nav);
                if (!geph || !selgeph(teph, sat, geph->iode, &nav) ||
                    !ephpos(time, teph, sat, &nav, geph->iode, rs_issue, dts_issue,
                            &var_issue, &svh_issue)) {
                    fprintf(stderr, "no GLONASS record of issue %d for sat %d\n",
                            geph ? geph->iode : -1, sat);
                    return 1;
                }
                if (selgeph(teph, sat, geph->iode, &nav) == geph) {
                    if (memcmp(rs, rs_issue, sizeof(rs)) || memcmp(dts, dts_issue, sizeof(dts))) {
                        fprintf(stderr, "same GLONASS record, different state, sat %d\n", sat);
                        return 1;
                    }
                    print_case(first, sat, teph, time, geph->toe, geph->iode, svh, var, rs,
                               dts[0], NULL, 0.0, NULL, 0.0);
                } else {
                    print_case(first, sat, teph, time, geph->toe, geph->iode, svh, var, rs,
                               dts[0], &svh_issue, var_issue, rs_issue, dts_issue[0]);
                    differing++;
                }
            } else {
                seph = selseph(teph, sat, &nav);
                if (!seph) {
                    fprintf(stderr, "no SBAS record for sat %d\n", sat);
                    return 1;
                }
                print_case(first, sat, teph, time, seph->t0, -1, svh, var, rs, dts[0], NULL,
                           0.0, NULL, 0.0);
            }
            first = 0;
            count++;
        }
    }
    for (k = 0; k < nav.ns; k++) {
        static const double offsets[] = {-40, -30, -20, -10, -5, 5, 10, 20, 30, 40};
        int d, j, kept = 0;
        seph = nav.seph + k;
        if (satexclude(seph->sat, var_uraeph(SYS_SBS, seph->sva), seph->svh, NULL)) continue;
        for (d = 0; d < 10 && kept < 3; d++) {
            teph = timeadd(seph->t0, offsets[d]);
            if (selseph(teph, seph->sat, &nav) != seph) continue;
            for (j = 0; j < 250 && kept < 3; j++) {
                double once, step_rs[3], step_v[3];
                int i, differs = 0;
                tau = 0.0675 + 0.0125 * fmod(golden * (250 * d + j + 1), 1.0);
                time = timeadd(teph, -tau);
                if (!ephpos(time, teph, seph->sat, &nav, -1, rs, dts, &var, &svh)) continue;
                once = (double)((long double)(time.time - seph->t0.time) +
                                (long double)(time.sec - seph->t0.sec) + (long double)1E-3);
                for (i = 0; i < 3; i++) {
                    step_rs[i] = seph->pos[i] + seph->vel[i] * once +
                                 seph->acc[i] * once * once / 2.0;
                    step_v[i] = (step_rs[i] - rs[i]) / 1E-3;
                    differs |= memcmp(&step_v[i], &rs[i + 3], sizeof(double)) != 0;
                }
                if (!differs) continue;
                print_case(first, seph->sat, teph, time, seph->t0, -1, svh, var, rs, dts[0],
                           NULL, 0.0, NULL, 0.0);
                first = 0;
                count++;
                stepped++;
                kept++;
            }
        }
    }
    printf("\n]\n");
    fprintf(stderr, "%d SBAS cases the once-rounded step separates\n", stepped);
    fprintf(stderr, "%d cases, %d with a different GLONASS issue record\n", count, differing);
    return 0;
}
