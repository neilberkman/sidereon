/*
 * RTKLIB demo5 `ephpos` for one GPS LNAV data set chosen by its IODE: the first
 * healthy data set of G03 transmitted after its maneuver of 2024-01-05 (NANU
 * 2023075 and 2024001), IODE 46 with toe at 482384 s of GPS week 2295.
 *
 * The navigation file is read by RTKLIB `readrnx` and ordered by `uniqnav`. The
 * unmodified static `ephpos` (this translation unit includes `ephemeris.c`) is
 * called with that IODE, so `seleph` returns the data set whatever its health
 * and the others' reference epochs, and evaluates it at each epoch and at
 * `timeadd(time, 1E-3)`: the position and clock of `eph2pos`, and the velocity
 * and clock drift as differences over 1 ms. Each epoch is toe plus an offset;
 * the fixture records it as whole seconds since J2000 in GPS time and the bits
 * of the fraction RTKLIB holds beside them.
 */
#include "ephemeris.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define WEEK 2295
#define PRN 3
#define IODE 46
#define TOE_SOW 482384.0

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

int main(int argc, char **argv)
{
    static nav_t nav;
    const double j2000[6] = {2000, 1, 1, 12, 0, 0};
    const double offsets_s[4] = {0.0, -3600.0, 5400.5, -7201.0};
    const int sat = satno(SYS_GPS, PRN);
    const gtime_t origin = epoch2time(j2000);
    const gtime_t toe = gpst2time(WEEK, TOE_SOW);

    if (argc < 2 || readrnx(argv[1], 0, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "navigation file not read\n");
        return 1;
    }
    uniqnav(&nav);

    printf("\"gps_week\":%d,\"prn\":%d,\"iode\":%d,\"toe_sow\":%.1f,\n\"fields\":[",
           WEEK, PRN, IODE, TOE_SOW);
    printf("\"epoch_j2000_whole_s\",\"epoch_fraction_bits\",\"svh\",\"x_m\",\"y_m\",\"z_m\",");
    printf("\"vx_m_s\",\"vy_m_s\",\"vz_m_s\",\"clock_s\",\"clock_drift_s_s\"],\n\"cases\":[");
    for (int i = 0; i < 4; i++) {
        const gtime_t time = timeadd(toe, offsets_s[i]);
        double rs[6], dts[2], variance;
        int health;

        if (!ephpos(time, toe, sat, &nav, IODE, rs, dts, &variance, &health)) {
            fprintf(stderr, "GPS ephemeris evaluation failed\n");
            return 1;
        }
        printf("%s\n[%lld,", i ? "," : "", (long long)(time.time - origin.time));
        print_bits(time.sec);
        printf(",%d", health);
        for (int j = 0; j < 6; j++) {
            putchar(',');
            print_bits(rs[j]);
        }
        for (int j = 0; j < 2; j++) {
            putchar(',');
            print_bits(dts[j]);
        }
        putchar(']');
    }
    printf("]\n");
    return 0;
}
