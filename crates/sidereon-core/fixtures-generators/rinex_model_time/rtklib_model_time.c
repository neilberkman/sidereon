/*
 * RTKLIB time conversions and broadcast ionosphere delay at RINEX receive labels.
 *
 * Reads `cases.tsv` on standard input and writes, for each line, the line itself
 * followed by what unmodified RTKLIB (rtklibexplorer/RTKLIB demo5, commit
 * 75a2e56275485b21a67bd35bc94bbeb8936e1a74) returns for it. Every binary64 value
 * is the hexadecimal of its IEEE 754 bits; whole seconds are counted from J2000
 * (2000-01-01 12:00:00 in the label's own time system).
 *
 *   klobuchar a0..a3 b0..b3 lat_rad lon_rad height_m az_rad el_rad
 *       GPS Klobuchar coefficients and the receiver geometry for `ionocorr`.
 *   nequick ai0 ai1 ai2 station_lon_deg station_lat_deg station_height_m
 *           satellite_lon_deg satellite_lat_deg satellite_height_m
 *       Galileo coefficients and the fixed ray written to the NeQuick-G input.
 *   utc name year month day hour minute second
 *       `epoch2time` of the UTC label, then `utc2gpst`:
 *       + gps_whole gps_fraction
 *   gps name year month day hour minute second
 *       `epoch2time` of the GPS label, then `time2gpst`, `gpst2utc` and
 *       `ionocorr` with IONOOPT_BRDC:
 *       + gps_whole gps_fraction week tow utc_whole utc_fraction utc_month
 *         utc_hours ion_m var_m2
 *       where utc_month is `time2epoch`'s month of the UTC epoch and utc_hours
 *       its whole seconds since midnight plus the fraction, over 3600.
 *
 * Each `gps` line also writes a NeQuick-G `tec` case, with that UTC month and
 * hour (`%.17g`, which restates a binary64 exactly) and the `nequick` ray, to the
 * file named by the first argument.
 *
 * usage: rtklib_model_time <nequick-cases> < cases.tsv
 */
#include <float.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && sizeof(double) == sizeof(uint64_t),
               "binary64 required");

/* Callbacks the RTKLIB library units expect from an application. */
int showmsg(const char *format, ...) { (void)format; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

static nav_t nav;

static void hex(double value)
{
    uint64_t word;
    memcpy(&word, &value, sizeof(word));
    printf(" %016" PRIx64, word);
}

static long long since_j2000(gtime_t t)
{
    static const double j2000[6] = {2000, 1, 1, 12, 0, 0};
    return (long long)(t.time - epoch2time(j2000).time);
}

int main(int argc, char **argv)
{
    if (argc != 2) {
        fputs("usage: rtklib_model_time <nequick-cases> < cases.tsv\n", stderr);
        return EXIT_FAILURE;
    }
    FILE *nequick_out = fopen(argv[1], "w");
    if (!nequick_out) {
        return EXIT_FAILURE;
    }
    double pos[3] = {0}, azel[2] = {0};
    char ray[256] = "", coefficients[128] = "";
    int have_klobuchar = 0;
    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\n")] = '\0';
        char kind[16], name[64];
        int offset;
        if (sscanf(line, "%15s %n", kind, &offset) != 1) {
            return EXIT_FAILURE;
        }
        const char *input = line + offset;
        printf("%s", line);
        if (!strcmp(kind, "klobuchar")) {
            double *ion = nav.ion_gps;
            if (sscanf(input, "%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf%lf", &ion[0], &ion[1],
                       &ion[2], &ion[3], &ion[4], &ion[5], &ion[6], &ion[7], &pos[0], &pos[1],
                       &pos[2], &azel[0], &azel[1]) != 13) {
                return EXIT_FAILURE;
            }
            have_klobuchar = 1;
        } else if (!strcmp(kind, "nequick")) {
            char a[3][32], r[6][32];
            if (sscanf(input, "%31s%31s%31s%31s%31s%31s%31s%31s%31s", a[0], a[1], a[2], r[0],
                       r[1], r[2], r[3], r[4], r[5]) != 9) {
                return EXIT_FAILURE;
            }
            snprintf(coefficients, sizeof(coefficients), "%s %s %s", a[0], a[1], a[2]);
            snprintf(ray, sizeof(ray), "%s %s %s %s %s %s", r[0], r[1], r[2], r[3], r[4], r[5]);
        } else if (!strcmp(kind, "utc") || !strcmp(kind, "gps")) {
            double ep[6];
            if (sscanf(input, "%63s%lf%lf%lf%lf%lf%lf", name, &ep[0], &ep[1], &ep[2], &ep[3],
                       &ep[4], &ep[5]) != 7) {
                return EXIT_FAILURE;
            }
            gtime_t label = epoch2time(ep);
            if (!strcmp(kind, "utc")) {
                gtime_t gps = utc2gpst(label);
                printf(" %lld", since_j2000(gps));
                hex(gps.sec);
            } else {
                if (!have_klobuchar || !ray[0]) {
                    return EXIT_FAILURE;
                }
                int week;
                double tow = time2gpst(label, &week);
                gtime_t utc = gpst2utc(label);
                double utc_ep[6];
                time2epoch(utc, utc_ep);
                long long midnight = (long long)utc.time / 86400 * 86400;
                if ((long long)utc.time < midnight) {
                    midnight -= 86400;
                }
                double utc_hours = ((double)((long long)utc.time - midnight) + utc.sec) / 3600.0;
                double ion, var;
                if (!ionocorr(label, &nav, satno(SYS_GPS, 1), pos, azel, IONOOPT_BRDC, &ion,
                              &var)) {
                    return EXIT_FAILURE;
                }
                printf(" %lld", since_j2000(label));
                hex(label.sec);
                printf(" %d", week);
                hex(tow);
                printf(" %lld", since_j2000(utc));
                hex(utc.sec);
                printf(" %d", (int)utc_ep[1]);
                hex(utc_hours);
                hex(ion);
                hex(var);
                fprintf(nequick_out, "tec %s %s %d %.17g %s\n", name, coefficients, (int)utc_ep[1],
                        utc_hours, ray);
            }
        } else {
            return EXIT_FAILURE;
        }
        putchar('\n');
    }
    if (fclose(nequick_out) != 0) {
        return EXIT_FAILURE;
    }
    return ferror(stdin) || ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
