/* Reference Chain 1 Step 5: troposphere (RTKLIB tropmodel + tropmapf) and
 * ionosphere (RTKLIB readtec + iontec, with rescode carrier scaling) along
 * each satellite pass event direction.
 *
 * Reads station geodetic coordinates (lat_deg_hex, lon_deg_hex, alt_m_hex),
 * relative humidity (humi_hex), carrier frequency (freq_hz_hex), IONEX path,
 * and per-event lines on stdin:
 *   <time_mode:epoch|gtime> <a0> <a1> <a2> <a3> <a4> <a5> <az_deg_hex> <el_deg_hex>
 * where:
 *   epoch: a0..a4 = y m d h min (int), a5 = sec_hex (binary64) -> RTKLIB epoch2time
 *   gtime: a0 = whole_unix_s (int64), a1 = frac_s_hex (binary64), a2..a5 ignored
 *
 * Writes per-event lines of 7 binary64 hex words on stdout:
 *   zhd_m ztd_m map_dry map_wet slant_dry_m slant_total_m iono_m
 */

#define _GNU_SOURCE
#include <float.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "rtklib.h"

#ifdef IERS_MODEL
#error "Niell mapping (nmf) requires IERS_MODEL undefined"
#endif

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MIN_EXP != -1021 || DBL_MAX_EXP != 1024
#error "IEEE-754 binary64 double required"
#endif

#ifdef RTKLIB_PINNED_BUILD
#if !defined(ORACLE_MATH_H) || !defined(ORACLE_MATH_TAN)
#error "pinned RTKLIB build requires portable-math/math.h and ORACLE_MATH_TAN"
#endif
#if defined(__FAST_MATH__)
#error "pinned RTKLIB build forbids fast-math"
#endif
#endif

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static uint64_t f64_to_u64(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

static double hex_to_f64(const char *hex)
{
    const char *s = hex;
    if (s[0] == '0' && (s[1] == 'x' || s[1] == 'X')) s += 2;
    char *end = NULL;
    uint64_t bits = strtoull(s, &end, 16);
    if (!end || *end != '\0') {
        fprintf(stderr, "invalid hex binary64: %s\n", hex);
        exit(2);
    }
    double x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

static double monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

typedef struct {
    int is_epoch;
    double ep[6];
    gtime_t t;
    double az_deg;
    double el_deg;
} media_event_t;

static double run_media_bench_once(const media_event_t *events, size_t count,
                                   const nav_t *nav, const double pos[3],
                                   const double zazel[2], double humi, double scale)
{
    double sink = 0.0;
    for (size_t i = 0; i < count; i++) {
        gtime_t t = events[i].is_epoch ? epoch2time(events[i].ep) : events[i].t;
        double azel[2] = {events[i].az_deg * D2R, events[i].el_deg * D2R};
        double zhd = tropmodel(t, pos, zazel, 0.0);
        double ztd = tropmodel(t, pos, zazel, humi);
        double mw = 0.0;
        double mh = tropmapf(t, pos, azel, &mw);
        double slant_dry = zhd * mh;
        double slant_total = zhd * mh + (ztd - zhd) * mw;
        double dion = 0.0, vion = 0.0;
        if (iontec(t, nav, pos, azel, 0, &dion, &vion) != 1) {
            fprintf(stderr, "iontec failed during benchmark at event %zu\n", i);
            exit(1);
        }
        double iono_m = dion * scale;
        sink += slant_dry + slant_total + iono_m;
    }
    return sink;
}

int main(int argc, char **argv)
{
    int bench_warmup = 0;
    int bench_repeat = 0;
    if (argc == 11 && strcmp(argv[7], "--bench-warmup") == 0 && strcmp(argv[9], "--bench-repeat") == 0) {
        bench_warmup = atoi(argv[8]);
        bench_repeat = atoi(argv[10]);
        if (bench_warmup < 0 || bench_repeat <= 0) {
            fprintf(stderr, "invalid --bench-warmup / --bench-repeat\n");
            return 2;
        }
    } else if (argc != 7) {
        fprintf(stderr,
                "usage: %s <ionex> <lat_deg_hex> <lon_deg_hex> <alt_m_hex> <humi_hex> <freq_hz_hex>"
                " [--bench-warmup W --bench-repeat R]\n",
                argv[0]);
        return 2;
    }
    const char *ionex_path = argv[1];
    double lat_deg = hex_to_f64(argv[2]);
    double lon_deg = hex_to_f64(argv[3]);
    double alt_m = hex_to_f64(argv[4]);
    double humi = hex_to_f64(argv[5]);
    double freq_hz = hex_to_f64(argv[6]);

    double load_start = monotonic_s();
    nav_t nav = {0};
    readtec(ionex_path, &nav, 1);
    double load_s = monotonic_s() - load_start;
    if (nav.nt <= 0) {
        fprintf(stderr, "readtec read 0 maps from %s\n", ionex_path);
        return 1;
    }

    double pos[3] = {lat_deg * D2R, lon_deg * D2R, alt_m};
    double zazel[2] = {0.0, PI / 2.0};
    double scale = (FREQL1 / freq_hz) * (FREQL1 / freq_hz);

    if (bench_repeat > 0) {
        size_t cap = 256, count = 0;
        media_event_t *events = malloc(cap * sizeof(media_event_t));
        if (!events) {
            fprintf(stderr, "out of memory\n");
            freenav(&nav, 0xFF);
            return 1;
        }
        char tmode[16];
        while (scanf("%15s", tmode) == 1) {
            if (count == cap) {
                cap *= 2;
                media_event_t *grown = realloc(events, cap * sizeof(media_event_t));
                if (!grown) {
                    fprintf(stderr, "out of memory\n");
                    free(events);
                    freenav(&nav, 0xFF);
                    return 1;
                }
                events = grown;
            }
            media_event_t ev;
            memset(&ev, 0, sizeof ev);
            char az_hex[32], el_hex[32];
            if (strcmp(tmode, "epoch") == 0) {
                int y, mo, da, hr, mn;
                char sec_hex[32];
                if (scanf("%d %d %d %d %d %31s %31s %31s",
                          &y, &mo, &da, &hr, &mn, sec_hex, az_hex, el_hex) != 8) {
                    fprintf(stderr, "malformed epoch line\n");
                    free(events);
                    freenav(&nav, 0xFF);
                    return 1;
                }
                ev.is_epoch = 1;
                ev.ep[0] = (double)y;
                ev.ep[1] = (double)mo;
                ev.ep[2] = (double)da;
                ev.ep[3] = (double)hr;
                ev.ep[4] = (double)mn;
                ev.ep[5] = hex_to_f64(sec_hex);
            } else if (strcmp(tmode, "gtime") == 0) {
                long long whole_s;
                char frac_hex[32];
                if (scanf("%lld %31s %31s %31s", &whole_s, frac_hex, az_hex, el_hex) != 4) {
                    fprintf(stderr, "malformed gtime line\n");
                    free(events);
                    freenav(&nav, 0xFF);
                    return 1;
                }
                ev.is_epoch = 0;
                ev.t.time = (time_t)whole_s;
                ev.t.sec = hex_to_f64(frac_hex);
            } else {
                fprintf(stderr, "unknown time mode: %s\n", tmode);
                free(events);
                freenav(&nav, 0xFF);
                return 1;
            }
            ev.az_deg = hex_to_f64(az_hex);
            ev.el_deg = hex_to_f64(el_hex);
            events[count++] = ev;
        }
        if (!feof(stdin)) {
            free(events);
            freenav(&nav, 0xFF);
            return 1;
        }
        double *samples = calloc((size_t)bench_repeat, sizeof(double));
        if (!samples) {
            fprintf(stderr, "out of memory\n");
            free(events);
            freenav(&nav, 0xFF);
            return 1;
        }
        volatile double sink = 0.0;
        for (int w = 0; w < bench_warmup; w++) {
            sink += run_media_bench_once(events, count, &nav, pos, zazel, humi, scale);
        }
        for (int r = 0; r < bench_repeat; r++) {
            double t0 = monotonic_s();
            sink += run_media_bench_once(events, count, &nav, pos, zazel, humi, scale);
            samples[r] = monotonic_s() - t0;
        }
        printf("{\"load_s\": %.9f, \"count\": %zu, \"warmup\": %d, \"sink\": %.17g, \"samples_s\": [",
               load_s, count, bench_warmup, (double)sink);
        for (int r = 0; r < bench_repeat; r++) {
            if (r > 0) fputs(", ", stdout);
            printf("%.9f", samples[r]);
        }
        puts("]}");
        free(samples);
        free(events);
        freenav(&nav, 0xFF);
        return 0;
    }

    char tmode[16];
    while (scanf("%15s", tmode) == 1) {
        gtime_t t = {0};
        char az_hex[32], el_hex[32];
        if (strcmp(tmode, "epoch") == 0) {
            int y, mo, da, hr, mn;
            char sec_hex[32];
            if (scanf("%d %d %d %d %d %31s %31s %31s",
                      &y, &mo, &da, &hr, &mn, sec_hex, az_hex, el_hex) != 8) {
                fprintf(stderr, "malformed epoch line\n");
                return 1;
            }
            double ep[6] = {(double)y, (double)mo, (double)da,
                            (double)hr, (double)mn, hex_to_f64(sec_hex)};
            t = epoch2time(ep);
        } else if (strcmp(tmode, "gtime") == 0) {
            long long whole_s;
            char frac_hex[32];
            if (scanf("%lld %31s %31s %31s", &whole_s, frac_hex, az_hex, el_hex) != 4) {
                fprintf(stderr, "malformed gtime line\n");
                return 1;
            }
            t.time = (time_t)whole_s;
            t.sec = hex_to_f64(frac_hex);
        } else {
            fprintf(stderr, "unknown time mode: %s\n", tmode);
            return 1;
        }

        double azel[2] = {hex_to_f64(az_hex) * D2R, hex_to_f64(el_hex) * D2R};
        double zhd = tropmodel(t, pos, zazel, 0.0);
        double ztd = tropmodel(t, pos, zazel, humi);
        double mw = 0.0;
        double mh = tropmapf(t, pos, azel, &mw);
        double slant_dry = zhd * mh;
        double slant_total = zhd * mh + (ztd - zhd) * mw;

        double dion = 0.0, vion = 0.0;
        int ion_ok = iontec(t, &nav, pos, azel, 0, &dion, &vion);
        if (ion_ok != 1) {
            fprintf(stderr, "iontec failed (stat=%d)\n", ion_ok);
            return 1;
        }
        double iono_m = dion * scale;

        printf("%016" PRIx64 " %016" PRIx64 " %016" PRIx64 " %016" PRIx64
               " %016" PRIx64 " %016" PRIx64 " %016" PRIx64 "\n",
               f64_to_u64(zhd),
               f64_to_u64(ztd),
               f64_to_u64(mh),
               f64_to_u64(mw),
               f64_to_u64(slant_dry),
               f64_to_u64(slant_total),
               f64_to_u64(iono_m));
    }

    freenav(&nav, 0xFF);
    return feof(stdin) ? 0 : 1;
}
