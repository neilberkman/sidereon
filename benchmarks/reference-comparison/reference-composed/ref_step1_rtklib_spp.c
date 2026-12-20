/* Reference Chain 1 Step 1: RINEX observations + navigation -> receiver ECEF
 * position via RTKLIB demo5 readrnx and pntpos.
 *
 * Every binary64 output is emitted as 16 lowercase hexadecimal digits (IEEE-754
 * bit pattern). Unmodified pntpos.c is included to capture the pre-update
 * chi-square statistic and iteration count without modifying RTKLIB's arithmetic.
 *
 * Usage:
 *   ref_step1_rtklib_spp <obs.rnx> <nav.rnx> <mode:gps|multi> <elmin_deg_hex> <out.json>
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

static int record_lsq(const double *, const double *, int, int, double *, double *);

#define lsq record_lsq
#include "pntpos.c"
#undef lsq

static double tracked_state[NX];
static double pre_update_state[NX];
static double last_chi_square;
static int last_iterations;

static int record_lsq(const double *h, const double *v, int nx, int nv,
                      double *step, double *covariance)
{
    int status = lsq(h, v, nx, nv, step, covariance);
    if (nx == NX && status == 0) {
        memcpy(pre_update_state, tracked_state, sizeof pre_update_state);
        for (int i = 0; i < nx; i++) tracked_state[i] += step[i];
        last_iterations++;
        last_chi_square = dot(v, v, nv);
    }
    return status;
}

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

static void write_hex(FILE *out, double x)
{
    fprintf(out, "\"%016" PRIx64 "\"", f64_to_u64(x));
}

static double monotonic_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1.0e-9;
}

typedef struct {
    int epoch_index;
    int status;
    double rr[3];
} bench_epoch_t;

static double run_spp_bench_once(const obs_t *obs, const nav_t *nav, const sta_t *sta,
                                 int navsys, const prcopt_t *opt,
                                 bench_epoch_t *results, int *total_out, int *solved_out)
{
    int epoch_index = 0;
    int solved_count = 0;
    double sink = 0.0;
    for (int i = 0; i < obs->n; ) {
        int j = i + 1;
        while (j < obs->n && timediff(obs->data[j].time, obs->data[i].time) == 0.0) j++;

        obsd_t batch[MAXOBS];
        int n = 0;
        for (int k = i; k < j && n < MAXOBS; k++) {
            if (satsys(obs->data[k].sat, NULL) & navsys) {
                batch[n++] = obs->data[k];
            }
        }
        i = j;
        if (n == 0) continue;

        sol_t sol = {{0}};
        ssat_t ssat[MAXSAT] = {{0}};
        double azel[MAXOBS * 2] = {0};
        char msg[256] = "";
        memcpy(sol.rr, sta->pos, 3 * sizeof(double));
        memset(tracked_state, 0, sizeof tracked_state);
        memcpy(tracked_state, sta->pos, 3 * sizeof(double));
        memset(pre_update_state, 0, sizeof pre_update_state);
        last_iterations = 0;
        last_chi_square = 0.0;

        int stat = pntpos(batch, n, nav, opt, &sol, azel, ssat, msg);
        results[epoch_index].epoch_index = epoch_index;
        results[epoch_index].status = stat;
        if (stat == 1) {
            solved_count++;
            memcpy(results[epoch_index].rr, sol.rr, 3 * sizeof(double));
            sink += sol.rr[0] + sol.rr[1] + sol.rr[2];
        } else {
            results[epoch_index].rr[0] = 0.0;
            results[epoch_index].rr[1] = 0.0;
            results[epoch_index].rr[2] = 0.0;
        }
        epoch_index++;
    }
    *total_out = epoch_index;
    *solved_out = solved_count;
    return sink;
}

int main(int argc, char **argv)
{
    int bench_warmup = 0;
    int bench_repeat = 0;
    if (argc == 10 && strcmp(argv[6], "--bench-warmup") == 0 && strcmp(argv[8], "--bench-repeat") == 0) {
        bench_warmup = atoi(argv[7]);
        bench_repeat = atoi(argv[9]);
        if (bench_warmup < 0 || bench_repeat <= 0) {
            fprintf(stderr, "invalid --bench-warmup / --bench-repeat\n");
            return 2;
        }
    } else if (argc != 6) {
        fprintf(stderr,
                "usage: %s <obs.rnx> <nav.rnx> <gps|multi> <elmin_deg_hex> <out.json>"
                " [--bench-warmup W --bench-repeat R]\n",
                argv[0]);
        return 2;
    }
    const char *obs_path = argv[1];
    const char *nav_path = argv[2];
    const char *mode = argv[3];
    double elmin_deg = hex_to_f64(argv[4]);
    const char *out_path = argv[5];

    const char *rnx_opt = NULL;
    int navsys = 0;
    if (strcmp(mode, "gps") == 0) {
        rnx_opt = "-GL1C";
        navsys = SYS_GPS;
    } else if (strcmp(mode, "multi") == 0) {
        rnx_opt = "-GL1C -EL1C -CL2I";
        navsys = SYS_GPS | SYS_GAL | SYS_CMP;
    } else {
        fprintf(stderr, "unknown mode: %s\n", mode);
        return 2;
    }

    double load_start = monotonic_s();
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t sta = {0};
    if (readrnx(obs_path, 1, rnx_opt, &obs, NULL, &sta) <= 0) {
        fprintf(stderr, "readrnx failed on obs: %s\n", obs_path);
        return 1;
    }
    if (readrnx(nav_path, 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "readrnx failed on nav: %s\n", nav_path);
        return 1;
    }
    sortobs(&obs);
    uniqnav(&nav);
    double load_s = monotonic_s() - load_start;

    prcopt_t opt = prcopt_default;
    opt.mode = PMODE_SINGLE;
    opt.nf = 1;
    opt.navsys = navsys;
    opt.elmin = elmin_deg * D2R;
    opt.sateph = EPHOPT_BRDC;
    opt.ionoopt = IONOOPT_BRDC;
    opt.tropopt = TROPOPT_SAAS;
    opt.posopt[4] = 0; /* RAIM FDE off, matching RtklibSppOptions::default() */

    if (bench_repeat > 0) {
        bench_epoch_t *results = calloc((size_t)(obs.n > 0 ? obs.n : 1), sizeof(bench_epoch_t));
        double *samples = calloc((size_t)bench_repeat, sizeof(double));
        if (!results || !samples) {
            fprintf(stderr, "out of memory\n");
            free(results);
            free(samples);
            freeobs(&obs);
            freenav(&nav, 0xFF);
            return 1;
        }
        int total_epochs = 0;
        int solved_epochs = 0;
        volatile double sink = 0.0;
        for (int w = 0; w < bench_warmup; w++) {
            sink += run_spp_bench_once(&obs, &nav, &sta, navsys, &opt,
                                       results, &total_epochs, &solved_epochs);
        }
        for (int r = 0; r < bench_repeat; r++) {
            double t0 = monotonic_s();
            sink += run_spp_bench_once(&obs, &nav, &sta, navsys, &opt,
                                       results, &total_epochs, &solved_epochs);
            samples[r] = monotonic_s() - t0;
        }
        FILE *out = fopen(out_path, "w");
        if (!out) {
            perror(out_path);
            free(results);
            free(samples);
            freeobs(&obs);
            freenav(&nav, 0xFF);
            return 1;
        }
        fprintf(out, "{\"load_s\": %.9f, \"warmup\": %d, \"repeat\": %d, "
                     "\"total_epochs\": %d, \"solved_epochs\": %d, \"sink\": %.17g, \"samples_s\": [",
                load_s, bench_warmup, bench_repeat, total_epochs, solved_epochs, (double)sink);
        for (int r = 0; r < bench_repeat; r++) {
            if (r > 0) fputs(", ", out);
            fprintf(out, "%.9f", samples[r]);
        }
        fputs("], \"epochs\": [", out);
        int first_ep = 1;
        for (int i = 0; i < total_epochs; i++) {
            if (results[i].status != 1) continue;
            if (!first_ep) fputs(",", out);
            first_ep = 0;
            fprintf(out, "{\"epoch_index\": %d, \"status\": 1, \"position_m_bits\": [",
                    results[i].epoch_index);
            for (int k = 0; k < 3; k++) {
                if (k) fputs(", ", out);
                write_hex(out, results[i].rr[k]);
            }
            fputs("]}", out);
        }
        fputs("]}\n", out);
        fclose(out);
        free(results);
        free(samples);
        freeobs(&obs);
        freenav(&nav, 0xFF);
        return 0;
    }

    FILE *out = fopen(out_path, "w");
    if (!out) {
        perror(out_path);
        return 1;
    }

    fprintf(out, "{\n  \"step\": \"chain1_step1_spp\",\n");
    fprintf(out, "  \"reference\": \"RTKLIB demo5 75a2e56275485b21a67bd35bc94bbeb8936e1a74\",\n");
    fprintf(out, "  \"mode\": \"%s\",\n", mode);
    fprintf(out, "  \"elmin_deg_bits\": ");
    write_hex(out, elmin_deg);
    fprintf(out, ",\n  \"approx_position_m_bits\": [");
    for (int i = 0; i < 3; i++) {
        if (i) fputs(", ", out);
        write_hex(out, sta.pos[i]);
    }
    fprintf(out, "],\n  \"epochs\": [\n");

    int epoch_index = 0;
    int solved_count = 0;
    int first_out = 1;
    for (int i = 0; i < obs.n; ) {
        int j = i + 1;
        while (j < obs.n && timediff(obs.data[j].time, obs.data[i].time) == 0.0) j++;

        obsd_t batch[MAXOBS];
        int n = 0;
        for (int k = i; k < j && n < MAXOBS; k++) {
            if (satsys(obs.data[k].sat, NULL) & navsys) {
                batch[n++] = obs.data[k];
            }
        }
        i = j;
        if (n == 0) continue;

        sol_t sol = {{0}};
        ssat_t ssat[MAXSAT] = {{0}};
        double azel[MAXOBS * 2] = {0};
        char msg[256] = "";
        memcpy(sol.rr, sta.pos, 3 * sizeof(double));
        memset(tracked_state, 0, sizeof tracked_state);
        memcpy(tracked_state, sta.pos, 3 * sizeof(double));
        memset(pre_update_state, 0, sizeof pre_update_state);
        last_iterations = 0;
        last_chi_square = 0.0;

        int stat = pntpos(batch, n, &nav, &opt, &sol, azel, ssat, msg);

        double ep[6] = {0};
        time2epoch(batch[0].time, ep);

        if (!first_out) fputs(",\n", out);
        first_out = 0;
        fprintf(out, "    {\"epoch_index\": %d, \"gtime_time\": %" PRIdMAX ", \"gtime_sec_bits\": ",
                epoch_index, (intmax_t)batch[0].time.time);
        write_hex(out, batch[0].time.sec);
        fprintf(out, ", \"civil\": [%d, %d, %d, %d, %d], \"civil_sec_bits\": ",
                (int)ep[0], (int)ep[1], (int)ep[2], (int)ep[3], (int)ep[4]);
        write_hex(out, ep[5]);
        fprintf(out, ", \"status\": %d", stat);

        if (stat == 1) {
            solved_count++;
            fprintf(out, ", \"position_m_bits\": [");
            for (int k = 0; k < 3; k++) {
                if (k) fputs(", ", out);
                write_hex(out, sol.rr[k]);
            }
            fprintf(out, "], \"gps_clock_s_bits\": ");
            write_hex(out, sol.dtr[0]);
            fprintf(out, ", \"inter_system_clock_s_bits\": [");
            for (int k = 1; k < 6; k++) {
                if (k > 1) fputs(", ", out);
                write_hex(out, sol.dtr[k]);
            }
            fprintf(out, "], \"iterations\": %d, \"chi_square_bits\": ", last_iterations);
            write_hex(out, last_chi_square);
            fprintf(out, ", \"used_count\": %d", (int)sol.ns);
        } else {
            fprintf(out, ", \"message\": \"%s\"", msg);
        }
        fputs("}", out);
        epoch_index++;
    }

    fprintf(out, "\n  ],\n  \"total_epochs\": %d,\n  \"solved_epochs\": %d\n}\n",
            epoch_index, solved_count);
    fclose(out);
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return 0;
}
