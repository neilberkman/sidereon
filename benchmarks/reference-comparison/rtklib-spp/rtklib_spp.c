/* RTKLIB demo5 `pntpos`, one call per observation epoch.
 *
 * The configuration is the one fixtures-generators/rtklib_spp_oracle uses for its
 * `*_iono_tropo` runs: GPS L1 C/A (`readrnx` option -GL1C), broadcast
 * ephemerides, broadcast Klobuchar ionosphere, Saastamoinen troposphere, a
 * 10 degree mask, no RAIM, and the header APPROX POSITION XYZ as the initial
 * position of every epoch.
 *
 * usage:
 *   rtklib_spp warm epoch|batch <obs> <nav> <warmup> <min> <max> <min_ms>
 *   rtklib_spp cold <obs> <nav>
 *   rtklib_spp dump <obs> <nav> <output>
 */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <string.h>

#include "rtklib.h"
#include "bench_timing.h"

int showmsg(const char *format, ...) { (void)format; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

typedef struct {
    nav_t nav;
    sta_t sta;
    prcopt_t opt;
    obsd_t *data;
    int *first, *count, epochs;
    ssat_t *ssat;
    double check;
} spp_t;

static void load(spp_t *s, const char *obs_path, const char *nav_path)
{
    obs_t obs = {0};
    int i, k, n, total = 0;

    memset(s, 0, sizeof(*s));
    if (readrnx(obs_path, 1, "-GL1C", &obs, NULL, &s->sta) <= 0 ||
        readrnx(nav_path, 1, "", NULL, &s->nav, NULL) <= 0) {
        fprintf(stderr, "cannot read %s or %s\n", obs_path, nav_path);
        exit(1);
    }
    sortobs(&obs);
    uniqnav(&s->nav);

    s->opt = prcopt_default;
    s->opt.mode = PMODE_SINGLE;
    s->opt.navsys = SYS_GPS;
    s->opt.nf = 1;
    s->opt.elmin = 10.0 * D2R;
    s->opt.sateph = EPHOPT_BRDC;
    s->opt.ionoopt = IONOOPT_BRDC;
    s->opt.tropopt = TROPOPT_SAAS;
    s->opt.posopt[4] = 0;

    s->data = malloc(sizeof(obsd_t) * (size_t)(obs.n + 1));
    s->first = malloc(sizeof(int) * (size_t)(obs.n + 1));
    s->count = malloc(sizeof(int) * (size_t)(obs.n + 1));
    s->ssat = calloc(MAXSAT, sizeof(ssat_t));
    if (!s->data || !s->first || !s->count || !s->ssat) exit(1);
    for (i = 0; i < obs.n; i += n) {
        int m = 0;
        for (n = 1; i + n < obs.n && timediff(obs.data[i + n].time, obs.data[i].time) == 0.0;
             n++) {
        }
        s->first[s->epochs] = total;
        for (k = 0; k < n; k++) {
            if (satsys(obs.data[i + k].sat, NULL) != SYS_GPS || m >= MAXOBS) continue;
            s->data[total++] = obs.data[i + k];
            m++;
        }
        if (m == 0) continue;
        s->count[s->epochs++] = m;
    }
    freeobs(&obs);
}

static int solve_epoch(spp_t *s, int epoch, sol_t *sol)
{
    char msg[128] = "";
    int k;
    memset(sol, 0, sizeof(*sol));
    for (k = 0; k < 3; k++) sol->rr[k] = s->sta.pos[k];
    return pntpos(s->data + s->first[epoch], s->count[epoch], &s->nav, &s->opt, sol, NULL,
                  s->ssat, msg);
}

static void one_epoch(void *ctx, long index)
{
    spp_t *s = ctx;
    sol_t sol;
    solve_epoch(s, (int)(index % s->epochs), &sol);
    s->check += sol.rr[0];
}

static void all_epochs(void *ctx, long index)
{
    spp_t *s = ctx;
    sol_t sol;
    int e;
    (void)index;
    for (e = 0; e < s->epochs; e++) {
        solve_epoch(s, e, &sol);
        s->check += sol.rr[0];
    }
}

static void put_bits(FILE *out, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    fprintf(out, " %016" PRIx64, bits);
}

static void dump(spp_t *s, const char *path)
{
    FILE *out = fopen(path, "w");
    int e, k;
    if (!out) exit(1);
    for (e = 0; e < s->epochs; e++) {
        sol_t sol;
        double ep[6];
        int stat = solve_epoch(s, e, &sol), used = 0;
        time2epoch(s->data[s->first[e]].time, ep);
        fprintf(out, "%04d-%02d-%02dT%02d:%02d:%010.7f %d", (int)ep[0], (int)ep[1], (int)ep[2],
                (int)ep[3], (int)ep[4], ep[5], stat);
        for (k = 0; k < 3; k++) put_bits(out, sol.rr[k]);
        put_bits(out, sol.dtr[0]);
        fputc(' ', out);
        for (k = 0; k < MAXSAT; k++) {
            char id[8];
            if (!stat || !s->ssat[k].vs) continue;
            satno2id(k + 1, id);
            fprintf(out, "%s%s", used++ ? "," : "", id);
        }
        if (!used) fputc('-', out);
        fputc('\n', out);
    }
    fclose(out);
}

int main(int argc, char **argv)
{
    static spp_t s;
    if (argc == 9 && !strcmp(argv[1], "warm")) {
        bench_plan plan = bench_plan_from_args(argv + 5);
        load(&s, argv[3], argv[4]);
        if (!strcmp(argv[2], "epoch")) {
            bench_measure("epoch", 1, one_epoch, &s, plan);
        } else if (!strcmp(argv[2], "batch")) {
            bench_measure("batch", s.epochs, all_epochs, &s, plan);
        } else {
            return 2;
        }
    } else if (argc == 4 && !strcmp(argv[1], "cold")) {
        sol_t sol;
        load(&s, argv[2], argv[3]);
        if (!solve_epoch(&s, 0, &sol)) return 1;
        s.check += sol.rr[0];
    } else if (argc == 5 && !strcmp(argv[1], "dump")) {
        load(&s, argv[2], argv[3]);
        dump(&s, argv[4]);
    } else {
        fprintf(stderr, "usage: see the header of rtklib_spp.c\n");
        return 2;
    }
    fprintf(stderr, "checksum %.17g\n", s.check);
    return 0;
}
