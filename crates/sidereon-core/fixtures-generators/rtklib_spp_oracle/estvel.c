/* RTKLIB demo5 75a2e562. Record pntpos and estvel with local angles
 * recomputed at the returned receiver position for each SPP solver. */
#include "rtklib.h"
#include "../rtklib_bits.h"

/* estvel copies only x[0..2] to sol_t. Read x[3] from that same converged
 * vector, in metres per second, before the local array goes out of scope. */
static double *velocity_out;
static double drift;
static void capture(double *dst, const double *src, int n, int m)
{
    if (dst == velocity_out && n == 3 && m == 1) drift = src[3];
    matcpy(dst, src, n, m);
}
#define matcpy capture
#include "pntpos.c"
#undef matcpy

int showmsg(const char *format, ...) { (void)format; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

static void print_solution(const sol_t *sol)
{
    if (!isfinite(drift)) {
        fprintf(stderr, "estvel did not converge\n");
        exit(1);
    }
    printf("{\"position_m\":");
    print_bits_vector(sol->rr, 3);
    printf(",\"velocity_m_s\":");
    print_bits_vector(sol->rr + 3, 3);
    printf(",\"drift_s_s\":");
    print_bits(drift / CLIGHT);
    putchar('}');
}

static void read_position(double *rr)
{
    if (scanf("%lf%lf%lf", rr, rr + 1, rr + 2) != 3) exit(1);
}

static void at_spp_position(const double *rr, const obsd_t *obs, int n, const nav_t *nav,
                            const prcopt_t *opt, const double *rs, const double *dts,
                            const int *vsat)
{
    sol_t sol = {0};
    double pos[3], e[3], azel[2*MAXOBS] = {0};
    matcpy(sol.rr, rr, 3, 1);
    ecef2pos(sol.rr, pos);
    for (int i = 0; i < n; i++) {
        if (!vsat[i]) continue;
        if (geodist(rs + 6*i, sol.rr, e) <= 0.0) exit(1);
        satazel(pos, e, azel + 2*i);
    }
    velocity_out = sol.rr + 3;
    drift = NAN;
    estvel(obs, n, rs, dts, nav, opt, &sol, azel, vsat);
    print_solution(&sol);
}

static void record(const obsd_t *obs, int n, const nav_t *nav,
                   const prcopt_t *opt, const sta_t *sta)
{
    sol_t sol = {0};
    ssat_t ssat[MAXSAT] = {0};
    double rs[6*MAXOBS], dts[2*MAXOBS], var[MAXOBS], azel[2*MAXOBS];
    int svh[MAXOBS], vsat[MAXOBS];
    char msg[256];

    matcpy(sol.rr, sta->pos, 3, 1);
    velocity_out = sol.rr + 3;
    drift = NAN;
    if (!pntpos(obs, n, nav, opt, &sol, azel, ssat, msg)) {
        fprintf(stderr, "pntpos failed: %s\n", msg);
        exit(1);
    }
    printf("{\"pntpos\":");
    print_solution(&sol);
    satposs(obs[0].time, obs, n, nav, opt->sateph, rs, dts, var, svh);
    printf(",\"satellites\":{");
    for (int i = 0; i < n; i++) {
        char id[8];
        satno2id(obs[i].sat, id);
        vsat[i] = ssat[obs[i].sat - 1].vs;
        printf("%s\"%s\":{\"used\":%s,\"drift_s_s\":", i ? "," : "", id,
               vsat[i] ? "true" : "false");
        print_bits(dts[2*i+1]);
        if (vsat[i]) {
            printf(",\"doppler_hz\":");
            print_bits(obs[i].D[0]);
            printf(",\"state\":");
            print_bits_vector(rs + 6*i, 6);
            printf(",\"azel\":");
            print_bits_vector(azel + 2*i, 2);
        }
        putchar('}');
    }
    printf("},\"estpos_spp\":");
    at_spp_position(sol.rr, obs, n, nav, opt, rs, dts, vsat);
    printf(",\"spp\":");
    double rr[3];
    read_position(rr);
    at_spp_position(rr, obs, n, nav, opt, rs, dts, vsat);
    putchar('}');
}

/* The synthetic RINEX epoch has linear satellite states and zero clocks. */
static void synthetic(const nav_t *nav, const prcopt_t *opt)
{
    obsd_t obs[MAXOBS] = {0};
    double rs[6*MAXOBS], dts[2*MAXOBS] = {0};
    int n, vsat[MAXOBS];
    if (scanf("%d", &n) != 1 || n != 6) exit(1);
    for (int i = 0; i < n; i++) {
        int prn;
        double doppler;
        if (scanf("%d%lf", &prn, &doppler) != 2) exit(1);
        obs[i].sat = satno(SYS_GPS, prn);
        obs[i].code[0] = CODE_L1C;
        obs[i].D[0] = (float)doppler;
        vsat[i] = 1;
        for (int j = 0; j < 6; j++) {
            if (scanf("%lf", rs + 6*i + j) != 1) exit(1);
        }
    }
    double rr[3];
    read_position(rr);
    at_spp_position(rr, obs, n, nav, opt, rs, dts, vsat);

    /* One unavailable frequency and five rows with unequal range-rate errors. */
    obs[0].code[0] = CODE_NONE;
    obs[1].code[0] = CODE_L2C;
    printf(",\n\"mixed\":");
    at_spp_position(rr, obs, n, nav, opt, rs, dts, vsat);
}

int main(int argc, char **argv)
{
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t sta = {0};
    prcopt_t opt = prcopt_default;
    if (argc != 3 || readrnx(argv[1], 1, "-GL1C", &obs, NULL, &sta) <= 0 ||
        readrnx(argv[2], 1, "", NULL, &nav, NULL) <= 0) return 1;
    sortobs(&obs);
    uniqnav(&nav);
    opt.mode = PMODE_SINGLE;
    opt.sateph = EPHOPT_BRDC;
    opt.navsys = SYS_GPS;
    opt.nf = 1;
    opt.elmin = 10.0 * D2R;
    opt.ionoopt = IONOOPT_OFF;
    opt.tropopt = TROPOPT_SAAS;
    putchar('[');
    for (int i = 0; i < obs.n;) {
        obsd_t epoch[MAXOBS];
        gtime_t time = obs.data[i].time;
        int n = 0;
        if (i) printf(",\n");
        do {
            if (satsys(obs.data[i].sat, NULL) == SYS_GPS) {
                if (n >= MAXOBS) return 1;
                epoch[n++] = obs.data[i];
            }
        } while (++i < obs.n && timediff(obs.data[i].time, time) == 0.0);
        if (!n) return 1;
        record(epoch, n, &nav, &opt, &sta);
    }
    printf("],\n\"synthetic\":");
    synthetic(&nav, &opt);
    freeobs(&obs);
    freenav(&nav, 0xFF);
    double extra;
    return scanf("%lf", &extra) != EOF;
}
