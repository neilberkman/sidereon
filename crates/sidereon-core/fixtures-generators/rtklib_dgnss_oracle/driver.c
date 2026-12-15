/*
 * RTKLIB code-differential rover oracle.
 *
 * Forms pseudorange corrections at a surveyed base and solves a rover from its
 * corrected code with RTKLIB demo5's own single-point estimator, `estpos`. No
 * double difference is formed. For each case it prints, as one JSON object with
 * every number as the hex bits of its binary64 value:
 *
 * - the fixed base and rover observations and the processing options;
 * - the `satposs` states of the base and of the rover, each placed from its own
 *   observed code, and the rover states `satposs` places from the corrected code;
 * - each base correction, the `rescode` residual at the base position with a zero
 *   receiver clock, no elevation mask and the rover's code and bias options;
 * - every `estpos` iteration: the iterate, the `rescode` residuals, variances,
 *   look angles and design rows there, and the `lsq` step and double-precision
 *   inverse normal matrix `Q`, captured before `estpos` stores it in single
 *   precision;
 * - the returned state with `rescode` evaluated there.
 *
 * `generate.sh` builds it against unmodified RTKLIB demo5 75a2e562, except that
 * the code `rescode` reads is routed through `corrected_prange` below, which
 * subtracts the base correction. The rover is placed by `satposs` from its raw
 * observation, as `rtkpos` places a rover, and `estpos` solves the corrected code
 * with those states.
 *
 * The single-frequency case reads L1 C/A code with the broadcast group delay that
 * `prange` takes from the code. The ionosphere-free case hands RTKLIB the
 * ionosphere-free code `prange` forms from L1 C/A and L2 P(Y), as the crate's
 * interface takes it: `satposs` places from it, and `rescode` reads it with
 * `prange`'s ionosphere-free code variance (none) and the ionosphere-free
 * options. Neither case corrects the ionosphere or the troposphere.
 *
 * usage: driver <RINEX navigation file>
 */

#include <float.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"

static int capture_lsq(const double *A, const double *y, int n, int m, double *x, double *Q);
static double corrected_prange(const obsd_t *obs, const nav_t *nav, const prcopt_t *opt,
                               double *var);
#define lsq capture_lsq
#include "pntpos.c"
#undef lsq

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53
#error "the hex export requires IEEE-754 binary64 double"
#endif

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

/* --- fixed inputs ---------------------------------------------------------- */

/* Receive epoch, GPST. */
static const double RECEIVE_EPOCH[6] = {2020, 6, 25, 12, 0, 0.0625};
/* Surveyed base position (ECEF, m); the rover starts from it. */
static const double BASE[3] = {3582105.2910, 532589.7313, 5232754.8054};

/* L1 C/A and L2 P(Y) code (m) at the base and at a rover 2.1 km away. The code
 * carries a base clock of 1.2e-4 s and a rover clock of -4.7e-5 s, the broadcast
 * group delays, ionosphere and troposphere delays, and errors that differ by
 * satellite and receiver. G13 is below the rover's mask, G15 has no rover
 * observation, and G26 and G30 have no base observation. */
static const struct { int prn; double code[2]; } BASE_OBS[] = {
    { 7, {24529150.788, 24529152.149}}, { 8, {23486805.037, 23486808.785}},
    {10, {23451929.143, 23451932.735}}, {13, {24950420.292, 24950421.827}},
    {15, {24587979.687, 24587981.393}}, {16, {20671971.773, 20671971.217}},
    {18, {21414854.910, 21414855.163}}, {20, {21492041.351, 21492042.086}},
    {21, {20824470.904, 20824470.153}}, {27, {21061981.755, 21061984.194}},
};
static const struct { int prn; double code[2]; } ROVER_OBS[] = {
    { 7, {24478447.660, 24478448.642}}, { 8, {23435252.084, 23435256.258}},
    {10, {23401066.869, 23401070.606}}, {13, {24901120.856, 24901122.709}},
    {16, {20619846.851, 20619846.182}}, {18, {21364210.455, 21364211.203}},
    {20, {21441079.005, 21441079.214}}, {21, {20772722.509, 20772721.884}},
    {26, {21982421.893, 21982425.692}}, {27, {21009944.347, 21009946.184}},
    {30, {25871964.889, 25871969.736}},
};
#define NB ((int)(sizeof(BASE_OBS) / sizeof(BASE_OBS[0])))
#define NR ((int)(sizeof(ROVER_OBS) / sizeof(ROVER_OBS[0])))

/* --- hooks ----------------------------------------------------------------- */

static int ionosphere_free_input;
static int correcting;
static double corrections_m[MAXSAT];

/* The code `rescode` reads: `prange`'s, or the supplied ionosphere-free code
 * with `prange`'s ionosphere-free variance, less the base correction when the
 * rover is being solved. */
static double corrected_prange(const obsd_t *obs, const nav_t *nav, const prcopt_t *opt,
                               double *var)
{
    double code;
    if (ionosphere_free_input) {
        *var = 0.0;
        code = obs->P[0];
    } else {
        code = prange(obs, nav, opt, var);
    }
    if (code == 0.0 || !correcting) return code;
    return code - corrections_m[obs->sat - 1];
}

#define MAX_CAPTURE (MAXITR + 1)
static int captures;
static double tracked[NX];
static double captured_state[MAX_CAPTURE][NX];
static double captured_step[MAX_CAPTURE][NX];
static double captured_q[MAX_CAPTURE][NX * NX];
static double captured_design[MAX_CAPTURE][NX * (MAXOBS + NX)];
static double captured_whitened[MAX_CAPTURE][MAXOBS + NX];
static int captured_rows[MAX_CAPTURE];

static int capture_lsq(const double *A, const double *y, int n, int m, double *x, double *Q)
{
    int status = lsq(A, y, n, m, x, Q);
    if (n != NX || captures >= MAX_CAPTURE || m > MAXOBS + NX) abort();
    memcpy(captured_state[captures], tracked, sizeof(tracked));
    memcpy(captured_step[captures], x, sizeof(double) * NX);
    memcpy(captured_q[captures], Q, sizeof(double) * NX * NX);
    memcpy(captured_design[captures], A, sizeof(double) * NX * m);
    memcpy(captured_whitened[captures], y, sizeof(double) * m);
    captured_rows[captures] = m;
    if (status == 0) {
        for (int i = 0; i < NX; i++) tracked[i] += x[i];
    }
    captures++;
    return status;
}

/* --- output ---------------------------------------------------------------- */

static void bit(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void vec(const double *values, int n)
{
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (i) putchar(',');
        bit(values[i]);
    }
    putchar(']');
}

static void sat_id(int sat)
{
    char id[8];
    satno2id(sat, id);
    printf("\"%s\"", id);
}

static void epoch(gtime_t time)
{
    const double j2000[] = {2000, 1, 1, 12, 0, 0};
    printf("[%lld,", (long long)(time.time - epoch2time(j2000).time));
    bit(time.sec);
    putchar(']');
}

/* --- evaluation ------------------------------------------------------------ */

typedef struct {
    int nv, ns;
    double v[MAXOBS + NX], H[NX * (MAXOBS + NX)], var[MAXOBS + NX];
    double azel[2 * MAXOBS], resp[MAXOBS];
    int vsat[MAXOBS];
} residuals_t;

static void evaluate(int iter, const obsd_t *obs, int n, const double *rs, const double *dts,
                     const double *vare, const int *svh, const nav_t *nav,
                     const double *x, const prcopt_t *opt, residuals_t *out)
{
    memset(out, 0, sizeof(*out));
    out->nv = rescode(iter, obs, n, rs, dts, vare, svh, nav, x, opt, NULL, out->v, out->H,
                      out->var, out->azel, out->vsat, out->resp, &out->ns);
}

/* Satellite rows in observation order: id, residual, variance, azimuth,
 * elevation and design row. */
static void print_rows(const obsd_t *obs, int n, const residuals_t *r)
{
    int row = 0;
    printf("\"used\":[");
    for (int i = 0, first = 1; i < n; i++) {
        if (!r->vsat[i]) continue;
        if (!first) putchar(',');
        sat_id(obs[i].sat);
        first = 0;
    }
    printf("],\"rows\":[");
    for (int i = 0; i < n; i++) {
        if (!r->vsat[i]) continue;
        if (row) putchar(',');
        printf("{\"sat\":");
        sat_id(obs[i].sat);
        printf(",\"residual\":"); bit(r->v[row]);
        printf(",\"variance\":"); bit(r->var[row]);
        printf(",\"azimuth\":"); bit(r->azel[2 * i]);
        printf(",\"elevation\":"); bit(r->azel[2 * i + 1]);
        printf(",\"design\":"); vec(r->H + row * NX, NX);
        putchar('}');
        row++;
    }
    putchar(']');
    if (row != r->ns) abort();
    /* The remaining rows hold the decoupled clock parameters. */
    for (int k = row; k < r->nv; k++) {
        if (r->v[k] != 0.0 || r->var[k] != 0.01) abort();
    }
}

static void print_states(const obsd_t *obs, int n, const double *rs, const double *dts,
                         const double *var, const int *svh)
{
    putchar('[');
    for (int i = 0; i < n; i++) {
        if (norm(rs + 6 * i, 3) == 0.0) abort();
        if (i) putchar(',');
        printf("{\"sat\":");
        sat_id(obs[i].sat);
        printf(",\"state\":"); vec(rs + 6 * i, 6);
        printf(",\"clock\":"); vec(dts + 2 * i, 2);
        printf(",\"variance\":"); bit(var[i]);
        printf(",\"health\":%d}", svh[i]);
    }
    putchar(']');
}

static void observation(obsd_t *obs, gtime_t time, int prn, const double code[2])
{
    memset(obs, 0, sizeof(*obs));
    obs->time = time;
    obs->sat = satno(SYS_GPS, prn);
    obs->code[0] = CODE_L1C;
    obs->code[1] = CODE_L2W;
    obs->P[0] = code[0];
    obs->P[1] = code[1];
}

/* The code the case hands RTKLIB and the crate: L1 C/A, or `prange`'s
 * ionosphere-free code. */
static double input_code(const obsd_t *obs, const nav_t *nav, int ionosphere_free)
{
    prcopt_t opt = prcopt_default;
    double variance;
    opt.nf = 2;
    opt.ionoopt = IONOOPT_IFLC;
    return ionosphere_free ? prange(obs, nav, &opt, &variance) : obs->P[0];
}

static void run_case(const char *label, int ionosphere_free, const nav_t *nav)
{
    gtime_t time = epoch2time(RECEIVE_EPOCH);
    obsd_t base[NB], rover[NR], solved[NR], corrected[NR];
    double rs_b[6 * NB], dts_b[2 * NB], var_b[NB];
    double rs[6 * NR], dts[2 * NR], vare[NR], rs_c[6 * NR], dts_c[2 * NR], var_c[NR];
    int svh_b[NB], svh[NR], svh_c[NR], has_correction[MAXSAT] = {0};
    int n = 0;
    prcopt_t opt = prcopt_default, base_opt;
    residuals_t at_base, replay, at_solution;
    sol_t sol = {{0}};
    double azel[2 * NR], resp[NR];
    int vsat[NR];
    char msg[128] = "";

    opt.mode = PMODE_SINGLE;
    opt.navsys = SYS_GPS;
    opt.nf = 2;
    opt.elmin = 10.0 * PI / 180.0;
    opt.ionoopt = ionosphere_free ? IONOOPT_IFLC : IONOOPT_OFF;
    opt.tropopt = TROPOPT_OFF;
    opt.sateph = EPHOPT_BRDC;
    base_opt = opt;
    base_opt.elmin = -PI / 2.0;

    ionosphere_free_input = 0;
    for (int i = 0; i < NB; i++) {
        observation(base + i, time, BASE_OBS[i].prn, BASE_OBS[i].code);
        base[i].P[0] = input_code(base + i, nav, ionosphere_free);
        if (ionosphere_free) base[i].P[1] = 0.0;
    }
    for (int i = 0; i < NR; i++) {
        observation(rover + i, time, ROVER_OBS[i].prn, ROVER_OBS[i].code);
        rover[i].P[0] = input_code(rover + i, nav, ionosphere_free);
        if (ionosphere_free) rover[i].P[1] = 0.0;
    }
    ionosphere_free_input = ionosphere_free;

    /* Base: placed from its own code; the correction is the residual at the
     * surveyed position with a zero receiver clock. */
    satposs(time, base, NB, nav, EPHOPT_BRDC, rs_b, dts_b, var_b, svh_b);
    {
        double x[NX] = {BASE[0], BASE[1], BASE[2]};
        correcting = 0;
        evaluate(1, base, NB, rs_b, dts_b, var_b, svh_b, nav, x, &base_opt, &at_base);
        for (int i = 0; i < NB; i++) {
            if (!at_base.vsat[i]) abort();
            corrections_m[base[i].sat - 1] = at_base.resp[i];
            has_correction[base[i].sat - 1] = 1;
        }
    }

    /* Rover: the satellites with a correction, in observation order. */
    for (int i = 0; i < NR; i++) {
        if (has_correction[rover[i].sat - 1]) solved[n++] = rover[i];
    }
    satposs(time, solved, n, nav, EPHOPT_BRDC, rs, dts, vare, svh);
    /* The corrected code the crate's interface forms, observed code less correction. */
    for (int i = 0; i < n; i++) {
        corrected[i] = solved[i];
        corrected[i].P[0] = solved[i].P[0] - corrections_m[solved[i].sat - 1];
    }
    satposs(time, corrected, n, nav, EPHOPT_BRDC, rs_c, dts_c, var_c, svh_c);

    correcting = 1;
    captures = 0;
    memset(tracked, 0, sizeof(tracked));
    for (int i = 0; i < 3; i++) tracked[i] = sol.rr[i] = BASE[i];
    int stat = estpos(solved, n, rs, dts, vare, svh, nav, &opt, NULL, &sol, azel, vsat, resp,
                      msg);
    if (!stat || captures < 1) {
        fprintf(stderr, "%s: estpos failed: %s\n", label, msg);
        exit(1);
    }
    for (int i = 0; i < 3; i++) {
        if (sol.rr[i] != tracked[i]) abort();
    }
    if (sol.dtr[0] != tracked[3] / CLIGHT) abort();

    printf("{\"label\":\"%s\",\"ionosphere_free\":%s", label, ionosphere_free ? "true" : "false");
    printf(",\"receive\":"); epoch(time);
    printf(",\"options\":{\"elevation_mask\":"); bit(opt.elmin);
    printf(",\"ionoopt\":%d,\"tropopt\":%d,\"sateph\":%d,\"nf\":%d,\"navsys\":%d",
           opt.ionoopt, opt.tropopt, opt.sateph, opt.nf, opt.navsys);
    printf(",\"eratio\":"); bit(opt.eratio[0]);
    printf(",\"err\":"); vec(opt.err, 8);
    printf(",\"base_elevation_mask\":"); bit(base_opt.elmin);
    printf("},\"base_position\":"); vec(BASE, 3);
    printf(",\"rover_initial\":"); vec(BASE, 3);
    printf(",\"base_observations\":[");
    for (int i = 0; i < NB; i++) {
        if (i) putchar(',');
        printf("{\"sat\":"); sat_id(base[i].sat);
        printf(",\"l1_l2\":"); vec(BASE_OBS[i].code, 2);
        printf(",\"code\":"); bit(base[i].P[0]);
        putchar('}');
    }
    printf("],\"rover_observations\":[");
    for (int i = 0; i < NR; i++) {
        if (i) putchar(',');
        printf("{\"sat\":"); sat_id(rover[i].sat);
        printf(",\"l1_l2\":"); vec(ROVER_OBS[i].code, 2);
        printf(",\"code\":"); bit(rover[i].P[0]);
        putchar('}');
    }
    printf("],\"base_states\":");
    print_states(base, NB, rs_b, dts_b, var_b, svh_b);
    printf(",\"corrections\":[");
    for (int i = 0; i < NB; i++) {
        if (i) putchar(',');
        printf("{\"sat\":"); sat_id(base[i].sat);
        printf(",\"correction\":"); bit(at_base.resp[i]);
        printf(",\"elevation\":"); bit(at_base.azel[2 * i + 1]);
        putchar('}');
    }
    printf("],\"dropped\":[");
    for (int i = 0, first = 1; i < NR; i++) {
        if (has_correction[rover[i].sat - 1]) continue;
        if (!first) putchar(',');
        sat_id(rover[i].sat);
        first = 0;
    }
    printf("],\"corrected_code\":[");
    for (int i = 0; i < n; i++) {
        double variance;
        if (i) putchar(',');
        printf("{\"sat\":"); sat_id(solved[i].sat);
        printf(",\"observation\":"); bit(corrected[i].P[0]);
        printf(",\"rescode\":"); bit(corrected_prange(solved + i, nav, &opt, &variance));
        putchar('}');
    }
    printf("],\"rover_states\":");
    print_states(solved, n, rs, dts, vare, svh);
    printf(",\"corrected_code_states\":");
    print_states(corrected, n, rs_c, dts_c, var_c, svh_c);
    printf(",\"iterations\":[");
    for (int k = 0; k < captures; k++) {
        evaluate(k, solved, n, rs, dts, vare, svh, nav, captured_state[k], &opt, &replay);
        if (replay.nv != captured_rows[k]) abort();
        for (int j = 0; j < replay.nv; j++) {
            double sig = sqrt(replay.var[j]);
            if (replay.v[j] / sig != captured_whitened[k][j]) abort();
            for (int c = 0; c < NX; c++) {
                if (replay.H[c + j * NX] / sig != captured_design[k][c + j * NX]) abort();
            }
        }
        if (k) putchar(',');
        printf("{\"state\":"); vec(captured_state[k], NX);
        putchar(',');
        print_rows(solved, n, &replay);
        printf(",\"step\":"); vec(captured_step[k], NX);
        printf(",\"step_norm\":"); bit(norm(captured_step[k], NX));
        printf(",\"inverse_normal_column_major\":"); vec(captured_q[k], NX * NX);
        putchar('}');
    }
    evaluate(captures, solved, n, rs, dts, vare, svh, nav, tracked, &opt, &at_solution);
    printf("],\"solution\":{\"state\":"); vec(tracked, NX);
    printf(",\"clock_s\":"); vec(sol.dtr, 6);
    printf(",\"status\":%d,\"message\":\"%s\",", stat, msg);
    print_rows(solved, n, &at_solution);
    printf(",\"inverse_normal_column_major\":"); vec(captured_q[captures - 1], NX * NX);
    printf(",\"stored_qr\":[");
    for (int i = 0; i < 6; i++) {
        if (i) putchar(',');
        bit((double)sol.qr[i]);
    }
    printf("]}}");
}

int main(int argc, char **argv)
{
    nav_t nav = {0};
    if (argc != 2) return 2;
    if (!readrnx(argv[1], 1, "", NULL, &nav, NULL)) return 1;
    uniqnav(&nav);
    printf("{\"cases\":[");
    run_case("single_frequency", 0, &nav);
    printf(",\n");
    run_case("ionosphere_free", 1, &nav);
    printf("]}\n");
    freenav(&nav, 0xff);
    return 0;
}
