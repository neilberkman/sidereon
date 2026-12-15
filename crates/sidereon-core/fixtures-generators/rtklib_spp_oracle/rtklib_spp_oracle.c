/*
 * RTKLIB single-point positioning oracle: runs RTKLIB `pntpos` on every epoch of a
 * RINEX observation file from several initial positions and prints, for each epoch
 * and initial position, the solution status, the position, its covariance, the
 * receiver clock, the satellites `estpos` used and their `satposs` inputs and final
 * residuals, as one
 * JSON object. The
 * covariance is `sol.qr`, the single-precision position block of `estpos`'s
 * `Q = (H^T W H)^-1` with the pseudorange variances of `rescode`, in the order
 * xx, yy, zz, xy, yz, zx, printed with the nine significant digits that restate a
 * float exactly. `generate.sh` builds it against
 * RTKLIB and writes `tests/fixtures/rtk/rtklib_spp_selection_oracle.json` from five
 * runs of it.
 *
 * RTKLIB is used unmodified (https://github.com/rtklibexplorer/RTKLIB, branch demo5,
 * commit 75a2e56275485b21a67bd35bc94bbeb8936e1a74). `pntpos` starts `estpos` from
 * `sol->rr`, the initial position given here, and from a zero receiver clock.
 *
 * usage: rtklib_spp_oracle <label> <obs> <nav> <iono 0|1> <tropo 0|1>
 *        rtklib_spp_oracle fde <label> <obs> <nav> <iono 0|1> <tropo 0|1> <stride>
 *        rtklib_spp_oracle precise <obs> <nav> <sp3> [keep|zero|drop none|<sat>]
 *        rtklib_spp_oracle precise_binary_epoch <obs> <nav> <sp3>
 *        rtklib_spp_oracle precise_accuracy <obs> <nav> <sp3>
 *        rtklib_spp_oracle precise_fde <obs> <nav> <sp3> <keep|zero> <sat> <bias_m>
 *        rtklib_spp_oracle glonass <obs> <nav> <glonass nav>
 *
 * The `fde` form runs RTKLIB's RAIM fault detection and exclusion, `raim_fde`, on
 * faulted copies of every <stride>-th epoch (see `run_fde` below).
 *
 * Options: GPS only, L1 C/A (`-GL1C`), broadcast ephemeris, 10 degree elevation
 * mask, broadcast Klobuchar ionosphere when <iono> is 1 and Saastamoinen troposphere
 * when <tropo> is 1 (otherwise off), no RAIM exclusion. The initial positions are the
 * geocentre (`zero`), the header's APPROX POSITION XYZ (`approx`), and that position
 * turned 12 degrees east (`east`) and 12 degrees west (`west`) about the Earth's axis,
 * some 800 km away, where satellites near the mask sit on the other side of it.
 */

#include <math.h>
#include <float.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"
#include "../rtklib_bits.h"
static int capture_lsq(const double *weighted_design, const double *residuals,
                       int parameter_count, int measurement_count, double *step,
                       double *covariance);
#define lsq capture_lsq
#include "pntpos.c"
#undef lsq
#ifdef ORACLE_COMPILER_FLAGS
#include "ephemeris.c"
#endif

static int captured_lsq_valid;
static int legacy_fde_format = 1;
static int captured_lsq_columns;
static int captured_iterations;
static double captured_lsq_design[(MAXOBS + NX) * NX];
static double captured_lsq_residuals[MAXOBS + NX];
static double captured_lsq_covariance[NX * NX];
static int captured_lsq_state_valid;
static double tracked_receiver_state[NX];
static double captured_lsq_receiver_state[NX];
static double captured_lsq_step[NX];

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MIN_EXP != -1021 || DBL_MAX_EXP != 1024
#error "the exact transmit-time export requires IEEE-754 binary64 double"
#endif

#define TURN_DEG 12.0

static int capture_lsq(const double *weighted_design, const double *residuals,
                       int parameter_count, int measurement_count, double *step,
                       double *covariance)
{
    int row, column;
    int status = lsq(weighted_design, residuals, parameter_count, measurement_count,
                     step, covariance);
    if (parameter_count != NX || status != 0) return status;
    memcpy(captured_lsq_receiver_state, tracked_receiver_state,
           sizeof(captured_lsq_receiver_state));
    memcpy(captured_lsq_step, step, sizeof(captured_lsq_step));
    for (row = 0; row < parameter_count; row++) tracked_receiver_state[row] += step[row];
    captured_lsq_state_valid = 1;
    if (measurement_count < parameter_count || measurement_count > MAXOBS + NX) return status;
    for (column = 0; column < measurement_count; column++) {
        captured_lsq_residuals[column] = residuals[column];
        for (row = 0; row < parameter_count; row++) {
            captured_lsq_design[row + column * parameter_count] =
                weighted_design[row + column * parameter_count];
        }
    }
    memcpy(captured_lsq_covariance, covariance, sizeof(captured_lsq_covariance));
    captured_lsq_columns = measurement_count;
    captured_iterations++;
    captured_lsq_valid = 1;
    return status;
}

/* Progress callbacks the RTKLIB library expects its application to define. */
extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static void turned(const double *r, double deg, double *out)
{
    double a = deg * D2R;
    out[0] = cos(a) * r[0] - sin(a) * r[1];
    out[1] = sin(a) * r[0] + cos(a) * r[1];
    out[2] = r[2];
}

static void print_position(const double *r)
{
    printf("[%.17g, %.17g, %.17g]", r[0], r[1], r[2]);
}

static void print_captured_lsq(void)
{
    int row, column;
    double chi_square = 0.0;
    double receiver_geodetic[3];
    printf(", \"lsq_weighted_design_columns\": [");
    for (column = 0; column < captured_lsq_columns; column++) {
        printf("%s[", column ? ", " : "");
        for (row = 0; row < NX; row++) {
            printf("%s%.17g", row ? ", " : "",
                   captured_lsq_design[row + column * NX]);
        }
        printf("]");
    }
    for (column = captured_lsq_columns - 1; column >= 0; column--) {
        chi_square += captured_lsq_residuals[column] * captured_lsq_residuals[column];
    }
    printf("]");
    if (!legacy_fde_format) {
        printf(", \"iterations\": %d, \"chi_square_bits\": ", captured_iterations);
        print_bits(chi_square);
        printf(", \"pre_update_chi_square\": %.17g, \"chi_square_dof\": %d, "
               "\"chi_square_threshold\": ", chi_square, captured_lsq_columns - NX);
        if (captured_lsq_columns > NX && captured_lsq_columns - NX <= 100) {
            printf("%.17g", chisqr[captured_lsq_columns - NX - 1]);
        } else {
            printf("null");
        }
    }
    printf(", \"lsq_covariance\": [");
    for (row = 0; row < NX; row++) {
        printf("%s[", row ? ", " : "");
        for (column = 0; column < NX; column++) {
            printf("%s%.17g", column ? ", " : "",
                   captured_lsq_covariance[row + column * NX]);
        }
        printf("]");
    }
    printf("], \"lsq_receiver_state\": [");
    for (row = 0; row < NX; row++) {
        printf("%s%.17g", row ? ", " : "", captured_lsq_receiver_state[row]);
    }
    printf("], \"lsq_step\": [");
    for (row = 0; row < NX; row++) {
        printf("%s%.17g", row ? ", " : "", captured_lsq_step[row]);
    }
    ecef2pos(captured_lsq_receiver_state, receiver_geodetic);
    printf("], \"lsq_geodetic_rad_m\": [%.17g, %.17g, %.17g]",
           receiver_geodetic[0], receiver_geodetic[1], receiver_geodetic[2]);
}

static eph_t *gps_eph_at(gtime_t teph, int sat, const nav_t *nav)
{
    double age, maximum_age = MAXDTOE + 1.0, minimum_age = maximum_age + 1.0;
    int record_index, selected = -1;
    for (record_index = 0; record_index < nav->n; record_index++) {
        if (nav->eph[record_index].sat != sat) continue;
        if ((age = fabs(timediff(nav->eph[record_index].toe, teph))) > maximum_age) continue;
        if (age <= minimum_age) {
            selected = record_index;
            minimum_age = age;
        }
    }
    return selected < 0 ? NULL : nav->eph + selected;
}

static void print_used_states(const obsd_t *obs, int observation_count, gtime_t teph,
                              const nav_t *nav, const prcopt_t *opt, const sol_t *sol,
                              const ssat_t *ssat)
{
    double rs[MAXOBS * 6] = {0}, dts[MAXOBS * 2] = {0}, sat_var[MAXOBS] = {0};
    double receiver_state[NX] = {0}, residual[MAXOBS + NX] = {0};
    double design[NX * (MAXOBS + NX)] = {0}, fit_var[MAXOBS + NX] = {0};
    double azel[MAXOBS * 2] = {0}, resp[MAXOBS] = {0};
    int svh[MAXOBS] = {0}, vsat[MAXOBS] = {0};
    int reference_used_by_satellite[MAXSAT] = {0};
    int satellite_index, observation_index, first = 1, reference_count = 0;
    int reference_satellite_count = 0;
    receiver_state[0] = sol->rr[0];
    receiver_state[1] = sol->rr[1];
    receiver_state[2] = sol->rr[2];
    receiver_state[3] = sol->dtr[0] * CLIGHT;
    receiver_state[4] = sol->dtr[1] * CLIGHT;
    receiver_state[5] = sol->dtr[2] * CLIGHT;
    receiver_state[6] = sol->dtr[3] * CLIGHT;
    receiver_state[7] = sol->dtr[4] * CLIGHT;
    satposs(teph, obs, observation_count, nav, opt->sateph, rs, dts, sat_var, svh);
    reference_count = rescode(1, obs, observation_count, rs, dts, sat_var, svh, nav,
                              receiver_state, opt, ssat, residual, design, fit_var,
                              azel, vsat, resp, &reference_satellite_count);
    if (reference_count < NX || reference_satellite_count <= 0) {
        fprintf(stderr, "cannot evaluate RTKLIB residuals at returned solution\n");
        exit(1);
    }
    for (observation_index = 0; observation_index < observation_count; observation_index++) {
        if (vsat[observation_index]) {
            reference_used_by_satellite[obs[observation_index].sat - 1] = 1;
        }
    }
    for (satellite_index = 0; satellite_index < MAXSAT; satellite_index++) {
        if (ssat[satellite_index].vs != reference_used_by_satellite[satellite_index]) {
            fprintf(stderr, "RTKLIB selected set changed at returned solution for %d\n",
                    satellite_index + 1);
            exit(1);
        }
    }
    printf(", \"satellite_states\": [");
    for (satellite_index = 0; satellite_index < MAXSAT; satellite_index++) {
        char id[8];
        int sat = satellite_index + 1;
        gtime_t tx;
        double ep[6], clock, placement_pseudorange = 0.0;
        int64_t tx_j2000_whole_s;
        uint64_t tx_fraction_bits;
        double reference_design[NX];
        int fit_row;
        int frequency_index;
        eph_t *eph;
        if (!reference_used_by_satellite[satellite_index]) {
            continue;
        }
        for (observation_index = 0;
             observation_index < observation_count && obs[observation_index].sat != sat;
             observation_index++) {
        }
        if (observation_index == observation_count) {
            fprintf(stderr, "missing used satellite input for %d\n", sat);
            exit(1);
        }
        eph = satsys(sat, NULL) == SYS_GPS ? gps_eph_at(teph, sat, nav) : NULL;
        for (frequency_index = 0; frequency_index < NFREQ; frequency_index++) {
            if (obs[observation_index].P[frequency_index] != 0.0) {
                placement_pseudorange = obs[observation_index].P[frequency_index];
                break;
            }
        }
        if (placement_pseudorange == 0.0) {
            fprintf(stderr, "missing used satellite pseudorange for %d\n", sat);
            exit(1);
        }
        satno2id(sat, id);
        if (!vsat[observation_index]) {
            fprintf(stderr, "reference state absent for used satellite %d\n", sat);
            exit(1);
        }
        fit_row = 0;
        for (observation_index = 0; observation_index < observation_count;
             observation_index++) {
            if (vsat[observation_index] && obs[observation_index].sat == sat) break;
            if (vsat[observation_index]) fit_row++;
        }
        if (observation_index == observation_count || fit_row >= reference_count) {
            fprintf(stderr, "missing reference design row for %d\n", sat);
            exit(1);
        }
        for (frequency_index = 0; frequency_index < NX; frequency_index++) {
            reference_design[frequency_index] = design[frequency_index + fit_row * NX];
        }
        printf("%s{\"sat\": \"%s\", ", first ? "" : ", ", id);
        if (eph) {
            tx = timeadd(obs[observation_index].time, -placement_pseudorange / CLIGHT);
            clock = eph2clk(tx, eph);
            tx = timeadd(tx, -clock);
            tx_j2000_whole_s = (int64_t)tx.time - INT64_C(946728000);
            memcpy(&tx_fraction_bits, &tx.sec, sizeof(tx_fraction_bits));
            time2epoch(tx, ep);
            printf("\"transmit_epoch\": [%d, %d, %d, %d, %d, %.17g], ",
                   (int)ep[0], (int)ep[1], (int)ep[2], (int)ep[3], (int)ep[4], ep[5]);
            printf("\"transmit_j2000_whole_s\": %" PRId64 ", \"transmit_fraction_bits\": \"%016" PRIx64 "\", ",
                   tx_j2000_whole_s, tx_fraction_bits);
        }
        first = 0;
        printf("\"position_m\": ");
        print_position(rs + observation_index * 6);
        printf(", \"velocity_m_s\": ");
        print_position(rs + observation_index * 6 + 3);
        printf(", \"clock_s\": %.17g, \"variance_m2\": %.17g, ",
               dts[observation_index * 2], sat_var[observation_index]);
        if (!legacy_fde_format) {
            printf("\"az_rad\": %.17g, \"el_rad\": %.17g, ", azel[2 * observation_index],
                   azel[2 * observation_index + 1]);
        }
        printf("\"residual_m\": %.17g, \"design_row\": [", resp[observation_index]);
        for (frequency_index = 0; frequency_index < (legacy_fde_format ? 4 : NX);
             frequency_index++) {
            printf("%s%.17g", frequency_index ? ", " : "", reference_design[frequency_index]);
        }
        printf("], ");
        printf("\"reference_variance_m2\": %.17g}", fit_var[fit_row]);
    }
    printf("]");
}

/* ---------------------------------------------------------------------------
 * RAIM FDE oracle.
 *
 * For every <stride>-th epoch, the unmodified `pntpos` first solves the epoch from
 * the header's approximate position. Then, for each satellite it used, faulted
 * copies of the epoch are handed to RTKLIB's own `raim_fde` with the satellite
 * states `pntpos` computes (`satposs`): one per bias in `fde_biases_m` added to
 * that satellite's L1 pseudorange, and one per bias in `fde_pair_biases_m` added
 * to it and to the next used satellite (two simultaneous faults). demo5's
 * `pntpos` reaches `raim_fde` only when `estpos` fails, because `valsol`'s
 * chi-square rejection is commented out, so `raim_fde` is called directly: its
 * exclusion is the reference, not whether demo5 would have run it. Each case
 * also records whether `estpos` fails on the whole faulted epoch from the
 * approximate position, as `pntpos` runs it; when it does, `pntpos` itself (RAIM
 * FDE on) must return `raim_fde`'s solution bit for bit.
 *
 * `raim_fde` keeps no record of which satellite it removed or of the final
 * least-squares state. A replay of its loop, running the unmodified `estpos` in
 * the same order with the same shared solution state, recovers both; the replay's
 * result must equal `raim_fde`'s bit for bit (position, clock, used satellites) or
 * the run fails. Each case records the faults, the excluded satellite, every
 * candidate's status, used-satellite count, residual RMS and final state and
 * step, and the chosen solution in the same form as a selection case. No message is recorded: `raim_fde` copies its candidate
 * buffer, which a successful `estpos` leaves unwritten, into `msg`.
 * ------------------------------------------------------------------------- */

/* +299792.458 m is a 1 ms receiver-clock-sized blunder. */
#define FDE_BIAS_COUNT 5
static const double fde_biases_m[FDE_BIAS_COUNT] = {5000.0, 300.0, 100.0, 30.0, 299792.458};
#define FDE_PAIR_BIAS_COUNT 4
static const double fde_pair_biases_m[FDE_PAIR_BIAS_COUNT] = {5000.0, 300.0, 100.0, 30.0};
#define LEGACY_FDE_BIAS_COUNT 4
static const double legacy_fde_biases_m[LEGACY_FDE_BIAS_COUNT] = {5000.0, 300.0, 30.0,
                                                                  299792.458};
#define LEGACY_FDE_PAIR_BIAS_COUNT 3
static const double legacy_fde_pair_biases_m[LEGACY_FDE_PAIR_BIAS_COUNT] = {5000.0, 300.0,
                                                                            30.0};

typedef struct {
    int valid;
    int state_valid;
    int columns;
    int iterations;
    double design[(MAXOBS + NX) * NX];
    double residuals[MAXOBS + NX];
    double covariance[NX * NX];
    double receiver_state[NX];
    double step[NX];
    double tracked[NX];
} lsq_capture_t;

static lsq_capture_t fde_best_capture;

static void save_capture(lsq_capture_t *capture)
{
    capture->valid = captured_lsq_valid;
    capture->state_valid = captured_lsq_state_valid;
    capture->columns = captured_lsq_columns;
    capture->iterations = captured_iterations;
    memcpy(capture->design, captured_lsq_design, sizeof(capture->design));
    memcpy(capture->residuals, captured_lsq_residuals, sizeof(capture->residuals));
    memcpy(capture->covariance, captured_lsq_covariance, sizeof(capture->covariance));
    memcpy(capture->receiver_state, captured_lsq_receiver_state,
           sizeof(capture->receiver_state));
    memcpy(capture->step, captured_lsq_step, sizeof(capture->step));
    memcpy(capture->tracked, tracked_receiver_state, sizeof(capture->tracked));
}

static void restore_capture(const lsq_capture_t *capture)
{
    captured_lsq_valid = capture->valid;
    captured_lsq_state_valid = capture->state_valid;
    captured_lsq_columns = capture->columns;
    captured_iterations = capture->iterations;
    memcpy(captured_lsq_design, capture->design, sizeof(capture->design));
    memcpy(captured_lsq_residuals, capture->residuals, sizeof(capture->residuals));
    memcpy(captured_lsq_covariance, capture->covariance, sizeof(capture->covariance));
    memcpy(captured_lsq_receiver_state, capture->receiver_state,
           sizeof(capture->receiver_state));
    memcpy(captured_lsq_step, capture->step, sizeof(capture->step));
    memcpy(tracked_receiver_state, capture->tracked, sizeof(capture->tracked));
}

static void snr_like_pntpos(const obsd_t *obs, int n, ssat_t *ssat)
{
    int i;
    memset(ssat, 0, sizeof(ssat_t) * MAXSAT);
    for (i = 0; i < n; i++) ssat[obs[i].sat - 1].snr_rover[0] = obs[i].SNR[0];
}

/* Check the replayed final least-squares state against the returned solution, as
 * the selection oracle does after `pntpos`. */
static int verify_capture(const sol_t *sol)
{
    int k;
    double tracked_clock_s = tracked_receiver_state[3] / CLIGHT;
    if (!captured_lsq_valid || !captured_lsq_state_valid) return 0;
    for (k = 0; k < 3; k++) {
        if (memcmp(&tracked_receiver_state[k], &sol->rr[k], sizeof(double)) != 0) return 0;
    }
    if (memcmp(&tracked_clock_s, &sol->dtr[0], sizeof(double)) != 0) return 0;
    for (k = 0; k < NX; k++) {
        double replayed = captured_lsq_receiver_state[k] + captured_lsq_step[k];
        if (memcmp(&replayed, &tracked_receiver_state[k], sizeof(double)) != 0) return 0;
    }
    return (float)captured_lsq_covariance[0] == sol->qr[0] &&
           (float)captured_lsq_covariance[1 + NX] == sol->qr[1] &&
           (float)captured_lsq_covariance[2 + 2 * NX] == sol->qr[2] &&
           (float)captured_lsq_covariance[1] == sol->qr[3] &&
           (float)captured_lsq_covariance[2 + NX] == sol->qr[4] &&
           (float)captured_lsq_covariance[2] == sol->qr[5];
}

static void fde_case(const obsd_t *obs, int n, const int *faulted, int fault_count,
                     double bias_m, const double *guess, const nav_t *nav,
                     const prcopt_t *opt, int first)
{
    static obsd_t obs_e[MAXOBS];
    static double rs[MAXOBS * 6], dts[MAXOBS * 2], var[MAXOBS];
    static double rs_e[MAXOBS * 6], dts_e[MAXOBS * 2], vare_e[MAXOBS];
    static double azel_e[MAXOBS * 2], resp_e[MAXOBS];
    static double azel_r[MAXOBS * 2], resp_r[MAXOBS];
    static int svh[MAXOBS], svh_e[MAXOBS], vsat_e[MAXOBS], vsat_r[MAXOBS];
    static int best_vsat[MAXOBS];
    static double candidate_rms[MAXOBS], candidate_rr[MAXOBS * 3], candidate_clock[MAXOBS];
    static double candidate_step[MAXOBS * 4], candidate_chi_square[MAXOBS];
    static int candidate_status[MAXOBS], candidate_nvsat[MAXOBS];
    static ssat_t ssat[MAXSAT], ssat_out[MAXSAT];
    sol_t sol_e = {{0}}, best_sol = {{0}}, sol_r = {{0}}, sol_full = {{0}}, sol_p = {{0}};
    static double azel_full[MAXOBS * 2], resp_full[MAXOBS];
    double full_step[NX]={0};
    static int vsat_full[MAXOBS];
    static ssat_t ssat_p[MAXSAT];
    char msg_full[128] = "", msg_p[128] = "";
    int full_stat, pntpos_stat = -1;
    double rms = 100.0, rms_e, ep[6], receiver_geodetic[3];
    char msg_e[128] = "", msg_r[128] = "", id[8];
    int i, j, k, nvsat, best = -1, stat, used = 0;

    snr_like_pntpos(obs, n, ssat);
    satposs(obs[0].time, obs, n, nav, opt->sateph, rs, dts, var, svh);

    /* `estpos` on the whole faulted epoch from the approximate position, as
     * `pntpos` runs it before deciding whether to call `raim_fde`. */
    for (k = 0; k < 3; k++) sol_full.rr[k] = guess[k];
    memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
    memcpy(tracked_receiver_state, guess, 3 * sizeof(double));
    captured_iterations = 0;
    full_stat = estpos(obs, n, rs, dts, var, svh, nav, opt, ssat, &sol_full, azel_full,
                       vsat_full, resp_full, msg_full);
    if (full_stat) memcpy(full_step,captured_lsq_step,sizeof(full_step));
    const int full_iterations = captured_iterations;
    double full_chi_square = 0.0, full_variances[MAXOBS + NX];
    int full_count = 0;
    if (full_stat) {
        full_chi_square = dot(captured_lsq_residuals, captured_lsq_residuals, captured_lsq_columns);
        if (!legacy_fde_format) {
            double raw[MAXOBS + NX], design[(MAXOBS + NX) * NX];
            rescode(full_iterations - 1, obs, n, rs, dts, var, svh, nav,
                    captured_lsq_receiver_state, opt, ssat, raw, design, full_variances,
                    azel_full, vsat_full, resp_full, &full_count);
        }
    }

    /* `estpos` from the approximate position over the observations whose
     * pseudorange is finite and positive. */
    int valid_stat = 0;
    sol_t sol_valid = {{0}};
    if (!legacy_fde_format) {
        static obsd_t obs_v[MAXOBS];
        static double rs_v[MAXOBS * 6], dts_v[MAXOBS * 2], var_v[MAXOBS];
        static double azel_v[MAXOBS * 2], resp_v[MAXOBS];
        static int svh_v[MAXOBS], vsat_v[MAXOBS];
        char msg_v[128] = "";
        int n_v = 0;
        for (j = 0; j < n; j++) {
            if (!isfinite(obs[j].P[0]) || obs[j].P[0] <= 0.0) continue;
            obs_v[n_v] = obs[j];
            matcpy(rs_v + 6 * n_v, rs + 6 * j, 6, 1);
            matcpy(dts_v + 2 * n_v, dts + 2 * j, 2, 1);
            var_v[n_v] = var[j];
            svh_v[n_v++] = svh[j];
        }
        for (k = 0; k < 3; k++) sol_valid.rr[k] = guess[k];
        memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
        memcpy(tracked_receiver_state, guess, 3 * sizeof(double));
        valid_stat = estpos(obs_v, n_v, rs_v, dts_v, var_v, svh_v, nav, opt, ssat, &sol_valid,
                            azel_v, vsat_v, resp_v, msg_v);
    }

    /* The loop of `raim_fde`, replayed. */
    for (i = 0; i < n; i++) {
        for (j = k = 0; j < n; j++) {
            if (j == i) continue;
            obs_e[k] = obs[j];
            matcpy(rs_e + 6 * k, rs + 6 * j, 6, 1);
            matcpy(dts_e + 2 * k, dts + 2 * j, 2, 1);
            vare_e[k] = var[j];
            svh_e[k++] = svh[j];
        }
        memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
        for (k = 0; k < 3; k++) tracked_receiver_state[k] = sol_e.rr[k];
        captured_lsq_valid = 0;
        captured_lsq_state_valid = 0;
        captured_iterations = 0;
        candidate_rms[i] = 0.0;
        candidate_nvsat[i] = 0;
        if (!estpos(obs_e, n - 1, rs_e, dts_e, vare_e, svh_e, nav, opt, ssat, &sol_e, azel_e,
                    vsat_e, resp_e, msg_e)) {
            candidate_status[i] = 0;
            continue;
        }
        for (j = nvsat = 0, rms_e = 0.0; j < n - 1; j++) {
            if (!vsat_e[j]) continue;
            rms_e += SQR(resp_e[j]);
            nvsat++;
        }
        candidate_nvsat[i] = nvsat;
        /* `valsol`'s `dot(v, v, nv)` over the candidate's last whitened residuals. */
        if (!captured_lsq_valid) {
            fprintf(stderr, "missing candidate least-squares residuals\n");
            exit(1);
        }
        candidate_chi_square[i] = 0.0;
        for (k = captured_lsq_columns - 1; k >= 0; k--)
            candidate_chi_square[i] += SQR(captured_lsq_residuals[k]);
        for (k = 0; k < 3; k++) candidate_rr[i * 3 + k] = sol_e.rr[k];
        candidate_clock[i] = sol_e.dtr[0] * CLIGHT;
        for (k = 0; k < 4; k++) candidate_step[i * 4 + k] = captured_lsq_step[k];
        if (!captured_lsq_state_valid) {
            fprintf(stderr, "missing candidate least-squares step\n");
            exit(1);
        }
        if (nvsat < 5) {
            candidate_status[i] = 1;
            continue;
        }
        rms_e = sqrt(rms_e / nvsat);
        candidate_status[i] = 2;
        candidate_rms[i] = rms_e;
        if (rms_e > rms) continue;
        for (j = k = 0; j < n; j++) {
            if (j == i) continue;
            best_vsat[j] = vsat_e[k++];
        }
        best_vsat[i] = 0;
        best = i;
        best_sol = sol_e;
        rms = rms_e;
        save_capture(&fde_best_capture);
    }

    /* RTKLIB's own `raim_fde` on the same inputs. */
    sol_r.time = obs[0].time;
    memset(azel_r, 0, sizeof(azel_r));
    memset(vsat_r, 0, sizeof(vsat_r));
    stat = raim_fde(obs, n, rs, dts, var, svh, nav, opt, ssat, &sol_r, azel_r, vsat_r,
                    resp_r, msg_r);
    if (stat != (best >= 0)) {
        fprintf(stderr, "raim_fde status differs from its replay\n");
        exit(1);
    }
    if (stat) {
        if (memcmp(sol_r.rr, best_sol.rr, 3 * sizeof(double)) != 0 ||
            memcmp(&sol_r.dtr[0], &best_sol.dtr[0], sizeof(double)) != 0) {
            fprintf(stderr, "raim_fde solution differs from its replay\n");
            exit(1);
        }
        for (j = 0; j < n; j++) {
            if (vsat_r[j] != best_vsat[j]) {
                fprintf(stderr, "raim_fde used satellites differ from its replay\n");
                exit(1);
            }
        }
    }
    if (!full_stat) {
        /* demo5's own path: `pntpos` with RAIM FDE on reaches `raim_fde`. */
        prcopt_t opt_p = *opt;
        opt_p.posopt[4] = 1;
        memset(ssat_p, 0, sizeof(ssat_p));
        for (k = 0; k < 3; k++) sol_p.rr[k] = guess[k];
        pntpos_stat = pntpos(obs, n, nav, &opt_p, &sol_p, NULL, ssat_p, msg_p);
        if (pntpos_stat != stat ||
            (stat && (memcmp(sol_p.rr, best_sol.rr, 3 * sizeof(double)) != 0 ||
                      memcmp(&sol_p.dtr[0], &best_sol.dtr[0], sizeof(double)) != 0))) {
            fprintf(stderr, "pntpos RAIM FDE differs from raim_fde\n");
            exit(1);
        }
    }
    if (stat) {
        restore_capture(&fde_best_capture);
        if (!verify_capture(&best_sol)) {
            fprintf(stderr, "replayed raim_fde least-squares capture does not replay\n");
            exit(1);
        }
    }

    time2epoch(obs[0].time, ep);
    printf("%s  {\"epoch\": [%d, %d, %d, %d, %d, %.7f], \"faults\": [",
           first ? "" : ",\n", (int)ep[0], (int)ep[1], (int)ep[2], (int)ep[3], (int)ep[4],
           ep[5]);
    for (k = 0; k < fault_count; k++) {
        satno2id(obs[faulted[k]].sat, id);
        printf("%s{\"sat\": \"%s\", \"bias_m\": %.17g}", k ? ", " : "", id, bias_m);
    }
    printf("], \"mode\": \"%s\", \"full_estpos_stat\": %d, \"pntpos_stat\": %d, \"stat\": %d, ",
           bias_m == -1.0 ? "nan_pseudorange"
           : bias_m == -2.0 ? "clean_tie"
           : bias_m == -3.0 ? "gps_minimum"
           : bias_m == -4.0 ? "gps_minimum_plus_one"
           : bias_m == -5.0 ? "multi_minimum"
           : bias_m == -6.0 ? "multi_minimum_plus_one"
           : bias_m == -7.0 ? "gdop_failure"
           : bias_m == -8.0 ? "infinite_pseudorange"
           : bias_m == -9.0 ? "zero_pseudorange"
           : bias_m == -10.0 ? "negative_pseudorange"
           : bias_m == -11.0 ? "two_zero_pseudoranges"
           : bias_m == -12.0 ? "nan_missing_ephemeris"
           : bias_m == -13.0 ? "infinite_unhealthy"
           : bias_m == -14.0 ? "nan_excessive_variance"
           : bias_m == -15.0 ? "two_non_finite"
           : bias_m == 18000000.0 ? "iteration_row_loss"
           : fault_count == 2 ? "two_fault"
           : bias_m == 30.0 ? "small_bias"
           : bias_m == 299792.458 ? "one_millisecond_blunder"
                                  : "single_fault",
           full_stat, pntpos_stat, stat);
    if (!legacy_fde_format) {
        printf("\"observations\": [");
        for (i = 0; i < n; i++) {
            int prn;
            if (satsys(obs[i].sat, &prn) == SYS_SBS) snprintf(id, sizeof id, "S%02d", prn - 100);
            else satno2id(obs[i].sat, id);
            printf("%s{\"id\":\"%s\",\"pseudorange_m_bits\":", i ? "," : "", id);
            print_bits(obs[i].P[0]);
            putchar('}');
        }
        printf("], ");
    }
    if (!legacy_fde_format) {
        printf("\"epoch_second_bits\":");
        print_bits(ep[5]);
        printf(",\"full_message\":\"%s\",", msg_full);
        printf("\"valid_estpos_stat\":%d,\"valid_position_m_bits\":", valid_stat);
        print_bits_vector(sol_valid.rr, 3);
        putchar(',');
    }
    printf("\"invalid_observations\": [");
    for (i=0,k=0;i<n;i++) if (!isfinite(obs[i].P[0])||obs[i].P[0]<=0.0) {
        satno2id(obs[i].sat,id);
        printf("%s{\"sat\":\"%s\"}", k++?",":"",id);
    }
    printf("], \"full_position_m\": ");
    if (full_stat) print_position(sol_full.rr); else printf("null");
    if (full_stat) {
        if (!legacy_fde_format) {
            printf(", \"full_position_m_bits\": ");
            print_bits_vector(sol_full.rr, 3);
            printf(", \"full_iterations\": %d", full_iterations);
            if (obs[0].time.sec != 0.0) {
                printf(", \"full_clock_s_bits\": ");
                print_bits(sol_full.dtr[0]);
            }
        }
        printf(", \"full_chi_square_bits\": ");
        print_bits(full_chi_square);
        if (!legacy_fde_format) {
            printf(", \"full_pre_update_variances_bits\": ");
            print_bits_vector(full_variances, full_count);
        }
    }
    printf(", \"full_lsq_step\": ");
    if (full_stat) print_position(full_step); else printf("null");
    printf(", \"full_used\": [");
    for (i=0,k=0;i<n;i++) if (full_stat&&vsat_full[i]) {
        satno2id(obs[i].sat,id); printf("%s\"%s\"",k++?",":"",id);
    }
    printf("], ");
    printf("\"candidates\": [");
    for (i = 0; i < n; i++) {
        satno2id(obs[i].sat, id);
        printf("%s{\"sat\": \"%s\", \"status\": \"%s\", \"nvsat\": %d, \"rms_m\": %.17g",
               i ? ", " : "", id,
               candidate_status[i] == 2 ? "solved"
               : candidate_status[i] == 1 ? "too_few_satellites"
                                          : "failed",
               candidate_nvsat[i], candidate_rms[i]);
        if (candidate_status[i]) {
            printf(", \"position_m\": ");
            print_position(candidate_rr + i * 3);
            printf(", \"clock_m\": %.17g, \"lsq_step\": [%.17g, %.17g, %.17g, %.17g]",
                   candidate_clock[i], candidate_step[i * 4], candidate_step[i * 4 + 1],
                   candidate_step[i * 4 + 2], candidate_step[i * 4 + 3]);
            if (!legacy_fde_format) {
                printf(", \"position_m_bits\": ");
                print_bits_vector(candidate_rr + i * 3, 3);
                printf(", \"chi_square_bits\": ");
                print_bits(candidate_chi_square[i]);
                if (candidate_status[i] == 2) {
                    printf(", \"rms_m_bits\": ");
                    print_bits(candidate_rms[i]);
                }
            }
        }
        printf("}");
    }
    printf("]");
    if (!stat) {
        printf(", \"excluded\": null}");
        return;
    }
    satno2id(obs[best].sat, id);
    printf(", \"excluded\": \"%s\", \"position_m\": ", id);
    print_position(best_sol.rr);
    if (!legacy_fde_format) {
        printf(", \"position_m_bits\": ");
        print_bits_vector(best_sol.rr, 3);
        if (obs[0].time.sec != 0.0) {
            printf(", \"clock_s_bits\": ");
            print_bits(best_sol.dtr[0]);
        }
    }
    ecef2pos(best_sol.rr, receiver_geodetic);
    printf(", \"geodetic_rad_m\": [%.17g, %.17g, %.17g]", receiver_geodetic[0],
           receiver_geodetic[1], receiver_geodetic[2]);
    printf(", \"qr_m2\": [%.9g, %.9g, %.9g, %.9g, %.9g, %.9g]", best_sol.qr[0],
           best_sol.qr[1], best_sol.qr[2], best_sol.qr[3], best_sol.qr[4], best_sol.qr[5]);
    print_captured_lsq();
    printf(", \"clock_m\": %.17g, \"used\": [", best_sol.dtr[0] * CLIGHT);
    for (j = k = 0; j < n; j++) {
        if (j == best) continue;
        obs_e[k++] = obs[j];
    }
    snr_like_pntpos(obs_e, n - 1, ssat_out);
    for (j = 0; j < n; j++) {
        if (vsat_r[j]) ssat_out[obs[j].sat - 1].vs = 1;
    }
    for (k = 0; k < MAXSAT; k++) {
        if (!ssat_out[k].vs) continue;
        satno2id(k + 1, id);
        printf("%s\"%s\"", used++ ? ", " : "", id);
    }
    printf("]");
    if (!legacy_fde_format) {
        double raw[MAXOBS + NX], design[(MAXOBS + NX) * NX], variances[MAXOBS + NX];
        int count;
        for (j = k = 0; j < n; j++) {
            if (j == best) continue;
            matcpy(rs_e + 6*k, rs + 6*j, 6, 1);
            matcpy(dts_e + 2*k, dts + 2*j, 2, 1);
            vare_e[k] = var[j];
            svh_e[k++] = svh[j];
        }
        int nv = rescode(captured_iterations - 1, obs_e, n - 1, rs_e, dts_e, vare_e, svh_e, nav,
                     captured_lsq_receiver_state, opt, ssat_out, raw, design, variances,
                     azel_e, vsat_e, resp_e, &count);
        if (nv != captured_lsq_columns) exit(1);
        printf(", \"pre_update_variances_bits\": ");
        print_bits_vector(variances, count);
    }
    print_used_states(obs_e, n - 1, obs[0].time, nav, opt, &best_sol, ssat_out);
    printf("}");
}

static int select_ids(const obsd_t *source, int source_count, const char **ids, int id_count,
                      obsd_t *selected)
{
    char id[8];
    int i, j, count = 0;
    for (j = 0; j < id_count; j++) {
        for (i = 0; i < source_count; i++) {
            satno2id(source[i].sat, id);
            if (strcmp(id, ids[j]) != 0) continue;
            selected[count++] = source[i];
            break;
        }
        if (i == source_count) {
            fprintf(stderr, "edge-case satellite %s is absent\n", ids[j]);
            exit(1);
        }
    }
    return count;
}

static int run_edges(int argc, char **argv)
{
    static const char *gps_min[] = {"G09", "G13", "G18", "G28"};
    static const char *gps_plus[] = {"G07", "G09", "G13", "G18", "G28"};
    static const char *multi_min[] = {"G09", "G18", "E01", "E09", "C05", "C19"};
    static const char *multi_plus[] = {"G09", "G18", "G28", "E01", "E09", "C05", "C19"};
    static const char *gdop[] = {"G07", "G15", "G27", "G30"};
    static const char *gps_used[] = {"G07", "G09", "G13", "G15", "G18", "G27", "G28"};
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t sta = {{0}};
    prcopt_t gps_opt = prcopt_default, multi_opt;
    obsd_t epoch[MAXOBS], gps_epoch[MAXOBS], selected[MAXOBS], invalid_epoch[MAXOBS];
    int i, n = 0, gps_n = 0, selected_n, first = 1, invalid_index=-1, second_invalid_index=-1;

    legacy_fde_format = 0;
    if (argc != 5) {
        fprintf(stderr, "usage: %s edges <label> <obs> <nav>\n", argv[0]);
        return 2;
    }
    if (readrnx(argv[3], 1, "-GL1C", &obs, NULL, &sta) <= 0 ||
        readrnx(argv[4], 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "cannot read edge-case inputs\n");
        return 1;
    }
    sortobs(&obs);
    uniqnav(&nav);
    while (n < obs.n && timediff(obs.data[n].time, obs.data[0].time) == 0.0 && n < MAXOBS) {
        epoch[n] = obs.data[n];
        if (satsys(obs.data[n].sat, NULL) == SYS_GPS) gps_epoch[gps_n++] = obs.data[n];
        n++;
    }
    gps_opt.mode = PMODE_SINGLE;
    gps_opt.navsys = SYS_GPS;
    gps_opt.nf = 1;
    gps_opt.elmin = 10.0 * D2R;
    gps_opt.sateph = EPHOPT_BRDC;
    gps_opt.ionoopt = IONOOPT_BRDC;
    gps_opt.tropopt = TROPOPT_SAAS;
    gps_opt.posopt[4] = 1;
    multi_opt = gps_opt;
    multi_opt.navsys = SYS_GPS | SYS_GAL | SYS_CMP;
    /* G09 and G13 are above the elevation mask in the unchanged control
     * solve. Check that with estpos itself before applying invalid values. */
    {
        double rs[MAXOBS*6],dts[MAXOBS*2],var[MAXOBS],azel[MAXOBS*2],resp[MAXOBS];
        int svh[MAXOBS],vsat[MAXOBS]; ssat_t ssat[MAXSAT]={{0}};
        sol_t sol={{0}}; char msg[128]="";
        memcpy(sol.rr,sta.pos,3*sizeof(double));
        satposs(gps_epoch[0].time,gps_epoch,gps_n,&nav,gps_opt.sateph,rs,dts,var,svh);
        if (!estpos(gps_epoch,gps_n,rs,dts,var,svh,&nav,&gps_opt,ssat,&sol,azel,vsat,resp,msg)) return 1;
        for (i=0;i<gps_n;i++) {
            if (gps_epoch[i].sat==satno(SYS_GPS,9)&&vsat[i]) invalid_index=i;
            if (gps_epoch[i].sat==satno(SYS_GPS,13)&&vsat[i]) second_invalid_index=i;
        }
        if (invalid_index<0||second_invalid_index<0) return 1;
    }

    printf("{\"label\": \"%s\", \"guess\": ", argv[2]);
    print_position(sta.pos);
    printf(", \"cases\": [\n");

#define EDGE_CASE(ids, opt, marker)                                                        \
    do {                                                                                   \
        selected_n = select_ids(epoch, n, ids, (int)(sizeof(ids) / sizeof(ids[0])), selected); \
        fde_case(selected, selected_n, NULL, 0, marker, sta.pos, &nav, opt, first);         \
        first = 0;                                                                          \
    } while (0)
    EDGE_CASE(gps_min, &gps_opt, -3.0);
    EDGE_CASE(gps_plus, &gps_opt, -4.0);
    EDGE_CASE(multi_min, &multi_opt, -5.0);
    EDGE_CASE(multi_plus, &multi_opt, -6.0);
    EDGE_CASE(gdop, &gps_opt, -7.0);
#undef EDGE_CASE

    memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
    invalid_epoch[invalid_index].P[0] = NAN;
    fde_case(invalid_epoch, gps_n, NULL, 0, -1.0, sta.pos, &nav, &gps_opt, first);
    first = 0;
    memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
    invalid_epoch[invalid_index].P[0] = INFINITY;
    fde_case(invalid_epoch, gps_n, NULL, 0, -8.0, sta.pos, &nav, &gps_opt, first);
    memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
    invalid_epoch[invalid_index].P[0] = 0.0;
    fde_case(invalid_epoch, gps_n, NULL, 0, -9.0, sta.pos, &nav, &gps_opt, first);
    memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
    invalid_epoch[invalid_index].P[0] = -10.0;
    fde_case(invalid_epoch, gps_n, NULL, 0, -10.0, sta.pos, &nav, &gps_opt, first);
    memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
    invalid_epoch[invalid_index].P[0] = 0.0;
    invalid_epoch[second_invalid_index].P[0] = 0.0;
    fde_case(invalid_epoch, gps_n, NULL, 0, -11.0, sta.pos, &nav, &gps_opt, first);
    if (!legacy_fde_format) {
        memcpy(invalid_epoch, gps_epoch, sizeof(obsd_t) * gps_n);
        invalid_epoch[invalid_index].P[0] = NAN;
        invalid_epoch[second_invalid_index].P[0] = -INFINITY;
        fde_case(invalid_epoch, gps_n, NULL, 0, -15.0, sta.pos, &nav, &gps_opt, first);
        invalid_epoch[second_invalid_index] = gps_epoch[second_invalid_index];
        for (int test = 0; test < 3; test++) {
            nav_t altered = nav;
            int target = invalid_epoch[invalid_index].sat;
            altered.eph = malloc(nav.n * sizeof(eph_t));
            if (!altered.eph) exit(1);
            memcpy(altered.eph, nav.eph, nav.n * sizeof(eph_t));
            for (i = 0; i < nav.n; i++) {
                if (altered.eph[i].sat != target) continue;
                if (test == 0) altered.eph[i].sat = 0;
                if (test == 1) altered.eph[i].svh = 1;
                if (test == 2) altered.eph[i].sva = 10;
            }
            invalid_epoch[invalid_index].P[0] = test == 1 ? INFINITY : NAN;
            fde_case(invalid_epoch, gps_n, NULL, 0, -12.0 - test, sta.pos, &altered, &gps_opt, first);
            free(altered.eph);
        }
    }
    {
        /* Give the distinct tokens G28 and G30 identical observations and cloned
         * G28 ephemerides, then add the same fault. Their leave-one-out inputs are
         * arithmetically identical, so the equal minimum exercises `<=` directly. */
        nav_t tie_nav = nav;
        int g28 = satno(SYS_GPS, 28), g30 = satno(SYS_GPS, 30), clones = 0, at;
        selected_n = select_ids(epoch, n, gps_used,
                                (int)(sizeof(gps_used) / sizeof(gps_used[0])), selected);
        selected[selected_n] = selected[6];
        selected[selected_n].sat = g30;
        selected[6].P[0] += 30.0;
        selected[selected_n].P[0] = selected[6].P[0];
        selected_n++;
        for (i = 0; i < nav.n; i++) if (nav.eph[i].sat == g28) clones++;
        tie_nav.eph = (eph_t *)malloc(sizeof(eph_t) * (nav.n + clones));
        memcpy(tie_nav.eph, nav.eph, sizeof(eph_t) * nav.n);
        tie_nav.n = nav.n;
        tie_nav.nmax = nav.n + clones;
        for (i = 0; i < nav.n; i++) if (tie_nav.eph[i].sat == g30) tie_nav.eph[i].sat = 0;
        for (i = 0, at = nav.n; i < nav.n; i++) {
            if (nav.eph[i].sat != g28) continue;
            tie_nav.eph[at] = nav.eph[i];
            tie_nav.eph[at++].sat = g30;
            tie_nav.n++;
        }
        memcpy(tie_nav.cbias[g30 - 1], tie_nav.cbias[g28 - 1], sizeof(tie_nav.cbias[0]));
        fde_case(selected, selected_n, NULL, 0, -2.0, sta.pos, &tie_nav, &gps_opt, first);
        free(tie_nav.eph);
    }
    {
        /* Four GPS and two Galileo satellites with 100 m on G13: one degree of freedom
         * over the two clocks, so every leave-one-out candidate keeps five satellites
         * and fits them exactly. */
        static const char *gps_galileo[] = {"G09", "G13", "G18", "G28", "E01", "E09"};
        int faulted = 1;
        selected_n = select_ids(epoch, n, gps_galileo,
                                (int)(sizeof(gps_galileo) / sizeof(gps_galileo[0])), selected);
        selected[faulted].P[0] += 100.0;
        fde_case(selected, selected_n, &faulted, 1, 100.0, sta.pos, &nav, &multi_opt, first);
    }
    {
        int faulted = -1;
        memcpy(selected, gps_epoch, sizeof(obsd_t) * gps_n);
        for (i = 0; i < gps_n; i++) {
            if (selected[i].sat == satno(SYS_GPS, 5)) faulted = i;
        }
        if (gps_n != 12 || faulted < 0) return 1;
        selected[faulted].P[0] += 18000000.0;
        fde_case(selected, gps_n, &faulted, 1, 18000000.0, sta.pos, &nav, &gps_opt, first);
    }
    {
        const double guess[] = {3582135.0, 532569.0, 5232779.0};
        prcopt_t tropo_opt = gps_opt;
        int faulted = -1;
        tropo_opt.ionoopt = IONOOPT_OFF;
        for (i = 0; i < gps_n; i++) {
            if (gps_epoch[i].sat == satno(SYS_GPS, 30)) faulted = i;
        }
        if (faulted < 0) return 1;
        gps_epoch[faulted].P[0] += 1000.0;
        printf("\n], \"gps_troposphere_fault\": ");
        fde_case(gps_epoch, gps_n, &faulted, 1, 1000.0, guess, &nav, &tropo_opt, 1);
    }
    {
        double civil[6];
        int faulted = -1;
        if (n >= obs.n) return 1;
        time2epoch(obs.data[n].time, civil);
        if (civil[3] != 0.0 || civil[4] != 0.0 || civil[5] != 30.0) return 1;
        civil[5] = 30.1;
        const gtime_t receive = epoch2time(civil);
        selected_n = 0;
        for (i = n; i < obs.n && timediff(obs.data[i].time, obs.data[n].time) == 0.0; i++) {
            if (satsys(obs.data[i].sat, NULL) != SYS_GPS || obs.data[i].P[0] <= 0.0) continue;
            if (selected_n >= MAXOBS) return 1;
            if (obs.data[i].sat == satno(SYS_GPS, 9)) faulted = selected_n;
            selected[selected_n] = obs.data[i];
            selected[selected_n++].time = receive;
        }
        if (faulted < 0) return 1;
        printf(", \"fractional_gps\": [\n");
        fde_case(selected, selected_n, NULL, 0, 0.0, sta.pos, &nav, &gps_opt, 1);
        selected[faulted].P[0] += 1000.0;
        fde_case(selected, selected_n, &faulted, 1, 1000.0, sta.pos, &nav, &gps_opt, 0);
        printf("\n]");
    }
    printf("\n}\n");
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return 0;
}

static int run_fde(int argc, char **argv)
{
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t sta = {{0}};
    prcopt_t opt = prcopt_default;
    int i, k, n, epoch_index, stride, first = 1;
    int multi = strcmp(argv[1], "multi_fde") == 0;
    int legacy = strcmp(argv[1], "fde") == 0;
    const double *single_biases = legacy ? legacy_fde_biases_m : fde_biases_m;
    const double *pair_biases = legacy ? legacy_fde_pair_biases_m : fde_pair_biases_m;
    int single_bias_count = legacy ? LEGACY_FDE_BIAS_COUNT : FDE_BIAS_COUNT;
    int pair_bias_count = legacy ? LEGACY_FDE_PAIR_BIAS_COUNT : FDE_PAIR_BIAS_COUNT;
    legacy_fde_format = legacy;

    if (argc != 8 || (stride = atoi(argv[7])) <= 0) {
        fprintf(stderr, "usage: %s fde <label> <obs> <nav> <iono 0|1> <tropo 0|1> <stride>\n",
                argv[0]);
        return 2;
    }
    if (readrnx(argv[3], 1, "-GL1C", &obs, NULL, &sta) <= 0) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }
    if (readrnx(argv[4], 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "cannot read %s\n", argv[4]);
        return 1;
    }
    sortobs(&obs);
    uniqnav(&nav);

    opt.mode = PMODE_SINGLE;
    opt.navsys = multi ? SYS_GPS | SYS_GLO | SYS_GAL | SYS_CMP | SYS_QZS | SYS_IRN | SYS_SBS
                       : SYS_GPS;
    opt.nf = 1;
    opt.elmin = 10.0 * D2R;
    opt.sateph = EPHOPT_BRDC;
    opt.ionoopt = argv[5][0] == '1' ? IONOOPT_BRDC : IONOOPT_OFF;
    opt.tropopt = argv[6][0] == '1' ? TROPOPT_SAAS : TROPOPT_OFF;
    opt.posopt[4] = 1;

    printf("{\"label\": \"%s\", \"ionosphere\": %s, \"troposphere\": %s, \"stride\": %d,\n",
           argv[2], opt.ionoopt == IONOOPT_BRDC ? "true" : "false",
           opt.tropopt == TROPOPT_SAAS ? "true" : "false", stride);
    printf(" \"guess\": ");
    print_position(sta.pos);
    printf(", \"biases_m\": [");
    for (k = 0; k < single_bias_count; k++) printf("%s%.17g", k ? ", " : "", single_biases[k]);
    printf("], \"pair_biases_m\": [");
    for (k = 0; k < pair_bias_count; k++)
        printf("%s%.17g", k ? ", " : "", pair_biases[k]);
    printf("],\n \"cases\": [\n");

    for (i = epoch_index = 0; i < obs.n; i += n, epoch_index++) {
        obsd_t epoch[MAXOBS];
        sol_t sol = {{0}};
        ssat_t ssat[MAXSAT];
        char msg[128] = "";
        int m = 0, faulted, b;
        for (n = 1; i + n < obs.n && timediff(obs.data[i + n].time, obs.data[i].time) == 0.0;
             n++) {
        }
        if (epoch_index % stride != 0) continue;
        for (k = 0; k < n; k++) {
            if ((!multi && satsys(obs.data[i + k].sat, NULL) != SYS_GPS) || m >= MAXOBS) continue;
            epoch[m++] = obs.data[i + k];
        }
        if (m < 6) {
            fprintf(stderr, "epoch %d has %d GPS observations, fewer than raim_fde needs\n",
                    epoch_index, m);
            return 1;
        }
        memset(ssat, 0, sizeof(ssat));
        for (k = 0; k < 3; k++) sol.rr[k] = sta.pos[k];
        if (!pntpos(epoch, m, &nav, &opt, &sol, NULL, ssat, msg)) {
            fprintf(stderr, "clean epoch %d does not solve: %s\n", epoch_index, msg);
            return 1;
        }
        for (faulted = 0; faulted < m; faulted++) {
            int pair[2], next;
            if (!ssat[epoch[faulted].sat - 1].vs) continue;
            if (epoch[faulted].P[0] == 0.0) {
                fprintf(stderr, "used satellite without an L1 pseudorange\n");
                return 1;
            }
            for (b = 0; b < single_bias_count; b++) {
                obsd_t faulted_epoch[MAXOBS];
                memcpy(faulted_epoch, epoch, sizeof(obsd_t) * m);
                faulted_epoch[faulted].P[0] += single_biases[b];
                fde_case(faulted_epoch, m, &faulted, 1, single_biases[b], sta.pos, &nav, &opt,
                         first);
                first = 0;
            }
            /* The next used satellite, wrapping round. */
            for (next = (faulted + 1) % m; !ssat[epoch[next].sat - 1].vs;
                 next = (next + 1) % m) {
            }
            pair[0] = faulted;
            pair[1] = next;
            for (b = 0; b < pair_bias_count; b++) {
                obsd_t faulted_epoch[MAXOBS];
                memcpy(faulted_epoch, epoch, sizeof(obsd_t) * m);
                faulted_epoch[pair[0]].P[0] += pair_biases[b];
                faulted_epoch[pair[1]].P[0] += pair_biases[b];
                fde_case(faulted_epoch, m, pair, 2, pair_biases[b], sta.pos, &nav, &opt,
                         first);
                first = 0;
            }
        }
    }
    printf("\n ]}\n");
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return 0;
}

#ifdef ORACLE_COMPILER_FLAGS
static void selection_case(int sys, int limit, int offset, double fraction, int count)
{
    gtime_t reference = epoch2time((double[]){2020, 6, 25, 0, 0, 0});
    gtime_t query = timeadd(reference, fraction);
    eph_t eph[2] = {0};
    geph_t geph[2] = {0};
    seph_t seph[2] = {0};
    nav_t nav = {0};
    int sat = satno(sys, sys == SYS_SBS ? MINPRNSBS : 1), selected = -1;
    const char *system = sys == SYS_GPS ? "G" : sys == SYS_GAL ? "E" :
                         sys == SYS_GLO ? "R" : "S";
    printf("{\"system\":\"%s\",\"query_offset_whole_s\":%jd,\"query_fraction_bits\":",
           system, (intmax_t)(query.time - reference.time));
    print_bits(query.sec);
    printf(",\"toe_offsets_s\":[");
    for (int i = 0; i < count; i++) {
        int delta = i == 0 ? offset : (sys == SYS_GAL ? offset : -offset);
        eph[i].toe = geph[i].toe = seph[i].t0 = timeadd(reference, delta);
        eph[i].sat = geph[i].sat = seph[i].sat = sat;
        printf("%s%d", i ? "," : "", delta);
    }
    nav.eph = eph; nav.n = count;
    nav.geph = geph; nav.ng = count;
    nav.seph = seph; nav.ns = count;
    if (sys == SYS_GLO) {
        geph_t *record = selgeph(query, sat, -1, &nav);
        if (record) selected = record - geph;
    } else if (sys == SYS_SBS) {
        seph_t *record = selseph(query, sat, &nav);
        if (record) selected = record - seph;
    } else {
        eph_t *record = seleph(query, sat, -1, &nav);
        if (record) selected = record - eph;
    }
    printf("],\"tmax_s\":%d,\"selected\":%d}", limit, selected);
}

static int fractional_ephemerides(void)
{
    const double toe_sow[] = {345600.75, 345600.25, 345601.0 - 0x1p-30, 345601.25};
    const double ttr_sow[] = {345600.875, 345600.125, 345601.0 - 0x1p-31, 345602.0};
    const double queries[] = {0.25, 1.0 - 0x1p-30, 1.0, 1.25};
    gtime_t reference = gpst2time(2111, 345600.0);
    nav_t nav = {0};
    int sat = satno(SYS_GPS, 30);
    nav.n = nav.nmax = sizeof toe_sow / sizeof *toe_sow;
    nav.eph = calloc(nav.n, sizeof *nav.eph);
    if (!nav.eph) return 0;

    printf("{\"records\":[");
    for (int i = 0; i < nav.n; i++) {
        eph_t *record = nav.eph + i;
        record->sat = sat;
        record->iode = i == 3 ? 8 : 7;
        record->toe = gpst2time(2111, toe_sow[i]);
        record->ttr = gpst2time(2111, ttr_sow[i]);
        record->tgd[0] = (i + 1) * 0x1p-28;
        printf("%s{\"iode\":%d,\"toe_sow_bits\":", i ? "," : "", record->iode);
        print_bits(toe_sow[i]);
        printf(",\"ttr_sow_bits\":");
        print_bits(ttr_sow[i]);
        printf(",\"tgd_s_bits\":");
        print_bits(record->tgd[0]);
        putchar('}');
    }
    uniqnav(&nav);
    printf("],\"kept_toe_offsets_bits\":[");
    for (int i = 0; i < nav.n; i++) {
        if (i) putchar(',');
        print_bits(timediff(nav.eph[i].toe, reference));
    }
    printf("],\"queries\":[");
    for (int i = 0; i < sizeof queries / sizeof *queries; i++) {
        eph_t *selected = seleph(timeadd(reference, queries[i]), sat, -1, &nav);
        if (!selected) return 0;
        printf("%s{\"offset_s_bits\":", i ? "," : "");
        print_bits(queries[i]);
        printf(",\"selected_toe_offset_bits\":");
        print_bits(timediff(selected->toe, reference));
        putchar('}');
    }
    printf("],\"first_tgd_m_bits\":");
    print_bits(gettgd(sat, &nav, 0));
    putchar('}');
    freenav(&nav, 0xFF);
    return 1;
}

static int nonzero_clock_fallback(void)
{
    gtime_t reference = gpst2time(2111, 345600.0);
    eph_t record = {.sat = satno(SYS_GPS, 30), .toe = reference, .toc = reference,
                    .toes = 345600.0, .A = 5153.0 * 5153.0, .e = 0.001,
                    .M0 = 0.7, .i0 = 0.9};
    nav_t nav = {.n = 1, .eph = &record};
    obsd_t obs = {.time = timeadd(reference, 0.125), .sat = record.sat,
                  .P = {CLIGHT * 0.125}};
    double state[6], clock[2], variance;
    int health;

    /* Cancel the eccentricity correction at the satposs transmit epoch. */
    for (int i = 0; i < 8; i++) {
        gtime_t transmit = timeadd(reference, -eph2clk(reference, &record));
        eph2pos(transmit, &record, state, clock, &variance);
        if (clock[0] == 0.0) break;
        record.f0 -= clock[0];
    }
    if (clock[0] != 0.0 || record.f0 == 0.0) return 0;
    satposs(obs.time, &obs, 1, &nav, EPHOPT_BRDC, state, clock, &variance, &health);
    if (clock[0] == 0.0 || variance != 900.0) return 0;
    printf("{\"receive_offset_s_bits\":");
    print_bits(timediff(obs.time, reference));
    printf(",\"pseudorange_m_bits\":");
    print_bits(obs.P[0]);
    printf(",\"clock_af0_bits\":");
    print_bits(record.f0);
    printf(",\"eccentricity_bits\":");
    print_bits(record.e);
    printf(",\"mean_anomaly_rad_bits\":");
    print_bits(record.M0);
    printf(",\"clock_s_bits\":");
    print_bits(clock[0]);
    putchar('}');
    return 1;
}

static int run_selection_edges(void)
{
    const int systems[] = {SYS_GPS, SYS_GAL, SYS_GLO, SYS_SBS};
    const int limits[] = {MAXDTOE + 1, MAXDTOE_GAL, MAXDTOE_GLO, MAXDTOE_SBS};
    const double fractions[] = {-0x1p-30, 0.0, 0x1p-30};
    gtime_t at = {0};
    gtime_t borrowed = timeadd(at, -0x1p-54);
    printf("{\"provenance\":{\"revision\":\"75a2e56275485b21a67bd35bc94bbeb8936e1a74\","
           "\"generator\":\"fixtures-generators/rtklib_spp_oracle/generate_quality_bits.sh\","
           RTKLIB_BUILD_PROVENANCE "},\"timeadd\":{\"offset_s_bits\":");
    print_bits(-0x1p-54);
    printf(",\"whole_s\":%jd,\"fraction_s_bits\":", (intmax_t)borrowed.time);
    print_bits(borrowed.sec);
    printf("},\"cases\":[");
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 3; j++) {
            if (i || j) putchar(',');
            selection_case(systems[i], limits[i], -limits[i], fractions[j], 1);
            putchar(',');
            selection_case(systems[i], limits[i], systems[i] == SYS_GAL ? 0 : -1,
                           fractions[j], systems[i] == SYS_GAL ? 1 : 2);
        }
    }
    putchar(',');
    selection_case(SYS_GAL, MAXDTOE_GAL, -1, 0.0, 2);
    printf("],\"fractional_ephemerides\":");
    if (!fractional_ephemerides()) return 1;
    printf(",\"nonzero_clock_fallback\":");
    if (!nonzero_clock_fallback()) return 1;
    puts("}");
    return 0;
}
#endif

/* `precise <obs> <nav> <sp3> [<first row> <satellite>]`: `pntpos` with EPHOPT_PREC on
 * the first four epochs. <first row> is `keep`, `zero` (the epoch's first GPS row keeps
 * its place with a zero pseudorange) or `drop` (it is left out); <satellite> is `none`
 * or a satellite whose broadcast records are removed after reading. */
static int run_precise(int argc, char **argv)
{
    obs_t observations = {0};
    nav_t nav = {0};
    sta_t station = {{0}};
    prcopt_t options = prcopt_default;
    int epoch, first, end, count = 0, zero_first = 0, drop_first = 0, unlisted = 0;
    int with_variances = strcmp(argv[1], "precise_accuracy") == 0;
    int binary_epoch = strcmp(argv[1], "precise_binary_epoch") == 0;

    if (argc != 5 && argc != 7) {
        fprintf(stderr, "usage: %s precise <obs> <nav> <sp3> [keep|zero|drop none|<sat>]\n",
                argv[0]);
        return 2;
    }
    if (argc == 7) {
        zero_first = strcmp(argv[5], "zero") == 0;
        drop_first = strcmp(argv[5], "drop") == 0;
        if (!zero_first && !drop_first && strcmp(argv[5], "keep") != 0) return 2;
        if (strcmp(argv[6], "none") != 0 && !(unlisted = satid2no(argv[6]))) return 2;
    }
    if (readrnx(argv[2], 1, "-GL1C", &observations, NULL, &station) <= 0 ||
        readrnx(argv[3], 1, "", NULL, &nav, NULL) <= 0) return 1;
    readsp3(argv[4], &nav, 0);
    if (!nav.ne) return 1;
    sortobs(&observations);
    uniqnav(&nav);
    if (unlisted) {
        int removed = 0;
        for (int i = 0; i < nav.n; i++) {
            if (nav.eph[i].sat != unlisted) continue;
            nav.eph[i].sat = 0;
            removed++;
        }
        if (!removed) return 1;
    }

    options.mode = PMODE_SINGLE;
    options.navsys = SYS_GPS;
    options.nf = 1;
    options.elmin = 10.0 * D2R;
    options.sateph = EPHOPT_PREC;
    options.ionoopt = IONOOPT_OFF;
    options.tropopt = TROPOPT_SAAS;
    options.posopt[4] = 0;

    printf("{\"position_seed_m\":");
    print_bits_vector(station.pos, 3);
    printf(",\"cases\":[");
    for (first = epoch = 0; first < observations.n && epoch < 4; first = end, epoch++) {
        obsd_t rows[MAXOBS];
        sol_t solution = {{0}};
        ssat_t satellite_status[MAXSAT] = {{0}};
        double civil[6];
        char message[128] = "";
        int i, n = 0, used = 0;

        for (end = first; end < observations.n &&
             timediff(observations.data[end].time, observations.data[first].time) == 0.0; end++) {
            const obsd_t *row = &observations.data[end];
            if (n < MAXOBS && satsys(row->sat, NULL) == SYS_GPS && row->P[0] > 0.0) {
                rows[n++] = *row;
            }
        }
        if (binary_epoch) {
            if (epoch != 1) continue;
            if (!n) return 1;
            const double j2000_civil[] = {2000, 1, 1, 12, 0, 0};
            gtime_t j2000 = epoch2time(j2000_civil);
            /* The public scalar receive epoch is a binary64 number of J2000 seconds. */
            double seconds = timediff(rows[0].time, j2000);
            gtime_t receive = timeadd(j2000, seconds);
            for (i = 0; i < n; i++) rows[i].time = receive;
        }
        if (n && zero_first) rows[0].P[0] = 0.0;
        if (n && drop_first) memmove(rows, rows + 1, --n * sizeof(rows[0]));
        memcpy(solution.rr, station.pos, 3 * sizeof(double));
        memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
        memcpy(tracked_receiver_state, station.pos, 3 * sizeof(double));
        captured_iterations = 0;
        captured_lsq_valid = 0;
        if (!pntpos(rows, n, &nav, &options, &solution, NULL, satellite_status, message) ||
            !captured_lsq_valid) {
            fprintf(stderr, "precise pntpos failed at epoch %d: %s\n", epoch, message);
            return 1;
        }
        time2epoch(rows[0].time, civil);
        printf("%s\n{\"epoch\":[%.0f,%.0f,%.0f,%.0f,%.0f,%.17g],\"position_m_bits\":",
               count++ ? "," : "", civil[0], civil[1], civil[2], civil[3], civil[4], civil[5]);
        print_bits_vector(solution.rr, 3);
        printf(",\"clock_s_bits\":");
        print_bits(solution.dtr[0]);
        printf(",\"used\":[");
        for (i = 0; i < n; i++) {
            char satellite[8];
            if (!satellite_status[rows[i].sat - 1].vs) continue;
            satno2id(rows[i].sat, satellite);
            printf("%s\"%s\"", used++ ? "," : "", satellite);
        }
        printf("]");
        if (with_variances) {
            double rs[MAXOBS * 6], dts[MAXOBS * 2], var[MAXOBS], azel[MAXOBS * 2];
            double raw[MAXOBS + NX], design[(MAXOBS + NX) * NX], variances[MAXOBS + NX];
            double resp[MAXOBS];
            int svh[MAXOBS], vsat[MAXOBS], variance_count;
            satposs(rows[0].time, rows, n, &nav, options.sateph, rs, dts, var, svh);
            rescode(captured_iterations - 1, rows, n, rs, dts, var, svh, &nav,
                    captured_lsq_receiver_state, &options, satellite_status, raw, design,
                    variances, azel, vsat, resp, &variance_count);
            if (variance_count != used) return 1;
            printf(",\"variance_m2_bits\":");
            print_bits_vector(variances, variance_count);
        }
        printf("}");
    }
    puts("]}");
    freeobs(&observations);
    freenav(&nav, 0xFF);
    return count == (binary_epoch ? 1 : 4) ? 0 : 1;
}

/* `precise_fde <obs> <nav> <sp3> <keep|zero> <sat> <bias_m>`: the first four epochs
 * with the rows and options of `precise`, the first row given a zero pseudorange with
 * `zero`, and <bias_m> added to <sat>'s pseudorange. Each epoch goes to `fde_case`,
 * which places the satellites once with `satposs` (EPHOPT_PREC), hands those states to
 * RTKLIB's own `raim_fde`, and replays its loop to recover the exclusion and every
 * candidate. */
static int run_precise_fde(int argc, char **argv)
{
    obs_t observations = {0};
    nav_t nav = {0};
    sta_t station = {{0}};
    prcopt_t options = prcopt_default;
    int epoch, first, end, zero_first, faulted_sat;
    double bias_m;
    char *bias_end;

    if (argc != 8) {
        fprintf(stderr, "usage: %s precise_fde <obs> <nav> <sp3> <keep|zero> <sat> <bias_m>\n",
                argv[0]);
        return 2;
    }
    zero_first = strcmp(argv[5], "zero") == 0;
    if (!zero_first && strcmp(argv[5], "keep") != 0) return 2;
    if (!(faulted_sat = satid2no(argv[6]))) return 2;
    bias_m = strtod(argv[7], &bias_end);
    if (*bias_end || !(bias_m > 0.0)) return 2;
    if (readrnx(argv[2], 1, "-GL1C", &observations, NULL, &station) <= 0 ||
        readrnx(argv[3], 1, "", NULL, &nav, NULL) <= 0) return 1;
    readsp3(argv[4], &nav, 0);
    if (!nav.ne) return 1;
    sortobs(&observations);
    uniqnav(&nav);

    options.mode = PMODE_SINGLE;
    options.navsys = SYS_GPS;
    options.nf = 1;
    options.elmin = 10.0 * D2R;
    options.sateph = EPHOPT_PREC;
    options.ionoopt = IONOOPT_OFF;
    options.tropopt = TROPOPT_SAAS;
    options.posopt[4] = 0;
    legacy_fde_format = 0;

    printf("{\"cases\": [\n");
    for (first = epoch = 0; first < observations.n && epoch < 4; first = end, epoch++) {
        obsd_t rows[MAXOBS];
        int i, n = 0, faulted = -1;

        for (end = first; end < observations.n &&
             timediff(observations.data[end].time, observations.data[first].time) == 0.0; end++) {
            const obsd_t *row = &observations.data[end];
            if (n < MAXOBS && satsys(row->sat, NULL) == SYS_GPS && row->P[0] > 0.0) {
                rows[n++] = *row;
            }
        }
        if (n && zero_first) rows[0].P[0] = 0.0;
        for (i = 0; i < n; i++) {
            if (rows[i].sat == faulted_sat) faulted = i;
        }
        if (faulted < 0 || rows[faulted].P[0] == 0.0) {
            fprintf(stderr, "epoch %d has no pseudorange for %s\n", epoch, argv[6]);
            return 1;
        }
        rows[faulted].P[0] += bias_m;
        fde_case(rows, n, &faulted, 1, bias_m, station.pos, &nav, &options, epoch == 0);
    }
    printf("\n]}\n");
    freeobs(&observations);
    freenav(&nav, 0xFF);
    return epoch == 4 ? 0 : 1;
}

/* `glonass <obs> <nav> <glonass nav>`: `pntpos` on the first epoch's GPS and GLONASS
 * L1 C/A codes from the geocentre, with broadcast ephemerides, the Klobuchar
 * ionosphere, no troposphere and a 10 degree mask. A GLONASS `dtaun` stated as not
 * known (`.999999999999E+09`) is set to zero after reading, the value RTKLIB gives a
 * record without the field. */
static int run_glonass(int argc, char **argv)
{
    obs_t observations = {0};
    nav_t nav = {0};
    sta_t station = {{0}};
    prcopt_t options = prcopt_default;
    obsd_t rows[MAXOBS];
    sol_t solution = {{0}};
    ssat_t satellite_status[MAXSAT] = {{0}};
    char message[128] = "", satellite[8];
    double civil[6];
    int i, n = 0, used = 0, cleared = 0;

    if (argc != 5) {
        fprintf(stderr, "usage: %s glonass <obs> <nav> <glonass nav>\n", argv[0]);
        return 2;
    }
    if (readrnx(argv[2], 1, "-GL1C -RL1C", &observations, NULL, &station) <= 0 ||
        readrnx(argv[3], 1, "", NULL, &nav, NULL) <= 0 ||
        readrnx(argv[4], 1, "", NULL, &nav, NULL) <= 0) return 1;
    sortobs(&observations);
    uniqnav(&nav);
    for (i = 0; i < nav.ng; i++) {
        if (nav.geph[i].dtaun != 999999999.999) continue;
        nav.geph[i].dtaun = 0.0;
        cleared++;
    }
    if (!cleared) return 1;
    options.mode = PMODE_SINGLE;
    options.navsys = SYS_GPS | SYS_GLO;
    options.nf = 1;
    options.elmin = 10.0 * D2R;
    options.sateph = EPHOPT_BRDC;
    options.ionoopt = IONOOPT_BRDC;
    options.tropopt = TROPOPT_OFF;
    options.posopt[4] = 0;
    for (i = 0; i < observations.n && n < MAXOBS &&
         timediff(observations.data[i].time, observations.data[0].time) == 0.0; i++) {
        if (satsys(observations.data[i].sat, NULL) & options.navsys) {
            rows[n++] = observations.data[i];
        }
    }
    memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
    captured_iterations = 0;
    captured_lsq_valid = 0;
    if (!pntpos(rows, n, &nav, &options, &solution, NULL, satellite_status, message) ||
        !captured_lsq_valid) {
        fprintf(stderr, "glonass pntpos failed: %s\n", message);
        return 1;
    }
    time2epoch(rows[0].time, civil);
    printf("{\"epoch\":[%.0f,%.0f,%.0f,%.0f,%.0f,%.17g],\"cleared_dtaun_records\":%d,",
           civil[0], civil[1], civil[2], civil[3], civil[4], civil[5], cleared);
    printf("\"iterations\":%d,\"position_m_bits\":", captured_iterations);
    print_bits_vector(solution.rr, 3);
    printf(",\"clock_s_bits\":");
    print_bits(solution.dtr[0]);
    printf(",\"state_bits\":");
    print_bits_vector(tracked_receiver_state, NX);
    printf(",\"observations\":[");
    for (i = 0; i < n; i++) {
        satno2id(rows[i].sat, satellite);
        printf("%s{\"id\":\"%s\",\"pseudorange_m_bits\":", i ? "," : "", satellite);
        print_bits(rows[i].P[0]);
        putchar('}');
    }
    printf("],\"used\":[");
    for (i = 0; i < n; i++) {
        if (!satellite_status[rows[i].sat - 1].vs) continue;
        satno2id(rows[i].sat, satellite);
        printf("%s\"%s\"", used++ ? "," : "", satellite);
    }
    puts("]}");
    freeobs(&observations);
    freenav(&nav, 0xFF);
    return 0;
}

int main(int argc, char **argv)
{
#ifdef ORACLE_COMPILER_FLAGS
    if (argc == 2 && strcmp(argv[1], "selection_edges") == 0) return run_selection_edges();
#endif
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t sta = {{0}};
    prcopt_t opt = prcopt_default;
    const char *names[4] = {"zero", "approx", "east", "west"};
    double guesses[4][3] = {{0}};
    int i, j, k, n, first_case = 1;

    if (argc >= 2 && (strcmp(argv[1], "precise") == 0 ||
                      strcmp(argv[1], "precise_binary_epoch") == 0 ||
                      strcmp(argv[1], "precise_accuracy") == 0)) return run_precise(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "precise_fde") == 0) return run_precise_fde(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "glonass") == 0) return run_glonass(argc, argv);
    if (argc >= 2 && strcmp(argv[1], "edges") == 0) return run_edges(argc, argv);
    if (argc >= 2 &&
        (strcmp(argv[1], "fde") == 0 || strcmp(argv[1], "quality_fde") == 0 ||
         strcmp(argv[1], "multi_fde") == 0)) {
        return run_fde(argc, argv);
    }
    if (argc != 6) {
        fprintf(stderr, "usage: %s <label> <obs> <nav> <iono 0|1> <tropo 0|1>\n", argv[0]);
        return 2;
    }
    if (readrnx(argv[2], 1, "-GL1C", &obs, NULL, &sta) <= 0) {
        fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    if (readrnx(argv[3], 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "cannot read %s\n", argv[3]);
        return 1;
    }
    sortobs(&obs);
    uniqnav(&nav);

    opt.mode = PMODE_SINGLE;
    opt.navsys = SYS_GPS;
    opt.nf = 1;
    opt.elmin = 10.0 * D2R;
    opt.sateph = EPHOPT_BRDC;
    opt.ionoopt = argv[4][0] == '1' ? IONOOPT_BRDC : IONOOPT_OFF;
    opt.tropopt = argv[5][0] == '1' ? TROPOPT_SAAS : TROPOPT_OFF;
    opt.posopt[4] = 0;

    for (k = 0; k < 3; k++) guesses[1][k] = sta.pos[k];
    turned(sta.pos, TURN_DEG, guesses[2]);
    turned(sta.pos, -TURN_DEG, guesses[3]);

    printf("{\"label\": \"%s\", \"ionosphere\": %s, \"troposphere\": %s,\n", argv[1],
           opt.ionoopt == IONOOPT_BRDC ? "true" : "false",
           opt.tropopt == TROPOPT_SAAS ? "true" : "false");
    printf(" \"guesses\": {");
    for (j = 0; j < 4; j++) {
        printf("%s\"%s\": ", j ? ", " : "", names[j]);
        print_position(guesses[j]);
    }
    printf("},\n \"cases\": [\n");

    for (i = 0; i < obs.n; i += n) {
        obsd_t epoch[MAXOBS];
        double ep[6];
        int m = 0;
        for (n = 1; i + n < obs.n && timediff(obs.data[i + n].time, obs.data[i].time) == 0.0;
             n++) {
        }
        for (k = 0; k < n; k++) {
            if (satsys(obs.data[i + k].sat, NULL) != SYS_GPS || m >= MAXOBS) continue;
            epoch[m++] = obs.data[i + k];
        }
        time2epoch(obs.data[i].time, ep);
        for (j = 0; j < 4; j++) {
            sol_t sol = {{0}};
            ssat_t ssat[MAXSAT];
            double receiver_geodetic[3];
            char msg[128] = "";
            int stat, used = 0;
            memset(ssat, 0, sizeof(ssat));
            for (k = 0; k < 3; k++) sol.rr[k] = guesses[j][k];
            memset(tracked_receiver_state, 0, sizeof(tracked_receiver_state));
            for (k = 0; k < 3; k++) tracked_receiver_state[k] = guesses[j][k];
            captured_lsq_valid = 0;
            captured_lsq_state_valid = 0;
            stat = pntpos(epoch, m, &nav, &opt, &sol, NULL, ssat, msg);
            if (stat && (!captured_lsq_valid || !captured_lsq_state_valid)) {
                fprintf(stderr, "missing final RTKLIB positioning least-squares capture\n");
                return 1;
            }
            if (stat) {
                double tracked_clock_s = tracked_receiver_state[3] / CLIGHT;
                for (k = 0; k < 3; k++) {
                    if (memcmp(&tracked_receiver_state[k], &sol.rr[k], sizeof(double)) != 0) {
                        fprintf(stderr, "passive RTKLIB receiver replay differs from sol.rr\n");
                        return 1;
                    }
                }
                if (memcmp(&tracked_clock_s, &sol.dtr[0], sizeof(double)) != 0) {
                    fprintf(stderr, "passive RTKLIB clock replay differs from sol.dtr\n");
                    return 1;
                }
                for (k = 0; k < NX; k++) {
                    double replayed = captured_lsq_receiver_state[k] + captured_lsq_step[k];
                    if (memcmp(&replayed, &tracked_receiver_state[k], sizeof(double)) != 0) {
                        fprintf(stderr, "captured final RTKLIB step does not replay\n");
                        return 1;
                    }
                }
            }
            if (stat && ((float)captured_lsq_covariance[0] != sol.qr[0] ||
                         (float)captured_lsq_covariance[1 + NX] != sol.qr[1] ||
                         (float)captured_lsq_covariance[2 + 2 * NX] != sol.qr[2] ||
                         (float)captured_lsq_covariance[1] != sol.qr[3] ||
                         (float)captured_lsq_covariance[2 + NX] != sol.qr[4] ||
                         (float)captured_lsq_covariance[2] != sol.qr[5])) {
                fprintf(stderr, "captured RTKLIB least-squares covariance is not sol.qr\n");
                return 1;
            }
            printf("%s  {\"epoch\": [%d, %d, %d, %d, %d, %.7f], \"guess\": \"%s\", \"stat\": %d, ",
                   first_case ? "" : ",\n", (int)ep[0], (int)ep[1], (int)ep[2], (int)ep[3],
                   (int)ep[4], ep[5], names[j], stat);
            first_case = 0;
            printf("\"position_m\": ");
            print_position(sol.rr);
            if (stat) {
                ecef2pos(sol.rr, receiver_geodetic);
                printf(", \"geodetic_rad_m\": [%.17g, %.17g, %.17g]",
                       receiver_geodetic[0], receiver_geodetic[1], receiver_geodetic[2]);
            }
            printf(", \"qr_m2\": [%.9g, %.9g, %.9g, %.9g, %.9g, %.9g]", sol.qr[0], sol.qr[1],
                   sol.qr[2], sol.qr[3], sol.qr[4], sol.qr[5]);
            if (stat) print_captured_lsq();
            printf(", \"clock_m\": %.17g, \"clock_s\": %.17g", sol.dtr[0] * CLIGHT, sol.dtr[0]);
            if (stat) {
                double azel[MAXOBS * 2], dop[4];
                int count = 0;
                for (k = 0; k < m; k++) {
                    const ssat_t *sat = &ssat[epoch[k].sat - 1];
                    if (!sat->vs) continue;
                    azel[2 * count] = sat->azel[0];
                    azel[2 * count + 1] = sat->azel[1];
                    count++;
                }
                dops(count, azel, opt.elmin, dop);
                printf(", \"pre_update_dop\": [%.17g, %.17g, %.17g, %.17g]",
                       dop[0], dop[1], dop[2], dop[3]);
            }
            printf(", \"used\": [");
            for (k = 0; k < MAXSAT; k++) {
                char id[8];
                if (!ssat[k].vs) continue;
                satno2id(k + 1, id);
                printf("%s\"%s\"", used++ ? ", " : "", id);
            }
            printf("]");
            print_used_states(epoch, m, epoch[0].time, &nav, &opt, &sol, ssat);
            printf(", \"msg\": \"%s\"}", msg);
        }
    }
    printf("\n ]}\n");
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return 0;
}
