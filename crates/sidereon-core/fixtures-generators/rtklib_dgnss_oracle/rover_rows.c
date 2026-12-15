/*
 * RTKLIB demo5 `rescode` rows and `estpos` steps of the corrected rover, for
 * the default solve in default_solve.py.
 *
 * The rover is placed by `satposs` from its raw code, as driver.c places it,
 * and every row is RTKLIB's own `rescode` row of the corrected code. Two inputs
 * follow the single-point solver's model instead of `rescode`'s:
 *
 * - the geodetic position `rescode` takes the elevation at is the one the
 *   caller supplies for the same receiver position (Skyfield's), in place of
 *   `ecef2pos`'s;
 * - on L1 C/A the broadcast group delay of the record `satposs` selects is
 *   taken from the satellite clock, as rtklib_spp_oracle/spp_broadcast_states.c
 *   takes it, so the code is the observed code less the correction and `prange`
 *   supplies only its code variance.
 *
 * Every row is formed with `iter` 1, so each carries the ionosphere and
 * troposphere variances. A step is one `estpos` iteration: the rows divided by
 * their standard deviations, RTKLIB's `lsq`, the state update and RTKLIB's
 * `norm` of the step.
 *
 * `generate.sh` builds it as a shared library against unmodified RTKLIB demo5
 * 75a2e562, with the code `rescode` reads routed through `corrected_prange`
 * below, as driver.c routes it.
 */

#include <float.h>
#include <stdlib.h>
#include <string.h>

/* `seleph`, for the group delay of the record `satposs` selects. */
#include "ephemeris.c"

static double corrected_prange(const obsd_t *obs, const nav_t *nav, const prcopt_t *opt,
                               double *var);
static void supplied_ecef2pos(const double *r, double *pos);
#define ecef2pos supplied_ecef2pos
#include "pntpos.c"
#undef ecef2pos

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53
#error "the rows require IEEE-754 binary64 double"
#endif

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static nav_t navigation;
static prcopt_t options;
static obsd_t rover[MAXOBS];
static int count;
static int ionosphere_free_input;
static double corrections_m[MAXSAT];
static double rs[6 * MAXOBS], dts[2 * MAXOBS], vare[MAXOBS];
static int svh[MAXOBS];

static int supplied;
static double supplied_rr[3], supplied_pos[3];

/* The geodetic position supplied for the receiver position `rescode` reads. */
static void supplied_ecef2pos(const double *r, double *pos)
{
    if (!supplied || memcmp(r, supplied_rr, sizeof(supplied_rr)) != 0) abort();
    memcpy(pos, supplied_pos, sizeof(supplied_pos));
}

/* The corrected code: the supplied ionosphere-free code with no code variance,
 * as driver.c hands it to `rescode`, or L1 C/A with `prange`'s code variance and
 * the group delay left to the satellite clock; each less its base correction. */
static double corrected_prange(const obsd_t *obs, const nav_t *nav, const prcopt_t *opt,
                               double *var)
{
    if (ionosphere_free_input) {
        *var = 0.0;
    } else if (prange(obs, nav, opt, var) == 0.0) {
        return 0.0;
    }
    if (obs->P[0] == 0.0) return 0.0;
    return obs->P[0] - corrections_m[obs->sat - 1];
}

int rover_read_navigation(const char *path)
{
    if (readrnx(path, 1, "", NULL, &navigation, NULL) <= 0) return 0;
    uniqnav(&navigation);
    return 1;
}

/* Place the `n` rover satellites, GPS PRNs `prn` observed at the receive epoch
 * `whole_j2000_s` whole seconds and `fraction_s` after 2000-01-01 12:00:00 with
 * L1 C/A and L2 P(Y) code `code` (two per satellite; the ionosphere-free code
 * and zero for that case), each corrected by `correction_m`. Returns 0 if a
 * satellite has no broadcast record. */
int rover_place(double whole_j2000_s, double fraction_s, int ionosphere_free, int n,
                const int *prn, const double *code, const double *correction_m)
{
    gtime_t time = epoch2time((const double[]){2000, 1, 1, 12, 0, 0});
    if (n < 1 || n > MAXOBS) return 0;
    time.time += (time_t)whole_j2000_s;
    time.sec = fraction_s;
    options = prcopt_default;
    options.mode = PMODE_SINGLE;
    options.navsys = SYS_GPS;
    options.nf = 2;
    options.elmin = 10.0 * PI / 180.0;
    options.ionoopt = ionosphere_free ? IONOOPT_IFLC : IONOOPT_OFF;
    options.tropopt = TROPOPT_OFF;
    options.sateph = EPHOPT_BRDC;
    memset(corrections_m, 0, sizeof(corrections_m));
    for (int i = 0; i < n; i++) {
        memset(rover + i, 0, sizeof(rover[i]));
        rover[i].time = time;
        rover[i].sat = satno(SYS_GPS, prn[i]);
        rover[i].code[0] = CODE_L1C;
        rover[i].code[1] = CODE_L2W;
        rover[i].P[0] = code[2 * i];
        rover[i].P[1] = code[2 * i + 1];
        corrections_m[rover[i].sat - 1] = correction_m[i];
    }
    count = n;
    ionosphere_free_input = ionosphere_free;
    satposs(time, rover, n, &navigation, EPHOPT_BRDC, rs, dts, vare, svh);
    for (int i = 0; i < n; i++) {
        const eph_t *record = seleph(time, rover[i].sat, -1, &navigation);
        if (!record || norm(rs + 6 * i, 3) == 0.0) return 0;
        if (!ionosphere_free) dts[2 * i] -= record->tgd[0];
    }
    return 1;
}

/* The satellite clock each row takes, in observation order. */
void rover_clocks(double *clock_s)
{
    for (int i = 0; i < count; i++) clock_s[i] = dts[2 * i];
}

static int rows_at(const double *x, const double *pos, double elevation_mask, double *v,
                   double *H, double *var, double *azel, int *vsat, int *ns)
{
    double resp[MAXOBS];
    prcopt_t opt = options;
    opt.elmin = elevation_mask;
    memcpy(supplied_rr, x, sizeof(supplied_rr));
    memcpy(supplied_pos, pos, sizeof(supplied_pos));
    supplied = 1;
    int nv = rescode(1, rover, count, rs, dts, vare, svh, &navigation, x, &opt, NULL, v, H,
                     var, azel, vsat, resp, ns);
    supplied = 0;
    return nv;
}

/* `rescode` at the state `x` (NX values) with the geodetic position `pos` of its
 * receiver position and the elevation mask `elevation_mask`. For each satellite,
 * in observation order, `used` is 1 if `rescode` keeps it; a kept satellite has
 * its residual, variance, elevation and the unit line of sight of its design
 * row. Returns the number kept. */
int rover_rows(const double *x, const double *pos, double elevation_mask, int *used,
               double *residual, double *variance, double *elevation, double *los)
{
    double v[MAXOBS + NX], H[NX * (MAXOBS + NX)], var[MAXOBS + NX], azel[2 * MAXOBS];
    int vsat[MAXOBS], ns, row = 0;
    rows_at(x, pos, elevation_mask, v, H, var, azel, vsat, &ns);
    for (int i = 0; i < count; i++) {
        used[i] = vsat[i];
        if (!vsat[i]) continue;
        residual[i] = v[row];
        variance[i] = var[row];
        elevation[i] = azel[2 * i + 1];
        for (int j = 0; j < 3; j++) los[3 * i + j] = -H[j + row * NX];
        row++;
    }
    if (row != ns) abort();
    return ns;
}

/* One `estpos` iteration from `x` (NX values, updated in place) with the
 * geodetic position `pos` of its receiver position: `dx` is the `lsq` step and
 * `step_norm` its `norm`. Returns 0 where `estpos` stops without a step. */
int rover_step(double *x, const double *pos, double *dx, double *step_norm)
{
    double v[MAXOBS + NX], H[NX * (MAXOBS + NX)], var[MAXOBS + NX], azel[2 * MAXOBS];
    double Q[NX * NX], sig;
    int vsat[MAXOBS], ns;
    int nv = rows_at(x, pos, options.elmin, v, H, var, azel, vsat, &ns);
    if (nv < NX) return 0;
    for (int j = 0; j < nv; j++) {
        sig = sqrt(var[j]);
        v[j] /= sig;
        for (int k = 0; k < NX; k++) H[k + j * NX] /= sig;
    }
    if (lsq(H, v, NX, nv, dx, Q)) return 0;
    for (int j = 0; j < NX; j++) x[j] += dx[j];
    *step_norm = norm(dx, NX);
    return 1;
}

int rover_states(void) { return NX; }
