/* RTKLIB demo5 `rescode` residual of a base station's code observation, for
 * fixtures-generators/generate_reference_station_placement.py. pntpos.c is included
 * so that its static `rescode` is reachable.
 *
 * The receiver is the surveyed base position with a zero clock, no ionosphere or
 * troposphere term and no elevation mask, and the navigation data is empty, so
 * `prange` applies no group delay: the residual is the code less the `geodist`
 * range and the `satposs` clock, the pseudorange correction the base forms. */
#include "pntpos.c"

double rsp_base_residual(int prn, const double base[3], const double rs[6],
                         const double dts[2], double code_m)
{
    obsd_t obs = {0};
    nav_t empty = {0};
    prcopt_t opt = prcopt_default;
    double variance = 0.0, v[NX], h[NX * NX], var[NX], azel[2], resp[1];
    double x[NX] = {base[0], base[1], base[2]};
    int svh = 0, used = 0, n = 0;

    opt.elmin = -PI / 2;
    opt.ionoopt = IONOOPT_OFF;
    opt.tropopt = TROPOPT_OFF;
    obs.sat = satno(SYS_GPS, prn);
    obs.code[0] = CODE_L1C;
    obs.P[0] = code_m;
    rescode(0, &obs, 1, rs, dts, &variance, &svh, &empty, x, &opt, NULL,
            v, h, var, azel, &used, resp, &n);
    if (!used || n != 1) return 0.0;
    return resp[0];
}
