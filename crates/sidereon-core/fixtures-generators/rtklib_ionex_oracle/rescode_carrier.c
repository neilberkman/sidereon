/*
 * Appended by generate.sh to the copy of pntpos.c that records the operation
 * `dion*=SQR(FREQL1/freq)`, where the static `rescode` is in scope.
 *
 * `rescode_carrier` calls `rescode` at iteration 1 on one GPS observation of
 * `code`, from a satellite at the zenith of a receiver on the equator, with no
 * ionosphere or troposphere model selected. `rescode` reaches `ionocorr`,
 * gives the observation the carrier `sat2freq` names for its code, and then
 * scales the L1 delay. The recording call before that operation gives `dion`
 * the L1 delay the oracle supplies and records it and `freq`; the call after
 * it records the scaled `dion`. Returns the number of residual rows.
 */
extern int rescode_carrier(gtime_t time, uint8_t code)
{
    static nav_t nav;
    obsd_t obs = {{0}};
    prcopt_t opt = prcopt_default;
    double rs[6] = {0}, dts[2] = {0}, vare[1] = {0}, x[NX] = {0};
    double v[1 + NX], H[(1 + NX) * NX], var[1 + NX], azel[2], resp[1];
    int svh[1] = {0}, vsat[1] = {0}, ns = 0;

    obs.time = time;
    obs.sat = satno(SYS_GPS, 1);
    obs.code[0] = code;
    obs.P[0] = 2.0e7;
    x[0] = RE_WGS84;
    rs[0] = RE_WGS84 + 2.0e7;
    opt.navsys = SYS_GPS;
    opt.ionoopt = IONOOPT_OFF;
    opt.tropopt = TROPOPT_OFF;
    return rescode(1, &obs, 1, rs, dts, vare, svh, &nav, x, &opt, NULL, v, H, var, azel,
                   vsat, resp, &ns);
}
