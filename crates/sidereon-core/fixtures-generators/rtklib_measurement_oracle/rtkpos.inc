
void rtk_measurements(const obsd_t *obs, const nav_t *nav,
                      double phase_range, double *out)
{
    const double angles[2] = {0.0, PI / 2}, antenna[NFREQ] = {0};
    double frequencies[NFREQ] = {0}, residual[2 * NFREQ] = {0};
    prcopt_t opt = prcopt_default;
    opt.nf = 2;
    opt.ionoopt = IONOOPT_OFF;
    zdres_sat(1, phase_range, obs, nav, angles, antenna, &opt, residual, frequencies);
    out[0] = residual[2];
    opt.ionoopt = IONOOPT_IFLC;
    memset(residual, 0, sizeof(residual));
    zdres_sat(1, 0.0, obs, nav, angles, antenna, &opt, residual, frequencies);
    out[1] = residual[0];
    out[2] = residual[1];
}
