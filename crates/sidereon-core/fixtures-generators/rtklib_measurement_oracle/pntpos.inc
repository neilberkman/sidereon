
double doppler_measurement(const obsd_t *obs, const nav_t *nav)
{
    const double rr[3] = {6378137, 0, 0}, rs[6] = {26560000, 0, 0, 0, 0, 1};
    const double dt[2] = {0}, x[4] = {0}, azel[2] = {0, PI / 2};
    const int valid = 1;
    double v, H[4];
    if (resdop(obs, 1, rs, dt, nav, rr, x, azel, &valid, 0.0, &v, H) != 1) abort();
    return measurement_rate;
}

double base_residual(const obsd_t *obs, const nav_t *nav, const double *base,
                     const double *rs, const double *dt, int if_code)
{
    prcopt_t opt = prcopt_default;
    opt.elmin = -PI / 2;
    opt.ionoopt = if_code ? IONOOPT_IFLC : IONOOPT_OFF;
    opt.tropopt = TROPOPT_OFF;
    double variance = 0.0, v[NX], h[NX * NX], var[NX], azel[2], resp[1];
    double x[NX] = {base[0], base[1], base[2]};
    int svh = 0, used, n;
    rescode(0, obs, 1, rs, dt, &variance, &svh, nav, x, &opt, NULL,
            v, h, var, azel, &used, resp, &n);
    if (!used || n != 1) abort();
    return resp[0];
}
