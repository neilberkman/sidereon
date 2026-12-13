
void ppp_measurements(const obsd_t *obs, const nav_t *nav, double *out)
{
    const double angles[2] = {0.0, PI / 2}, antenna[NFREQ] = {0};
    double l[NFREQ] = {0}, p[NFREQ] = {0};
    prcopt_t opt = prcopt_default;
    opt.nf = 2;
    out[0] = gfmeas(obs, nav);
    out[1] = mwmeas(obs, nav);
    out[2] = measurement_narrow;
    corr_meas(obs, nav, angles, &opt, antenna, antenna, 0.0, l, p, out + 3, out + 4);
}

int ppp_slips(const obsd_t *before, const obsd_t *after, const nav_t *nav,
              double geometry_free_threshold)
{
    static rtk_t rtk;
    ssat_t *satellite = rtk.ssat + after->sat - 1;
    memset(satellite, 0, sizeof(*satellite));
    rtk.opt.nf = 2;
    rtk.opt.thresslip = geometry_free_threshold;
    detslp_gf(&rtk, before, 1, nav);
    detslp_mw(&rtk, before, 1, nav);
    detslp_ll(&rtk, after, 1);
    int reasons = (satellite->slip[0] || satellite->slip[1]) ? 1 : 0;
    satellite->slip[0] = satellite->slip[1] = 0;
    detslp_gf(&rtk, after, 1, nav);
    if (satellite->slip[0]) reasons |= 2;
    satellite->slip[0] = satellite->slip[1] = 0;
    detslp_mw(&rtk, after, 1, nav);
    return reasons | (satellite->slip[0] ? 4 : 0);
}
