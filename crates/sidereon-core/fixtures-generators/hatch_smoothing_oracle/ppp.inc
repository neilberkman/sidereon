
/* Ionosphere-free code and phase of one GPS L1/L2 observation as PPP forms
 * them: no antenna, phase wind-up or code-bias correction. */
void hatch_ionosphere_free(const obsd_t *obs, const nav_t *nav, double *code,
                           double *phase)
{
    const double angles[2] = {0.0, PI / 2}, antenna[NFREQ] = {0};
    double l[NFREQ] = {0}, p[NFREQ] = {0};
    prcopt_t opt = prcopt_default;
    opt.nf = 2;
    corr_meas(obs, nav, angles, &opt, antenna, antenna, 0.0, l, p, phase, code);
}
