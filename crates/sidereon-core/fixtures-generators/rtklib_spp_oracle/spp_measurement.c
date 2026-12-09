/* RTKLIB pntpos.c and rtkcmn.c terms of the single-point measurement model:
 * ecef2pos, geodist, satazel, ionocorr, tropcorr, tropmapf and varerr, for
 * fixtures-generators/spp_reference_model.py. pntpos.c is included so that its
 * static varerr is reachable. */
#include "pntpos.c"

/* RTKLIB `gtime_t` of the epoch `whole_j2000_s` whole seconds and `fraction_s`
 * after 2000-01-01 12:00:00. */
static gtime_t spp_epoch(double whole_j2000_s, double fraction_s)
{
    gtime_t time = epoch2time((const double[]){2000, 1, 1, 12, 0, 0});
    time.time += (time_t)whole_j2000_s;
    time.sec = fraction_s;
    return time;
}

void spp_ecef2pos(const double r[3], double pos[3])
{
    ecef2pos(r, pos);
}

double spp_geodist(const double rs[3], const double rr[3], double e[3])
{
    return geodist(rs, rr, e);
}

double spp_satazel(const double pos[3], const double e[3], double azel[2])
{
    return satazel(pos, e, azel);
}

/* `ionocorr` on the GPS broadcast coefficients, with IONOOPT_BRDC when
 * `corrected` and IONOOPT_OFF otherwise, and the delay and variance converted
 * from FREQL1 to `freq` by the two statements `rescode` applies after it. */
void spp_ionocorr(double whole_j2000_s, double fraction_s, const double ion_gps[8],
                  const double pos[3], const double azel[2], int corrected,
                  double freq, double out[2])
{
    static nav_t nav;
    double dion = 0.0, vion = 0.0;
    memcpy(nav.ion_gps, ion_gps, sizeof(nav.ion_gps));
    ionocorr(spp_epoch(whole_j2000_s, fraction_s), &nav, 1, pos, azel,
             corrected ? IONOOPT_BRDC : IONOOPT_OFF, &dion, &vion);
    dion*=SQR(FREQL1/freq);
    vion*=SQR(SQR(FREQL1/freq));
    out[0] = dion;
    out[1] = vion;
}

/* `tropcorr` with TROPOPT_SAAS when `corrected` and TROPOPT_OFF otherwise. */
void spp_tropcorr(const double pos[3], const double azel[2], int corrected, double out[2])
{
    static nav_t nav;
    tropcorr((gtime_t){0}, &nav, pos, azel, corrected ? TROPOPT_SAAS : TROPOPT_OFF,
             out, out + 1);
}

/* `tropmapf` (the Niell functions without IERS_MODEL): the hydrostatic factor,
 * with the wet factor in `wet`. */
double spp_tropmapf(double whole_j2000_s, double fraction_s, const double pos[3],
                    const double azel[2], double *wet)
{
    return tropmapf(spp_epoch(whole_j2000_s, fraction_s), pos, azel, wet);
}

/* `varerr` with `prcopt_default` and IONOOPT_BRDC, or IONOOPT_IFLC for the
 * ionosphere-free code, for the satellite system named by its RINEX letter. */
double spp_varerr(char system, double el, int ionosphere_free)
{
    prcopt_t opt = prcopt_default;
    obsd_t obs = {{0}};
    int sys;
    switch (system) {
        case 'G': sys = SYS_GPS; break;
        case 'R': sys = SYS_GLO; break;
        case 'E': sys = SYS_GAL; break;
        case 'J': sys = SYS_QZS; break;
        case 'C': sys = SYS_CMP; break;
        case 'I': sys = SYS_IRN; break;
        case 'S': sys = SYS_SBS; break;
        default: return -1.0;
    }
    opt.ionoopt = ionosphere_free ? IONOOPT_IFLC : IONOOPT_BRDC;
    return varerr(&opt, NULL, &obs, el, sys);
}

int showmsg(const char *message, ...) { (void)message; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }
