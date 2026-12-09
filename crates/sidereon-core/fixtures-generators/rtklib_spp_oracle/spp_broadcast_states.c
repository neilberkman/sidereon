#include "ephemeris.c"

static nav_t navigation;

int spp_read_navigation(const char *mixed, const char *glonass)
{
    if (readrnx(mixed, 1, "", NULL, &navigation, NULL) <= 0 ||
        readrnx(glonass, 1, "", NULL, &navigation, NULL) <= 0) return 0;
    int kept = 0;
    for (int i = 0; i < navigation.n; i++) {
        const eph_t *record = navigation.eph + i;
        /* RINEX Galileo data sources: I/NAV and unspecified clocks for E1. */
        const int inav = record->code & ((1 << 0) | (1 << 2));
        const int fnav = record->code & (1 << 1);
        const int e5a = record->code & (1 << 8);
        const int e5b = record->code & (1 << 9);
        if (satsys(record->sat, NULL) == SYS_GAL &&
            ((fnav && !inav) || (!!fnav == !!inav && e5a && !e5b))) continue;
        navigation.eph[kept++] = *record;
    }
    navigation.n = kept;
    uniqnav(&navigation);
    return 1;
}

int spp_broadcast_state(const char *id, const double civil[6], double code_m,
                        double state[5])
{
    const int sat = satid2no(id), system = satsys(sat, NULL);
    const gtime_t reception = epoch2time(civil);
    const gtime_t clock_epoch = timeadd(reception, -code_m / CLIGHT);
    double clock;
    if (!ephclk(clock_epoch, reception, sat, &navigation, &clock)) return 0;
    const gtime_t transmission = timeadd(clock_epoch, -clock);
    if (system == SYS_GLO) {
        const geph_t *record = selgeph(reception, sat, -1, &navigation);
        geph2pos(transmission, record, state, state + 3, state + 4);
        return !satexclude(sat, state[4], record->svh, NULL);
    }
    const eph_t *record = seleph(reception, sat, -1, &navigation);
    eph2pos(transmission, record, state, state + 3, state + 4);
    state[3] -= record->tgd[system == SYS_GAL ? 1 : 0];
    return !satexclude(sat, state[4], record->svh, NULL);
}

double spp_troposphere(const double geodetic[3], const double azel[2])
{
    return tropmodel((gtime_t){0}, geodetic, azel, 0.7);
}

/* RTKLIB `ionmodel` at the epoch `whole_j2000_s` whole seconds and `fraction_s`
 * after 2000-01-01 12:00:00. */
double spp_ionosphere(double whole_j2000_s, double fraction_s, const double ion[8],
                      const double geodetic[3], const double azel[2])
{
    gtime_t time = epoch2time((const double[]){2000, 1, 1, 12, 0, 0});
    time.time += (time_t)whole_j2000_s;
    time.sec = fraction_s;
    return ionmodel(time, ion, geodetic, azel);
}

int showmsg(const char *message, ...) { (void)message; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }
