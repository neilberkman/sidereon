/* RTKLIB demo5 `satposs` placement of single-frequency GPS code observations for
 * fixtures-generators/generate_reference_station_placement.py. ephemeris.c is
 * included so that its static `ephclk` is reachable.
 *
 * `rsp_satposs` calls the unmodified `satposs` for one observation and reports the
 * epochs it queries: the clock epoch `timeadd(t_rx, -P / CLIGHT)`, the `ephclk`
 * clock read there with the record selected at `t_rx`, and the transmission epoch
 * `timeadd(clock_epoch, -clock)`. A `satpos` call at that transmission epoch must
 * return the `satposs` state bit for bit, which shows that these are the epochs
 * `satposs` queried. */
#include "ephemeris.c"

static nav_t navigation;

int rsp_read_navigation(const char *path)
{
    if (readrnx(path, 1, "", NULL, &navigation, NULL) <= 0) return 0;
    uniqnav(&navigation);
    return navigation.n;
}

static gtime_t rsp_j2000(void)
{
    return epoch2time((const double[]){2000, 1, 1, 12, 0, 0});
}

static void rsp_split(gtime_t time, double *whole, double *fraction)
{
    *whole = (double)(time.time - rsp_j2000().time);
    *fraction = time.sec;
}

/* `out`: clock epoch (whole J2000 seconds, fraction), `ephclk` clock, transmission
 * epoch (whole J2000 seconds, fraction), `rs[6]`, `dts[2]`, `var` and `svh`.
 * Returns 1, 0 where `satposs` places no state, and -1 where `satpos` at the
 * reported transmission epoch disagrees with `satposs`. */
int rsp_satposs(int prn, double receive_whole_s, double receive_fraction_s, double code_m,
                double out[16])
{
    obsd_t obs = {0};
    gtime_t clock_epoch, transmit;
    double placing, rs[6], dts[2], var, check_rs[6], check_dts[2], check_var;
    int svh, check_svh;

    obs.time = rsp_j2000();
    obs.time.time += (time_t)receive_whole_s;
    obs.time.sec = receive_fraction_s;
    obs.sat = satno(SYS_GPS, prn);
    obs.code[0] = CODE_L1C;
    obs.P[0] = code_m;

    satposs(obs.time, &obs, 1, &navigation, EPHOPT_BRDC, rs, dts, &var, &svh);
    if (norm(rs, 3) == 0.0) return 0;

    clock_epoch = timeadd(obs.time, -code_m / CLIGHT);
    if (!ephclk(clock_epoch, obs.time, obs.sat, &navigation, &placing)) return 0;
    transmit = timeadd(clock_epoch, -placing);
    if (!satpos(transmit, obs.time, obs.sat, EPHOPT_BRDC, &navigation, check_rs, check_dts,
                &check_var, &check_svh)) return -1;
    if (memcmp(rs, check_rs, sizeof(rs)) || memcmp(dts, check_dts, sizeof(dts)) ||
        memcmp(&var, &check_var, sizeof(var)) || svh != check_svh) return -1;

    rsp_split(clock_epoch, out, out + 1);
    out[2] = placing;
    rsp_split(transmit, out + 3, out + 4);
    memcpy(out + 5, rs, sizeof(rs));
    memcpy(out + 11, dts, sizeof(dts));
    out[13] = var;
    out[14] = svh;
    out[15] = 0.0;
    return 1;
}

int showmsg(const char *message, ...) { (void)message; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }
