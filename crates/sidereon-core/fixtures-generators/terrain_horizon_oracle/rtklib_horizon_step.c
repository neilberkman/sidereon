/* RTKLIB demo5 horizon-mask geometry oracle.
 *
 * Subcommands:
 *   station-geodetic LAT_RAD_HEX LON_RAD_HEX HEIGHT_M_HEX ANTENNA_M_HEX
 *     -> prints observer ECEF (3 hex floats) and ecef2pos geodetic (3 hex floats)
 *   station-itrf X_HEX Y_HEX Z_HEX ANTENNA_M_HEX
 *     -> prints observer ECEF (3 hex floats) and ecef2pos geodetic (3 hex floats)
 *   sample-points OBS_X OBS_Y OBS_Z AZ_DEG_HEX RANGE_M_HEX...
 *     -> for each range, computes pt = obs + range * (sin(az)*E + cos(az)*N)
 *        using RTKLIB ecef2pos/xyz2enu, then RTKLIB ecef2pos(pt), and prints:
 *        LAT_RAD LON_RAD LAT_DEG LON_DEG
 *   elevation OBS_X OBS_Y OBS_Z LAT_RAD LON_RAD ELLIPSOIDAL_H_M
 *     -> computes surface = RTKLIB pos2ecef([lat, lon, h]),
 *        range = RTKLIB norm(surface - obs, 3),
 *        los = (surface - obs) / range,
 *        azel = RTKLIB satazel(ecef2pos(obs), los),
 *        and prints: RANGE_M AZ_RAD EL_RAD
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rtklib.h"

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static double parse_d(const char *s) {
    return strtod(s, NULL);
}

static void observer_from_itrf(const double base[3], double ant_h, double obs[3]) {
    double pos[3], E[9];
    ecef2pos(base, pos);
    if (ant_h == 0.0) {
        obs[0] = base[0];
        obs[1] = base[1];
        obs[2] = base[2];
        return;
    }
    xyz2enu(pos, E);
    /* Up is row 2 of column-major E: E[2], E[5], E[8]. */
    obs[0] = base[0] + ant_h * E[2];
    obs[1] = base[1] + ant_h * E[5];
    obs[2] = base[2] + ant_h * E[8];
}

int main(int argc, char **argv) {
    if (argc < 2) return 1;

    if (strcmp(argv[1], "station-geodetic") == 0 && argc == 6) {
        double pos[3] = { parse_d(argv[2]), parse_d(argv[3]), parse_d(argv[4]) + parse_d(argv[5]) };
        double obs[3], obs_pos[3];
        pos2ecef(pos, obs);
        ecef2pos(obs, obs_pos);
        printf("%a %a %a %a %a %a\n", obs[0], obs[1], obs[2], obs_pos[0], obs_pos[1], obs_pos[2]);
        return 0;
    }

    if (strcmp(argv[1], "station-itrf") == 0 && argc == 6) {
        double base[3] = { parse_d(argv[2]), parse_d(argv[3]), parse_d(argv[4]) };
        double ant_h = parse_d(argv[5]);
        double obs[3], obs_pos[3];
        observer_from_itrf(base, ant_h, obs);
        ecef2pos(obs, obs_pos);
        printf("%a %a %a %a %a %a\n", obs[0], obs[1], obs[2], obs_pos[0], obs_pos[1], obs_pos[2]);
        return 0;
    }

    if (strcmp(argv[1], "sample-points") == 0 && argc >= 7) {
        double obs[3] = { parse_d(argv[2]), parse_d(argv[3]), parse_d(argv[4]) };
        double az_deg = parse_d(argv[5]);
        double obs_pos[3], E[9];
        ecef2pos(obs, obs_pos);
        xyz2enu(obs_pos, E);
        double east[3]  = { E[0], E[3], E[6] };
        double north[3] = { E[1], E[4], E[7] };
        double az_rad = az_deg * D2R;
        double sin_az = sin(az_rad);
        double cos_az = cos(az_rad);
        double dir[3] = {
            sin_az * east[0] + cos_az * north[0],
            sin_az * east[1] + cos_az * north[1],
            sin_az * east[2] + cos_az * north[2]
        };
        for (int i = 6; i < argc; i++) {
            double range = parse_d(argv[i]);
            double pt[3] = {
                obs[0] + range * dir[0],
                obs[1] + range * dir[1],
                obs[2] + range * dir[2]
            };
            double geo[3];
            ecef2pos(pt, geo);
            printf("%a %a %a %a\n", geo[0], geo[1], geo[0] * R2D, geo[1] * R2D);
        }
        return 0;
    }

    if (strcmp(argv[1], "elevation") == 0 && argc == 8) {
        double obs[3] = { parse_d(argv[2]), parse_d(argv[3]), parse_d(argv[4]) };
        double sample[3] = { parse_d(argv[5]), parse_d(argv[6]), parse_d(argv[7]) };
        double obs_pos[3], surface[3], delta[3], los[3], azel[2];
        ecef2pos(obs, obs_pos);
        pos2ecef(sample, surface);
        for (int j = 0; j < 3; j++) delta[j] = surface[j] - obs[j];
        double range = norm(delta, 3);
        for (int j = 0; j < 3; j++) los[j] = delta[j] / range;
        satazel(obs_pos, los, azel);
        printf("%a %a %a\n", range, azel[0], azel[1]);
        return 0;
    }

    return 1;
}
