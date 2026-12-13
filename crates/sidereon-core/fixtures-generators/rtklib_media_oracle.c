/* RTKLIB broadcast ionosphere and troposphere models, one request per line.
 *
 * Every floating-point field is a C99 hexadecimal float; times are an integer
 * count of seconds since 1970-01-01 (gtime_t.time) and a fraction (gtime_t.sec).
 *
 *   ion  time sec lat lon h az el a0 a1 a2 a3 b0 b1 b2 b3
 *        -> [ionmodel, time2gpst]
 *   ion0 time sec lat lon h az el
 *        -> [ionmodel with eight zero coefficients, time2gpst]
 *   nat  sod lat_deg lon_deg az_deg el_deg a0 a1 a2 a3 b0 b1 b2 b3
 *        -> [ionmodel]   position and angles times D2R, gpst2time(0, sod)
 *   geo  time sec rx ry rz sx sy sz a0 a1 a2 a3 b0 b1 b2 b3
 *        -> [lat, lon, h, az, el, ionmodel]   ecef2pos, geodist, satazel
 *   trop lat lon h az el humi
 *        -> [tropmodel]
 *   map  time sec lat lon h az el
 *        -> [tropmapf dry, tropmapf wet, time2doy]
 */
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"
#include "rtklib_bits.h"

#ifdef IERS_MODEL
#error "the Niell mapping (nmf) is compiled only without IERS_MODEL"
#endif

static int read_doubles(double *values, int count)
{
    for (int i = 0; i < count; i++) {
        if (scanf("%la", values + i) != 1) return 0;
    }
    return 1;
}

static int read_time(gtime_t *time)
{
    long long whole;
    if (scanf("%lld", &whole) != 1) return 0;
    time->time = (time_t)whole;
    return scanf("%la", &time->sec) == 1;
}

int main(void)
{
    char command[8];
    while (scanf("%7s", command) == 1) {
        if (!strcmp(command, "ion") || !strcmp(command, "ion0")) {
            gtime_t time;
            double v[13] = {0};
            int week;
            if (!read_time(&time) || !read_doubles(v, !strcmp(command, "ion0") ? 5 : 13)) return 1;
            double tow = time2gpst(time, &week);
            print_bits_vector((double[]){ionmodel(time, v + 5, v, v + 3), tow}, 2);
        } else if (!strcmp(command, "nat")) {
            double v[13], pos[3], azel[2];
            if (!read_doubles(v, 13)) return 1;
            pos[0] = v[1] * D2R;
            pos[1] = v[2] * D2R;
            pos[2] = 0.0;
            azel[0] = v[3] * D2R;
            azel[1] = v[4] * D2R;
            print_bits_vector((double[]){ionmodel(gpst2time(0, v[0]), v + 5, pos, azel)}, 1);
        } else if (!strcmp(command, "geo")) {
            gtime_t time;
            double v[14], pos[3], e[3], azel[2];
            if (!read_time(&time) || !read_doubles(v, 14)) return 1;
            ecef2pos(v, pos);
            if (geodist(v + 3, v, e) <= 0.0) return 1;
            satazel(pos, e, azel);
            print_bits_vector((double[]){pos[0], pos[1], pos[2], azel[0], azel[1],
                                         ionmodel(time, v + 6, pos, azel)}, 6);
        } else if (!strcmp(command, "trop")) {
            gtime_t time = {0};
            double v[6];
            if (!read_doubles(v, 6)) return 1;
            print_bits_vector((double[]){tropmodel(time, v, v + 3, v[5])}, 1);
        } else if (!strcmp(command, "map")) {
            gtime_t time;
            double v[5], wet;
            if (!read_time(&time) || !read_doubles(v, 5)) return 1;
            double dry = tropmapf(time, v, v + 3, &wet);
            print_bits_vector((double[]){dry, wet, time2doy(time)}, 3);
        } else {
            return 1;
        }
        putchar('\n');
    }
    return feof(stdin) ? 0 : 1;
}
