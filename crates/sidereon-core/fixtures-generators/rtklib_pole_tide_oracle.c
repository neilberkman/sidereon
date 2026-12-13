/* RTKLIB demo5 tide_pole at a geocentric latitude and a supplied IERS
 * 2018 mean pole. enu2ecef applies xyz2enu and matmul("TN") as in tidedisp. */
#include "rtklib_bits.h"

static double mean_mas[2];
#include "tides_with_mean.c"

static const double stations[][3] = {
    {4331299.584071246, 567537.7070320231, 4633133.9645206}, /* ZIM2 */
    {4517590.9, 837910.5, 4402330.5},
    {1130773.0, -4831253.0, 3994200.0},
    {-2409600.0, 5384500.0, 2407800.0},
    {3183000.0, 1421000.0, -5322000.0},
    {6378137.0, 0.0, 0.0},
    {-0.25, -0.5, -6356752.0},
    {1e-200, 0.0, 6356752.0},
    {1.0, 0.0, 1.0},
};

/* Linear secular pole in mas for Julian years from 2000-01-01 12h UTC.
 * ZIM2 polar motion from IERS Bulletin A, MJD 61173. */
static const struct epoch {
    int year, month, day;
    double hour, xp, yp;
} epochs[] = {
    {2000, 1, 1, 12, 0.13, -0.24},
    {2003, 7, 1, 6, 0.10, 0.25},
    {2026, 5, 13, 12.5, 0.169051, 0.411760},
    {2031, 11, 20, 18.25, -0.05, 0.55},
};

int main(int argc, char **argv)
{
    if (argc != 3) return 1;
    printf("{\n \"generator\":\"fixtures-generators/generate_rtklib_pole_tide.sh\",\n"
           " \"rtklib\":\"rtklibexplorer/RTKLIB demo5 %s\",\n"
           " \"compiler_flags\":\"%s\",\n \"libm\":\"0.2.16\",\n"
           " \"functions\":[\"iers_secular_pole\",\"tide_pole\",\"enu2ecef\"],\n \"epochs\":[\n", argv[1], argv[2]);
    for (size_t i = 0; i < sizeof(epochs) / sizeof(*epochs); ++i) {
        const struct epoch *e = &epochs[i];
        /* Supply the elapsed UTC days since noon on 2000-01-01 to the
         * demo5 secular model, whose own origin is J2000.0 in GPST. */
        const double utc0[] = {2000, 1, 1, 12, 0, 0};
        const double gpst0[] = {2000, 1, 1, 11, 59, 8.816};
        const double date[] = {e->year, e->month, e->day, 0, 0, 0};
        const double elapsed = timediff(epoch2time(date), epoch2time(utc0)) + e->hour * 3600;
        const gtime_t epoch = gpst2utc(timeadd(epoch2time(gpst0), elapsed));
        iers_secular_pole(epoch, &mean_mas[0], &mean_mas[1]);
        const double erpv[5] = {e->xp * AS2R, e->yp * AS2R};
        printf("%s  {\"date\":[%d,%d,%d],\"hour\":%g,\"polar_arcsec\":[%.17g,%.17g],"
               "\"mean_mas\":[%.17g,%.17g],\"stations\":[\n", i ? ",\n" : "",
               e->year, e->month, e->day, e->hour, e->xp, e->yp, mean_mas[0], mean_mas[1]);
        for (size_t j = 0; j < sizeof(stations) / sizeof(*stations); ++j) {
            const double *r = stations[j];
            const double pos[3] = {atan2(r[2], norm(r, 2)), atan2(r[1], r[0]), 0};
            double denu[3], dr[3];
            tide_pole((gtime_t){0}, pos, erpv, denu);
            enu2ecef(pos, denu, dr);
            printf("%s   {\"ecef_m\":[%.17g,%.17g,%.17g],\"displacement_bits\":",
                   j ? ",\n" : "", r[0], r[1], r[2]);
            print_bits_vector(dr, 3);
            putchar('}');
        }
        printf("\n  ]}");
    }
    puts("\n ]\n}");
    return ferror(stdout);
}
