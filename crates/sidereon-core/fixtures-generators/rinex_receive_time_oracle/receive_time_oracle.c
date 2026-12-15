/*
 * Receive-time conversions for RINEX single-point assembly, from the reference
 * implementations themselves.
 *
 * Each case is one receive instant labelled in an observation time scale. A UTC
 * label goes to TAI through ERFA 2.0.1 eraDtf2d and eraUtctai, and the TAI label
 * eraD2dtf (9 decimals) gives it goes to GPS time through RTKLIB demo5 epoch2time
 * and timeadd(-19). A TAI label takes the same last step. A GPS label is RTKLIB
 * epoch2time, and a BDT label RTKLIB bdt2gpst of it. On the GPS epoch:
 *
 *   gps_j2000_s   timediff(t, epoch2time(2000-01-01 12:00:00))
 *   gps_sod_s     ep[3] * 3600 + ep[4] * 60 + ep[5] from time2epoch
 *   gps_doy       time2doy
 *   gps_tow_s     time2gpst
 *   bdt_j2000_s   timediff(gpst2bdt(t), J2000)
 *   utc_j2000_s   the UTC label of t: TAI = timeadd(t, 19), its label through
 *                 eraDtf2d("TAI"), eraTaiutc and eraD2dtf("UTC", 9), then
 *                 timediff(epoch2time(label), J2000)
 *   glo_j2000_s   that UTC epoch moved by timeadd(.., 10800)
 *
 * Every value is the bit pattern of a binary64, as 16 hex digits.
 */
#include <stdio.h>
#include <string.h>

#include "rtklib.h"

int eraDtf2d(const char *scale, int iy, int im, int id, int ihr, int imn, double sec,
             double *d1, double *d2);
int eraUtctai(double utc1, double utc2, double *tai1, double *tai2);
int eraTaiutc(double tai1, double tai2, double *utc1, double *utc2);
int eraD2dtf(const char *scale, int ndp, double d1, double d2, int *iy, int *im, int *id,
             int ihmsf[4]);

typedef struct {
    const char *scale;
    int year, month, day, hour, minute;
    double second;
} receive_case;

static const receive_case CASES[] = {
    {"GPS", 2017, 1, 1, 0, 0, 18.0},
    {"UTC", 2017, 1, 1, 0, 0, 0.0},
    {"BDT", 2017, 1, 1, 0, 0, 4.0},
    {"TAI", 2017, 1, 1, 0, 0, 37.0},
    {"GPS", 2016, 12, 31, 23, 59, 59.75},
    {"UTC", 2016, 12, 31, 23, 59, 42.75},
    {"BDT", 2016, 12, 31, 23, 59, 45.75},
    {"GPS", 2017, 1, 1, 0, 0, 0.25},
    {"UTC", 2016, 12, 31, 23, 59, 43.25},
    {"BDT", 2016, 12, 31, 23, 59, 46.25},
    {"GPS", 2017, 1, 1, 0, 0, 0.1234567},
    {"BDT", 2016, 12, 31, 23, 59, 46.1234567},
    {"GPS", 2017, 1, 1, 0, 0, 17.5},
    {"UTC", 2016, 12, 31, 23, 59, 60.5},
    {"BDT", 2017, 1, 1, 0, 0, 3.5},
    /* The 1981-06-30 leap second, where TAI - UTC was 19 s, so UTC and GPS
     * time agree on either side of it. */
    {"GPS", 1981, 7, 1, 0, 0, 0.5},
    {"UTC", 1981, 6, 30, 23, 59, 60.5},
    {"BDT", 1981, 6, 30, 23, 59, 46.5},
    {"TAI", 1981, 7, 1, 0, 0, 19.5},
};

static unsigned long long bits(double value)
{
    unsigned long long out;
    memcpy(&out, &value, sizeof out);
    return out;
}

static int fail(const char *what, int status)
{
    fprintf(stderr, "%s returned %d\n", what, status);
    return 1;
}

/* An ERFA two-part date as a calendar label, seconds read from 9 decimals. */
static int label_of(const char *scale, double d1, double d2, double ep[6])
{
    int iy, im, id, ihmsf[4];
    int status = eraD2dtf(scale, 9, d1, d2, &iy, &im, &id, ihmsf);
    if (status != 0) {
        return fail("eraD2dtf", status);
    }
    ep[0] = iy;
    ep[1] = im;
    ep[2] = id;
    ep[3] = ihmsf[0];
    ep[4] = ihmsf[1];
    ep[5] = ihmsf[2] + ihmsf[3] / 1e9;
    return 0;
}

static int gps_epoch(const receive_case *c, gtime_t *out)
{
    double ep[6] = {c->year, c->month, c->day, c->hour, c->minute, c->second};
    if (strcmp(c->scale, "GPS") == 0) {
        *out = epoch2time(ep);
        return 0;
    }
    if (strcmp(c->scale, "BDT") == 0) {
        *out = bdt2gpst(epoch2time(ep));
        return 0;
    }
    double tai_label[6];
    memcpy(tai_label, ep, sizeof tai_label);
    if (strcmp(c->scale, "UTC") == 0) {
        double u1, u2, a1, a2;
        int status =
            eraDtf2d("UTC", c->year, c->month, c->day, c->hour, c->minute, c->second, &u1, &u2);
        if (status != 0) {
            return fail("eraDtf2d", status);
        }
        status = eraUtctai(u1, u2, &a1, &a2);
        if (status != 0) {
            return fail("eraUtctai", status);
        }
        if (label_of("TAI", a1, a2, tai_label) != 0) {
            return 1;
        }
    } else if (strcmp(c->scale, "TAI") != 0) {
        return fail(c->scale, -1);
    }
    *out = timeadd(epoch2time(tai_label), -19.0);
    return 0;
}

static int utc_epoch(gtime_t gps, gtime_t *out)
{
    double tai_label[6], utc_label[6], a1, a2, u1, u2;
    time2epoch(timeadd(gps, 19.0), tai_label);
    int status = eraDtf2d("TAI", (int)tai_label[0], (int)tai_label[1], (int)tai_label[2],
                          (int)tai_label[3], (int)tai_label[4], tai_label[5], &a1, &a2);
    if (status != 0) {
        return fail("eraDtf2d", status);
    }
    status = eraTaiutc(a1, a2, &u1, &u2);
    if (status != 0) {
        return fail("eraTaiutc", status);
    }
    if (label_of("UTC", u1, u2, utc_label) != 0) {
        return 1;
    }
    *out = epoch2time(utc_label);
    return 0;
}

int main(void)
{
    const double j2000_ep[6] = {2000, 1, 1, 12, 0, 0};
    const gtime_t j2000 = epoch2time(j2000_ep);
    const size_t count = sizeof CASES / sizeof CASES[0];
    printf("[\n");
    for (size_t i = 0; i < count; i++) {
        const receive_case *c = &CASES[i];
        gtime_t gps, utc;
        double ep[6];
        int week;
        if (gps_epoch(c, &gps) != 0 || utc_epoch(gps, &utc) != 0) {
            return 1;
        }
        time2epoch(gps, ep);
        printf("{\"scale\":\"%s\",\"label\":[%d,%d,%d,%d,%d],\"second\":\"%016llx\",",
               c->scale, c->year, c->month, c->day, c->hour, c->minute, bits(c->second));
        printf("\"gps_j2000_s\":\"%016llx\",", bits(timediff(gps, j2000)));
        printf("\"gps_sod_s\":\"%016llx\",", bits(ep[3] * 3600.0 + ep[4] * 60.0 + ep[5]));
        printf("\"gps_doy\":\"%016llx\",", bits(time2doy(gps)));
        printf("\"gps_tow_s\":\"%016llx\",", bits(time2gpst(gps, &week)));
        printf("\"bdt_j2000_s\":\"%016llx\",", bits(timediff(gpst2bdt(gps), j2000)));
        printf("\"utc_j2000_s\":\"%016llx\",", bits(timediff(utc, j2000)));
        printf("\"glo_j2000_s\":\"%016llx\"}%s\n", bits(timediff(timeadd(utc, 10800.0), j2000)),
               i + 1 < count ? "," : "");
    }
    printf("]\n");
    return 0;
}
