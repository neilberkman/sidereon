/* SP3 states for the trace model and transmit-time placement for static fits. */
#include "preceph.c"

void *spp_sp3_open(const char *path)
{
    nav_t *navigation = calloc(1, sizeof(*navigation));
    if (!navigation) return NULL;
    readsp3(path, navigation, 0);
    if (navigation->ne) return navigation;
    freenav(navigation, 0xFF);
    free(navigation);
    return NULL;
}

void spp_sp3_close(void *source)
{
    freenav(source, 0xFF);
    free(source);
}

int spp_sp3_state(const void *source, const char *satellite,
                  double whole_s, double fraction_s, double state[4])
{
    int sat = satid2no(satellite);
    if (!sat) return 0;
    gtime_t time = epoch2time((const double[]){2000, 1, 1, 12, 0, 0});
    time.time += (time_t)whole_s;
    time.sec = fraction_s;
    return pephpos(time, sat, source, state, state + 3, NULL, NULL) && state[3] != 0.0;
}

static nav_t product;

int spp_read_sp3(const char *path)
{
    readsp3(path, &product, 0);
    return product.ne;
}

int spp_precise_state(int prn, double receive_s, double code_m, double out[5])
{
    int sat = satno(SYS_GPS, prn);
    gtime_t origin = epoch2time((double[]){2000, 1, 1, 12, 0, 0});
    gtime_t epoch = timeadd(timeadd(origin, receive_s), -code_m / CLIGHT);
    double rs[6], clock[2], bias;
    if (!pephpos(epoch, sat, &product, rs, &bias, NULL, NULL) || !bias) return 0;
    if (!peph2pos(timeadd(epoch, -bias), sat, &product, 0, rs, clock, out + 4)) return 0;
    memcpy(out, rs, 3 * sizeof(double));
    out[3] = clock[0];
    return 1;
}
