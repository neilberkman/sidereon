/* Product clock for the transmit epoch, precise clock for the range. */
#include "preceph.c"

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
