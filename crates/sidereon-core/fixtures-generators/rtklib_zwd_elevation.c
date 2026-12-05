#include "rtklib.h"
#include "rtklib_bits.h"

int main(void)
{
    double satellite[3], receiver[3], geodetic[3], los[3], azel[2];
    int fields;
    while ((fields = scanf("%la %la %la %la %la %la %la %la %la",
                           satellite, satellite + 1, satellite + 2,
                           receiver, receiver + 1, receiver + 2,
                           geodetic, geodetic + 1, geodetic + 2)) == 9) {
        if (geodist(satellite, receiver, los) <= 0.0) return 1;
        satazel(geodetic, los, azel);
        gtime_t epoch = {0};
        print_bits_vector((double[]){azel[1], tropmodel(epoch, geodetic, azel, 0.7)}, 2);
        putchar('\n');
    }
    return fields == EOF ? 0 : 1;
}
