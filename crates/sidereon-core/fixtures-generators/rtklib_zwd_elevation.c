#include <stdio.h>
#include "rtklib.h"

int main(void)
{
    double satellite[3], receiver[3], geodetic[3], los[3];
    int fields;
    while ((fields = scanf("%la %la %la %la %la %la %la %la %la",
                           satellite, satellite + 1, satellite + 2,
                           receiver, receiver + 1, receiver + 2,
                           geodetic, geodetic + 1, geodetic + 2)) == 9) {
        if (geodist(satellite, receiver, los) <= 0.0) return 1;
        printf("%a\n", satazel(geodetic, los, NULL));
    }
    return fields == EOF ? 0 : 1;
}
