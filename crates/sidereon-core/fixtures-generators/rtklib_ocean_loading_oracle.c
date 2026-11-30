#include "rtklib.h"
#include "rtklib_bits.h"

int main(int argc, char **argv)
{
    double odisp[2][11][3], receiver[] = {4331299.584071246, 567537.7070320231, 4633133.9645206};
    const double hours[] = {0.5, 6.0, 12.5, 18.0};
    if (argc != 2 || !readblq(argv[1], "ZIM2", odisp)) return 1;

    printf("{\"provenance\":{\"revision\":\"75a2e56275485b21a67bd35bc94bbeb8936e1a74\","
           "\"generator\":\"fixtures-generators/generate_rtklib_dops_and_ocean_loading.sh\","
           RTKLIB_BUILD_PROVENANCE "},\"receiver_ecef_m_bits\":");
    print_bits_vector(receiver, 3);
    printf(",\"cases\":[");
    for (int i = 0; i < 4; i++) {
        double displacement[3], hour = hours[i];
        const double epoch[] = {2026, 5, 13, floor(hour), (hour - floor(hour)) * 60, 0};
        tidedisp(epoch2time(epoch), receiver, 2, NULL, odisp, displacement);
        printf("%s{\"fractional_hour_bits\":", i ? "," : "");
        print_bits(hour);
        printf(",\"displacement_ecef_m_bits\":");
        print_bits_vector(displacement, 3);
        putchar('}');
    }
    puts("]}");
    return 0;
}
