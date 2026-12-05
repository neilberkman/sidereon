#include "rtklib.h"
#include "rtklib_bits.h"

/* epoch2time() accepts 1970 through 2099. A January 2100 epoch is reached by
   adding its offset to the last second of 2099; time2epoch() and utc2gpst()
   handle that time. */
static gtime_t utc_time(const double *epoch)
{
    const double last_second[] = {2099, 12, 31, 23, 59, 59};
    if (epoch[0] <= 2099) return epoch2time(epoch);
    if (epoch[0] != 2100 || epoch[1] != 1) exit(1);
    double offset = ((epoch[2] - 1) * 24 + epoch[3]) * 3600 + epoch[4] * 60 + epoch[5];
    return timeadd(epoch2time(last_second), 1 + offset);
}

int main(int argc, char **argv)
{
    double odisp[2][11][3], receiver[] = {4331299.584071246, 567537.7070320231, 4633133.9645206};
    /* Consecutive rows must be more than 1 ms apart to refresh HARDISP's argument cache. */
    const double epochs[][6] = {
        {2026, 5, 13, 0, 30, 0},
        {2026, 5, 13, 6, 0, 0},
        {2026, 5, 13, 12, 30, 0},
        {2026, 5, 13, 18, 0, 0},
        {2026, 5, 13, 12, 34, 56.123456789},
        {2016, 12, 31, 23, 59, 0x1.dffffffffffffp+5},
        {2026, 12, 31, 23, 59, 59.875},
        {2017, 1, 1, 0, 0, 0},
        {2027, 1, 1, 0, 0, 0.25},
        /* The argument cache starts at 1970-01-01T00:00:00, so this row must
           not come first. */
        {1970, 1, 1, 0, 0, 0},
        {2099, 12, 31, 23, 59, 59},
        {2100, 1, 1, 0, 0, 0},
    };
    if (argc != 2 || !readblq(argv[1], "ZIM2", odisp)) return 1;

    printf("{\"provenance\":{\"revision\":\"75a2e56275485b21a67bd35bc94bbeb8936e1a74\","
           "\"generator\":\"fixtures-generators/generate_rtklib_dops_and_ocean_loading.sh\","
           RTKLIB_BUILD_PROVENANCE "},\"receiver_ecef_m_bits\":");
    print_bits_vector(receiver, 3);
    printf(",\"cases\":[");
    for (size_t i = 0; i < sizeof(epochs) / sizeof(epochs[0]); i++) {
        double displacement[3];
        const double *epoch = epochs[i];
        tidedisp(utc_time(epoch), receiver, 2, NULL, odisp, displacement);
        printf("%s{\"date\":[%.0f,%.0f,%.0f],\"hour\":%.0f,\"minute\":%.0f,\"second_bits\":",
               i ? "," : "", epoch[0], epoch[1], epoch[2], epoch[3], epoch[4]);
        print_bits(epoch[5]);
        printf(",\"displacement_ecef_m_bits\":");
        print_bits_vector(displacement, 3);
        putchar('}');
    }
    puts("]}");
    return 0;
}
