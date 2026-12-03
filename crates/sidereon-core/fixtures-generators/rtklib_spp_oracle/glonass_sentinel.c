#include "pntpos.c"
#include "../rtklib_bits.h"

int main(int argc, char **argv)
{
    static nav_t nav;
    obsd_t observation = {0};
    prcopt_t options = prcopt_default;
    double variance;

    if (argc != 2 || !readrnx(argv[1], 1, "", NULL, &nav, NULL)) {
        return 1;
    }
    uniqnav(&nav);
    observation.sat = satno(SYS_GLO, 1);
    observation.code[0] = CODE_L1C;
    observation.P[0] = 24000000.0;
    options.ionoopt = IONOOPT_OFF;

    puts("{");
    puts("  \"provenance\": {" RTKLIB_BUILD_PROVENANCE ",\"rtklib_revision\":\"" ORACLE_RTKLIB_REVISION "\"},");
    printf("  \"corrected_code_bits\": ");
    print_bits(prange(&observation, &nav, &options, &variance));
    puts("\n}");
    return 0;
}
