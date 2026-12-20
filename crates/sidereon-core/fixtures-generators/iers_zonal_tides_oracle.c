#include <inttypes.h>
#include <stdio.h>
#include <string.h>

#include "rtklib_bits.h"

extern void fundarg_(const double *t, double *l, double *lp, double *f, double *d, double *om);
extern void rg_zont2_(const double *t, double *dut, double *dlod, double *domega);
extern void rg_zont2_41_(const double *t, double *dut, double *dlod, double *domega);

int main(int argc, char **argv)
{
    const char *fortran_flags = (argc > 1) ? argv[1] : "";
    const char *c_flags = (argc > 2) ? argv[2] : "";
    const char *link_desc = (argc > 3) ? argv[3] : "";
    const char *rg_zont2_sha256 = (argc > 4) ? argv[4] : "";
    const char *fundarg_sha256 = (argc > 5) ? argv[5] : "";
    const double ts[] = {
        0.07995893223819302,                /* IERS official test case (MJD 54465) */
        0.0,                                /* J2000.0 (MJD 51544.5) */
        (51244.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 1 */
        (51245.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 2 */
        (51246.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 3 */
        (51247.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 4 */
        (51248.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 5 */
        (51249.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 6 */
        (51250.5 - 51544.5) / 36525.0,      /* jpl10007.erp day 7 */
        (60344.5 - 51544.5) / 36525.0,      /* 2024-02-04 12:00 */
        (60350.5 - 51544.5) / 36525.0,      /* 2024-02-10 12:00 */
        (61390.5 - 51544.5) / 36525.0       /* 2026-12-16 12:00 */
    };

    printf("{\n");
    printf("  \"_source\": {\n");
    printf("    \"reference\": \"IERS Conventions (2010) Chapter 8 RG_ZONT2.F (rev 2011-12-20) and FUNDARG.F (rev 2010-02-25)\",\n");
    printf("    \"source_sha256\": {\n");
    printf("      \"RG_ZONT2.F\": \"%s\",\n", rg_zont2_sha256);
    printf("      \"FUNDARG.F\": \"%s\"\n", fundarg_sha256);
    printf("    },\n");
    printf("    \"fortran_flags\": \"%s\",\n", fortran_flags);
    printf("    \"c_flags\": \"%s\",\n", c_flags);
    printf("    \"compiler_flags\": \"%s; %s (%s)\",\n", fortran_flags, c_flags, link_desc);
    printf("    \"libm\": \"0.2.16\"\n");
    printf("  },\n");
    printf("  \"cases\": [\n");

    for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) {
        double t = ts[i];
        double args[5] = {0};
        double z41[3] = {0};
        double z62[3] = {0};
        fundarg_(&t, &args[0], &args[1], &args[2], &args[3], &args[4]);
        rg_zont2_41_(&t, &z41[0], &z41[1], &z41[2]);
        rg_zont2_(&t, &z62[0], &z62[1], &z62[2]);

        if (i) printf(",\n");
        printf("    {\n");
        printf("      \"t_jc_bits\": ");
        print_bits(t);
        printf(",\n      \"fundarg_rad_bits\": ");
        print_bits_vector(args, 5);
        printf(",\n      \"ut1r_41_bits\": ");
        print_bits_vector(z41, 3);
        printf(",\n      \"ut1s_62_bits\": ");
        print_bits_vector(z62, 3);
        printf("\n    }");
    }
    printf("\n  ]\n}\n");
    return 0;
}
