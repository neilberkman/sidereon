#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"
#include "rtklib_bits.h"

static void emit_file(int *first, const char *name, const char *path)
{
    erp_t erp = {0};
    if (!readerp(path, &erp) || erp.n <= 0) {
        fprintf(stderr, "readerp failed on %s\n", path);
        exit(1);
    }

    if (!*first) printf(",\n");
    *first = 0;

    printf("    {\n");
    printf("      \"fixture\": \"%s\",\n", name);
    printf("      \"records\": [\n");
    for (int i = 0; i < erp.n; i++) {
        if (i) printf(",\n");
        printf("        {\"mjd_bits\": ");
        print_bits(erp.data[i].mjd);
        printf(", \"xp_rad_bits\": ");
        print_bits(erp.data[i].xp);
        printf(", \"yp_rad_bits\": ");
        print_bits(erp.data[i].yp);
        printf(", \"xpr_rad_d_bits\": ");
        print_bits(erp.data[i].xpr);
        printf(", \"ypr_rad_d_bits\": ");
        print_bits(erp.data[i].ypr);
        printf(", \"ut1_utc_s_bits\": ");
        print_bits(erp.data[i].ut1_utc);
        printf(", \"lod_s_d_bits\": ");
        print_bits(erp.data[i].lod);
        printf("}");
    }
    printf("\n      ],\n");

    /* Evaluate geterp at 5 points: before first, at first, mid first interval,
       interior 3/4 point, and after last. */
    double first_mjd = erp.data[0].mjd;
    double last_mjd = erp.data[erp.n - 1].mjd;
    double queries_mjd[5];
    int nq = 0;
    queries_mjd[nq++] = first_mjd - 0.5;
    queries_mjd[nq++] = first_mjd;
    if (erp.n >= 2) {
        queries_mjd[nq++] = 0.5 * (erp.data[0].mjd + erp.data[1].mjd);
        queries_mjd[nq++] = erp.data[erp.n - 2].mjd + 0.75 * (erp.data[erp.n - 1].mjd - erp.data[erp.n - 2].mjd);
    }
    queries_mjd[nq++] = last_mjd + 0.25;

    const double ep_j2000[6] = {2000, 1, 1, 12, 0, 0};
    gtime_t t_j2000 = epoch2time(ep_j2000);

    printf("      \"queries\": [\n");
    for (int q = 0; q < nq; q++) {
        gtime_t tutc = timeadd(t_j2000, (queries_mjd[q] - 51544.5) * 86400.0);
        gtime_t tgps = utc2gpst(tutc);
        int week = 0;
        double tow = time2gpst(tgps, &week);
        double erpv[4] = {0};
        if (!geterp(&erp, tgps, erpv)) {
            fprintf(stderr, "geterp failed\n");
            exit(1);
        }
        if (q) printf(",\n");
        printf("        {\"utc_mjd_bits\": ");
        print_bits(queries_mjd[q]);
        printf(", \"gpst_week\": %d, \"gpst_tow_s_bits\": ", week);
        print_bits(tow);
        printf(", \"erpv_bits\": ");
        print_bits_vector(erpv, 4);
        printf("}");
    }
    printf("\n      ]\n");
    printf("    }");

    free(erp.data);
}

int main(int argc, char **argv)
{
    if (argc < 4) {
        fprintf(stderr, "usage: %s <pin> <flags> <fixture_dir>\n", argv[0]);
        return 1;
    }
    const char *pin = argv[1];
    const char *flags = argv[2];
    const char *dir = argv[3];

    const char *files[] = {
        "IGS0OPSFIN_20240350000_07D_01D_ERP.ERP",
        "GFZ0OPSFIN_20240350000_07D_01D_ERP.ERP",
        "COD0OPSFIN_20240350000_01D_01D_ERP.ERP",
        "ESA0OPSFIN_20240350000_07D_01D_ERP.ERP",
        "igs10007.erp"
    };

    printf("{\n");
    printf("  \"_source\": {\n");
    printf("    \"reference\": \"RTKLIB demo5 readerp and geterp\",\n");
    printf("    \"commit\": \"%s\",\n", pin);
    printf("    \"compiler_flags\": \"%s\",\n", flags);
    printf("    \"libm\": \"0.2.16\"\n");
    printf("  },\n");
    printf("  \"files\": [\n");

    int first = 1;
    char path[1024];
    for (size_t i = 0; i < sizeof(files) / sizeof(files[0]); i++) {
        snprintf(path, sizeof(path), "%s/%s", dir, files[i]);
        emit_file(&first, files[i], path);
    }

    printf("\n  ]\n}\n");
    return 0;
}
