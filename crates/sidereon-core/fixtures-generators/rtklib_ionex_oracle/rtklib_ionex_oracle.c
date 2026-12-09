/*
 * RTKLIB TEC-grid ionosphere oracle.
 *
 * Reads committed IONEX products with RTKLIB `readtec` and evaluates `iontec`
 * (option 0: earth-fixed single layer) over a grid of receivers, look
 * directions and epochs. The receivers sit on the base sphere (height 0 m).
 *
 * RTKLIB reads each UT map epoch with `epoch2time` and compares it with the
 * query as GPST. The query passed to `iontec` is the UTC label of the instant,
 * which is the GPST query shifted by GPST minus UTC, so each map applies at
 * the instant its UT epoch states. Each case records the UTC and GPST J2000
 * seconds of the instant and its nanoseconds.
 *
 * The harness compiles `ionex.c` into this translation unit with four
 * recording calls added (see generate.sh): the cell and fractions `interptec`
 * forms, whether it takes its bilinear branch, the per-map delays `iontec`
 * forms and its temporal weight. It reaches the static `iondelay` for the
 * delay of a single map, which `iontec` returns at a map's epoch when a later
 * map exists. Delays on L2 and L5 are the L1 delay scaled as `rescode` in
 * pntpos.c scales it: `dion*=SQR(FREQL1/freq)`.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"

#define MAX_CALLS 4

static int interptec_calls;
static int cell_index[MAX_CALLS][2];
static double cell_fraction[MAX_CALLS][2];
static int cell_bilinear[MAX_CALLS];
static int map_stat[2];
static double map_delay[2];
static int maps_recorded;
static int weight_map;
static double weight_value;
static int weight_recorded;

static void reset_records(void)
{
    interptec_calls = 0;
    maps_recorded = 0;
    weight_recorded = 0;
}

static void record_interptec_cell(int i, int j, double a, double b)
{
    if (interptec_calls < MAX_CALLS) {
        cell_index[interptec_calls][0] = i;
        cell_index[interptec_calls][1] = j;
        cell_fraction[interptec_calls][0] = a;
        cell_fraction[interptec_calls][1] = b;
        cell_bilinear[interptec_calls] = 0;
    }
    interptec_calls++;
}

static void record_interptec_bilinear(void)
{
    if (interptec_calls >= 1 && interptec_calls <= MAX_CALLS) {
        cell_bilinear[interptec_calls - 1] = 1;
    }
}

static void record_iontec_maps(const int *stat, const double *dels)
{
    map_stat[0] = stat[0];
    map_stat[1] = stat[1];
    map_delay[0] = dels[0];
    map_delay[1] = dels[1];
    maps_recorded = 1;
}

static void record_iontec_weight(int earlier, double a)
{
    weight_map = earlier;
    weight_value = a;
    weight_recorded = 1;
}

#include "ionex_recorded.c"
#include "../rtklib_bits.h"

typedef struct {
    double lat_deg, lon_deg;
} receiver_t;

typedef struct {
    double az_deg, el_deg;
} look_t;

typedef struct {
    long offset_s;
    long nanos;
} epoch_t;

typedef struct {
    const char *name;
    const receiver_t *receivers;
    int nreceivers;
    const look_t *looks;
    int nlooks;
    const epoch_t *epochs;
    int nepochs;
    const epoch_t *outside;
    int noutside;
} product_t;

#define COUNT(array) ((int)(sizeof(array) / sizeof((array)[0])))

/* Pierce points within a degree or a few of the receiver, and farther. */
static const look_t near_looks[] = {
    {0.0, 90.0}, {0.0, 80.0}, {90.0, 80.0}, {180.0, 80.0}, {270.0, 80.0},
    {45.0, 65.0}, {225.0, 65.0}, {135.0, 50.0}, {315.0, 35.0}, {200.0, 20.0},
};

/* Global grids add low lines of sight, which carry polar receivers' pierce
 * points across the pole. */
static const look_t global_looks[] = {
    {0.0, 90.0}, {0.0, 80.0}, {90.0, 80.0}, {180.0, 80.0}, {270.0, 80.0},
    {45.0, 65.0}, {225.0, 65.0}, {135.0, 50.0}, {315.0, 35.0}, {200.0, 20.0},
    {0.0, 5.0}, {180.0, 5.0}, {10.0, 8.0}, {350.0, 12.0}, {170.0, 3.0},
    {30.0, 2.0},
};

/* Bands two or three nodes wide about the equator: a node, the last row, the
 * antimeridian from either side, and cell interiors. */
static const receiver_t band_receivers[] = {
    {0.0, 0.0}, {1.25, -179.9}, {-1.0, 180.0}, {0.4, -180.0},
    {2.0, 37.3}, {-2.5, 101.25}, {0.0, 179.99},
};

static const receiver_t igs_receivers[] = {
    {0.0, 0.0}, {1.25, -179.9}, {-5.0, 101.25}, {4.0, 179.99}, {2.0, 37.3},
};

static const receiver_t uqrg_receivers[] = {
    {0.0, 0.0}, {-1.0, 180.0}, {-2.5, 101.25}, {2.0, 37.3},
};

static const receiver_t emr_receivers[] = {
    {0.0, 0.0}, {1.25, -179.9}, {-2.5, 101.25}, {6.3, 179.99},
    /* The node at 10 N 145 E is non-available in map 2: on it, on the row
     * beside it, on the column below it, inside its cell, and on the cell's
     * far node. */
    {10.0, 145.0}, {10.0, 147.5}, {8.75, 145.0}, {8.75, 142.5}, {7.5, 150.0},
};

static const receiver_t uqrg_nan_receivers[] = {
    {40.0, -125.0}, {20.0, 60.0}, {-2.5, 0.0}, {45.0, 180.0}, {12.1, -179.95},
};

static const receiver_t polar_receivers[] = {
    {85.0, 20.0}, {80.0, -170.0}, {72.0, 179.0}, {-75.0, -60.0},
    {-85.0, 135.0}, {89.5, 0.0}, {0.0, -180.0}, {45.0, 7.5}, {87.5, 90.0},
};

static const receiver_t code_2002_receivers[] = {
    {52.0, 13.0}, {-33.9, 151.2}, {0.0, 180.0}, {75.0, -45.0},
};

/* Three maps an hour apart. */
static const epoch_t hourly_epochs[] = {
    {0, 0}, {1234, 250000000}, {3600, 0}, {5000, 500000000}, {7200, 0},
};
static const epoch_t hourly_outside[] = {
    {-1, 999999999}, {-30, 0}, {7200, 1}, {7230, 0},
};

/* Three maps an hour apart, for the polar and antimeridian geometry. */
static const epoch_t hourly_global_epochs[] = {
    {0, 0}, {1234, 250000000}, {7200, 0},
};

/* Two maps two hours apart. */
static const epoch_t two_hour_epochs[] = {
    {0, 0}, {1234, 250000000}, {3600, 0}, {7200, 0},
};
static const epoch_t two_hour_global_epochs[] = {
    {0, 0}, {3600, 500000000}, {7200, 0},
};
static const epoch_t two_hour_outside[] = {
    {-1, 999999999}, {7200, 1},
};

/* Three maps fifteen minutes apart, the last at hour 24. */
static const epoch_t quarter_epochs[] = {
    {0, 0}, {450, 125000000}, {900, 0}, {1700, 0}, {1800, 0},
};
static const epoch_t quarter_outside[] = {
    {-1, 0}, {1800, 500000000},
};

/* One map. */
static const epoch_t single_epochs[] = {
    {0, 0},
};
static const epoch_t single_outside[] = {
    {-1, 0}, {0, 1},
};

static const product_t products[] = {
    {"COD0OPSFIN_20240010000_01D_01H_GIM_trim.INX", band_receivers, COUNT(band_receivers),
     near_looks, COUNT(near_looks), hourly_epochs, COUNT(hourly_epochs),
     hourly_outside, COUNT(hourly_outside)},
    {"EMR0OPSFIN_20240010000_01D_01H_GIM_trim.INX", emr_receivers, COUNT(emr_receivers),
     near_looks, COUNT(near_looks), hourly_epochs, COUNT(hourly_epochs),
     hourly_outside, COUNT(hourly_outside)},
    {"IGS0OPSFIN_20240010000_01D_02H_GIM_trim.INX", igs_receivers, COUNT(igs_receivers),
     near_looks, COUNT(near_looks), two_hour_epochs, COUNT(two_hour_epochs),
     two_hour_outside, COUNT(two_hour_outside)},
    {"uqrg0010.24i_trim.INX", uqrg_receivers, COUNT(uqrg_receivers),
     near_looks, COUNT(near_looks), quarter_epochs, COUNT(quarter_epochs),
     quarter_outside, COUNT(quarter_outside)},
    {"uqrg0010.24i_nan_trim.INX", uqrg_nan_receivers, COUNT(uqrg_nan_receivers),
     near_looks, COUNT(near_looks), single_epochs, COUNT(single_epochs),
     single_outside, COUNT(single_outside)},
    {"CODG2920_maps1-3.14I", polar_receivers, COUNT(polar_receivers),
     global_looks, COUNT(global_looks), hourly_global_epochs, COUNT(hourly_global_epochs),
     hourly_outside, COUNT(hourly_outside)},
    {"CODG3070_maps1-2.02I", code_2002_receivers, COUNT(code_2002_receivers),
     global_looks, COUNT(global_looks), two_hour_global_epochs,
     COUNT(two_hour_global_epochs),
     two_hour_outside, COUNT(two_hour_outside)},
};

static const double frequencies_hz[] = {FREQL1, FREQL2, FREQL5};

static gtime_t j2000_origin(void)
{
    return epoch2time((double[]){2000, 1, 1, 12, 0, 0});
}

/* The L1 delay on each frequency, scaled as rescode (pntpos.c) scales it. */
static void print_scaled(double delay_l1)
{
    int k;
    putchar('[');
    for (k = 0; k < COUNT(frequencies_hz); k++) {
        double dion = delay_l1, freq = frequencies_hz[k];
        dion *= SQR(FREQL1 / freq);
        if (k) putchar(',');
        print_bits(dion);
    }
    putchar(']');
}

static void print_cells(int count)
{
    int n;
    putchar('[');
    for (n = 0; n < count && n < MAX_CALLS; n++) {
        if (n) putchar(',');
        printf("[%d,%d,", cell_index[n][0], cell_index[n][1]);
        print_bits(cell_fraction[n][0]);
        putchar(',');
        print_bits(cell_fraction[n][1]);
        printf(",%d]", cell_bilinear[n]);
    }
    putchar(']');
}

static void evaluate(const nav_t *nav, const receiver_t *receiver, const look_t *look,
                     const epoch_t *epoch, int first)
{
    double pos[3], azel[2], posp[3] = {0}, fs, delay = 0.0, var = 0.0;
    gtime_t label, query, gpst;
    long long utc_s, gpst_s;
    int stat, m, on_map = -1;

    pos[0] = receiver->lat_deg * D2R;
    pos[1] = receiver->lon_deg * D2R;
    pos[2] = 0.0;
    azel[0] = look->az_deg * D2R;
    azel[1] = look->el_deg * D2R;

    label = timeadd(nav->tec[0].time, (double)epoch->offset_s);
    utc_s = (long long)timediff(label, j2000_origin());
    gpst = utc2gpst(label);
    gpst_s = (long long)timediff(gpst, j2000_origin());
    query = label;
    query.sec = (double)epoch->nanos / 1.0e9;

    fs = ionppp(pos, azel, nav->tec[0].rb, nav->tec[0].hgts[0], posp);

    reset_records();
    stat = iontec(query, nav, pos, azel, 0, &delay, &var);

    printf("%s{\"in\":[", first ? "" : ",");
    print_bits(pos[0]);
    putchar(',');
    print_bits(pos[1]);
    putchar(',');
    print_bits(azel[0]);
    putchar(',');
    print_bits(azel[1]);
    printf("],\"t\":[%lld,%lld,%ld],\"ipp\":[", utc_s, gpst_s, epoch->nanos);
    print_bits(posp[0]);
    putchar(',');
    print_bits(posp[1]);
    printf("],\"fs\":");
    print_bits(fs);
    printf(",\"cells\":");
    print_cells(interptec_calls);
    printf(",\"maps\":");
    if (maps_recorded) {
        printf("[[%d,", map_stat[0]);
        print_bits(map_delay[0]);
        printf("],[%d,", map_stat[1]);
        print_bits(map_delay[1]);
        printf("]]");
    } else {
        printf("null");
    }
    printf(",\"w\":");
    if (weight_recorded) {
        printf("[%d,", weight_map);
        print_bits(weight_value);
        putchar(']');
    } else {
        printf("null");
    }
    printf(",\"iontec\":%d,\"delay\":", stat);
    if (stat) {
        print_scaled(delay);
    } else {
        printf("null");
    }

    /* iontec looks for a map after the query and has none on the last map's
     * epoch; the delay of the map at the query epoch is iondelay's. */
    for (m = 0; m < nav->nt; m++) {
        if (timediff(nav->tec[m].time, query) == 0.0) on_map = m;
    }
    printf(",\"map\":");
    if (!stat && on_map >= 0) {
        double map_value = 0.0, map_var = 0.0;
        int map_status;
        reset_records();
        map_status = iondelay(query, nav->tec + on_map, pos, azel, 0, &map_value, &map_var);
        printf("{\"index\":%d,\"stat\":%d,\"cells\":", on_map, map_status);
        print_cells(interptec_calls);
        printf(",\"delay\":");
        if (map_status) {
            print_scaled(map_value);
        } else {
            printf("null");
        }
        putchar('}');
    } else {
        printf("null");
    }
    putchar('}');
}

static const product_t *find_product(const char *name)
{
    int k;
    for (k = 0; k < COUNT(products); k++) {
        if (!strcmp(products[k].name, name)) return products + k;
    }
    return NULL;
}

int main(int argc, char **argv)
{
    int arg, first_product = 1;
    if (argc < 4 || (argc - 3) % 3) {
        fprintf(stderr, "usage: %s REV FLAGS (NAME PATH SHA256)...\n", argv[0]);
        return 2;
    }
    printf("{\"provenance\":{\"implementation\":\"RTKLIB demo5\",\"commit\":\"%s\","
           "\"generator\":\"fixtures-generators/rtklib_ionex_oracle/generate.sh\","
           "\"compiler_flags\":\"%s\",\"libm\":\"0.2.16\","
           "\"functions\":[\"ionex.c:readtec\",\"ionex.c:iontec\",\"ionex.c:iondelay\","
           "\"ionex.c:interptec\",\"rtkcmn.c:ionppp\",\"rtkcmn.c:utc2gpst\","
           "\"pntpos.c:rescode dion*=SQR(FREQL1/freq)\"],"
           "\"iontec_opt\":0,\"receiver_height_m\":0},\"frequencies_hz\":",
           argv[1], argv[2]);
    print_bits_vector(frequencies_hz, COUNT(frequencies_hz));
    printf(",\"products\":[");
    for (arg = 3; arg < argc; arg += 3) {
        const product_t *product = find_product(argv[arg]);
        nav_t nav = {0};
        int r, l, e, first = 1;
        if (!product) {
            fprintf(stderr, "no case table for %s\n", argv[arg]);
            return 1;
        }
        readtec(argv[arg + 1], &nav, 0);
        if (nav.nt <= 0) {
            fprintf(stderr, "readtec read no map from %s\n", argv[arg + 1]);
            return 1;
        }
        printf("%s{\"file\":\"%s\",\"sha256\":\"%s\",\"maps\":%d,\"cases\":[",
               first_product ? "" : ",", argv[arg], argv[arg + 2], nav.nt);
        for (r = 0; r < product->nreceivers; r++) {
            for (l = 0; l < product->nlooks; l++) {
                for (e = 0; e < product->nepochs; e++) {
                    evaluate(&nav, product->receivers + r, product->looks + l,
                             product->epochs + e, first);
                    first = 0;
                }
            }
        }
        for (e = 0; e < product->noutside; e++) {
            evaluate(&nav, product->receivers, product->looks, product->outside + e, first);
            first = 0;
        }
        printf("]}");
        first_product = 0;
    }
    printf("]}\n");
    return 0;
}
