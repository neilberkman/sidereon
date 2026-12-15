#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "rtklib.h"
#include "preceph.c"
#include "../rtklib_bits.h"

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
extern void settime(gtime_t epoch) { (void)epoch; }

static const int observation_prns[] = {8, 10, 16, 18, 20, 21, 26, 27};
static const double pseudoranges_m[] = {
    23825519.844459895, 22717690.10174763, 20478653.376262885,
    21768335.23365917, 21248327.738292538, 20808709.800933376,
    21126481.58786735, 21341367.541037586
};
static const double application_receiver_ecef_m[] = {
    0x1.acd2200000000p+21, 0x1.7d1a800000000p+19, 0x1.405af00000000p+22
};
static const uint64_t dop_receiver_bits[] = {
    UINT64_C(0x41511b07ff824402), UINT64_C(0x4120cd6b5f861f3b),
    UINT64_C(0x41511e62229e1c30)
};

static double from_bits(uint64_t bits)
{
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static gtime_t j2000_origin(void)
{
    return epoch2time((double[]){2000, 1, 1, 12, 0, 0});
}

static void print_vec3(const double *value)
{
    printf("[%.17g,%.17g,%.17g]", value[0], value[1], value[2]);
}

static void print_matrix4(const double *value)
{
    int row_index, column_index;
    putchar('[');
    for (row_index = 0; row_index < 4; row_index++) {
        for (column_index = 0; column_index < 4; column_index++) {
            printf("%s%.17g", row_index == 0 && column_index == 0 ? "" : ",",
                   value[row_index + column_index * 4]);
        }
    }
    putchar(']');
}

static void print_json_string(const char *value)
{
    const unsigned char *cursor = (const unsigned char *)value;
    putchar('"');
    while (*cursor) {
        if (*cursor == '"' || *cursor == '\\') {
            putchar('\\');
            putchar(*cursor);
        } else if (*cursor < 0x20) {
            printf("\\u%04x", *cursor);
        } else {
            putchar(*cursor);
        }
        cursor++;
    }
    putchar('"');
}

static double dop_normal_matrix[16], dop_covariance_matrix[16];

void record_dops_normal(const double *normal)
{
    memcpy(dop_normal_matrix, normal, sizeof dop_normal_matrix);
}

void record_dops_covariance(const double *covariance)
{
    memcpy(dop_covariance_matrix, covariance, sizeof dop_covariance_matrix);
}

static int emit_geometry(const char *path)
{
    nav_t navigation = {0};
    gtime_t epoch = epoch2time((double[]){2020, 6, 24, 12, 0, 0});
    double application_position[3], dop_receiver[3], dop_position[3];
    double application_azel[MAXSAT * 2], dop_azel[MAXSAT * 2], dop_values[5];
    int satellite_numbers[MAXSAT];
    int satellite_prn, satellite_count = 0, first_row = 1;

    readsp3(path, &navigation, 0);
    if (navigation.ne < 11) {
        fprintf(stderr, "RTKLIB readsp3 loaded only %d epochs from %s\n", navigation.ne, path);
        freenav(&navigation, 0xFF);
        return 0;
    }
    ecef2pos(application_receiver_ecef_m, application_position);
    for (satellite_prn = 0; satellite_prn < 3; satellite_prn++)
        dop_receiver[satellite_prn] = from_bits(dop_receiver_bits[satellite_prn]);
    ecef2pos(dop_receiver, dop_position);
    printf("{\"epoch_gps\":[2020,6,24,12,0,0],\"receiver_ecef_m\":");
    print_vec3(application_receiver_ecef_m);
    printf(",\"dop_receiver_ecef_m\":");
    print_vec3(dop_receiver);
    printf(",\"receiver_ecef_m_bits\":");
    print_bits_vector(application_receiver_ecef_m, 3);
    printf(",\"dop_receiver_ecef_m_bits\":");
    print_bits_vector(dop_receiver, 3);
    printf(",\"satellites\":[");

    for (satellite_prn = 1; satellite_prn <= MAXPRNGPS; satellite_prn++) {
        int satellite = satno(SYS_GPS, satellite_prn);
        double state[3], clock, application_line[3], dop_line[3];
        double application_angles[2], application_degrees[2], dop_angles[2];
        char satellite_name[8];
        if (!pephpos(epoch, satellite, &navigation, state, &clock, NULL, NULL)) continue;
        if (geodist(state, application_receiver_ecef_m, application_line) <= 0.0 ||
            geodist(state, dop_receiver, dop_line) <= 0.0) continue;
        satazel(application_position, application_line, application_angles);
        satazel(dop_position, dop_line, dop_angles);
        application_degrees[0] = application_angles[0] * R2D;
        application_degrees[1] = application_angles[1] * R2D;
        satellite_numbers[satellite_count] = satellite;
        application_azel[2 * satellite_count] = application_angles[0];
        application_azel[2 * satellite_count + 1] = application_angles[1];
        dop_azel[2 * satellite_count] = dop_angles[0];
        dop_azel[2 * satellite_count + 1] = dop_angles[1];
        satno2id(satellite, satellite_name);
        printf("%s{\"id\":\"%s\",\"position_ecef_m\":", first_row ? "" : ",", satellite_name);
        print_vec3(state);
        printf(",\"position_ecef_m_bits\":");
        print_bits_vector(state, 3);
        printf(",\"product_clock_s_bits\":");
        print_bits(clock);
        printf(",\"application_azel_rad_bits\":");
        print_bits_vector(application_angles, 2);
        printf(",\"application_azel_deg_bits\":");
        print_bits_vector(application_degrees, 2);
        printf(",\"dop_azel_rad_bits\":");
        print_bits_vector(dop_angles, 2);
        printf(",\"application_azimuth_rad\":%.17g,\"application_elevation_rad\":%.17g,"
               "\"application_azimuth_deg\":%.17g,\"application_elevation_deg\":%.17g,"
               "\"dop_azimuth_rad\":%.17g,\"dop_elevation_rad\":%.17g,"
               "\"dop_visible_at_5_deg\":%s,\"application_visible_at_10_deg\":%s}",
               application_angles[0], application_angles[1],
               application_angles[0] * R2D, application_angles[1] * R2D,
               dop_angles[0], dop_angles[1],
               dop_angles[1] >= 5.0 * D2R ? "true" : "false",
               application_angles[1] >= 10.0 * D2R ? "true" : "false");
        first_row = 0;
        satellite_count++;
    }
    if (satellite_count > MAXSAT) {
        fprintf(stderr, "RTKLIB geometry returned %d satellites; capacity is %d\n",
                satellite_count, MAXSAT);
        freenav(&navigation, 0xFF);
        return 0;
    }
    dops(satellite_count, dop_azel, 5.0 * D2R, dop_values);
    dop_values[4] = sqrt(dop_covariance_matrix[15]);
    for (int i = 0; i < 5; i++) {
        if (!isfinite(dop_values[i]) || dop_values[i] <= 0.0) {
            fprintf(stderr, "RTKLIB DOP value %d is invalid: %.17g\n", i, dop_values[i]);
            freenav(&navigation, 0xFF);
            return 0;
        }
    }
    printf("],\"dops_mask5_deg\":{\"gdop\":%.17g,\"pdop\":%.17g,"
           "\"hdop\":%.17g,\"vdop\":%.17g,\"tdop\":%.17g},"
           "\"dop_normal_matrix_local\":",
           dop_values[0], dop_values[1], dop_values[2], dop_values[3], dop_values[4]);
    print_matrix4(dop_normal_matrix);
    printf(",\"dop_covariance_local\":");
    print_matrix4(dop_covariance_matrix);
    printf(",\"dops_mask5_bits\":");
    print_bits_vector(dop_values, 5);
    printf(",\"dop_clock_cofactor_bits\":");
    print_bits(dop_covariance_matrix[15]);
    printf(",\"visible_gps_mask10\":[");
    first_row = 1;
    for (satellite_prn = 0; satellite_prn < satellite_count; satellite_prn++) {
        char satellite_name[8];
        if (application_azel[2 * satellite_prn + 1] < 10.0 * D2R) continue;
        satno2id(satellite_numbers[satellite_prn], satellite_name);
        printf("%s\"%s\"", first_row ? "" : ",", satellite_name);
        first_row = 0;
    }
    printf("]}");
    freenav(&navigation, 0xFF);
    return 1;
}

static int emit_split_pephpos_sample(const nav_t *navigation, int prn, gtime_t epoch)
{
    double position[3], clock;
    if (!pephpos(epoch, satno(SYS_GPS, prn), navigation, position, &clock, NULL, NULL)) {
        fprintf(stderr, "RTKLIB pephpos unavailable for G%02d\n", prn);
        return 0;
    }
    printf(",\"position_ecef_m_bits\":");
    print_bits_vector(position, 3);
    printf(",\"product_clock_s_bits\":");
    print_bits(clock);
    return 1;
}

enum { DIRECT_SAMPLE_COUNT = 17 };
static const time_t direct_sample_first = 646272000;

/* The whole J2000 seconds and metre position of direct sample node `i`:
 * 300 s spacing with a 2700 s interval after the seventh node. */
static time_t direct_sample_node(int i, double *position)
{
    position[0] = 16420000.000000002 + (73113.25 - 471.125 * i) * i;
    position[1] = -0x1.f4d3c456789abp+23 + (52731.125 + 291.75 * i) * i;
    position[2] = 0x1.69ac456789abcp+24 - (67229.25 - 783.5 * i) * i;
    return direct_sample_first + i * 300 + (i >= 7 ? 2400 : 0);
}

static int emit_direct_sample_positions(void)
{
    enum { COUNT = DIRECT_SAMPLE_COUNT };
    const int prn = 1;
    const int sat = satno(SYS_GPS, prn) - 1;
    const time_t first = direct_sample_first;
    const time_t origin = j2000_origin().time;
    const struct { int offset; double fraction; } queries[] = {
        {-901, 0.999999977}, {-900, 0.0}, {-301, 0.125}, {0, 0.0}, {0, 0.125},
        {1200, 0.000000023}, {1800, 0.0}, {2400, 0.125}, {3900, 0.875},
        {4500, 0.0}, {5700, 0.125}, {7200, 0.0}, {8099, 0.999999977},
        {8100, 0.0}, {8100, 0.000000023}
    };
    nav_t samples = {0}, stored = {0};
    samples.peph = calloc(COUNT, sizeof(*samples.peph));
    stored.peph = calloc(COUNT, sizeof(*stored.peph));
    if (!samples.peph || !stored.peph) {
        free(samples.peph);
        free(stored.peph);
        return 0;
    }
    samples.ne = stored.ne = COUNT;
    printf("{\"satellite\":\"G01\",\"nodes\":[");
    for (int i = 0; i < COUNT; i++) {
        double position[3];
        const time_t seconds = direct_sample_node(i, position);
        samples.peph[i].time = stored.peph[i].time = (gtime_t){origin + seconds, 0.0};
        for (int axis = 0; axis < 3; axis++) {
            samples.peph[i].pos[sat][axis] = position[axis];
            /* Versions 1 and 2 encode the coordinates in kilometres. */
            stored.peph[i].pos[sat][axis] = (position[axis] / 1000.0) * 1000.0;
        }
        printf("%s{\"epoch_whole_j2000_s\":%lld,\"position_m_bits\":",
               i ? "," : "", (long long)seconds);
        print_bits_vector(position, 3);
        putchar('}');
    }
    printf("],\"queries\":[");
    for (size_t i = 0; i < sizeof queries / sizeof *queries; i++) {
        const time_t seconds = first + queries[i].offset;
        const gtime_t epoch = {origin + seconds, queries[i].fraction};
        double position[3], stored_position[3], clock;
        const int status = pephpos(epoch, sat + 1, &samples, position, &clock, NULL, NULL);
        const int stored_status = pephpos(epoch, sat + 1, &stored, stored_position, &clock,
                                          NULL, NULL);
        if (status != stored_status) {
            free(samples.peph);
            free(stored.peph);
            return 0;
        }
        printf("%s{\"epoch_whole_j2000_s\":%lld,\"epoch_fraction_s_bits\":",
               i ? "," : "", (long long)seconds);
        print_bits(queries[i].fraction);
        printf(",\"status\":%d", status);
        if (status) {
            printf(",\"position_m_bits\":");
            print_bits_vector(position, 3);
            printf(",\"stored_position_m_bits\":");
            print_bits_vector(stored_position, 3);
        }
        putchar('}');
    }
    printf("]}");
    free(samples.peph);
    free(stored.peph);
    return 1;
}

/* Clocks of a direct sample variance series: none, one at every node, or
 * one at every node but 3 and 12, zero at nodes 9 and 16. */
enum { SAMPLE_CLOCKS_NONE, SAMPLE_CLOCKS_ALL, SAMPLE_CLOCKS_GAPS };

/* Whether node `i` of a series has a clock, and its value in seconds. */
static int direct_sample_clock(int clocks, int i, double *clock)
{
    if (clocks == SAMPLE_CLOCKS_NONE || (clocks == SAMPLE_CLOCKS_GAPS && (i == 3 || i == 12)))
        return 0;
    *clock = clocks == SAMPLE_CLOCKS_GAPS && (i == 9 || i == 16)
                 ? 0.0
                 : -2.5e-4 + 3.125e-6 * i - 1.5e-10 * i * i;
    return 1;
}

/* Whether a series with accuracies knows the orbit variance (m^2) of node
 * `i` on `axis`, and its value: unknown at node 5 and on the y axis of node
 * 11, zero on the z axis of node 7. */
static int direct_sample_orbit_variance(int i, int axis, double *variance)
{
    if (i == 5 || (i == 11 && axis == 1)) return 0;
    if (i == 7 && axis == 2) *variance = 0.0;
    else if (i == 13 && axis == 0) *variance = 2500.5;
    else *variance = 1.0e-4 * (1 + 3 * i + 7 * axis) + 1.0e-7 * i * i;
    return 1;
}

/* Whether a series with accuracies knows the clock variance (m^2) of node
 * `i`, and its value: unknown at nodes 4 and 14, zero at node 6. */
static int direct_sample_clock_variance(int i, double *variance)
{
    if (i == 4 || i == 14) return 0;
    *variance = i == 6 ? 0.0 : 2.5e-3 * (1 + i) + 1.0e-6 * i * i;
    return 1;
}

/* One direct sample variance series: the 17 G01 nodes in `nav_t.peph` with
 * the series' clocks and deviations, and the pephpos position, `vare` and
 * `varc` and the peph2pos `var` at each query. `peph_t` holds deviations as `float`, metres for the
 * orbit axes and seconds for the clock. A known sample variance `v` enters
 * as `(float)sqrt(v)` on an orbit axis and `(float)(sqrt(v) / CLIGHT)` for
 * the clock, and an unknown one as zero, as a blank accuracy code enters
 * readsp3b. A node without a clock has a zero clock. Node `zero_node`, where
 * it is not negative, has a zero position. */
static int emit_direct_sample_variance_series(const char *name, int clocks, int accuracy,
                                              int zero_node, int first_series)
{
    const int sat = satno(SYS_GPS, 1) - 1;
    const time_t origin = j2000_origin().time;
    const struct { int offset; double fraction; } queries[] = {
        {-901, 0.999999977}, {-900, 0.0}, {-301, 0.125}, {0, 0.0}, {0, 0.125},
        {150, 0.0}, {299, 0.75}, {300, 0.0}, {449, 0.5}, {800, 0.0}, {900, 0.0},
        {1000, 0.25}, {1200, 0.000000023}, {1500, 0.0}, {1650, 0.0}, {1800, 0.0},
        {2400, 0.125}, {3150, 0.0}, {3900, 0.875}, {4500, 0.0}, {4650, 0.0},
        {5100, 0.0}, {5250, 0.0}, {5700, 0.125}, {6000, 0.0}, {6100, 0.5},
        {6350, 0.0}, {6600, 0.0}, {6750, 0.0}, {7200, 0.0}, {7350, 0.0},
        {7800, 0.5}, {8099, 0.999999977}, {8100, 0.0}, {8100, 0.000000023}
    };
    nav_t navigation = {0};
    navigation.peph = calloc(DIRECT_SAMPLE_COUNT, sizeof(*navigation.peph));
    if (!navigation.peph) return 0;
    navigation.ne = DIRECT_SAMPLE_COUNT;
    printf("%s{\"name\":\"%s\",\"accuracy\":%s,\"nodes\":[", first_series ? "" : ",", name,
           accuracy ? "true" : "false");
    for (int i = 0; i < DIRECT_SAMPLE_COUNT; i++) {
        double position[3], clock = 0.0, variance, deviations[4];
        const time_t seconds = direct_sample_node(i, position);
        const int has_clock = direct_sample_clock(clocks, i, &clock);
        peph_t *node = &navigation.peph[i];
        if (i == zero_node) position[0] = position[1] = position[2] = 0.0;
        node->time = (gtime_t){origin + seconds, 0.0};
        printf("%s{\"epoch_whole_j2000_s\":%lld,\"position_m_bits\":", i ? "," : "",
               (long long)seconds);
        print_bits_vector(position, 3);
        printf(",\"clock_s_bits\":");
        if (has_clock) print_bits(clock); else printf("null");
        printf(",\"position_variance_m2_bits\":[");
        for (int axis = 0; axis < 3; axis++) {
            node->pos[sat][axis] = position[axis];
            if (axis) putchar(',');
            if (accuracy && direct_sample_orbit_variance(i, axis, &variance)) {
                node->std[sat][axis] = (float)sqrt(variance);
                print_bits(variance);
            } else {
                printf("null");
            }
        }
        node->pos[sat][3] = clock;
        printf("],\"clock_variance_m2_bits\":");
        if (accuracy && direct_sample_clock_variance(i, &variance)) {
            node->std[sat][3] = (float)(sqrt(variance) / CLIGHT);
            print_bits(variance);
        } else {
            printf("null");
        }
        for (int k = 0; k < 4; k++) deviations[k] = node->std[sat][k];
        printf(",\"peph_std_bits\":");
        print_bits_vector(deviations, 4);
        putchar('}');
    }
    printf("],\"queries\":[");
    for (size_t i = 0; i < sizeof queries / sizeof *queries; i++) {
        const time_t seconds = direct_sample_first + queries[i].offset;
        const gtime_t epoch = {origin + seconds, queries[i].fraction};
        double position[3], clock, state[6], clock_state[2];
        double orbit_variance = 0.0, clock_variance = 0.0, variance = 0.0;
        const int pephpos_status = pephpos(epoch, sat + 1, &navigation, position, &clock,
                                           &orbit_variance, &clock_variance);
        const int peph2pos_status = peph2pos(epoch, sat + 1, &navigation, 0, state,
                                             clock_state, &variance);
        printf("%s{\"epoch_whole_j2000_s\":%lld,\"epoch_fraction_s_bits\":",
               i ? "," : "", (long long)seconds);
        print_bits(queries[i].fraction);
        printf(",\"pephpos_status\":%d", pephpos_status);
        if (pephpos_status) {
            printf(",\"position_m_bits\":");
            print_bits_vector(position, 3);
            printf(",\"vare_m2_bits\":");
            print_bits(orbit_variance);
            printf(",\"varc_m2_bits\":");
            print_bits(clock_variance);
        }
        printf(",\"peph2pos_status\":%d", peph2pos_status);
        if (peph2pos_status) {
            printf(",\"var_m2_bits\":");
            print_bits(variance);
        }
        putchar('}');
    }
    printf("]}");
    free(navigation.peph);
    return 1;
}

static int emit_direct_sample_variances(void)
{
    printf("{\"satellite\":\"G01\",\"series\":[");
    if (!emit_direct_sample_variance_series("clocks", SAMPLE_CLOCKS_ALL, 0, -1, 1) ||
        !emit_direct_sample_variance_series("clock_gaps_with_accuracy", SAMPLE_CLOCKS_GAPS, 1, -1,
                                            0) ||
        !emit_direct_sample_variance_series("clock_gaps", SAMPLE_CLOCKS_GAPS, 0, -1, 0) ||
        !emit_direct_sample_variance_series("no_clocks", SAMPLE_CLOCKS_NONE, 0, -1, 0) ||
        !emit_direct_sample_variance_series("zero_position", SAMPLE_CLOCKS_ALL, 0, 2, 0))
        return 0;
    printf("]}");
    return 1;
}

static int emit_pephpos_sample(const nav_t *navigation, int prn, double seconds, int utc, int first)
{
    gtime_t epoch = timeadd(j2000_origin(), seconds);
    if (utc) epoch = utc2gpst(epoch);
    printf("%s{\"id\":\"G%02d\",\"epoch_j2000_s_bits\":", first ? "" : ",", prn);
    print_bits(seconds);
    if (!emit_split_pephpos_sample(navigation, prn, epoch)) return 0;
    putchar('}');
    return 1;
}

static int emit_pephpos_samples(const char *path)
{
    const double epochs[] = {
        646227900.0, 646229250.0, 646230150.0, 646233075.0, 646272420.0,
        646272420.1234567, 646274250.0, 646293825.0, 646312050.0, 646314750.0, 646315200.0
    };
    const int prns[] = {1, 15, 32};
    const double edge_epochs[] = {646253550.0, 646254450.0, 646255350.0};
    nav_t navigation = {0};
    int ok = 1;
    readsp3(path, &navigation, 0);
    printf("{\"full_product\":[");
    for (size_t i = 0; ok && i < sizeof(prns) / sizeof(prns[0]); i++) {
        for (size_t j = 0; ok && j < sizeof(epochs) / sizeof(epochs[0]); j++) {
            ok = emit_pephpos_sample(&navigation, prns[i], epochs[j], 0, i == 0 && j == 0);
        }
    }
    printf("],\"first_arc\":[");
    navigation.ne = 30;
    for (size_t i = 0; ok && i < sizeof(edge_epochs) / sizeof(edge_epochs[0]); i++) {
        ok = emit_pephpos_sample(&navigation, 1, edge_epochs[i], 0, i == 0);
    }
    printf("],\"clock_reset\":[");
    navigation.ne = 12;
    const int satellite = satno(SYS_GPS, 1);
    for (size_t i = 0; ok && i < 2; i++) {
        double position[3], linear_clock, held_clock;
        double seconds = 646238250.0 + 450.0 * i;
        gtime_t epoch = timeadd(j2000_origin(), seconds);
        ok = pephpos(epoch, satellite, &navigation, position, &linear_clock, NULL, NULL);
        if (!ok) break;
        navigation.ne = 11;
        ok = pephpos(epoch, satellite, &navigation, position, &held_clock, NULL, NULL);
        navigation.ne = 12;
        if (!ok) break;
        printf("%s{\"epoch_j2000_s_bits\":", i == 0 ? "" : ",");
        print_bits(seconds);
        printf(",\"position_ecef_m_bits\":");
        print_bits_vector(position, 3);
        printf(",\"product_clock_s_bits\":");
        print_bits(linear_clock);
        printf(",\"orbit_only_clock_s_bits\":");
        print_bits(held_clock);
        putchar('}');
    }
    printf("],\"utc_leap_second\":[");
    navigation.ne = 12;
    const gtime_t midnight = epoch2time((double[]){2017, 1, 1, 0, 0, 0.5});
    for (int i = 0; i < navigation.ne; i++) {
        if (i == 5) {
            // The UTC label 23:59:60.5 is one elapsed second after 23:59:59.5.
            navigation.peph[i].time = timeadd(utc2gpst(timeadd(midnight, -1.0)), 1.0);
        } else {
            double offset = i < 5 ? (i - 5) * 60.0 : (i - 6) * 60.0;
            navigation.peph[i].time = utc2gpst(timeadd(midnight, offset));
        }
    }
    for (int i = 5; ok && i <= 6; i++) {
        const gtime_t epoch = navigation.peph[i].time;
        printf("%s{\"epoch_index\":%d,\"gps_whole_j2000_s\":%.0f,\"gps_fraction_s_bits\":",
               i == 5 ? "" : ",", i, difftime(epoch.time, j2000_origin().time));
        print_bits(epoch.sec);
        ok = emit_split_pephpos_sample(&navigation, 1, epoch);
        putchar('}');
    }
    printf("],\"whole_product_gap\":[");
    freenav(&navigation, 0xFF);
    navigation = (nav_t){0};
    readsp3(path, &navigation, 0);
    if (navigation.ne < 42) ok = 0;
    if (ok) {
        memmove(navigation.peph + 30, navigation.peph + 41,
                (navigation.ne - 41) * sizeof(*navigation.peph));
        navigation.ne -= 11;
        gtime_t left = navigation.peph[29].time, right = navigation.peph[30].time;
        double midpoint = timediff(timeadd(left, timediff(right, left) / 2.0), j2000_origin());
        ok = emit_pephpos_sample(&navigation, 1, midpoint, 0, 1);
    }
    printf("]}");
    freenav(&navigation, 0xFF);
    return ok;
}

static int emit_attitude_positions(const char *path)
{
    nav_t navigation = {0};
    int ok = 1;
    readsp3(path, &navigation, 0);
    putchar('[');
    for (int i = 0; ok && i < 5; i++) {
        ok = emit_pephpos_sample(&navigation, 3, 646357800.0 + 300.0 * i, 0, i == 0);
    }
    putchar(']');
    freenav(&navigation, 0xFF);
    return ok;
}

static void emit_geodist_case(void)
{
    const double receiver[3] = {6000000.0, 0.0, 0.0};
    const double satellites[][3] = {
        {26000000.0, 0.0, 0.0},
        {20500000.0, 14500000.0, 0.0},
        {20500000.0, -14500000.0, 0.0},
        {20500000.0, 0.0, 14500000.0},
        {6300000.0, 20000.0, 10000.0},
    };
    double geodetic[3], azel[2 * (sizeof satellites / sizeof *satellites)], dop[5];
    int count = 0;
    ecef2pos(receiver, geodetic);
    printf("{\"receiver_ecef_m_bits\":");
    print_bits_vector(receiver, 3);
    printf(",\"satellites\":[");
    for (int i = 0; i < sizeof satellites / sizeof *satellites; i++) {
        double los[3], range = geodist(satellites[i], receiver, los);
        printf("%s{\"id\":\"G%02d\",\"position_ecef_m_bits\":", i == 0 ? "" : ",", i + 1);
        print_bits_vector(satellites[i], 3);
        printf(",\"range_m_bits\":");
        print_bits(range);
        if (range > 0.0) {
            double *angles = azel + 2 * count++;
            satazel(geodetic, los, angles);
            const double degrees[] = {angles[0] * R2D, angles[1] * R2D};
            printf(",\"azel_deg_bits\":");
            print_bits_vector(degrees, 2);
        }
        putchar('}');
    }
    dops(count, azel, 5.0 * D2R, dop);
    dop[4] = sqrt(dop_covariance_matrix[15]);
    printf("],\"dop_bits\":");
    print_bits_vector(dop, 5);
    putchar('}');
}

static int emit_fractional_utc_samples(const char *path)
{
    const double epochs[] = {646229250.948, 646272000.1234567, 646272420.1234567, 646314750.01};
    nav_t navigation = {0};
    int ok = 1;
    readsp3(path, &navigation, 0);
    putchar('[');
    for (size_t i = 0; ok && i < sizeof(epochs) / sizeof(epochs[0]); i++) {
        ok = emit_pephpos_sample(&navigation, 1, epochs[i], 1, i == 0);
    }
    putchar(']');
    freenav(&navigation, 0xFF);
    return ok;
}

static int parse_iono_mode(const char *mode, int *option)
{
    if (strcmp(mode, "off") == 0) {
        *option = IONOOPT_OFF;
        return 1;
    }
    if (strcmp(mode, "brdc") == 0) {
        *option = IONOOPT_BRDC;
        return 1;
    }
    return 0;
}

static int parse_tropo_mode(const char *mode, int *option)
{
    if (strcmp(mode, "off") == 0) {
        *option = TROPOPT_OFF;
        return 1;
    }
    if (strcmp(mode, "saas") == 0) {
        *option = TROPOPT_SAAS;
        return 1;
    }
    return 0;
}

static int emit_static_sp3_tx_states(const nav_t *navigation)
{
    gtime_t receive_epoch = epoch2time((double[]){2020, 6, 24, 12, 0, 0});
    int satellite_index;

    putchar('[');
    for (satellite_index = 0;
         satellite_index < (int)(sizeof(observation_prns) / sizeof(observation_prns[0]));
         satellite_index++) {
        int satellite = satno(SYS_GPS, observation_prns[satellite_index]);
        gtime_t clock_epoch = timeadd(receive_epoch, -pseudoranges_m[satellite_index] / CLIGHT);
        gtime_t transmit_epoch;
        double state[6], clock[2], variance, product_clock_s, transmit_position[3], transmit_clock;
        char satellite_name[8];

        if (!pephpos(clock_epoch, satellite, navigation, state, &product_clock_s, NULL, NULL)) {
            fprintf(stderr, "RTKLIB pephpos could not interpolate the SP3 clock for %d\n",
                    satellite);
            return 0;
        }
        if (!isfinite(product_clock_s) || product_clock_s == 0.0) {
            fprintf(stderr, "RTKLIB SP3 product clock is invalid for %d: %.17g\n",
                    satellite, product_clock_s);
            return 0;
        }
        transmit_epoch = timeadd(clock_epoch, -product_clock_s);
        if (!pephpos(transmit_epoch, satellite, navigation, transmit_position, &transmit_clock, NULL, NULL))
            return 0;
        if (!peph2pos(transmit_epoch, satellite, navigation, 0, state, clock, &variance)) {
            fprintf(stderr, "RTKLIB peph2pos could not interpolate the SP3 transmit state for %d\n",
                    satellite);
            return 0;
        }
        satno2id(satellite, satellite_name);
        printf("%s{\"id\":\"%s\",\"clock_epoch_offset_s\":%.17g,"
               "\"sp3_product_clock_s\":%.17g,\"transmit_epoch_offset_s\":%.17g,"
               "\"position_ecef_m\":",
               satellite_index ? "," : "", satellite_name,
               timediff(clock_epoch, receive_epoch), product_clock_s,
               timediff(transmit_epoch, receive_epoch));
        print_vec3(state);
        printf(",\"velocity_ecef_m_s\":[%.17g,%.17g,%.17g]",
               state[3], state[4], state[5]);
        printf(",\"pseudorange_m_bits\":");
        print_bits(pseudoranges_m[satellite_index]);
        printf(",\"sp3_product_clock_s_bits\":");
        print_bits(product_clock_s);
        printf(",\"transmit_epoch_whole_j2000_s\":%" PRIdMAX,
               (intmax_t)(transmit_epoch.time - j2000_origin().time));
        printf(",\"transmit_epoch_fraction_s_bits\":");
        print_bits(transmit_epoch.sec);
        printf(",\"state_bits\":");
        print_bits_vector(state, 6);
        printf(",\"clock_bits\":");
        print_bits_vector(clock, 2);
        printf(",\"transmit_product_position_m_bits\":");
        print_bits_vector(transmit_position, 3);
        printf(",\"transmit_product_clock_s_bits\":");
        print_bits(transmit_clock);
        printf(",\"variance_m2_bits\":");
        print_bits(variance);
        putchar('}');
    }
    putchar(']');
    return 1;
}

static int emit_static(const char *path, const char *navigation_path,
                       const char *iono_mode, const char *tropo_mode)
{
    nav_t navigation = {0};
    obsd_t observations[sizeof(observation_prns) / sizeof(observation_prns[0])] = {{0}};
    prcopt_t options = prcopt_default;
    sol_t solution = {{0}};
    ssat_t satellite_status[MAXSAT] = {{0}};
    char message[256] = "";
    int observation_count, satellite_index, used_count = 0, status, navigation_read_status;

    if (!parse_iono_mode(iono_mode, &options.ionoopt) ||
        !parse_tropo_mode(tropo_mode, &options.tropopt)) {
        fprintf(stderr, "unsupported RTKLIB ionosphere/troposphere mode: %s/%s\n",
                iono_mode, tropo_mode);
        return 0;
    }
    readsp3(path, &navigation, 0);
    if (navigation.ne < 11) {
        fprintf(stderr, "RTKLIB readsp3 loaded only %d epochs from %s\n", navigation.ne, path);
        freenav(&navigation, 0xFF);
        return 0;
    }
    navigation_read_status = readrnx(navigation_path, 1, "", NULL, &navigation, NULL);
    if (navigation_read_status <= 0 || navigation.n <= 0) {
        fprintf(stderr,
                "RTKLIB pntpos requires broadcast ephemerides for satposs transmit-time estimation; readrnx status=%d, broadcast ephemeris records=%d, SP3 epochs=%d, nav=%s\n",
                navigation_read_status, navigation.n, navigation.ne, navigation_path);
        freenav(&navigation, 0xFF);
        return 0;
    }
    observation_count = (int)(sizeof(observations) / sizeof(observations[0]));
    for (satellite_index = 0; satellite_index < observation_count; satellite_index++) {
        observations[satellite_index].time = epoch2time((double[]){2020, 6, 24, 12, 0, 0});
        observations[satellite_index].sat = satno(SYS_GPS, observation_prns[satellite_index]);
        observations[satellite_index].P[0] = pseudoranges_m[satellite_index];
        observations[satellite_index].code[0] = CODE_L1C;
    }
    options.mode = PMODE_SINGLE;
    options.navsys = SYS_GPS;
    options.nf = 1;
    options.elmin = -90.0 * D2R;
    options.sateph = EPHOPT_PREC;
    memcpy(solution.rr, (double[]){4.5e6, 0.5e6, 4.5e6}, 3 * sizeof(double));
    status = pntpos(observations, observation_count, &navigation, &options,
                    &solution, NULL, satellite_status, message);
    for (satellite_index = 0; satellite_index < MAXSAT; satellite_index++)
        if (satellite_status[satellite_index].vs) used_count++;
    if (status != 1) {
        fprintf(stderr,
                "RTKLIB pntpos failed: status=%d, used=%d/%d, iono=%s, tropo=%s, elmin=%.17g degrees, SP3 epochs=%d, broadcast ephemeris records=%d, message=%s\n",
                status, used_count, observation_count, iono_mode, tropo_mode,
                options.elmin * R2D, navigation.ne, navigation.n,
                message[0] ? message : "(empty)");
        freenav(&navigation, 0xFF);
        return 0;
    }
    used_count = 0;
    printf("{\"epoch_gps\":[2020,6,24,12,0,0],\"options\":{\"iono\":");
    print_json_string(iono_mode);
    printf(",\"tropo\":");
    print_json_string(tropo_mode);
    printf(",\"ephemeris\":\"precise\",\"elevation_mask_deg\":-90},"
           "\"initial_position_ecef_m\":[4500000,500000,4500000],\"input_satellites\":[");
    for (satellite_index = 0; satellite_index < observation_count; satellite_index++) {
        char satellite_name[8];
        satno2id(satno(SYS_GPS, observation_prns[satellite_index]), satellite_name);
        printf("%s", satellite_index ? "," : "");
        print_json_string(satellite_name);
    }
    printf("],\"pseudoranges_m\":[");
    for (satellite_index = 0; satellite_index < observation_count; satellite_index++)
        printf("%s%.17g", satellite_index ? "," : "", pseudoranges_m[satellite_index]);
    printf("],\"sp3_tx_states\":");
    if (!emit_static_sp3_tx_states(&navigation)) {
        freenav(&navigation, 0xFF);
        return 0;
    }
    printf(",\"status\":%d,\"position_ecef_m\":", status);
    print_vec3(solution.rr);
    printf(",\"clock_s\":%.17g,\"used_satellites\":[", solution.dtr[0]);
    for (satellite_index = 0; satellite_index < MAXSAT; satellite_index++) {
        char satellite_name[8];
        if (!satellite_status[satellite_index].vs) continue;
        satno2id(satellite_index + 1, satellite_name);
        printf("%s\"%s\"", used_count++ ? "," : "", satellite_name);
    }
    printf("],\"message\":");
    print_json_string(message);
    printf("}");
    freenav(&navigation, 0xFF);
    return 1;
}

static void emit_sentinel_states(const char *path)
{
    nav_t navigation = {0};
    gtime_t epoch = epoch2time((double[]){2020, 6, 24, 12, 0, 0});
    readsp3(path, &navigation, 0);
    putchar('[');
    const int prns[] = {1, 8, 10};
    for (size_t i = 0; i < sizeof(prns) / sizeof(prns[0]); i++) {
        int prn = prns[i];
        double state[6], clock[2], variance;
        int status = peph2pos(epoch, satno(SYS_GPS, prn), &navigation, 0, state, clock, &variance);
        printf("%s{\"id\":\"G%02d\",\"status\":%d", i == 0 ? "" : ",", prn, status);
        if (status) {
            double position[3], product_clock;
            pephpos(epoch, satno(SYS_GPS, prn), &navigation, position, &product_clock, NULL, NULL);
            printf(",\"position_ecef_m_bits\":");
            print_bits_vector(position, 3);
            printf(",\"product_clock_s_bits\":");
            print_bits(product_clock);
            printf(",\"state_bits\":");
            print_bits_vector(state, 6);
            printf(",\"clock_bits\":");
            print_bits_vector(clock, 2);
        }
        putchar('}');
    }
    putchar(']');
    freenav(&navigation, 0xFF);
}

/* G08's peph2pos state at its static-product transmit epoch, from a copy of
 * the static product whose G08 clocks are 0.000001 us. The eccentricity term
 * then dominates the clock offset, and the summation order of dot3 in that
 * term decides its last bits. */
static int emit_relativity_case(const char *static_path, const char *small_clock_path)
{
    nav_t original = {0}, navigation = {0};
    const int satellite = satno(SYS_GPS, observation_prns[0]);
    gtime_t receive_epoch = epoch2time((double[]){2020, 6, 24, 12, 0, 0});
    gtime_t clock_epoch = timeadd(receive_epoch, -pseudoranges_m[0] / CLIGHT);
    gtime_t epoch;
    double position[3], product_clock, state[6], clock[2], variance;
    int status = 1;

    readsp3(static_path, &original, 0);
    readsp3(small_clock_path, &navigation, 0);
    if (!pephpos(clock_epoch, satellite, &original, position, &product_clock, NULL, NULL)
        || product_clock == 0.0) {
        fprintf(stderr, "RTKLIB pephpos could not interpolate the G08 clock\n");
        status = 0;
    }
    epoch = timeadd(clock_epoch, -product_clock);
    if (status && (!pephpos(epoch, satellite, &navigation, position, &product_clock, NULL, NULL)
                   || !peph2pos(epoch, satellite, &navigation, 0, state, clock, &variance))) {
        fprintf(stderr, "RTKLIB could not evaluate the small-clock G08 state\n");
        status = 0;
    }
    if (status) {
        printf("{\"id\":\"G08\",\"clock_us\":\"0.000001\",\"epoch_whole_j2000_s\":%" PRIdMAX,
               (intmax_t)(epoch.time - j2000_origin().time));
        printf(",\"epoch_fraction_s_bits\":");
        print_bits(epoch.sec);
        printf(",\"product_position_m_bits\":");
        print_bits_vector(position, 3);
        printf(",\"product_clock_s_bits\":");
        print_bits(product_clock);
        printf(",\"state_bits\":");
        print_bits_vector(state, 6);
        printf(",\"clock_bits\":");
        print_bits_vector(clock, 2);
        putchar('}');
    }
    freenav(&original, 0xFF);
    freenav(&navigation, 0xFF);
    return status;
}

/* One variance row: pephpos with vare and varc, and peph2pos with var, at
 * `offset_s` seconds from product epoch `node`. pephpos assigns vare and
 * varc only where it returns a state, and peph2pos assigns var only where it
 * returns one, so a row prints each value only with its status. */
static void emit_variance_row(const nav_t *navigation, int prn, int node, double offset_s,
                              int first)
{
    const int satellite = satno(SYS_GPS, prn);
    const gtime_t epoch = timeadd(navigation->peph[node].time, offset_s);
    double position[3], clock, state[6], clock_state[2];
    double orbit_variance = 0.0, clock_variance = 0.0, variance = 0.0;
    int pephpos_status, peph2pos_status;

    pephpos_status = pephpos(epoch, satellite, navigation, position, &clock,
                             &orbit_variance, &clock_variance);
    peph2pos_status = peph2pos(epoch, satellite, navigation, 0, state, clock_state, &variance);
    printf("%s{\"id\":\"G%02d\",\"node\":%d,\"offset_s_bits\":", first ? "" : ",", prn, node);
    print_bits(offset_s);
    printf(",\"epoch_whole_j2000_s\":%" PRIdMAX, (intmax_t)(epoch.time - j2000_origin().time));
    printf(",\"epoch_fraction_s_bits\":");
    print_bits(epoch.sec);
    printf(",\"pephpos_status\":%d", pephpos_status);
    if (pephpos_status) {
        printf(",\"vare_m2_bits\":");
        print_bits(orbit_variance);
        printf(",\"varc_m2_bits\":");
        print_bits(clock_variance);
    }
    printf(",\"peph2pos_status\":%d", peph2pos_status);
    if (peph2pos_status) {
        printf(",\"var_m2_bits\":");
        print_bits(variance);
    }
    putchar('}');
}

/* Interior nodes, points nearer the earlier and the later node, interval
 * midpoints, fractional offsets, both product edges and extrapolation up to
 * and beyond RTKLIB's 900 s limit. */
static void emit_variance_rows(const nav_t *navigation, const int *prns, int prn_count)
{
    const double spacing = timediff(navigation->peph[1].time, navigation->peph[0].time);
    const int last = navigation->ne - 1, middle = navigation->ne / 2;
    const struct { int node; double offset_s; } queries[] = {
        {0, 0.0}, {0, -0.5}, {0, -450.0}, {0, -899.75}, {0, -900.0}, {0, -900.25},
        {0, 0.25 * spacing + 0.125}, {0, 0.5 * spacing}, {0, 0.75 * spacing},
        {1, 0.0}, {5, 0.0}, {5, 0.25 * spacing + 0.125}, {5, 0.5 * spacing},
        {5, 0.75 * spacing - 0.0625}, {5, 123.456789},
        {middle, 0.0}, {middle, 0.3 * spacing}, {middle, 0.5 * spacing},
        {last - 1, 0.0}, {last - 1, 0.5 * spacing}, {last - 1, 0.75 * spacing},
        {last, 0.0}, {last, 0.5}, {last, 300.0}, {last, 899.75}, {last, 900.0},
        {last, 900.25},
    };
    int first = 1;

    putchar('[');
    for (int i = 0; i < prn_count; i++) {
        for (size_t j = 0; j < sizeof queries / sizeof *queries; j++) {
            emit_variance_row(navigation, prns[i], queries[j].node, queries[j].offset_s, first);
            first = 0;
        }
    }
    putchar(']');
}

static int emit_variance_product(const char *name, const char *path, const char *sha256,
                                 const int *prns, int prn_count, int first)
{
    nav_t navigation = {0};
    readsp3(path, &navigation, 0);
    if (navigation.ne < NMAX + 1) {
        fprintf(stderr, "RTKLIB readsp3 loaded only %d epochs from %s\n", navigation.ne, path);
        freenav(&navigation, 0xFF);
        return 0;
    }
    printf("%s{\"fixture\":", first ? "" : ",");
    print_json_string(name);
    printf(",\"sha256\":");
    print_json_string(sha256);
    printf(",\"epochs\":%d,\"rows\":", navigation.ne);
    emit_variance_rows(&navigation, prns, prn_count);
    putchar('}');
    freenav(&navigation, 0xFF);
    return 1;
}

/* G01 in the outage product on the 30-epoch arc before its outage, as
 * pephpos sees that arc when the product ends there. */
static int emit_variance_first_arc(const char *path)
{
    nav_t navigation = {0};
    const double spacing = 900.0;
    const struct { int node; double offset_s; } queries[] = {
        {20, 0.5 * spacing}, {28, 0.0}, {28, 0.5 * spacing}, {29, 0.0},
        {29, 0.25 * spacing}, {29, 0.5 * spacing}, {29, spacing},
    };
    readsp3(path, &navigation, 0);
    if (navigation.ne < 42) {
        freenav(&navigation, 0xFF);
        return 0;
    }
    navigation.ne = 30;
    putchar('[');
    for (size_t i = 0; i < sizeof queries / sizeof *queries; i++)
        emit_variance_row(&navigation, 1, queries[i].node, queries[i].offset_s, i == 0);
    putchar(']');
    freenav(&navigation, 0xFF);
    return 1;
}

/* One short-arc row: pephpos with its position, product clock, vare and varc,
 * and peph2pos with var, for G`prn` at `offset_s` seconds from product epoch
 * `node`, with `label` naming what nav_t.peph holds. */
static void emit_short_arc_row(const nav_t *navigation, const char *label, int prn, int node,
                               double offset_s, int first)
{
    const int satellite = satno(SYS_GPS, prn);
    const gtime_t epoch = timeadd(navigation->peph[node].time, offset_s);
    double position[3], clock, state[6], clock_state[2];
    double orbit_variance = 0.0, clock_variance = 0.0, variance = 0.0;
    int pephpos_status, peph2pos_status;

    pephpos_status = pephpos(epoch, satellite, navigation, position, &clock,
                             &orbit_variance, &clock_variance);
    peph2pos_status = peph2pos(epoch, satellite, navigation, 0, state, clock_state, &variance);
    printf("%s{\"id\":\"G%02d\",\"nav\":", first ? "" : ",", prn);
    print_json_string(label);
    printf(",\"node\":%d,\"offset_s_bits\":", node);
    print_bits(offset_s);
    printf(",\"epoch_whole_j2000_s\":%" PRIdMAX, (intmax_t)(epoch.time - j2000_origin().time));
    printf(",\"epoch_fraction_s_bits\":");
    print_bits(epoch.sec);
    printf(",\"pephpos_status\":%d", pephpos_status);
    if (pephpos_status) {
        printf(",\"position_ecef_m_bits\":");
        print_bits_vector(position, 3);
        printf(",\"product_clock_s_bits\":");
        print_bits(clock);
        printf(",\"vare_m2_bits\":");
        print_bits(orbit_variance);
        printf(",\"varc_m2_bits\":");
        print_bits(clock_variance);
    }
    printf(",\"peph2pos_status\":%d", peph2pos_status);
    if (peph2pos_status) {
        printf(",\"var_m2_bits\":");
        print_bits(variance);
    }
    putchar('}');
}

/* Geometry product epochs `first` to `first + count - 1` in nav_t.peph,
 * relabelled on a 300 s grid from `start`. */
static int geometry_on_short_arc_grid(const char *path, int first, int count, gtime_t start,
                                      nav_t *navigation)
{
    readsp3(path, navigation, 0);
    if (navigation->ne < first + count) {
        fprintf(stderr, "RTKLIB readsp3 loaded only %d epochs from %s\n", navigation->ne, path);
        return 0;
    }
    memmove(navigation->peph, navigation->peph + first, count * sizeof *navigation->peph);
    navigation->ne = count;
    for (int i = 0; i < count; i++)
        navigation->peph[i].time = timeadd(start, 300.0 * i);
    return 1;
}

/* The pephpos product clock of G01 at `epoch`, with `label` naming the
 * records nav_t.peph holds. */
static int emit_clock_bracket(const nav_t *navigation, const char *label, gtime_t epoch,
                              int first)
{
    double position[3], clock;
    if (!pephpos(epoch, satno(SYS_GPS, 1), navigation, position, &clock, NULL, NULL)) {
        fprintf(stderr, "RTKLIB pephpos unavailable for the %s clock bracket\n", label);
        return 0;
    }
    printf("%s{\"id\":\"G01\",\"bracket\":", first ? "" : ",");
    print_json_string(label);
    printf(",\"epoch_whole_j2000_s\":%" PRIdMAX, (intmax_t)(epoch.time - j2000_origin().time));
    printf(",\"epoch_fraction_s_bits\":");
    print_bits(epoch.sec);
    printf(",\"product_clock_s_bits\":");
    print_bits(clock);
    putchar('}');
    return 1;
}

/* The 300 s short-arc product. G01 is absent at 00:55 (epoch 11) alone, so
 * from 00:50 on every eleven-epoch stencil of the full product reaches the
 * outage: the `full_product` rows for G01 are that control. The
 * `complete_arc_fallback` rows hold the arc 00:00 to 00:50 alone in
 * nav_t.peph, the eleven nodes the arc selection takes up to one spacing
 * past it. G02 rows evaluate the full product.
 *
 * At 00:55 the product clock reads the 01:00 record, held before it, where
 * that arc alone holds the 00:50 clock. The `later_record_alone` bracket
 * starts nav_t.peph at the 01:00 record. The `clock_only_record` bracket
 * holds the geometry product's 00:55 record, which a clock-only G01 record
 * at 00:55 supplies to the product clock. Both brackets take the geometry
 * product's records on the same 300 s grid. */
static int emit_short_arc(const char *path, const char *name, const char *sha256,
                          const char *geometry_path)
{
    static const double offsets_s[] = {0.0, 150.0, 299.5, 300.0, 300.5};
    const size_t offset_count = sizeof offsets_s / sizeof *offsets_s;
    nav_t navigation = {0}, later = {0}, clock_only = {0};
    gtime_t midpoint;
    int ok;

    readsp3(path, &navigation, 0);
    if (navigation.ne != 13) {
        fprintf(stderr, "RTKLIB readsp3 loaded %d epochs from %s\n", navigation.ne, path);
        freenav(&navigation, 0xFF);
        return 0;
    }
    printf("{\"fixture\":");
    print_json_string(name);
    printf(",\"sha256\":");
    print_json_string(sha256);
    printf(",\"epochs\":%d,\"rows\":[", navigation.ne);
    for (size_t i = 0; i < offset_count; i++)
        emit_short_arc_row(&navigation, "full_product", 1, 10, offsets_s[i], i == 0);
    navigation.ne = 11;
    for (size_t i = 0; i < offset_count; i++)
        emit_short_arc_row(&navigation, "complete_arc_fallback", 1, 10, offsets_s[i], 0);
    navigation.ne = 13;
    for (size_t i = 0; i < offset_count; i++)
        emit_short_arc_row(&navigation, "full_product", 2, 10, offsets_s[i], 0);
    printf("],\"clock_brackets\":[");
    midpoint = timeadd(navigation.peph[10].time, 300.0);
    ok = geometry_on_short_arc_grid(geometry_path, 12, 11, navigation.peph[12].time, &later) &&
         emit_clock_bracket(&later, "later_record_alone", midpoint, 1) &&
         geometry_on_short_arc_grid(geometry_path, 0, 13, navigation.peph[0].time,
                                    &clock_only) &&
         emit_clock_bracket(&clock_only, "clock_only_record", timeadd(midpoint, -0.5), 0) &&
         emit_clock_bracket(&clock_only, "clock_only_record", midpoint, 0);
    printf("]}");
    freenav(&navigation, 0xFF);
    freenav(&later, 0xFF);
    freenav(&clock_only, 0xFF);
    return ok;
}

int main(int argument_count, char **arguments)
{
    static const int geometry_prns[] = {1, 8, 15, 32};
    static const int product_prns[] = {3, 5};
    if (argument_count < 23 || (argument_count - 23) % 3 != 0) {
        fprintf(stderr, "usage: %s <revision> <geometry-sha256> <static-sha256> "
                "<navigation-sha256> <navigation-name> <navigation-source-url> "
                "<iono:off|brdc> <tropo:off|saas> <geometry-sp3> <static-sp3> <navigation-rinex> "
                "<sentinel-sp3> <fractional-utc-sp3> <attitude-sp3> <small-clock-sp3> "
                "<outage-sp3> <attitude-name> <attitude-sha256> <outage-sha256> "
                "<short-arc-sp3> <short-arc-name> <short-arc-sha256> "
                "[<accuracy-name> <accuracy-sp3> <accuracy-sha256>]...\n",
                arguments[0]);
        return 2;
    }
    printf("{\"schema\":\"sidereon-rtklib-sp3-oracle/v1\",\"provenance\":{"
           "\"repository\":\"rtklibexplorer/RTKLIB\",\"branch\":\"demo5\","
           "\"revision\":\"%s\",\"source_url\":"
           "\"https://github.com/rtklibexplorer/RTKLIB/tree/%s\","
           "\"generator\":\"fixtures-generators/rtklib_sp3_oracle/generate.sh\","
           "\"geometry_fixture\":\"sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3\","
           "\"geometry_sha256\":\"%s\",\"static_fixture\":\"sp3/trimmed_go_static.sp3\","
           "\"static_sha256\":\"%s\",\"navigation_file\":",
           arguments[1], arguments[1], arguments[2], arguments[3]);
    print_json_string(arguments[5]);
    printf(",\"navigation_sha256\":\"%s\",\"navigation_source_url\":",
           arguments[4]);
    print_json_string(arguments[6]);
    printf("," RTKLIB_BUILD_PROVENANCE ",\"source_functions\":[\"preceph.c:peph2pos/pephpos\","
           "\"rtkcmn.c:satazel/dops\",\"pntpos.c:pntpos\"]},\"geometry\":");
    if (!emit_geometry(arguments[9])) {
        fprintf(stderr, "RTKLIB SP3 oracle geometry stage failed\n");
        return 1;
    }
    printf(",\"pephpos_samples\":");
    if (!emit_pephpos_samples(arguments[9])) return 1;
    printf(",\"fractional_utc_samples\":");
    if (!emit_fractional_utc_samples(arguments[13])) return 1;
    printf(",\"attitude_sp3\":");
    if (!emit_attitude_positions(arguments[14])) return 1;
    printf(",\"geodist_case\":");
    emit_geodist_case();
    printf(",\"go_fixture_static\":");
    if (!emit_static(arguments[10], arguments[11], arguments[7], arguments[8])) {
        fprintf(stderr, "RTKLIB SP3 oracle static-position stage failed\n");
        return 1;
    }
    printf(",\"sentinel_cases\":");
    emit_sentinel_states(arguments[12]);
    printf(",\"relativity_case\":");
    if (!emit_relativity_case(arguments[10], arguments[15])) return 1;
    printf(",\"pephpos_variance\":{\"products\":[");
    if (!emit_variance_product("sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3", arguments[9],
                               arguments[2], geometry_prns,
                               sizeof geometry_prns / sizeof *geometry_prns, 1) ||
        !emit_variance_product("sp3/trimmed_go_static.sp3", arguments[10], arguments[3],
                               observation_prns,
                               sizeof observation_prns / sizeof *observation_prns, 0) ||
        !emit_variance_product(arguments[17], arguments[14], arguments[18], product_prns,
                               sizeof product_prns / sizeof *product_prns, 0))
        return 1;
    for (int i = 23; i < argument_count; i += 3) {
        if (!emit_variance_product(arguments[i], arguments[i + 1], arguments[i + 2],
                                   observation_prns,
                                   sizeof observation_prns / sizeof *observation_prns, 0))
            return 1;
    }
    printf("],\"outage_fixture\":\"sp3/GAP_G01_20201760000_15M.sp3\",\"outage_sha256\":");
    print_json_string(arguments[19]);
    printf(",\"first_arc\":");
    if (!emit_variance_first_arc(arguments[16])) return 1;
    printf("},\"direct_sample_positions\":");
    if (!emit_direct_sample_positions()) return 1;
    printf(",\"direct_sample_variances\":");
    if (!emit_direct_sample_variances()) return 1;
    printf(",\"short_arc\":");
    if (!emit_short_arc(arguments[20], arguments[21], arguments[22], arguments[9])) return 1;
    printf("}\n");
    return 0;
}
