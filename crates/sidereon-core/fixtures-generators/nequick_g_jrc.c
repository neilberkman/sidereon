#include <fenv.h>
#include <float.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "NeQuickG_JRC.h"
#include "NeQuickG_JRC_context.h"
#include "NeQuickG_JRC_electron_density.h"
#include "NeQuickG_JRC_ray.h"
#include "NeQuickG_JRC_solar_activity.h"

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 &&
               sizeof(double) == sizeof(uint64_t), "binary64 required");
_Static_assert(FLT_EVAL_METHOD == 0, "evaluation in the nominal type required");

#pragma STDC FENV_ACCESS ON

static void check(int32_t status, const char *name)
{
    if (status != NEQUICK_OK) {
        fprintf(stderr, "%s: %d\n", name, status);
        exit(EXIT_FAILURE);
    }
}

static void bits(double value, const char *name)
{
    if (!isfinite(value)) {
        fprintf(stderr, "%s: non-finite result\n", name);
        exit(EXIT_FAILURE);
    }
    uint64_t word;
    memcpy(&word, &value, sizeof(word));
    printf(" %016" PRIx64, word);
}

/* Composite Simpson integration over the straight Cartesian chord. */
static double chord_tec(NeQuickG_context_t *context, unsigned panels, const char *name)
{
    const position_t *rx = &context->input_data.station_position;
    const position_t *tx = &context->input_data.satellite_position;
    const double start[3] = {
        rx->radius_km * rx->longitude.cos * rx->latitude.cos,
        rx->radius_km * rx->longitude.sin * rx->latitude.cos,
        rx->radius_km * rx->latitude.sin,
    };
    const double step[3] = {
        (tx->radius_km * tx->longitude.cos * tx->latitude.cos - start[0]) / panels,
        (tx->radius_km * tx->longitude.sin * tx->latitude.cos - start[1]) / panels,
        (tx->radius_km * tx->latitude.sin - start[2]) / panels,
    };
    double sum = 0.0;
    for (unsigned i = 0; i <= panels; ++i) {
        double x = start[0] + i * step[0];
        double y = start[1] + i * step[1];
        double z = start[2] + i * step[2];
        double ground = sqrt(x * x + y * y);
        double radius = sqrt(ground * ground + z * z);
        position_t position;
        check(position_set(&position, atan2(y, x) * (180.0 / acos(-1.0)),
                           atan2(z, ground) * (180.0 / acos(-1.0)),
                           get_height_from_radius(radius), NEQUICK_G_JRC_HEIGHT_UNITS_KM),
              name);
        check(iono_profile_get(&context->profile, &context->input_data.time,
                               &context->modip, &context->solar_activity, &position), name);
        double density = electron_density_get(&context->profile, position.height);
        sum += (i == 0 || i == panels ? 1 : i % 2 ? 4 : 2) * density;
    }
    double step_km = sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2]);
    return sum * step_km / 3e13;
}

int main(void)
{
    if (fegetround() != FE_TONEAREST) {
        fputs("round-to-nearest required\n", stderr);
        return EXIT_FAILURE;
    }
    char line[512];
    while (fgets(line, sizeof(line), stdin)) {
        line[strcspn(line, "\n")] = '\0';
        char kind[16], name[64];
        int offset;
        if (sscanf(line, "%15s %63s %n", kind, name, &offset) != 2) {
            return EXIT_FAILURE;
        }
        const char *input = line + offset;
        double a[3], lon, lat, height, sat_lon, sat_lat, sat_height, utc;
        unsigned month;
        printf("%s", line);

        if (!strcmp(kind, "modip") && sscanf(input, "%lf%lf", &lon, &lat) == 2) {
            NeQuickG_handle handle;
            check(NeQuickG.init(NULL, NULL, &handle), name);
            check(NeQuickG.set_receiver_position(handle, lon, lat, 0.0), name);
            bits(NeQuickG.get_modip(handle), name);
            NeQuickG.close(handle);
        } else if (!strcmp(kind, "az") &&
                   sscanf(input, "%lf%lf%lf%lf", &a[0], &a[1], &a[2], &lat) == 4) {
            solar_activity_t activity;
            check(solar_activity_coefficients_set(&activity, a, 3), name);
            solar_activity_get(&activity, lat);
            bits(activity.effective_ionisation_level_sfu, name);
        } else if (!strcmp(kind, "ray") && sscanf(input, "%lf%lf%lf%lf%lf%lf",
                   &lon, &lat, &height, &sat_lon, &sat_lat, &sat_height) == 6) {
            position_t station, satellite;
            ray_context_t ray = {0};
            check(position_set(&station, lon, lat, height,
                               NEQUICK_G_JRC_HEIGHT_UNITS_METERS), name);
            check(position_set(&satellite, sat_lon, sat_lat, sat_height,
                               NEQUICK_G_JRC_HEIGHT_UNITS_METERS), name);
            position_to_km(&station);
            position_to_km(&satellite);
            check(ray_get(&ray, &station, &satellite), name);
            if (ray.is_vertical) {
                return EXIT_FAILURE;
            }
            bits(ray.slant.perigee_radius_km, name);
            bits(ray.slant.azimuth.sin, name);
            bits(ray.slant.azimuth.cos, name);
            bits(ray.latitude.degree, name);
            bits(ray.longitude.degree, name);
            bits(ray.slant.receiver_distance_km, name);
            bits(ray.slant.satellite_distance_km, name);
        } else if ((!strcmp(kind, "tec") || !strcmp(kind, "tec_descending") ||
                    !strcmp(kind, "tec_chord")) &&
                   sscanf(input, "%lf%lf%lf%u%lf%lf%lf%lf%lf%lf%lf",
                          &a[0], &a[1], &a[2], &month, &utc, &lon, &lat, &height,
                          &sat_lon, &sat_lat, &sat_height) == 11) {
            NeQuickG_handle handle;
            check(NeQuickG.init(NULL, NULL, &handle), name);
            check(NeQuickG.set_solar_activity_coefficients(handle, a, 3), name);
            check(NeQuickG.set_time(handle, month, utc), name);
            check(NeQuickG.set_receiver_position(handle, lon, lat, height), name);
            check(NeQuickG.set_satellite_position(handle, sat_lon, sat_lat, sat_height), name);
            if (!strcmp(kind, "tec_chord")) {
                NeQuickG_context_t *context = handle;
                double modip = NeQuickG.get_modip(handle);
                solar_activity_get(&context->solar_activity, modip);
                double coarse = chord_tec(context, 16384, name);
                double fine = chord_tec(context, 32768, name);
                if (!(fabs(fine - coarse) <= fabs(fine) * 1e-8)) {
                    fprintf(stderr, "%s: unconverged chord integral\n", name);
                    return EXIT_FAILURE;
                }
                bits(fine, name);
            } else {
                double tec;
                check(NeQuickG.get_total_electron_content(handle, &tec), name);
                bits(tec, name);
            }
            NeQuickG.close(handle);
        } else {
            return EXIT_FAILURE;
        }
        putchar('\n');
    }
    return ferror(stdin) || ferror(stdout) ? EXIT_FAILURE : EXIT_SUCCESS;
}
