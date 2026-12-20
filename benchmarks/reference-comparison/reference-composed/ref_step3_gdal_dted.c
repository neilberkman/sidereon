/* Reference Chain 1 Step 3: geodetic (lon, lat) -> DTED bilinear terrain height
 * via GDAL 3.10.3 (GDALOpenEx DTED + GDALInvGeoTransform +
 * GDALRasterInterpolateAtPoint GRIORA_Bilinear, DTED_APPLY_PIXEL_IS_POINT=FALSE).
 *
 * Reads (epoch_index, lon_deg_hex, lat_deg_hex) lines on stdin (64-bit IEEE-754
 * bit patterns, never decimal) and writes (epoch_index, height_hex, pixel_hex,
 * line_hex) lines on stdout. Verifies GDAL release version 3.10.3,
 * DTED_APPLY_PIXEL_IS_POINT=FALSE, the resolved path of the loaded libgdal.so,
 * and the preloaded portable-math shim before reading any tile.
 */

#define _GNU_SOURCE
#include "cpl_conv.h"
#include "gdal.h"
#include <dlfcn.h>
#include <float.h>
#include <inttypes.h>
#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if FLT_RADIX != 2 || DBL_MANT_DIG != 53 || DBL_MIN_EXP != -1021 || DBL_MAX_EXP != 1024
#error "IEEE-754 binary64 double required"
#endif

#if defined(__FAST_MATH__)
#error "pinned GDAL driver forbids fast-math"
#endif

static int verify_runtime_pins(const char *expected_libgdal)
{
    char expected_real[PATH_MAX];
    char loaded_real[PATH_MAX];
    if (!realpath(expected_libgdal, expected_real)) {
        fprintf(stderr, "cannot resolve expected libgdal: %s\n", expected_libgdal);
        return 3;
    }
    const char *gdal_syms[] = {
        "GDALVersionInfo",
        "GDALInvGeoTransform",
        "GDALApplyGeoTransform",
        "GDALRasterInterpolateAtPoint",
    };
    for (size_t i = 0; i < sizeof(gdal_syms) / sizeof(gdal_syms[0]); i++) {
        void *sym = dlsym(RTLD_DEFAULT, gdal_syms[i]);
        Dl_info gdal_info;
        if (!sym || !dladdr(sym, &gdal_info) || !gdal_info.dli_fname) {
            fprintf(stderr, "dladdr failed for %s\n", gdal_syms[i]);
            return 3;
        }
        if (!realpath(gdal_info.dli_fname, loaded_real)) {
            fprintf(stderr, "cannot resolve loaded libgdal: %s\n", gdal_info.dli_fname);
            return 3;
        }
        if (strcmp(loaded_real, expected_real) != 0) {
            fprintf(stderr, "%s loaded from %s != expected %s\n",
                    gdal_syms[i], loaded_real, expected_real);
            return 3;
        }
    }

    const char *counts_file = getenv("PORTABLE_MATH_COUNTS_FILE");
    if (!counts_file || counts_file[0] == '\0') {
        fprintf(stderr, "PORTABLE_MATH_COUNTS_FILE must be set for pinned GDAL run\n");
        return 3;
    }
    void *flush_sym = dlsym(RTLD_DEFAULT, "portable_math_flush_counts");
    if (!flush_sym) {
        fprintf(stderr, "portable-math shim is not preloaded\n");
        return 3;
    }
    Dl_info shim_info;
    char shim_real[PATH_MAX];
    if (!dladdr(flush_sym, &shim_info) || !shim_info.dli_fname ||
        !realpath(shim_info.dli_fname, shim_real)) {
        fprintf(stderr, "cannot resolve portable-math shim path\n");
        return 3;
    }

    const char *shimmed[] = {
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2", "hypot", "pow", "exp",
    };
    for (size_t i = 0; i < sizeof(shimmed) / sizeof(shimmed[0]); i++) {
        void *sym = dlsym(RTLD_DEFAULT, shimmed[i]);
        Dl_info sym_info;
        char sym_real[PATH_MAX];
        if (!sym || !dladdr(sym, &sym_info) || !sym_info.dli_fname ||
            !realpath(sym_info.dli_fname, sym_real)) {
            fprintf(stderr, "cannot resolve %s owner\n", shimmed[i]);
            return 3;
        }
        if (strcmp(sym_real, shim_real) != 0) {
            fprintf(stderr, "%s resolved to %s, expected shim %s\n",
                    shimmed[i], sym_real, shim_real);
            return 3;
        }
    }
    return 0;
}

static uint64_t f64_to_u64(double x)
{
    uint64_t bits;
    memcpy(&bits, &x, sizeof bits);
    return bits;
}

static double hex_to_f64(const char *hex)
{
    char *end = NULL;
    uint64_t bits = strtoull(hex, &end, 16);
    if (!end || *end != '\0') {
        fprintf(stderr, "invalid hex binary64: %s\n", hex);
        exit(2);
    }
    double x;
    memcpy(&x, &bits, sizeof x);
    return x;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "usage: %s <tile.dt2> <expected_libgdal>\n", argv[0]);
        return 2;
    }
    const char *release = GDALVersionInfo("RELEASE_NAME");
    if (!release || strcmp(release, "3.10.3") != 0) {
        fprintf(stderr, "GDAL 3.10.3 required, found %s\n", release ? release : "null");
        return 3;
    }
    const char *pip = CPLGetConfigOption("DTED_APPLY_PIXEL_IS_POINT", NULL);
    if (!pip || strcmp(pip, "FALSE") != 0) {
        fprintf(stderr, "DTED_APPLY_PIXEL_IS_POINT=FALSE required, found %s\n", pip ? pip : "unset");
        return 3;
    }
    int pin_status = verify_runtime_pins(argv[2]);
    if (pin_status != 0) {
        return pin_status;
    }

    GDALAllRegister();
    const char *drivers[] = {"DTED", NULL};
    GDALDatasetH ds = GDALOpenEx(argv[1], GDAL_OF_RASTER, drivers, NULL, NULL);
    if (!ds) {
        fprintf(stderr, "GDALOpenEx failed on %s\n", argv[1]);
        return 1;
    }
    double gt[6], inverse[6];
    if (GDALGetGeoTransform(ds, gt) != CE_None || !GDALInvGeoTransform(gt, inverse)) {
        fprintf(stderr, "GDAL geo-transform failed on %s\n", argv[1]);
        GDALClose(ds);
        return 1;
    }
    GDALRasterBandH band = GDALGetRasterBand(ds, 1);

    int epoch_index;
    char lon_hex[32], lat_hex[32];
    while (scanf("%d %31s %31s", &epoch_index, lon_hex, lat_hex) == 3) {
        double lon = hex_to_f64(lon_hex);
        double lat = hex_to_f64(lat_hex);
        double pixel = 0.0, line = 0.0, height = 0.0;
        GDALApplyGeoTransform(inverse, lon, lat, &pixel, &line);
        if (GDALRasterInterpolateAtPoint(band, pixel, line, GRIORA_Bilinear, &height, NULL) != CE_None) {
            fprintf(stderr, "GDALRasterInterpolateAtPoint failed at epoch %d\n", epoch_index);
            GDALClose(ds);
            return 1;
        }
        printf("%d %016" PRIx64 " %016" PRIx64 " %016" PRIx64 "\n",
               epoch_index, f64_to_u64(height), f64_to_u64(pixel), f64_to_u64(line));
    }

    GDALClose(ds);
    return feof(stdin) ? 0 : 1;
}
