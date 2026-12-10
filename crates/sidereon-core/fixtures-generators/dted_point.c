#include "gdal.h"
#include <stdio.h>
#include <stdlib.h>

/* dted_point TILE LON LAT [PIXEL LINE]

   Prints GDAL's bilinear height at LON, LAT, then the pixel and line that
   GDAL's inverse DTED geotransform gives for that position, as hex floats.
   Pixel and line are measured from the outer corner of the NW pixel, so a
   posting centre lies at a whole number plus one half. With PIXEL and LINE,
   GDALRasterInterpolateAtPoint is evaluated there instead; the printed pixel
   and line are still the inverse transform's. */
int main(int argc, char **argv)
{
    if (argc != 4 && argc != 6) return 1;
    GDALAllRegister();
    const char *drivers[] = {"DTED", NULL};
    GDALDatasetH ds = GDALOpenEx(argv[1], GDAL_OF_RASTER, drivers, NULL, NULL);
    if (!ds) return 1;

    double gt[6], inverse[6], pixel, line, height;
    if (GDALGetGeoTransform(ds, gt) != CE_None || !GDALInvGeoTransform(gt, inverse))
        return 1;
    double lon = strtod(argv[2], NULL), lat = strtod(argv[3], NULL);
    GDALApplyGeoTransform(inverse, lon, lat, &pixel, &line);
    double at_pixel = pixel, at_line = line;
    if (argc == 6) {
        at_pixel = strtod(argv[4], NULL);
        at_line = strtod(argv[5], NULL);
    }
    CPLErr err = GDALRasterInterpolateAtPoint(GDALGetRasterBand(ds, 1), at_pixel, at_line,
                                              GRIORA_Bilinear, &height, NULL);
    GDALClose(ds);
    if (err != CE_None) return 1;
    printf("%a %a %a\n", height, pixel, line);
    return 0;
}
