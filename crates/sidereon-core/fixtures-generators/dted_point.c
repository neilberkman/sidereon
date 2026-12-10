#include "gdal.h"
#include <stdio.h>
#include <stdlib.h>

/* One-degree DTED tiles share their outermost postings, and DTED registers
   each posting at its coordinate. A whole-degree coordinate therefore lies
   exactly on the first or last posting on that axis, including where
   evaluating the inverse affine transform leaves it a few ulps away. */
static double posting_pixel(double coordinate, double pixel, int count)
{
    if (coordinate == (int)coordinate)
        return pixel < 1.0 ? 0.5 : count - 0.5;
    return pixel;
}

/* Longitude and latitude refer to posting centres. GDAL's inverse transform
   returns pixel and line measured from the outer corner of the NW pixel. */
int main(int argc, char **argv)
{
    if (argc != 4) return 1;
    GDALAllRegister();
    const char *drivers[] = {"DTED", NULL};
    GDALDatasetH ds = GDALOpenEx(argv[1], GDAL_OF_RASTER, drivers, NULL, NULL);
    if (!ds) return 1;

    double gt[6], inverse[6], pixel, line, height;
    if (GDALGetGeoTransform(ds, gt) != CE_None || !GDALInvGeoTransform(gt, inverse))
        return 1;
    double lon = strtod(argv[2], NULL), lat = strtod(argv[3], NULL);
    GDALApplyGeoTransform(inverse, lon, lat, &pixel, &line);
    pixel = posting_pixel(lon, pixel, GDALGetRasterXSize(ds));
    line = posting_pixel(lat, line, GDALGetRasterYSize(ds));
    CPLErr err = GDALRasterInterpolateAtPoint(GDALGetRasterBand(ds, 1), pixel, line,
                                              GRIORA_Bilinear, &height, NULL);
    GDALClose(ds);
    if (err != CE_None) return 1;
    printf("%a\n", height);
    return 0;
}
