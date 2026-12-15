/*
 * RTKLIB GPST and BDT week and time of week of one instant.
 *
 * Reads `gps WEEK TOW` lines on standard input and writes, for each, what
 * unmodified RTKLIB (rtklibexplorer/RTKLIB demo5, commit
 * 75a2e56275485b21a67bd35bc94bbeb8936e1a74) returns for it:
 *
 *   t        = gpst2time(WEEK, TOW)
 *   bdt_tow  = time2bdt(gpst2bdt(t), &bdt_week)
 *   back_tow = time2gpst(bdt2gpst(bdt2time(bdt_week, bdt_tow)), &back_week)
 *   offset   = timediff(t, gpst2bdt(t))
 *
 * as one line
 *
 *   gps WEEK TOW_BITS bdt BDT_WEEK BDT_TOW_BITS back BACK_WEEK BACK_TOW_BITS
 *       gpst_minus_bdt OFFSET_BITS
 *
 * where every binary64 is the hexadecimal of its IEEE 754 bits.
 *
 * usage: rtklib_gpst_bdt < cases
 */
#include <float.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"

_Static_assert(FLT_RADIX == 2 && DBL_MANT_DIG == 53 && sizeof(double) == sizeof(uint64_t),
               "binary64 required");

static void hex(double value)
{
    uint64_t word;
    memcpy(&word, &value, sizeof(word));
    printf(" %016" PRIx64, word);
}

int main(void)
{
    char line[256];
    while (fgets(line, sizeof(line), stdin)) {
        char kind[8], tow_text[64];
        int week;
        if (sscanf(line, "%7s %d %63s", kind, &week, tow_text) != 3 || strcmp(kind, "gps")) {
            fprintf(stderr, "unreadable case: %s", line);
            return EXIT_FAILURE;
        }
        char *end;
        const double tow = strtod(tow_text, &end);
        if (*end != '\0') {
            fprintf(stderr, "unreadable time of week: %s\n", tow_text);
            return EXIT_FAILURE;
        }
        const gtime_t t = gpst2time(week, tow);
        int bdt_week, back_week;
        const double bdt_tow = time2bdt(gpst2bdt(t), &bdt_week);
        const double back_tow = time2gpst(bdt2gpst(bdt2time(bdt_week, bdt_tow)), &back_week);
        const double offset = timediff(t, gpst2bdt(t));

        printf("gps %d", week);
        hex(tow);
        printf(" bdt %d", bdt_week);
        hex(bdt_tow);
        printf(" back %d", back_week);
        hex(back_tow);
        printf(" gpst_minus_bdt");
        hex(offset);
        printf("\n");
    }
    return EXIT_SUCCESS;
}
