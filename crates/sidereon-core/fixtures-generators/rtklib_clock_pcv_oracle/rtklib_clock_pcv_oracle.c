/*
 * RTKLIB demo5 precise-clock and antenna phase-centre-variation reference.
 *
 *   rtklib_clock_pcv_oracle clock <label> <rinex-clock-file>
 *   rtklib_clock_pcv_oracle pcv <label> <antex-file>
 *   rtklib_clock_pcv_oracle synthetic < cases
 *
 * `clock` reads the file with the unmodified `readrnxc` and evaluates the
 * unmodified static `pephclk` (this translation unit includes `preceph.c`) for
 * every satellite the file holds at a set of query epochs: every epoch of the
 * product, five offsets inside every interval between consecutive epochs, and
 * offsets before the first and after the last epoch on both sides of
 * `pephclk`'s 900 s limit (MAXDTE). Each query is evaluated twice: against the
 * product as read (`full`), and against the same product holding only that
 * satellite's epochs (`own`), which is the product `readrnxc` builds from a file
 * whose only clock records are that satellite's. `pephclk` returns 1 without
 * writing a clock when the query is outside the product or the product has
 * fewer than two epochs (`none`), 0 on an outage or a zero clock (`outage`), and
 * otherwise the clock (its binary64 bits); `own` holds 0 where it gives the same
 * result as `full`. Every query offset is a dyadic
 * number of seconds with at most ten decimal places, so the civil label printed
 * for it states the `gtime_t` exactly.
 *
 * `synthetic` reads one case per line from standard input,
 *
 *   <name> <c0> <c1> <t0> <t1> translated
 *   <name> <c0> <c1> <t0> <t1> <query> <sample0> <sample1>
 *
 * with the satellite clocks `c0`, `c1` and the elapsed seconds `t0`, `t1` from
 * each sample to the query as binary64 bits, and each epoch as `<time>:<sec>`, the
 * `gtime_t` whole seconds in decimal and its fraction as binary64 bits. It
 * populates two clock records in `nav_t.pclk` with the clocks at the samples
 * (`readrnxc` holds a missing clock as zero) and evaluates the unmodified
 * `pephclk` at the query. A `translated` case places the query at 2026-05-13
 * 00:00:00 plus a fraction and each sample at a whole second plus a fraction in
 * [0, 1) such that `timediff` from it to the query is the given offset. In both
 * forms the case is refused unless `timediff` gives `t0` and `t1` bit for bit.
 * Each line of output is one JSON object: the epochs evaluated, the offsets,
 * `pephclk`'s status (`clock` when it returns 1 and writes a clock, `none` when it
 * returns 1 without one, `outage` when it returns 0) and the clock's bits.
 *
 * `pcv` reads the file with the unmodified `readpcv`. For each receiver antenna
 * it evaluates `antmodel` with a zero antenna delta and the antenna's offsets
 * set to zero, so `dant` is the `interpvar` term alone, at elevations whose
 * zenith angles `90 - el*R2D` cover the 5-degree grid; for each satellite
 * antenna it evaluates `antmodel_s` at nadir angles covering the 1-degree grid.
 * It records the angle each function hands its interpolation (the zenith angle,
 * or `nadir*R2D` before `antmodel_s` scales it by 5) and the value for the first
 * three frequency slots, as binary64 bits, or null for a slot the file gives no
 * values (`readantex` leaves it zero).
 */
#include "preceph.c"

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

/* postpos.c calls these interface hooks; the oracle shows no progress. */
extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static void print_bits(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void print_epoch(gtime_t t)
{
    double ep[6];
    time2epoch(t, ep);
    printf("[%d,%d,%d,%d,%d,%.17g]", (int)ep[0], (int)ep[1], (int)ep[2], (int)ep[3],
           (int)ep[4], ep[5]);
}

#define MAX_QUERIES 4096

static int add_query(gtime_t *queries, int count, gtime_t base, double offset)
{
    if (count >= MAX_QUERIES) {
        fprintf(stderr, "too many queries\n");
        exit(1);
    }
    queries[count] = timeadd(base, offset);
    return count + 1;
}

/* `pephclk` for one satellite: 0 with `dts` NaN for "outage", 1 with `dts` NaN for
 * "none", 1 with the clock otherwise. */
static int eval_pephclk(gtime_t time, int sat, const nav_t *nav, double *dts)
{
    double clock[2] = {NAN, NAN}, var = 0.0;
    int stat = pephclk(time, sat, nav, clock, &var);
    *dts = stat ? clock[0] : NAN;
    return stat;
}

static void print_pephclk(int stat, double dts)
{
    if (!stat) {
        printf("\"outage\"");
    } else if (isnan(dts)) {
        printf("\"none\"");
    } else {
        print_bits(dts);
    }
}

static int run_clock(const char *label, const char *file)
{
    static const double edge_offsets[] = {1.0, 450.0, 899.5, 900.0, 900.5, 1800.0};
    static const double interior_fractions[] = {0.5, 0.25, 0.4453125};
    static gtime_t queries[MAX_QUERIES];
    static nav_t nav, own;
    int i, j, k, sat, count = 0, first = 1;
    char id[8];

    if (readrnxc(file, &nav) <= 0) {
        printf("{\"label\":\"%s\",\"epochs\":[],\"queries\":[],\"satellites\":[]}", label);
        return 0;
    }
    for (k = 0; k < nav.nc; k++) {
        count = add_query(queries, count, nav.pclk[k].time, 0.0);
        if (k + 1 < nav.nc) {
            double span = timediff(nav.pclk[k + 1].time, nav.pclk[k].time);
            for (i = 0; i < 3; i++) {
                count = add_query(queries, count, nav.pclk[k].time,
                                  span * interior_fractions[i]);
            }
            count = add_query(queries, count, nav.pclk[k].time, 0.0009765625);
            count = add_query(queries, count, nav.pclk[k].time, span - 0.0009765625);
        }
    }
    for (i = 0; i < 6; i++) {
        count = add_query(queries, count, nav.pclk[0].time, -edge_offsets[i]);
        count = add_query(queries, count, nav.pclk[nav.nc - 1].time, edge_offsets[i]);
    }

    printf("{\"label\":\"%s\",\"epochs\":[", label);
    for (k = 0; k < nav.nc; k++) {
        if (k) putchar(',');
        print_epoch(nav.pclk[k].time);
    }
    printf("],\"queries\":[");
    for (j = 0; j < count; j++) {
        if (j) putchar(',');
        print_epoch(queries[j]);
    }
    printf("],\"satellites\":[");
    own.pclk = (pclk_t *)malloc(sizeof(pclk_t) * nav.nc);
    if (!own.pclk) {
        fprintf(stderr, "allocation failed\n");
        return 1;
    }
    for (sat = 1; sat <= MAXSAT; sat++) {
        own.nc = 0;
        for (k = 0; k < nav.nc; k++) {
            if (nav.pclk[k].clk[sat - 1][0] != 0.0) own.pclk[own.nc++] = nav.pclk[k];
        }
        if (!own.nc) continue;
        own.ncmax = own.nc;
        satno2id(sat, id);
        printf("%s{\"sat\":\"%s\",\"samples\":[", first ? "" : ",", id);
        first = 0;
        for (k = 0; k < nav.nc; k++) {
            if (k) putchar(',');
            if (nav.pclk[k].clk[sat - 1][0] == 0.0) {
                printf("null");
            } else {
                print_bits(nav.pclk[k].clk[sat - 1][0]);
            }
        }
        printf("],\"full\":[");
        for (j = 0; j < count; j++) {
            double dts;
            int stat = eval_pephclk(queries[j], sat, &nav, &dts);
            if (j) putchar(',');
            print_pephclk(stat, dts);
        }
        /* 0 where the satellite's own epochs give the same result as the product. */
        printf("],\"own\":[");
        for (j = 0; j < count; j++) {
            double full_dts, own_dts;
            int full_stat = eval_pephclk(queries[j], sat, &nav, &full_dts);
            int own_stat = eval_pephclk(queries[j], sat, &own, &own_dts);
            if (j) putchar(',');
            if (full_stat == own_stat && memcmp(&full_dts, &own_dts, sizeof(double)) == 0) {
                putchar('0');
            } else {
                print_pephclk(own_stat, own_dts);
            }
        }
        printf("]}");
    }
    printf("]}");
    free(own.pclk);
    return 0;
}

static uint64_t bits_of(double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static double from_bits(uint64_t bits)
{
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int read_bits(const char *text, double *value)
{
    char *end;
    uint64_t bits = strtoull(text, &end, 16);
    if (end == text || *end) return 0;
    *value = from_bits(bits);
    return 1;
}

/* `<time>:<sec>`: whole seconds in decimal and the fraction's binary64 bits. */
static int read_epoch(const char *text, gtime_t *t)
{
    char *end;
    long long whole = strtoll(text, &end, 10);
    if (end == text || *end != ':' || !read_bits(end + 1, &t->sec)) return 0;
    t->time = (time_t)whole;
    return t->sec >= 0.0 && t->sec < 1.0;
}

/* A sample a whole second plus a fraction in [0, 1) from `query` whose `timediff`
 * to `query` is `offset` bit for bit. */
static int place_sample(gtime_t query, double offset, gtime_t *sample)
{
    double whole = floor(offset - query.sec);
    int d;
    for (d = -1; d <= 2; d++) {
        gtime_t candidate;
        candidate.time = query.time - (time_t)(whole + d);
        candidate.sec = (difftime(query.time, candidate.time) + query.sec) - offset;
        if (candidate.sec >= 0.0 && candidate.sec < 1.0 &&
            bits_of(timediff(query, candidate)) == bits_of(offset)) {
            *sample = candidate;
            return 1;
        }
    }
    return 0;
}

/* Epochs whose `timediff` offsets are `t0` and `t1`: the query at 2026-05-13
 * 00:00:00, or that plus the fraction of `t0`, and the samples placed from it. */
static int translated_epochs(double t0, double t1, gtime_t *query, gtime_t *s0, gtime_t *s1)
{
    static const double base_ep[6] = {2026, 5, 13, 0, 0, 0};
    double fractions[2];
    int i;
    fractions[0] = 0.0;
    fractions[1] = t0 - floor(t0);
    for (i = 0; i < 2; i++) {
        *query = epoch2time(base_ep);
        query->sec = fractions[i];
        if (place_sample(*query, t0, s0) && place_sample(*query, t1, s1)) return 1;
    }
    return 0;
}

static void print_gtime(gtime_t t)
{
    printf("[%lld,", (long long)t.time);
    print_bits(t.sec);
    putchar(']');
}

static int run_synthetic(void)
{
    static pclk_t pclk[2];
    static nav_t nav;
    static const uint64_t unwritten = 0x7ff8000000c10c4bULL;
    char line[512], name[128], c0_text[32], c1_text[32], t0_text[32], t1_text[32];
    char e0[64], e1[64], e2[64];
    int line_no = 0;

    nav.pclk = pclk;
    nav.nc = nav.ncmax = 2;
    while (fgets(line, sizeof(line), stdin)) {
        double c0, c1, t0, t1, clock[2], var = 0.0;
        gtime_t query, s0, s1;
        int fields, stat, translated;
        line_no++;
        fields = sscanf(line, "%127s %31s %31s %31s %31s %63s %63s %63s", name, c0_text,
                        c1_text, t0_text, t1_text, e0, e1, e2);
        translated = fields == 6 && !strcmp(e0, "translated");
        if (!(translated || fields == 8) || !read_bits(c0_text, &c0) ||
            !read_bits(c1_text, &c1) || !read_bits(t0_text, &t0) || !read_bits(t1_text, &t1)) {
            fprintf(stderr, "synthetic line %d: malformed\n", line_no);
            return 1;
        }
        if (translated) {
            if (!translated_epochs(t0, t1, &query, &s0, &s1)) {
                fprintf(stderr, "%s: no epochs give the offsets\n", name);
                return 1;
            }
        } else if (!read_epoch(e0, &query) || !read_epoch(e1, &s0) || !read_epoch(e2, &s1)) {
            fprintf(stderr, "%s: malformed epoch\n", name);
            return 1;
        }
        /* The result is attributed to the case only where RTKLIB measures its
         * offsets. */
        if (bits_of(timediff(query, s0)) != bits_of(t0) ||
            bits_of(timediff(query, s1)) != bits_of(t1)) {
            fprintf(stderr, "%s: timediff does not give the offsets\n", name);
            return 1;
        }
        memset(pclk, 0, sizeof(pclk));
        pclk[0].time = s0;
        pclk[1].time = s1;
        pclk[0].clk[0][0] = c0;
        pclk[1].clk[0][0] = c1;
        clock[0] = clock[1] = from_bits(unwritten);
        stat = pephclk(query, 1, &nav, clock, &var);
        printf("{\"name\":\"%s\",\"translated\":%s,\"rtklib_epochs\":[", name,
               translated ? "true" : "false");
        print_gtime(query);
        putchar(',');
        print_gtime(s0);
        putchar(',');
        print_gtime(s1);
        printf("],\"t0\":");
        print_bits(timediff(query, s0));
        printf(",\"t1\":");
        print_bits(timediff(query, s1));
        if (!stat) {
            printf(",\"status\":\"outage\",\"dts\":null}\n");
        } else if (bits_of(clock[0]) == unwritten) {
            printf(",\"status\":\"none\",\"dts\":null}\n");
        } else {
            printf(",\"status\":\"clock\",\"dts\":");
            print_bits(clock[0]);
            printf("}\n");
        }
    }
    return 0;
}

static int run_pcv(const char *label, const char *file)
{
    pcvs_t pcvs = {0};
    double del[3] = {0.0, 0.0, 0.0}, angles[256], values[NFREQ][256], dant[NFREQ];
    int i, f, n, a;

    if (!readpcv(file, &pcvs)) {
        fprintf(stderr, "readpcv failed on %s\n", file);
        return 1;
    }
    printf("{\"label\":\"%s\",\"antennas\":[", label);
    for (i = 0; i < pcvs.n; i++) {
        pcv_t pcv = pcvs.pcv[i];
        char id[8] = "";
        n = 0;
        memset(pcv.off, 0, sizeof(pcv.off));
        if (pcv.sat) {
            satno2id(pcv.sat, id);
            for (a = 0; a <= 36; a++) angles[n++] = 0.5 * a;
            angles[n++] = 0.1;
            angles[n++] = 3.3;
            angles[n++] = 9.87654321;
            angles[n++] = 13.999;
            for (a = 0; a < n; a++) {
                double nadir = angles[a] * D2R;
                angles[a] = nadir * R2D;
                antmodel_s(&pcv, nadir, dant);
                for (f = 0; f < NFREQ; f++) values[f][a] = dant[f];
            }
        } else {
            for (a = 0; a <= 90; a++) angles[n++] = a;
            angles[n++] = 0.1;
            angles[n++] = 2.6;
            angles[n++] = 47.123456789;
            angles[n++] = 84.99;
            angles[n++] = 89.9;
            for (a = 0; a < n; a++) {
                double azel[2];
                azel[0] = 0.0;
                azel[1] = (90.0 - angles[a]) * D2R;
                angles[a] = 90.0 - azel[1] * R2D;
                antmodel(&pcv, del, azel, 1, dant);
                for (f = 0; f < NFREQ; f++) values[f][a] = dant[f];
            }
        }
        printf("%s{\"type\":\"%s\",\"code\":\"%s\",\"sat\":\"%s\",\"angles_deg\":[",
               i ? "," : "", pcv.type, pcv.code, id);
        for (a = 0; a < n; a++) {
            if (a) putchar(',');
            print_bits(angles[a]);
        }
        printf("],\"pcv_m\":[");
        for (f = 0; f < 3; f++) {
            int k, stated = 0;
            if (f) putchar(',');
            for (k = 0; k < 19; k++) stated |= pcvs.pcv[i].var[f][k] != 0.0;
            if (!stated) {
                printf("null");
                continue;
            }
            putchar('[');
            for (a = 0; a < n; a++) {
                if (a) putchar(',');
                print_bits(values[f][a]);
            }
            putchar(']');
        }
        printf("]}");
    }
    printf("]}");
    free_pcvs(&pcvs);
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "clock")) return run_clock(argv[2], argv[3]);
    if (argc == 4 && !strcmp(argv[1], "pcv")) return run_pcv(argv[2], argv[3]);
    if (argc == 2 && !strcmp(argv[1], "synthetic")) return run_synthetic();
    fprintf(stderr, "usage: %s clock|pcv <label> <file> | %s synthetic\n", argv[0], argv[0]);
    return 2;
}
