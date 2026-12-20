/* RTKLIB demo5 `readrnx` on a RINEX observation file and a navigation file.
 *
 * Measurements, one file read per call, each freeing what it read:
 *   obs        readrnx(path, 1, "", &obs, NULL, &sta)
 *   nav        readrnx(path, 1, "", NULL, &nav, NULL)
 *   nav-store  the same read, then uniqnav, which sorts and de-duplicates the
 *              records before any ephemeris is evaluated
 *
 * usage:
 *   rtklib_rinex_read warm obs|nav|nav-store <path> <warmup> <min> <max> <min_ms>
 *   rtklib_rinex_read cold obs|nav|nav-store <path>
 *   rtklib_rinex_read dump obs|nav <path> <output>
 *
 * `dump obs` writes one line per stored slot of every record:
 *   <epoch> <sat> <slot> <code> <P bits> <L bits> <D float bits> <SNR float bits> <LLI>
 * `dump nav` writes the record count of each system.
 */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <string.h>

#include "rtklib.h"
#include "bench_timing.h"

int showmsg(const char *format, ...) { (void)format; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

typedef struct {
    const char *path;
    double check;
} reader_t;

static void read_obs(void *ctx, long index)
{
    reader_t *r = ctx;
    obs_t obs = {0};
    sta_t sta;
    (void)index;
    memset(&sta, 0, sizeof(sta));
    if (readrnx(r->path, 1, "", &obs, NULL, &sta) <= 0) exit(1);
    r->check += obs.n;
    freeobs(&obs);
}

static void read_nav(void *ctx, long index)
{
    reader_t *r = ctx;
    nav_t nav = {0};
    (void)index;
    if (readrnx(r->path, 1, "", NULL, &nav, NULL) <= 0) exit(1);
    r->check += nav.n + nav.ng + nav.ns;
    freenav(&nav, 0xFF);
}

static void read_nav_store(void *ctx, long index)
{
    reader_t *r = ctx;
    nav_t nav = {0};
    (void)index;
    if (readrnx(r->path, 1, "", NULL, &nav, NULL) <= 0) exit(1);
    uniqnav(&nav);
    r->check += nav.n + nav.ng + nav.ns;
    freenav(&nav, 0xFF);
}

static bench_fn reader(const char *what)
{
    if (!strcmp(what, "obs")) return read_obs;
    if (!strcmp(what, "nav")) return read_nav;
    if (!strcmp(what, "nav-store")) return read_nav_store;
    fprintf(stderr, "unknown measurement %s\n", what);
    exit(2);
}

/* The RINEX satellite token; satno2id names an SBAS satellite by its PRN. */
static void sat_token(int sat, char *id)
{
    int prn;
    if (satsys(sat, &prn) == SYS_SBS) {
        snprintf(id, 8, "S%02d", prn - 100);
    } else {
        satno2id(sat, id);
    }
}

static void put_bits(FILE *out, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    fprintf(out, " %016" PRIx64, bits);
}

static void put_float_bits(FILE *out, float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    fprintf(out, " %08" PRIx32, bits);
}

static void dump_obs(const char *path, const char *output)
{
    obs_t obs = {0};
    sta_t sta;
    FILE *out = fopen(output, "w");
    int i, j;
    memset(&sta, 0, sizeof(sta));
    if (!out || readrnx(path, 1, "", &obs, NULL, &sta) <= 0) exit(1);
    for (i = 0; i < obs.n; i++) {
        const obsd_t *d = obs.data + i;
        double ep[6];
        char id[8];
        time2epoch(d->time, ep);
        sat_token(d->sat, id);
        for (j = 0; j < NFREQ + NEXOBS; j++) {
            if (d->P[j] == 0.0 && d->L[j] == 0.0 && d->D[j] == 0.0f && d->SNR[j] == 0.0f &&
                d->LLI[j] == 0 && d->code[j] == 0) {
                continue;
            }
            fprintf(out, "%04d-%02d-%02dT%02d:%02d:%010.7f %s %d %s", (int)ep[0], (int)ep[1],
                    (int)ep[2], (int)ep[3], (int)ep[4], ep[5], id, j,
                    d->code[j] ? code2obs(d->code[j]) : "-");
            put_bits(out, d->P[j]);
            put_bits(out, d->L[j]);
            put_float_bits(out, d->D[j]);
            put_float_bits(out, d->SNR[j]);
            fprintf(out, " %d\n", d->LLI[j]);
        }
    }
    freeobs(&obs);
    fclose(out);
}

static void count(int *counts, int sat)
{
    switch (satsys(sat, NULL)) {
        case SYS_GPS: counts[0]++; break;
        case SYS_GLO: counts[1]++; break;
        case SYS_GAL: counts[2]++; break;
        case SYS_QZS: counts[3]++; break;
        case SYS_CMP: counts[4]++; break;
        case SYS_IRN: counts[5]++; break;
        case SYS_SBS: counts[6]++; break;
        default: counts[7]++; break;
    }
}

static void dump_nav(const char *path, const char *output)
{
    static const char *names[] = {"G", "R", "E", "J", "C", "I", "S", "other"};
    nav_t nav = {0};
    FILE *out = fopen(output, "w");
    int counts[8] = {0}, i;
    if (!out || readrnx(path, 1, "", NULL, &nav, NULL) <= 0) exit(1);
    for (i = 0; i < nav.n; i++) count(counts, nav.eph[i].sat);
    for (i = 0; i < nav.ng; i++) count(counts, nav.geph[i].sat);
    for (i = 0; i < nav.ns; i++) count(counts, nav.seph[i].sat);
    for (i = 0; i < 8; i++) fprintf(out, "%s %d\n", names[i], counts[i]);
    freenav(&nav, 0xFF);
    fclose(out);
}

int main(int argc, char **argv)
{
    reader_t r = {0};
    if (argc == 8 && !strcmp(argv[1], "warm")) {
        bench_plan plan = bench_plan_from_args(argv + 4);
        r.path = argv[3];
        bench_measure(argv[2], 1, reader(argv[2]), &r, plan);
    } else if (argc == 4 && !strcmp(argv[1], "cold")) {
        r.path = argv[3];
        reader(argv[2])(&r, 0);
    } else if (argc == 5 && !strcmp(argv[1], "dump") && !strcmp(argv[2], "obs")) {
        dump_obs(argv[3], argv[4]);
    } else if (argc == 5 && !strcmp(argv[1], "dump") && !strcmp(argv[2], "nav")) {
        dump_nav(argv[3], argv[4]);
    } else {
        fprintf(stderr, "usage: see the header of rtklib_rinex_read.c\n");
        return 2;
    }
    fprintf(stderr, "checksum %.17g\n", r.check);
    return 0;
}
