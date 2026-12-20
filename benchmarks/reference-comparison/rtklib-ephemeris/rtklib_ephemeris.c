/* RTKLIB demo5 satellite placement for every listed satellite at every 30 s
 * epoch of 2020-06-25 (GPST).
 *
 *   broadcast  satposs(t, obs, n, nav, EPHOPT_BRDC, ...) with one observation
 *              per satellite at t carrying a 22 000 km pseudorange: the clock
 *              is read at t - P/c, the state at that epoch less the clock,
 *              both from the ephemeris selected at t. Navigation data from
 *              readrnx and uniqnav.
 *   sp3        peph2pos(t, sat, nav, 0, ...) for each satellite (centre of
 *              mass, SP3 clocks with the relativistic term). Product from
 *              readsp3(path, nav, 0).
 *
 * One call ("epoch") places every satellite at one epoch; "day" places them at
 * all 2880 epochs. Satellites are read, one RINEX token per line, from <sats>.
 *
 * usage:
 *   rtklib_ephemeris warm broadcast|sp3 epoch|day <product> <sats> <warmup> <min> <max> <min_ms>
 *   rtklib_ephemeris cold broadcast|sp3 <product> <sats>
 *   rtklib_ephemeris dump broadcast|sp3 <product> <sats> <output>
 *
 * `dump` writes, for each epoch and satellite,
 *   <epoch> <sat> <status> <x> <y> <z> <vx> <vy> <vz> <clock> <clock rate>
 * with each present number as binary64 bits and `-` where an SP3 state has no
 * clock (dts[0] == 0 and dts[1] == 0). Status is 0 where no state was placed, 1
 * where one was, 2 for a broadcast state that RTKLIB `satexclude` rejects for
 * positioning (unhealthy, or an ephemeris variance above MAX_VAR_EPH), and 3
 * for an SP3 state with a clock at t but no clock at t + 1 ms (where `peph2pos`
 * forms dts[1] against its missing-clock sentinel).
 */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <string.h>

#include "rtklib.h"
#include "bench_timing.h"

#define EPOCHS 2880
#define STEP_S 30.0
#define PSEUDORANGE_M 22000000.0

int showmsg(const char *format, ...) { (void)format; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

typedef struct {
    int sp3;
    nav_t nav;
    int n;
    int sat[2 * MAXOBS];
    char token[2 * MAXOBS][8];
    gtime_t time[EPOCHS];
    obsd_t obs[2 * MAXOBS];
    double rs[6 * 2 * MAXOBS], dts[2 * 2 * MAXOBS], var[2 * MAXOBS];
    int svh[2 * MAXOBS], ok[2 * MAXOBS];
    double check;
} placement_t;

static void load(placement_t *p, const char *kind, const char *product, const char *sats)
{
    const double start[6] = {2020, 6, 25, 0, 0, 0};
    char line[64];
    FILE *list = fopen(sats, "r");
    int k;

    memset(p, 0, sizeof(*p));
    p->sp3 = !strcmp(kind, "sp3");
    if (!p->sp3 && strcmp(kind, "broadcast")) exit(2);
    if (!list) exit(1);
    while (fgets(line, sizeof(line), list)) {
        char token[8] = "";
        int sat;
        if (sscanf(line, "%7s", token) != 1) continue;
        if (!(sat = satid2no(token))) {
            fprintf(stderr, "RTKLIB has no satellite number for %s\n", token);
            continue;
        }
        if (p->n >= 2 * MAXOBS) exit(1);
        strcpy(p->token[p->n], token);
        p->sat[p->n++] = sat;
    }
    fclose(list);
    if (p->sp3) {
        readsp3(product, &p->nav, 0);
        if (p->nav.ne <= 0) exit(1);
    } else {
        if (readrnx(product, 1, "", NULL, &p->nav, NULL) <= 0) exit(1);
        uniqnav(&p->nav);
    }
    for (k = 0; k < EPOCHS; k++) p->time[k] = timeadd(epoch2time(start), STEP_S * k);
    for (k = 0; k < p->n; k++) {
        p->obs[k].sat = (uint8_t)p->sat[k];
        p->obs[k].rcv = 1;
        p->obs[k].P[0] = PSEUDORANGE_M;
    }
}

static void place(placement_t *p, int epoch)
{
    gtime_t t = p->time[epoch];
    int i;
    if (p->sp3) {
        for (i = 0; i < p->n; i++) {
            p->ok[i] = peph2pos(t, p->sat[i], &p->nav, 0, p->rs + 6 * i, p->dts + 2 * i,
                                p->var + i);
        }
    } else {
        for (i = 0; i < p->n; i++) p->obs[i].time = t;
        satposs(t, p->obs, p->n, &p->nav, EPHOPT_BRDC, p->rs, p->dts, p->var, p->svh);
    }
    p->check += p->rs[0];
}

static void one_epoch(void *ctx, long index)
{
    placement_t *p = ctx;
    place(p, (int)(index % EPOCHS));
}

static void whole_day(void *ctx, long index)
{
    placement_t *p = ctx;
    int k;
    (void)index;
    for (k = 0; k < EPOCHS; k++) place(p, k);
}

static void put_bits(FILE *out, double value)
{
    uint64_t bits;
    memcpy(&bits, &value, sizeof(bits));
    fprintf(out, " %016" PRIx64, bits);
}

static void dump(placement_t *p, const char *path)
{
    FILE *out = fopen(path, "w");
    int k, i, j;
    if (!out) exit(1);
    for (k = 0; k < EPOCHS; k++) {
        double ep[6];
        place(p, k);
        time2epoch(p->time[k], ep);
        for (i = 0; i < p->n; i++) {
            const double *rs = p->rs + 6 * i;
            int ok = p->sp3 ? p->ok[i] : (rs[0] != 0.0 || rs[1] != 0.0 || rs[2] != 0.0);
            int status = ok ? 1 : 0;
            int sp3_no_clock = 0;
            /* A broadcast state RTKLIB places but its own satexclude rejects for
               positioning: unhealthy, or an ephemeris variance above MAX_VAR_EPH. */
            if (ok && !p->sp3 && satexclude(p->sat[i], p->var[i], p->svh[i], NULL)) status = 2;
            /* An SP3 state whose clock is absent at t (peph2pos zeroes both dts[0]
               and dts[1]), or present at t but absent at t + 1 ms (peph2pos forms
               dts[1] = (0 - dtss[0]) / 1e-3 against the missing-clock sentinel). */
            if (ok && p->sp3) {
                if (p->dts[2 * i] == 0.0 && p->dts[2 * i + 1] == 0.0) {
                    sp3_no_clock = 1;
                } else {
                    double rs_next[6], dts_next[2], var_next;
                    if (peph2pos(timeadd(p->time[k], 1e-3), p->sat[i], &p->nav, 0,
                                 rs_next, dts_next, &var_next) &&
                        dts_next[0] == 0.0 && dts_next[1] == 0.0) {
                        status = 3;
                    }
                }
            }
            fprintf(out, "%04d-%02d-%02dT%02d:%02d:%02d %s %d", (int)ep[0], (int)ep[1],
                    (int)ep[2], (int)ep[3], (int)ep[4], (int)ep[5], p->token[i], status);
            for (j = 0; j < 6; j++) put_bits(out, ok ? rs[j] : 0.0);
            if (sp3_no_clock) {
                fputs(" - -", out);
            } else {
                put_bits(out, ok ? p->dts[2 * i] : 0.0);
                put_bits(out, ok ? p->dts[2 * i + 1] : 0.0);
            }
            fputc('\n', out);
        }
    }
    fclose(out);
}

int main(int argc, char **argv)
{
    static placement_t p;
    if (argc == 10 && !strcmp(argv[1], "warm")) {
        bench_plan plan = bench_plan_from_args(argv + 6);
        load(&p, argv[2], argv[4], argv[5]);
        if (!strcmp(argv[3], "epoch")) {
            bench_measure("epoch", 1, one_epoch, &p, plan);
        } else if (!strcmp(argv[3], "day")) {
            bench_measure("day", EPOCHS, whole_day, &p, plan);
        } else {
            return 2;
        }
    } else if (argc == 5 && !strcmp(argv[1], "cold")) {
        load(&p, argv[2], argv[3], argv[4]);
        place(&p, 0);
    } else if (argc == 6 && !strcmp(argv[1], "dump")) {
        load(&p, argv[2], argv[3], argv[4]);
        dump(&p, argv[5]);
    } else {
        fprintf(stderr, "usage: see the header of rtklib_ephemeris.c\n");
        return 2;
    }
    fprintf(stderr, "checksum %.17g satellites %d\n", p.check, p.n);
    return 0;
}
