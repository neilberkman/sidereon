#include "rtklib.h"
#include "../rtklib_bits.h"

static int record_lsq(const double *, const double *, int, int, double *, double *);

#define lsq record_lsq
#include "pntpos.c"
#undef lsq

static double estimate_state[NX], prior_state[NX], statistic;
static int updates;

static int record_lsq(const double *h, const double *v, int nx, int nv,
                      double *step, double *covariance)
{
    int status = lsq(h, v, nx, nv, step, covariance);
    if (nx == NX && status == 0) {
        memcpy(prior_state, estimate_state, sizeof prior_state);
        for (int i = 0; i < nx; i++) estimate_state[i] += step[i];
        updates++;
        statistic = dot(v, v, nv);
    }
    return status;
}

int showmsg(const char *message, ...) { (void)message; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

static int emit(const char *name, const obsd_t *obs, int n, const nav_t *nav,
                const prcopt_t *options, const double seed[3])
{
    sol_t result = {{0}};
    ssat_t satellites[MAXSAT] = {{0}};
    char message[256] = "";
    double rs[MAXOBS * 6], dts[MAXOBS * 2], vare[MAXOBS], azel[MAXOBS * 2];
    double residual[MAXOBS + NX], design[(MAXOBS + NX) * NX], variance[MAXOBS + NX], resp[MAXOBS];
    int svh[MAXOBS], vsat[MAXOBS], ns;
    memcpy(result.rr, seed, 3 * sizeof(double));
    memset(estimate_state, 0, sizeof estimate_state);
    memcpy(estimate_state, seed, 3 * sizeof(double));
    updates = 0;
    if (pntpos(obs, n, nav, options, &result, azel, satellites, message) != 1) {
        fprintf(stderr, "%s: %s\n", name, message);
        return 0;
    }

    satposs(obs[0].time, obs, n, nav, options->sateph, rs, dts, vare, svh);
    rescode(updates - 1, obs, n, rs, dts, vare, svh, nav, prior_state, options,
            residual, design, variance, azel, vsat, resp, &ns);
    printf("{\"name\":\"%s\",\"position_m_bits\":", name);
    print_bits_vector(result.rr, 3);
    printf(",\"clock_s_bits\":");
    print_bits_vector(result.dtr, NX - 3);
    printf(",\"iterations\":%d,\"chi_square_bits\":", updates);
    print_bits(statistic);
    printf(",\"observations\":[");
    for (int i = 0; i < n; i++) {
        char id[8];
        satno2id(obs[i].sat, id);
        printf("%s{\"id\":\"%s\",\"pseudorange_m_bits\":", i ? "," : "", id);
        print_bits(obs[i].P[0]);
        putchar('}');
    }
    putchar(']');
    printf(",\"satellites\":[");
    int row = 0;
    for (int i = 0; i < n; i++) {
        if (!vsat[i]) continue;
        char id[8];
        satno2id(obs[i].sat, id);
        printf("%s{\"id\":\"%s\",\"pseudorange_m_bits\":", row ? "," : "", id);
        print_bits(obs[i].P[0]);
        printf(",\"variance_m2_bits\":");
        print_bits(variance[row]);
        printf(",\"residual_m_bits\":");
        print_bits(residual[row]);
        putchar('}');
        row++;
    }
    printf("]}");
    return 1;
}

int main(int argc, char **argv)
{
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t station = {0};
    prcopt_t options = prcopt_default;
    obsd_t epoch[MAXOBS];
    int n = 0;

    if (argc != 4 || readrnx(argv[1], 1, "-GL1C -RL1C", &obs, NULL, &station) <= 0 ||
        readrnx(argv[2], 1, "", NULL, &nav, NULL) <= 0) return 1;
    if (readrnx(argv[3], 1, "", NULL, &nav, NULL) <= 0) return 1;
    const double seed[3] = {0.0};
    options.navsys = SYS_GPS | SYS_GLO;
    options.tropopt = TROPOPT_OFF;
    options.mode = PMODE_SINGLE;
    options.nf = 1;
    options.elmin = 10.0 * D2R;
    options.sateph = EPHOPT_BRDC;
    options.ionoopt = IONOOPT_BRDC;
    sortobs(&obs);
    uniqnav(&nav);
    for (int i = 0; i < obs.n && n < MAXOBS && timediff(obs.data[i].time, obs.data[0].time) == 0.0; i++) {
        if (satsys(obs.data[i].sat, NULL) & options.navsys) epoch[n++] = obs.data[i];
    }
    if (!n) return 1;
    printf("{\"provenance\":{\"revision\":\"968da9a5791bed08767758409664a317cd90a302\","
           "\"generator\":\"fixtures-generators/rtklib_spp_oracle/generate_broadcast.sh\","
           RTKLIB_BUILD_PROVENANCE "},"
           "\"receive_epoch_whole_j2000_s\":%" PRIdMAX ",\"receive_epoch_fraction_s_bits\":",
           (intmax_t)(epoch[0].time.time - INT64_C(946728000)));
    print_bits(epoch[0].time.sec);
    printf(",\"cases\":[");
    if (!emit("nominal", epoch, n, &nav, &options, seed)) return 1;

    const int glo_sat = satno(SYS_GLO, 2), first_sat = satno(SYS_GPS, 5);
    int glo_index = -1, first_index = -1;
    for (int i = 0; i < n; i++) {
        if (epoch[i].sat == glo_sat) glo_index = i;
        if (epoch[i].sat == first_sat) first_index = i;
    }
    if (glo_index <= 0 || first_index < 0) return 1;
    obsd_t first = epoch[first_index];
    memmove(epoch + 1, epoch, first_index * sizeof(*epoch));
    epoch[0] = first;

    double rs[MAXOBS * 6], clocks[MAXOBS * 2], variances[MAXOBS];
    int health[MAXOBS];
    satposs(epoch[0].time, epoch, n, &nav, options.sateph, rs, clocks, variances, health);
    if (clocks[2 * glo_index] == 0.0 || variances[0] == 900.0) return 1;
    obsd_t nominal_glo = epoch[glo_index];
    geph_t *nominal_geph = malloc(nav.ng * sizeof(*nominal_geph));
    if (!nominal_geph) return 1;
    memcpy(nominal_geph, nav.geph, nav.ng * sizeof(*nominal_geph));

    const char *cases[] = {"zero_clock", "string3_health", "channel_plus_seven", "unhealthy_zero_clock"};
    for (int test = 0; test < sizeof cases / sizeof *cases; test++) {
        const int zero_clock = test == 0 || test == 3;
        const int string3_health = test == 1 || test == 3;
        epoch[glo_index] = nominal_glo;
        if (zero_clock) epoch[glo_index].P[0] += CLIGHT * clocks[2 * glo_index];
        for (int i = 0; i < nav.ng; i++) {
            nav.geph[i] = nominal_geph[i];
            if (nav.geph[i].sat != glo_sat) continue;
            if (zero_clock) nav.geph[i].taun = nav.geph[i].gamn = 0.0;
            if (string3_health) nav.geph[i].svh |= 4 << 1;
            if (test == 2) nav.geph[i].frq = 7;
        }
        if (zero_clock) {
            double prepared_clock[MAXOBS * 2];
            satposs(epoch[0].time, epoch, n, &nav, options.sateph,
                    rs, prepared_clock, variances, health);
            if (prepared_clock[2 * glo_index] != 0.0 || variances[0] != 900.0 ||
                variances[glo_index] == 900.0) return 1;
        }
        putchar(',');
        if (!emit(cases[test], epoch, n, &nav, &options, seed)) return 1;
    }
    puts("]}");
    free(nominal_geph);
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return 0;
}
