/* State immediately after each forward rtkpos call made by postpos. */
#include "rtklib.h"
#include "../rtklib_bits.h"
#include <float.h>
#include <stdarg.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 &&
               sizeof(float) == 4 && FLT_MANT_DIG == 24 && FLT_RADIX == 2,
               "IEEE binary32 and binary64 required");

static int epochs, solutions;
static gtime_t next_time;
static int require_clock;
static int searches;

/* What pntpos and satposs hand to relpos, kept until the epoch is printed. */
static int spp_called, spp_result, spp_n, spp_stat, spp_ns;
static float spp_ratio;
static gtime_t spp_time;
static double spp_rr[3], spp_azel[2*MAXOBS];
static int satposs_n;
static double satposs_rs[6*2*MAXOBS], satposs_dts[2*2*MAXOBS], satposs_var[2*MAXOBS];
static int satposs_svh[2*MAXOBS];
/* Receiver antenna offsets and deltas rtkpos applies, rover then base. */
static double antenna_offset[2][NFREQ][3], antenna_delta[2][3];
/* wtzz_static_base_gap: the observations it passes to rtkpos after the first
   epoch and the first epoch's base observations. */
static int base_gap, gap_nr;
static obsd_t gap_obs[2*MAXOBS], gap_base[MAXOBS];

int showmsg(const char *format, ...) {
    if (strstr(format, "error")) {
        va_list args;
        va_start(args, format);
        vfprintf(stderr, format, args);
        va_end(args);
        fputc('\n', stderr);
    }
    return 0;
}
void settspan(gtime_t start, gtime_t end) {}
void settime(gtime_t time) {}

static uint64_t bits(double value)
{
    uint64_t word;
    memcpy(&word, &value, sizeof(word));
    return word;
}

/* Omitted state elements and covariance rows/columns contain only +0. */
static void float_state(const rtk_t *rtk)
{
    const int n = rtk->nx;
    int indices[n], count = 0;
    for (int i = 0; i < n; ++i) {
        int present = bits(rtk->x[i]) != 0;
        for (int j = 0; !present && j < n; ++j) {
            present = bits(rtk->P[i + j*n]) != 0 || bits(rtk->P[j + i*n]) != 0;
        }
        if (present) indices[count++] = i;
    }
    printf("\"nx\":%d,\"indices\":[", n);
    for (int i = 0; i < count; ++i) printf("%s%d", i ? "," : "", indices[i]);
    printf("],\"x\":[");
    for (int i = 0; i < count; ++i) {
        if (i) putchar(',');
        print_bits(rtk->x[indices[i]]);
    }
    printf("],\"P\":[");
    for (int j = 0; j < count; ++j) {
        for (int i = 0; i < count; ++i) {
            if (i || j) putchar(',');
            print_bits(rtk->P[indices[i] + indices[j]*n]);
        }
    }
    putchar(']');
}

static void print_time(gtime_t time)
{
    printf("[%lld,", (long long)time.time);
    print_bits(time.sec);
    putchar(']');
}

int record_pntpos(const obsd_t *obs, int n, const nav_t *nav, const prcopt_t *opt,
                  sol_t *sol, double *azel, ssat_t *ssat, char *msg)
{
    spp_result = pntpos(obs, n, nav, opt, sol, azel, ssat, msg);
    spp_called = 1;
    spp_n = n;
    spp_time = sol->time;
    spp_stat = sol->stat;
    spp_ns = sol->ns;
    spp_ratio = sol->ratio;
    memcpy(spp_rr, sol->rr, sizeof(spp_rr));
    for (int i = 0; i < n; ++i) {
        spp_azel[2*i] = ssat[obs[i].sat-1].azel[0];
        spp_azel[2*i+1] = ssat[obs[i].sat-1].azel[1];
    }
    return spp_result;
}

void record_satposs(gtime_t teph, const obsd_t *obs, int n, const nav_t *nav,
                    int sateph, double *rs, double *dts, double *var, int *svh)
{
    satposs(teph, obs, n, nav, sateph, rs, dts, var, svh);
    satposs_n = n;
    memcpy(satposs_rs, rs, 6*n*sizeof(double));
    memcpy(satposs_dts, dts, 2*n*sizeof(double));
    memcpy(satposs_var, var, n*sizeof(double));
    memcpy(satposs_svh, svh, n*sizeof(int));
}

/* Observations as rtkpos receives them, with each carrier's sat2freq. */
static void print_observations(const obsd_t *obs, int n, int nf, const nav_t *nav)
{
    printf("\"obs\":[");
    for (int i = 0; i < n; ++i) {
        printf("%s{\"sat\":%d,\"rcv\":%d,\"time\":", i ? "," : "", obs[i].sat, obs[i].rcv);
        print_time(obs[i].time);
        printf(",\"code\":[");
        for (int f = 0; f < nf; ++f) printf("%s%d", f ? "," : "", obs[i].code[f]);
        printf("],\"lli\":[");
        for (int f = 0; f < nf; ++f) printf("%s%d", f ? "," : "", obs[i].LLI[f]);
        printf("],\"freq\":[");
        for (int f = 0; f < nf; ++f) {
            if (f) putchar(',');
            print_bits(sat2freq(obs[i].sat, obs[i].code[f], nav));
        }
        printf("],\"L\":");
        print_bits_vector(obs[i].L, nf);
        printf(",\"P\":");
        print_bits_vector(obs[i].P, nf);
        putchar('}');
    }
    putchar(']');
}

static void print_upstream(void)
{
    printf(",\"spp\":");
    if (!spp_called) {
        printf("null");
    } else {
        uint32_t ratio;
        memcpy(&ratio, &spp_ratio, sizeof(ratio));
        printf("{\"result\":%d,\"status\":%d,\"ns\":%d,\"ratio\":\"%08" PRIx32 "\",\"time\":",
               spp_result, spp_stat, spp_ns, ratio);
        print_time(spp_time);
        printf(",\"rr\":");
        print_bits_vector(spp_rr, 3);
        printf(",\"azel\":");
        print_bits_vector(spp_azel, 2*spp_n);
        putchar('}');
    }
    printf(",\"satposs\":");
    if (!satposs_n) {
        printf("null");
        return;
    }
    printf("{\"rs\":[");
    for (int i = 0; i < satposs_n; ++i) {
        if (i) putchar(',');
        print_bits_vector(satposs_rs + 6*i, 3);
    }
    printf("],\"dts\":[");
    for (int i = 0; i < satposs_n; ++i) {
        if (i) putchar(',');
        print_bits(satposs_dts[2*i]);
    }
    printf("],\"var\":");
    print_bits_vector(satposs_var, satposs_n);
    printf(",\"svh\":[");
    for (int i = 0; i < satposs_n; ++i) printf("%s%d", i ? "," : "", satposs_svh[i]);
    printf("]}");
}

/* LD consumes the lower triangle of the double-difference covariance. */
int record_lambda(int n, int m, const double *a, const double *Q, double *F, double *s)
{
    int info = lambda(n, m, a, Q, F, s);
    if (searches++) putchar(',');
    printf("{\"info\":%d,\"cycles\":", info);
    print_bits_vector(a, n);
    printf(",\"lower\":[");
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            if (i || j) putchar(',');
            print_bits(Q[i + j*n]);
        }
    }
    putchar(']');
    if (!info) {
        printf(",\"scores\":");
        print_bits_vector(s, m);
        printf(",\"best_integers\":[");
        for (int i = 0; i < n; ++i) printf("%s%lld", i ? "," : "", llround(F[i]));
        putchar(']');
    }
    putchar('}');
    return info;
}

int record_epoch(rtk_t *rtk, const obsd_t *obs, int n, const nav_t *nav)
{
    if (obs[0].rcv != 1 || obs[n-1].rcv != 2 ||
        timediff(obs[0].time, next_time) != 0.0 ||
        timediff(obs[n-1].time, obs[0].time) != 0.0 ||
        (rtk->opt.sateph == EPHOPT_PREC && nav->ne < 11) ||
        (require_clock && (nav->nc < 2 || !rtk->opt.pcvr[0].type[0] ||
                           !rtk->opt.pcvr[1].type[0]))) {
        fprintf(stderr, "missing receiver epoch or precise product at epoch %d\n", epochs);
        exit(1);
    }
    next_time = timeadd(next_time, 30.0);
    for (int r = 0; r < 2; ++r) {
        memcpy(antenna_offset[r], rtk->opt.pcvr[r].off, sizeof(antenna_offset[r]));
        memcpy(antenna_delta[r], rtk->opt.antdel[r], sizeof(antenna_delta[r]));
    }
    if (base_gap) {
        /* The first pair, the second rover epoch alone, then the third rover
           epoch with the first epoch's base observations, 60 s older than it
           and beyond the 30 s maxtdiff. Later epochs are not processed. */
        if (epochs == 3) return 0;
        int nu = 0;
        while (obs[nu].rcv == 1) ++nu;
        if (epochs == 0) {
            gap_nr = n - nu;
            memcpy(gap_base, obs + nu, gap_nr * sizeof(*obs));
        } else {
            memcpy(gap_obs, obs, nu * sizeof(*obs));
            n = nu;
            if (epochs == 2) {
                memcpy(gap_obs + nu, gap_base, gap_nr * sizeof(*obs));
                n += gap_nr;
            }
            obs = gap_obs;
        }
    }
    char timestamp[32];
    time2str(obs[0].time, timestamp, 3);
    if (epochs++) printf(",\n");
    printf("{\"time\":\"%s\",", timestamp);
    print_observations(obs, n, rtk->opt.nf, nav);
    printf(",\"lambda\":[");
    searches = 0;
    spp_called = 0;
    satposs_n = 0;
    int result = rtkpos(rtk, obs, n, nav);
    uint32_t ratio;
    memcpy(&ratio, &rtk->sol.ratio, sizeof(ratio));
    if (rtk->sol.stat == SOLQ_FIX || rtk->sol.stat == SOLQ_FLOAT) solutions++;
    printf("],\"result\":%d,\"status\":%d,\"nfix\":%d,"
           "\"ratio\":\"%08" PRIx32 "\",\"ns\":%d,\"vsat\":{",
           result, rtk->sol.stat, rtk->nfix, ratio, rtk->sol.ns);
    int used = 0;
    for (int i = 0; i < MAXSAT; ++i) {
        unsigned mask = 0;
        for (int j = 0; j < rtk->opt.nf; ++j) {
            if (rtk->ssat[i].vsat[j]) mask |= 1u << j;
        }
        if (mask) {
            char sat[16];
            satno2id(i + 1, sat);
            printf("%s\"%s\":%u", used++ ? "," : "", sat, mask);
        }
    }
    printf("},\"rb\":");
    print_bits_vector(rtk->rb, 3);
    printf(",\"rr\":");
    print_bits_vector(rtk->sol.rr, 3);
    putchar(',');
    float_state(rtk);
    printf(",\"xa\":");
    print_bits_vector(rtk->xa, rtk->na);
    printf(",\"Pa\":");
    print_bits_vector(rtk->Pa, rtk->na * rtk->na);
    print_upstream();
    putchar('}');
    return result;
}

int main(int argc, char **argv)
{
    if (argc < 5) return 2;
    const char *profile = argv[1];
    const int pasa = !strcmp(profile, "pasa_l1") || !strcmp(profile, "pasa_l1l2");
    const int multi = !strcmp(profile, "wtzz_grec") || !strcmp(profile, "wtzz_grec_sentinel");
    const int kin = !strcmp(profile, "wtzz_kinematic");
    const int precise = pasa || !strcmp(profile, "wtzz_precise");
    const int glonass_hold = !strcmp(profile, "wtzz_static_glonass_hold");
    base_gap = !strcmp(profile, "wtzz_static_base_gap");
    if (!pasa && !multi && !kin && !precise && !glonass_hold && !base_gap &&
        strcmp(profile, "wtzz_static"))
        return 2;
    prcopt_t opt = prcopt_default;
    filopt_t files = {0};
    opt.mode = kin ? PMODE_KINEMA : PMODE_STATIC;
    opt.nf = !strcmp(profile, "pasa_l1l2") ? 2 : 1;
    opt.navsys = multi ? SYS_GPS | SYS_GLO | SYS_GAL | SYS_CMP : SYS_GPS;
    opt.glomodear = glonass_hold ? GLO_ARMODE_FIXHOLD : GLO_ARMODE_OFF;
    opt.bdsmodear = multi;
    opt.modear = opt.nf == 2 ? ARMODE_CONT : ARMODE_FIXHOLD;
    opt.elmin = (pasa ? 15.0 : 10.0) * D2R;
    opt.sateph = precise ? EPHOPT_PREC : EPHOPT_BRDC;
    opt.tidecorr = pasa;
    opt.dynamics = 0;
    const double wettzell[] = {4075580.3566, 931854.0647, 4801568.3343};
    const double scoa[] = {4639940.429559, -136224.81156, 4359552.50278};
    memcpy(opt.rb, pasa ? scoa : wettzell, sizeof(wettzell));
    if (pasa) {
        strcpy(files.rcvantp, "antex/igs20_pasa_scoa_gps.atx");
        strcpy(files.satantp, files.rcvantp);
        strcpy(opt.anttype[0], "*");
        strcpy(opt.anttype[1], "*");
    }
    const double first_wtzz[] = {2020,6,25,0,0,0};
    const double first_pasa[] = {2026,4,30,10,0,0};
    next_time = epoch2time(pasa ? first_pasa : first_wtzz);
    require_clock = pasa;
    printf("{\"rtklib\":\"" RTKLIB_REVISION "\",\"profile\":\"%s\",\"epochs\":[\n", profile);
    const char *inputs[argc - 3];
    for (int i = 3; i < argc; ++i) inputs[i-3] = argv[i];
    gtime_t unbounded = {0};
    int status = postpos(unbounded, unbounded, 0, 0, &opt, &solopt_default, &files,
                         inputs, argc-3, argv[2], "", "");
    printf("],\"antenna_offset\":[");
    for (int r = 0; r < 2; ++r) {
        printf("%s[", r ? "," : "");
        for (int f = 0; f < NFREQ; ++f) {
            if (f) putchar(',');
            print_bits_vector(antenna_offset[r][f], 3);
        }
        putchar(']');
    }
    printf("],\"antenna_delta\":[");
    for (int r = 0; r < 2; ++r) {
        if (r) putchar(',');
        print_bits_vector(antenna_delta[r], 3);
    }
    printf("]}\n");
    if (status != 0 || epochs != (base_gap ? 3 : pasa ? 240 : 120) || !solutions) {
        fprintf(stderr, "%s: status %d, %d epochs, %d relative solutions\n",
                profile, status, epochs, solutions);
        return 1;
    }
    return fflush(stdout) != 0;
}
