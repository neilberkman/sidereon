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
    char timestamp[32];
    time2str(obs[0].time, timestamp, 3);
    if (epochs++) printf(",\n");
    printf("{\"time\":\"%s\",\"lambda\":[", timestamp);
    searches = 0;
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
    if (!pasa && !multi && !kin && !precise && strcmp(profile, "wtzz_static")) return 2;
    prcopt_t opt = prcopt_default;
    filopt_t files = {0};
    opt.mode = kin ? PMODE_KINEMA : PMODE_STATIC;
    opt.nf = !strcmp(profile, "pasa_l1l2") ? 2 : 1;
    opt.navsys = multi ? SYS_GPS | SYS_GLO | SYS_GAL | SYS_CMP : SYS_GPS;
    opt.glomodear = GLO_ARMODE_OFF;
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
    printf("]}\n");
    if (status != 0 || epochs != (pasa ? 240 : 120) || !solutions) {
        fprintf(stderr, "%s: status %d, %d epochs, %d relative solutions\n",
                profile, status, epochs, solutions);
        return 1;
    }
    return fflush(stdout) != 0;
}
