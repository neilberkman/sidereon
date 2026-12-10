/* RTKLIB postpos processes a forward ZIM2 arc. The call sites in rtkpos.c
 * and ppp.c expose the arguments and results of pppos, satposs, tidedisp
 * and filter. */
#include "rtklib.h"
#include "../rtklib_bits.h"
#include <float.h>

_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53, "binary64 required");
_Static_assert(sizeof(float) == 4 && FLT_MANT_DIG == 24, "binary32 required");

static int epoch_count, solution_count, trials;
static double code_biases[MAXPRNGPS][MAX_CODE_BIAS_FREQS][MAX_CODE_BIASES];

extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
extern void settime(gtime_t time) { (void)time; }

/* Integers encode runs of positive zero. Every other binary64, including
 * negative zero, retains its complete bit pattern. Matrices are column major. */
static void print_packed(const double *values, int length)
{
    const double zero = 0.0;
    putchar('[');
    for (int i = 0; i < length;) {
        if (i) putchar(',');
        int start = i;
        while (i < length && !memcmp(values + i, &zero, sizeof(zero))) i++;
        if (i > start) printf("%d", i - start);
        else print_bits(values[i++]);
    }
    putchar(']');
}

void record_satposs(gtime_t time, const obsd_t *obs, int n, const nav_t *nav,
                    int sateph, double *rs, double *dts, double *var, int *svh)
{
    satposs(time, obs, n, nav, sateph, rs, dts, var, svh);
    printf("\"satposs\":{\"rs\":");
    print_packed(rs, 6*n);
    printf(",\"dts\":");
    print_packed(dts, 2*n);
    printf(",\"var\":");
    print_packed(var, n);
    printf(",\"svh\":[");
    for (int i = 0; i < n; i++) printf("%s%d", i ? "," : "", svh[i]);
    printf("]},");
}

void record_tidedisp(gtime_t tutc, const double *rr, int opt, const erp_t *erp,
                     const double odisp[2][11][3], double *dr)
{
    tidedisp(tutc, rr, opt, erp, odisp, dr);
    printf("\"tide\":{\"utc\":[%lld,", (long long)tutc.time);
    print_bits(tutc.sec);
    printf("],\"dr\":");
    print_bits_vector(dr, 3);
    printf("},");
}

int record_filter(double *x, double *p, const double *h, const double *v,
                  const double *r, int n, int m)
{
    if (!trials++) {
        printf("\"prior_x\":");
        print_packed(x, n);
        printf(",\"prior_P\":");
        print_packed(p, n*n);
        printf(",\"trials\":[");
    } else putchar(',');
    printf("{\"H\":");
    print_packed(h, n*m);
    printf(",\"v\":");
    print_bits_vector(v, m);
    printf(",\"R\":");
    print_packed(r, m*m);
    int result = filter(x, p, h, v, r, n, m);
    printf(",\"info\":%d}", result);
    return result;
}

void record_pppos(rtk_t *rtk, const obsd_t *obs, int n, const nav_t *nav)
{
    if (epoch_count++) puts(",");
    int week;
    double tow = time2gpst(obs[0].time, &week);
    printf("{\"week\":%d,\"tow\":", week);
    print_bits(tow);
    printf(",\"nx\":%d,\"sol_time\":[%lld,", rtk->nx, (long long)rtk->sol.time.time);
    print_bits(rtk->sol.time.sec);
    printf("],\"tt\":");
    print_bits(rtk->tt);
    printf(",\"rr\":");
    print_bits_vector(rtk->sol.rr, 3);
    printf(",\"dtr\":");
    print_bits(rtk->sol.dtr[0]);
    printf(",\"obs\":[");
    for (int i = 0; i < n; i++) {
        const ssat_t *ss = &rtk->ssat[obs[i].sat-1];
        char id[8];
        satno2id(obs[i].sat, id);
        printf("%s{\"sat\":\"%s\",\"vs\":%u,\"azel\":", i ? "," : "", id,
               (unsigned)ss->vs);
        print_bits_vector(ss->azel, 2);
        printf(",\"L\":");
        print_bits_vector(obs[i].L, 2);
        printf(",\"P\":");
        print_bits_vector(obs[i].P, 2);
        printf(",\"LLI\":[%u,%u],\"code\":[%u,%u],\"SNR\":[",
               (unsigned)obs[i].LLI[0], (unsigned)obs[i].LLI[1],
               (unsigned)obs[i].code[0], (unsigned)obs[i].code[1]);
        for (int f = 0; f < 2; f++) {
            uint32_t snr;
            memcpy(&snr, &obs[i].SNR[f], sizeof(snr));
            printf("%s\"%08" PRIx32 "\"", f ? "," : "", snr);
        }
        printf("]}");
    }
    printf("],");
    memcpy(code_biases, nav->cbias, sizeof(code_biases));
    trials = 0;
    pppos(rtk, obs, n, nav);
    if (trials) putchar(']');
    else printf("\"trials\":[]");
    printf(",\"x\":");
    print_packed(rtk->x, rtk->nx);
    printf(",\"P\":");
    print_packed(rtk->P, rtk->nx*rtk->nx);
    printf(",\"fixed\":");
    if (rtk->sol.stat == SOLQ_FIX) {
        printf("{\"na\":%d,\"xa\":", rtk->na);
        print_packed(rtk->xa, rtk->na);
        printf(",\"Pa\":");
        print_packed(rtk->Pa, rtk->na*rtk->na);
        putchar('}');
    } else printf("null");
    uint32_t ratio;
    memcpy(&ratio, &rtk->sol.ratio, sizeof(ratio));
    printf(",\"ratio\":\"%08" PRIx32 "\",\"status\":%u,\"ns\":%u,\"used\":[",
           ratio, (unsigned)rtk->sol.stat, (unsigned)rtk->sol.ns);
    int used = 0;
    for (int i = 0; i < n; i++) {
        const ssat_t *ss = &rtk->ssat[obs[i].sat-1];
        if (!ss->vsat[0]) continue;
        char id[8];
        satno2id(obs[i].sat, id);
        if (used++) putchar(',');
        printf("{\"sat\":\"%s\",\"fix\":%u,\"resc\":", id, (unsigned)ss->fix[0]);
        print_bits(ss->resc[0]);
        printf(",\"resp\":");
        print_bits(ss->resp[0]);
        putchar('}');
    }
    printf("]}");
    if (rtk->sol.stat == SOLQ_PPP || rtk->sol.stat == SOLQ_FIX) {
        if (used != rtk->sol.ns || !trials) exit(EXIT_FAILURE);
        solution_count++;
    }
}

int main(int argc, char **argv)
{
    /* mode, obs, nav, SP3, clock, ANTEX, OSB, solution output */
    if (argc != 9 || (strcmp(argv[1], "7") && strcmp(argv[1], "8"))) return 2;
    const char *inputs[] = {argv[2], argv[3], argv[4], argv[5]};
    filopt_t files = {0};
    if (strlen(argv[6]) >= sizeof(files.satantp) ||
        strlen(argv[7]) >= sizeof(files.dcb)) return 2;
    strcpy(files.satantp, argv[6]);
    strcpy(files.rcvantp, argv[6]);
    strcpy(files.dcb, argv[7]);

    prcopt_t opt = prcopt_default;
    opt.mode = atoi(argv[1]);
    opt.navsys = SYS_GPS;
    opt.nf = 2;
    opt.dynamics = 0;
    opt.sateph = EPHOPT_PREC;
    opt.ionoopt = IONOOPT_IFLC;
    opt.tropopt = TROPOPT_EST;
    opt.elmin = 7.0 * D2R;
    opt.tidecorr = 1;
    opt.posopt[0] = opt.posopt[1] = opt.posopt[2] = 1;
    strcpy(opt.anttype[0], "*");
    strcpy(opt.rnxopt[0], "-GL1C -GL2W");

    gtime_t any = {0};
    printf("{\"mode\":%d,\"epochs\":[\n", opt.mode);
    int status = postpos(any, any, 0.0, 0.0, &opt, &solopt_default, &files,
                         inputs, 4, argv[8], "", "");
    printf("],\"cbias\":{");
    for (int prn = 1; prn <= MAXPRNGPS; prn++) {
        printf("%s\"G%02d\":", prn > 1 ? "," : "", prn);
        print_bits_vector(&code_biases[prn-1][0][0], MAX_CODE_BIAS_FREQS*MAX_CODE_BIASES);
    }
    puts("}}");
    if (status || epoch_count != 120 || !solution_count) {
        fprintf(stderr, "mode %d: postpos %d, %d epochs, %d solutions\n",
                opt.mode, status, epoch_count, solution_count);
        return 1;
    }
    return ferror(stdout) != 0;
}
