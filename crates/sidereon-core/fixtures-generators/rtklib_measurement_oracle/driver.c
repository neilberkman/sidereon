#include "rtklib.h"
#include <inttypes.h>

void ppp_measurements(const obsd_t *, const nav_t *, double *);
int ppp_slips(const obsd_t *, const obsd_t *, const nav_t *, double);
void rtk_measurements(const obsd_t *, const nav_t *, double, double *);
double doppler_measurement(const obsd_t *, const nav_t *);
double base_residual(const obsd_t *, const nav_t *, const double *,
                     const double *, const double *, int);
int product_state(gtime_t, int, const nav_t *, double *, double *);
int broadcast_clock(gtime_t, gtime_t, int, const nav_t *, double *);
double broadcast_tgd(gtime_t, int, const nav_t *);

static nav_t nav;

static void bit(double v)
{
    uint64_t bits;
    memcpy(&bits, &v, sizeof(bits));
    printf("\"%016" PRIx64 "\"", bits);
}

static void vec(const double *x, int n)
{
    putchar('[');
    for (int i = 0; i < n; ++i) {
        if (i) putchar(',');
        bit(x[i]);
    }
    putchar(']');
}

static const struct {
    int sys, code[2];
    double cycles[2], code_m[2];
} cases[] = {
    {SYS_GPS, {CODE_L1C, CODE_L2W}, {112334793.625, 87527530.3125}, {21377304.375, 21377305.125}},
    {SYS_GPS, {CODE_L1C, CODE_L2W}, {112334801.875, 87527535.671875}, {21377306.625, 21377303.75}},
    {SYS_GPS, {CODE_L1C, CODE_L2W}, {112334780.25, 87532788.5625}, {21377301.25, 21377302.125}},
    {SYS_GPS, {CODE_L2W, CODE_L1C}, {87532788.5625, 112334780.25}, {21377302.125, 21377301.25}},
    {SYS_GAL, {CODE_L1C, CODE_L5Q}, {120143213.3125, 89715571.015625}, {22862703.25, 22862708.125}},
    {SYS_GAL, {CODE_L1C, CODE_L5Q}, {120143233.53125, 89715588.625}, {22862708.375, 22862706.5}},
    {SYS_GAL, {CODE_L1C, CODE_L6C}, {120143213.3125, 97522024.875}, {22862703.25, 22862708.125}},
    {SYS_GAL, {CODE_L1C, CODE_L6C}, {120143233.53125, 97522042.625}, {22862708.375, 22862706.5}},
};

static obsd_t sample(size_t i)
{
    obsd_t obs = {0};
    obs.sat = satno(cases[i].sys, 1);
    for (int j = 0; j < 2; ++j) {
        obs.code[j] = cases[i].code[j];
        obs.L[j] = cases[i].cycles[j];
        obs.P[j] = cases[i].code_m[j];
    }
    return obs;
}

static void carrier(void)
{
    printf("\"combinations\":[");
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        obsd_t obs = sample(i);
        double ppp[5], rtk[3], phase_range;
        double frequencies[2] = {sat2freq(obs.sat, obs.code[0], &nav),
                                 sat2freq(obs.sat, obs.code[1], &nav)};
        if (scanf("%la", &phase_range) != 1) abort();
        ppp_measurements(&obs, &nav, ppp);
        rtk_measurements(&obs, &nav, phase_range, rtk);
        printf("%s\n{\"signals\":[\"%s\",\"%s\"],\"frequencies\":", i ? "," : "",
               code2obs(obs.code[0]), code2obs(obs.code[1]));
        vec(frequencies, 2);
        printf(",\"cycles\":"); vec(obs.L, 2);
        printf(",\"code_m\":"); vec(obs.P, 2);
        printf(",\"ppp_gf_mw_narrow_if_phase_code\":"); vec(ppp, 5);
        printf(",\"rtk_cmc_if_phase_code\":"); vec(rtk, 3);
        putchar('}');
    }
    printf("],\n\"slips\":[");
    for (int i = 0; i < 13; ++i) {
        int baseline = i == 12 ? 2 : 0;
        obsd_t before = sample(baseline), after = before;
        double threshold = 0.05;
        if (i >= 1 && i <= 3) after.LLI[0] = i;
        if (i == 4) after.P[0] += 9.9;
        if (i == 5) after.P[0] += 20.1;
        if (i == 6) after.L[0] += 0.25;
        if (i == 7) after.L[0] += 0.375;
        if (i == 8) { after.L[1] = 0.0; after.LLI[1] = 2; }
        if (i == 9) after.P[0] += 17.79;
        if (i == 10) after.P[0] += 17.80;
        if (i == 11) { after.L[0] += 0.25; threshold = 0.04757341742515564; }
        if (i == 12) { after.L[0] = 112334780.234375; after.P[0] = 21377319.018246185; }
        int flags = ppp_slips(&before, &after, &nav, threshold);
        printf("%s\n{\"cycles\":", i ? "," : ""); vec(after.L, 2);
        printf(",\"code_m\":"); vec(after.P, 2);
        printf(",\"baseline\":%d,\"gf_threshold_m\":", baseline); bit(threshold);
        printf(",\"lli\":[%d,%d],\"flags\":%d}", after.LLI[0], after.LLI[1], flags);
    }
    putchar(']');
}

static void velocity(void)
{
    printf(",\n\"doppler\":[");
    const struct { int sys, code, channel; float hz; } cases[] = {
        {SYS_GPS, CODE_L1C, 0, -1234.125f}, {SYS_GPS, CODE_L2W, 0, 4178.25f},
        {SYS_GPS, CODE_L5Q, 0, -0.125f}, {SYS_GLO, CODE_L1C, -7, 2311.0625f},
        {SYS_GLO, CODE_L2C, 6, -2415.875f},
    };
    double doppler_rates[5];
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        obsd_t obs = {0};
        obs.sat = satno(cases[i].sys, 1);
        obs.code[0] = cases[i].code;
        obs.D[0] = cases[i].hz;
        nav.glo_fcn[0] = cases[i].channel + 8;
        printf("%s\n{\"signal\":\"%s\",\"channel\":%d,\"values\":", i ? "," : "",
               code2obs(obs.code[0]), cases[i].channel);
        double result[] = {obs.D[0], sat2freq(obs.sat, obs.code[0], &nav),
                           doppler_measurement(&obs, &nav)};
        doppler_rates[i] = result[2];
        vec(result, 3); putchar('}');
    }
    printf("],\n\"lsq\":[");
    const double design[][4] = {
        {.75, -.25, -.5, 1}, {-.375, .875, -.125, 1},
        {.3125, .5, .75, 1}, {-.8125, -.25, .4375, 1},
        {-.6875, .1875, -.625, 1}, {.0625, .625, -.75, 1},
    };
    const double rates[] = {-7.25, 18.875, 7.625, -4.4375, 8.09375, 2.375};
    for (int i = 0; i < 3; ++i) {
        double h[6][4], x[4], q[16], row[4];
        int n = i == 0 ? 4 : 6;
        memcpy(h, design, sizeof(h));
        if (i == 2) {
            for (int j = 0; j < n; ++j) h[j][2] = h[j][0] + h[j][2] * 0x1p-16;
        }
        if (lsq(&h[0][0], rates, 4, n, x, q)) abort();
        printf("%s\n{\"rows\":[", i ? "," : "");
        for (int j = 0; j < n; ++j) { if (j) putchar(','); vec(h[j], 4); }
        printf("],\"rates\":"); vec(rates, n);
        printf(",\"solution\":"); vec(x, 4);
        printf(",\"inverse\":[");
        for (int j = 0; j < 4; ++j) {
            if (j) putchar(',');
            for (int k = 0; k < 4; ++k) row[k] = q[j + 4*k];
            vec(row, 4);
        }
        printf("]}");
    }
    putchar(']');
    const double axis_design[] = {1, 0, 0, 1, 0, -1, 0, 1, 0, 0, -1, 1,
                                  -1, 0, 0, 1, 0, 1, 0, 1};
    const double axis_rates[] = {3.125, 4.75, -91.0, -0.25, 7.0};
    printf(",\n\"velocity_axis\":[");
    for (int i = 0; i < 2; ++i) {
        double x[4], q[16];
        const double *y = i ? doppler_rates : axis_rates;
        if (lsq(axis_design, y, 4, 5, x, q)) abort();
        printf("%s{\"rates\":", i ? "," : ""); vec(y, 5);
        printf(",\"solution\":"); vec(x, 4);
        printf(",\"inverse_column_major\":"); vec(q, 16);
        putchar('}');
    }
    putchar(']');
}

static void epoch(gtime_t time)
{
    const double j2000[] = {2000, 1, 1, 12, 0, 0};
    printf("[%lld,", (long long)(time.time - epoch2time(j2000).time));
    bit(time.sec); putchar(']');
}

static void dgnss(const char *fix)
{
    char file[1024];
    nav_t *data = calloc(1, sizeof(*data)), empty = {0};
    const double pole[3] = {0, 0, 6378137}, tied[6] = {25165824, 0.25, 6378137.25};
    const double zero[2] = {0};
    double e[3];
    obsd_t obs = {0};
    obs.sat = satno(SYS_GPS, 21);
    obs.code[0] = CODE_L1C;
    obs.P[0] = 25165824;
    printf(",\n\"tied_range_residual\":");
    double tied_values[] = {geodist(tied, pole, e), base_residual(&obs, &empty, pole, tied, zero, 0)};
    vec(tied_values, 2);

    snprintf(file, sizeof(file), "%s/nav/ESBC00DNK_R_20201770000_01D_MN.rnx", fix);
    if (!readrnx(file, 1, "", NULL, data, NULL)) abort();
    uniqnav(data);
    snprintf(file, sizeof(file), "%s/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3", fix);
    readsp3(file, data, 0);

    const double base[3] = {3924697.0, 301125.0, 5001905.0};
    printf(",\n\"dgnss\":[");
    for (int i = 0; i < 2; ++i) {
        obs.time = epoch2time((double[]){2020, 6, 25-i, 12, 0, 0.0625});
        obs.P[0] = 23456789.25;
        gtime_t clock_epoch = timeadd(obs.time, -obs.P[0] / CLIGHT);
        gtime_t tx;
        double rs[6], dt[2], var, raw_clock, placing, r;
        int health;
        if (i == 0) {
            if (!broadcast_clock(clock_epoch, obs.time, obs.sat, data, &placing)) abort();
            tx = timeadd(clock_epoch, -placing);
            satposs(obs.time, &obs, 1, data, EPHOPT_BRDC, rs, dt, &var, &health);
            if (norm(rs, 3) == 0.0) abort();
            raw_clock = dt[0];
        } else {
            if (!product_state(clock_epoch, obs.sat, data, rs, &placing)) abort();
            tx = timeadd(clock_epoch, -placing);
            if (!product_state(tx, obs.sat, data, rs, &raw_clock)) abort();
            if (!peph2pos(tx, obs.sat, data, 0, rs, dt, &var)) abort();
        }
        r = geodist(rs, base, e);
        printf("%s\n{\"placement\":\"%s\",\"sat\":\"G21\",\"base\":", i ? "," : "",
               i ? "SP3 product clock" : "broadcast ephclk");
        vec(base, 3);
        printf(",\"receive\":"); epoch(obs.time);
        printf(",\"clock_epoch\":"); epoch(clock_epoch);
        printf(",\"transmit_epoch\":"); epoch(tx);
        printf(",\"state\":"); vec(rs, 6);
        printf(",\"code_placement_raw_corrected_range\":");
        vec((double[]){obs.P[0], placing, raw_clock, dt[0], r}, 5);
        printf(",\"residual\":"); bit(base_residual(&obs, &empty, base, rs, dt, 0));
        printf(",\"raw_clock_residual\":");
        bit(base_residual(&obs, &empty, base, rs, (double[]){raw_clock, 0}, 0));
        if (i == 0) {
            double tgd = broadcast_tgd(obs.time, obs.sat, data);
            printf(",\"tgd_s\":"); bit(tgd);
            printf(",\"tgd_residual\":"); bit(base_residual(&obs, data, base, rs, dt, 0));
        }
        putchar('}');
    }
    putchar(']');
    freenav(data, 0xff);
    free(data);
}

static int msm_count;
static double msm_values[4];
static int msm_sat, msm_code;

double measurement_msm(int sat, int code, double coarse, double fine, double freq, double hz)
{
    msm_sat = sat;
    msm_code = code;
    memcpy(msm_values, (double[]){coarse, fine, freq, hz}, sizeof(msm_values));
    return hz;
}

void measurement_msm_store(float stored)
{
    if (msm_count++ < 8) {
        if (msm_count > 1) putchar(',');
        char token[8];
        satno2id(msm_sat, token);
        printf("\n{\"sat\":\"%s\",\"signal\":\"%s\",\"values\":", token, code2obs(msm_code));
        vec((double[]){msm_values[0], msm_values[1], msm_values[2], msm_values[3], stored}, 5);
        putchar('}');
    }
}

static void msm(const char *fix)
{
    const char *files[] = {"rtk2go_ormalingen_msm5.rtcm3", "../gmsd7_20121014.rtcm3"};
    printf(",\n\"msm\":{");
    for (int i = 0; i < 2; ++i) {
        char path[1024];
        snprintf(path, sizeof(path), "%s/rtcm/families/%s", fix, files[i]);
        FILE *f = fopen(path, "rb");
        if (!f) abort();
        rtcm_t *decoder = calloc(1, sizeof(*decoder));
        if (!init_rtcm(decoder)) abort();
        decoder->time = i == 0 ? gpst2time(2437, 361600) : gpst2time(1710, 138);
        msm_count = 0;
        printf("%s\"%s\":[", i ? "," : "", files[i]);
        for (int b; (b = fgetc(f)) != EOF && msm_count < 8;) input_rtcm3(decoder, b);
        if (msm_count < 8) abort();
        printf("]");
        free_rtcm(decoder);
        free(decoder);
        fclose(f);
    }
    putchar('}');
}

int main(int argc, char **argv)
{
    if (argc != 2) return 1;
    setvbuf(stdout, NULL, _IOLBF, 0);
    if (!strcmp(argv[1], "inputs")) {
        for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
            obsd_t obs = sample(i);
            printf("%c %s %s %a %a\n", cases[i].sys == SYS_GPS ? 'G' : 'E',
                   code2obs(obs.code[0]), code2obs(obs.code[1]), obs.L[0], obs.L[1]);
        }
        return 0;
    }
    putchar('{');
    carrier();
    velocity();
    dgnss(argv[1]);
    msm(argv[1]);
    printf("}\n");
    return 0;
}
