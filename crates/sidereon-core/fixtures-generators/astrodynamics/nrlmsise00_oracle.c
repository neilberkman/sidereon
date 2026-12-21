/*
 * Double-precision NRLMSISE-00 Fortran oracle driver.
 *
 * Calls the official US Naval Research Laboratory Fortran subroutines
 * (`GTD7`, `GTD7D`, `METERS`, `TSELEC`) from `nrlmsise00_sub.for`
 * (MSISE-00 01-FEB-02) compiled with double-precision reals and portable
 * libm 0.2.16 transcendentals.
 *
 * Each evaluation runs in a forked child process so Fortran SAVE'd caches
 * cannot leak state between cases, while also allowing cold-vs-warm checks
 * for `alt == 32.5` km and `sw(15) == 0` below 72.5 km.
 */

#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern void gtd7_(const int32_t *iyd, const double *sec, const double *alt,
                  const double *glat, const double *glong, const double *stl,
                  const double *f107a, const double *f107, const double *ap,
                  const int32_t *mass, double *d, double *t);
extern void gtd7d_(const int32_t *iyd, const double *sec, const double *alt,
                   const double *glat, const double *glong, const double *stl,
                   const double *f107a, const double *f107, const double *ap,
                   const int32_t *mass, double *d, double *t);
extern void meters_(const int32_t *meter);
extern void tselec_(const double *sv);

extern struct {
    double pt[150];
    double pd[9][150];
    double ps[150];
    double pdl[2][25];
    double ptl[4][100];
    double pma[10][100];
    double sam[100];
} parm7_;

extern struct {
    double ptm[10];
    double pdm[8][10];
} lower7_;

extern struct {
    double pavgm[10];
} mavg7_;

typedef struct {
    double d[9];
    double t[2];
} Result;

static uint64_t f64_bits(double v) {
    uint64_t u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static int result_is_finite(const Result *r) {
    for (int i = 0; i < 9; ++i) {
        if (!isfinite(r->d[i])) return 0;
    }
    for (int i = 0; i < 2; ++i) {
        if (!isfinite(r->t[i])) return 0;
    }
    return 1;
}

static void dump_1d(const char *name, const double *a, int n) {
    for (int i = 0; i < n; ++i) {
        printf("%s %d 0x%016llx\n", name, i, (unsigned long long)f64_bits(a[i]));
    }
}

static void dump_2d(const char *name, const double *a, int cols, int rows) {
    for (int c = 0; c < cols; ++c) {
        for (int r = 0; r < rows; ++r) {
            printf("%s %d %d 0x%016llx\n", name, c, r,
                   (unsigned long long)f64_bits(a[c * rows + r]));
        }
    }
}

#ifndef NRLMSISE00_FFLAGS
#define NRLMSISE00_FFLAGS "-std=legacy -fdec -w -fdefault-real-8 -fdefault-double-8 -O0 -ffp-contract=off -fno-fast-math"
#endif

static int dump_coefficients(void) {
    printf("# NRLMSISE-00 Fortran nrlmsise00_sub.for (MSISE-00 01-FEB-02), "
           "SHA-256 5fc43b10dbd88bdbfbb7c3cf49b9a10ce1016f6183fd3b7396205d43d4ae9f0e\n");
    printf("# BLOCK DATA GTD7BK compiled with gfortran %s, "
           "read before any evaluation\n",
           NRLMSISE00_FFLAGS);
    dump_1d("pt", parm7_.pt, 150);
    dump_2d("pd", &parm7_.pd[0][0], 9, 150);
    dump_1d("ps", parm7_.ps, 150);
    dump_2d("pdl", &parm7_.pdl[0][0], 2, 25);
    dump_1d("ptm", lower7_.ptm, 10);
    dump_2d("pdm", &lower7_.pdm[0][0], 8, 10);
    dump_2d("ptl", &parm7_.ptl[0][0], 4, 100);
    dump_2d("pma", &parm7_.pma[0][0], 10, 100);
    dump_1d("sam", parm7_.sam, 100);
    dump_1d("pavgm", mavg7_.pavgm, 10);
    return 0;
}

typedef struct {
    int metric;
    int drag;
    int doy;
    double sec;
    double alt;
    double lat;
    double lon;
    double lst;
    double f107a;
    double f107;
    double ap;
    int has_history;
    double history[7];
    int sw_idx;  /* 0 = none, 1..23 = override switch sw_idx to sw_val */
    int sw_val;
} Case;

static void eval_in_process(const Case *c, int sw15_override, double alt_override, Result *out) {
    double sv[25];
    for (int i = 0; i < 25; ++i) sv[i] = 1.0;
    if (c->has_history) sv[8] = -1.0;
    if (c->sw_idx >= 1 && c->sw_idx <= 23) sv[c->sw_idx - 1] = (double)c->sw_val;
    if (sw15_override >= 0) sv[14] = (double)sw15_override;
    tselec_(sv);
    int32_t m = c->metric ? 1 : 0;
    meters_(&m);

    int32_t iyd = c->doy;
    int32_t mass = 48;
    double alt = alt_override >= 0.0 ? alt_override : c->alt;
    double ap[7] = {c->ap, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    if (c->has_history) {
        for (int i = 0; i < 7; ++i) ap[i] = c->history[i];
    }
    if (c->drag) {
        gtd7d_(&iyd, &c->sec, &alt, &c->lat, &c->lon, &c->lst,
               &c->f107a, &c->f107, ap, &mass, out->d, out->t);
    } else {
        gtd7_(&iyd, &c->sec, &alt, &c->lat, &c->lon, &c->lst,
              &c->f107a, &c->f107, ap, &mass, out->d, out->t);
    }
}

static Result run_forked(const Case *c, int mode) {
    /*
     * mode 0: cold single call
     * mode 1: warm 32.5-join (call at 30.0 km first, then target alt)
     * mode 2: warm 15-off (call with sw(15)=1 first, then sw(15)=0)
     */
    int fds[2];
    if (pipe(fds) != 0) {
        perror("pipe");
        exit(1);
    }
    fflush(stdout);
    pid_t pid = fork();
    if (pid < 0) {
        perror("fork");
        exit(1);
    }
    if (pid == 0) {
        close(fds[0]);
        Result res;
        if (mode == 1) {
            Result warm;
            eval_in_process(c, -1, 30.0, &warm);
            eval_in_process(c, -1, -1.0, &res);
        } else if (mode == 2) {
            Result warm;
            eval_in_process(c, 1, -1.0, &warm);
            eval_in_process(c, 0, -1.0, &res);
        } else {
            eval_in_process(c, -1, -1.0, &res);
        }
        if (write(fds[1], &res, sizeof(res)) != (ssize_t)sizeof(res)) {
            _exit(2);
        }
        close(fds[1]);
        _exit(0);
    }
    close(fds[1]);
    Result res;
    ssize_t got = read(fds[0], &res, sizeof(res));
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    if (got != (ssize_t)sizeof(res) || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        fprintf(stderr, "child evaluation failed\n");
        exit(1);
    }
    return res;
}

static void print_inputs_and_result(const Case *c, const Result *r) {
    printf("%d %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g",
           c->metric, c->drag, c->doy, c->sec, c->alt, c->lat, c->lon,
           c->lst, c->f107a, c->f107, c->ap);
    if (c->has_history) {
        for (int i = 0; i < 7; ++i) printf(" %.17g", c->history[i]);
    } else {
        for (int i = 0; i < 7; ++i) printf(" -");
    }
    for (int i = 0; i < 9; ++i) {
        printf(" 0x%016llx", (unsigned long long)f64_bits(r->d[i]));
    }
    for (int i = 0; i < 2; ++i) {
        printf(" 0x%016llx", (unsigned long long)f64_bits(r->t[i]));
    }
    printf("\n");
}

static void emit_normal(const Case *c) {
    Result r = run_forked(c, 0);
    if (!result_is_finite(&r)) {
        fprintf(stderr, "unexpected non-finite output at alt=%g doy=%d sw=%d:%d\n",
                c->alt, c->doy, c->sw_idx, c->sw_val);
        exit(1);
    }
    if (c->sw_idx >= 1 && c->sw_idx <= 23) {
        printf("sw %d %d ", c->sw_idx, c->sw_val);
    }
    print_inputs_and_result(c, &r);
}

static void emit_15_off(Case c) {
    c.sw_idx = 15;
    c.sw_val = 0;
    Result cold = run_forked(&c, 0);
    if (result_is_finite(&cold)) {
        fprintf(stderr, "expected cold sw(15)=0 below 72.5 km to be non-finite\n");
        exit(1);
    }
    Case c_on = c;
    c_on.sw_idx = 0;
    c_on.sw_val = 1;
    Result on_res = run_forked(&c_on, 0);
    Result warm = run_forked(&c, 2);
    if (!result_is_finite(&warm)) {
        fprintf(stderr, "warm sw(15)=0 below 72.5 km was non-finite\n");
        exit(1);
    }
    printf("15-off nonfinite 0x%016llx ", (unsigned long long)f64_bits(on_res.d[2]));
    c.sw_idx = 0;
    print_inputs_and_result(&c, &warm);
}

static void emit_325_join(Case c) {
    Result cold = run_forked(&c, 0);
    if (result_is_finite(&cold)) {
        fprintf(stderr, "expected cold alt=32.5 km to be non-finite\n");
        exit(1);
    }
    Result warm = run_forked(&c, 1);
    if (!result_is_finite(&warm)) {
        fprintf(stderr, "warm alt=32.5 km was non-finite\n");
        exit(1);
    }
    printf("32.5-join nonfinite ");
    print_inputs_and_result(&c, &warm);
}

static Case base_case(int metric, int drag, double alt) {
    Case c;
    memset(&c, 0, sizeof(c));
    c.metric = metric;
    c.drag = drag;
    c.doy = 172;
    c.sec = 29000.0;
    c.alt = alt;
    c.lat = 60.0;
    c.lon = -70.0;
    c.lst = 16.0;
    c.f107a = 150.0;
    c.f107 = 150.0;
    c.ap = 4.0;
    return c;
}

int main(int argc, char **argv) {
    if (argc > 1 && strcmp(argv[1], "coefficients") == 0) {
        return dump_coefficients();
    }

    printf("# NRLMSISE-00 Fortran nrlmsise00_sub.for (MSISE-00 01-FEB-02), "
           "SHA-256 5fc43b10dbd88bdbfbb7c3cf49b9a10ce1016f6183fd3b7396205d43d4ae9f0e\n");
    printf("# gfortran %s, portable libm 0.2.16\n", NRLMSISE00_FFLAGS);

    /* 1. Published NRL test driver cases (nrlmsise00_driver.for, cases 1..15) */
    const int drv_doy[15] = {172, 81, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172, 172};
    const double drv_sec[15] = {29000, 29000, 75000, 29000, 29000, 29000, 29000, 29000, 29000, 29000, 29000, 29000, 29000, 29000, 29000};
    const double drv_alt[15] = {400, 400, 1000, 100, 400, 400, 400, 400, 400, 400, 0, 10, 30, 50, 70};
    const double drv_lat[15] = {60, 60, 60, 60, 0, 60, 60, 60, 60, 60, 60, 60, 60, 60, 60};
    const double drv_lon[15] = {-70, -70, -70, -70, -70, 0, -70, -70, -70, -70, -70, -70, -70, -70, -70};
    const double drv_lst[15] = {16, 16, 16, 16, 16, 16, 4, 16, 16, 16, 16, 16, 16, 16, 16};
    const double drv_f107a[15] = {150, 150, 150, 150, 150, 150, 150, 70, 150, 150, 150, 150, 150, 150, 150};
    const double drv_f107[15] = {150, 150, 150, 150, 150, 150, 150, 150, 180, 150, 150, 150, 150, 150, 150};
    const double drv_ap[15] = {4, 4, 4, 4, 4, 4, 4, 4, 4, 40, 4, 4, 4, 4, 4};

    for (int i = 0; i < 15; ++i) {
        Case c = base_case(0, 0, drv_alt[i]);
        c.doy = drv_doy[i];
        c.sec = drv_sec[i];
        c.lat = drv_lat[i];
        c.lon = drv_lon[i];
        c.lst = drv_lst[i];
        c.f107a = drv_f107a[i];
        c.f107 = drv_f107[i];
        c.ap = drv_ap[i];
        emit_normal(&c);
        c.drag = 1;
        emit_normal(&c);
        c.metric = 1;
        emit_normal(&c);
    }

    /* 2. Published Ap-history cases (cases 16..17) + varied non-uniform Ap histories */
    const double aph_sets[3][7] = {
        {100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0},
        {30.0, 80.0, 60.0, 40.0, 25.0, 18.0, 12.0},
        {4.0, 0.0, 4.0, 15.0, 48.0, 80.0, 132.0},
    };
    const double aph_alts[4] = {400.0, 100.0, 67.5, 50.0};
    for (int s = 0; s < 3; ++s) {
        for (int a = 0; a < 4; ++a) {
            Case c = base_case(0, 0, aph_alts[a]);
            c.has_history = 1;
            for (int k = 0; k < 7; ++k) c.history[k] = aph_sets[s][k];
            emit_normal(&c);
            c.drag = 1;
            emit_normal(&c);
            c.metric = 1;
            emit_normal(&c);
        }
    }

    /* 3. Altitude profile including every regime transition boundary */
    const double alts[] = {
        0.0, 5.0, 10.0, 15.0, 20.0, 30.0, 45.0, 50.0, 55.0, 62.5, 65.0, 67.5,
        70.0, 72.5, 85.0, 90.0, 100.0, 110.0, 120.0, 123.435, 160.0, 200.0,
        240.0, 250.0, 299.9, 300.0, 300.1, 320.0, 400.0, 450.0, 500.0, 600.0,
        800.0, 1000.0
    };
    for (size_t i = 0; i < sizeof(alts) / sizeof(alts[0]); ++i) {
        Case c = base_case(1, 1, alts[i]);
        c.doy = 265;
        c.sec = 43200.0;
        c.lat = -35.0;
        c.lon = 120.0;
        c.lst = 20.0;
        c.f107a = 180.0;
        c.f107 = 210.0;
        c.ap = 22.0;
        emit_normal(&c);
    }

    /* 4. Latitude, longitude, local solar time, season, F10.7, and daily Ap sweeps */
    const double lats[] = {-90.0, -60.0, -45.0, 0.0, 45.0, 60.0, 90.0};
    for (size_t i = 0; i < sizeof(lats) / sizeof(lats[0]); ++i) {
        Case c = base_case(1, 1, 350.0);
        c.lat = lats[i];
        emit_normal(&c);
    }
    const double lons[] = {-180.0, -70.0, 0.0, 70.0, 180.0};
    for (size_t i = 0; i < sizeof(lons) / sizeof(lons[0]); ++i) {
        Case c = base_case(1, 1, 350.0);
        c.lon = lons[i];
        emit_normal(&c);
    }
    const double lsts[] = {0.0, 4.0, 12.0, 16.0, 23.5};
    for (size_t i = 0; i < sizeof(lsts) / sizeof(lsts[0]); ++i) {
        Case c = base_case(1, 1, 350.0);
        c.lst = lsts[i];
        emit_normal(&c);
    }
    const int doys[] = {1, 81, 172, 265, 355, 365, 366};
    for (size_t i = 0; i < sizeof(doys) / sizeof(doys[0]); ++i) {
        Case c = base_case(1, 1, 350.0);
        c.doy = doys[i];
        emit_normal(&c);
    }
    const double flux_pairs[][2] = {{0.0, 0.0}, {70.0, 70.0}, {70.0, 150.0}, {150.0, 180.0}, {250.0, 280.0}};
    for (size_t i = 0; i < sizeof(flux_pairs) / sizeof(flux_pairs[0]); ++i) {
        Case c = base_case(1, 1, 500.0);
        c.f107a = flux_pairs[i][0];
        c.f107 = flux_pairs[i][1];
        emit_normal(&c);
    }
    const double aps[] = {0.0, 4.0, 40.0, 200.0, 400.0};
    for (size_t i = 0; i < sizeof(aps) / sizeof(aps[0]); ++i) {
        Case c = base_case(1, 1, 500.0);
        c.ap = aps[i];
        emit_normal(&c);
    }

    /* 5. Every variation switch 1..=23 in mode 0 (off) and mode 2 (cross-only) */
    const double sw_alts[3] = {400.0, 100.0, 50.0};
    const int sw_vals[2] = {0, 2};
    for (int sw_i = 1; sw_i <= 23; ++sw_i) {
        for (int vi = 0; vi < 2; ++vi) {
            for (int ai = 0; ai < 3; ++ai) {
                /* sw(15) in {0, 2} sets SW(15)=0; below 72.5 km covered by 15-off */
                if (sw_i == 15 && sw_alts[ai] < 72.5) continue;
                Case c = base_case(1, 1, sw_alts[ai]);
                c.doy = 172;
                c.sec = 50000.0;
                c.lat = 48.0;
                c.lon = 35.0;
                c.lst = 16.2;
                c.f107a = 180.0;
                c.f107 = 205.0;
                c.ap = 32.0;
                c.sw_idx = sw_i;
                c.sw_val = sw_vals[vi];
                emit_normal(&c);
            }
        }
    }

    /* Negative odd switch 9 (-3) selects Ap-history mode via AMOD(SV(9), 2) = -1 */
    {
        Case c = base_case(1, 1, 400.0);
        c.has_history = 1;
        for (int k = 0; k < 7; ++k) c.history[k] = 100.0;
        c.sw_idx = 9;
        c.sw_val = -3;
        emit_normal(&c);
    }

    /* 6. Cold-call Fortran defects pinned to warm history-free values */
    emit_15_off(base_case(1, 1, 67.5));
    emit_15_off(base_case(0, 1, 67.5));
    emit_325_join(base_case(1, 1, 32.5));
    emit_325_join(base_case(0, 0, 32.5));

    return 0;
}
