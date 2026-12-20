#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "rtklib.h"
#include "rtklib_bits.h"

/* Parse one NAVCEN SEM (.al3) file into alm_t records using RTKLIB SC2RAD. */
static int load_sem(const char *path, int week_base, alm_t *out, int max_out)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[256];
    int count = 0;
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return -1; }
    int declared = 0;
    if (sscanf(line, "%d", &declared) != 1) { fclose(fp); return -1; }
    if (!fgets(line, sizeof(line), fp)) { fclose(fp); return -1; }
    int raw_week = 0;
    double toa_s = 0.0;
    if (sscanf(line, "%d %lf", &raw_week, &toa_s) != 2) { fclose(fp); return -1; }
    int full_week = raw_week + week_base;

    while (count < max_out) {
        /* Skip blank lines */
        int prn = 0, svn = 0, ura = 0, health = 0, cfg = 0;
        double e = 0.0, di_sc = 0.0, omgd_sc = 0.0;
        double sqrta = 0.0, omg0_sc = 0.0, omg_sc = 0.0;
        double m0_sc = 0.0, af0 = 0.0, af1 = 0.0;

        int found = 0;
        while (fgets(line, sizeof(line), fp)) {
            char *p = line;
            while (*p && isspace((unsigned char)*p)) p++;
            if (*p != '\0') { found = 1; break; }
        }
        if (!found) break;
        if (sscanf(line, "%d", &prn) != 1) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%d", &svn) != 1) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%d", &ura) != 1) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%lf %lf %lf", &e, &di_sc, &omgd_sc) != 3) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%lf %lf %lf", &sqrta, &omg0_sc, &omg_sc) != 3) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%lf %lf %lf", &m0_sc, &af0, &af1) != 3) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%d", &health) != 1) { fclose(fp); return -1; }
        if (!fgets(line, sizeof(line), fp) || sscanf(line, "%d", &cfg) != 1) { fclose(fp); return -1; }

        alm_t a;
        memset(&a, 0, sizeof(a));
        a.sat = (prn >= 193 && prn <= 202) ? satno(SYS_QZS, prn) : satno(SYS_GPS, prn);
        a.svh = health;
        a.svconf = cfg;
        a.week = full_week;
        a.toas = toa_s;
        a.toa = gpst2time(full_week, toa_s);
        a.A = sqrta * sqrta;
        a.e = e;
        a.i0 = (0.3 + di_sc) * SC2RAD;
        a.OMGd = omgd_sc * SC2RAD;
        a.OMG0 = omg0_sc * SC2RAD;
        a.omg = omg_sc * SC2RAD;
        a.M0 = m0_sc * SC2RAD;
        a.f0 = af0;
        a.f1 = af1;
        out[count++] = a;
    }
    fclose(fp);
    (void)declared;
    return count;
}

/* Parse one YUMA (.alm) file into alm_t records. */
static int load_yuma(const char *path, int week_base, alm_t *out, int max_out)
{
    FILE *fp = fopen(path, "r");
    if (!fp) return -1;
    char line[256];
    int count = 0;

    while (count < max_out && fgets(line, sizeof(line), fp)) {
        if (!strstr(line, "almanac for PRN")) continue;
        int prn = 0, health = 0, raw_week = 0;
        double e = 0.0, toa_s = 0.0, i0 = 0.0, omgd = 0.0;
        double sqrta = 0.0, omg0 = 0.0, omg = 0.0, m0 = 0.0, af0 = 0.0, af1 = 0.0;
        int fields = 0;
        while (fgets(line, sizeof(line), fp)) {
            char *colon = strchr(line, ':');
            if (!colon) {
                char *p = line;
                while (*p && isspace((unsigned char)*p)) p++;
                if (*p == '\0') break;
                continue;
            }
            const char *val = colon + 1;
            if (strncmp(line, "ID", 2) == 0) { sscanf(val, "%d", &prn); fields |= 1 << 0; }
            else if (strncmp(line, "Health", 6) == 0) { sscanf(val, "%d", &health); fields |= 1 << 1; }
            else if (strncmp(line, "Eccentricity", 12) == 0) { sscanf(val, "%lf", &e); fields |= 1 << 2; }
            else if (strncmp(line, "Time of Applicability", 21) == 0) { sscanf(val, "%lf", &toa_s); fields |= 1 << 3; }
            else if (strncmp(line, "Orbital Inclination", 19) == 0) { sscanf(val, "%lf", &i0); fields |= 1 << 4; }
            else if (strncmp(line, "Rate of Right Ascen", 19) == 0) { sscanf(val, "%lf", &omgd); fields |= 1 << 5; }
            else if (strncmp(line, "SQRT(A)", 7) == 0) { sscanf(val, "%lf", &sqrta); fields |= 1 << 6; }
            else if (strncmp(line, "Right Ascen at Week", 19) == 0) { sscanf(val, "%lf", &omg0); fields |= 1 << 7; }
            else if (strncmp(line, "Argument of Perigee", 19) == 0) { sscanf(val, "%lf", &omg); fields |= 1 << 8; }
            else if (strncmp(line, "Mean Anom", 9) == 0) { sscanf(val, "%lf", &m0); fields |= 1 << 9; }
            else if (strncmp(line, "Af0", 3) == 0) { sscanf(val, "%lf", &af0); fields |= 1 << 10; }
            else if (strncmp(line, "Af1", 3) == 0) { sscanf(val, "%lf", &af1); fields |= 1 << 11; }
            else if (strncasecmp(line, "week", 4) == 0) { sscanf(val, "%d", &raw_week); fields |= 1 << 12; break; }
        }
        if (fields != ((1 << 13) - 1)) { fclose(fp); return -1; }

        int full_week = raw_week + week_base;
        alm_t a;
        memset(&a, 0, sizeof(a));
        a.sat = (prn >= 193 && prn <= 202) ? satno(SYS_QZS, prn) : satno(SYS_GPS, prn);
        a.svh = health;
        a.week = full_week;
        a.toas = toa_s;
        a.toa = gpst2time(full_week, toa_s);
        a.A = sqrta * sqrta;
        a.e = e;
        a.i0 = i0;
        a.OMGd = omgd;
        a.OMG0 = omg0;
        a.omg = omg;
        a.M0 = m0;
        a.f0 = af0;
        a.f1 = af1;
        out[count++] = a;
    }
    fclose(fp);
    return count;
}

static void emit_case(int *first, const char *label, const char *fixture,
                      int prn, const char *system_code, const alm_t *alm,
                      int q_week, double q_tow)
{
    gtime_t t = gpst2time(q_week, q_tow);
    double rs[3] = {0.0, 0.0, 0.0};
    double dts = 0.0;
    alm2pos(t, alm, rs, &dts);

    if (!*first) printf(",\n");
    *first = 0;
    printf("    {\n");
    printf("      \"label\": \"%s\",\n", label);
    printf("      \"fixture\": \"%s\",\n", fixture);
    printf("      \"system\": \"%s\",\n", system_code);
    printf("      \"prn\": %d,\n", prn);
    printf("      \"alm_week\": %d,\n", alm->week);
    printf("      \"alm_toa_s\": %.17g,\n", alm->toas);
    printf("      \"query_week\": %d,\n", q_week);
    printf("      \"query_tow_s\": %.17g,\n", q_tow);
    printf("      \"rs_m_bits\": ");
    print_bits_vector(rs, 3);
    printf(",\n      \"dts_s_bits\": ");
    print_bits(dts);
    printf("\n    }");
}

int main(int argc, char **argv)
{
    if (argc != 6) {
        fprintf(stderr, "usage: %s <pin> <flags> <sem_path> <yuma_path> <qzss_yuma_path>\n", argv[0]);
        return 1;
    }
    const char *pin = argv[1];
    const char *flags = argv[2];
    const char *sem_path = argv[3];
    const char *yuma_path = argv[4];
    const char *qzss_path = argv[5];

    alm_t sem[64], yuma[64], qzss[64];
    int n_sem = load_sem(sem_path, 2048, sem, 64);
    int n_yuma = load_yuma(yuma_path, 2048, yuma, 64);
    int n_qzss = load_yuma(qzss_path, 2048, qzss, 64);
    if (n_sem <= 0 || n_yuma <= 0 || n_qzss <= 0) {
        fprintf(stderr, "failed to load almanac fixtures: sem=%d yuma=%d qzss=%d\n", n_sem, n_yuma, n_qzss);
        return 1;
    }

    printf("{\n");
    printf("  \"_source\": {\n");
    printf("    \"reference\": \"RTKLIB demo5 alm2pos\",\n");
    printf("    \"commit\": \"%s\",\n", pin);
    printf("    \"compiler_flags\": \"%s\",\n", flags);
    printf("    \"libm\": \"0.2.16\"\n");
    printf("  },\n");
    printf("  \"cases\": [\n");

    int first = 1;
    /* SEM GPS PRNs 1, 2, 17, 32 at toa, toa+3600, toa-7200, next week rollover */
    int sem_indices[] = {0, 1, 16, n_sem - 1};
    double offsets[] = {0.0, 3600.0, -7200.0, 172800.0};
    for (size_t k = 0; k < sizeof(sem_indices) / sizeof(sem_indices[0]); k++) {
        int idx = sem_indices[k];
        if (idx < 0 || idx >= n_sem) continue;
        int prn = 0;
        satsys(sem[idx].sat, &prn);
        for (size_t j = 0; j < sizeof(offsets) / sizeof(offsets[0]); j++) {
            double total = sem[idx].toas + offsets[j];
            int qw = sem[idx].week;
            while (total < 0.0) { total += 604800.0; qw -= 1; }
            while (total >= 604800.0) { total -= 604800.0; qw += 1; }
            char label[96];
            snprintf(label, sizeof(label), "sem_gps_g%02d_dt_%+.0f", prn, offsets[j]);
            emit_case(&first, label, "navcen_2026_w402.al3", prn, "G", &sem[idx], qw, total);
        }
    }

    /* YUMA GPS PRNs 1, 2, 17, 32 at toa, toa+5400, toa-43200 */
    double y_offsets[] = {0.0, 5400.0, -43200.0};
    for (size_t k = 0; k < sizeof(sem_indices) / sizeof(sem_indices[0]); k++) {
        int idx = sem_indices[k];
        if (idx < 0 || idx >= n_yuma) continue;
        int prn = 0;
        satsys(yuma[idx].sat, &prn);
        for (size_t j = 0; j < sizeof(y_offsets) / sizeof(y_offsets[0]); j++) {
            double total = yuma[idx].toas + y_offsets[j];
            int qw = yuma[idx].week;
            while (total < 0.0) { total += 604800.0; qw -= 1; }
            while (total >= 604800.0) { total -= 604800.0; qw += 1; }
            char label[96];
            snprintf(label, sizeof(label), "yuma_gps_g%02d_dt_%+.0f", prn, y_offsets[j]);
            emit_case(&first, label, "navcen_2026_w402.alm", prn, "G", &yuma[idx], qw, total);
        }
    }

    /* QZSS YUMA PRNs 194, 195, 196, 199 (Q02, Q03, Q04, Q07) */
    double q_offsets[] = {0.0, 7200.0, -14400.0};
    for (int idx = 0; idx < n_qzss; idx++) {
        int prn = 0;
        satsys(qzss[idx].sat, &prn);
        for (size_t j = 0; j < sizeof(q_offsets) / sizeof(q_offsets[0]); j++) {
            double total = qzss[idx].toas + q_offsets[j];
            int qw = qzss[idx].week;
            while (total < 0.0) { total += 604800.0; qw -= 1; }
            while (total >= 604800.0) { total -= 604800.0; qw += 1; }
            char label[96];
            snprintf(label, sizeof(label), "yuma_qzss_prn%d_dt_%+.0f", prn, q_offsets[j]);
            emit_case(&first, label, "qzss_q2024155.alm", prn, "J", &qzss[idx], qw, total);
        }
    }

    /* Galileo synthetic YUMA test case exercising MU_GAL in alm2pos */
    alm_t gal;
    memset(&gal, 0, sizeof(gal));
    gal.sat = satno(SYS_GAL, 11);
    gal.svh = 0;
    gal.week = 2317;
    gal.toas = 302400.0;
    gal.toa = gpst2time(2317, 302400.0);
    double gal_sqrta = 5440.618225;
    gal.A = gal_sqrta * gal_sqrta;
    gal.e = 0.0003421;
    gal.i0 = 0.9773843811;
    gal.OMGd = -5.5e-9;
    gal.OMG0 = 1.23456789;
    gal.omg = -0.98765432;
    gal.M0 = 0.45678901;
    gal.f0 = -1.25e-4;
    gal.f1 = 3.637978807e-12;
    emit_case(&first, "yuma_galileo_e11_dt_+0", "synthetic_galileo", 11, "E", &gal, 2317, 302400.0);
    emit_case(&first, "yuma_galileo_e11_dt_+10800", "synthetic_galileo", 11, "E", &gal, 2317, 313200.0);

    printf("\n  ]\n}\n");
    return 0;
}
