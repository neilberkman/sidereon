#include "rtklib.h"
#include "../rtklib_bits.h"
#include "pntpos.c"

int showmsg(const char *message, ...) { (void)message; return 0; }
void settspan(gtime_t start, gtime_t end) { (void)start; (void)end; }
void settime(gtime_t time) { (void)time; }

int main(int argc, char **argv)
{
    obs_t obs = {0};
    nav_t nav = {0};
    sta_t station = {0};
    prcopt_t opt = prcopt_default;
    if (argc != 3 || readrnx(argv[1], 1, "-GL1C -GL2W -CL2I -CL7I", &obs, NULL, &station) <= 0 ||
        readrnx(argv[2], 1, "", NULL, &nav, NULL) <= 0) return 1;
    sortobs(&obs);
    uniqnav(&nav);
    opt.navsys = SYS_GPS | SYS_CMP;
    opt.nf = 2;
    opt.mode = PMODE_SINGLE;
    opt.ionoopt = IONOOPT_IFLC;
    opt.tropopt = TROPOPT_SAAS;
    opt.sateph = EPHOPT_BRDC;
    double sumsq = 0.0, maxshift = 0.0;
    int count = 0, rows = 0;
    printf("{\"provenance\":{\"revision\":\"75a2e56275485b21a67bd35bc94bbeb8936e1a74\","
           "\"generator\":\"fixtures-generators/rtklib_spp_oracle/generate_beidou_codes.sh\","
           RTKLIB_BUILD_PROVENANCE "},\"codes\":[");
    eph_t *original = malloc(nav.n * sizeof(*original));
    if (!original) return 1;
    memcpy(original, nav.eph, nav.n * sizeof(*original));
    for (int i = 0; i < obs.n;) {
        obsd_t epoch[MAXOBS];
        int end = i + 1, n = 0;
        while (end < obs.n && timediff(obs.data[end].time, obs.data[i].time) == 0.0) end++;
        for (; i < end && n < MAXOBS; i++) {
            obsd_t ob = obs.data[i];
            if (satsys(ob.sat, NULL) == SYS_GPS && ob.P[0] != 0.0 && ob.P[1] != 0.0) {
                epoch[n++] = ob;
                continue;
            }
            if (satsys(ob.sat, NULL) != SYS_CMP || ob.code[0] != CODE_L2I ||
                ob.code[1] != CODE_L7I || ob.P[0] == 0.0 || ob.P[1] == 0.0) continue;
            epoch[n++] = ob;
            if (rows < 12) {
                double var;
                double delays[2] = {gettgd(ob.sat, &nav, 0) / CLIGHT, gettgd(ob.sat, &nav, 1) / CLIGHT};
                for (int j = 0; j < nav.n; j++) {
                    if (nav.eph[j].sat == ob.sat) {
                        delays[0] = nav.eph[j].tgd[0];
                        delays[1] = nav.eph[j].tgd[1];
                        break;
                    }
                }
                char id[8];
                satno2id(ob.sat, id);
                printf("%s{\"sat\":\"%s\",\"p\":", rows ? "," : "", id);
                print_bits_vector(ob.P, 2);
                printf(",\"tgd\":"); print_bits_vector(delays, 2);
                printf(",\"if\":"); print_bits(prange(&ob, &nav, &opt, &var));
                opt.ionoopt = IONOOPT_OFF;
                printf(",\"b1\":"); print_bits(prange(&ob, &nav, &opt, &var));
                ob.code[0] = CODE_L1P;
                printf(",\"b1cp\":"); print_bits(prange(&ob, &nav, &opt, &var));
                ob.code[0] = CODE_L1D;
                printf(",\"b1cd\":"); print_bits(prange(&ob, &nav, &opt, &var));
                opt.ionoopt = IONOOPT_IFLC;
                printf(",\"b1cd_if\":"); print_bits(prange(&ob, &nav, &opt, &var));
                ob.code[0] = CODE_L1P;
                printf(",\"b1cp_if\":"); print_bits(prange(&ob, &nav, &opt, &var));
                putchar('}');
                rows++;
            }
        }
        i = end;
        if (n < 4) continue;
        sol_t corrected = {{0}}, uncorrected = {{0}};
        char msg[256] = "";
        memcpy(corrected.rr, station.pos, 3 * sizeof(double));
        memcpy(uncorrected.rr, station.pos, 3 * sizeof(double));
        if (!pntpos(epoch, n, &nav, &opt, &corrected, NULL, NULL, msg)) continue;
        for (int j = 0; j < nav.n; j++) if (satsys(nav.eph[j].sat, NULL) == SYS_CMP)
            nav.eph[j].tgd[0] = nav.eph[j].tgd[1] = 0.0;
        int ok = pntpos(epoch, n, &nav, &opt, &uncorrected, NULL, NULL, msg);
        memcpy(nav.eph, original, nav.n * sizeof(*original));
        if (!ok) continue;
        double delta[3];
        for (int j = 0; j < 3; j++) delta[j] = corrected.rr[j] - uncorrected.rr[j];
        double shift = norm(delta, 3);
        sumsq += shift * shift;
        if (shift > maxshift) maxshift = shift;
        count++;
    }
    printf("],\"position_comparison\":{\"epochs\":%d,\"rms_m\":%.17g,\"max_m\":%.17g}}\n",
        count, count ? sqrt(sumsq / count) : 0.0, maxshift);
    free(original);
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return rows > 0 && count > 0 ? 0 : 1;
}
