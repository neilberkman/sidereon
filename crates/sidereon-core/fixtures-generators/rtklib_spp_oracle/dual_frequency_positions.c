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
    if (argc != 3 ||
        readrnx(argv[1], 1, "-GL1C -GL2W -EL1C -EL7Q -CL2I -CL7I", &obs, NULL, &station) <= 0 ||
        readrnx(argv[2], 1, "", NULL, &nav, NULL) <= 0) return 1;
    sortobs(&obs);
    uniqnav(&nav);
    opt.nf = 2;
    opt.elmin = 10.0 * D2R;
    opt.mode = PMODE_SINGLE;
    opt.ionoopt = IONOOPT_IFLC;
    opt.tropopt = TROPOPT_SAAS;
    opt.sateph = EPHOPT_BRDC;
    const int systems[] = {SYS_GPS | SYS_CMP, SYS_GPS, SYS_GAL};
    const char *names[] = {"gps-beidou", "gps", "galileo"};
    eph_t *original = malloc(nav.n * sizeof(*original));
    if (!original) return 1;
    memcpy(original, nav.eph, nav.n * sizeof(*original));
    printf("{\"provenance\":{\"revision\":\"75a2e56275485b21a67bd35bc94bbeb8936e1a74\","
           "\"generator\":\"fixtures-generators/rtklib_spp_oracle/generate_beidou_codes.sh positions\","
           RTKLIB_BUILD_PROVENANCE "},\"seed_m\":");
    print_bits_vector(station.pos, 3);
    printf(",\"cases\":[");
    int emitted = 0;
    for (int type = 0; type < 3; type++) {
        opt.navsys = systems[type];
        for (int i = 0, epoch_index = 0; i < obs.n; epoch_index++) {
            obsd_t epoch[MAXOBS];
            int end = i + 1, n = 0;
            while (end < obs.n && timediff(obs.data[end].time, obs.data[i].time) == 0.0) end++;
            for (; i < end && n < MAXOBS; i++) {
                obsd_t ob = obs.data[i];
                int sys = satsys(ob.sat, NULL), f2 = seliflc(opt.nf, sys);
                if (!(sys & opt.navsys) || ob.P[0] == 0.0 || ob.P[f2] == 0.0) continue;
                if (sys == SYS_CMP && (ob.code[0] != CODE_L2I || ob.code[f2] != CODE_L7I)) continue;
                if (sys == SYS_GPS && (ob.code[0] != CODE_L1C || ob.code[f2] != CODE_L2W)) continue;
                if (sys == SYS_GAL && (ob.code[0] != CODE_L1C || ob.code[f2] != CODE_L7Q)) continue;
                epoch[n++] = ob;
            }
            i = end;
            if (n < 4) continue;
            sol_t sol = {{0}}, no_delay = {{0}};
            ssat_t ssat[MAXSAT] = {{0}};
            char msg[256] = "";
            memcpy(sol.rr, station.pos, 3 * sizeof(double));
            memcpy(no_delay.rr, station.pos, 3 * sizeof(double));
            if (!pntpos(epoch, n, &nav, &opt, &sol, NULL, ssat, msg)) continue;
            printf("%s{\"system\":\"%s\",\"epoch\":%d,\"position_m\":",
                   emitted++ ? "," : "", names[type], epoch_index);
            print_bits_vector(sol.rr, 3);
            printf(",\"observations\":[");
            for (int j = 0; j < n; j++) {
                char id[8];
                double var, p[2] = {epoch[j].P[0], epoch[j].P[seliflc(opt.nf, satsys(epoch[j].sat, NULL))]};
                satno2id(epoch[j].sat, id);
                printf("%s{\"sat\":\"%s\",\"raw\":", j ? "," : "", id);
                print_bits_vector(p, 2);
                printf(",\"code\":"); print_bits(prange(&epoch[j], &nav, &opt, &var));
                printf(",\"used\":%s}", ssat[epoch[j].sat - 1].vs ? "true" : "false");
            }
            printf("],\"no_delay_m\":");
            for (int j = 0; j < nav.n; j++) if (satsys(nav.eph[j].sat, NULL) == SYS_CMP)
                nav.eph[j].tgd[0] = nav.eph[j].tgd[1] = 0.0;
            int ok = pntpos(epoch, n, &nav, &opt, &no_delay, NULL, NULL, msg);
            memcpy(nav.eph, original, nav.n * sizeof(*original));
            if (ok) print_bits_vector(no_delay.rr, 3); else printf("null");
            putchar('}');
        }
    }
    printf("]}\n");
    free(original);
    freeobs(&obs);
    freenav(&nav, 0xFF);
    return emitted > 0 ? 0 : 1;
}
