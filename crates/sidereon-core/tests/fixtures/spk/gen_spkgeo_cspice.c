#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <math.h>
#include "SpiceUsr.h"
static void hx(double v){uint64_t u;memcpy(&u,&v,8);printf("\"0x%016llx\"",(unsigned long long)u);}

static int type21_internal_epoch(const char *kernel, SpiceDouble *epoch) {
    SpiceInt handle, integers[6];
    SpiceBoolean found;
    SpiceDouble summary[5], bounds[2], trailer[2];
    dafopr_c(kernel, &handle);
    dafbfs_c(handle);
    daffna_c(&found);
    if (failed_c() || !found) return 1;
    dafgs_c(summary);
    dafus_c(summary, 2, 6, bounds, integers);
    if (failed_c() || integers[3] != 21) return 1;
    const SpiceInt end = integers[5];
    dafgda_c(handle, end - 1, end, trailer);
    if (failed_c() || trailer[1] < 2) return 1;
    const SpiceInt records = (SpiceInt)trailer[1];
    const SpiceInt index = records / 2 - 1;
    const SpiceInt address = end - 1 - records / 100 - records + index;
    dafgda_c(handle, address, address, epoch);
    dafcls_c(handle);
    return failed_c() || !(*epoch > bounds[0] && *epoch < bounds[1]);
}

static int type21(const char *kernel) {
    if (strcmp(tkvrsn_c("TOOLKIT"), "CSPICE_N0067") != 0) return 1;
    SpiceDouble join;
    if (type21_internal_epoch(kernel, &join)) return 1;
    const SpiceDouble epochs[] = {
        757339200.0, 757655424.0, 760501440.0, 765244800.0, 767879989.4592,
        773150400.0, 778420810.5408, 781056000.0, 785799360.0, 788645376.0,
        788961600.0, nextafter(join, -INFINITY), join, nextafter(join, INFINITY)
    };
    furnsh_c(kernel);
    if (failed_c()) return 1;
    printf("{\"source\":\"CSPICE N0067 spkgeo_c, 433 Eros, J2000, Sun-centered\","
           "\"internal_record_epoch_bits\":");
    hx(join);
    printf(",\"cases\":[\n");
    for (size_t i = 0; i < sizeof epochs / sizeof *epochs; ++i) {
        SpiceDouble state[6], light_time;
        spkgeo_c(20000433, epochs[i], "J2000", 10, state, &light_time);
        if (failed_c()) return 1;
        if (i) printf(",\n");
        printf("{\"et_bits\":");
        hx(epochs[i]);
        printf(",\"state_bits\":[");
        for (int axis = 0; axis < 6; ++axis) {
            if (axis) putchar(',');
            hx(state[axis]);
        }
        printf("]}");
    }
    printf("\n]}\n");
    return 0;
}

int main(int argc, char **argv){
  if(argc==3 && strcmp(argv[1],"type21")==0) return type21(argv[2]);
  if(argc!=2){fprintf(stderr,"usage: %s de421.bsp | type21 kernel.bsp\n",argv[0]);return 2;}
  furnsh_c(argv[1]);
  if(failed_c()){fprintf(stderr,"cannot load %s\n",argv[1]);return 1;}
  double epochs[4]={750600000.0,760017600.0,751291200.0,755000000.5};
  int pairs[6][2]={{399,0},{3,399},{4,399},{10,399},{399,3},{5,4}};
  const char*frs[3]={"ECLIPJ2000","B1950","GALACTIC"};
  double rep[2]={751291200.0,755000000.5};
  int rot[2][2]={{4,399},{399,0}};
  int first=1; SpiceDouble st[6],lt;
  printf("{\"source\":\"CSPICE N0067, spkgeo_c on the full NAIF DE421 kernel, source of observe_de.bsp\",\"cases\":[\n");
  #define EMIT(T,O,F,ET) do{ spkgeo_c(T,ET,F,O,st,&lt); if(failed_c()){fprintf(stderr,"fail\n");return 1;} \
    if(!first)printf(",\n"); first=0; printf("{\"target\":%d,\"observer\":%d,\"frame\":\"%s\",\"et\":%.17g,\"et_bits\":",T,O,F,ET); hx(ET); \
    printf(",\"state_bits\":["); for(int k=0;k<6;k++){ if(k)printf(","); hx(st[k]); } printf("],\"state\":["); \
    for(int k=0;k<6;k++){ if(k)printf(","); printf("%.17g",st[k]); } printf("]}"); }while(0)
  for(int p=0;p<6;p++) for(int e=0;e<4;e++) EMIT(pairs[p][0],pairs[p][1],"J2000",epochs[e]);
  for(int p=0;p<2;p++) for(int f=0;f<3;f++) for(int e=0;e<2;e++) EMIT(rot[p][0],rot[p][1],frs[f],rep[e]);
  printf("\n]}\n"); return 0; }
