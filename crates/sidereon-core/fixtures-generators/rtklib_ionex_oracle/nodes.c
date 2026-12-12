/* Include RTKLIB's unmodified reader for its static dataindex. */
#include "ionex.c"

static void print_map(int number, const tec_t *map)
{
    double ep[6];
    const int *n = map->ndata;

    time2epoch(map->time, ep);
    printf("map %d %04.0f-%02.0f-%02.0f %02.0f:%02.0f:%02.0f n %d %d %d"
           " lats %a %a %a lons %a %a %a hgts %a %a %a rb %a\n",
           number, ep[0], ep[1], ep[2], ep[3], ep[4], ep[5], n[0], n[1], n[2],
           map->lats[0], map->lats[1], map->lats[2],
           map->lons[0], map->lons[1], map->lons[2],
           map->hgts[0], map->hgts[1], map->hgts[2], map->rb);
    for (int k = 0; k < n[2]; k++) {
        for (int i = 0; i < n[0]; i++) {
            for (int j = 0; j < n[1]; j++) {
                int index = dataindex(i, j, k, n);
                printf("%d %d %d %a %a\n", k, i, j, map->data[index], map->rms[index]);
            }
        }
    }
}

int main(int argc, char **argv)
{
    nav_t nav = {0};
    if (argc != 2) {
        fprintf(stderr, "usage: %s FILE.INX\n", argv[0]);
        return 2;
    }
    readtec(argv[1], &nav, 0);
    if (nav.nt <= 0) {
        fprintf(stderr, "readtec read no maps from %s\n", argv[1]);
        return 1;
    }
    printf("file %s maps %d\n", argv[1], nav.nt);
    for (int m = 0; m < nav.nt; m++) {
        print_map(m + 1, &nav.tec[m]);
        free(nav.tec[m].data);
        free(nav.tec[m].rms);
    }
    free(nav.tec);
    return fflush(stdout) || ferror(stdout);
}
