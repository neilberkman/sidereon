#include <stdio.h>
#include "erfa.h"
#include "erfam.h"

int main(void)
{
    int year, month, day, hour, minute, swap;
    double second, dut1, xp, yp;
    int fields = scanf("%d-%d-%dT%d:%d:%lf %d %la %la %la",
                       &year, &month, &day, &hour, &minute, &second,
                       &swap, &dut1, &xp, &yp);
    if (fields != 10) return 1;

    double utc[2], tai[2], tt[2], ut1[2];
    if (eraDtf2d("UTC", year, month, day, hour, minute, second, utc, utc + 1) < 0)
        return 1;
    if (swap) {
        double first = utc[0];
        utc[0] = utc[1];
        utc[1] = first;
    }
    if (eraUtctai(utc[0], utc[1], tai, tai + 1) < 0 ||
        eraTaitt(tai[0], tai[1], tt, tt + 1) ||
        eraUtcut1(utc[0], utc[1], dut1, ut1, ut1 + 1) < 0)
        return 1;

    double celestial[3][3], pole[3][3], terrestrial[3][3], identity[3][3];
    eraC2i06a(tt[0], tt[1], celestial);
    eraPom00(xp, yp, eraSp00(tt[0], tt[1]), pole);
    eraIr(identity);
    eraC2tcio(identity, eraEra00(ut1[0], ut1[1]), pole, terrestrial);

    printf("%a %a %a %a %a %a %a %a\n",
           utc[0], utc[1], tt[0], tt[1], ut1[0], ut1[1], xp, yp);
    for (int i = 0; i < 3; i++)
        printf("%a %a %a\n", celestial[i][0], celestial[i][1], celestial[i][2]);
    for (int i = 0; i < 3; i++)
        printf("%a %a %a\n", terrestrial[i][0], terrestrial[i][1], terrestrial[i][2]);
    return 0;
}
