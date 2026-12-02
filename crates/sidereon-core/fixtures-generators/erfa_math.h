#include <math.h>

double portable_sin(double);
double portable_cos(double);
double portable_sqrt(double);
double portable_atan(double);
double portable_atan2(double, double);
double portable_fmod(double, double);

#define sin portable_sin
#define cos portable_cos
#define sqrt portable_sqrt
#define atan portable_atan
#define atan2 portable_atan2
#define fmod portable_fmod
