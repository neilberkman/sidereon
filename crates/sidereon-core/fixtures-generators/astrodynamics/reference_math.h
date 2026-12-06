#include "../portable-math/math.h"

extern double portable_log(double), portable_fmod(double, double);
#define log portable_log
#define fmod portable_fmod
