#ifndef ORACLE_MATH_H
#define ORACLE_MATH_H

#include <math.h>

extern double portable_sin(double), portable_cos(double), portable_sqrt(double);
extern double portable_asin(double), portable_atan(double), portable_atan2(double, double);
extern double portable_pow(double, double), portable_exp(double), portable_acos(double);
#define sin portable_sin
#define cos portable_cos
#define sqrt portable_sqrt
#define asin portable_asin
#define atan portable_atan
#define atan2 portable_atan2
#define acos portable_acos
#define pow portable_pow
#define exp portable_exp
#endif
