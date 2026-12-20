#ifndef ORACLE_MATH_H
#define ORACLE_MATH_H

#include <math.h>

#ifdef __cplusplus
extern "C" {
#endif
extern double portable_sin(double), portable_cos(double), portable_sqrt(double);
extern double portable_asin(double), portable_atan(double), portable_atan2(double, double);
extern double portable_pow(double, double), portable_exp(double), portable_acos(double);
#ifdef __cplusplus
}
#endif
#define sin portable_sin
#define cos portable_cos
#define sqrt portable_sqrt
#define asin portable_asin
#define atan portable_atan
#define atan2 portable_atan2
#define acos portable_acos
#define pow portable_pow
#define exp portable_exp
#ifdef PORTABLE_MATH_GEODESIC
#include <float.h>
#include <stdint.h>
#if !defined(FLT_EVAL_METHOD) || FLT_EVAL_METHOD != 0 || FLT_RADIX != 2 || \
    DBL_MANT_DIG != 53 || DBL_MIN_EXP != -1021 || DBL_MAX_EXP != 1024
#error "GeographicLib fixtures require binary64 double and FLT_EVAL_METHOD == 0"
#endif
typedef char geodesic_double_must_be_binary64[sizeof(double) == sizeof(uint64_t) ? 1 : -1];

extern double portable_atanh(double), portable_cbrt(double);
extern double portable_hypot(double, double), portable_remainder(double, double);
extern double portable_remquo(double, double, int *);
#define atanh portable_atanh
#define cbrt portable_cbrt
#define hypot portable_hypot
#define remainder portable_remainder
#define remquo portable_remquo
#endif
#ifdef ORACLE_MATH_LOG
extern double portable_log(double);
#define log portable_log
#endif
#ifdef ORACLE_MATH_TAN
extern double portable_tan(double);
#define tan portable_tan
#endif
#ifdef ORACLE_MATH_SPK
extern double portable_cosh(double), portable_sinh(double);
#define cosh portable_cosh
#define sinh portable_sinh
#endif
#endif
