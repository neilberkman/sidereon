#ifndef NEQUICK_G_ORACLE_MATH_H
#define NEQUICK_G_ORACLE_MATH_H

extern double portable_fmod(double, double), portable_log(double);
#define fmod portable_fmod
#define log portable_log

#endif
