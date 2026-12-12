/* The analytic Sun and Moon use the same sine and cosine as the RTKLIB oracle. */
#include <jni.h>

extern double portable_sin(double), portable_cos(double);

JNIEXPORT jdouble JNICALL Java_org_orekit_frames_OrbitParameterOracle_00024PortableMath_sin(
    JNIEnv *env, jclass cls, jdouble x) {
    (void)env;
    (void)cls;
    return portable_sin(x);
}

JNIEXPORT jdouble JNICALL Java_org_orekit_frames_OrbitParameterOracle_00024PortableMath_cos(
    JNIEnv *env, jclass cls, jdouble x) {
    (void)env;
    (void)cls;
    return portable_cos(x);
}
