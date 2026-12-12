// Inputs to BNC 2.13.7 t_iono::stec. All coordinates are ECEF metres.
// The API supplies geometric light time and the SSR computation epoch.
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <newmat.h>
#include "bncconst.h"
#include "clock_and_orbit/clock_orbit_igs.h"
#include "clock_and_orbit/clock_orbit_rtcm.h"

using namespace std;
extern "C" double portable_fmod(double, double);
extern "C" double portable_tan(double);
#define tan portable_tan
#define fmod portable_fmod

struct bncTime {
    double seconds;
    double gpssec() const { return seconds; }
};

#include "layers.inc"
#include "iono.inc"
#include "utils.inc"

struct Layer {
    double phi, lambda, lonS, vtec, projection;
};
static vector<Layer> samples;
// Non-finite intermediate exception. xyz2ell divides by the horizontal
// radius on the axis. Supply the known spherical station only when sampling
// the layers, leaving t_iono's pierce point and harmonic arithmetic intact.
static t_irc station(const double *xyz, double *geoc) {
    auto rc = xyz2geoc(xyz, geoc);
    if (rc == success) return rc;
    assert(xyz[0] == 0 && xyz[1] == 0 && abs(xyz[2]) == t_CST::rgeoc);
    geoc[0] = copysign(M_PI / 2, xyz[2]);
    geoc[1] = geoc[2] = 0;
    return success;
}

#include "model.inc"

static double codeDelay(double f1GPS, double stec) {
#include "delay.inc"
}

static t_vTec decode(const char *path, int offset, unsigned type, unsigned &epoch) {
    ifstream input(path, ios::binary);
    input.seekg(offset);
    unsigned char data[1029];
    input.read(reinterpret_cast<char *>(data), 3);
    int size = ((data[1] & 3) << 8) + data[2] + 6;
    input.read(reinterpret_cast<char *>(data + 3), size - 3);
    assert(input && data[0] == 0xd3 && (data[3] * 16u + data[4] / 16u) == type);
    SsrCorrRtcm rtcm;
    SsrCorrIgs igsCodec;
    SsrCorr &codec = type == 1264 ? (SsrCorr &)rtcm : (SsrCorr &)igsCodec;
    static SsrCorr::ClockOrbit co;
    static SsrCorr::CodeBias cb;
    static SsrCorr::PhaseBias pb;
    SsrCorr::VTEC _vTEC{};
    int used = 0;
    int rc = codec.GetSSR(&co, &cb, &_vTEC, &pb, (const char *)data, size, &used);
    assert(rc == GCOBR_OK && _vTEC.NumLayers == 2 && used == size);
    epoch = _vTEC.EpochTime;
    t_vTec model;
#include "decode.inc"
    return model;
}

static unsigned long long bits(double x) {
    assert(isfinite(x));
    unsigned long long u;
    static_assert(sizeof u == sizeof x);
    memcpy(&u, &x, sizeof u);
    return u;
}

struct Ray {
    int rx[3], tx[3];
};

static void emit(const Ray &ray, const t_vTec &model, unsigned type, unsigned epoch, int hz) {
    ColumnVector rx(3), tx(3);
    for (int i = 0; i < 3; ++i) {
        rx[i] = ray.rx[i];
        tx[i] = ray.tx[i];
    }
    double dt = (tx - rx).NormFrobenius() / t_CST::c;
    t_iono iono;
    // Model defect exception. BNC multiplies by the sine, attenuating slant
    // content away from zenith. IGS SSR v1.00 §4.5.1 specifies its reciprocal.
    double raw = iono.stec(&model, dt, tx, {double(epoch)}, rx);
    samples.clear();
    double sampled = iono.sampled(&model, dt, tx, {double(epoch)}, rx);
    assert((ray.rx[0] == 0 && ray.rx[1] == 0) || bits(raw) == bits(sampled));
    assert(samples.size() == model._layers.size());
    printf("{\"type\":%u,\"epoch\":%u,\"hz\":%d,\"rx\":[%d,%d,%d],\"tx\":[%d,%d,%d],"
           "\"bnc_stec\":\"%016llx\",\"layers\":[", type, epoch, hz,
           ray.rx[0], ray.rx[1], ray.rx[2], ray.tx[0], ray.tx[1], ray.tx[2], bits(raw));
    for (size_t i = 0; i < samples.size(); ++i) {
        auto l = samples[i];
        printf("%s{\"phi\":\"%016llx\",\"lambda\":\"%016llx\",\"lonS\":\"%016llx\","
               "\"vtec\":\"%016llx\",\"projection\":\"%016llx\"}",
               i ? "," : "", bits(l.phi), bits(l.lambda), bits(l.lonS), bits(l.vtec),
               bits(l.projection));
    }
    printf("],\"metres_per_tecu\":\"%016llx\"}\n", bits(codeDelay(hz, 1.0)));
}

int main(int argc, char **argv) {
    assert(argc == 2);
    unsigned rtcmEpoch, igsEpoch;
    auto rtcm = decode(argv[1], 2030, 1264, rtcmEpoch);
    auto ssr = decode(argv[1], 4665, 4076, igsEpoch);
    Ray rays[] = {
        {{6370000, 0, 0}, {16370000, 20000000, 0}},
        {{6370000, 0, 0}, {26000000, 0, 0}},
        {{-6378137, 0, 0}, {-7000000, -23300000, 7500000}},
        {{-6378137, -1, 0}, {-13300000, 20500000, -8500000}},
        {{4075578, 931852, 4801570}, {15566000, -15430000, 14800000}},
        {{100000, 200000, 6353000}, {-17500000, -12000000, 13900000}},
        {{100000, -200000, -6353000}, {-17500000, 12000000, -13900000}},
        {{0, 0, 6370000}, {0, 0, 26000000}},
        {{0, 0, 6370000}, {17320508, 0, 16370000}},
        {{0, 0, -6370000}, {-15800000, 7000000, -16370000}},
    };
    for (auto &ray : rays) {
        emit(ray, rtcm, 1264, rtcmEpoch, 1575420000);
        emit(ray, ssr, 4076, igsEpoch, 1227600000);
        for (unsigned epoch : {0u, 50400u, 86399u})
            emit(ray, rtcm, 1264, epoch, 1176450000);
        for (unsigned epoch : {21600u, 64800u})
            emit(ray, ssr, 4076, epoch, 1575420000);
    }
}
