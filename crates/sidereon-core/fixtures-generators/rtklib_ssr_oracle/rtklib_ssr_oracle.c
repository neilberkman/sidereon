/*
 * RTKLIB demo5 SSR-corrected satellite states (`satposs` with `EPHOPT_SSRAPC`).
 *
 *   rtklib_ssr_oracle encode-high-rate <ssr-stream> <gps week> <tow s> <rinex-nav-file> <out>
 *   rtklib_ssr_oracle encode-has-grid <ssr-stream> <gps week> <tow s> <out>
 *   rtklib_ssr_oracle encode-beidou <ssr-stream> <gps week> <tow s> <beidou-table> <out>
 *   rtklib_ssr_oracle states <gps week> <tow s> <offsets> <last offsets> <ssr-stream>
 *                     <rinex-nav-file> [--only <system letters>] [--beidou-ssr-iod]
 *   rtklib_ssr_oracle points <gps week> <tow s> <rinex-nav-file> <ssr-stream>
 *                     <galileo gps week> <galileo tow s> <galileo-rinex-nav-file>
 *
 * A stream path ending in `.hex` is read as hexadecimal frames, one per line, with `#`
 * comment lines.
 *
 * The SSR streams are decoded frame by frame with the unmodified `decode_rtcm3`,
 * starting from the receiver time (week, tow), as `input_rtcm3` decodes each frame it
 * completes.
 *
 * encode-high-rate decodes the first two SSR epochs of the stream and, for each, writes
 * with the unmodified `gen_rtcm3`:
 *   - at the epoch T: the GPS, GLONASS and Galileo combined orbit and clock messages
 *     (1060, 1066, 1243) of every satellite with an orbit and a clock, as decoded, then
 *     their high-rate clock messages (1062, 1068, 1245) with the IOD SSR of the orbit;
 *   - at T + 5 s: high-rate clock messages with other values, the Galileo one with an
 *     IOD SSR one above the orbit's, which `satpos_ssr` does not apply.
 * It also writes, at both epochs, SBAS combined orbit and clock messages (IGS SSR 4076
 * subtype 123) and high-rate clocks (subtype 124) for each SBAS satellite of the
 * navigation file, with orbit terms
 * (0.4321 + 0.01 (prn mod 3), -0.7364, 0.2948) m and rates (0.001, -0.002, 0.0004) m/s,
 * clock terms 0.1234 m and -0.0005 m/s, and the IODN of the satellite's record as the
 * issue. Native RTCM SBAS SSR is not used: RTKLIB demo5 numbers its satellites from PRN
 * 120, RTCM 10403.3 Table 3.5-101 from PRN 119. `selseph` reads no issue; the file holds
 * one record per SBAS satellite, so the issue and the nearest record agree.
 * Each high-rate clock is ((37 prn + 11 epoch + 5 batch) mod 401 - 200) mm, epoch and
 * batch counting from 0.
 *
 * encode-has-grid decodes the first SSR epoch and writes, at that epoch, the GPS and
 * Galileo combined orbit and clock messages with every rate term zero and each orbit
 * and clock term on the Galileo HAS grid: radial and clock k * 0.0025 m, along and cross
 * k * 0.0080 m (HAS SIS ICD 1.0, Table 25 and 30), with k the integer nearest the decoded
 * term for which RTKLIB's decoded value, n * 1E-4 (n * 4E-4 along and cross) for the n
 * the message carries, equals k * 0.0025 (k * 0.0080) in binary64. A HAS correction of
 * those k then holds the corrections RTKLIB decodes, bit for bit.
 *
 * encode-beidou copies the stream frame by frame and writes, in place of each native
 * BeiDou combined orbit and clock frame (1261), an IGS SSR one (4076 subtype 103) with
 * the unmodified `gen_rtcm3`, of the same epoch, IOD SSR, update interval, reference
 * datum and multiple-message bit, holding the corrections BNC 2.13.7 decodes from that
 * frame (`<stream>.bnc.jsonl`, written by fixtures-generators/bnc_ssr_oracle). RTKLIB
 * demo5 cannot read the native frames: `decode_ssr4` reads a BeiDou record as a 10-bit
 * IODE and a 24-bit IOD CRC after a satellite number offset by one (`np=6, ni=10,
 * nj=24, offp=1`), where these frames carry an 8-bit IOD and the satellite number
 * itself. Its IGS SSR decoder reads the 8-bit IOD and the satellite number. The table
 * holds, per frame, a line `frame <byte offset> <epoch tow> <IOD SSR> <update
 * interval index> <reference datum> <satellites>` and then one line per satellite: PRN,
 * IOD, then the six orbit terms (radial, along, cross and their rates) and the three
 * clock terms as BNC gives them, each binary64 as 16 hexadecimal digits.
 *
 * states reads the navigation file with the unmodified `readrnx` and sorts it with
 * `uniqnav`, as `postpos` does. It decodes the stream; at the end of each SSR epoch
 * (before the first frame of a later epoch, and at the end of the stream) it copies
 * every satellite's decoded corrections whose orbit and clock IOD SSR agree into
 * `nav.ssr`, as `postpos` and `rtksvr` do, and then places one pseudorange per satellite
 * with corrections at each observation epoch: the epoch plus each of <offsets> (seconds,
 * comma separated), or of <last offsets> after the last SSR epoch. The pseudorange is
 * 20000 km plus 2000 km times the fractional part of 0.6180339887498949 (sat + 7 k), k
 * counting the observation epochs from 0. The unmodified `satposs` with `EPHOPT_SSRAPC`
 * (and the observation epoch as `teph`) then gives each satellite's position, velocity
 * and clock at its transmission epoch. The program forms that epoch as `satposs` does,
 * `timeadd(timeadd(obs.time, -P/CLIGHT), -dt)` with `dt` from `ephclk`, and checks that
 * the unmodified `satpos` at it gives `satposs`'s state, bit for bit. With --only, the
 * cases of the satellites of the other systems are left out of the output (they are
 * still placed and evaluated). With --beidou-ssr-iod, each BeiDou correction copied into
 * `nav.ssr` names its record by the record's AODE: `seleph` matches a BeiDou issue
 * against the RINEX AODE, where IGS SSR (IDF012) states the IOD `mod(toe/720, 240)` of
 * the record, `toe` in BDT seconds of week. The record of that IOD gives its AODE; where
 * no record has that IOD, the issue is set to one no record holds. Two records of the
 * same IOD and different AODEs stop the program.
 *
 * points evaluates the unmodified `satpos` (`EPHOPT_SSRAPC`) for G30 at the receiver
 * time itself, with that time as `teph`, after decoding, with the unmodified
 * `decode_rtcm3`, a combined orbit and clock message (1060) and possibly a high-rate
 * clock message (1062) the unmodified `gen_rtcm3` writes at that time for each case of
 * `point_cases`: raw RTCM orbit fields, clock C0 and high-rate clock C0 (radial and
 * clocks in 0.1 mm, along and cross in 0.4 mm), no rate terms, update interval index 0,
 * IOD SSR 3 and the issue of the record `seleph` selects at that time. Then it decodes
 * every frame of <ssr-stream> and evaluates each satellite it corrects the same way.
 * Last, it does the same for E01 at the Galileo time, over the Galileo navigation file,
 * with Galileo messages (1243) for `galileo_point_cases` and I/NAV records only.
 *
 * `EPHOPT_SSRCOM` is not run: `satantoff` moves the position by the ionosphere-free
 * combination of two frequencies' offsets, with the Sun of `sunmoonpos` at zero Earth
 * orientation parameters, a different model from the crate's centre-of-mass conversion.
 *
 * Each case is one JSON array:
 *   [sat, observation epoch J2000 whole seconds, pseudorange bits,
 *    transmission epoch J2000 whole seconds or null, its fraction (time.sec) bits or null,
 *    stream bytes decoded, ssr, state]
 * with `ssr` null where `nav.ssr` holds no orbit or clock for the satellite, else
 *   [orbit epoch, clock epoch, high-rate clock epoch (J2000 whole seconds, null where
 *    none), iode, orbit IOD SSR, clock IOD SSR, high-rate clock IOD SSR, svh]
 * and `state` null where `satpos` gives none, else
 *   [x, y, z, vx, vy, vz, clock]
 * with every binary64 as its 16 hexadecimal digits. J2000 whole seconds are
 * `gtime_t.time - 946728000`. In a run with --beidou-ssr-iod, the issue of a BeiDou
 * case is the IOD the stream carries, not the AODE `nav.ssr` holds.
 *
 * Each point is one JSON array:
 *   [case name, sat, J2000 whole seconds, iode,
 *    [deph radial, deph along, deph cross, dclk C0, high-rate clock or null], svh, state]
 * with the corrections as `decode_rtcm3` stores them and `state` as above.
 */
#include "ephemeris.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../rtklib_bits.h"

/* postpos.c calls these interface hooks; the oracle shows no progress. */
extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

/* decode_rtcm3 is external in rtcm3.c without a declaration in rtklib.h. */
extern int decode_rtcm3(rtcm_t *rtcm);

#define J2000_UNIX_S INT64_C(946728000)
#define PREAMBLE_RTCM3 0xD3
#define MAX_OFFSETS 32

static int64_t j2000_whole(gtime_t t) { return (int64_t)t.time - J2000_UNIX_S; }

static uint8_t *read_file(const char *path, long *len)
{
    FILE *fp = fopen(path, "rb");
    uint8_t *buf;
    if (!fp) {
        fprintf(stderr, "cannot open %s\n", path);
        exit(2);
    }
    fseek(fp, 0, SEEK_END);
    *len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    buf = malloc((size_t)*len + 1);
    if (!buf || fread(buf, 1, (size_t)*len, fp) != (size_t)*len) {
        fprintf(stderr, "cannot read %s\n", path);
        exit(2);
    }
    fclose(fp);
    if (strlen(path) > 4 && !strcmp(path + strlen(path) - 4, ".hex")) {
        long in = 0, n = 0;
        int high = -1, comment = 0;
        for (in = 0; in < *len; in++) {
            int c = buf[in], v;
            if (c == '\n') comment = 0;
            if (c == '#') comment = 1;
            if (comment) continue;
            if (c >= '0' && c <= '9') v = c - '0';
            else if (c >= 'a' && c <= 'f') v = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') v = c - 'A' + 10;
            else continue;
            if (high < 0) high = v;
            else {
                buf[n++] = (uint8_t)(high * 16 + v);
                high = -1;
            }
        }
        *len = n;
    }
    return buf;
}

/* Find the next CRC-valid frame at or after *pos; return its offset or -1. */
static long next_frame(const uint8_t *buf, long len, long *pos, int *frame_len)
{
    while (*pos + 6 <= len) {
        long at = *pos;
        int body;
        if (buf[at] != PREAMBLE_RTCM3) {
            (*pos)++;
            continue;
        }
        body = ((buf[at + 1] & 3) << 8) | buf[at + 2];
        if (at + 6 + body > len) return -1;
        if (rtk_crc24q(buf + at, 3 + body) != getbitu(buf + at, (3 + body) * 8, 24)) {
            (*pos)++;
            continue;
        }
        *frame_len = 6 + body;
        *pos = at + 6 + body;
        return at;
    }
    return -1;
}

/* Load one frame into rtcm's buffer and decode it, as input_rtcm3 does once the frame
 * is complete. */
static int decode_one(rtcm_t *rtcm, const uint8_t *frame, int frame_len)
{
    memcpy(rtcm->buff, frame, (size_t)frame_len);
    rtcm->len = frame_len - 3;
    rtcm->nbyte = 0;
    return decode_rtcm3(rtcm);
}

static int is_ssr_type(int type)
{
    return (1057 <= type && type <= 1068) || (1240 <= type && type <= 1263) ||
           type == 4076;
}

/* The SSR epoch a frame carries, as RTKLIB reads it, from a copy of the decoder. */
static gtime_t frame_epoch(const rtcm_t *rtcm, const uint8_t *frame, int frame_len)
{
    static rtcm_t probe;
    probe = *rtcm;
    decode_one(&probe, frame, frame_len);
    return probe.time;
}

static void emit(rtcm_t *rtcm, int type, int subtype, int sync, FILE *out)
{
    if (!gen_rtcm3(rtcm, type, subtype, sync)) {
        fprintf(stderr, "gen_rtcm3 wrote no message %d/%d\n", type, subtype);
        exit(2);
    }
    if (fwrite(rtcm->buff, 1, (size_t)rtcm->nbyte, out) != (size_t)rtcm->nbyte) {
        fprintf(stderr, "write failed\n");
        exit(2);
    }
}

/* Mark the satellites of `sys` with an orbit and a clock for the encoder. */
static int mark_corrected(rtcm_t *rtcm, int sys)
{
    int i, n = 0;
    for (i = 0; i < MAXSAT; i++) {
        ssr_t *ssr = rtcm->ssr + i;
        ssr->update = satsys(i + 1, NULL) == sys && ssr->t0[0].time && ssr->t0[1].time;
        n += ssr->update;
    }
    return n;
}

/* GPS, GLONASS and Galileo in RTCM SSR; SBAS in IGS SSR (4076 subtypes 123 and 124),
 * whose satellite numbers RTKLIB demo5 reads from PRN 119 as RTCM 10403.3 Table 3.5-101
 * and IGS SSR IDF011 do (its native RTCM SBAS SSR reads them from PRN 120). */
static const int encoded_systems[] = {SYS_GPS, SYS_GLO, SYS_GAL, SYS_SBS};
static const int combined_types[] = {1060, 1066, 1243, 4076};
static const int combined_subtypes[] = {0, 0, 0, 123};
static const int high_rate_types[] = {1062, 1068, 1245, 4076};
static const int high_rate_subtypes[] = {0, 0, 0, 124};

/* The IODN of the RINEX SBAS record of `prn` (the last field of its fourth line); `seph_t`
 * keeps no IODN. */
static int sbas_iodn(const char *navpath, int prn)
{
    char line[256], want[8];
    int found = -1, row = -1;
    FILE *fp = fopen(navpath, "r");
    if (!fp) return -1;
    snprintf(want, sizeof want, "S%02d ", prn - 100);
    while (fgets(line, sizeof line, fp)) {
        if (!strncmp(line, want, 4)) row = 0;
        else if (row >= 0 && ++row == 3 && strlen(line) > 61) {
            found = (int)floor(atof(line + 61) + 0.5);
            row = -1;
        }
    }
    fclose(fp);
    return found;
}

/* Orbit and clock corrections for each SBAS satellite of the navigation file, naming
 * its record by IODN, the issue IGS SSR states for SBAS. `selseph` reads no issue, so the
 * file holds one record per satellite. */
static void add_sbas_corrections(rtcm_t *rtcm, const nav_t *nav, const char *navpath)
{
    int i;
    for (i = 0; i < nav->ns; i++) {
        const seph_t *seph = nav->seph + i;
        ssr_t *ssr = rtcm->ssr + seph->sat - 1;
        int prn;
        satsys(seph->sat, &prn);
        ssr->t0[0] = ssr->t0[1] = rtcm->time;
        ssr->udi[0] = ssr->udi[1] = 10.0;
        ssr->iod[0] = ssr->iod[1] = 1;
        ssr->iode = sbas_iodn(navpath, prn);
        if (ssr->iode < 0) {
            fprintf(stderr, "no IODN for SBAS PRN %d\n", prn);
            exit(2);
        }
        ssr->iodcrc = 0;
        ssr->deph[0] = 0.4321 + 0.01 * (prn % 3);
        ssr->deph[1] = -0.7364;
        ssr->deph[2] = 0.2948;
        ssr->ddeph[0] = 0.001;
        ssr->ddeph[1] = -0.002;
        ssr->ddeph[2] = 0.0004;
        ssr->dclk[0] = 0.1234;
        ssr->dclk[1] = -0.0005;
        ssr->dclk[2] = 0.0;
    }
}

static void write_high_rate_epoch(rtcm_t *rtcm, int epoch, FILE *out)
{
    gtime_t t = rtcm->time;
    int s, i, batch;

    for (s = 0; s < 4; s++) {
        if (mark_corrected(rtcm, encoded_systems[s])) {
            emit(rtcm, combined_types[s], combined_subtypes[s], 1, out);
        }
    }
    for (batch = 0; batch < 2; batch++) {
        rtcm->time = timeadd(t, 5.0 * batch);
        for (s = 0; s < 4; s++) {
            if (!mark_corrected(rtcm, encoded_systems[s])) continue;
            for (i = 0; i < MAXSAT; i++) {
                ssr_t *ssr = rtcm->ssr + i;
                int prn;
                if (!ssr->update) continue;
                satsys(i + 1, &prn);
                ssr->hrclk = (double)((37 * prn + 11 * epoch + 5 * batch) % 401 - 200) * 1E-3;
                ssr->udi[2] = 5.0;
                ssr->iod[2] = ssr->iod[0];
                if (batch == 1 && encoded_systems[s] == SYS_GAL) {
                    ssr->iod[2] = (ssr->iod[0] + 1) % 16;
                }
            }
            emit(rtcm, high_rate_types[s], high_rate_subtypes[s], s < 3, out);
        }
    }
    rtcm->time = t;
    for (i = 0; i < MAXSAT; i++) rtcm->ssr[i].update = 0;
}

/* The integer k nearest `value / scale` for which `n * unit`, n = k * scale / unit, is
 * `k * scale` in binary64. */
static double has_grid(double value, double scale, double unit)
{
    long base = (long)floor(value / scale + 0.5), step;
    for (step = 0; step < 64; step++) {
        long k;
        int sign;
        for (sign = 0; sign < 2; sign++) {
            long ratio = (long)floor(scale / unit + 0.5);
            k = sign ? base - step : base + step;
            if ((double)(int)(k * ratio) * unit == (double)k * scale) return (double)k * scale;
            if (!step) break;
        }
    }
    fprintf(stderr, "no HAS grid value near %.6f\n", value);
    exit(2);
}

static void write_has_grid_epoch(rtcm_t *rtcm, FILE *out)
{
    static const int systems[] = {SYS_GPS, SYS_GAL};
    static const int types[] = {1060, 1243};
    int s, i, k;
    for (s = 0; s < 2; s++) {
        if (!mark_corrected(rtcm, systems[s])) continue;
        for (i = 0; i < MAXSAT; i++) {
            ssr_t *ssr = rtcm->ssr + i;
            if (!ssr->update) continue;
            ssr->deph[0] = has_grid(ssr->deph[0], 0.0025, 1E-4);
            ssr->deph[1] = has_grid(ssr->deph[1], 0.0080, 4E-4);
            ssr->deph[2] = has_grid(ssr->deph[2], 0.0080, 4E-4);
            for (k = 0; k < 3; k++) ssr->ddeph[k] = 0.0;
            ssr->dclk[0] = has_grid(ssr->dclk[0], 0.0025, 1E-4);
            ssr->dclk[1] = ssr->dclk[2] = 0.0;
        }
        emit(rtcm, types[s], 0, s == 0, out);
    }
    for (i = 0; i < MAXSAT; i++) rtcm->ssr[i].update = 0;
}

static int encode(const char *path, int week, double tow, int epochs, int has_grid_mode,
                  const char *navpath, const char *outpath)
{
    static rtcm_t rtcm;
    static nav_t nav;
    long len, pos = 0, at;
    int frame_len, pending = 0, done = 0;
    gtime_t epoch = {0};
    uint8_t *buf = read_file(path, &len);
    FILE *out = fopen(outpath, "wb");

    if (!out) {
        fprintf(stderr, "cannot write %s\n", outpath);
        return 2;
    }
    if (navpath && readrnx(navpath, 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "readrnx could not read %s\n", navpath);
        return 2;
    }
    init_rtcm(&rtcm);
    rtcm.time = gpst2time(week, tow);
    while ((at = next_frame(buf, len, &pos, &frame_len)) >= 0) {
        int type = getbitu(buf + at, 24, 12);
        if (!is_ssr_type(type)) continue;
        if (pending && timediff(frame_epoch(&rtcm, buf + at, frame_len), epoch) > 1E-3) {
            rtcm.time = epoch;
            if (has_grid_mode) write_has_grid_epoch(&rtcm, out);
            else {
                if (!done) add_sbas_corrections(&rtcm, &nav, navpath);
                write_high_rate_epoch(&rtcm, done, out);
            }
            pending = 0;
            if (++done >= epochs) break;
        }
        decode_one(&rtcm, buf + at, frame_len);
        if (!pending || timediff(rtcm.time, epoch) > 0.0) epoch = rtcm.time;
        pending = 1;
    }
    if (pending && done < epochs) {
        rtcm.time = epoch;
        if (has_grid_mode) write_has_grid_epoch(&rtcm, out);
        else write_high_rate_epoch(&rtcm, done, out);
    }
    fclose(out);
    free(buf);
    return 0;
}

/* RTCM 10403.3 DF391 and IGS SSR IDF004: the update interval of each index, seconds. */
static const double update_interval_s[16] = {1,    2,   5,   10,   15,   30,   60,   120,
                                             240,  300, 600, 900,  1800, 3600, 7200, 10800};

static double hex_double(const char *text)
{
    uint64_t bits = strtoull(text, NULL, 16);
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static int encode_beidou(const char *path, int week, double tow, const char *tablepath,
                         const char *outpath)
{
    static rtcm_t rtcm;
    long len, pos = 0, at;
    int frame_len, replaced = 0;
    gtime_t receiver = gpst2time(week, tow);
    uint8_t *buf = read_file(path, &len);
    FILE *table = fopen(tablepath, "r");
    FILE *out = fopen(outpath, "wb");

    if (!table || !out) {
        fprintf(stderr, "cannot open %s or %s\n", tablepath, outpath);
        return 2;
    }
    init_rtcm(&rtcm);
    while ((at = next_frame(buf, len, &pos, &frame_len)) >= 0) {
        const uint8_t *frame = buf + at;
        long offset;
        int epoch, iod, udi, datum, nsat, sync, i;
        if (getbitu(frame, 24, 12) != 1261) {
            if (fwrite(frame, 1, (size_t)frame_len, out) != (size_t)frame_len) {
                fprintf(stderr, "write failed\n");
                return 2;
            }
            continue;
        }
        /* RTCM SSR header of 1261: epoch at bit 36, update interval at 56, multiple
         * message bit at 60, reference datum at 61, IOD SSR at 62. */
        if (fscanf(table, " frame %ld %d %d %d %d %d", &offset, &epoch, &iod, &udi, &datum,
                   &nsat) != 6 ||
            offset != at || udi < 0 || udi > 15 || (int)getbitu(frame, 36, 20) != epoch ||
            (int)getbitu(frame, 56, 4) != udi || (int)getbitu(frame, 61, 1) != datum ||
            (int)getbitu(frame, 62, 4) != iod) {
            fprintf(stderr, "the BeiDou table does not describe the frame at byte %ld\n", at);
            return 2;
        }
        sync = (int)getbitu(frame, 60, 1);
        memset(rtcm.ssr, 0, sizeof(rtcm.ssr));
        rtcm.time = gpst2time(week, epoch);
        if (timediff(rtcm.time, receiver) > 302400.0) rtcm.time = timeadd(rtcm.time, -604800.0);
        if (timediff(rtcm.time, receiver) < -302400.0) rtcm.time = timeadd(rtcm.time, 604800.0);
        for (i = 0; i < nsat; i++) {
            char terms[9][17];
            int prn, sat_iod, sat, k;
            ssr_t *ssr;
            if (fscanf(table, " %d %d %16s %16s %16s %16s %16s %16s %16s %16s %16s", &prn,
                       &sat_iod, terms[0], terms[1], terms[2], terms[3], terms[4], terms[5],
                       terms[6], terms[7], terms[8]) != 11 ||
                !(sat = satno(SYS_CMP, prn))) {
                fprintf(stderr, "bad BeiDou table row for the frame at byte %ld\n", at);
                return 2;
            }
            ssr = rtcm.ssr + sat - 1;
            ssr->t0[0] = ssr->t0[1] = rtcm.time;
            ssr->udi[0] = ssr->udi[1] = update_interval_s[udi];
            ssr->iod[0] = ssr->iod[1] = iod;
            ssr->iode = sat_iod;
            ssr->refd = datum;
            for (k = 0; k < 3; k++) {
                ssr->deph[k] = hex_double(terms[k]);
                ssr->ddeph[k] = hex_double(terms[3 + k]);
                ssr->dclk[k] = hex_double(terms[6 + k]);
            }
            ssr->update = 1;
        }
        emit(&rtcm, 4076, 103, sync, out);
        /* IGS SSR header: update interval at bit 67. */
        if ((int)getbitu(rtcm.buff, 67, 4) != udi) {
            fprintf(stderr, "update interval index %d not written\n", udi);
            return 2;
        }
        replaced++;
    }
    if (fscanf(table, " %*s") != EOF) {
        fprintf(stderr, "BeiDou table rows left over\n");
        return 2;
    }
    fclose(table);
    fclose(out);
    free(buf);
    fprintf(stderr, "%d BeiDou frames replaced\n", replaced);
    return 0;
}

static int parse_offsets(const char *text, double *offsets)
{
    int n = 0;
    const char *p = text;
    while (*p && n < MAX_OFFSETS) {
        char *end;
        offsets[n++] = strtod(p, &end);
        if (end == p) break;
        p = *end == ',' ? end + 1 : end;
    }
    return n;
}

static void print_whole_or_null(gtime_t t, const char *separator)
{
    fputs(separator, stdout);
    if (!t.time) {
        printf("null");
        return;
    }
    if (t.sec != 0.0) {
        fprintf(stderr, "SSR epoch with a fraction of a second\n");
        exit(2);
    }
    printf("%" PRId64, j2000_whole(t));
}

static int first_case = 1, obs_index = 0;
/* states options: the system letters of the cases written (all when NULL), and whether
 * BeiDou corrections name their record by AODE. */
static const char *only_systems = NULL;
static int beidou_ssr_iod = 0;
/* The issue each satellite's correction in nav.ssr carried in the stream. */
static int stream_iode[MAXSAT];

static void evaluate(nav_t *nav, gtime_t obs_time, long decoded)
{
    static obsd_t obs[MAXOBS];
    static double rs[6 * MAXOBS], dts[2 * MAXOBS], var[MAXOBS];
    static int svh[MAXOBS];
    const double golden = 0.6180339887498949;
    int n = 0, i, j;

    for (i = 0; i < MAXSAT && n < MAXOBS; i++) {
        const ssr_t *ssr = nav->ssr + i;
        if (!ssr->t0[0].time && !ssr->t0[1].time) continue;
        memset(obs + n, 0, sizeof(obs[n]));
        obs[n].time = obs_time;
        obs[n].sat = (uint8_t)(i + 1);
        obs[n].P[0] = 2.0E7 + 2.0E6 * fmod(golden * (double)(i + 1 + 7 * obs_index), 1.0);
        n++;
    }
    satposs(obs_time, obs, n, nav, EPHOPT_SSRAPC, rs, dts, var, svh);
    for (j = 0; j < n; j++) {
        const ssr_t *ssr = nav->ssr + obs[j].sat - 1;
        double check_rs[6], check_dts[2], check_var, dt;
        int check_svh, ok = 0;
        gtime_t tx = timeadd(obs[j].time, -obs[j].P[0] / CLIGHT);
        int have_tx = ephclk(tx, obs_time, obs[j].sat, nav, &dt);
        char id[8];

        if (have_tx) {
            tx = timeadd(tx, -dt);
            ok = satpos(tx, obs_time, obs[j].sat, EPHOPT_SSRAPC, nav, check_rs, check_dts,
                        &check_var, &check_svh);
            if (ok && (memcmp(check_rs, rs + 6 * j, sizeof(check_rs)) ||
                       memcmp(check_dts, dts + 2 * j, sizeof(check_dts)) ||
                       check_dts[0] == 0.0)) {
                fprintf(stderr, "satpos and satposs states differ for sat %d\n", obs[j].sat);
                exit(2);
            }
            if (!ok && memcmp(rs + 6 * j, (double[6]){0}, sizeof(check_rs))) {
                fprintf(stderr, "satposs has a state satpos refuses for sat %d\n", obs[j].sat);
                exit(2);
            }
        }
        satno2id(obs[j].sat, id);
        if (only_systems && !strchr(only_systems, id[0])) continue;
        printf("%s\n[\"%s\",%" PRId64 ",", first_case ? "" : ",", id, j2000_whole(obs_time));
        print_bits(obs[j].P[0]);
        if (have_tx) {
            printf(",%" PRId64 ",", j2000_whole(tx));
            print_bits(tx.sec);
        } else {
            printf(",null,null");
        }
        printf(",%ld,[", decoded);
        print_whole_or_null(ssr->t0[0], "");
        print_whole_or_null(ssr->t0[1], ",");
        print_whole_or_null(ssr->t0[2], ",");
        printf(",%d,%d,%d,%d,%d]", stream_iode[obs[j].sat - 1], ssr->iod[0], ssr->iod[1],
               ssr->iod[2], svh[j]);
        if (ok) {
            int k;
            printf(",[");
            for (k = 0; k < 6; k++) {
                print_bits(rs[6 * j + k]);
                putchar(',');
            }
            print_bits(dts[2 * j]);
            printf("]]");
        } else {
            printf(",null]");
        }
        first_case = 0;
    }
    obs_index++;
}

/* An issue no BeiDou record holds: a RINEX AODE is five bits. */
#define NO_BEIDOU_RECORD_AODE (1 << 16)

/* The AODE of the BeiDou record of `sat` whose IGS SSR IOD, mod(toe/720, 240) with toe in
 * BDT seconds of week, is `iod`. */
static int beidou_aode(const nav_t *nav, int sat, int iod)
{
    int i, aode = NO_BEIDOU_RECORD_AODE;
    for (i = 0; i < nav->n; i++) {
        const eph_t *eph = nav->eph + i;
        if (eph->sat != sat || ((int)eph->toes / 720) % 240 != iod) continue;
        if (aode != NO_BEIDOU_RECORD_AODE && aode != eph->iode) {
            fprintf(stderr, "two AODEs for IOD %d of sat %d\n", iod, sat);
            exit(2);
        }
        aode = eph->iode;
    }
    return aode;
}

static void snapshot(rtcm_t *rtcm, nav_t *nav, gtime_t epoch, const double *offsets, int count,
                     long decoded)
{
    int i;
    for (i = 0; i < MAXSAT; i++) {
        ssr_t *ssr = rtcm->ssr + i;
        if (!ssr->update || ssr->iod[0] != ssr->iod[1]) continue;
        nav->ssr[i] = *ssr;
        stream_iode[i] = ssr->iode;
        if (beidou_ssr_iod && satsys(i + 1, NULL) == SYS_CMP) {
            nav->ssr[i].iode = beidou_aode(nav, i + 1, ssr->iode);
        }
        ssr->update = 0;
    }
    for (i = 0; i < count; i++) evaluate(nav, timeadd(epoch, offsets[i]), decoded);
}

static int states(int week, double tow, const char *mid, const char *last, const char *path,
                  const char *navpath)
{
    static rtcm_t rtcm;
    static nav_t nav;
    double mid_offsets[MAX_OFFSETS], last_offsets[MAX_OFFSETS];
    int n_mid = parse_offsets(mid, mid_offsets), n_last = parse_offsets(last, last_offsets);
    long len, pos = 0, at, decoded = 0;
    int frame_len, pending = 0;
    gtime_t epoch = {0};
    uint8_t *buf = read_file(path, &len);

    if (readrnx(navpath, 1, "", NULL, &nav, NULL) <= 0) {
        fprintf(stderr, "readrnx could not read %s\n", navpath);
        return 2;
    }
    uniqnav(&nav);
    init_rtcm(&rtcm);
    rtcm.time = gpst2time(week, tow);
    printf("[");
    while ((at = next_frame(buf, len, &pos, &frame_len)) >= 0) {
        int type = getbitu(buf + at, 24, 12);
        if (!is_ssr_type(type)) continue;
        if (pending && timediff(frame_epoch(&rtcm, buf + at, frame_len), epoch) > 1E-3) {
            snapshot(&rtcm, &nav, epoch, mid_offsets, n_mid, decoded);
            pending = 0;
        }
        decode_one(&rtcm, buf + at, frame_len);
        decoded = at + frame_len;
        if (!pending || timediff(rtcm.time, epoch) > 0.0) epoch = rtcm.time;
        pending = 1;
    }
    if (pending) snapshot(&rtcm, &nav, epoch, last_offsets, n_last, decoded);
    printf("\n]");
    free(buf);
    fprintf(stderr, "%d observation epochs\n", obs_index);
    return 0;
}

/* The cases of points: raw RTCM orbit fields (radial 0.1 mm, along and cross 0.4 mm),
 * clock C0 and, where given, high-rate clock C0 (0.1 mm). */
struct point_case {
    const char *name;
    int orbit[3];
    int c0;
    int has_high_rate;
    int high_rate_c0;
};
static const struct point_case point_cases[] = {
    {"rac", {-20000, 10000, -3000}, 5000, 0, 0},
    {"rac_zero_clock", {-20000, 10000, -3000}, 0, 0, 0},
    /* HAS radial 1.25 m, along -2 m, cross 3 m, clock -0.75 m (500 x 0.0025, -250 x 0.008,
     * 375 x 0.008, -300 x 0.0025): RTCM SSR subtracts the orbit terms HAS adds. */
    {"has_rac", {-12500, 5000, -7500}, -7500, 0, 0},
    {"has_rac_zero_clock", {-12500, 5000, -7500}, 0, 0, 0},
    {"clock_200m", {10000, 0, 0}, 2000000, 0, 0},
    {"clock_200m_high_rate_997924", {10000, 0, 0}, 2000000, 1, 997924},
    {"clock_200m_high_rate_997925", {10000, 0, 0}, 2000000, 1, 997925},
    {"clock_minus_200m_high_rate_997924", {10000, 0, 0}, -2000000, 1, -997924},
    {"clock_minus_200m_high_rate_997925", {10000, 0, 0}, -2000000, 1, -997925},
    {"clock_max_c0_high_rate_900774", {10000, 0, 0}, 2097151, 1, 900774},
    {"radial_10m", {100000, 0, 0}, 0, 0, 0},
    {"radial_10_0001m", {100001, 0, 0}, 0, 0, 0},
};
/* E01: the HAS orbit deltas above, clock 0 and 0.5 m (200 x 0.0025, 5000 x 0.1 mm). */
static const struct point_case galileo_point_cases[] = {
    {"galileo_has_rac_zero_clock", {-12500, 5000, -7500}, 0, 0, 0},
    {"galileo_has_rac", {-12500, 5000, -7500}, 5000, 0, 0},
};

static int first_point = 1;

static void print_point(const char *name, const nav_t *nav, int sat, gtime_t time)
{
    const ssr_t *ssr = nav->ssr + sat - 1;
    double rs[6], dts[2], var;
    int svh, ok = satpos(time, time, sat, EPHOPT_SSRAPC, nav, rs, dts, &var, &svh), k;
    char id[8];

    satno2id(sat, id);
    printf("%s\n[\"%s\",\"%s\",%" PRId64 ",%d,[", first_point ? "" : ",", name, id,
           j2000_whole(time), ssr->iode);
    for (k = 0; k < 3; k++) {
        print_bits(ssr->deph[k]);
        putchar(',');
    }
    print_bits(ssr->dclk[0]);
    putchar(',');
    if (ssr->t0[2].time) print_bits(ssr->hrclk);
    else printf("null");
    printf("],%d,", svh);
    if (ok) {
        putchar('[');
        for (k = 0; k < 6; k++) {
            print_bits(rs[k]);
            putchar(',');
        }
        print_bits(dts[0]);
        printf("]]");
    } else {
        printf("null]");
    }
    first_point = 0;
}

static void keep_frame(rtcm_t *rtcm, uint8_t frames[][1200], int *lens, int *count)
{
    if (rtcm->nbyte > 1200) {
        fprintf(stderr, "frame too long\n");
        exit(2);
    }
    memcpy(frames[*count], rtcm->buff, (size_t)rtcm->nbyte);
    lens[(*count)++] = rtcm->nbyte;
}

/* Evaluate `cases` for `sat` at `time`: each written as a combined orbit and clock message
 * of type `type` (and a high-rate clock of type `high_rate_type`), decoded and evaluated. */
static int point_set(nav_t *nav, int sat, gtime_t time, int type, int high_rate_type,
                     const struct point_case *cases, int ncases)
{
    static rtcm_t enc, dec;
    static int ready = 0;
    static uint8_t frames[2][1200];
    int lens[2], n, i;
    const eph_t *eph = seleph(time, sat, -1, nav);

    if (!eph) {
        fprintf(stderr, "no record for sat %d\n", sat);
        return 2;
    }
    if (!ready) {
        init_rtcm(&enc);
        init_rtcm(&dec);
        ready = 1;
    }
    for (n = 0; n < ncases; n++) {
        const struct point_case *c = cases + n;
        ssr_t *ssr = enc.ssr + sat - 1;
        int count = 0;
        memset(enc.ssr, 0, sizeof(enc.ssr));
        enc.time = time;
        ssr->t0[0] = ssr->t0[1] = time;
        ssr->udi[0] = ssr->udi[1] = update_interval_s[0];
        ssr->iod[0] = ssr->iod[1] = 3;
        ssr->iode = eph->iode;
        ssr->deph[0] = c->orbit[0] * 1E-4;
        ssr->deph[1] = c->orbit[1] * 4E-4;
        ssr->deph[2] = c->orbit[2] * 4E-4;
        ssr->dclk[0] = c->c0 * 1E-4;
        ssr->update = 1;
        if (!gen_rtcm3(&enc, type, 0, c->has_high_rate)) {
            fprintf(stderr, "gen_rtcm3 wrote no %d\n", type);
            return 2;
        }
        keep_frame(&enc, frames, lens, &count);
        if (c->has_high_rate) {
            ssr->t0[2] = time;
            ssr->udi[2] = update_interval_s[0];
            ssr->iod[2] = 3;
            ssr->hrclk = c->high_rate_c0 * 1E-4;
            if (!gen_rtcm3(&enc, high_rate_type, 0, 0)) {
                fprintf(stderr, "gen_rtcm3 wrote no %d\n", high_rate_type);
                return 2;
            }
            keep_frame(&enc, frames, lens, &count);
        }
        memset(dec.ssr, 0, sizeof(dec.ssr));
        dec.time = time;
        for (i = 0; i < count; i++) decode_one(&dec, frames[i], lens[i]);
        memset(nav->ssr, 0, sizeof(nav->ssr));
        nav->ssr[sat - 1] = dec.ssr[sat - 1];
        print_point(c->name, nav, sat, time);
    }
    return 0;
}

static int points(int week, double tow, const char *navpath, const char *path, int gal_week,
                  double gal_tow, const char *gal_navpath)
{
    static rtcm_t dec;
    static nav_t nav, gal_nav;
    gtime_t time = gpst2time(week, tow), gal_time = gpst2time(gal_week, gal_tow);
    int frame_len, i;
    long len, pos = 0, at;
    uint8_t *buf;

    if (readrnx(navpath, 1, "", NULL, &nav, NULL) <= 0 ||
        readrnx(gal_navpath, 1, "", NULL, &gal_nav, NULL) <= 0) {
        fprintf(stderr, "readrnx could not read %s or %s\n", navpath, gal_navpath);
        return 2;
    }
    uniqnav(&nav);
    uniqnav(&gal_nav);
    printf("[");
    if (point_set(&nav, satno(SYS_GPS, 30), time, 1060, 1062, point_cases,
                  (int)(sizeof(point_cases) / sizeof(point_cases[0])))) {
        return 2;
    }
    buf = read_file(path, &len);
    init_rtcm(&dec);
    dec.time = time;
    while ((at = next_frame(buf, len, &pos, &frame_len)) >= 0) {
        decode_one(&dec, buf + at, frame_len);
    }
    memcpy(nav.ssr, dec.ssr, sizeof(nav.ssr));
    for (i = 0; i < MAXSAT; i++) {
        if (nav.ssr[i].t0[0].time || nav.ssr[i].t0[1].time) {
            print_point("ssra02_1060", &nav, i + 1, time);
        }
    }
    free(buf);
    /* HAS navigation message 0 is I/NAV (HAS SIS ICD Table 21): `seleph` takes I/NAV
     * records only (`setseleph(SYS_GAL, 1)`). */
    setseleph(SYS_GAL, 1);
    if (point_set(&gal_nav, satno(SYS_GAL, 1), gal_time, 1243, 1245, galileo_point_cases,
                  (int)(sizeof(galileo_point_cases) / sizeof(galileo_point_cases[0])))) {
        return 2;
    }
    setseleph(SYS_GAL, 0);
    printf("\n]");
    return 0;
}

int main(int argc, char **argv)
{
    if (argc == 7 && !strcmp(argv[1], "encode-high-rate")) {
        return encode(argv[2], atoi(argv[3]), atof(argv[4]), 2, 0, argv[5], argv[6]);
    }
    if (argc == 6 && !strcmp(argv[1], "encode-has-grid")) {
        return encode(argv[2], atoi(argv[3]), atof(argv[4]), 1, 1, NULL, argv[5]);
    }
    if (argc == 7 && !strcmp(argv[1], "encode-beidou")) {
        return encode_beidou(argv[2], atoi(argv[3]), atof(argv[4]), argv[5], argv[6]);
    }
    if (argc >= 8 && !strcmp(argv[1], "states")) {
        int i;
        for (i = 8; i < argc; i++) {
            if (!strcmp(argv[i], "--only") && i + 1 < argc) only_systems = argv[++i];
            else if (!strcmp(argv[i], "--beidou-ssr-iod")) beidou_ssr_iod = 1;
            else {
                fprintf(stderr, "unknown option %s\n", argv[i]);
                return 2;
            }
        }
        return states(atoi(argv[2]), atof(argv[3]), argv[4], argv[5], argv[6], argv[7]);
    }
    if (argc == 9 && !strcmp(argv[1], "points")) {
        return points(atoi(argv[2]), atof(argv[3]), argv[4], argv[5], atoi(argv[6]),
                      atof(argv[7]), argv[8]);
    }
    fprintf(stderr, "usage: see the comment at the top of %s\n", __FILE__);
    return 2;
}
