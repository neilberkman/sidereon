/* RTKLIB SBAS ionosphere-grid and satellite-correction oracle.
 *
 * Each scenario is a list of SBAS message bodies: the captured bodies of
 * tests/sbas_real_vectors.rs, the records of the gLAB EMS format example in
 * tests/fixtures/sbas_ems, and constructed PRN masks, IGP masks, ionospheric
 * delays, fast, integrity, degradation, mixed and long-term corrections that
 * place those bodies in a complete correction set. Every body is framed with
 * its CRC-24Q, passed through the unmodified RTKLIB `sbsdecodemsg`, and
 * applied with `sbsupdatecorr`. The scenario then evaluates `sbsioncorr` over
 * receiver positions, look directions and times, and `sbssatcorr` (with the
 * static `sbslongcorr` and `sbsfastcorr` it combines) over satellites, base
 * states and times. Every binary64 result is written as its 16 hexadecimal
 * digits.
 *
 * Each scenario is evaluated on two RTKLIB states. "As broadcast" is fed the
 * bodies as written. "Reference" is fed the bodies with five changes, each
 * an input where RTKLIB departs from RTCA DO-229:
 *   - a vertical delay of 511 ("do not use") is sent with GIVEI 15 ("not
 *     monitored"), which RTKLIB excludes; `decode_sbstype26` reads 511 as a
 *     usable delay of 0 m;
 *   - a type 25 message whose first half `decode_longcorrh` refuses (an empty
 *     record slot in a half without the velocity code, or a half of another
 *     IODP) is replaced by one RTKLIB decodes completely and that carries the
 *     same corrections: its `&&` stops at the refused half and drops the rest;
 *   - every grid point is also entered at its longitude minus 360 degrees
 *     (and the -85 degree points west of -130 at their longitude plus 360),
 *     in bands the scenario leaves empty. `searchigp` looks up longitudes
 *     outside [-180, 180) for a pierce point west of -180 degrees and for the
 *     -85 degree corners near the antimeridian, where no grid point lies;
 *   - after a type 18 mask, each of the band's entries whose index the mask
 *     gives to a point other than the one its type 26 message was sent for is
 *     set aside, and an entry set aside is put back once a later mask places
 *     its point at its index again: `decode_sbstype18` keeps every entry at
 *     its index, which gives the entry's delay, GIVE and epoch to the point
 *     the mask places there. Entries past the mask's points stay as RTKLIB
 *     leaves them, unread until a mask reaches their index;
 *   - after a type 1 mask, each of the mask's slots is given the fast and
 *     long-term corrections (type 7 indicator included) that the earlier masks'
 *     slots last held for the slot's satellite, and none where no earlier mask
 *     listed it: `decode_sbstype1` rewrites only each slot's satellite, which
 *     gives a satellite the mask moves to another slot the corrections that
 *     slot held for another satellite. A satellite the mask keeps at its slot
 *     keeps the slot's corrections, and one it leaves out has no slot in either
 *     state.
 * Away from those inputs the two states hold the same corrections, and the
 * reference case is written only where it differs.
 *
 * A scenario with "stages" is also evaluated after each of several leading
 * runs of its messages: each stage gives the number of messages applied and
 * the corrections they leave, and each satellite case names its stage.
 */
#include "sbas.c"
#include "../rtklib_bits.h"

#define MAXMSG 512
#define PREAMBLE 0x53

typedef struct {
    int week, tow, prn;
    uint8_t body[29];
    uint8_t ref[29];
    int has_ref;
    const char *source;
    const char *record; /* the source text when the body is not constructed */
} msg_t;

static msg_t msgs[MAXMSG];
static int nmsg;
static nav_t nav_bc, nav_ref;

static msg_t *new_msg(int week, int tow, int prn, int type, const char *source)
{
    msg_t *m;
    if (nmsg >= MAXMSG) {
        fprintf(stderr, "too many messages\n");
        exit(1);
    }
    m = msgs + nmsg++;
    memset(m, 0, sizeof *m);
    m->week = week;
    m->tow = tow;
    m->prn = prn;
    m->source = source;
    setbitu(m->body, 0, 8, PREAMBLE);
    setbitu(m->body, 8, 6, (uint32_t)type);
    return m;
}

static void finish(msg_t *m)
{
    m->body[28] &= 0xC0;
    if (!m->has_ref) memcpy(m->ref, m->body, 29);
    m->ref[28] &= 0xC0;
}

static void hex_to_bytes(const char *hex, uint8_t *out, int n)
{
    for (int i = 0; i < n; i++) {
        unsigned int b;
        if (sscanf(hex + 2 * i, "%2X", &b) != 1) {
            fprintf(stderr, "bad hex %s\n", hex);
            exit(1);
        }
        out[i] = (uint8_t)b;
    }
}

static msg_t *captured(int week, int tow, int prn, const char *hex, const char *source)
{
    msg_t *m = new_msg(week, tow, prn, 0, source);
    memset(m->body, 0, 29);
    hex_to_bytes(hex, m->body, 29);
    if (strlen(hex) == 64) m->record = hex;
    finish(m);
    return m;
}

/* type 1: PRN mask of 1-based mask numbers */
static void mt1(int week, int tow, int prn, const int *numbers, int n, int iodp)
{
    msg_t *m = new_msg(week, tow, prn, 1, "constructed");
    for (int i = 0; i < n; i++) setbitu(m->body, 13 + numbers[i], 1, 1);
    setbitu(m->body, 224, 2, (uint32_t)iodp);
    finish(m);
}

/* types 2 to 5: fast corrections */
static void mtfast(int week, int tow, int prn, int type, int iodf, int iodp,
                   const int *prc, const int *udrei)
{
    msg_t *m = new_msg(week, tow, prn, type, "constructed");
    setbitu(m->body, 14, 2, (uint32_t)iodf);
    setbitu(m->body, 16, 2, (uint32_t)iodp);
    for (int i = 0; i < 13; i++) {
        setbits(m->body, 18 + 12 * i, 12, prc[i]);
        setbitu(m->body, 174 + 4 * i, 4, (uint32_t)udrei[i]);
    }
    finish(m);
}

/* type 6: integrity */
static void mt6(int week, int tow, int prn, const int *iodf, const int *udrei)
{
    msg_t *m = new_msg(week, tow, prn, 6, "constructed");
    for (int i = 0; i < 4; i++) setbitu(m->body, 14 + 2 * i, 2, (uint32_t)iodf[i]);
    for (int i = 0; i < 51; i++) setbitu(m->body, 22 + 4 * i, 4, (uint32_t)udrei[i]);
    finish(m);
}

/* type 7: fast-correction degradation */
static void mt7(int week, int tow, int prn, int tlat, int iodp, const int *ai)
{
    msg_t *m = new_msg(week, tow, prn, 7, "constructed");
    setbitu(m->body, 14, 4, (uint32_t)tlat);
    setbitu(m->body, 18, 2, (uint32_t)iodp);
    for (int i = 0; i < 51; i++) setbitu(m->body, 22 + 4 * i, 4, (uint32_t)ai[i]);
    finish(m);
}

/* type 18: IGP mask of 1-based IGP numbers */
static void mt18(int week, int tow, int prn, int nbands, int band, int iodi,
                 const int *numbers, int n)
{
    msg_t *m = new_msg(week, tow, prn, 18, "constructed");
    setbitu(m->body, 14, 4, (uint32_t)nbands);
    setbitu(m->body, 18, 4, (uint32_t)band);
    setbitu(m->body, 22, 2, (uint32_t)iodi);
    for (int i = 0; i < n; i++) setbitu(m->body, 23 + numbers[i], 1, 1);
    finish(m);
}

/* type 26: ionospheric delays; a delay of 511 is sent to the reference
 * state with GIVEI 15 */
static void mt26(int week, int tow, int prn, int band, int block, int iodi,
                 const int *delay, const int *givei)
{
    msg_t *m = new_msg(week, tow, prn, 26, "constructed");
    setbitu(m->body, 14, 4, (uint32_t)band);
    setbitu(m->body, 18, 4, (uint32_t)block);
    for (int i = 0; i < 15; i++) {
        setbitu(m->body, 22 + 13 * i, 9, (uint32_t)delay[i]);
        setbitu(m->body, 31 + 13 * i, 4, (uint32_t)givei[i]);
    }
    setbitu(m->body, 217, 2, (uint32_t)iodi);
    memcpy(m->ref, m->body, 29);
    for (int i = 0; i < 15; i++) {
        if (delay[i] == 511 && givei[i] != 15) {
            setbitu(m->ref, 31 + 13 * i, 4, 15);
            m->has_ref = 1;
        }
    }
    finish(m);
}

typedef struct {
    int n, iode, dpos[3], dvel[3], daf0, daf1, tod;
} lrec_t;

typedef struct {
    int vel, iodp;
    lrec_t rec[2];
} lhalf_t;

/* one long-term half at bit p (RTKLIB decode_longcorrh layout) */
static void put_half(uint8_t *b, int p, const lhalf_t *h)
{
    setbitu(b, p, 1, (uint32_t)h->vel);
    if (!h->vel) {
        for (int k = 0; k < 2; k++) {
            int q = p + 1 + 51 * k;
            const lrec_t *r = h->rec + k;
            setbitu(b, q, 6, (uint32_t)r->n);
            setbitu(b, q + 6, 8, (uint32_t)r->iode);
            for (int i = 0; i < 3; i++) setbits(b, q + 14 + 9 * i, 9, r->dpos[i]);
            setbits(b, q + 41, 10, r->daf0);
        }
        setbitu(b, p + 103, 2, (uint32_t)h->iodp);
    } else {
        const lrec_t *r = h->rec;
        int q = p + 1;
        setbitu(b, q, 6, (uint32_t)r->n);
        setbitu(b, q + 6, 8, (uint32_t)r->iode);
        for (int i = 0; i < 3; i++) {
            setbits(b, q + 14 + 11 * i, 11, r->dpos[i]);
            setbits(b, q + 58 + 8 * i, 8, r->dvel[i]);
        }
        setbits(b, q + 47, 11, r->daf0);
        setbits(b, q + 82, 8, r->daf1);
        setbitu(b, q + 90, 13, (uint32_t)r->tod);
        setbitu(b, p + 104, 2, (uint32_t)h->iodp);
    }
}

/* type 25; `ref` (when given) is the message the reference state is fed */
static void mt25(int week, int tow, int prn, const lhalf_t *h1, const lhalf_t *h2,
                 const lhalf_t *ref1, const lhalf_t *ref2)
{
    msg_t *m = new_msg(week, tow, prn, 25, "constructed");
    put_half(m->body, 14, h1);
    put_half(m->body, 120, h2);
    if (ref1) {
        setbitu(m->ref, 0, 8, PREAMBLE);
        setbitu(m->ref, 8, 6, 25);
        put_half(m->ref, 14, ref1);
        put_half(m->ref, 120, ref2);
        m->has_ref = 1;
    }
    finish(m);
}

/* type 24: six fast corrections of block `blk` and one long-term half */
static void mt24(int week, int tow, int prn, int blk, int iodf, int iodp,
                 const int *prc, const int *udrei, const lhalf_t *h)
{
    msg_t *m = new_msg(week, tow, prn, 24, "constructed");
    for (int i = 0; i < 6; i++) {
        setbits(m->body, 14 + 12 * i, 12, prc[i]);
        setbitu(m->body, 86 + 4 * i, 4, (uint32_t)udrei[i]);
    }
    setbitu(m->body, 110, 2, (uint32_t)iodp);
    setbitu(m->body, 112, 2, (uint32_t)blk);
    setbitu(m->body, 114, 2, (uint32_t)iodf);
    put_half(m->body, 120, h);
    finish(m);
}

/* The reference state's record of each band entry: the point the band's mask
 * placed at the entry's index when a type 26 message wrote it, and, while a
 * later mask gives that index to another point, the entry itself, set aside. */
typedef struct {
    int written, aside;
    int lat, lon;
    gtime_t t0;
    float delay;
    int16_t give;
} entry_rec_t;

static entry_rec_t ref_entries[MAXBAND + 1][MAXNIGP];

/* record the point of each entry a type 26 message of `band`, block `block`
 * wrote: decode_sbstype26 writes igp[block * 15 + i] below nigp */
static void note_written(int band, int block, const sbsion_t *ion)
{
    for (int i = 0; i < 15; i++) {
        int j = block * 15 + i;
        entry_rec_t *r;
        if (j >= ion->nigp) continue;
        r = ref_entries[band] + j;
        r->written = 1;
        r->aside = 0;
        r->lat = ion->igp[j].lat;
        r->lon = ion->igp[j].lon;
    }
}

/* after a type 18 mask of `band`: set aside each entry whose index the mask
 * gives to a point other than the one it was written for, and put back each
 * entry set aside whose point the mask places at its index again; entries past
 * the mask's points stay as decode_sbstype18 leaves them */
static void set_aside_moved(int band, sbsion_t *ion)
{
    for (int j = 0; j < ion->nigp; j++) {
        entry_rec_t *r = ref_entries[band] + j;
        sbsigp_t *p = ion->igp + j;
        if (!r->written) continue;
        if (p->lat == r->lat && p->lon == r->lon) {
            if (r->aside) {
                p->t0 = r->t0;
                p->delay = r->delay;
                p->give = r->give;
                r->aside = 0;
            }
        } else if (!r->aside) {
            r->t0 = p->t0;
            r->delay = p->delay;
            r->give = p->give;
            r->aside = 1;
            memset(&p->t0, 0, sizeof p->t0);
            p->delay = 0.0f;
            p->give = 0;
        }
    }
}

/* The reference state's record of each satellite's own fast and long-term
 * corrections: what the slots of the masks that listed it last held for it. */
typedef struct {
    int held;
    sbsfcorr_t fcorr;
    sbslcorr_t lcorr;
} own_rec_t;

static own_rec_t ref_own[MAXSAT + 1];

/* after a type 1 mask: give each of the mask's slots the corrections its
 * satellite held under the earlier masks, and none to a satellite no earlier
 * mask listed */
static void keep_own_corrections(sbssat_t *s)
{
    for (int i = 0; i < s->nsat; i++) {
        sbssatp_t *p = s->sat + i;
        if (p->sat && ref_own[p->sat].held) {
            p->fcorr = ref_own[p->sat].fcorr;
            p->lcorr = ref_own[p->sat].lcorr;
        } else {
            memset(&p->fcorr, 0, sizeof p->fcorr);
            memset(&p->lcorr, 0, sizeof p->lcorr);
        }
    }
}

/* after every message: record the corrections of each satellite the mask lists */
static void note_own_corrections(const sbssat_t *s)
{
    for (int i = 0; i < s->nsat; i++) {
        const sbssatp_t *p = s->sat + i;
        if (!p->sat) continue;
        ref_own[p->sat].held = 1;
        ref_own[p->sat].fcorr = p->fcorr;
        ref_own[p->sat].lcorr = p->lcorr;
    }
}

/* frame a body as sbsdecodemsg reads it: 28 bytes in seven words, then the
 * last two body bits above the CRC-24Q */
static int frame_and_update(const msg_t *m, const uint8_t *body, nav_t *nav, int *crc_ok)
{
    uint8_t f[29];
    uint32_t words[10] = {0};
    sbsmsg_t sm;
    for (int i = 28; i > 0; i--) f[i] = (uint8_t)((body[i] >> 6) + (body[i - 1] << 2));
    f[0] = body[0] >> 6;
    for (int i = 0; i < 7; i++) {
        words[i] = ((uint32_t)body[4 * i] << 24) | ((uint32_t)body[4 * i + 1] << 16) |
                   ((uint32_t)body[4 * i + 2] << 8) | body[4 * i + 3];
    }
    words[7] = ((uint32_t)(body[28] >> 6) << 24) | rtk_crc24q(f, 29);
    *crc_ok = sbsdecodemsg(gpst2time(m->week, m->tow), m->prn, words, &sm);
    if (memcmp(sm.msg, body, 29)) {
        fprintf(stderr, "sbsdecodemsg body differs\n");
        exit(1);
    }
    return sbsupdatecorr(&sm, nav);
}

static void reset_nav(nav_t *nav)
{
    free(nav->seph);
    memset(nav, 0, sizeof *nav);
    nav->ns = 2 * NSATSBS;
    nav->seph = calloc(2 * NSATSBS, sizeof(seph_t));
}

/* the bands a scenario leaves empty, which augment_empty() fills */
static void check_empty_bands(const nav_t *nav, int *empty)
{
    for (int b = 0; b <= MAXBAND; b++) empty[b] = nav->sbsion[b].nigp == 0;
}

/* enter grid points again at their longitude shifted by 360 degrees, in
 * bands no message filled */
static void augment_empty(nav_t *nav)
{
    int empty[MAXBAND + 1], band = 0, n = 0;
    sbsigp_t extra[4096];
    check_empty_bands(nav, empty);
    for (int b = 0; b <= MAXBAND; b++) {
        for (int i = 0; i < nav->sbsion[b].nigp; i++) {
            const sbsigp_t *p = nav->sbsion[b].igp + i;
            if (p->t0.time == 0) continue;
            if (p->lon >= 0) {
                extra[n] = *p;
                extra[n++].lon = (int16_t)(p->lon - 360);
            }
            if (p->lat == -85 && p->lon < -130) {
                extra[n] = *p;
                extra[n++].lon = (int16_t)(p->lon + 360);
            }
        }
    }
    for (int k = 0; k < n; k++) {
        while (band <= MAXBAND && (!empty[band] || nav->sbsion[band].nigp >= MAXNIGP)) band++;
        if (band > MAXBAND) {
            fprintf(stderr, "no empty band has room for the shifted grid points\n");
            exit(1);
        }
        nav->sbsion[band].igp[nav->sbsion[band].nigp++] = extra[k];
    }
}

static void print_hex(const uint8_t *b, int n)
{
    putchar('"');
    for (int i = 0; i < n; i++) printf("%02X", b[i]);
    putchar('"');
}

static void print_sat(int sat)
{
    int prn, sys = satsys(sat, &prn);
    printf("{\"system\":\"%s\",\"prn\":%d}",
           sys == SYS_GPS ? "GPS" : sys == SYS_GLO ? "GLONASS" : sys == SYS_SBS ? "SBAS" :
           sys == SYS_QZS ? "QZSS" : "none", sys ? prn : 0);
}

static void print_time(gtime_t t)
{
    int week;
    double tow = time2gpst(t, &week);
    printf("{\"week\":%d,\"tow\":", week);
    print_bits(tow);
    putchar('}');
}

static int same_bits(double a, double b)
{
    return memcmp(&a, &b, sizeof a) == 0;
}

static void print_corrections(const sbssat_t *s)
{
    printf("{\"iodp\":%d,\"tlat\":%d,\"satellites\":[", s->iodp, s->tlat);
    for (int i = 0; i < s->nsat; i++) {
        const sbssatp_t *p = s->sat + i;
        if (i) putchar(',');
        printf("{\"sat\":");
        print_sat(p->sat);
        if (p->fcorr.t0.time) {
            printf(",\"fast\":{\"t0\":");
            print_time(p->fcorr.t0);
            printf(",\"prc\":");
            print_bits(p->fcorr.prc);
            printf(",\"udre\":%d,\"iodf\":%d,\"ai\":%d}", p->fcorr.udre, p->fcorr.iodf,
                   p->fcorr.ai);
        }
        if (p->lcorr.t0.time) {
            printf(",\"long_term\":{\"t0\":");
            print_time(p->lcorr.t0);
            printf(",\"iode\":%d,\"dpos\":", p->lcorr.iode);
            print_bits_vector(p->lcorr.dpos, 3);
            printf(",\"dvel\":");
            print_bits_vector(p->lcorr.dvel, 3);
            printf(",\"daf0\":");
            print_bits(p->lcorr.daf0);
            printf(",\"daf1\":");
            print_bits(p->lcorr.daf1);
            putchar('}');
        }
        putchar('}');
    }
    printf("]}");
}

typedef struct {
    double lat_deg, lon_deg, h;
} rx_t;

typedef struct {
    int week;
    double tow;
} qt_t;

static void iono_result(const nav_t *nav, gtime_t t, const double *pos, const double *azel,
                        int *stat, double *delay, double *var)
{
    *stat = sbsioncorr(t, nav, pos, azel, delay, var);
}

static void emit_iono(const rx_t *rx, int nrx, const qt_t *qt, int nqt,
                      const double *az_deg, int naz, const double *el_deg, int nel)
{
    int first = 1, k = 0;
    printf(",\n\"receivers\":[");
    for (int r = 0; r < nrx; r++) {
        double pos[3] = {rx[r].lat_deg * D2R, rx[r].lon_deg * D2R, rx[r].h};
        printf("%s{\"lat\":", r ? "," : "");
        print_bits(pos[0]);
        printf(",\"lon\":");
        print_bits(pos[1]);
        printf(",\"h\":");
        print_bits(pos[2]);
        putchar('}');
    }
    printf("],\n\"iono_times\":[");
    for (int i = 0; i < nqt; i++) {
        printf("%s{\"week\":%d,\"tow\":", i ? "," : "", qt[i].week);
        print_bits(qt[i].tow);
        putchar('}');
    }
    printf("],\n\"iono\":[");
    for (int r = 0; r < nrx; r++) {
        double pos[3] = {rx[r].lat_deg * D2R, rx[r].lon_deg * D2R, rx[r].h};
        for (int a = 0; a < naz; a++) {
            for (int e = 0; e < nel; e++, k++) {
                double azel[2] = {az_deg[a] * D2R, el_deg[e] * D2R};
                const qt_t *q = qt + k % nqt;
                gtime_t t = gpst2time(q->week, q->tow);
                int stat, rstat;
                double delay, var, rdelay, rvar;
                iono_result(&nav_bc, t, pos, azel, &stat, &delay, &var);
                iono_result(&nav_ref, t, pos, azel, &rstat, &rdelay, &rvar);
                printf("%s\n{\"rx\":%d,\"t\":%d,\"az\":", first ? "" : ",", r, k % nqt);
                first = 0;
                print_bits(azel[0]);
                printf(",\"el\":");
                print_bits(azel[1]);
                printf(",\"stat\":%d,\"delay\":", stat);
                print_bits(delay);
                printf(",\"var\":");
                print_bits(var);
                if (rstat != stat || !same_bits(rdelay, delay) || !same_bits(rvar, var)) {
                    printf(",\"reference\":{\"stat\":%d,\"delay\":", rstat);
                    print_bits(rdelay);
                    printf(",\"var\":");
                    print_bits(rvar);
                    putchar('}');
                }
                putchar('}');
            }
        }
    }
    printf("]");
}

typedef struct {
    int stat, lstat, fstat;
    double rs[3], dts, var, drs[3], ddts, prc, fvar;
} satres_t;

static void sat_result(const nav_t *nav, gtime_t t, int sat, const double *rs0, double dts0,
                       satres_t *r)
{
    memset(r, 0, sizeof *r);
    memcpy(r->rs, rs0, sizeof r->rs);
    r->dts = dts0;
    r->stat = sbssatcorr(t, sat, nav, r->rs, &r->dts, &r->var);
    r->lstat = sbslongcorr(t, sat, &nav->sbssat, r->drs, &r->ddts);
    r->fstat = sbsfastcorr(t, sat, &nav->sbssat, &r->prc, &r->fvar);
}

static void print_satres(const satres_t *r)
{
    printf("\"stat\":%d,\"rs\":", r->stat);
    print_bits_vector(r->rs, 3);
    printf(",\"dts\":");
    print_bits(r->dts);
    printf(",\"var\":");
    print_bits(r->var);
    printf(",\"long_term\":{\"stat\":%d,\"drs\":", r->lstat);
    print_bits_vector(r->drs, 3);
    printf(",\"ddts\":");
    print_bits(r->ddts);
    printf("},\"fast\":{\"stat\":%d,\"prc\":", r->fstat);
    print_bits(r->prc);
    printf(",\"var\":");
    print_bits(r->fvar);
    printf("}");
}

static int same_satres(const satres_t *a, const satres_t *b)
{
    return memcmp(a, b, sizeof *a) == 0;
}

/* the satellite cases of the current states; `stage` is written when not
 * negative */
static void emit_sat_cases(const int *sats, int nsat, const qt_t *qt, int nqt, int stage,
                           int *first_case)
{
    int first = *first_case;
    for (int s = 0; s < nsat; s++) {
        for (int i = 0; i < nqt; i++) {
            {
                int prn;
                double rs0[3], dts0;
                satres_t bc, ref;
                gtime_t t = gpst2time(qt[i].week, qt[i].tow);
                satsys(sats[s], &prn);
                rs0[0] = 15600123.456789 + 1000.0 * prn;
                rs0[1] = -21100987.654321;
                rs0[2] = 8900456.789123 - 7.0 * prn;
                dts0 = 1.2345678901234e-4 * (prn % 2 ? 1.0 : -1.0);
                sat_result(&nav_bc, t, sats[s], rs0, dts0, &bc);
                sat_result(&nav_ref, t, sats[s], rs0, dts0, &ref);
                printf("%s\n{\"sat\":", first ? "" : ",");
                first = 0;
                print_sat(sats[s]);
                if (stage >= 0) printf(",\"stage\":%d", stage);
                printf(",\"t\":%d,\"rs0\":", i);
                print_bits_vector(rs0, 3);
                printf(",\"dts0\":");
                print_bits(dts0);
                putchar(',');
                print_satres(&bc);
                if (!same_satres(&bc, &ref)) {
                    printf(",\"reference\":{");
                    print_satres(&ref);
                    putchar('}');
                }
                putchar('}');
            }
        }
    }
    *first_case = first;
}

static void emit_sat_times(const qt_t *qt, int nqt)
{
    printf("],\n\"sat_times\":[");
    for (int i = 0; i < nqt; i++) {
        printf("%s{\"week\":%d,\"tow\":", i ? "," : "", qt[i].week);
        print_bits(qt[i].tow);
        putchar('}');
    }
    printf("]");
}

static void emit_sats(const int *sats, int nsat, const qt_t *qt, int nqt)
{
    int first = 1;
    printf(",\n\"satellite_cases\":[");
    emit_sat_cases(sats, nsat, qt, nqt, -1, &first);
    emit_sat_times(qt, nqt);
}

static void reset_states(void)
{
    reset_nav(&nav_bc);
    reset_nav(&nav_ref);
    memset(ref_entries, 0, sizeof ref_entries);
    memset(ref_own, 0, sizeof ref_own);
}

/* apply message `i` to both states */
static void apply_message(int i, int *stat, int *rstat)
{
    const msg_t *m = msgs + i;
    int crc_bc, crc_ref;
    *stat = frame_and_update(m, m->body, &nav_bc, &crc_bc);
    *rstat = frame_and_update(m, m->ref, &nav_ref, &crc_ref);
    if (*rstat == 18) {
        int band = (int)getbitu(m->ref, 18, 4);
        set_aside_moved(band, nav_ref.sbsion + band);
    } else if (*rstat == 26) {
        int band = (int)getbitu(m->ref, 14, 4);
        note_written(band, (int)getbitu(m->ref, 18, 4), nav_ref.sbsion + band);
    } else if (*rstat == 1) {
        keep_own_corrections(&nav_ref.sbssat);
    }
    note_own_corrections(&nav_ref.sbssat);
    if (!crc_bc || !crc_ref) {
        fprintf(stderr, "sbsdecodemsg refused message %d\n", i);
        exit(1);
    }
}

/* the states after the scenario's first `count` messages */
static void replay(int count)
{
    int stat, rstat;
    reset_states();
    for (int i = 0; i < count; i++) apply_message(i, &stat, &rstat);
}

static void run_messages(void)
{
    reset_states();
    printf(",\n\"messages\":[");
    for (int i = 0; i < nmsg; i++) {
        const msg_t *m = msgs + i;
        int stat, rstat;
        apply_message(i, &stat, &rstat);
        printf("%s\n{\"week\":%d,\"tow\":%d,\"prn\":%d,\"source\":\"%s\",\"type\":%d,\"body\":",
               i ? "," : "", m->week, m->tow, m->prn, m->source,
               (int)getbitu(m->body, 8, 6));
        print_hex(m->body, 29);
        if (m->record) {
            uint8_t framed[32], f[29];
            hex_to_bytes(m->record, framed, 32);
            for (int k = 28; k > 0; k--) f[k] = (uint8_t)((m->body[k] >> 6) + (m->body[k - 1] << 2));
            f[0] = m->body[0] >> 6;
            printf(",\"record\":\"%s\",\"record_crc_matches\":%s", m->record,
                   getbitu(framed, 226, 24) == rtk_crc24q(f, 29) ? "true" : "false");
        }
        printf(",\"stat\":%d", stat);
        if (m->has_ref) {
            printf(",\"reference_body\":");
            print_hex(m->ref, 29);
            printf(",\"reference_stat\":%d", rstat);
        }
        putchar('}');
    }
    printf("]");
    augment_empty(&nav_ref);
    printf(",\n\"corrections\":");
    print_corrections(&nav_bc.sbssat);
    printf(",\n\"reference_corrections\":");
    print_corrections(&nav_ref.sbssat);
}

/* each stage's message count and the corrections both states hold after it,
 * then the satellite cases of every stage */
static void emit_stages(const int *applied, int nstage, const int *sats, int nsat,
                        const qt_t *qt, int nqt)
{
    int first = 1;
    printf(",\n\"stages\":[");
    for (int k = 0; k < nstage; k++) {
        replay(applied[k]);
        printf("%s\n{\"applied\":%d,\"corrections\":", k ? "," : "", applied[k]);
        print_corrections(&nav_bc.sbssat);
        printf(",\"reference_corrections\":");
        print_corrections(&nav_ref.sbssat);
        putchar('}');
    }
    printf("],\n\"satellite_cases\":[");
    for (int k = 0; k < nstage; k++) {
        replay(applied[k]);
        emit_sat_cases(sats, nsat, qt, nqt, k, &first);
    }
    emit_sat_times(qt, nqt);
}

/* ------------------------------------------------------------------------ */
/* captured bodies (tests/sbas_real_vectors.rs) */
#define GW10_MT2  "5308DFFC010005FFC00DFFC009FFDFFC001FFDFFDFFFBABBBBBB9BBB80"
#define GW10_MT9  "9A25C80C8D3F574632853C69A015EEBFF2D7DF580018FE3FCFF79C38C0"
#define GW10_MT18 "5348DF0000000000FC0000FFC0007FF0003FFC001FFC0007FF8003FF80"
#define GW10_MT25 "5366819010029EE7ED83018202819BBE1A08BF8008FFA00000004066C0"
#define GW10_MT26 "9A680053E21F17F897C000000000000000000000000000000000006000"

/* the records of tests/fixtures/sbas_ems/glab_ems_format_example.ems, as
 * RTKLIB readmsgs dates them: GPS week and rounded time of week */
#define EMS_1 "C611C003FC0003FF40000000000000000000000000039797BB80000017CA1640"
#define EMS_2 "A91EEE7E7EE7777EEEE777E777777EEEE77EEE700000000000000000234C75C0"
#define EMS_3 "C60AC000000003FCC003FFC000013FF8000000000003BB97BB9BBBBB805CAC40"

static const double AZ[] = {0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0,
                            270.0, 300.0, 330.0};
static const double EL[] = {5.0, 20.0, 45.0, 90.0};
#define NAZ ((int)(sizeof AZ / sizeof AZ[0]))
#define NEL ((int)(sizeof EL / sizeof EL[0]))

static void gps_mask(int *numbers, int *n)
{
    for (int i = 1; i <= 32; i++) numbers[(*n)++] = i;
}

/* the IGP numbers (1-based) of band `band` at latitudes in [lo, hi] and
 * longitudes in [lon_lo, lon_hi], skipping every number for which
 * skip(number) holds */
static int band_numbers_in(int band, int lo, int hi, int lon_lo, int lon_hi,
                           int (*skip)(int, int), int *out)
{
    const sbsigpband_t *p = band <= 8 ? igpband1[band] : igpband2[band - 9];
    int m = band <= 8 ? 8 : 5, n = 0;
    for (int i = 1; i <= 201; i++) {
        for (int j = 0; j < m; j++) {
            int lat, lon;
            if (i < p[j].bits || p[j].bite < i) continue;
            lat = band <= 8 ? p[j].y[i - p[j].bits] : p[j].x;
            lon = band <= 8 ? p[j].x : p[j].y[i - p[j].bits];
            if (lat >= lo && lat <= hi && lon >= lon_lo && lon <= lon_hi &&
                !(skip && skip(band, i))) {
                out[n++] = i;
            }
            break;
        }
    }
    return n;
}

static int band_numbers(int band, int lo, int hi, int (*skip)(int, int), int *out)
{
    return band_numbers_in(band, lo, hi, -180, 180, skip, out);
}

static int no_holes(int band, int i)
{
    (void)band;
    (void)i;
    return 0;
}

static int grid_holes(int band, int i)
{
    return (i * 7 + band * 3) % 29 == 4;
}

/* send one block of 15 of the delays of an IGP mask */
static void send_delay_block(int week, int tow, int prn, int band, int block, int iodi,
                             int count, int (*delay_of)(int, int), int (*givei_of)(int, int))
{
    int delay[15], givei[15];
    for (int i = 0; i < 15; i++) {
        int k = block * 15 + i;
        delay[i] = k < count ? delay_of(band, k) : 0;
        givei[i] = k < count ? givei_of(band, k) : 0;
    }
    mt26(week, tow, prn, band, block, iodi, delay, givei);
}

/* send the delays of an IGP mask in blocks of 15 */
static int send_delays(int week, int tow, int prn, int band, int iodi, int count,
                       int (*delay_of)(int, int), int (*givei_of)(int, int))
{
    for (int block = 0; block * 15 < count; block++) {
        send_delay_block(week, tow++, prn, band, block, iodi, count, delay_of, givei_of);
    }
    return tow;
}

static int grid_delay(int band, int k)
{
    if ((k * 5 + band) % 31 == 11) return 511;
    return (band * 37 + k * 29 + 13) % 470 + 8;
}

static int grid_givei(int band, int k)
{
    if ((k * 3 + band * 7) % 23 == 6) return 15;
    return (band * 5 + k * 11) % 15;
}

static int gw10_delay(int band, int k)
{
    return (band * 19 + k * 23 + 40) % 300 + 20;
}

static int gw10_givei(int band, int k)
{
    if (k % 13 == 9) return 15;
    if (k % 17 == 3) return 0;
    return (band + 3 * k) % 15;
}

static int overlap_holes(int band, int i)
{
    return (i * 5 + band) % 11 == 3;
}

static int overlap_delay(int band, int k)
{
    if ((k * 7 + band) % 37 == 5) return 511;
    return (band * 53 + k * 31 + 17) % 400 + 10;
}

static int overlap_givei(int band, int k)
{
    if ((k * 5 + band * 3) % 19 == 7) return 15;
    return (band * 3 + k * 7) % 15;
}

static int change_holes(int band, int i)
{
    return (i * 3 + band * 5) % 13 == 2;
}

static int change_delay(int band, int k)
{
    if ((k * 7 + band) % 43 == 10) return 511;
    return (band * 41 + k * 17 + 23) % 380 + 12;
}

static int change_givei(int band, int k)
{
    if ((k * 7 + band) % 29 == 3) return 15;
    return (band * 7 + k * 5) % 15;
}

static int change_delay_new(int band, int k)
{
    if ((k * 11 + band) % 41 == 9) return 511;
    return (band * 29 + k * 13 + 101) % 420 + 9;
}

static int change_givei_new(int band, int k)
{
    if ((k * 5 + band * 3) % 31 == 4) return 15;
    return (band * 11 + k * 3 + 4) % 15;
}

static int change_delay_late(int band, int k)
{
    return (band * 3 + k * 19 + 7) % 300 + 30;
}

static int restore_delay(int band, int k)
{
    if ((k * 13 + band) % 47 == 8) return 511;
    return (band * 23 + k * 11 + 31) % 360 + 15;
}

static int restore_givei(int band, int k)
{
    if ((k * 3 + band * 5) % 37 == 9) return 15;
    return (band * 13 + k * 7 + 2) % 15;
}

static int restore_delay_late(int band, int k)
{
    return (band * 7 + k * 17 + 3) % 280 + 40;
}

static int revert_holes(int band, int i)
{
    return (i * 7 + band * 11) % 17 == 5;
}

static int revert_delay(int band, int k)
{
    if ((k * 11 + band) % 53 == 20) return 511;
    return (band * 31 + k * 19 + 11) % 340 + 18;
}

static int revert_givei(int band, int k)
{
    if ((k * 7 + band * 3) % 41 == 12) return 15;
    return (band * 5 + k * 13 + 6) % 15;
}

static int revert_delay_new(int band, int k)
{
    return (band * 17 + k * 7 + 59) % 310 + 25;
}

static int revert_givei_new(int band, int k)
{
    return (band * 3 + k * 11 + 1) % 15;
}

static void begin(const char *name, int prn, int *first)
{
    printf("%s\n{\"name\":\"%s\",\"geo_prn\":%d", *first ? "" : ",", name, prn);
    *first = 0;
    nmsg = 0;
}

static void emit_geo(int prn)
{
    const seph_t *s = nav_bc.seph + (prn - MINPRNSBS);
    if (!s->sat) return;
    printf(",\n\"geo_nav\":{\"t0\":");
    print_time(s->t0);
    printf(",\"tof\":");
    print_time(s->tof);
    printf(",\"sva\":%d,\"pos\":", s->sva);
    print_bits_vector(s->pos, 3);
    printf(",\"vel\":");
    print_bits_vector(s->vel, 3);
    printf(",\"acc\":");
    print_bits_vector(s->acc, 3);
    printf(",\"af0\":");
    print_bits(s->af0);
    printf(",\"af1\":");
    print_bits(s->af1);
    putchar('}');
}

/* ------------------------------------------------------------------------ */
static void scenario_gw10(int *first)
{
    const int week = 1619, prn = 129;
    int numbers[256], n = 0, tow = 433690, igp[256];
    int prc[13], udrei[13];
    begin("gw10_capture", prn, first);
    gps_mask(numbers, &n);
    mt1(week, tow++, prn, numbers, n, 3);
    band_numbers(0, -75, 65, no_holes, igp);
    mt18(week, tow++, prn, 2, 0, 3, igp, 15);
    captured(week, tow++, prn, GW10_MT18, "captured");
    /* the captured band 7 mask has 73 grid points */
    tow = send_delays(week, tow, prn, 7, 3, 73, gw10_delay, gw10_givei);
    captured(week, 433700, prn, GW10_MT2, "captured");
    for (int i = 0; i < 13; i++) {
        prc[i] = (i * 173) % 900 - 450;
        udrei[i] = (i * 5) % 12;
    }
    mtfast(week, 433701, prn, 3, 0, 3, prc, udrei);
    for (int i = 0; i < 13; i++) {
        prc[i] = 300 - (i * 211) % 700;
        udrei[i] = (i * 7 + 2) % 13;
    }
    mtfast(week, 433701, prn, 4, 0, 3, prc, udrei);
    captured(week, 433702, prn, GW10_MT25, "captured");
    {
        lhalf_t h1 = {0, 3, {{3, 77, {-14, 30, 101}, {0}, -300, 0, 0},
                             {10, 12, {255, -256, 7}, {0}, 511, 0, 0}}};
        lhalf_t h2 = {1, 3, {{20, 201, {-1000, 999, -3}, {-128, 127, 5}, -1024, -77, 5395}}};
        mt25(week, 433703, prn, &h1, &h2, NULL, NULL);
    }
    captured(week, 433704, prn, GW10_MT9, "captured");
    captured(week, 433705, prn, GW10_MT26, "captured");
    run_messages();
    emit_geo(prn);
    {
        static const rx_t rx[] = {
            {35.0, 120.0, 30.0}, {30.0, 128.0, 0.0}, {40.0, 133.0, 100.0},
            {25.0, 105.0, -50.0}, {37.5, 112.5, 0.0}};
        static const qt_t qt[] = {{1619, 433705.5}, {1619, 433760.25}, {1619, 435000.0}};
        emit_iono(rx, 5, qt, 3, AZ, NAZ, EL, NEL);
    }
    {
        int sats[] = {satno(SYS_GPS, 3), satno(SYS_GPS, 10), satno(SYS_GPS, 16),
                      satno(SYS_GPS, 20), satno(SYS_GPS, 31), satno(SYS_GPS, 1)};
        static const qt_t qt[] = {{1619, 433705.5}, {1619, 433730.0}, {1619, 433731.0},
                                  {1619, 433701.25}};
        emit_sats(sats, 6, qt, 4);
    }
    printf("}");
}

static void scenario_ems(int *first)
{
    int numbers[256], n = 0;
    begin("ems_example", 120, first);
    gps_mask(numbers, &n);
    mt1(1994, 604780, 120, numbers, n, 3);
    {
        lhalf_t h1 = {0, 3, {{1, 40, {5, -6, 7}, {0}, 100, 0, 0},
                             {2, 41, {-50, 60, -70}, {0}, -100, 0, 0}}};
        lhalf_t h2 = {0, 3, {{27, 42, {8, 9, -10}, {0}, 3, 0, 0},
                             {28, 43, {0, 0, 1}, {0}, -1, 0, 0}}};
        lhalf_t h3 = {1, 3, {{30, 44, {300, -400, 500}, {12, -13, 14}, 600, -20, 5399}}};
        lhalf_t h4 = {0, 3, {{31, 45, {1, 2, 3}, {0}, 4, 0, 0},
                             {32, 46, {-1, -2, -3}, {0}, -4, 0, 0}}};
        mt25(1994, 604790, 120, &h1, &h2, NULL, NULL);
        mt25(1994, 604791, 120, &h3, &h4, NULL, NULL);
    }
    captured(1994, 604798, 120, EMS_1, "ems");
    captured(1994, 604799, 120, EMS_2, "ems");
    captured(1995, 0, 120, EMS_3, "ems");
    run_messages();
    {
        int sats[] = {satno(SYS_GPS, 1), satno(SYS_GPS, 2), satno(SYS_GPS, 27),
                      satno(SYS_GPS, 28), satno(SYS_GPS, 30), satno(SYS_GPS, 31)};
        static const qt_t qt[] = {{1995, 0.5}, {1995, 10.0}, {1995, 28.0}, {1995, 28.5},
                                  {1995, 30.0}, {1995, 30.5}};
        emit_sats(sats, 6, qt, 6);
    }
    printf("}");
}

static void scenario_grid(int *first)
{
    const int week = 2300, prn = 133, iodp = 1, iodi = 2;
    int numbers[64], n = 0, tow, ai[51], prc[13], udrei[13], iodf4[4] = {1, 1, 0, 1};
    int u51[51];
    begin("constructed_grid", prn, first);
    gps_mask(numbers, &n);
    numbers[n++] = 38;  /* R01 */
    numbers[n++] = 39;  /* R02 */
    numbers[n++] = 120; /* S120 */
    numbers[n++] = 126; /* S126 */
    mt1(week, 300000, prn, numbers, n, iodp);
    for (int i = 0; i < 51; i++) ai[i] = (i * 7 + 3) % 16;
    ai[5] = 0;
    mt7(week, 300001, prn, 6, iodp, ai);
    for (int blk = 0; blk < 3; blk++) {
        for (int i = 0; i < 13; i++) {
            prc[i] = ((blk * 13 + i) * 311) % 4001 - 2000;
            udrei[i] = (blk * 13 + i) * 5 % 14;
        }
        if (blk == 0) {
            udrei[4] = 14;
            udrei[9] = 15;
        }
        mtfast(week, 300002 + blk, prn, 2 + blk, 1, iodp, prc, udrei);
    }
    for (int i = 0; i < 51; i++) u51[i] = (i * 3 + 1) % 13;
    mt6(week, 300005, prn, iodf4, u51);
    {
        /* records 1 to 32, two per half without the velocity code or one
         * with it, and the halves RTKLIB refuses */
        lhalf_t a1 = {0, iodp, {{1, 11, {100, -200, 255}, {0}, 500, 0, 0},
                                {2, 12, {-256, 0, 1}, {0}, -512, 0, 0}}};
        lhalf_t a2 = {1, iodp, {{3, 13, {1023, -1024, 0}, {127, -128, 1}, 1023, 127, 4688}}};
        lhalf_t b1 = {1, iodp, {{4, 14, {-5, 6, -7}, {8, -9, 10}, -11, 12, 4687}}};
        lhalf_t b2 = {0, iodp, {{5, 15, {9, 10, 11}, {0}, 12, 0, 0},
                                {6, 16, {-9, -10, -11}, {0}, -12, 0, 0}}};
        /* empty second slot: RTKLIB keeps record 7 and drops the second half */
        lhalf_t c1 = {0, iodp, {{7, 17, {40, 41, 42}, {0}, 43, 0, 0}, {0}}};
        lhalf_t c2 = {1, iodp, {{8, 18, {-40, -41, -42}, {-4, 4, -4}, -43, -44, 2000}}};
        lhalf_t c1r = {0, iodp, {{7, 17, {40, 41, 42}, {0}, 43, 0, 0},
                                 {7, 17, {40, 41, 42}, {0}, 43, 0, 0}}};
        /* empty first slot: RTKLIB drops records 9 and 10 */
        lhalf_t d1 = {0, iodp, {{0}, {9, 19, {1, 1, 1}, {0}, 1, 0, 0}}};
        lhalf_t d2 = {1, iodp, {{10, 20, {2, 2, 2}, {3, 3, 3}, 4, 5, 6}}};
        lhalf_t d1r = {0, iodp, {{9, 19, {1, 1, 1}, {0}, 1, 0, 0},
                                 {9, 19, {1, 1, 1}, {0}, 1, 0, 0}}};
        /* first half of another IODP: RTKLIB drops record 11 */
        lhalf_t e1 = {0, 2, {{12, 99, {9, 9, 9}, {0}, 9, 0, 0},
                             {13, 99, {9, 9, 9}, {0}, 9, 0, 0}}};
        lhalf_t e2 = {1, iodp, {{11, 21, {-300, 301, -302}, {50, -51, 52}, 303, -53, 1}}};
        mt25(week, 300006, prn, &a1, &a2, NULL, NULL);
        mt25(week, 300007, prn, &b1, &b2, NULL, NULL);
        mt25(week, 300008, prn, &c1, &c2, &c1r, &c2);
        mt25(week, 300009, prn, &d1, &d2, &d1r, &d2);
        mt25(week, 300010, prn, &e1, &e2, &e2, &e1);
        for (int k = 12; k <= 32; k += 3) {
            lhalf_t h1 = {0, iodp, {{k, (k * 7) % 256, {k, -k, 2 * k}, {0}, 3 * k - 40, 0, 0},
                                    {k + 1, (k * 11) % 256, {-2 * k, k, -k}, {0}, 40 - k, 0, 0}}};
            /* 300016 is second 40816 of its day: time of day 5251 is exactly half
             * a day after it, 5252 half a day and 16 s */
            int tod = k == 12 ? 5251 : k == 15 ? 5252 : (40816 + 37 * k) / 16;
            lhalf_t h2 = {1, iodp, {{k + 2 <= 32 ? k + 2 : 32, (k * 13) % 256,
                                     {k * 30 - 500, 400 - k * 20, k * 9},
                                     {k - 16, 16 - k, k % 7}, k * 25 - 400, k - 20, tod}}};
            mt25(week, 300016, prn, &h1, &h2, NULL, NULL);
        }
    }
    {
        int p6[6] = {-2047, 2047, 0, -1, 1, 1000}, u6[6] = {0, 3, 7, 11, 13, 2};
        lhalf_t h = {1, iodp, {{20, 120, {77, -78, 79}, {-80, 81, -82}, 83, -84, 4690}}};
        mt24(week, 300012, prn, 1, 2, iodp, p6, u6, &h);
    }
    /* block 0 again under a new IODF, twice */
    for (int rep = 0; rep < 2; rep++) {
        for (int i = 0; i < 13; i++) {
            prc[i] = (i * 97 + rep * 40) % 1500 - 750;
            udrei[i] = (i * 4 + rep) % 13;
        }
        mtfast(week, 300020 + 6 * rep, prn, 2, 2, iodp, prc, udrei);
    }
    /* every block again just before the long-term limit */
    for (int blk = 0; blk < 3; blk++) {
        for (int i = 0; i < 13; i++) {
            prc[i] = 1500 - ((blk * 13 + i) * 233) % 3000;
            udrei[i] = (blk * 13 + i) * 3 % 12;
        }
        mtfast(week, 301800, prn, 2 + blk, 3, iodp, prc, udrei);
    }
    /* IGP masks and delays: bands 0, 4, 5 and 8 between 55 S and 55 N with
     * holes, and the polar bands 9 and 10 complete */
    tow = 300030;
    {
        static const int bands[] = {0, 4, 5, 8, 9, 10};
        int igp[256], count[6];
        for (int b = 0; b < 6; b++) {
            int band = bands[b];
            if (band <= 8) {
                count[b] = band_numbers(band, -55, 55, grid_holes, igp);
            } else {
                count[b] = band_numbers(band, -90, 90, no_holes, igp);
            }
            mt18(week, tow++, prn, 6, band, iodi, igp, count[b]);
        }
        for (int b = 0; b < 6; b++) {
            tow = send_delays(week, tow, prn, bands[b], iodi, count[b], grid_delay, grid_givei);
        }
    }
    run_messages();
    {
        static const rx_t rx[] = {
            {0.0, 0.0, 0.0},       {12.3, -7.9, 150.0},   {45.0, 20.0, 1000.0},
            {52.0, 10.0, 0.0},     {-48.0, 30.0, 0.0},    {10.0, 5.0, 0.0},
            {58.0, 0.0, 0.0},      {68.0, -10.0, 0.0},    {78.0, 40.0, 0.0},
            {84.0, 100.0, 0.0},    {88.0, 0.0, 0.0},      {-70.0, 150.0, 0.0},
            {-80.0, -160.0, 0.0},  {-80.0, 160.0, 0.0},   {-77.0, -175.0, 20.0},
            {0.0, 179.0, 0.0},     {0.0, -179.0, 0.0},    {30.0, 178.0, 0.0},
            {-20.0, -178.0, 0.0},  {54.0, -177.0, -50.0}, {70.0, 175.0, 0.0},
            {-64.0, 2.5, 0.0}};
        static const qt_t qt[] = {{2300, 300200.5}, {2300, 300031.25}, {2300, 303600.0}};
        emit_iono(rx, (int)(sizeof rx / sizeof rx[0]), qt, 3, AZ, NAZ, EL, NEL);
    }
    {
        int sats[40], ns = 0;
        static const qt_t qt[] = {
            {2300, 300026.5}, {2300, 300036.25}, {2300, 300050.0}, {2300, 300050.5},
            {2300, 300300.0}, {2300, 301806.0},  {2300, 301806.5}, {2300, 301808.0},
            {2300, 301824.0}, {2300, 301824.5}};
        for (int i = 1; i <= 32; i++) sats[ns++] = satno(SYS_GPS, i);
        sats[ns++] = satno(SYS_GLO, 1);
        emit_sats(sats, ns, qt, (int)(sizeof qt / sizeof qt[0]));
    }
    printf("}");
}

/* Grid points two bands carry, and type 6 indices that restore satellites.
 *
 * Bands 0 and 1 hold their points at and beyond 55 degrees and bands 9 and 10
 * theirs between 180 W and 90 W, so the 65 and 75 degree rows and the 85
 * degree points at 180 W and 140 W are in two bands. Band 0 is sent first and
 * band 1 last, so a point is read from the lower band where RTKLIB `searchigp`
 * finds all four corners there, whatever band sent it last. Every grid point
 * lies between 180 W and 90 W, so no cell that RTKLIB looks up outside
 * [-180, 180) has three corners in either state.
 *
 * The fast corrections withdraw satellites with UDREI 14 and 15. The first
 * type 6 restores the block 0 ones and withdraws G01 and G02, and leaves block
 * 1 under another IODF; the second restores G01 and block 1's G15. */
static void scenario_overlap(int *first)
{
    const int week = 2310, prn = 131, iodp = 2, iodi = 1;
    int numbers[64], n = 0, tow, prc[13], udrei[13];
    int iodf_a[4] = {1, 3, 0, 0}, iodf_b[4] = {1, 1, 0, 0}, u_a[51], u_b[51];
    begin("band_overlap_and_integrity", prn, first);
    gps_mask(numbers, &n);
    mt1(week, 400000, prn, numbers, n, iodp);
    for (int blk = 0; blk < 2; blk++) {
        for (int i = 0; i < 13; i++) {
            prc[i] = ((blk * 13 + i) * 157) % 1801 - 900;
            udrei[i] = (blk * 13 + i) * 3 % 12;
        }
        if (blk == 0) {
            udrei[2] = 14;
            udrei[3] = 15;
            udrei[6] = 14;
            udrei[7] = 15;
        } else {
            udrei[1] = 14;
            udrei[2] = 15;
        }
        mtfast(week, 400002 + blk, prn, 2 + blk, 1, iodp, prc, udrei);
    }
    for (int i = 0; i < 51; i++) {
        u_a[i] = (i * 5 + 1) % 14;
        u_b[i] = (i * 3 + 2) % 14;
    }
    u_a[0] = 14;
    u_a[1] = 15;
    u_a[2] = 0;
    u_a[3] = 2;
    u_a[6] = 14;
    u_a[7] = 15;
    mt6(week, 400005, prn, iodf_a, u_a);
    u_b[0] = 3;
    u_b[1] = 15;
    u_b[2] = 0;
    u_b[3] = 2;
    u_b[6] = 14;
    u_b[7] = 15;
    u_b[14] = 5;
    u_b[15] = 14;
    mt6(week, 400008, prn, iodf_b, u_b);
    for (int k = 1; k <= 16; k += 4) {
        lhalf_t h1 = {0, iodp, {{k, (k * 9) % 256, {k, -2 * k, 3 * k}, {0}, 5 * k - 30, 0, 0},
                                {k + 1, (k * 5) % 256, {-k, k, -k}, {0}, 30 - k, 0, 0}}};
        lhalf_t h2 = {0, iodp, {{k + 2, (k * 3) % 256, {2 * k, k, -3 * k}, {0}, k, 0, 0},
                                {k + 3, (k * 7) % 256, {-3 * k, 2 * k, k}, {0}, -k, 0, 0}}};
        mt25(week, 400010 + k / 4, prn, &h1, &h2, NULL, NULL);
    }
    tow = 400040;
    {
        static const int bands[] = {0, 1, 9, 10};
        static const int order[] = {0, 2, 3, 1};
        int igp[4][256], count[4];
        for (int b = 0; b < 4; b++) {
            int band = bands[b];
            if (band <= 8) {
                count[b] = band_numbers_in(band, 55, 90, -180, 180, overlap_holes, igp[b]);
                count[b] += band_numbers_in(band, -90, -55, -180, 180, overlap_holes,
                                            igp[b] + count[b]);
            } else {
                count[b] = band_numbers_in(band, -90, 90, -180, -90, no_holes, igp[b]);
            }
            mt18(week, tow++, prn, 4, band, iodi, igp[b], count[b]);
        }
        for (int k = 0; k < 4; k++) {
            int b = order[k];
            tow = send_delays(week, tow, prn, bands[b], iodi, count[b], overlap_delay,
                              overlap_givei);
        }
    }
    run_messages();
    {
        static const rx_t rx[] = {
            {62.0, -150.0, 0.0},  {70.0, -140.0, 0.0},   {72.0, -165.0, 100.0},
            {78.0, -130.0, 0.0},  {66.0, -118.0, 0.0},   {80.0, -150.0, 0.0},
            {58.0, -172.0, 0.0},  {74.0, -105.0, 0.0},   {-62.0, -150.0, 0.0},
            {-70.0, -135.0, 0.0}, {-78.0, -125.0, 20.0}, {-66.0, -165.0, 0.0},
            {-80.0, -110.0, 0.0}, {-74.0, -175.0, 0.0},  {-58.0, -120.0, 0.0}};
        static const qt_t qt[] = {{2310, 400100.5}, {2310, 400080.25}, {2310, 402000.0}};
        emit_iono(rx, (int)(sizeof rx / sizeof rx[0]), qt, 3, AZ, NAZ, EL, NEL);
    }
    {
        int sats[20], ns = 0;
        static const qt_t qt[] = {{2310, 400010.5}, {2310, 400025.0}, {2310, 400031.75},
                                  {2310, 400032.25}, {2310, 400033.5}};
        for (int i = 1; i <= 17; i++) sats[ns++] = satno(SYS_GPS, i);
        sats[ns++] = satno(SYS_GPS, 20);
        emit_sats(sats, ns, qt, (int)(sizeof qt / sizeof qt[0]));
    }
    printf("}");
}

/* Bands under different IODIs, and a mask change on one band.
 *
 * Band 0 holds its points from 55 S to 85 N under IODI 1, band 1 its points
 * between 55 S and 55 N under IODI 2, and band 9 its points between 180 W and
 * 90 W under IODI 3, so the 65 and 75 degree rows of band 0 are also in band
 * 9. After every band's delays, band 0 takes a mask under IODI 2 without its
 * point at index 40 and with a point the first mask left out after index 120:
 * the points between move to the index before theirs, and the others keep
 * theirs. Delays under band 0's old IODI then change nothing, and band 0's new
 * delays arrive for every third block only, so the entries of the other blocks
 * are those the first mask's delays left, at the point that kept their index or,
 * as broadcast, at the point the new mask gives it. Bands 1 and 9 then send
 * a block again under their own IODIs. */
static void scenario_iodi(int *first)
{
    const int week = 2320, prn = 135;
    int a[256], b[256], full[256], c1[256], c9[256];
    int na, nb = 0, nfull, n1, n9, added = 0, hole = -1, tow = 500000;
    begin("band_iodi_and_mask_change", prn, first);
    na = band_numbers_in(0, -55, 90, -180, 180, change_holes, a);
    n1 = band_numbers_in(1, -55, 55, -180, 180, change_holes, c1);
    n9 = band_numbers_in(9, -90, 90, -180, -90, no_holes, c9);
    mt18(week, tow++, prn, 3, 0, 1, a, na);
    mt18(week, tow++, prn, 3, 1, 2, c1, n1);
    mt18(week, tow++, prn, 3, 9, 3, c9, n9);
    tow = send_delays(week, tow, prn, 9, 3, n9, change_delay, change_givei);
    tow = send_delays(week, tow, prn, 0, 1, na, change_delay, change_givei);
    tow = send_delays(week, tow, prn, 1, 2, n1, change_delay, change_givei);

    nfull = band_numbers_in(0, -55, 90, -180, 180, no_holes, full);
    for (int i = 0; i < nfull && hole < 0; i++) {
        if (full[i] > a[120] && change_holes(0, full[i])) hole = full[i];
    }
    if (na < 150 || hole < 0) {
        fprintf(stderr, "band 0 has no point for the new mask to add\n");
        exit(1);
    }
    for (int i = 0; i < na; i++) {
        if (!added && a[i] > hole) {
            b[nb++] = hole;
            added = 1;
        }
        if (i != 40) b[nb++] = a[i];
    }
    if (!added) b[nb++] = hole;
    mt18(week, tow++, prn, 3, 0, 2, b, nb);
    send_delay_block(week, tow++, prn, 0, 0, 1, na, change_delay_late, change_givei);
    send_delay_block(week, tow++, prn, 0, 4, 1, na, change_delay_late, change_givei);
    for (int block = 0; block * 15 < nb; block += 3) {
        send_delay_block(week, tow++, prn, 0, block, 2, nb, change_delay_new, change_givei_new);
    }
    send_delay_block(week, tow++, prn, 1, 1, 2, n1, change_delay_new, change_givei_new);
    send_delay_block(week, tow++, prn, 9, 0, 3, n9, change_delay_new, change_givei_new);
    run_messages();
    {
        static const rx_t rx[] = {
            {0.0, -165.0, 0.0},  {10.0, -160.0, 0.0},  {-20.0, -170.0, 0.0},
            {30.0, -150.0, 0.0}, {-40.0, -155.0, 0.0}, {5.0, -143.0, 0.0},
            {-10.0, -120.0, 0.0}, {20.0, -110.0, 0.0}, {45.0, -160.0, 0.0},
            {52.0, -172.0, 0.0}, {60.0, -165.0, 0.0},  {68.0, -155.0, 0.0},
            {74.0, -170.0, 0.0}, {-50.0, -175.0, 0.0}, {15.0, -135.0, 100.0}};
        static const qt_t qt[] = {{2320, 500100.5}, {2320, 500060.25}, {2320, 502000.0}};
        emit_iono(rx, (int)(sizeof rx / sizeof rx[0]), qt, 3, AZ, NAZ, EL, NEL);
    }
    printf("}");
}

/* A band's mask that shrinks and is restored before the band's delays are sent
 * again.
 *
 * Band 0 holds all its points under IODI 1 and band 9 its points between 180 W
 * and 90 W under IODI 1, so the 65 and 75 degree rows of band 0 are also in
 * band 9, and every point's delay is sent. Band 0 then takes a mask under IODI
 * 2 without its first point, which gives every other entry's index to another
 * point, and without its 145 W column, whose entries lie past the mask's
 * points. A block under band 0's first IODI follows, which RTKLIB refuses, and
 * band 9 sends a block again. Band 0's first mask then returns under IODI 3,
 * followed only by a block under IODI 2, also refused: every band 0 entry is at
 * the point it was sent for again. */
static void scenario_shrink(int *first)
{
    const int week = 2330, prn = 136;
    int full[256], west[256], smaller[256], c9[256];
    int nfull, nwest, nsmall = 0, n9, tow = 600000;
    begin("band_mask_shrunk_and_restored", prn, first);
    nfull = band_numbers_in(0, -90, 90, -180, 180, no_holes, full);
    nwest = band_numbers_in(0, -90, 90, -180, -150, no_holes, west);
    n9 = band_numbers_in(9, -90, 90, -180, -90, no_holes, c9);
    for (int i = 1; i < nwest; i++) smaller[nsmall++] = west[i];
    if (nfull - nsmall < 20) {
        fprintf(stderr, "band 0's smaller mask leaves out too few points\n");
        exit(1);
    }
    mt18(week, tow++, prn, 2, 0, 1, full, nfull);
    mt18(week, tow++, prn, 2, 9, 1, c9, n9);
    tow = send_delays(week, tow, prn, 9, 1, n9, restore_delay, restore_givei);
    tow = send_delays(week, tow, prn, 0, 1, nfull, restore_delay, restore_givei);
    mt18(week, tow++, prn, 2, 0, 2, smaller, nsmall);
    send_delay_block(week, tow++, prn, 0, 3, 1, nfull, restore_delay_late, restore_givei);
    send_delay_block(week, tow++, prn, 9, 2, 1, n9, restore_delay_late, restore_givei);
    mt18(week, tow++, prn, 2, 0, 3, full, nfull);
    send_delay_block(week, tow++, prn, 0, 5, 2, nfull, restore_delay_late, restore_givei);
    run_messages();
    {
        static const rx_t rx[] = {
            {0.0, -165.0, 0.0},   {10.0, -160.0, 0.0},  {-20.0, -170.0, 0.0},
            {30.0, -150.0, 0.0},  {-40.0, -155.0, 0.0}, {5.0, -143.0, 0.0},
            {52.0, -147.0, 0.0},  {60.0, -165.0, 0.0},  {68.0, -155.0, 0.0},
            {74.0, -170.0, 0.0},  {-50.0, -175.0, 0.0}, {-62.0, -160.0, 0.0},
            {45.0, -160.0, 0.0},  {-10.0, -178.0, 0.0}, {20.0, -172.0, 100.0}};
        static const qt_t qt[] = {{2330, 600100.5}, {2330, 600070.25}, {2330, 602000.0}};
        emit_iono(rx, (int)(sizeof rx / sizeof rx[0]), qt, 3, AZ, NAZ, EL, NEL);
    }
    printf("}");
}

/* A band's mask that changes and is reverted before the band's delays are sent
 * again.
 *
 * Band 1 holds its points with some left out under IODI 0 and band 9 its points
 * between 180 W and 90 W under IODI 3, which share the 65 and 75 degree rows
 * from 140 W to 110 W, and every point's delay is sent. Band 1 then takes a mask
 * under IODI 1 without its point at index 30 and with a point the first mask
 * left out after index 120, so the points between move to the index before
 * theirs and the others keep theirs. Blocks 0 and 2 follow under it: block 0's
 * points keep their index, and block 2's are the points the first mask places
 * one index later. The first mask then returns under IODI 2 and no band 1
 * delays follow, so block 2's entries are at indices the first mask gives to
 * other points, and every other entry is at the point it was sent for again.
 * Band 9 sends a block again. */
static void scenario_revert(int *first)
{
    const int week = 2331, prn = 137;
    int a[256], b[256], full[256], c9[256];
    int na, nb = 0, nfull, n9, added = 0, hole = -1, tow = 610000;
    begin("band_mask_changed_and_reverted", prn, first);
    na = band_numbers_in(1, -90, 90, -180, 180, revert_holes, a);
    n9 = band_numbers_in(9, -90, 90, -180, -90, no_holes, c9);
    mt18(week, tow++, prn, 2, 1, 0, a, na);
    mt18(week, tow++, prn, 2, 9, 3, c9, n9);
    tow = send_delays(week, tow, prn, 1, 0, na, revert_delay, revert_givei);
    tow = send_delays(week, tow, prn, 9, 3, n9, revert_delay, revert_givei);

    nfull = band_numbers_in(1, -90, 90, -180, 180, no_holes, full);
    for (int i = 0; i < nfull && hole < 0; i++) {
        if (full[i] > a[120] && revert_holes(1, full[i])) hole = full[i];
    }
    if (na < 150 || hole < 0) {
        fprintf(stderr, "band 1 has no point for the changed mask to add\n");
        exit(1);
    }
    for (int i = 0; i < na; i++) {
        if (!added && a[i] > hole) {
            b[nb++] = hole;
            added = 1;
        }
        if (i != 30) b[nb++] = a[i];
    }
    if (!added) b[nb++] = hole;
    mt18(week, tow++, prn, 2, 1, 1, b, nb);
    send_delay_block(week, tow++, prn, 1, 0, 1, nb, revert_delay_new, revert_givei_new);
    send_delay_block(week, tow++, prn, 1, 2, 1, nb, revert_delay_new, revert_givei_new);
    mt18(week, tow++, prn, 2, 1, 2, a, na);
    send_delay_block(week, tow++, prn, 9, 1, 3, n9, revert_delay_new, revert_givei_new);
    run_messages();
    {
        static const rx_t rx[] = {
            {0.0, -125.0, 0.0},   {10.0, -120.0, 0.0},   {-20.0, -130.0, 0.0},
            {30.0, -115.0, 0.0},  {-40.0, -110.0, 0.0},  {5.0, -137.0, 0.0},
            {-35.0, -136.0, 0.0}, {50.0, -122.0, 0.0},   {60.0, -125.0, 0.0},
            {68.0, -115.0, 0.0},  {74.0, -130.0, 0.0},   {-60.0, -120.0, 0.0},
            {-70.0, -112.0, 0.0}, {15.0, -108.0, 100.0}, {-50.0, -132.0, 0.0}};
        static const qt_t qt[] = {{2331, 610100.5}, {2331, 610080.25}, {2331, 612000.0}};
        emit_iono(rx, (int)(sizeof rx / sizeof rx[0]), qt, 3, AZ, NAZ, EL, NEL);
    }
    printf("}");
}

/* A PRN mask under a new IODP that leaves out one satellite and moves others.
 *
 * The first mask, of issue 1, lists G01 to G10, and its type 7 indicators, fast
 * corrections (G06's at UDREI 14) and long-term corrections in both velocity
 * codes follow. The second mask, of issue 2, leaves out G04: G01 to G03 keep
 * their slots and G05 to G10 move to the slot before theirs, so as broadcast
 * G06 takes G05's corrections and G07 G06's withdrawn one. A type 6 message
 * under the new mask and the first mask's IODF follows, restoring G06 and
 * withdrawing G02, then fast corrections, type 7 indicators and long-term
 * corrections under issue 2 for every slot of the new mask. The satellites are
 * evaluated after the first mask's corrections, after the second mask, after
 * the type 6 message, after the fast corrections of issue 2, and after every
 * message, each at times within and past the 30 s and 1800 s limits. */
static void scenario_prn_mask(int *first)
{
    const int week = 2340, prn = 128;
    int mask1[10], mask2[9], n1 = 0, n2 = 0, prc[13], udrei[13], ai[51];
    int iodf6[4] = {1, 0, 0, 0}, u6[51];
    begin("prn_mask_change", prn, first);
    for (int i = 1; i <= 10; i++) {
        mask1[n1++] = i;
        if (i != 4) mask2[n2++] = i;
    }
    mt1(week, 700000, prn, mask1, n1, 1);
    for (int i = 0; i < 51; i++) ai[i] = (i * 5 + 2) % 16;
    mt7(week, 700001, prn, 2, 1, ai);
    for (int i = 0; i < 13; i++) {
        prc[i] = (i * 263) % 1601 - 800;
        udrei[i] = (i * 5 + 1) % 12;
    }
    udrei[5] = 14;
    mtfast(week, 700002, prn, 2, 1, 1, prc, udrei);
    {
        /* 700005 is second 8805 of its day: times of day 550 and 551 are 700000
         * and 700016 */
        lhalf_t a1 = {0, 1, {{1, 31, {12, -34, 56}, {0}, -78, 0, 0},
                             {2, 32, {-90, 21, -43}, {0}, 65, 0, 0}}};
        lhalf_t a2 = {0, 1, {{3, 33, {87, 9, -10}, {0}, 111, 0, 0},
                             {4, 34, {-121, 131, 141}, {0}, -151, 0, 0}}};
        lhalf_t b1 = {0, 1, {{5, 35, {161, -171, 181}, {0}, 191, 0, 0},
                             {6, 36, {-201, -211, 221}, {0}, -231, 0, 0}}};
        lhalf_t b2 = {0, 1, {{7, 37, {241, 251, -255}, {0}, 255, 0, 0},
                             {8, 38, {-5, 15, -25}, {0}, -35, 0, 0}}};
        lhalf_t c1 = {1, 1, {{9, 39, {-450, 560, -670}, {41, -52, 63}, 780, -74, 550}}};
        lhalf_t c2 = {1, 1, {{10, 40, {890, -901, 912}, {-85, 96, -107}, -923, 118, 551}}};
        mt25(week, 700003, prn, &a1, &a2, NULL, NULL);
        mt25(week, 700004, prn, &b1, &b2, NULL, NULL);
        mt25(week, 700005, prn, &c1, &c2, NULL, NULL);
    }
    mt1(week, 700010, prn, mask2, n2, 2);
    for (int i = 0; i < 51; i++) u6[i] = (i * 3 + 2) % 13;
    u6[1] = 15;
    u6[4] = 5;
    u6[5] = 7;
    mt6(week, 700012, prn, iodf6, u6);
    for (int i = 0; i < 13; i++) {
        prc[i] = 700 - (i * 331) % 1500;
        udrei[i] = (i * 3 + 2) % 12;
    }
    mtfast(week, 700020, prn, 2, 2, 2, prc, udrei);
    for (int i = 0; i < 51; i++) ai[i] = (i * 7 + 5) % 16;
    mt7(week, 700021, prn, 2, 2, ai);
    {
        /* times of day 551, 552 and 553 are 700016, 700032 and 700048 */
        lhalf_t d1 = {0, 2, {{1, 61, {-22, 44, -66}, {0}, 88, 0, 0},
                             {2, 62, {101, -103, 107}, {0}, -109, 0, 0}}};
        lhalf_t d2 = {0, 2, {{3, 63, {-113, 127, -131}, {0}, 137, 0, 0},
                             {4, 65, {139, -149, 151}, {0}, -157, 0, 0}}};
        lhalf_t e1 = {0, 2, {{5, 66, {-163, 167, -173}, {0}, 179, 0, 0},
                             {6, 67, {181, -191, 193}, {0}, -197, 0, 0}}};
        lhalf_t e2 = {1, 2, {{7, 68, {-321, 432, -543}, {17, -28, 39}, 654, -61, 551}}};
        lhalf_t f1 = {1, 2, {{8, 69, {765, -876, 987}, {-72, 83, -94}, -1000, 105, 552}}};
        lhalf_t f2 = {1, 2, {{9, 70, {-111, 222, -333}, {116, -127, 0}, 444, -1, 553}}};
        mt25(week, 700022, prn, &d1, &d2, NULL, NULL);
        mt25(week, 700023, prn, &e1, &e2, NULL, NULL);
        mt25(week, 700024, prn, &f1, &f2, NULL, NULL);
    }
    run_messages();
    {
        int sats[10], applied[] = {6, 7, 8, 9, nmsg};
        static const qt_t qt[] = {{2340, 700008.5},  {2340, 700016.25}, {2340, 700029.75},
                                  {2340, 700030.5},  {2340, 700052.5},  {2340, 701803.5}};
        for (int i = 0; i < 10; i++) sats[i] = satno(SYS_GPS, i + 1);
        emit_stages(applied, 5, sats, 10, qt, (int)(sizeof qt / sizeof qt[0]));
    }
    printf("}");
}

int main(void)
{
    int first = 1;
    printf("{\"provenance\":{" RTKLIB_BUILD_PROVENANCE ",\"rtklib_revision\":\"" ORACLE_RTKLIB_REVISION
           "\",\"generator\":\"fixtures-generators/rtklib_spp_oracle/sbas_corrections.c\"},\n"
           "\"scenarios\":[");
    scenario_gw10(&first);
    scenario_ems(&first);
    scenario_grid(&first);
    scenario_overlap(&first);
    scenario_iodi(&first);
    scenario_shrink(&first);
    scenario_revert(&first);
    scenario_prn_mask(&first);
    printf("]}\n");
    return 0;
}
