/*
 * RTKLIB demo5 satellite states and geometry at the transmission epochs of
 * `observables::predict`.
 *
 *   rtklib_predict_oracle <sp3-file> <rinex-nav-file> <cases-file>
 *
 * Reads the SP3 product with the unmodified `readsp3` and the navigation file with
 * `readrnx`, keeps the Galileo records of the E1 clocks (I/NAV, or no single data
 * source), the set `BroadcastEphemeris::from_nav` keeps, and sorts the records with
 * `uniqnav` as `postpos` does. Each line of the cases file is one prediction:
 *
 *   product satellite t_rx rx ry rz light_time sagnac t_tx tau rotated x y z vx vy vz
 *   doppler
 *
 * with `product` `sp3` or `nav`, every binary64 as its 16 hexadecimal digits, and
 * `t_rx`, `t_tx` in GPST seconds since J2000. `t_tx` and `tau` are the transmission
 * epoch and flight time of the crate's geometric light-time iteration, and
 * `x .. vz` its satellite position and velocity, rotated into the reception-epoch
 * frame over `tau` where `rotated` is 1. RTKLIB has neither the iteration nor the
 * rotation; this program takes them as given and evaluates the rest. `doppler` is the
 * crate's predicted Doppler, which RTKLIB has no forward form of (`resdop` only
 * inverts a measured one, `-D*CLIGHT/freq`); it is written back unchanged, as a
 * regression lock beside the others.
 *
 *   - the transmission epoch is `timeadd(J2000, t_tx)`, which splits `t_tx` into its
 *     whole seconds and the binary64 fraction;
 *   - SP3: the unmodified `peph2pos` with `opt = 0` (no antenna offset) gives the
 *     position, the velocity (the positions 1 ms apart differenced over 1 ms) and
 *     the clock with its relativistic term, and the unmodified static `pephpos`
 *     (this translation unit includes `preceph.c`) the product clock before that
 *     term; there is no clock file, so `pephclk` leaves it unchanged;
 *   - broadcast: the unmodified `satpos` with `EPHOPT_BRDC`, as `satposs` calls it
 *     for each observation, with the record selected at the transmission epoch
 *     (`teph = time`), where `predict` selects it; `satposs` selects it at the
 *     reception epoch;
 *   - geometry: `geodist` of the satellite position `predict` ranges (RTKLIB's
 *     position where `rotated` is 0, the rotated one where it is 1) and the
 *     receiver. `rtkcmn.c` is compiled with one added line in `geodist` that records
 *     `r=norm(e,3)`, the norm before the first-order Sagnac term, which `predict`
 *     does not apply; it rotates the satellite instead;
 *   - `satazel` of the `geodist` unit vector at `ecef2pos` of the receiver, and the
 *     angles in degrees as radians times `R2D`;
 *   - range rate as `resdop` forms its first term, `dot3(vs, e)` with `vs` the
 *     satellite velocity less the static receiver's zero velocity, without
 *     `resdop`'s first-order Sagnac term.
 *
 * It also places a pseudorange at the same transmission epoch as `satposs` and
 * `pntpos` do, for `observables::pseudorange_transmit_geometry`: the satellite state
 * at `t_tx` with the broadcast record selected at the reception epoch
 * (`satpos(time, t_rx, ...)`, as `satposs` passes `teph`), or the same `peph2pos`
 * state for SP3, which selects no record; then the full `geodist` return, the norm
 * plus the first-order Sagnac term, with its norm and unit vector, and `satazel` of
 * that unit vector at `ecef2pos` of the receiver.
 *
 * Each case is one JSON array in the order of the generator's `fields`, with every
 * binary64 as its 16 hexadecimal digits.
 */
#include "preceph.c"

#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "../rtklib_bits.h"

/* postpos.c calls these interface hooks; the oracle shows no progress. */
extern int showmsg(const char *format, ...) { (void)format; return 0; }
extern void settspan(gtime_t ts, gtime_t te) { (void)ts; (void)te; }
extern void settime(gtime_t time) { (void)time; }

static double geodist_norm;
static int geodist_norm_recorded;

/* Called from the one line added to `geodist`, after `r=norm(e,3)`. */
void record_geodist_norm(double norm)
{
    geodist_norm = norm;
    geodist_norm_recorded = 1;
}

static double from_bits(uint64_t bits)
{
    double value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void print_vec3(const double *value)
{
    putchar(',');
    print_bits_vector(value, 3);
}

static void print_scalar(double value)
{
    putchar(',');
    print_bits(value);
}

int main(int argc, char **argv)
{
    static nav_t sp3, brdc;
    static const double j2000[] = {2000, 1, 1, 12, 0, 0};
    const double receiver_velocity[3] = {0.0, 0.0, 0.0};
    char line[1024];
    FILE *cases;
    gtime_t origin;
    int first = 1, count = 0, kept = 0, i;

    if (argc != 4) {
        fprintf(stderr, "usage: rtklib_predict_oracle <sp3-file> <rinex-nav-file> <cases-file>\n");
        return 1;
    }
    readsp3(argv[1], &sp3, 0);
    if (sp3.ne < NMAX + 1) {
        fprintf(stderr, "readsp3 loaded only %d epochs from %s\n", sp3.ne, argv[1]);
        return 1;
    }
    if (readrnx(argv[2], 1, "", NULL, &brdc, NULL) <= 0) {
        fprintf(stderr, "readrnx could not read %s\n", argv[2]);
        return 1;
    }
    for (i = 0; i < brdc.n; i++) {
        const eph_t *record = brdc.eph + i;
        /* RINEX Galileo data sources: I/NAV and unspecified clocks for E1. */
        const int inav = record->code & ((1 << 0) | (1 << 2));
        const int fnav = record->code & (1 << 1);
        const int e5a = record->code & (1 << 8);
        const int e5b = record->code & (1 << 9);
        if (satsys(record->sat, NULL) == SYS_GAL &&
            ((fnav && !inav) || (!!fnav == !!inav && e5a && !e5b))) continue;
        brdc.eph[kept++] = *record;
    }
    brdc.n = kept;
    uniqnav(&brdc);
    if (!(cases = fopen(argv[3], "r"))) {
        fprintf(stderr, "cannot open %s\n", argv[3]);
        return 1;
    }
    origin = epoch2time(j2000);

    printf("[");
    while (fgets(line, sizeof line, cases)) {
        char product[8], name[8];
        unsigned long long t_rx_bits, rr_bits[3], t_tx_bits, tau_bits, state_bits[6];
        unsigned long long doppler_bits;
        int light_time, sagnac, rotated, sat, svh;
        double rr[3], state[6], rs[6], dts[2], var, product_position[3], product_clock;
        double peph2pos_clock = 0.0, used[6], e[3], range, norm_used, pos[3], azel[2];
        double degrees[2], vs[3], rate;
        double placed[6], placed_dts[2], placed_clock, placed_e[3], placed_range;
        double placed_norm, placed_azel[2], placed_degrees[2];
        gtime_t time, reception;

        if (sscanf(line,
                   "%7s %7s %llx %llx %llx %llx %d %d %llx %llx %d %llx %llx %llx %llx %llx %llx "
                   "%llx",
                   product, name, &t_rx_bits, &rr_bits[0], &rr_bits[1], &rr_bits[2],
                   &light_time, &sagnac, &t_tx_bits, &tau_bits, &rotated, &state_bits[0],
                   &state_bits[1], &state_bits[2], &state_bits[3], &state_bits[4],
                   &state_bits[5], &doppler_bits) != 18) {
            fprintf(stderr, "malformed case: %s", line);
            return 1;
        }
        if (!(sat = satid2no(name))) {
            fprintf(stderr, "unknown satellite %s\n", name);
            return 1;
        }
        for (i = 0; i < 3; i++) rr[i] = from_bits(rr_bits[i]);
        for (i = 0; i < 6; i++) state[i] = from_bits(state_bits[i]);
        time = timeadd(origin, from_bits(t_tx_bits));
        reception = timeadd(origin, from_bits(t_rx_bits));

        if (!strcmp(product, "sp3")) {
            if (!peph2pos(time, sat, &sp3, 0, rs, dts, &var)) {
                fprintf(stderr, "peph2pos has no state for %s\n", name);
                return 1;
            }
            if (!pephpos(time, sat, &sp3, product_position, &product_clock, NULL, NULL)) {
                fprintf(stderr, "pephpos has no state for %s\n", name);
                return 1;
            }
            if (memcmp(product_position, rs, sizeof product_position)) {
                fprintf(stderr, "peph2pos and pephpos positions differ for %s\n", name);
                return 1;
            }
            peph2pos_clock = dts[0];
            memcpy(placed, rs, sizeof placed);
            placed_clock = product_clock;
        } else if (!strcmp(product, "nav")) {
            if (!satpos(time, time, sat, EPHOPT_BRDC, &brdc, rs, dts, &var, &svh)) {
                fprintf(stderr, "satpos has no state for %s\n", name);
                return 1;
            }
            product_clock = dts[0];
            if (!satpos(time, reception, sat, EPHOPT_BRDC, &brdc, placed, placed_dts, &var,
                        &svh)) {
                fprintf(stderr, "satpos has no state for %s at its reception epoch\n", name);
                return 1;
            }
            placed_clock = placed_dts[0];
        } else {
            fprintf(stderr, "unknown product %s\n", product);
            return 1;
        }

        for (i = 0; i < 6; i++) used[i] = rotated ? state[i] : rs[i];
        geodist_norm_recorded = 0;
        range = geodist(used, rr, e);
        if (range <= 0.0 || !geodist_norm_recorded) {
            fprintf(stderr, "geodist has no range for %s\n", name);
            return 1;
        }
        norm_used = geodist_norm;
        ecef2pos(rr, pos);
        satazel(pos, e, azel);
        degrees[0] = azel[0] * R2D;
        degrees[1] = azel[1] * R2D;
        for (i = 0; i < 3; i++) vs[i] = used[i + 3] - receiver_velocity[i];
        rate = dot3(vs, e);

        geodist_norm_recorded = 0;
        placed_range = geodist(placed, rr, placed_e);
        if (placed_range <= 0.0 || !geodist_norm_recorded) {
            fprintf(stderr, "geodist has no range for %s at its placed state\n", name);
            return 1;
        }
        placed_norm = geodist_norm;
        satazel(pos, placed_e, placed_azel);
        placed_degrees[0] = placed_azel[0] * R2D;
        placed_degrees[1] = placed_azel[1] * R2D;

        printf("%s\n[\"%s\",\"%s\",", first ? "" : ",", product, name);
        print_bits(from_bits(t_rx_bits));
        print_vec3(rr);
        printf(",%s,%s", light_time ? "true" : "false", sagnac ? "true" : "false");
        print_scalar(from_bits(t_tx_bits));
        print_scalar(from_bits(tau_bits));
        printf(",%s", rotated ? "true" : "false");
        print_vec3(used);
        print_vec3(used + 3);
        print_scalar(from_bits(doppler_bits));
        print_vec3(rs);
        print_vec3(rs + 3);
        print_scalar(product_clock);
        if (!strcmp(product, "sp3")) {
            print_scalar(peph2pos_clock);
        } else {
            printf(",null");
        }
        print_scalar(norm_used);
        print_vec3(e);
        print_scalar(degrees[0]);
        print_scalar(degrees[1]);
        print_scalar(rate);
        print_vec3(placed);
        print_vec3(placed + 3);
        print_scalar(placed_clock);
        print_scalar(placed_norm);
        print_scalar(placed_range);
        print_vec3(placed_e);
        print_scalar(placed_degrees[0]);
        print_scalar(placed_degrees[1]);
        putchar(']');
        first = 0;
        count++;
    }
    printf("\n]");
    fclose(cases);
    fprintf(stderr, "%d cases\n", count);
    return 0;
}
