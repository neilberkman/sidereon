//! 0-ULP parity for broadcast-ephemeris orbit/clock evaluation.
//!
//! The committed fixture (`tests/fixtures/broadcast_golden.json`) records, per
//! case, the broadcast elements and clock terms plus every load-bearing
//! intermediate, all as raw IEEE-754 bit patterns. Each `f64` is rebuilt from
//! its bits and the Rust evaluation is asserted bit-for-bit (ULP distance 0), so
//! a miss localizes to a single operation rather than the final coordinate.
//!
//! The fixture's canonical evaluator is the portable Rust `libm` crate, with
//! RTKLIB `eph2pos`'s statement order. The mpmath implementation in
//! `fixtures-generators/broadcast_eval_portable.py` is retained as an
//! independent high-precision audit, not as the engine oracle; its one-ULP
//! disagreements with `libm` are intentional audit data.

use super::*;
use serde_json::Value;
use std::path::PathBuf;

/// Parse a `0x...` raw-bits literal to f64.
fn bits(s: &str) -> f64 {
    let s = s.trim();
    let hex = s
        .strip_prefix("0x")
        .or_else(|| s.strip_prefix("0X"))
        .unwrap_or_else(|| panic!("not a 0x bits literal: {s:?}"));
    let u = u64::from_str_radix(hex, 16).unwrap_or_else(|_| panic!("bad hex bits in {s:?}"));
    f64::from_bits(u)
}

/// ULP distance between two f64; NaN on either side reads as `u64::MAX`.
fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.is_nan() || b.is_nan() {
        return u64::MAX;
    }
    ordered(a).abs_diff(ordered(b))
}

fn ordered(x: f64) -> i64 {
    let b = x.to_bits() as i64;
    if b < 0 {
        i64::MIN - b
    } else {
        b
    }
}

fn fixture_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn read_fixture(name: &str) -> Value {
    let raw =
        std::fs::read_to_string(fixture_path(name)).unwrap_or_else(|e| panic!("read {name}: {e}"));
    serde_json::from_str(&raw).unwrap_or_else(|e| panic!("parse {name}: {e}"))
}

fn b(v: &Value, key: &str) -> f64 {
    bits(
        v[key]
            .as_str()
            .unwrap_or_else(|| panic!("missing/!str {key}")),
    )
}

fn elements_from(v: &Value) -> KeplerianElements {
    KeplerianElements {
        sqrt_a: b(v, "sqrt_a"),
        e: b(v, "e"),
        m0: b(v, "m0"),
        delta_n: b(v, "delta_n"),
        omega0: b(v, "omega0"),
        i0: b(v, "i0"),
        omega: b(v, "omega"),
        omega_dot: b(v, "omega_dot"),
        idot: b(v, "idot"),
        cuc: b(v, "cuc"),
        cus: b(v, "cus"),
        crc: b(v, "crc"),
        crs: b(v, "crs"),
        cic: b(v, "cic"),
        cis: b(v, "cis"),
        toe_sow: b(v, "toe_sow"),
    }
}

fn clock_from(v: &Value) -> ClockPolynomial {
    ClockPolynomial {
        af0: b(v, "af0"),
        af1: b(v, "af1"),
        af2: b(v, "af2"),
        toc_sow: b(v, "toc_sow"),
    }
}

fn consts_for(system: &str) -> ConstellationConstants {
    match system {
        "GPS" => ConstellationConstants::GPS,
        "QZS" => ConstellationConstants::GPS,
        "GAL" => ConstellationConstants::GALILEO,
        "BDS" => ConstellationConstants::BEIDOU,
        other => panic!("unknown system {other}"),
    }
}

/// RTKLIB `eph2pos` transcribed statement for statement, with `libm` for the
/// transcendental functions.
fn rtklib_eph2pos_reference(
    elements: &KeplerianElements,
    consts: &ConstellationConstants,
    t_sow_s: f64,
    is_geo: bool,
) -> OrbitState {
    let sqrt_a = elements.sqrt_a;
    let e = elements.e;
    let gm = consts.gm_m3_s2;
    let omega_e = consts.omega_e_rad_s;

    let a = sqrt_a * sqrt_a;
    let n0 = (gm / (a * a * a)).sqrt();
    let n = n0 + elements.delta_n;

    let tk = time_from_reference_s(t_sow_s, elements.toe_sow);

    // M=eph->M0+(sqrt(mu/(eph->A*eph->A*eph->A))+eph->deln)*tk;
    let mk = elements.m0 + n * tk;
    // for (n=0,E=M,Ek=0.0;fabs(E-Ek)>RTOL_KEPLER&&n<MAX_ITER_KEPLER;n++) {
    //     Ek=E; E-=(E-eph->e*sin(E)-M)/(1.0-eph->e*cos(E));
    // }
    let mut ecc_anom = mk;
    let mut ek = 0.0_f64;
    let mut kepler_iterations = 0usize;
    while (ecc_anom - ek).abs() > 1e-13 && kepler_iterations < 30 {
        ek = ecc_anom;
        ecc_anom -= (ecc_anom - e * libm::sin(ecc_anom) - mk) / (1.0 - e * libm::cos(ecc_anom));
        kepler_iterations += 1;
    }
    let sin_e = libm::sin(ecc_anom);
    let cos_e = libm::cos(ecc_anom);

    let e2 = e * e;
    let nu = libm::atan2((1.0 - e2).sqrt() * sin_e, cos_e - e);
    let phi = nu + elements.omega;

    let two_phi = 2.0 * phi;
    let s2 = libm::sin(two_phi);
    let c2 = libm::cos(two_phi);
    let du = elements.cus * s2 + elements.cuc * c2;
    let dr = elements.crs * s2 + elements.crc * c2;
    let di = elements.cis * s2 + elements.cic * c2;

    let u = phi + du;
    let r = a * (1.0 - e * cos_e) + dr;
    // i=eph->i0+eph->idot*tk; ... i+=eph->cis*sin2u+eph->cic*cos2u;
    let i = elements.i0 + elements.idot * tk + di;

    let xp = r * libm::cos(u);
    let yp = r * libm::sin(u);

    let omega_k = if is_geo {
        elements.omega0 + elements.omega_dot * tk - omega_e * elements.toe_sow
    } else {
        elements.omega0 + (elements.omega_dot - omega_e) * tk - omega_e * elements.toe_sow
    };

    let sin_o = libm::sin(omega_k);
    let cos_o = libm::cos(omega_k);
    let sin_i = libm::sin(i);
    let cos_i = libm::cos(i);
    let xg = xp * cos_o - yp * cos_i * sin_o;
    let yg = xp * sin_o + yp * cos_i * cos_o;
    let zg = yp * sin_i;

    let (x, y, z) = if is_geo {
        const SIN_5: f64 = -0.0871557427476582;
        const COS_5: f64 = 0.996_194_698_091_745_5; // RTKLIB `0.9961946980917456`, the same f64
        let sino = libm::sin(omega_e * tk);
        let coso = libm::cos(omega_e * tk);
        (
            xg * coso + yg * sino * COS_5 + zg * sino * SIN_5,
            -xg * sino + yg * coso * COS_5 + zg * coso * SIN_5,
            -yg * SIN_5 + zg * COS_5,
        )
    } else {
        (xg, yg, zg)
    };

    OrbitState {
        a,
        n0,
        n,
        tk,
        mk,
        eccentric_anomaly: ecc_anom,
        kepler_iterations,
        sin_e,
        cos_e,
        nu,
        phi,
        s2,
        c2,
        du,
        dr,
        di,
        u,
        r,
        i,
        xp,
        yp,
        omega_k,
        x_m: x,
        y_m: y,
        z_m: z,
    }
}

/// The pinned controls and per-constellation constants in the Rust module must
/// bit-match the recipe that produced the goldens, or every downstream value is
/// trivially "0 ULP against the wrong input".
#[test]
fn pinned_constants_match_the_recipe() {
    let doc = read_fixture("broadcast_golden.json");

    assert_eq!(
        ulp_distance(bits(doc["kepler_tol_hex"].as_str().unwrap()), KEPLER_TOL),
        0
    );
    assert_eq!(
        doc["kepler_max_iter"].as_u64().unwrap() as usize,
        KEPLER_MAX_ITER
    );
    assert_eq!(
        doc["clock_max_iter"].as_u64().unwrap() as usize,
        CLOCK_MAX_ITER
    );
    assert_eq!(
        ulp_distance(
            bits(doc["seconds_per_week_hex"].as_str().unwrap()),
            SECONDS_PER_WEEK
        ),
        0
    );
    assert_eq!(
        ulp_distance(bits(doc["half_week_s_hex"].as_str().unwrap()), HALF_WEEK_S),
        0
    );

    for (name, c) in [
        ("GPS", ConstellationConstants::GPS),
        ("GAL", ConstellationConstants::GALILEO),
        ("BDS", ConstellationConstants::BEIDOU),
    ] {
        let f = &doc["constellations"][name];
        assert_eq!(
            ulp_distance(bits(f["gm_m3_s2_hex"].as_str().unwrap()), c.gm_m3_s2),
            0,
            "{name} GM"
        );
        assert_eq!(
            ulp_distance(
                bits(f["omega_e_rad_s_hex"].as_str().unwrap()),
                c.omega_e_rad_s
            ),
            0,
            "{name} omega_e"
        );
        assert_eq!(
            ulp_distance(bits(f["dtr_f_hex"].as_str().unwrap()), c.dtr_f),
            0,
            "{name} dtr_f"
        );
    }
}

#[test]
fn lnav_position_matches_rtklib_eph2pos_transcription() {
    let doc = read_fixture("broadcast_golden.json");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "fixture has no cases");

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let system = case["system"].as_str().unwrap();
        let consts = consts_for(system);
        let elems = elements_from(&case["elements_hex"]);
        let t_sow = bits(case["t_sow_hex"].as_str().unwrap());
        let is_geo = case["is_geo"].as_bool().unwrap_or(false);

        let rtklib = rtklib_eph2pos_reference(&elems, &consts, t_sow, is_geo);
        let got = satellite_position_ecef_unchecked(&elems, &consts, t_sow, is_geo);
        assert_eq!(
            got, rtklib,
            "{name}: orbit departs from the eph2pos transcription"
        );
    }
}

#[test]
fn broadcast_eval_is_zero_ulp_against_recipe() {
    let doc = read_fixture("broadcast_golden.json");
    let cases = doc["cases"].as_array().expect("cases array");
    assert!(!cases.is_empty(), "fixture has no cases");

    for case in cases {
        let name = case["name"].as_str().unwrap();
        let system = case["system"].as_str().unwrap();
        let consts = consts_for(system);
        let elems = elements_from(&case["elements_hex"]);
        let clock = clock_from(&case["clock_hex"]);
        let t_sow = bits(case["t_sow_hex"].as_str().unwrap());
        let tgd = bits(case["tgd_s_hex"].as_str().unwrap());
        let is_geo = case["is_geo"].as_bool().unwrap_or(false);

        let orbit = satellite_position_ecef(&elems, &consts, t_sow, is_geo)
            .expect("valid broadcast orbit inputs");
        let clk = satellite_clock_offset_s(&clock, &consts, &elems, orbit.sin_e, t_sow, tgd)
            .expect("valid broadcast clock inputs");

        let ex = &case["expect_hex"];
        let chk = |key: &str, got: f64| {
            let want = bits(
                ex[key]
                    .as_str()
                    .unwrap_or_else(|| panic!("{name}: missing {key}")),
            );
            let d = ulp_distance(want, got);
            assert_eq!(
                d, 0,
                "{name}: {key} diverged: got={got:?} want={want:?} ({d} ULP)"
            );
        };

        chk("a", orbit.a);
        chk("n0", orbit.n0);
        chk("n", orbit.n);
        chk("tk", orbit.tk);
        chk("mk", orbit.mk);
        chk("eccentric_anomaly", orbit.eccentric_anomaly);
        chk("sin_e", orbit.sin_e);
        chk("cos_e", orbit.cos_e);
        chk("nu", orbit.nu);
        chk("phi", orbit.phi);
        chk("s2", orbit.s2);
        chk("c2", orbit.c2);
        chk("du", orbit.du);
        chk("dr", orbit.dr);
        chk("di", orbit.di);
        chk("u", orbit.u);
        chk("r", orbit.r);
        chk("i", orbit.i);
        chk("xp", orbit.xp);
        chk("yp", orbit.yp);
        chk("omega_k", orbit.omega_k);
        chk("x_m", orbit.x_m);
        chk("y_m", orbit.y_m);
        chk("z_m", orbit.z_m);

        assert_eq!(
            orbit.kepler_iterations,
            case["kepler_iterations"].as_u64().unwrap() as usize,
            "{name}: kepler iteration count diverged"
        );

        chk("dt_clock_poly_s", clk.dt_clock_poly_s);
        chk("dt_rel_s", clk.dt_rel_s);
        chk("tgd_s", clk.tgd_s);
        chk("dt_clock_total_s", clk.dt_clock_total_s);
    }
}

/// The combined [`satellite_state`] seam must reproduce the component
/// [`satellite_position_ecef`] / [`satellite_clock_offset_s`] results exactly
/// (it feeds the orbit's own `sin(E)` into the clock), and every Galileo case
/// must be the explicitly-selected I/NAV message.
#[test]
fn satellite_state_combines_orbit_and_clock_consistently() {
    let doc = read_fixture("broadcast_golden.json");
    for case in doc["cases"].as_array().expect("cases array") {
        let name = case["name"].as_str().unwrap();
        let system = case["system"].as_str().unwrap();
        if system == "GAL" {
            assert_eq!(
                case["message"].as_str().unwrap(),
                "GAL_INAV",
                "{name}: Galileo cases must be the selected I/NAV message"
            );
        }

        let consts = consts_for(system);
        let elems = elements_from(&case["elements_hex"]);
        let clock = clock_from(&case["clock_hex"]);
        let t_sow = bits(case["t_sow_hex"].as_str().unwrap());
        let tgd = bits(case["tgd_s_hex"].as_str().unwrap());
        let is_geo = case["is_geo"].as_bool().unwrap_or(false);

        let split_orbit = satellite_position_ecef(&elems, &consts, t_sow, is_geo)
            .expect("valid broadcast orbit inputs");
        let split_clock =
            satellite_clock_offset_s(&clock, &consts, &elems, split_orbit.sin_e, t_sow, tgd)
                .expect("valid broadcast clock inputs");
        let combined = satellite_state(&elems, &clock, &consts, t_sow, tgd, is_geo)
            .expect("valid broadcast state inputs");

        assert_eq!(
            combined.orbit, split_orbit,
            "{name}: combined orbit != split"
        );
        assert_eq!(
            combined.clock, split_clock,
            "{name}: combined clock != split"
        );
    }
}

#[test]
fn cnav_rates_drive_time_dependent_axis_and_mean_motion() {
    let elems = gps_cnav_elements();
    let rates = CnavRates {
        adot_m_s: 0.125,
        delta_n0_dot_rad_s2: 1.0e-18,
    };
    let t_sow = elems.toe_sow + 1800.0;
    let orbit = satellite_position_ecef_cnav(&elems, &rates, &ConstellationConstants::GPS, t_sow)
        .expect("valid CNAV orbit");

    let tk = time_from_reference_s(t_sow, elems.toe_sow);
    let a0 = elems.sqrt_a * elems.sqrt_a;
    let n0 = (ConstellationConstants::GPS.gm_m3_s2 / a0).sqrt() / a0;
    let expected_a = a0 + rates.adot_m_s * tk;
    let expected_delta_n = elems.delta_n + 0.5 * rates.delta_n0_dot_rad_s2 * tk;
    let expected_n = n0 + expected_delta_n;

    assert_eq!(orbit.tk.to_bits(), tk.to_bits());
    assert_eq!(orbit.a.to_bits(), expected_a.to_bits());
    assert_eq!(orbit.n.to_bits(), expected_n.to_bits());
    assert!(
        orbit.position().is_ok(),
        "CNAV evaluation should produce a finite ECEF position"
    );
}

#[test]
fn cnav_rejects_a_nonpositive_propagated_semi_major_axis() {
    let elems = gps_cnav_elements();
    let clock = ClockPolynomial {
        af0: 1.0e-4,
        af1: 1.0e-12,
        af2: 0.0,
        toc_sow: elems.toe_sow,
    };
    let a0 = elems.sqrt_a * elems.sqrt_a;
    // Dividing by 2048 is exact, so `A0 + ADOT·tk` is exactly zero at tk = 2048 s and
    // exactly -A0 at tk = 4096 s. Neither has an elliptic orbit.
    let rates = CnavRates {
        adot_m_s: -a0 / 2048.0,
        delta_n0_dot_rad_s2: 0.0,
    };
    let consts = ConstellationConstants::GPS;
    assert!(satellite_position_ecef_cnav(&elems, &rates, &consts, elems.toe_sow + 2047.0).is_ok());
    for tk in [2048.0, 4096.0] {
        let t_sow = elems.toe_sow + tk;
        let orbit = satellite_position_ecef_cnav(&elems, &rates, &consts, t_sow);
        assert!(
            matches!(orbit, Err(crate::error::Error::InvalidInput(_))),
            "tk = {tk}: {orbit:?}"
        );
        let state = satellite_state_cnav(&elems, &rates, &clock, &consts, t_sow, 0.0);
        assert!(
            matches!(state, Err(crate::error::Error::InvalidInput(_))),
            "tk = {tk}: {state:?}"
        );
    }
}

fn gps_cnav_elements() -> KeplerianElements {
    KeplerianElements {
        sqrt_a: 5153.707128525,
        e: 0.01000394229777,
        m0: 0.6342094507864,
        delta_n: 4.304822170265e-9,
        omega0: 2.572838528869,
        i0: 0.9806518601091,
        omega: 0.7941703015008,
        omega_dot: -8.384634967987e-9,
        idot: -5.714523747137e-11,
        cuc: -2.177432179451e-6,
        cus: 1.9371509552e-6,
        crc: 353.96875,
        crs: -39.6875,
        cic: -1.508742570877e-7,
        cis: 1.359730958939e-7,
        toe_sow: 360_000.0,
    }
}

fn circular_cnav_elements(sqrt_a: f64) -> KeplerianElements {
    KeplerianElements {
        sqrt_a,
        e: 0.0,
        m0: 0.0,
        delta_n: 0.0,
        omega0: 0.0,
        i0: 0.0,
        omega: 0.0,
        omega_dot: 0.0,
        idot: 0.0,
        cuc: 0.0,
        cus: 0.0,
        crc: 0.0,
        crs: 0.0,
        cic: 0.0,
        cis: 0.0,
        toe_sow: 0.0,
    }
}

#[test]
fn cnav_mean_motion_stays_finite_when_mu_over_a0_overflows() {
    let elems = KeplerianElements {
        sqrt_a: 0.5,
        ..gps_cnav_elements()
    };
    let rates = CnavRates {
        adot_m_s: 0.125,
        delta_n0_dot_rad_s2: 1.0e-18,
    };
    let consts = ConstellationConstants {
        gm_m3_s2: f64::MAX,
        ..ConstellationConstants::GPS
    };
    let orbit = satellite_position_ecef_cnav(&elems, &rates, &consts, elems.toe_sow)
        .expect("finite CNAV orbit");

    // Regression lock. A0 = 0.25 is exact and μ/A0 = 4·f64::MAX overflows, so Orekit's
    // √(μ/A0)/A0 is infinite and its mean anomaly at tk = 0 is ∞·0. √μ/√A0/A0 divides the
    // correctly rounded √μ by 0.5 and by 0.25, both exact, so n0 is 8·√f64::MAX, the exact
    // √(μ/A0³) rounded once. Δn is below half an ULP of n0 and the Δṅ term is zero at tk = 0.
    let n0 = 8.0 * f64::MAX.sqrt();
    assert_eq!(orbit.n0.to_bits(), n0.to_bits());
    assert_eq!(orbit.n.to_bits(), n0.to_bits());

    // At tk = 0 the mean anomaly is M0 and no other orbit term involves μ, so the
    // position is the one GPS's μ gives.
    let gps =
        satellite_position_ecef_cnav(&elems, &rates, &ConstellationConstants::GPS, elems.toe_sow)
            .expect("finite CNAV orbit");
    assert_eq!(orbit.mk.to_bits(), elems.m0.to_bits());
    assert_eq!(
        orbit.position().unwrap().as_array().map(f64::to_bits),
        gps.position().unwrap().as_array().map(f64::to_bits)
    );
}

#[test]
fn cnav_clock_polynomial_stays_finite_when_a_horner_term_overflows() {
    let elems = gps_cnav_elements();
    let rates = CnavRates {
        adot_m_s: 0.125,
        delta_n0_dot_rad_s2: 1.0e-18,
    };
    let clock = ClockPolynomial {
        af0: 0.0,
        af1: -libm::scalbn(3.0, 1022),
        af2: libm::scalbn(1.0, 1023),
        toc_sow: elems.toe_sow,
    };
    let state = satellite_state_cnav(
        &elems,
        &rates,
        &clock,
        &ConstellationConstants::GPS,
        clock.toc_sow + 2.0,
        0.0,
    )
    .expect("finite CNAV clock");

    // Regression lock. At dt = 2 s, dt·af2 = 2^1024 overflows binary64, so Orekit's
    // af0 + dt·(af1 + dt·af2) is infinite. With an unbounded exponent every step is exact:
    // dt·af2 = 2^1024, af1 + 2^1024 = 2^1022, dt·2^1022 = 2^1023 and af0 + 2^1023 = 2^1023,
    // the exact af0 + af1·dt + af2·dt². |dt_rel_s| is far below half an ULP of 2^1023.
    let want = libm::scalbn(1.0, 1023);
    assert_eq!(state.clock.dt_clock_poly_s.to_bits(), want.to_bits());
    assert_eq!(state.clock.dt_clock_total_s.to_bits(), want.to_bits());
}

#[test]
fn cnav_clock_total_stays_finite_when_the_relativistic_sum_overflows() {
    let elems = circular_cnav_elements(128.0);
    let c_squared = SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S;
    let rates = CnavRates {
        adot_m_s: libm::scalbn(c_squared, 960),
        delta_n0_dot_rad_s2: 0.0,
    };
    // −(2^1024 − 2^972), the largest multiple of 2^972 below f64::MAX.
    let af0 = -(f64::MAX - libm::scalbn(1.0, 971));
    let clock = ClockPolynomial {
        af0,
        af1: 0.0,
        af2: 0.0,
        toc_sow: 0.0,
    };
    let state = satellite_state_cnav(
        &elems,
        &rates,
        &clock,
        &ConstellationConstants::GPS,
        0.0,
        af0,
    )
    .expect("finite CNAV clock");

    // Regression lock. At tk = 0, r = (2^14, 0, 0) and vx = ADOT, so r·v = 2^14·ADOT exceeds
    // binary64 and -2·(r·v)/c² = -2^15·ADOT/c² = -2^975 exactly with an unbounded exponent.
    // A binary64 sum af0 + dt_rel_s leaves the range only if |dt_rel_s| ≥ 2^970, which needs
    // r·v beyond binary64. Here af0 + dt_rel_s = −(2^1024 + 7·2^972) overflows. With an
    // extended exponent it has a 53-bit significand, and subtracting tgd_s = af0 leaves
    // −2^975, the exact af0 + dt_rel_s − tgd_s.
    let rel = -libm::scalbn(1.0, 975);
    assert_eq!(state.clock.dt_clock_poly_s.to_bits(), af0.to_bits());
    assert_eq!(state.clock.dt_rel_s.to_bits(), rel.to_bits());
    assert_eq!(state.clock.dt_clock_total_s.to_bits(), rel.to_bits());
}

#[test]
fn cnav_clock_polynomial_preserves_cancellation_after_overflow() {
    let elems = gps_cnav_elements();
    let rates = CnavRates {
        adot_m_s: 0.0,
        delta_n0_dot_rad_s2: 0.0,
    };
    let f = f64::MAX;
    let h = libm::scalbn(1.0, 970);
    let evaluate = |af0| {
        let clock = ClockPolynomial {
            af0,
            af1: f,
            af2: h,
            toc_sow: elems.toe_sow,
        };
        satellite_state_cnav(
            &elems,
            &rates,
            &clock,
            &ConstellationConstants::GPS,
            clock.toc_sow + 1.0,
            0.0,
        )
        .map(|state| state.clock.dt_clock_poly_s.to_bits())
        .ok()
    };

    // Regression lock. At dt = 1, F + h = 2^1024 − h, halfway between F and 2^1024.
    // Orekit's intermediate becomes infinity. The exact polynomial is h for af0 = −F
    // and F for af0 = −h.
    assert_eq!(
        [evaluate(-f), evaluate(-h)],
        [Some(h.to_bits()), Some(f.to_bits())]
    );
}

#[test]
fn cnav_clock_total_preserves_cancellation_after_overflow() {
    let elems = circular_cnav_elements(128.0);
    let c_squared = SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S;
    let rates = CnavRates {
        adot_m_s: libm::scalbn(c_squared, 955),
        delta_n0_dot_rad_s2: 0.0,
    };
    let f = f64::MAX;
    let h = libm::scalbn(1.0, 970);
    let clock = ClockPolynomial {
        af0: -f,
        af1: 0.0,
        af2: 0.0,
        toc_sow: 0.0,
    };
    let evaluate = |tgd_s| {
        satellite_state_cnav(
            &elems,
            &rates,
            &clock,
            &ConstellationConstants::GPS,
            0.0,
            tgd_s,
        )
        .map(|state| {
            (
                state.clock.dt_rel_s.to_bits(),
                state.clock.dt_clock_total_s.to_bits(),
            )
        })
        .ok()
    };

    // Regression lock. At Toe, r = (2^14, 0, 0) and vx = ADOT, so −2·r·v/c² = −h.
    // The sum −F − h lands at the overflow midpoint. Subtracting tgd = −F or −h
    // from the exact sum leaves −h or −F, respectively.
    let rel = (-h).to_bits();
    assert_eq!(
        [evaluate(-f), evaluate(-h)],
        [Some((rel, rel)), Some((rel, (-f).to_bits()))]
    );
}

#[test]
fn cnav_clock_survives_intermediate_derivative_overflow() {
    let rates = CnavRates {
        adot_m_s: 1.0,
        delta_n0_dot_rad_s2: 0.0,
    };
    let clock = ClockPolynomial {
        af0: 0.0,
        af1: 0.0,
        af2: 0.0,
        toc_sow: 0.0,
    };
    let c_squared = SPEED_OF_LIGHT_M_S * SPEED_OF_LIGHT_M_S;
    let delta_n = libm::scalbn(1.0, 1023);
    for sqrt_a in [1.0, 2.0] {
        let elems = KeplerianElements {
            delta_n,
            ..circular_cnav_elements(sqrt_a)
        };
        let consts = ConstellationConstants::GPS;
        let state = satellite_state_cnav(&elems, &rates, &clock, &consts, 0.0, 0.0)
            .expect("finite CNAV clock");

        // Regression lock. At Toe, E = M = 0 and E' = Δn + n0 has the bits of Δn.
        // Restoring E's revolution adds E' to itself before subtracting M', which
        // overflows. On this circular orbit r = (A0, 0, 0) and vx = ADOT = 1.
        // The tangential speed is outside binary64 for A0 = 4 and drops out of r·v.
        let a0 = sqrt_a * sqrt_a;
        assert_eq!(
            state.orbit.position().unwrap().as_array().map(f64::to_bits),
            [a0, 0.0, 0.0].map(f64::to_bits)
        );
        assert_eq!(
            state.clock.dt_rel_s.to_bits(),
            (-2.0 * a0 / c_squared).to_bits()
        );
        let velocity = satellite_velocity_cnav_at_tk(&elems, &rates, &consts, 0.0);
        if sqrt_a == 1.0 {
            assert_eq!(
                velocity.unwrap().map(f64::to_bits),
                [1.0, delta_n, 0.0].map(f64::to_bits)
            );
        } else {
            assert_eq!(velocity, None);
        }
    }
}

#[test]
fn cnav_harmonics_accept_a_finite_angle_whose_double_overflows() {
    let rates = CnavRates {
        adot_m_s: 0.0,
        delta_n0_dot_rad_s2: 0.0,
    };
    let angle = libm::scalbn(1.0, 1023);
    let sin = f64::from_bits(0x3fe2_0524_8cbd_b760);
    let cos = f64::from_bits(0xbfea_719f_26c2_32bf);
    let sin_double = f64::from_bits(0xbfed_c852_f598_6ac8);
    let cos_double = f64::from_bits(0x3fd7_68d8_3853_5d54);
    for sign in [-1.0, 1.0] {
        let elems = KeplerianElements {
            m0: sign * angle,
            ..circular_cnav_elements(5153.0)
        };
        let orbit = satellite_position_ecef_cnav(&elems, &rates, &ConstellationConstants::GPS, 0.0)
            .expect("finite CNAV orbit");

        // mpmath 1.4.1 at 450 decimal digits gives sin and cos of 2^1023 and 2^1024.
        // Here φ = M0 and the input sine and cosine are within ε/2 of the
        // nearest binary64 mpmath values, hence within ε of the exact values.
        // On [-1, 1] the input errors in 2sc and (c−s)(c+s) contribute at most
        // 4ε + 2ε². The binary64 sums and products and the reference conversion
        // contribute less than 7ε, so 12ε bounds the double-angle error.
        let eps = f64::EPSILON;
        assert_eq!(orbit.phi.to_bits(), elems.m0.to_bits());
        let (sin_phi, cos_phi) = crate::astro::math::fast_math::sin_cos(orbit.phi);
        assert!((sin_phi - sign * sin).abs() <= 0.5 * eps);
        assert!((cos_phi - cos).abs() <= 0.5 * eps);
        assert!((orbit.y_m / orbit.a - sign * sin).abs() <= 2.0 * eps);
        assert!((orbit.x_m / orbit.a - cos).abs() <= 2.0 * eps);
        assert!((orbit.s2 - sign * sin_double).abs() <= 12.0 * eps);
        assert!((orbit.c2 - cos_double).abs() <= 12.0 * eps);
    }
}

#[test]
fn orbit_state_position_rejects_invalid_coordinates() {
    let doc = read_fixture("broadcast_golden.json");
    let case = &doc["cases"].as_array().expect("cases array")[0];
    let consts = consts_for(case["system"].as_str().unwrap());
    let elems = elements_from(&case["elements_hex"]);
    let t_sow = bits(case["t_sow_hex"].as_str().unwrap());
    let is_geo = case["is_geo"].as_bool().unwrap_or(false);

    let mut orbit = satellite_position_ecef(&elems, &consts, t_sow, is_geo)
        .expect("valid broadcast orbit inputs");
    orbit.x_m = f64::NAN;

    assert_eq!(
        orbit.position(),
        Err(crate::frame::FrameValueError::InvalidInput {
            field: "x_m",
            reason: "must be finite",
        })
    );
}

fn assert_invalid_input<T: core::fmt::Debug>(result: crate::Result<T>) {
    let err = result.expect_err("invalid broadcast input must be rejected");
    assert!(
        matches!(err, crate::error::Error::InvalidInput(_)),
        "expected InvalidInput, got {err:?}"
    );
}

#[test]
fn broadcast_helpers_reject_invalid_public_inputs() {
    let doc = read_fixture("broadcast_golden.json");
    let case = &doc["cases"].as_array().expect("cases array")[0];
    let mut elems = elements_from(&case["elements_hex"]);
    let mut clock = clock_from(&case["clock_hex"]);
    let consts = consts_for(case["system"].as_str().unwrap());
    let t_sow = bits(case["t_sow_hex"].as_str().unwrap());
    let tgd = bits(case["tgd_s_hex"].as_str().unwrap());

    assert_invalid_input(eccentric_anomaly(f64::NAN, 0.1));
    assert_invalid_input(eccentric_anomaly(0.0, 1.0));

    assert_invalid_input(satellite_position_ecef(
        &elems,
        &consts,
        f64::INFINITY,
        false,
    ));
    elems.sqrt_a = f64::NAN;
    assert_invalid_input(satellite_position_ecef(&elems, &consts, t_sow, false));

    elems = elements_from(&case["elements_hex"]);
    elems.e = 1.0;
    assert_invalid_input(satellite_state(&elems, &clock, &consts, t_sow, tgd, false));

    elems = elements_from(&case["elements_hex"]);
    clock.af0 = f64::NAN;
    assert_invalid_input(satellite_clock_offset_s(
        &clock, &consts, &elems, 0.0, t_sow, tgd,
    ));

    clock = clock_from(&case["clock_hex"]);
    assert_invalid_input(satellite_clock_offset_s(
        &clock,
        &consts,
        &elems,
        f64::NAN,
        t_sow,
        tgd,
    ));
    assert_invalid_input(satellite_state(
        &elems,
        &clock,
        &ConstellationConstants {
            gm_m3_s2: -1.0,
            ..consts
        },
        t_sow,
        tgd,
        false,
    ));
}
