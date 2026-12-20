//! SGP4 against Vallado's C++ over the verification set, bit for bit.
//!
//! `sgp4_verification.json` is the output of Vallado's SGP4 C++ of 2020-07-13
//! as python-sgp4 2.22 ships it, through its `Satrec` wrapper (WGS72, opsmode
//! 'i'). `fixtures-generators/generate_sgp4_verification.sh` builds it with
//! `-O2 -ffp-contract=off -fno-fast-math` and every transcendental from the
//! portable libm shim (the `libm` crate 0.2.16), linked and preloaded, and
//! checks that its `sin` and `cos` stay separate calls; the compiler, flags
//! and source hashes are recorded in the file. It holds the 33 element sets
//! of `SGP4-VER.TLE` at every time Vallado's verification driver prints
//! (each line of `tcppver.out`, including the stop time where the last step
//! passes it) and at 0, 120, 360, 720, 1080 and 1440 minutes (724 rows, 21
//! of them error codes), the same sets far from epoch (417 rows, 335 error
//! codes), the ISS at split Julian dates, a drag-free ISS element set far
//! from epoch, and the ISS and 28350 element sets with small B* values far
//! from epoch.
//!
//! Every row is compared exactly: each state component with `to_bits`, and
//! each error code as the code. The pinned states cover the near-Earth model
//! with full and simplified drag (perigee below 220 km), the deep-space model
//! without resonance, and the 12-hour (`irez = 2`) and 24-hour (`irez = 1`)
//! resonance integrators. Far from epoch, 88 rows whose code is 1 raise
//! overflow in the C++ (16 of them also invalid); the mean eccentricity is
//! finite and out of range there, so code 1 is the defined result.
//!
//! The one place the crate does not return the reference's value is a state
//! the C++ computes as NaN with error code 0, a defective reference result:
//! where the highest power of the time in its drag terms overflows and it
//! multiplies a drag coefficient by infinity, raising the overflow and
//! invalid exceptions (recorded per row as `fp_exceptions`). Those rows are
//! the drag-free ISS at 1e100 minutes and beyond either way, named in
//! `drag_free_iss_far_times_match_vallado_cpp_bits`, and the 18 small-B*
//! rows named in `small_drag_far_times_match_vallado_cpp_bits`; both pin the
//! crate's results there as regression locks. Any other NaN reference row
//! fails the tests.

use sidereon_core::astro::sgp4::{
    propagate_elements, ElementSet, Error, JulianDate, MinutesSinceEpoch, OpsMode, Prediction,
    Satellite,
};
use sidereon_core::astro::tle;
use sidereon_core::astro::tle::TlePolicy;

/// Read a verification-set TLE as Vallado's `twoline2rv` does. The set's
/// element sets 33333, 33334 and 33335 carry checksum digits that disagree
/// with their lines, which the reference reader ignores, so they are read
/// under the lenient policy rather than the strict default.
fn vallado_satellite(line1: &str, line2: &str, opsmode: OpsMode) -> Satellite {
    Satellite::from_tle_with_policy(line1, line2, opsmode, TlePolicy::Lenient)
        .expect("verification TLE initializes")
        .0
}

fn hex_to_f64(s: &str) -> f64 {
    let (neg, rest) = if let Some(r) = s.strip_prefix("-0x") {
        (true, r)
    } else if let Some(r) = s.strip_prefix("0x") {
        (false, r)
    } else {
        panic!("bad hex float: {s}");
    };
    let (mant_str, exp_str) = rest.split_once('p').unwrap();
    let (int_part, frac_part) = mant_str.split_once('.').unwrap();
    let exp: i32 = exp_str.parse().unwrap();
    let full = format!("{int_part}{frac_part}");
    let mant = u64::from_str_radix(&full, 16).unwrap();
    let frac_bits = frac_part.len() as i32 * 4;
    // Scale in steps of at most 2^-1000: `powi` of an exponent below -1022
    // goes through an overflowed reciprocal and gives zero.
    let mut val = mant as f64;
    let mut scale = exp - frac_bits;
    while scale < -1000 {
        val *= simba::scalar::ComplexField::powi(
            sidereon_core::astro::math::portable::Portable(2.0),
            -1000,
        )
        .0;
        scale += 1000;
    }
    val *= simba::scalar::ComplexField::powi(
        sidereon_core::astro::math::portable::Portable(2.0),
        scale,
    )
    .0;
    if neg {
        -val
    } else {
        val
    }
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    // Order the bit patterns monotonically so the distance across zero counts.
    let key = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    (key(a) as i128 - key(b) as i128).unsigned_abs() as u64
}

const LABELS: [&str; 6] = ["px", "py", "pz", "vx", "vy", "vz"];

fn components(prediction: &Prediction) -> [f64; 6] {
    [
        prediction.position[0],
        prediction.position[1],
        prediction.position[2],
        prediction.velocity[0],
        prediction.velocity[1],
        prediction.velocity[2],
    ]
}

/// The orbit class of a verification set, as the reference initialises it.
fn orbit_class(sat: &serde_json::Value) -> &'static str {
    match (
        sat["irez"].as_i64().unwrap(),
        sat["method"].as_str().unwrap(),
        sat["isimp"].as_i64().unwrap(),
    ) {
        (1, _, _) => "24-hour resonance",
        (2, _, _) => "12-hour resonance",
        (_, "d", _) => "deep space",
        (_, _, 1) => "near Earth, simplified drag",
        _ => "near Earth",
    }
}

/// Tally of one set of rows against the reference.
#[derive(Default)]
struct Tally {
    /// Error-free states matched bit for bit, by orbit class.
    exact: std::collections::BTreeMap<&'static str, usize>,
    /// Error codes matched.
    errors: usize,
    failures: Vec<String>,
}

impl Tally {
    fn check(
        &mut self,
        class: &'static str,
        what: &str,
        result: Result<Prediction, Error>,
        row: &serde_json::Value,
    ) {
        if let Some(code) = row.get("error") {
            let code = code.as_i64().unwrap();
            if matches!(&result, Err(Error::Sgp4 { code: ours }) if i64::from(*ours) == code) {
                self.errors += 1;
            } else {
                self.failures
                    .push(format!("{what}: reference error {code}, got {result:?}"));
            }
            return;
        }
        if row.get("non_finite").is_some() {
            self.failures.push(format!(
                "{what}: the reference state is not finite and no test names this row, \
                 got {result:?}"
            ));
            return;
        }
        let Ok(prediction) = &result else {
            self.failures
                .push(format!("{what}: the reference propagates, got {result:?}"));
            return;
        };
        let actual = components(prediction);
        let mut exact = true;
        for (i, label) in LABELS.iter().enumerate() {
            let want = hex_to_f64(row[*label].as_str().unwrap());
            if actual[i].to_bits() != want.to_bits() {
                exact = false;
                self.failures.push(format!(
                    "{what} {label}: {:e} vs the reference {want:e}, {} ulp",
                    actual[i],
                    ulp_distance(actual[i], want)
                ));
            }
        }
        if exact {
            *self.exact.entry(class).or_default() += 1;
        }
    }

    fn exact_total(&self) -> usize {
        self.exact.values().sum()
    }

    fn finish(&self, label: &str) {
        eprintln!(
            "{label}: {} states bit-identical {:?}; {} error codes",
            self.exact_total(),
            self.exact,
            self.errors,
        );
        assert!(
            self.failures.is_empty(),
            "{} disagreements:\n{}",
            self.failures.len(),
            self.failures.join("\n")
        );
    }
}

fn fixture() -> serde_json::Value {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("sgp4_verification.json")).unwrap();
    assert_eq!(data["sgp4_version"], "2.22");
    assert_eq!(
        data["build_flags"],
        "-O2 -ffp-contract=off -fno-fast-math -include portable-math/math.h"
    );
    data
}

fn check_satellites(key: &str) -> Tally {
    let data = fixture();
    let xpdotp = 1440.0 / (2.0 * std::f64::consts::PI);
    let nddot_denom = xpdotp * 1440.0 * 1440.0;
    let mut tally = Tally::default();
    for sat in data["satellites"].as_array().unwrap() {
        let line1 = sat["line1"].as_str().unwrap();
        let line2 = sat["line2"].as_str().unwrap();
        let norad = sat["norad"].as_str().unwrap();
        let parsed = tle::parse_with_policy(line1, line2, TlePolicy::Lenient)
            .expect("verification TLE parses")
            .elements;
        assert_eq!(
            parsed.bstar.to_bits(),
            hex_to_f64(sat["bstar"].as_str().unwrap()).to_bits(),
            "{norad} bstar decode"
        );
        assert_eq!(
            (parsed.mean_motion_double_dot / nddot_denom).to_bits(),
            hex_to_f64(sat["nddot"].as_str().unwrap()).to_bits(),
            "{norad} nddot decode"
        );
        let satellite = vallado_satellite(line1, line2, OpsMode::Improved);
        let class = orbit_class(sat);
        for row in sat[key].as_array().unwrap() {
            let tsince = row["tsince"].as_f64().unwrap();
            let what = format!("{norad} t={tsince:e}");
            tally.check(
                class,
                &what,
                satellite.propagate(MinutesSinceEpoch(tsince)),
                row,
            );
        }
    }
    tally
}

fn counts(tally: &Tally) -> Vec<(&'static str, usize)> {
    tally.exact.iter().map(|(k, v)| (*k, *v)).collect()
}

/// Every verification-set row: 703 states bit for bit and 21 error codes.
/// The rows cover each line of the reference's `tcppver.out`, including
/// 04632 at -4896 minutes, 23333 at 1600 minutes and 26900 at 9400 minutes,
/// stop times the driver's steps pass without landing on.
#[test]
fn verification_set_matches_vallado_cpp_bits() {
    let data = fixture();
    for (norad, stop) in [("04632", -4896.0), ("23333", 1600.0), ("26900", 9400.0)] {
        let sat = data["satellites"]
            .as_array()
            .unwrap()
            .iter()
            .find(|sat| sat["norad"] == norad)
            .unwrap();
        assert_eq!(sat["verification_grid"][1].as_f64(), Some(stop));
        let rows = sat["propagations"].as_array().unwrap();
        assert!(
            rows.iter()
                .any(|row| row["tsince"].as_f64() == Some(stop) && row.get("error").is_none()),
            "{norad} has no state at its stop time {stop}"
        );
    }
    let tally = check_satellites("propagations");
    tally.finish("verification set");
    assert_eq!((tally.exact_total(), tally.errors), (703, 21));
    assert_eq!(
        counts(&tally),
        [
            ("12-hour resonance", 125),
            ("24-hour resonance", 178),
            ("deep space", 235),
            ("near Earth", 86),
            ("near Earth, simplified drag", 79),
        ]
    );
}

/// Far from epoch the reference still propagates or returns its own error
/// code, and so must this crate: 82 states bit for bit and 335 error codes.
#[test]
fn far_times_match_vallado_cpp_bits() {
    let tally = check_satellites("far_times");
    tally.finish("far times");
    assert_eq!((tally.exact_total(), tally.errors), (82, 335));
    assert_eq!(
        counts(&tally),
        [
            ("12-hour resonance", 15),
            ("24-hour resonance", 33),
            ("deep space", 18),
            ("near Earth", 15),
            ("near Earth, simplified drag", 1),
        ]
    );
}

/// The drag-free ISS states where the reference returns NaN, as the bits of
/// `[px, py, pz, vx, vy, vz]`: a regression lock of this crate's output.
///
/// Derivation. With B* = 0 every drag coefficient of Vallado's SGP4 is zero:
/// `cc1 = bstar * cc2`; `nodecf` and `t2cof` are multiples of `cc1`; `d2`,
/// `d3`, `d4` and `t3cof`, `t4cof`, `t5cof` are built from `cc1`; `omgcof`
/// and `xmcof` are multiples of `bstar`. So every drag term is zero, the mean
/// semi-major axis and eccentricity keep their epoch values, and the state is
/// finite. At these times `t^4` (from about 1.2e77 minutes) or also `t^2` and
/// `t^3` (from about 1.3e154 minutes) overflow, and the C++ forms `0 * inf`
/// in `tempa`, `templ` and `nodem`: it raises invalid and overflow and
/// returns code 0 with a NaN state, a non-finite intermediate. The crate
/// evaluates the drag terms there from `cc1 * t`, which is zero, so they are
/// zero, and otherwise performs the reference's operations (see
/// [`SMALL_DRAG_LOCK`]).
///
/// No reference computes these states, and exact arithmetic does not bound
/// them: `mdot * t` is about 6.8e98 rad at 1e100 minutes, where one rounding
/// step is about 1e83 rad, so the angles are those of the binary64
/// evaluation, not of the exact orbit. The bits below are the crate's output,
/// locked so any change to it is seen.
const DRAG_FREE_ISS_LOCK: [(f64, [u64; 6]); 6] = [
    (
        1.0e100,
        [
            0x40b3ad43c44897cb,
            0x40b1827c21214696,
            0xc087ea77e67c3820,
            0xc00d70c213bb6235,
            0x40090d5b1327c962,
            0xc017cdf1b6d8f189,
        ],
    ),
    (
        1.0e300,
        [
            0xc0a26bb0da7c1a97,
            0x40b48712ce352d20,
            0xc0ac031851b4be04,
            0xc018f81ea2c4a264,
            0x3fccf846d15b871d,
            0x4011c45ea404b306,
        ],
    ),
    (
        f64::MAX,
        [
            0x4096dc74736a3626,
            0xc0b45a9b11c4560d,
            0x40afe381f08175a1,
            0x401a1b7ac1efa485,
            0xbff30358e5ddc55c,
            0xc00ecce3d9e38369,
        ],
    ),
    (
        -1.0e100,
        [
            0x40b3b72c596d459e,
            0xc0b177e0b91c9c9a,
            0x408758cd7c40bc00,
            0x400d5e9a51a4942a,
            0x400920b2306dc2b4,
            0xc017d0f21eb13d66,
        ],
    ),
    (
        -1.0e300,
        [
            0xc0a2826f352ddff6,
            0xc0b48174e6d066cf,
            0x40abe6a9e1bb1beb,
            0x4018fc11a12742ca,
            0x3fcc07fe94f7ba7a,
            0x4011cefc58970de2,
        ],
    ),
    (
        -f64::MAX,
        [
            0x4096b1213481c942,
            0x40b45f34535ff70a,
            0xc0affd683b935d42,
            0xc01a1475b7baf345,
            0xbff31780a8010258,
            0xc00eb7f178aeec7c,
        ],
    ),
];

/// The ISS element set with B* = 0 far from epoch: 12 states bit for bit
/// with the reference. At +-1e100, +-1e300 and +-f64::MAX minutes the
/// reference returns code 0 with a NaN state after raising the invalid and
/// overflow exceptions, a defective result (see [`DRAG_FREE_ISS_LOCK`]);
/// there this crate returns a finite state, pinned as a regression lock.
#[test]
fn drag_free_iss_far_times_match_vallado_cpp_bits() {
    let data = fixture();
    let set = &data["drag_free_iss"];
    let satellite = Satellite::from_tle(
        set["line1"].as_str().unwrap(),
        set["line2"].as_str().unwrap(),
    )
    .unwrap();
    let mut tally = Tally::default();
    let mut locked = Vec::new();
    for row in set["far_times"].as_array().unwrap() {
        let tsince = row["tsince"].as_f64().unwrap();
        let what = format!("drag-free 25544 t={tsince:e}");
        let result = satellite.propagate(MinutesSinceEpoch(tsince));
        if row.get("non_finite").is_none() {
            tally.check("near Earth", &what, result, row);
            continue;
        }
        assert_eq!(
            row["fp_exceptions"],
            serde_json::json!(["invalid", "overflow"]),
            "{what}"
        );
        let (_, want) = DRAG_FREE_ISS_LOCK
            .iter()
            .find(|(t, _)| t.to_bits() == tsince.to_bits())
            .unwrap_or_else(|| panic!("{what}: a NaN reference row without a lock"));
        match &result {
            Ok(prediction) => {
                let actual = components(prediction).map(f64::to_bits);
                if actual != *want {
                    let hex = |bits: &[u64; 6]| {
                        bits.iter()
                            .map(|b| format!("{b:#018x}"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    };
                    tally.failures.push(format!(
                        "{what}: [{}] vs the lock [{}]",
                        hex(&actual),
                        hex(want)
                    ));
                }
            }
            Err(error) => tally.failures.push(format!("{what}: {error:?}")),
        }
        locked.push(tsince);
    }
    tally.finish("drag-free ISS");
    assert_eq!((tally.exact_total(), tally.errors), (12, 0));
    assert_eq!(locked.len(), DRAG_FREE_ISS_LOCK.len());
}

/// This crate's result at a row where the reference returns code 0 with a
/// NaN state.
#[derive(Debug, PartialEq)]
enum Locked {
    /// A state, as the bits of `[px, py, pz, vx, vy, vz]`.
    State([u64; 6]),
    /// An SGP4 error code.
    Code(i32),
    /// `Error::NonFiniteOutput`.
    NonFinite,
}

impl Locked {
    fn of(result: &Result<Prediction, Error>) -> Option<Self> {
        match result {
            Ok(prediction) => Some(Self::State(components(prediction).map(f64::to_bits))),
            Err(Error::Sgp4 { code }) => Some(Self::Code(*code)),
            Err(Error::NonFiniteOutput { .. }) => Some(Self::NonFinite),
            Err(_) => None,
        }
    }

    fn literal(&self) -> String {
        match self {
            Self::State(bits) => format!(
                "Locked::State([{}])",
                bits.iter()
                    .map(|b| format!("{b:#018x}"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::Code(code) => format!("Locked::Code({code})"),
            Self::NonFinite => "Locked::NonFinite".to_owned(),
        }
    }
}

/// The small-B* rows where the reference returns NaN: catalog number, B*,
/// minutes since epoch and this crate's result, a regression lock.
///
/// Derivation. Each drag coefficient of Vallado's SGP4 is a power of `cc1 =
/// bstar * cc2` times a factor that does not depend on B*: `nodecf` and
/// `t2cof` are multiples of `cc1`, `d2` and `t3cof` of `cc1^2`, `d3` and
/// `t4cof` of `cc1^3`, `d4` and `t5cof` of `cc1^4`. A small B* makes the
/// higher coefficients underflow: with B* = 1e-77 the C++'s `d4` (2.2e-321)
/// and `t5cof` are subnormal, with 1e-100 `t4cof` (6.1e-311) is subnormal and
/// `d4` and `t5cof` are zero, and with 1e-105 `d3`, `d4`, `t4cof` and `t5cof`
/// are zero. At these times the highest power of the time in the drag terms
/// (`t^4`, or `t^2` for 28350's simplified drag) overflows, and the C++
/// multiplies each such coefficient by infinity. It raises overflow and
/// invalid (recorded per row) and returns code 0 with a NaN state, a
/// non-finite intermediate.
///
/// There the crate evaluates every drag term from `cc1 * t` and the factor:
/// `d4 * t^4` as `(d4 / cc1^4) * (cc1 * t)^4`, and the mean-anomaly drag
/// `no_unkozai * templ` as `(no_unkozai * templ / t) * t`. In exact arithmetic
/// these are the C++'s terms for its `cc1`. No factor underflows, and a
/// partial product overflows only where its term exceeds the binary64 range.
/// Each term is a product of `cc1 * t`, `t` and a factor, so its relative
/// rounding error is a few units in the last place, as is that of each C++
/// coefficient from its own expression. A coefficient the C++ zeroes is not
/// dropped: with B* = 8e-159 at 1.3e154 minutes its `d2` and `t3cof` are zero,
/// while `d2 * t^2` is about 3 rounding steps of `tempa` and `t3cof * t^3`,
/// about 4.6e138 minutes, moves the mean anomaly (8.8e152 rad) by about 1.7
/// of its rounding steps, so keeping those terms zero gives a different
/// point of the orbit. The remaining operations are the C++'s. As for the
/// drag-free ISS, the angles are those of the binary64 evaluation (one
/// rounding of `mdot * t` is about 1e83 rad at 1e100 minutes), so exact
/// arithmetic does not bound the states.
///
/// Two outcomes are not states. With B* = 1e-77 at 1e80 minutes either way
/// the drag terms shrink the mean semi-major axis to 0.45 Earth radii
/// forward and 0.76 back (`tempa` is 0.65 and 0.84), so the result is
/// SGP4's decay code 6. With B* = 1e-304 at -`f64::MAX` minutes, `cc1 * t` is
/// -0.35 and the drag term of the mean anomaly is about -1.7e311 rad, beyond
/// the binary64 range, so the state has no binary64 value and the result is
/// `NonFiniteOutput`. With B* = 1.41e-305 there, `templ` (about -8.7e308
/// minutes) is beyond the range but the mean anomaly (about -7.1e307 rad) is
/// not, and the state is finite.
const SMALL_DRAG_LOCK: &[(&str, f64, f64, Locked)] = &[
    (
        "25544",
        1e-77,
        1e78,
        Locked::State([
            0x40a8748f7e23c079,
            0x40b14ec3a3c74529,
            0xc0afd60d6f4df27e,
            0xc0097bb85890ff35,
            0x4017314fe3d7af8e,
            0x400eeb7984df8360,
        ]),
    ),
    (
        "25544",
        1e-77,
        -1e78,
        Locked::State([
            0x40b83e1bc5c9f570,
            0xc097aabb4c91b958,
            0xc0a1f541abb419b9,
            0xbfe641c5865eadef,
            0x40157b633d135fbc,
            0xc015af8b1eae732a,
        ]),
    ),
    ("25544", 1e-77, 1e80, Locked::Code(6)),
    ("25544", 1e-77, -1e80, Locked::Code(6)),
    (
        "25544",
        1e-100,
        1e80,
        Locked::State([
            0x40b08e3a47716164,
            0xc0b2e7661a662eb6,
            0xc0a0d88cd7d90401,
            0x4013f20661214f85,
            0x3ffeba0a09cf3fea,
            0x4015fda33a08e3a1,
        ]),
    ),
    (
        "25544",
        1e-100,
        1e100,
        Locked::State([
            0x40a757c259ac529f,
            0xc0ad63698e7611c7,
            0xc0b2be0e63457218,
            0x400d29eb5cc3a4c0,
            0x4018d792ee38e7ed,
            0xc004cd30616002ae,
        ]),
    ),
    (
        "25544",
        1e-100,
        -1e100,
        Locked::State([
            0xc0b9c9e453db0142,
            0xc0927ddfafb9e736,
            0xc0901f886e5a56d0,
            0x3ffbd3a6ad59aa42,
            0xc0124e2bf8a4acdc,
            0xc01798c8f475ab41,
        ]),
    ),
    (
        "25544",
        -1e-100,
        1e100,
        Locked::State([
            0xc0b9cce5360acc90,
            0x40924542cd2bf6ef,
            0x408faea4f1135f05,
            0xbffba210d8ff442b,
            0xc012520c74caf0e0,
            0xc0179cd13c787fd2,
        ]),
    ),
    (
        "25544",
        1e-105,
        1e100,
        Locked::State([
            0x40939b2a890fcab8,
            0xc0b06b46802df6e3,
            0x40b42a0a3485ef73,
            0x401a4b098fa703ff,
            0x400d96758d595a52,
            0x3ff694d11d970094,
        ]),
    ),
    (
        "25544",
        1e-105,
        -1e100,
        Locked::State([
            0xc0b2fc862651c0ca,
            0xc090482d60c0ba6a,
            0x40b20064fbdcdfcc,
            0x40104fc51e6c0756,
            0xc0170f5409bfb93a,
            0x4007f1dcdb5d5cb9,
        ]),
    ),
    (
        "25544",
        8e-159,
        1.3e154,
        Locked::State([
            0xc0b61cf3720301d1,
            0x409f890d022b1da5,
            0xc0a8a9de443d663c,
            0xc010c5634779ea2a,
            0xc010d297b6aeaca8,
            0x40135bae8a114f75,
        ]),
    ),
    (
        "25544",
        8e-159,
        -1.3e154,
        Locked::State([
            0xc0add7ceca05b1be,
            0xc0b0188c51cb51a1,
            0xc0adb69916f6019b,
            0x401894651d583780,
            0xbffd1c0383d2971b,
            0xc010cfe9434e7ae1,
        ]),
    ),
    (
        "25544",
        1e-170,
        1e160,
        Locked::State([
            0xc0aebc93f4d5bb50,
            0x40b591c0a46be9ba,
            0xc063575d76079bb2,
            0xc00f9e2171f87e4a,
            0xc0053e2f8df202ae,
            0x40180ebd1b5a46eb,
        ]),
    ),
    (
        "25544",
        1e-170,
        -1e160,
        Locked::State([
            0x40b1aca9be4f5c1c,
            0x40b1d9bbdc23e4fd,
            0xc0a0faf75bc1d19b,
            0xc01379024d2de3f1,
            0x4001b91afa6895fb,
            0xc015f2d83fa47d74,
        ]),
    ),
    (
        "25544",
        1.41e-305,
        -f64::MAX,
        Locked::State([
            0x4106709a8da6af04,
            0x41115bfcd6da4f21,
            0xc0d02d5d1f9ce6e3,
            0xbfe16855fd780cde,
            0x3fd97e3b88617a35,
            0x3feb223e0a17c4cd,
        ]),
    ),
    ("25544", 1e-304, -f64::MAX, Locked::NonFinite),
    (
        "28350",
        1e-170,
        1e160,
        Locked::State([
            0x40aa4a420f953a19,
            0xc0b1fd16c449b603,
            0xc0a8d4835775cf4a,
            0x3ff1445ff1da87db,
            0x4013b50cf0c3f859,
            0xc017db2d3a2106f4,
        ]),
    ),
    (
        "28350",
        1e-170,
        -1e160,
        Locked::State([
            0xc0a3dff2db68c078,
            0xc093af9a20b741d6,
            0x40b6dbcf916ca5ca,
            0x3ffccfe45bab1b59,
            0xc01e50b2e2d69f07,
            0xbfea9fe027a9a7de,
        ]),
    ),
];

/// Element sets with B* replaced by small values, far from epoch: 18 states
/// bit for bit with the reference at 0 and 1440 minutes, and the 18 rows
/// where the reference returns NaN because a power of the time overflows,
/// pinned by [`SMALL_DRAG_LOCK`].
#[test]
fn small_drag_far_times_match_vallado_cpp_bits() {
    let data = fixture();
    let mut tally = Tally::default();
    let mut locked = 0;
    for set in data["small_drag"].as_array().unwrap() {
        let (line1, line2) = (
            set["line1"].as_str().unwrap(),
            set["line2"].as_str().unwrap(),
        );
        let norad = &line1[2..7];
        let bstar = hex_to_f64(set["bstar"].as_str().unwrap());
        let mut elements = tle::parse(line1, line2)
            .unwrap()
            .elements
            .to_element_set()
            .unwrap();
        elements.bstar = bstar;
        let satellite = Satellite::from_elements(&elements).unwrap();
        for row in set["propagations"].as_array().unwrap() {
            let tsince = row["tsince"].as_f64().unwrap();
            let what = format!("{norad} B*={bstar:e} t={tsince:e}");
            let result = satellite.propagate(MinutesSinceEpoch(tsince));
            if row.get("non_finite").is_none() {
                tally.check("near Earth", &what, result, row);
                continue;
            }
            assert!(
                row["fp_exceptions"]
                    .as_array()
                    .unwrap()
                    .contains(&serde_json::json!("overflow")),
                "{what}"
            );
            locked += 1;
            let actual = Locked::of(&result);
            let want = SMALL_DRAG_LOCK.iter().find(|(n, b, t, _)| {
                *n == norad && b.to_bits() == bstar.to_bits() && t.to_bits() == tsince.to_bits()
            });
            if actual.as_ref() != want.map(|(.., lock)| lock) {
                tally.failures.push(format!(
                    "{what}: (\"{norad}\", {bstar:e}, {tsince:e}, {}) vs the lock {}",
                    actual.map_or_else(|| format!("{result:?}"), |a| a.literal()),
                    want.map_or_else(|| "missing".to_owned(), |(.., lock)| lock.literal())
                ));
            }
        }
    }
    tally.finish("small drag");
    assert_eq!((tally.exact_total(), tally.errors), (18, 0));
    assert_eq!(locked, SMALL_DRAG_LOCK.len());
}

/// The ISS at split Julian dates, against the reference's `sgp4(jd, fr)`.
#[test]
fn split_julian_dates_match_vallado_cpp_bits() {
    let data = fixture();
    let satellite = Satellite::from_tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    .unwrap();
    let mut tally = Tally::default();
    for row in data["iss_split_jd_tests"].as_array().unwrap() {
        let jd = JulianDate(
            row["jd_whole"].as_f64().unwrap(),
            row["jd_fraction"].as_f64().unwrap(),
        );
        tally.check(
            "near Earth",
            row["label"].as_str().unwrap(),
            satellite.propagate_jd(jd),
            row,
        );
    }
    tally.finish("ISS split Julian dates");
    assert_eq!(tally.exact_total(), 4);
}

#[test]
fn iss_basic_propagation() {
    let sat = Satellite::from_tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    .unwrap();

    let pred = sat.propagate(MinutesSinceEpoch(0.0)).unwrap();

    // Position should be in the right ballpark (LEO, ~6700-7000 km from center)
    #[allow(clippy::disallowed_methods)] // literal exponents
    let r = (pred.position[0].powi(2) + pred.position[1].powi(2) + pred.position[2].powi(2)).sqrt();
    assert!(
        (6500.0..=7200.0).contains(&r),
        "ISS radius {r} km outside LEO range"
    );
}

#[test]
fn julian_date_propagation() {
    let sat = Satellite::from_tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    .unwrap();

    // 2018-07-04 00:00:00 UTC = JD 2458303.5
    let pred = sat.propagate_jd(JulianDate(2458303.0, 0.5)).unwrap();

    #[allow(clippy::disallowed_methods)] // literal exponents
    let r = (pred.position[0].powi(2) + pred.position[1].powi(2) + pred.position[2].powi(2)).sqrt();
    assert!(
        (6500.0..=7200.0).contains(&r),
        "ISS radius {r} km outside LEO range"
    );
}

#[test]
fn invalid_tle_rejected() {
    assert!(Satellite::from_tle("garbage", "data").is_err());
    assert!(Satellite::from_tle("1 short", "2 short").is_err());
}

/// Verifies that `Satellite::from_elements` (the pre-parsed-elements path
/// added in 0.6.1) produces *bit-identical* propagation results to
/// `Satellite::from_tle` (the TLE-string path) for the entire 33-satellite
/// Vallado verification corpus. This locks down equivalence of the two
/// public constructors.
#[test]
fn from_elements_matches_from_tle_bit_exact() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("sgp4_verification.json")).unwrap();

    // The fixture's element bit-patterns are stored in *radians* (the SGP4
    // internal-units form), but `ElementSet` takes degrees. We can't recover
    // the exact deg → rad inputs from the radian bits without precision loss.
    // Instead, parse the same TLE strings the fixture uses, then independently
    // build an `ElementSet` directly from the TLE line slices and compare
    // outputs to the from_tle path.
    let mut total_checks = 0;
    let mut mismatches = Vec::new();

    for sat in data["satellites"].as_array().unwrap() {
        let line1 = sat["line1"].as_str().unwrap();
        let line2 = sat["line2"].as_str().unwrap();
        let norad = sat["norad"].as_str().unwrap();

        let from_tle = vallado_satellite(line1, line2, OpsMode::Improved);

        // Build the ElementSet by parsing the TLE the same way sidereon does
        // (Elixir-side string slicing into rev/day², rev/day³, deg, etc.).
        // Lenient for the verification set's checksum mismatches (see
        // `vallado_satellite`).
        let epoch = tle::parse_with_policy(line1, line2, TlePolicy::Lenient)
            .unwrap()
            .elements
            .to_element_set()
            .expect("valid TLE bridge")
            .epoch;
        let mean_motion_dot: f64 = line1[33..43].trim().parse().unwrap();
        let nddot_str = format!("{}.{}", &line1[44..45], &line1[45..50]);
        let nddot_mantissa: f64 = nddot_str.trim().parse().unwrap_or(0.0);
        let nexp: i32 = line1[50..52].trim().parse().unwrap_or(0);
        let mean_motion_double_dot = nddot_mantissa
            * simba::scalar::ComplexField::powi(
                sidereon_core::astro::math::portable::Portable(10.0),
                nexp,
            )
            .0;
        let bstar_str = format!("{}.{}", &line1[53..54], &line1[54..59]);
        let bstar_mantissa: f64 = bstar_str.trim().parse().unwrap_or(0.0);
        let ibexp: i32 = line1[59..61].trim().parse().unwrap_or(0);
        let bstar = bstar_mantissa
            * simba::scalar::ComplexField::powi(
                sidereon_core::astro::math::portable::Portable(10.0),
                ibexp,
            )
            .0;

        let inclination_deg: f64 = line2[8..16].trim().parse().unwrap();
        let right_ascension_deg: f64 = line2[17..25].trim().parse().unwrap();
        let ecco_str = format!("0.{}", line2[26..33].replace(' ', "0"));
        let eccentricity: f64 = ecco_str.parse().unwrap();
        let argument_of_perigee_deg: f64 = line2[34..42].trim().parse().unwrap();
        let mean_anomaly_deg: f64 = line2[43..51].trim().parse().unwrap();
        let mean_motion_rev_per_day: f64 = line2[52..63].trim().parse().unwrap();

        let elements = ElementSet {
            epoch,
            bstar,
            mean_motion_dot: Some(mean_motion_dot),
            mean_motion_double_dot: Some(mean_motion_double_dot),
            eccentricity,
            argument_of_perigee_deg,
            inclination_deg,
            mean_anomaly_deg,
            mean_motion_rev_per_day,
            right_ascension_deg,
            catalog_number: None,
            omm_epoch_days: None,
        };

        let from_elem = Satellite::from_elements(&elements).unwrap();

        for prop in sat["propagations"].as_array().unwrap() {
            if prop.get("error").is_some() {
                continue;
            }
            let tsince = prop["tsince"].as_f64().unwrap();
            let pa = match from_tle.propagate(MinutesSinceEpoch(tsince)) {
                Ok(p) => p,
                Err(_) => continue,
            };
            let pb = match from_elem.propagate(MinutesSinceEpoch(tsince)) {
                Ok(p) => p,
                Err(_) => continue,
            };
            // Also exercise the one-shot propagate_elements free function.
            let pc = propagate_elements(&elements, MinutesSinceEpoch(tsince)).unwrap();

            for i in 0..3 {
                total_checks += 1;
                if pa.position[i].to_bits() != pb.position[i].to_bits()
                    || pa.position[i].to_bits() != pc.position[i].to_bits()
                {
                    mismatches.push(format!(
                        "{norad} t={tsince} pos[{i}] tle={:?} elem={:?} oneshot={:?}",
                        pa.position[i], pb.position[i], pc.position[i]
                    ));
                }
                if pa.velocity[i].to_bits() != pb.velocity[i].to_bits()
                    || pa.velocity[i].to_bits() != pc.velocity[i].to_bits()
                {
                    mismatches.push(format!(
                        "{norad} t={tsince} vel[{i}] tle={:?} elem={:?} oneshot={:?}",
                        pa.velocity[i], pb.velocity[i], pc.velocity[i]
                    ));
                }
            }
        }
    }

    assert!(
        mismatches.is_empty(),
        "{}/{} mismatches between from_tle and from_elements:\n{}",
        mismatches.len(),
        total_checks * 2,
        mismatches
            .iter()
            .take(20)
            .cloned()
            .collect::<Vec<_>>()
            .join("\n")
    );
}

/// Sanity check that AFSPC and Improved opsmodes produce *different* results
/// for at least some satellites. The two modes are not bit-equivalent - if
/// they ever produce identical output across the entire fixture, our opsmode
/// plumbing is broken (likely passing the same char in both branches).
#[test]
fn opsmode_afspc_differs_from_improved_for_some_sats() {
    let data: serde_json::Value =
        serde_json::from_str(include_str!("sgp4_verification.json")).unwrap();

    let mut any_diff = false;
    for sat in data["satellites"].as_array().unwrap() {
        let line1 = sat["line1"].as_str().unwrap();
        let line2 = sat["line2"].as_str().unwrap();
        let imp = vallado_satellite(line1, line2, OpsMode::Improved);
        let afspc = vallado_satellite(line1, line2, OpsMode::Afspc);

        for prop in sat["propagations"].as_array().unwrap() {
            if prop.get("error").is_some() {
                continue;
            }
            let tsince = prop["tsince"].as_f64().unwrap();
            let pi = imp.propagate(MinutesSinceEpoch(tsince));
            let pa = afspc.propagate(MinutesSinceEpoch(tsince));
            if let (Ok(i), Ok(a)) = (pi, pa) {
                if i.position[0].to_bits() != a.position[0].to_bits()
                    || i.position[1].to_bits() != a.position[1].to_bits()
                    || i.position[2].to_bits() != a.position[2].to_bits()
                {
                    any_diff = true;
                    break;
                }
            }
        }
        if any_diff {
            break;
        }
    }
    assert!(any_diff, "AFSPC and Improved produced identical output for ALL fixture rows - opsmode plumbing is broken");
}

#[test]
fn epoch_jd_accessor() {
    let sat = Satellite::from_tle(
        "1 25544U 98067A   18184.80969102  .00001614  00000-0  31745-4 0  9993",
        "2 25544  51.6414 295.8524 0003435 262.6267 204.2868 15.54005638121106",
    )
    .unwrap();
    let epoch = sat.epoch_jd();
    // TLE epoch field 184.80969102 → 2018 day-of-year 184.80969 = 2018-07-03
    // 19:25 UTC ≈ JD 2458303.31.
    let total = epoch.0 + epoch.1;
    assert!(
        (2458303.0..=2458304.0).contains(&total),
        "epoch JD {total} outside expected range"
    );
}
