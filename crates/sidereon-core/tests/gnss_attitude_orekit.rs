//! Single-epoch and reused-provider GNSS attitudes in EME2000 against Orekit 13.1.10 and
//! Hipparchus 4.0.3. The fixture also supplies the trajectories for the
//! geometric laws' comparisons with the published formulas.

#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::attitude::gnss::{
    gnss_attitude, gnss_attitude_with_turn_timing, gps_iia_default_yaw_rate_rad_s, nominal_yaw,
    AttitudeMode, AttitudeSample, AttitudeTrajectory, GnssAttitude, GnssAttitudeError,
    GnssAttitudeEvaluation, GnssAttitudeLaw, GnssBlock, OrekitGnssAttitudeProvider, TurnTiming,
    BEIDOU2_ON_TO_YS_BETA_RAD, BEIDOU2_YS_TO_ON_BETA_RAD, BEIDOU3_CAST_IGSO_TURN,
    BEIDOU3_CAST_MEO_TURN, BEIDOU3_SECM_BETA0_RAD, GALILEO_FOC_TURN,
};
use std::f64::consts::{PI, TAU};
use std::path::PathBuf;

#[allow(dead_code)]
#[path = "../src/astro/math/fast_math.rs"]
mod fast_math;
#[allow(dead_code)]
#[path = "../src/astro/math/fast_math_exp.rs"]
mod fast_math_exp;

use fast_math::{atan, atan2, cos, linear_combination_2, sin};

fn fixture() -> Value {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/attitude/gnss_attitude_orekit.json");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {path:?}: {e}"));
    serde_json::from_str(&text).expect("fixture JSON")
}

fn f(v: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(v.as_str().expect("binary64 bits"), 16).unwrap())
}

fn wrap_pi(a: f64) -> f64 {
    let w = a - TAU * ((a + PI) / TAU).floor();
    if w <= -PI {
        w + TAU
    } else {
        w
    }
}

#[derive(Clone, Copy)]
struct Model {
    gm: f64,
    au: f64,
    obliquity: f64,
    sun_rate: f64,
}

/// A circular orbit
/// (`e = 0`, `u = u0 + n t`) or a Keplerian ellipse (mean anomaly
/// `u0 + n t`, argument of perigee `argp` from the node).
#[derive(Clone, Copy)]
struct Closed {
    model: Model,
    a: f64,
    n: f64,
    p: [f64; 3],
    q: [f64; 3],
    u0: f64,
    e: f64,
    argp: f64,
    lambda0: f64,
}

impl Closed {
    fn new(model: Model, case: &Value) -> Self {
        let orbit = &case["orbit"];
        let a = f(&orbit["a_m"]);
        let i = f(&orbit["inclination_rad"]);
        let raan = f(&orbit["raan_rad"]);
        Self {
            model,
            a,
            n: (model.gm / (a * a * a)).sqrt(),
            p: [cos(raan), sin(raan), 0.0],
            q: [-cos(i) * sin(raan), cos(i) * cos(raan), sin(i)],
            u0: f(&orbit["u0_rad"]),
            e: f(&orbit["e"]),
            argp: f(&orbit["argp_rad"]),
            lambda0: f(&case["sun_lambda0_rad"]),
        }
    }

    fn sample(&self, t: f64) -> AttitudeSample {
        self.state(t).0
    }

    fn state(&self, t: f64) -> (AttitudeSample, [f64; 3], [f64; 3]) {
        let combine = |a, u: [f64; 3], b, v: [f64; 3]| {
            std::array::from_fn(|i| linear_combination_2(a, u[i], b, v[i]))
        };
        let l = self.lambda0 + self.model.sun_rate * t;
        let (cl, sl) = (cos(l), sin(l));
        let (ce, se) = (cos(self.model.obliquity), sin(self.model.obliquity));
        let au = self.model.au;
        let sun_position_m = [au * cl, au * sl * ce, au * sl * se];
        let sun_velocity = [
            -au * self.model.sun_rate * sl,
            au * self.model.sun_rate * cl * ce,
            au * self.model.sun_rate * cl * se,
        ];
        if self.e == 0.0 {
            let u = self.u0 + self.n * t;
            let (cu, su) = (cos(u), sin(u));
            let av = self.a * self.n;
            let position_m = combine(self.a * cu, self.p, self.a * su, self.q);
            let sample = AttitudeSample {
                position_m,
                velocity_m_s: combine(-av * su, self.p, av * cu, self.q),
                sun_position_m,
            };
            return (
                sample,
                position_m.map(|x| (-self.n * self.n) * x),
                sun_velocity,
            );
        }
        let (e, gm) = (self.e, self.model.gm);
        let m = self.u0 + self.n * t;
        let mut ea = m + e * sin(m);
        for _ in 0..100 {
            let step = (ea - e * sin(ea) - m) / (1.0 - e * cos(ea));
            ea -= step;
            if step.abs() <= 1e-16 * ea.abs().max(1.0) {
                break;
            }
        }
        let nu = 2.0
            * atan2(
                (1.0 + e).sqrt() * sin(0.5 * ea),
                (1.0 - e).sqrt() * cos(0.5 * ea),
            );
        let u = self.argp + nu;
        let semi_latus = self.a * (1.0 - e * e);
        let radius = semi_latus / (1.0 + e * cos(nu));
        let h = (gm / semi_latus).sqrt();
        let (v_r, v_t) = (h * e * sin(nu), h * (1.0 + e * cos(nu)));
        let (cu, su) = (cos(u), sin(u));
        let e_r = combine(cu, self.p, su, self.q);
        let e_t = combine(-su, self.p, cu, self.q);
        let position_m = e_r.map(|x| radius * x);
        let sample = AttitudeSample {
            position_m,
            velocity_m_s: combine(v_r, e_r, v_t, e_t),
            sun_position_m,
        };
        let acceleration = position_m.map(|x| (-gm / (radius * radius * radius)) * x);
        (sample, acceleration, sun_velocity)
    }

    /// Orbital period.
    fn period(&self) -> f64 {
        TAU / self.n
    }
}

impl AttitudeTrajectory for Closed {
    fn sample(&self, t: f64) -> Option<AttitudeSample> {
        Some(self.sample(t))
    }

    fn derivatives(&self, t: f64) -> Option<([f64; 3], [f64; 3])> {
        let (_, acceleration, sun_velocity) = self.state(t);
        Some((acceleration, sun_velocity))
    }
}

fn law_for(block: &str, law: &Value) -> GnssAttitudeLaw {
    let parsed: GnssBlock = block.parse().expect("IGS block name");
    match law["law"].as_str().expect("law name") {
        "GpsIIA" => GnssAttitudeLaw::GpsIIA {
            yaw_rate_rad_s: f(&law["yaw_rate_rad_s"]),
            yaw_bias_rad: f(&law["yaw_bias_rad"]),
            shadow_limit_rad: f(&law["shadow_limit_rad"]),
        },
        "GpsIIR" => GnssAttitudeLaw::GpsIIR {
            yaw_rate_rad_s: f(&law["yaw_rate_rad_s"]),
        },
        "GpsIIF" => GnssAttitudeLaw::GpsIIF {
            yaw_rate_rad_s: f(&law["yaw_rate_rad_s"]),
            yaw_bias_rad: f(&law["yaw_bias_rad"]),
            shadow_limit_rad: f(&law["shadow_limit_rad"]),
        },
        "GlonassM" => GnssAttitudeLaw::GlonassM {
            yaw_rate_rad_s: f(&law["yaw_rate_rad_s"]),
            shadow_limit_rad: f(&law["shadow_limit_rad"]),
        },
        "GalileoIov" => {
            let block = GnssAttitudeLaw::for_block(parsed, None).unwrap();
            let GnssAttitudeLaw::GalileoIov {
                beta_x_rad,
                beta_y_rad,
            } = block
            else {
                panic!("expected an IOV law");
            };
            assert_eq!(beta_x_rad.to_bits(), f(&law["beta_x_rad"]).to_bits());
            assert_eq!(beta_y_rad.to_bits(), f(&law["beta_y_rad"]).to_bits());
            block
        }
        "GalileoFoc" => {
            let law = GnssAttitudeLaw::for_block(parsed, None).expect("FOC law");
            assert_eq!(law, GnssAttitudeLaw::CosineTurn(GALILEO_FOC_TURN));
            law
        }
        "Beidou3Cast" => {
            let law = GnssAttitudeLaw::for_block(parsed, None).expect("CAST law");
            assert!(
                law == GnssAttitudeLaw::CosineTurn(BEIDOU3_CAST_MEO_TURN)
                    || law == GnssAttitudeLaw::CosineTurn(BEIDOU3_CAST_IGSO_TURN)
            );
            law
        }
        "Beidou3Secm" => {
            let law = GnssAttitudeLaw::for_block(parsed, None).expect("SECM law");
            assert_eq!(
                law,
                GnssAttitudeLaw::FixedBetaYawSteering {
                    beta0_rad: BEIDOU3_SECM_BETA0_RAD
                }
            );
            law
        }
        "Beidou2" => {
            let law = GnssAttitudeLaw::for_block(parsed, None).expect("BeiDou-2 law");
            assert_eq!(
                law,
                GnssAttitudeLaw::BeidouOrbitNormalSwitch {
                    ys_to_on_beta_rad: BEIDOU2_YS_TO_ON_BETA_RAD,
                    on_to_ys_beta_rad: BEIDOU2_ON_TO_YS_BETA_RAD,
                }
            );
            law
        }
        "OrbitNormal" => GnssAttitudeLaw::OrbitNormal,
        other => panic!("unknown law {other}"),
    }
}

fn axis_error(a: [f64; 3], b: [f64; 3]) -> f64 {
    let d = [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
}

/// Body X and Y for a yaw angle: Z = -e_r, X . n = -sin(yaw), Y . n = -cos(yaw).
fn axes_for_yaw(sample: &AttitudeSample, yaw: f64) -> ([f64; 3], [f64; 3]) {
    let r = sample.position_m;
    let v = sample.velocity_m_s;
    let unit = |a: [f64; 3]| {
        let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
        [a[0] / n, a[1] / n, a[2] / n]
    };
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let e_r = unit(r);
    let n = unit(cross(r, v));
    let along = cross(n, e_r);
    let (s, c) = (libm::sin(yaw), libm::cos(yaw));
    (
        std::array::from_fn(|k| -s * n[k] + c * along[k]),
        std::array::from_fn(|k| -c * n[k] - s * along[k]),
    )
}

fn model(fixture: &Value) -> Model {
    let m = &fixture["model"];
    Model {
        gm: f(&m["gm_m3_s2"]),
        au: f(&m["au_m"]),
        obliquity: f(&m["obliquity_rad"]),
        sun_rate: f(&m["sun_rate_rad_s"]),
    }
}

fn bits<const N: usize>(row: &Value) -> [u64; N] {
    let row = row.as_array().expect("row");
    assert_eq!(row.len(), N);
    std::array::from_fn(|i| f(&row[i]).to_bits())
}

fn attitude_bits(yaw: f64, [x, y, z]: [[f64; 3]; 3]) -> [u64; 10] {
    let [xx, xy, xz] = x;
    let [yx, yy, yz] = y;
    let [zx, zy, zz] = z;
    [yaw, xx, xy, xz, yx, yy, yz, zx, zy, zz].map(f64::to_bits)
}

fn result_bits(a: GnssAttitudeEvaluation) -> [u64; 10] {
    attitude_bits(a.yaw_rad, [a.body_x, a.body_y, a.body_z])
}

fn assert_finite_evaluation(a: &GnssAttitudeEvaluation, where_: &str) {
    assert!(a.yaw_rad.is_finite(), "{where_}: yaw_rad");
    assert!(a.beta_rad.is_finite(), "{where_}: beta_rad");
    if let Some(nominal) = a.nominal_yaw_rad {
        assert!(nominal.is_finite(), "{where_}: nominal_yaw_rad");
    }
    if let Some(orbit_angle) = a.orbit_angle_rad {
        assert!(orbit_angle.is_finite(), "{where_}: orbit_angle_rad");
    }
    for axis in [a.body_x, a.body_y, a.body_z] {
        assert!(axis.iter().all(|c| c.is_finite()), "{where_}: body axis");
    }
    if let Some(dyb) = a.dyb {
        for axis in [dyb.d, dyb.y, dyb.b] {
            assert!(axis.iter().all(|c| c.is_finite()), "{where_}: dyb axis");
        }
    }
}

#[test]
fn closed_forms_and_nominal_attitudes_match_orekit() {
    let fixture = fixture();
    let model = model(&fixture);
    for case in fixture["cases"].as_array().unwrap() {
        let closed = Closed::new(model, case);
        let times = case["times_s"].as_array().unwrap();
        let states = case["states"].as_array().unwrap();
        let nominal = case["nominal"].as_array().unwrap();
        assert_eq!(times.len(), states.len());
        assert_eq!(times.len(), nominal.len());
        for ((t, state), expected) in times.iter().zip(states).zip(nominal) {
            let (sample, acceleration, sun_velocity) = closed.state(f(t));
            let actual: Vec<u64> = [
                sample.position_m,
                sample.velocity_m_s,
                sample.sun_position_m,
                acceleration,
                sun_velocity,
            ]
            .into_iter()
            .flatten()
            .map(f64::to_bits)
            .collect();
            assert_eq!(actual, bits::<15>(state), "{} t={}", case["name"], f(t));
            let a = nominal_yaw(
                sample.position_m,
                sample.velocity_m_s,
                sample.sun_position_m,
            )
            .unwrap();
            assert_eq!(
                attitude_bits(a.yaw_rad, [a.body_x, a.body_y, a.body_z]),
                bits(expected),
                "{} t={}",
                case["name"],
                f(t)
            );
        }
    }
}

#[test]
fn single_epoch_and_reused_attitudes_match_orekit() {
    let fixture = fixture();
    let model = model(&fixture);
    for case in fixture["cases"].as_array().unwrap() {
        let closed = Closed::new(model, case);
        // These samples stay on the same side of the turns with zero satellite
        // acceleration and Sun velocity.
        let without_derivatives = |t| Some(closed.sample(t));
        let times = case["times_s"].as_array().unwrap();
        for block in case["blocks"].as_array().unwrap() {
            let law = if block["orekit_provider"] == "Galileo" {
                GnssAttitudeLaw::GalileoIovYawRate {
                    yaw_rate_rad_s: f(&block["law"]["orekit_yaw_rate_rad_s"]),
                }
            } else {
                law_for(block["igs_block"].as_str().unwrap(), &block["law"])
            };
            let rows = block["attitude"].as_array().unwrap();
            let nominal = case["nominal"].as_array().unwrap();
            let reused_rows = block["reused_attitude"].as_array().unwrap();
            assert_eq!(times.len(), rows.len());
            let revisit = case["revisit"].as_array().unwrap();
            assert_eq!(times.len() + revisit.len(), reused_rows.len());
            let mut reused = OrekitGnssAttitudeProvider::new(law);
            let mut reused_without_derivatives = OrekitGnssAttitudeProvider::new(law);
            for (((t, expected), nominal), reused_expected) in
                times.iter().zip(rows).zip(nominal).zip(reused_rows)
            {
                let t = f(t);
                let a =
                    gnss_attitude_with_turn_timing(&law, &closed, t, TurnTiming::OrekitSingleEpoch)
                        .unwrap_or_else(|e| {
                            panic!("{} {} t={t}: {e}", case["name"], block["block"])
                        });
                assert_eq!(
                    result_bits(a),
                    bits(expected),
                    "{} {} t={t}, {:?}",
                    case["name"],
                    block["block"],
                    a.mode
                );
                assert_eq!(
                    a.nominal_yaw_rad.map(f64::to_bits),
                    Some(bits::<10>(nominal)[0]),
                    "{} {} t={t}",
                    case["name"],
                    block["block"]
                );
                let reused_actual = reused.attitude(&closed, t).unwrap_or_else(|e| {
                    panic!("{} {} reused t={t}: {e}", case["name"], block["block"])
                });
                assert_eq!(
                    result_bits(reused_actual),
                    bits(reused_expected),
                    "{} {} reused t={t}, {:?}",
                    case["name"],
                    block["block"],
                    reused_actual.mode,
                );
                let no_derivatives = gnss_attitude_with_turn_timing(
                    &law,
                    &without_derivatives,
                    t,
                    TurnTiming::OrekitSingleEpoch,
                );
                let reused_no_derivatives =
                    reused_without_derivatives.attitude(&without_derivatives, t);
                for (label, result, reference) in [
                    ("single", no_derivatives, expected),
                    ("reused", reused_no_derivatives, reused_expected),
                ] {
                    assert_eq!(
                        result.map(result_bits),
                        Ok(bits(reference)),
                        "{} {} {label} without derivatives t={t}",
                        case["name"],
                        block["block"]
                    );
                }
                if block["law"]["law"] == "GalileoIov" {
                    let GnssAttitudeLaw::GalileoIovYawRate { yaw_rate_rad_s } = law else {
                        unreachable!();
                    };
                    let sample = closed.sample(t);
                    let [x, y, z] = sample.position_m;
                    let [vx, vy, vz] = sample.velocity_m_s;
                    let inv_r2 = 1.0 / (x * x + y * y + z * z);
                    let [wx, wy, wz] = [
                        linear_combination_2(y, vz, -z, vy),
                        linear_combination_2(z, vx, -x, vz),
                        linear_combination_2(x, vy, -y, vx),
                    ]
                    .map(|h| inv_r2 * h);
                    let beta_y = atan((wx * wx + wy * wy + wz * wz).sqrt() / yaw_rate_rad_s);
                    let fixed_limit = GnssAttitudeLaw::GalileoIov {
                        beta_x_rad: f(&block["law"]["beta_x_rad"]),
                        beta_y_rad: beta_y,
                    };
                    let fixed = gnss_attitude_with_turn_timing(
                        &fixed_limit,
                        &closed,
                        t,
                        TurnTiming::OrekitSingleEpoch,
                    )
                    .unwrap();
                    assert_eq!(
                        result_bits(fixed),
                        bits(expected),
                        "{} {} t={t}, fixed beta limit",
                        case["name"],
                        block["block"]
                    );
                }
            }
            for (i, expected) in revisit.iter().zip(&reused_rows[times.len()..]) {
                let t = f(&times[usize::try_from(i.as_u64().unwrap()).unwrap()]);
                for actual in [
                    reused.attitude(&closed, t),
                    reused_without_derivatives.attitude(&without_derivatives, t),
                ] {
                    assert_eq!(
                        actual.map(result_bits),
                        Ok(bits(expected)),
                        "{} {} revisit t={t}",
                        case["name"],
                        block["block"]
                    );
                }
            }
        }
    }
}

fn check_attitude_sequence(name: &str) {
    let fixture = fixture();
    let case = &fixture["sequences"][name];
    let model = Model {
        au: f(&case["sun_signed_distance_m"]),
        ..model(&fixture)
    };
    let closed = Closed::new(model, case);
    let law = law_for(case["igs_block"].as_str().unwrap(), &case["law"]);
    let mut provider = OrekitGnssAttitudeProvider::new(law);
    for row in case["rows"].as_array().unwrap() {
        let t = f(&row["t_s"]);
        let single =
            gnss_attitude_with_turn_timing(&law, &closed, t, TurnTiming::OrekitSingleEpoch);
        let reused = provider.attitude(&closed, t);
        for (timing, actual) in [("single", single), ("reused", reused)] {
            let expected = &row[timing];
            let where_ = format!("{name} {timing} t={t}");
            if expected.is_null() {
                assert_eq!(
                    actual,
                    Err(GnssAttitudeError::DegenerateGeometry { t_s: Some(t) }),
                    "{where_}"
                );
            } else {
                let a = actual.unwrap_or_else(|e| panic!("{where_}: {e}"));
                assert_finite_evaluation(&a, &where_);
                assert_eq!(result_bits(a), bits(expected), "{where_}");
                assert_eq!(
                    a.beta_rad.to_bits(),
                    f(&row["beta_rad"]).to_bits(),
                    "{where_}"
                );
                if row["nominal"].is_null() {
                    assert_eq!(a.nominal_yaw_rad, None, "{where_}");
                } else {
                    assert_eq!(
                        a.nominal_yaw_rad.map(f64::to_bits),
                        Some(bits::<10>(&row["nominal"])[0]),
                        "{where_}"
                    );
                }
            }
        }
    }
}

#[test]
fn provider_evaluates_later_epochs_after_degenerate_attitude() {
    check_attitude_sequence("gps_degenerate_then_later");
}

#[test]
fn gps_midnight_turn_with_radial_sun_matches_orekit() {
    check_attitude_sequence("gps_zero_beta_midnight");
}

#[test]
fn orbit_normal_with_radial_sun_matches_orekit() {
    check_attitude_sequence("orbit_normal_radial_sun");
}

#[test]
fn glonass_revisit_with_zero_end_margin_matches_orekit() {
    check_attitude_sequence("glonass_revisit");
}

#[test]
fn turn_cache_follows_the_first_ceiling_after_an_end_update() {
    check_attitude_sequence("gps_revisit_after_end_update");
}

fn geometric(
    law: &GnssAttitudeLaw,
    trajectory: &impl AttitudeTrajectory,
    t: f64,
) -> Result<GnssAttitude, sidereon_core::astro::attitude::gnss::GnssAttitudeError> {
    gnss_attitude(law, trajectory, t)
}

struct Comparison {
    case: String,
    block: String,
    t: f64,
    rust: GnssAttitude,
    nominal: [u64; 10],
    reference: Option<Published>,
    closed: Closed,
    paper: Option<PaperLaw>,
}

fn published_samples(paper: bool) -> Vec<Comparison> {
    let fixture = fixture();
    let model = model(&fixture);
    let mut out = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let closed = Closed::new(model, case);
        let times = case["times_s"].as_array().unwrap();
        let nominal = case["nominal"].as_array().unwrap();
        for block in case["blocks"].as_array().unwrap() {
            let name = block["block"].as_str().unwrap();
            let spec = &block["law"];
            let published = published_law(name, spec);
            let paper_law = paper_law(spec);
            if (paper && paper_law.is_none()) || (!paper && published.is_none()) {
                continue;
            }
            let law = law_for(block["igs_block"].as_str().unwrap(), spec);
            for (t, row) in times.iter().zip(nominal) {
                let t = f(t);
                let rust = geometric(&law, &closed, t)
                    .unwrap_or_else(|e| panic!("{} {name} t={t}: {e}", case["name"]));
                out.push(Comparison {
                    case: case["name"].as_str().unwrap().to_owned(),
                    block: name.to_owned(),
                    t,
                    rust,
                    nominal: bits(row),
                    reference: published,
                    closed,
                    paper: paper_law,
                });
            }
        }
    }
    out
}

fn glonass_noon_half_span(beta: f64, mu_rate: f64, rate: f64) -> f64 {
    // The positive root of y = |phi(beta, d) - phi(beta, -d)| / 2,
    // d = mu_rate y / rate (Dilssner et al. 2011), by bisection.
    let half_swing = |y: f64| {
        let d = mu_rate * y / rate;
        0.5 * (libm::atan2(-libm::tan(beta), libm::sin(d))
            - libm::atan2(-libm::tan(beta), -libm::sin(d)))
        .abs()
    };
    let (mut lo, mut hi) = (1e-12, PI);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if mid - half_swing(mid) < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    mu_rate * 0.5 * (lo + hi) / rate
}

/// The paper-law turns of every GPS and GLONASS-M series, keyed by case and
/// block.
fn paper_turns_by_series(
    all: &[Comparison],
) -> std::collections::HashMap<(String, String), (PaperLaw, Vec<PaperTurn>)> {
    let mut map = std::collections::HashMap::new();
    for series in all.chunk_by(|a, b| a.case == b.case && a.block == b.block) {
        let first = &series[0];
        if let Some(law) = first.paper {
            let turns = paper_turns(&first.closed, law, first.t, series.last().unwrap().t);
            map.insert((first.case.clone(), first.block.clone()), (law, turns));
        }
    }
    map
}

const PAPER_TURN_TOLERANCE_RAD: f64 = 1.0e-10;

#[test]
fn gps_and_glonass_turns_follow_the_papers() {
    let all = published_samples(true);
    let turns = paper_turns_by_series(&all);
    // block -> (turns with samples, samples in turns, worst in-turn error)
    let mut counts: std::collections::BTreeMap<String, (usize, usize, f64)> = Default::default();
    for series in all.chunk_by(|a, b| a.case == b.case && a.block == b.block) {
        let first = &series[0];
        let closed = first.closed;
        let trajectory = move |t: f64| Some(closed.sample(t));
        let law = law_for_block_name(&first.block, first.paper.unwrap());
        let (_, series_turns) = &turns[&(first.case.clone(), first.block.clone())];
        let entry = counts.entry(first.block.clone()).or_default();

        // Turn starts and ends to a millisecond, evaluated off the fixture
        // grid, with the yaw just inside.
        for w in series_turns {
            if w.end() <= w.start {
                continue;
            }
            for (t, inside) in [
                (w.start - 1e-3, false),
                (w.start + 1e-3, true),
                (w.end() - 1e-3, true),
                (w.end() + 1e-3, false),
            ] {
                let rust = geometric(&law, &trajectory, t).unwrap();
                let where_ = format!("{} {} t={t} {w:?}", first.case, first.block);
                if inside {
                    assert_eq!(rust.mode, w.mode, "{where_}");
                    let error = wrap_pi(rust.yaw_rad - w.yaw(t)).abs();
                    entry.2 = entry.2.max(error);
                    assert!(error <= PAPER_TURN_TOLERANCE_RAD, "{where_}: {error:e}");
                } else {
                    assert_eq!(rust.mode, AttitudeMode::Nominal, "{where_}");
                }
            }
        }

        // Every fixture sample, and the runs of turn samples against the
        // turns.
        let mut runs = 0;
        let mut in_run = false;
        let mut turns_with_samples = std::collections::BTreeSet::new();
        for c in series {
            let where_ = format!("{} {} t={}", c.case, c.block, c.t);
            let sample = closed.sample(c.t);
            match series_turns.iter().position(|w| w.contains(c.t)) {
                Some(k) => {
                    let w = &series_turns[k];
                    turns_with_samples.insert(k);
                    entry.1 += 1;
                    assert_eq!(c.rust.mode, w.mode, "{where_}");
                    let error = wrap_pi(c.rust.yaw_rad - w.yaw(c.t)).abs();
                    entry.2 = entry.2.max(error);
                    assert!(
                        error <= PAPER_TURN_TOLERANCE_RAD,
                        "{where_}: paper-law yaw error {error:e}"
                    );
                    let (x, y) = axes_for_yaw(&sample, w.yaw(c.t));
                    let axes = axis_error(c.rust.body_x, x).max(axis_error(c.rust.body_y, y));
                    assert!(
                        axes <= PAPER_TURN_TOLERANCE_RAD + PAPER_AXIS_ROUNDING_RAD,
                        "{where_}: paper-law axis error {axes:e}"
                    );
                }
                None => {
                    assert_eq!(c.rust.mode, AttitudeMode::Nominal, "{where_}");
                    let error = wrap_pi(c.rust.yaw_rad - geometry(&sample).nominal_yaw).abs();
                    assert!(
                        error <= INDEPENDENT_NOMINAL_TOLERANCE_RAD,
                        "{where_}: nominal yaw error {error:e}"
                    );
                }
            }
            let turning = c.rust.mode != AttitudeMode::Nominal;
            if turning && !in_run {
                runs += 1;
            }
            in_run = turning;
        }
        assert_eq!(
            runs,
            turns_with_samples.len(),
            "{} {}: {runs} turn runs, {} turns with samples",
            first.case,
            first.block,
            turns_with_samples.len()
        );
        entry.0 += turns_with_samples.len();
    }
    for (block, (windows, inside, worst)) in &counts {
        println!(
            "{block:16} {windows} turns, {inside} samples in turns, worst yaw against the papers {worst:.3e} rad"
        );
    }
    // The turns the evaluation here finds on these cases (each matched above
    // by one run of sidereon turn samples), and the samples inside them.
    for (block, expected_turns, expected_inside) in [
        ("BLOCK IIA", 33, 3528),
        ("BLOCK IIA PRN 11", 8, 1008),
        ("BLOCK IIA PRN 14", 9, 1396),
        ("BLOCK IIA PRN 23 BIAS -0.5 DEG", 9, 1377),
        ("BLOCK IIR-B", 22, 638),
        ("BLOCK IIF", 33, 2929),
        ("GLONASS-M", 21, 1600),
    ] {
        let (windows, inside, _) = counts[block];
        assert_eq!(windows, expected_turns, "{block}: turns");
        assert_eq!(inside, expected_inside, "{block}: samples in turns");
    }
}

/// GPS IIA at the fastest published IIA yaw rates (PRNs 2, 9, 11, 12, 13, 15,
/// 17 and 21, 0.1278 to 0.2 deg/s), at Sun elevations within 0.6 deg of the
/// orbit plane, where the shadow (about 3170 s at beta = 0) lasts longer than a
/// full yaw turn at the rate (1800 s at 0.2 deg/s): against the independent
/// evaluation of the papers' turns here, on circular GPS orbits whose plane
/// holds the Sun on the first day (inclination 55 deg, node on the Sun's
/// direction at the vernal equinox), so that beta drifts through zero. Every
/// 20 s for two days, and each turn's start and end to a millisecond.
#[test]
fn gps_iia_fast_rates_follow_the_papers_at_low_beta() {
    let fixture_model = model(&fixture());
    let a = 26_559_700.0;
    let inclination = 55.0_f64.to_radians();
    let duration = 2.0 * 86_400.0;
    let mut long_shadows = 0;
    let mut turns_checked = 0;
    for (lambda0, u0) in [(-0.02, 0.3), (-0.0005, 2.0), (0.004, -1.0)] {
        let closed = Closed {
            model: fixture_model,
            a,
            n: (fixture_model.gm / (a * a * a)).sqrt(),
            p: [1.0, 0.0, 0.0],
            q: [0.0, libm::cos(inclination), libm::sin(inclination)],
            u0,
            e: 0.0,
            argp: 0.0,
            lambda0,
        };
        let trajectory = move |t: f64| Some(closed.sample(t));
        for prn in [2_u8, 9, 11, 12, 13, 15, 17, 21] {
            let rate = gps_iia_default_yaw_rate_rad_s(prn).unwrap();
            let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIIA, Some(prn)).unwrap();
            let GnssAttitudeLaw::GpsIIA {
                yaw_rate_rad_s,
                yaw_bias_rad,
                shadow_limit_rad,
            } = law
            else {
                unreachable!()
            };
            assert_eq!(yaw_rate_rad_s, rate);
            let paper = PaperLaw::GpsIia {
                rate,
                bias: yaw_bias_rad,
                limit: shadow_limit_rad,
            };
            let turns = paper_turns(&closed, paper, 0.0, duration);
            for w in &turns {
                let where_ = format!("lambda0 {lambda0} PRN {prn} {w:?}");
                if !w.noon && (w.zone_end - w.start) * rate > TAU {
                    long_shadows += 1;
                }
                if w.end() <= w.start || w.end() < 0.0 || w.start > duration {
                    continue;
                }
                turns_checked += 1;
                for (t, inside) in [
                    (w.start - 1e-3, false),
                    (w.start + 1e-3, true),
                    (w.end() - 1e-3, true),
                    (w.end() + 1e-3, false),
                ] {
                    let rust = geometric(&law, &trajectory, t).unwrap();
                    if inside {
                        assert_eq!(rust.mode, w.mode, "{where_} t={t}");
                        let error = wrap_pi(rust.yaw_rad - w.yaw(t)).abs();
                        assert!(
                            error <= PAPER_TURN_TOLERANCE_RAD,
                            "{where_} t={t}: {error:e}"
                        );
                    } else {
                        assert_eq!(rust.mode, AttitudeMode::Nominal, "{where_} t={t}");
                    }
                }
            }
            let mut t = 0.0;
            while t <= duration {
                let where_ = format!("lambda0 {lambda0} PRN {prn} t={t}");
                let rust =
                    geometric(&law, &trajectory, t).unwrap_or_else(|e| panic!("{where_}: {e}"));
                match turns.iter().find(|w| w.contains(t)) {
                    Some(w) => {
                        assert_eq!(rust.mode, w.mode, "{where_} {w:?}");
                        let error = wrap_pi(rust.yaw_rad - w.yaw(t)).abs();
                        assert!(error <= PAPER_TURN_TOLERANCE_RAD, "{where_}: {error:e}");
                    }
                    None => {
                        assert_eq!(rust.mode, AttitudeMode::Nominal, "{where_}");
                        let nominal = geometry(&closed.sample(t)).nominal_yaw;
                        let error = wrap_pi(rust.yaw_rad - nominal).abs();
                        assert!(
                            error <= INDEPENDENT_NOMINAL_TOLERANCE_RAD,
                            "{where_}: nominal yaw error {error:e}"
                        );
                    }
                }
                t += 20.0;
            }
        }
    }
    println!("{turns_checked} turns, {long_shadows} shadows longer than a full yaw turn");
    assert!(
        long_shadows >= 20,
        "{long_shadows} shadows longer than a full turn"
    );
}

/// The Galileo IOV law's yaw (Galileo satellite metadata 3.1.1, with
/// `beta_x = 15 deg` and `beta_y = 2 deg`; Montenbruck et al. 2026, eqs. 11,
/// 13, 17 and 18, with `gamma_x = sin(15 deg)` and `gamma_y = sin(5.8 deg)` for
/// GPS III) written out from the closed form, `None` outside the auxiliary
/// region: `S_x = -sin(eta) cos(beta)`, `S_y = -sin(beta)`, the region
/// `|S_x| < sin(beta_x)`, `|S_y| < sin(beta_y)`, `S_Hy = (sin(beta_y) G + S_y)
/// / 2 + (sin(beta_y) G - S_y) / 2 cos(pi |S_x| / sin(beta_x))` with `G` the
/// sign of `S_y` where the region began (found here on a 10 s scan back and
/// bisected to 1e-9 s), and the yaw `atan2(S_Hy, S_x)` (IGS convention,
/// Section 3.2).
fn iov_yaw(closed: &Closed, t: f64, beta_x: f64, beta_y: f64) -> Option<f64> {
    let (sin_x, sin_y) = (libm::sin(beta_x), libm::sin(beta_y));
    let components = |t: f64| {
        let g = geometry(&closed.sample(t));
        (
            -libm::sin(g.from_noon) * libm::cos(g.beta),
            -libm::sin(g.beta),
        )
    };
    let in_region = |t: f64| {
        let (s_x, s_y) = components(t);
        s_x.abs() < sin_x && s_y.abs() < sin_y
    };
    if !in_region(t) {
        return None;
    }
    let mut back = t;
    while in_region(back) {
        back -= 10.0;
    }
    let entry = bisect_predicate(in_region, back, back + 10.0);
    let gamma = 1.0_f64.copysign(components(entry + 1e-9).1);
    let (s_x, s_y) = components(t);
    let s_hy = 0.5 * (sin_y * gamma + s_y)
        + 0.5 * (sin_y * gamma - s_y) * libm::cos(PI * s_x.abs() / sin_x);
    Some(libm::atan2(s_hy, s_x))
}

/// BeiDou-2 limits: yaw steering to orbit normal below 4.1 deg, back above
/// 3.9 deg.
const BDS2_YS_TO_ON_DEG: f64 = 4.1;
const BDS2_ON_TO_YS_DEG: f64 = 3.9;

/// Whether the BeiDou-2 IGSO or MEO law is in orbit-normal mode at `t`,
/// written out from the closed form: the mode the satellite switched to at the
/// last quadrature (orbit angle 90 deg from midnight, argument from noon
/// -90 deg; found here on a 60 s scan back and bisected to 1e-9 s), orbit
/// normal there if `|beta|` was at most 4.1 deg while decreasing or at most
/// 3.9 deg while increasing, whether it decreases taken from its change over
/// the last orbit (one period of the closed form).
fn beidou2_orbit_normal(closed: &Closed, t: f64) -> bool {
    let beta = geometry(&closed.sample(t)).beta;
    let before = geometry(&closed.sample(t - closed.period())).beta;
    let decreasing = beta * (beta - before) <= 0.0;
    let (on, ys) = (
        BDS2_YS_TO_ON_DEG.to_radians(),
        BDS2_ON_TO_YS_DEG.to_radians(),
    );
    let from_noon = |x: f64| geometry(&closed.sample(x)).from_noon;
    let mut later = t;
    let quadrature = loop {
        let earlier = later - 60.0;
        let (a, b) = (from_noon(earlier), from_noon(later));
        if a < -PI / 2.0 && b >= -PI / 2.0 && b - a < 1.0 {
            break bisect_predicate(|x| from_noon(x) >= -PI / 2.0, earlier, later);
        }
        later = earlier;
        assert!(
            t - later < 2.0 * closed.period(),
            "no quadrature within two orbits"
        );
    };
    let at_quadrature = geometry(&closed.sample(quadrature)).beta.abs();
    if decreasing {
        at_quadrature <= on
    } else {
        at_quadrature <= ys
    }
}

#[test]
fn geometric_iov_and_beidou_switch_follow_the_published_formulas() {
    let fixture = fixture();
    let model = model(&fixture);
    for case in fixture["cases"].as_array().unwrap() {
        let closed = Closed::new(model, case);
        for block in case["blocks"].as_array().unwrap() {
            let spec = &block["law"];
            if !matches!(spec["law"].as_str(), Some("GalileoIov" | "Beidou2")) {
                continue;
            }
            let law = law_for(block["igs_block"].as_str().unwrap(), spec);
            for t in case["times_s"].as_array().unwrap() {
                let t = f(t);
                let a = geometric(&law, &closed, t).unwrap();
                let nominal = geometry(&closed.sample(t)).nominal_yaw;
                let expected = match law {
                    GnssAttitudeLaw::GalileoIov {
                        beta_x_rad,
                        beta_y_rad,
                    } => iov_yaw(&closed, t, beta_x_rad, beta_y_rad).unwrap_or(nominal),
                    GnssAttitudeLaw::BeidouOrbitNormalSwitch { .. } => {
                        let orbit_normal = beidou2_orbit_normal(&closed, t);
                        assert_eq!(a.mode == AttitudeMode::OrbitNormal, orbit_normal);
                        if orbit_normal {
                            0.0
                        } else {
                            nominal
                        }
                    }
                    _ => unreachable!(),
                };
                assert!(
                    wrap_pi(a.yaw_rad - expected).abs() <= PAPER_TURN_TOLERANCE_RAD,
                    "{} {} t={t}: {} vs {expected}",
                    case["name"],
                    block["block"],
                    a.yaw_rad
                );
            }
        }
    }
}

fn law_for_block_name(block: &str, law: PaperLaw) -> GnssAttitudeLaw {
    match law {
        PaperLaw::GpsIia { rate, bias, limit } => GnssAttitudeLaw::GpsIIA {
            yaw_rate_rad_s: rate,
            yaw_bias_rad: bias,
            shadow_limit_rad: limit,
        },
        PaperLaw::GpsIir { rate } => GnssAttitudeLaw::GpsIIR {
            yaw_rate_rad_s: rate,
        },
        PaperLaw::GpsIif { rate, bias, limit } => GnssAttitudeLaw::GpsIIF {
            yaw_rate_rad_s: rate,
            yaw_bias_rad: bias,
            shadow_limit_rad: limit,
        },
        PaperLaw::Glonass { rate, limit } => {
            assert_eq!(block, "GLONASS-M");
            GnssAttitudeLaw::GlonassM {
                yaw_rate_rad_s: rate,
                shadow_limit_rad: limit,
            }
        }
    }
}

fn unit(a: [f64; 3]) -> [f64; 3] {
    let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt();
    [a[0] / n, a[1] / n, a[2] / n]
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Cosine of the Sun-Earth-satellite angle, `r . s` with unit vectors.
fn cos_sun_satellite(sample: &AttitudeSample) -> f64 {
    dot(unit(sample.position_m), unit(sample.sun_position_m))
}

/// Geometry of one closed-form sample, formed here independently of the
/// library: Sun elevation, argument from noon, nominal yaw.
struct Geometry {
    beta: f64,
    from_noon: f64,
    nominal_yaw: f64,
}

fn geometry(sample: &AttitudeSample) -> Geometry {
    let r = unit(sample.position_m);
    let n = unit(cross(sample.position_m, sample.velocity_m_s));
    let s = unit(sample.sun_position_m);
    let beta = libm::asin(dot(s, n));
    let s_plane = [
        s[0] - dot(s, n) * n[0],
        s[1] - dot(s, n) * n[1],
        s[2] - dot(s, n) * n[2],
    ];
    let from_noon = libm::atan2(dot(cross(s_plane, r), n), dot(s_plane, r));
    // Kouba (2009) with the orbit angle from midnight, from_noon - pi.
    let nominal_yaw = libm::atan2(-libm::tan(beta), libm::sin(from_noon - PI));
    Geometry {
        beta,
        from_noon,
        nominal_yaw,
    }
}

/// A published law Orekit does not implement.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Published {
    /// Galileo satellite metadata 3.1.2 (colinearity start) or Wang et al.
    /// (2018) (orbit-angle start): `psi = 90 s + (psi_0 - 90 s) cos(2 pi t /
    /// T)` for half a period from the start.
    Cosine {
        colinearity: bool,
        start: f64,
        beta_limit: f64,
        inclusive: bool,
        period: f64,
    },
    /// CSNO (2019): nominal yaw steering with beta held at +-beta_0 while
    /// `|beta| < beta_0`.
    FixedBeta { beta0: f64 },
}

/// The published law of a block where Orekit applies its Galileo law, with
/// the published values written out here.
fn published_law(block: &str, law: &Value) -> Option<Published> {
    let cast = |period: f64| Published::Cosine {
        colinearity: false,
        start: 6.0_f64.to_radians(),
        beta_limit: 3.0_f64.to_radians(),
        inclusive: true,
        period,
    };
    match (law["law"].as_str().unwrap(), block) {
        ("GalileoFoc", _) => Some(Published::Cosine {
            colinearity: true,
            start: 10.0_f64.to_radians(),
            beta_limit: 4.1_f64.to_radians(),
            inclusive: false,
            period: 5656.0,
        }),
        // Wang et al. (2018): 3090 s for MEO, 5740 s for IGSO.
        ("Beidou3Cast", "BEIDOU-3M-CAST") => Some(cast(3090.0)),
        ("Beidou3Cast", "BEIDOU-3I") => Some(cast(5740.0)),
        ("Beidou3Cast", other) => panic!("no CAST period for {other}"),
        ("Beidou3Secm", _) => Some(Published::FixedBeta {
            beta0: 3.0_f64.to_radians(),
        }),
        _ => None,
    }
}

/// One published turn window: start and end instants, the centre, and the
/// nominal yaw at the start.
#[derive(Debug, Clone, Copy)]
struct Window {
    start: f64,
    end: f64,
    noon: bool,
    psi0: f64,
}

impl Window {
    fn yaw(&self, t: f64, period: f64) -> f64 {
        let quarter = if self.psi0 >= 0.0 {
            PI / 2.0
        } else {
            -PI / 2.0
        };
        quarter + (self.psi0 - quarter) * libm::cos(TAU * (t - self.start) / period)
    }
}

/// The published cosine-turn windows of a closed-form case that overlap
/// `[t_from, t_to]`: every instant the start angle falls below its value with
/// `|beta|` within the limit there. The start angle is the colinearity angle
/// `acos(|r . s|)` or the in-plane angle to the nearer of noon and midnight;
/// crossings are found on a 5 s scan (the angles move by under 1e-3 rad in
/// 5 s) and bisected to 1e-9 s.
fn cosine_windows(closed: &Closed, law: Published, t_from: f64, t_to: f64) -> Vec<Window> {
    let Published::Cosine {
        colinearity,
        start,
        beta_limit,
        inclusive,
        period,
    } = law
    else {
        unreachable!()
    };
    let angle = |t: f64| {
        let sample = closed.sample(t);
        if colinearity {
            libm::acos(cos_sun_satellite(&sample).abs().min(1.0))
        } else {
            let u = geometry(&sample).from_noon.abs();
            u.min(PI - u)
        }
    };
    let mut windows = Vec::new();
    let step = 5.0;
    let mut t = t_from - period;
    let mut previous = angle(t);
    while t < t_to {
        let next = t + step;
        let current = angle(next);
        if previous > start && current < start {
            let (mut lo, mut hi) = (t, next);
            while hi - lo > 1e-9 {
                let mid = 0.5 * (lo + hi);
                if angle(mid) > start {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let t_start = 0.5 * (lo + hi);
            let g = geometry(&closed.sample(t_start));
            let abs_beta = g.beta.abs();
            let starts = if inclusive {
                abs_beta <= beta_limit
            } else {
                abs_beta < beta_limit
            };
            let t_end = t_start + 0.5 * period;
            if starts && t_end >= t_from && t_start <= t_to {
                windows.push(Window {
                    start: t_start,
                    end: t_end,
                    noon: g.from_noon.abs() < PI / 2.0,
                    psi0: g.nominal_yaw,
                });
            }
        }
        previous = current;
        t = next;
    }
    windows
}

/// Published-law yaw inside a window against the independent evaluation: the
/// start instants agree to the 1e-9 s of both solvers, the yaw rate is at most
/// `pi / 2 x 2 pi / period` (2e-3 rad/s at 5656 s), and the start yaw is formed
/// with different arithmetic (sidereon from the body axes, here from
/// `atan2(-tan(beta), sin(mu))`), a few units in the last place.
const PUBLISHED_WINDOW_TOLERANCE_RAD: f64 = 1.0e-11;

/// Margin of an axis check over its yaw tolerance: a yaw error `e` moves each
/// body axis by `2 sin(e / 2)`, at most `e`, and the axes formed here and in
/// sidereon use different arithmetic, a few units in the last place.
const PAPER_AXIS_ROUNDING_RAD: f64 = 1.0e-13;

/// Rounding allowance for independent nominal-yaw formulas. The formulas
/// use `asin` and `atan2`, while the attitude extracts yaw from the body axes.
const INDEPENDENT_NOMINAL_TOLERANCE_RAD: f64 = 1.0e-13;

#[test]
fn published_laws_match_their_formulas_and_nominal_orekit_attitude() {
    let all = published_samples(false);
    let mut counts: std::collections::BTreeMap<String, (usize, usize, usize)> = Default::default();
    for chunk in all.chunk_by(|a, b| a.case == b.case && a.block == b.block) {
        let first = &chunk[0];
        let law = first.reference.unwrap();
        let closed = first.closed;
        let (t_from, t_to) = (first.t, chunk.last().unwrap().t);
        let entry = counts.entry(first.block.clone()).or_default();
        let (period, windows) = match law {
            Published::Cosine { period, .. } => {
                (period, cosine_windows(&closed, law, t_from, t_to))
            }
            Published::FixedBeta { .. } => (f64::NAN, Vec::new()),
        };
        let trajectory = move |t: f64| Some(closed.sample(t));
        let law_rust = law_for_block(&first.block);

        // Window boundaries to a millisecond, evaluated off the fixture grid.
        for w in &windows {
            let turn_mode = if w.noon {
                AttitudeMode::NoonTurn
            } else {
                AttitudeMode::MidnightTurn
            };
            for (t, inside) in [
                (w.start - 1e-3, false),
                (w.start + 1e-3, true),
                (w.end - 1e-3, true),
                (w.end + 1e-3, false),
            ] {
                let rust = geometric(&law_rust, &trajectory, t).unwrap();
                if inside {
                    assert_eq!(
                        rust.mode, turn_mode,
                        "{} {} t={t} {w:?}",
                        first.case, first.block
                    );
                    let yaw = w.yaw(t, period);
                    let error = wrap_pi(rust.yaw_rad - yaw).abs();
                    assert!(
                        error <= PUBLISHED_WINDOW_TOLERANCE_RAD,
                        "{} {} t={t}: {error:e}",
                        first.case,
                        first.block
                    );
                    let (x, y) = axes_for_yaw(&closed.sample(t), yaw);
                    let axes = axis_error(rust.body_x, x).max(axis_error(rust.body_y, y));
                    assert!(
                        axes <= PUBLISHED_WINDOW_TOLERANCE_RAD + PAPER_AXIS_ROUNDING_RAD,
                        "{} {} t={t}: axis error {axes:e}",
                        first.case,
                        first.block
                    );
                } else {
                    assert_eq!(
                        rust.mode,
                        AttitudeMode::Nominal,
                        "{} {} t={t} {w:?}",
                        first.case,
                        first.block
                    );
                }
            }
        }

        // Every fixture sample, and the runs of turn samples against the
        // windows.
        let mut runs = 0;
        let mut in_run = false;
        let mut windows_with_samples = std::collections::BTreeSet::new();
        for c in chunk {
            let sample = closed.sample(c.t);
            let g = geometry(&sample);
            let where_ = format!("{} {} t={}", c.case, c.block, c.t);
            let window = windows.iter().position(|w| w.start <= c.t && c.t <= w.end);
            let expected = match (law, window) {
                (Published::Cosine { .. }, Some(k)) => {
                    windows_with_samples.insert(k);
                    let w = windows[k];
                    Some((
                        if w.noon {
                            AttitudeMode::NoonTurn
                        } else {
                            AttitudeMode::MidnightTurn
                        },
                        w.yaw(c.t, period),
                    ))
                }
                (Published::FixedBeta { beta0 }, _) if g.beta.abs() < beta0 => {
                    let held = if g.beta >= 0.0 { beta0 } else { -beta0 };
                    Some((
                        AttitudeMode::ModifiedYawSteering,
                        libm::atan2(-libm::tan(held), libm::sin(g.from_noon - PI)),
                    ))
                }
                _ => None,
            };
            let turning = c.rust.mode != AttitudeMode::Nominal;
            if turning && !in_run {
                runs += 1;
            }
            in_run = turning;
            match expected {
                Some((mode, yaw)) => {
                    entry.1 += 1;
                    assert_eq!(c.rust.mode, mode, "{where_}");
                    let error = wrap_pi(c.rust.yaw_rad - yaw).abs();
                    assert!(
                        error <= PUBLISHED_WINDOW_TOLERANCE_RAD,
                        "{where_}: published-law yaw error {error:e}"
                    );
                    let (x, y) = axes_for_yaw(&sample, yaw);
                    let axes = axis_error(c.rust.body_x, x).max(axis_error(c.rust.body_y, y));
                    assert!(
                        axes <= PUBLISHED_WINDOW_TOLERANCE_RAD + PAPER_AXIS_ROUNDING_RAD,
                        "{where_}: published-law axis error {axes:e}"
                    );
                }
                None => {
                    assert_eq!(c.rust.mode, AttitudeMode::Nominal, "{where_}");
                    let error = wrap_pi(c.rust.yaw_rad - g.nominal_yaw).abs();
                    assert!(
                        error <= INDEPENDENT_NOMINAL_TOLERANCE_RAD,
                        "{where_}: nominal yaw error {error:e}"
                    );
                    entry.2 += 1;
                    assert_eq!(
                        attitude_bits(
                            c.rust.yaw_rad,
                            [c.rust.body_x, c.rust.body_y, c.rust.body_z]
                        ),
                        c.nominal,
                        "{where_}: Orekit nominal attitude"
                    );
                }
            }
        }
        if matches!(law, Published::Cosine { .. }) {
            assert_eq!(
                runs,
                windows_with_samples.len(),
                "{} {}: {runs} turn runs, {} windows with samples",
                first.case,
                first.block,
                windows_with_samples.len()
            );
            entry.0 += windows_with_samples.len();
        }
    }
    for (block, (windows, inside, orekit)) in &counts {
        println!(
            "{block:16} {windows} windows, {inside} samples in the published law, {orekit} nominal samples against Orekit"
        );
    }
    // The windows the independent evaluation finds on these cases (each
    // matched above by one run of sidereon turn samples), and the samples
    // inside the published laws.
    for (block, expected_windows, expected_inside) in [
        ("GALILEO-2", 19, 1264),
        ("BEIDOU-3M-CAST", 45, 252),
        ("BEIDOU-3I", 29, 199),
        ("BEIDOU-3M-SECM", 0, 1406),
    ] {
        let (windows, inside, orekit) = counts[block];
        assert_eq!(windows, expected_windows, "{block}: windows");
        assert_eq!(
            inside, expected_inside,
            "{block}: samples in the published law"
        );
        assert!(
            orekit > 500,
            "{block}: {orekit} nominal samples against Orekit"
        );
    }
}

fn law_for_block(block: &str) -> GnssAttitudeLaw {
    GnssAttitudeLaw::for_block(block.parse().expect("IGS block name"), None).expect("law")
}

/// A GPS or GLONASS-M law as Kouba (2009), Kouba's `eclips.f` (December
/// 2017), Bar-Sever (1996), Dilssner (2010) and Dilssner et al. (2011) state
/// it, with the fixture's parameters.
#[derive(Clone, Copy, Debug)]
enum PaperLaw {
    /// GPS IIA: noon turns at `-sign(beta) R`, at `sign(bias) R` for beta of
    /// the bias's sign with `|beta| <= |bias|` and at beta = 0 (`eclips.f`);
    /// the shadow crossed at `SIGN(R, bias)` (Bar-Sever 1996, Kouba 2009,
    /// `eclips.f`); after the exit the yaw turns at `SIGN(R, D)`, `D` the
    /// nominal minus the actual yaw at the exit taken in [-180, 180] deg
    /// (Bar-Sever 1996), until it equals the nominal yaw.
    GpsIia { rate: f64, bias: f64, limit: f64 },
    /// GPS IIR: noon and midnight turns at the maximum rate.
    GpsIir { rate: f64 },
    /// GPS IIF: noon turns as GPS IIA's with its bias, and the shadow crossed
    /// at the constant rate that links the nominal yaws at shadow entry and
    /// exit (Dilssner 2010).
    GpsIif { rate: f64, bias: f64, limit: f64 },
    /// GLONASS-M: the noon turn at the maximum rate over the Dilssner span,
    /// and the shadow crossed at the maximum rate, held at the exit's nominal
    /// yaw once reached.
    Glonass { rate: f64, limit: f64 },
}

fn paper_law(law: &Value) -> Option<PaperLaw> {
    let rate = || f(&law["yaw_rate_rad_s"]);
    Some(match law["law"].as_str()? {
        "GpsIIA" => PaperLaw::GpsIia {
            rate: rate(),
            bias: f(&law["yaw_bias_rad"]),
            limit: f(&law["shadow_limit_rad"]),
        },
        "GpsIIR" => PaperLaw::GpsIir { rate: rate() },
        "GpsIIF" => PaperLaw::GpsIif {
            rate: rate(),
            bias: f(&law["yaw_bias_rad"]),
            limit: f(&law["shadow_limit_rad"]),
        },
        "GlonassM" => PaperLaw::Glonass {
            rate: rate(),
            limit: f(&law["shadow_limit_rad"]),
        },
        _ => return None,
    })
}

impl PaperLaw {
    fn rate(self) -> f64 {
        match self {
            PaperLaw::GpsIia { rate, .. }
            | PaperLaw::GpsIir { rate }
            | PaperLaw::GpsIif { rate, .. }
            | PaperLaw::Glonass { rate, .. } => rate,
        }
    }

    /// The shadow limit, for the laws with a shadow crossing.
    fn limit(self) -> Option<f64> {
        match self {
            PaperLaw::GpsIia { limit, .. }
            | PaperLaw::GpsIif { limit, .. }
            | PaperLaw::Glonass { limit, .. } => Some(limit),
            PaperLaw::GpsIir { .. } => None,
        }
    }
}

/// Orbital rate `|r x v| / |r|^2` of a closed-form sample.
fn orbital_rate(sample: &AttitudeSample) -> f64 {
    let h = cross(sample.position_m, sample.velocity_m_s);
    dot(h, h).sqrt() / dot(sample.position_m, sample.position_m)
}

/// Kouba (2009) nominal yaw rate `mu_rate tan(beta) cos(mu) / (sin^2(mu) +
/// tan^2(beta))`, `mu` the orbit angle from midnight.
#[allow(clippy::disallowed_methods)] // literal exponent
fn nominal_yaw_rate(sample: &AttitudeSample) -> f64 {
    let g = geometry(sample);
    let mu = g.from_noon - PI;
    let tb = libm::tan(g.beta);
    orbital_rate(sample) * tb * libm::cos(mu) / (libm::sin(mu).powi(2) + tb * tb)
}

/// One turn of a paper law: the zone it starts and ends with, and the yaw.
#[derive(Clone, Copy, Debug)]
struct PaperTurn {
    noon: bool,
    mode: AttitudeMode,
    /// The first instant in the zone.
    start: f64,
    /// The last instant in the zone.
    zone_end: f64,
    /// GPS: where the linear yaw meets the nominal yaw (`None` for
    /// GLONASS-M, whose turns end with the zone).
    reach: Option<f64>,
    /// Nominal yaw at the start.
    psi0: f64,
    /// Yaw rate of the turn.
    rate: f64,
    /// GLONASS-M shadow: the yaw held once reached.
    hold: Option<f64>,
    /// Sun elevation at the start.
    beta: f64,
    /// GPS: the yaw at the zone end and the rate after it.
    exit: f64,
    after: f64,
}

/// GPS turns continue at most this long past their zone while the yaw has
/// not met the nominal yaw (Kouba's `eclips.f` and Orekit, 1800 s).
const PAPER_GPS_MARGIN_S: f64 = 1800.0;

impl PaperTurn {
    /// The last instant of the turn.
    fn end(&self) -> f64 {
        match self.reach {
            Some(reach) => reach.min(self.zone_end + PAPER_GPS_MARGIN_S),
            None => self.zone_end,
        }
    }

    fn contains(&self, t: f64) -> bool {
        match self.reach {
            Some(reach) => self.start <= t && t < reach && t <= self.zone_end + PAPER_GPS_MARGIN_S,
            None => self.start <= t && t <= self.zone_end,
        }
    }

    fn yaw(&self, t: f64) -> f64 {
        if self.reach.is_some() && t > self.zone_end {
            return self.exit + self.after * (t - self.zone_end);
        }
        let linear = self.psi0 + self.rate * (t - self.start);
        match self.hold {
            Some(hold) if self.rate > 0.0 => linear.min(hold),
            Some(hold) => linear.max(hold),
            None => linear,
        }
    }
}

/// Bisect a predicate that is `false` at `lo` and `true` at `hi` (or the
/// reverse) to 1e-9 s.
fn bisect_predicate(p: impl Fn(f64) -> bool, mut lo: f64, mut hi: f64) -> f64 {
    let at_lo = p(lo);
    assert_ne!(at_lo, p(hi), "no sign change in [{lo}, {hi}]");
    while hi - lo > 1e-9 {
        let mid = 0.5 * (lo + hi);
        if mid <= lo || mid >= hi {
            break;
        }
        if p(mid) == at_lo {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

/// The turn of a paper law on the pass through the noon (`noon == true`) or
/// midnight at `centre`, if the pass has one.
///
/// Zones: Kouba (2009) noon and midnight turns where the nominal yaw rate
/// exceeds the maximum rate R in magnitude (they exist when
/// `|beta| < atan(mu_rate / R)`); the shadow where the Sun-satellite angle
/// exceeds the shadow limit; the GLONASS-M noon turn where the in-plane angle
/// to noon is within the Dilssner et al. (2011) half span (which exists where
/// `|beta| < atan(mu_rate / R)`). The zone is looked for over the whole half
/// orbit between the quadratures, each condition with the instant's own
/// orbital rate and beta, and each boundary is bisected to 1e-9 s.
fn paper_turn(closed: &Closed, law: PaperLaw, noon: bool, centre: f64) -> Option<PaperTurn> {
    let sample = |t: f64| closed.sample(t);
    let rate = law.rate();
    let shadow = if noon { None } else { law.limit() };
    let sun_angle = |t: f64| libm::acos(cos_sun_satellite(&sample(t)).clamp(-1.0, 1.0));
    let c = sample(centre);
    let gc = geometry(&c);
    // Positive exactly inside the zone.
    let zone_margin = |t: f64| -> f64 {
        if let Some(limit) = shadow {
            return sun_angle(t) - limit;
        }
        let s = sample(t);
        match law {
            PaperLaw::Glonass { .. } => {
                // The span exists where |beta| < atan(mu_rate / R).
                let g = geometry(&s);
                let mu_rate = orbital_rate(&s);
                if g.beta.abs() < libm::atan(mu_rate / rate) {
                    glonass_noon_half_span(g.beta, mu_rate, rate) - g.from_noon.abs()
                } else {
                    -1.0
                }
            }
            _ => nominal_yaw_rate(&s).abs() - rate,
        }
    };
    let in_zone = |t: f64| zone_margin(t) > 0.0;
    // The zone anywhere in the half orbit between the quadratures around the
    // centre (on an eccentric orbit it need not hold at the centre): the
    // quadratures where the in-plane angle from the centre reaches 90 deg,
    // stepped out to by 60 s and bisected, then a 20 s scan of the half orbit
    // with the centre, one run of instants inside, its edges bisected. Where
    // no scan point is inside, the scan point of largest margin is zoomed in
    // on (a scan of twice the step around it at a twentieth of it, eleven
    // times, down to 4e-13 s): a zone narrower than the step is found there,
    // or there is none.
    let centre_u = if noon { 0.0 } else { PI };
    let from_centre = |t: f64| wrap_pi(geometry(&sample(t)).from_noon - centre_u);
    let quadrature = |direction: f64| {
        let mut t = centre;
        while (from_centre(t + direction * 60.0) * direction) < PI / 2.0 {
            t += direction * 60.0;
        }
        bisect_predicate(
            |x| from_centre(x) * direction >= PI / 2.0,
            t,
            t + direction * 60.0,
        )
    };
    let (t_lo, t_hi) = (quadrature(-1.0), quadrature(1.0));
    let step = 20.0;
    let mut scan: Vec<f64> = Vec::new();
    let mut t = t_lo;
    while t < t_hi {
        scan.push(t);
        t += step;
    }
    scan.push(centre);
    scan.sort_by(f64::total_cmp);
    let inside: Vec<usize> = (0..scan.len()).filter(|&i| in_zone(scan[i])).collect();
    let (start, zone_end) = if let (Some(&first), Some(&last)) = (inside.first(), inside.last()) {
        assert_eq!(last - first + 1, inside.len(), "one run of the zone");
        (
            bisect_predicate(in_zone, scan[first] - step, scan[first]),
            bisect_predicate(in_zone, scan[last], scan[last] + step),
        )
    } else {
        let mut best = scan
            .iter()
            .copied()
            .max_by(|a, b| zone_margin(*a).total_cmp(&zone_margin(*b)))
            .unwrap();
        let mut width = step;
        for _ in 0..11 {
            let (lo, fine) = (best - width, width / 20.0);
            for k in 0..=40 {
                let t = lo + fine * f64::from(k);
                if zone_margin(t) > zone_margin(best) {
                    best = t;
                }
            }
            width = fine;
        }
        if !in_zone(best) {
            let exists_at_centre = match shadow {
                Some(limit) => sun_angle(centre) > limit,
                None => gc.beta.abs() < libm::atan(orbital_rate(&c) / rate),
            };
            assert!(
                !exists_at_centre,
                "zone narrower than the centre instant at {centre}"
            );
            return None;
        }
        (
            bisect_predicate(in_zone, best - step, best),
            bisect_predicate(in_zone, best, best + step),
        )
    };
    let gs = geometry(&sample(start));
    let ge = geometry(&sample(zone_end));
    let (psi0, beta) = (gs.nominal_yaw, gs.beta);
    let (mode, turn_rate, hold) = match (law, noon) {
        (PaperLaw::Glonass { .. }, true) => (AttitudeMode::NoonTurn, -rate.copysign(beta), None),
        (PaperLaw::Glonass { .. }, false) => (
            AttitudeMode::Shadow,
            rate.copysign(beta),
            Some(ge.nominal_yaw),
        ),
        (PaperLaw::GpsIia { bias, .. } | PaperLaw::GpsIif { bias, .. }, true) => {
            let in_bias = beta == 0.0 || (beta * bias > 0.0 && beta.abs() <= bias.abs());
            let r = if bias != 0.0 && in_bias {
                rate.copysign(bias)
            } else {
                -rate.copysign(beta)
            };
            (AttitudeMode::NoonTurn, r, None)
        }
        (PaperLaw::GpsIir { .. }, true) => (AttitudeMode::NoonTurn, -rate.copysign(beta), None),
        (PaperLaw::GpsIia { bias, .. }, false) => (
            AttitudeMode::Shadow,
            if bias < 0.0 { -rate } else { rate },
            None,
        ),
        (PaperLaw::GpsIir { .. }, false) => (AttitudeMode::MidnightTurn, rate.copysign(beta), None),
        (PaperLaw::GpsIif { .. }, false) => (
            AttitudeMode::Shadow,
            (ge.nominal_yaw - psi0) / (zone_end - start),
            None,
        ),
    };
    let mut turn = PaperTurn {
        noon,
        mode,
        start,
        zone_end,
        reach: None,
        psi0,
        rate: turn_rate,
        hold,
        beta,
        exit: psi0 + turn_rate * (zone_end - start),
        after: turn_rate,
    };
    if !matches!(law, PaperLaw::Glonass { .. }) {
        let (reach, after) = paper_reach(closed, law, &turn);
        turn.reach = Some(reach);
        turn.after = after;
    }
    Some(turn)
}

/// Where a GPS linear turn ends, and its rate after the zone: the first
/// instant at or after the zone end at which the yaw, carried on from the
/// zone end, meets the nominal yaw; `f64::INFINITY` when that does not happen
/// within 1800 s (the turn then runs the full margin). Kouba (2009): a turn
/// the way the nominal yaw moves lags it at the zone end by less than pi and
/// continues at its rate; a noon turn reversed by the bias continues the long
/// way. Bar-Sever (1996): after the GPS IIA shadow the yaw turns at
/// `SIGN(R, D)`, `D = psi_n(t_e) - psi(t_e) - 360 NINT((psi_n(t_e) -
/// psi(t_e)) / 360)` deg. The GPS IIF shadow crossing ends at the zone end,
/// where its rate brings it to the exit's nominal yaw (Dilssner 2010).
///
/// Integrated forward in time from the zone end: the remaining distance is
/// followed continuously on a 0.5 s step, the nominal yaw unwrapped from step
/// to step (it moves by far less than pi in 0.5 s past a zone), and its first
/// zero is bisected to 1e-9 s within the step, the nominal yaw unwrapped
/// against the step's start.
fn paper_reach(closed: &Closed, law: PaperLaw, turn: &PaperTurn) -> (f64, f64) {
    if matches!(law, PaperLaw::GpsIif { .. }) && !turn.noon {
        return (turn.zone_end, turn.rate);
    }
    let nominal = |t: f64| geometry(&closed.sample(t)).nominal_yaw;
    let end = turn.zone_end;
    let to_nominal = nominal(end) - turn.exit;
    let (after, mut distance) = match (law, turn.noon) {
        (PaperLaw::GpsIia { rate, .. }, false) => {
            let d = to_nominal - TAU * libm::round(to_nominal / TAU);
            (rate.copysign(d), d.abs())
        }
        _ => {
            let forward = turn.rate.signum() * to_nominal;
            let reversed =
                turn.noon && turn.beta != 0.0 && turn.rate.signum() == turn.beta.signum();
            let wrapped = forward.rem_euclid(TAU);
            // Within a zone the nominal yaw runs ahead of the turn by less than
            // pi; a nominal yaw a rounding behind it (near 2 pi ahead) has met
            // it.
            let distance = if reversed || wrapped < 1.5 * PI {
                wrapped
            } else {
                0.0
            };
            (turn.rate, distance)
        }
    };
    if distance == 0.0 {
        return (end, after);
    }
    let sign = after.signum();
    let speed = after.abs();
    let limit = end + PAPER_GPS_MARGIN_S;
    let (mut t, mut psi) = (end, nominal(end));
    let step = 0.5;
    while t < limit {
        let next = (t + step).min(limit);
        // The distance at x in [t, next], from the step's start.
        let at = |x: f64| distance + sign * wrap_pi(nominal(x) - psi) - speed * (x - t);
        if at(next) <= 0.0 {
            return (bisect_predicate(|x| at(x) <= 0.0, t, next), after);
        }
        distance = at(next);
        psi = nominal(next);
        t = next;
    }
    (f64::INFINITY, after)
}

/// Every paper-law turn whose pass centre lies within half an orbit of
/// `[t_from, t_to]`, centres found on a 60 s scan of the argument from noon and
/// bisected to 1e-9 s.
fn paper_turns(closed: &Closed, law: PaperLaw, t_from: f64, t_to: f64) -> Vec<PaperTurn> {
    let period = TAU / closed.n;
    let from_noon = |t: f64| geometry(&closed.sample(t)).from_noon;
    let mut turns = Vec::new();
    let step = 60.0;
    let mut t = t_from - 0.5 * period;
    while t < t_to + 0.5 * period {
        let (a, b) = (from_noon(t), from_noon(t + step));
        // Noon: the argument from noon rises through 0; midnight: it wraps
        // from +pi to -pi.
        let noon = a < 0.0 && b >= 0.0 && b - a < 1.0;
        let midnight = a > 0.0 && b < 0.0 && a - b > 1.0;
        if noon || midnight {
            let centre = bisect_predicate(|x| from_noon(x) < 0.0, t, t + step);
            if let Some(turn) = paper_turn(closed, law, noon, centre) {
                turns.push(turn);
            }
        }
        t += step;
    }
    turns
}
