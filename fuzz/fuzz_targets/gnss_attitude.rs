#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::assert_rotation;
use core::f64::consts::{FRAC_PI_2, PI};
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::attitude::gnss::{
    dyb_axes, gnss_attitude, gnss_attitude_with_turn_timing, nominal_yaw, AttitudeSample,
    AttitudeTrajectory, BeidouOrbitClass, CosineTurnParameters, CosineTurnStartAngle,
    GnssAttitudeError, GnssAttitudeEvaluation, GnssAttitudeLaw, GnssBlock,
    OrekitGnssAttitudeProvider, TurnTiming,
};
use sidereon_core::GnssSystem;

#[derive(Debug, Arbitrary)]
struct Input {
    block_name: String,
    block_type: String,
    system: u8,
    orbit: u8,
    prn: Option<u8>,
    law: u8,
    parameters: [f64; 4],
    position: [f64; 3],
    velocity: [f64; 3],
    sun: [f64; 3],
    sun_rate: [f64; 3],
    t_s: f64,
    offsets_s: [i16; 3],
}

struct CircularTrajectory {
    sun: [f64; 3],
}

impl AttitudeTrajectory for CircularTrajectory {
    fn sample(&self, t: f64) -> Option<AttitudeSample> {
        let (s, c) = (t * 1.46e-4).sin_cos();
        Some(AttitudeSample {
            position_m: [26.56e6 * c, 26.56e6 * s, 0.0],
            velocity_m_s: [-3877.76 * s, 3877.76 * c, 0.0],
            sun_position_m: self.sun,
        })
    }

    fn derivatives(&self, t: f64) -> Option<([f64; 3], [f64; 3])> {
        let position = self.sample(t)?.position_m;
        Some((position.map(|x| -1.46e-4_f64.powi(2) * x), [0.0; 3]))
    }
}

fn check_eval(eval: GnssAttitudeEvaluation) {
    assert!((-PI..=PI).contains(&eval.yaw_rad), "{eval:?}");
    assert!(
        (-FRAC_PI_2..=FRAC_PI_2).contains(&eval.beta_rad),
        "{eval:?}"
    );
    if let Some(nominal) = eval.nominal_yaw_rad {
        assert!((-PI..=PI).contains(&nominal), "{eval:?}");
    }
    if let Some(angle) = eval.orbit_angle_rad {
        assert!(angle > -PI && angle <= PI, "{eval:?}");
    }
    assert_rotation(
        "GNSS body axes",
        [eval.body_x, eval.body_y, eval.body_z],
        1.0e-12,
    );
    if let Some(dyb) = eval.dyb {
        assert_rotation("GNSS Sun-fixed axes", [dyb.d, dyb.y, dyb.b], 1.0e-12);
    }
}

// Block parsing, nominal yaw, DYB axes and every attitude law over an arbitrary
// straight-line trajectory: finite results or typed errors, never a panic or a
// hang.
fuzz_target!(|input: Input| {
    let _ = input.block_name.parse::<GnssBlock>();
    let system = match input.system % 4 {
        0 => GnssSystem::Gps,
        1 => GnssSystem::Glonass,
        2 => GnssSystem::Galileo,
        _ => GnssSystem::BeiDou,
    };
    let orbit = match input.orbit % 4 {
        0 => None,
        1 => Some(BeidouOrbitClass::Geo),
        2 => Some(BeidouOrbitClass::Igso),
        _ => Some(BeidouOrbitClass::Meo),
    };
    let parsed = GnssBlock::from_constellation_block_type(system, &input.block_type, orbit);

    if let Ok(nominal) = nominal_yaw(input.position, input.velocity, input.sun) {
        assert!((-PI..=PI).contains(&nominal.yaw_rad), "{nominal:?}");
        assert!(
            (-FRAC_PI_2..=FRAC_PI_2).contains(&nominal.beta_rad),
            "{nominal:?}"
        );
        assert_rotation(
            "nominal yaw axes",
            [nominal.body_x, nominal.body_y, nominal.body_z],
            1.0e-12,
        );
    }
    match dyb_axes(input.position, input.sun) {
        Ok(dyb) => assert_rotation("Sun-fixed axes", [dyb.d, dyb.y, dyb.b], 1.0e-12),
        Err(GnssAttitudeError::ZeroLength { .. }) => assert!(
            input.position == [0.0; 3] || input.sun == [0.0; 3] || input.position == input.sun
        ),
        Err(_) => {}
    }

    let [a, b, c, d] = input.parameters;
    let law = match input.law % 11 {
        0 => parsed
            .ok()
            .and_then(|block| GnssAttitudeLaw::for_block(block, input.prn).ok()),
        1 => Some(GnssAttitudeLaw::GpsIIA {
            yaw_rate_rad_s: a,
            yaw_bias_rad: b,
            shadow_limit_rad: c,
        }),
        2 => Some(GnssAttitudeLaw::GpsIIR { yaw_rate_rad_s: a }),
        3 => Some(GnssAttitudeLaw::GpsIIF {
            yaw_rate_rad_s: a,
            yaw_bias_rad: b,
            shadow_limit_rad: c,
        }),
        4 => Some(GnssAttitudeLaw::GlonassM {
            yaw_rate_rad_s: a,
            shadow_limit_rad: b,
        }),
        5 => Some(GnssAttitudeLaw::GalileoIov {
            beta_x_rad: a,
            beta_y_rad: b,
        }),
        6 => Some(GnssAttitudeLaw::CosineTurn(CosineTurnParameters {
            beta_limit_rad: a,
            beta_limit_inclusive: d >= 0.0,
            start_angle: if d.is_sign_negative() {
                CosineTurnStartAngle::OrbitAngle
            } else {
                CosineTurnStartAngle::Colinearity
            },
            start_angle_rad: b,
            period_s: c,
        })),
        7 => Some(GnssAttitudeLaw::BeidouOrbitNormalSwitch {
            ys_to_on_beta_rad: a,
            on_to_ys_beta_rad: b,
        }),
        8 => Some(GnssAttitudeLaw::FixedBetaYawSteering { beta0_rad: a }),
        9 => Some(GnssAttitudeLaw::GalileoIovYawRate { yaw_rate_rad_s: a }),
        _ => Some(GnssAttitudeLaw::OrbitNormal),
    };
    let Some(law) = law else { return };

    let trajectory = |t: f64| {
        Some(AttitudeSample {
            position_m: std::array::from_fn(|k| input.position[k] + input.velocity[k] * t),
            velocity_m_s: input.velocity,
            sun_position_m: std::array::from_fn(|k| input.sun[k] + input.sun_rate[k] * t),
        })
    };
    if let Ok(attitude) = gnss_attitude(&law, &trajectory, input.t_s) {
        let scalars = [
            attitude.yaw_rad,
            attitude.nominal_yaw_rad,
            attitude.beta_rad,
            attitude.orbit_angle_rad,
        ];
        assert!(scalars.iter().all(|x| x.is_finite()), "{attitude:?}");
        assert_rotation(
            "GNSS body axes",
            [attitude.body_x, attitude.body_y, attitude.body_z],
            1.0e-12,
        );
        if let Some(dyb) = attitude.dyb {
            assert_rotation("GNSS Sun-fixed axes", [dyb.d, dyb.y, dyb.b], 1.0e-12);
        }
    }
    for timing in [TurnTiming::Geometric, TurnTiming::OrekitSingleEpoch] {
        if let Ok(eval) = gnss_attitude_with_turn_timing(&law, &trajectory, input.t_s, timing) {
            check_eval(eval);
            let sample = trajectory(input.t_s).expect("the trajectory has every epoch");
            assert_eq!(
                eval.dyb,
                dyb_axes(sample.position_m, sample.sun_position_m).ok()
            );
        }
    }
    let mut provider = OrekitGnssAttitudeProvider::new(law);
    for t in std::iter::once(input.t_s).chain(input.offsets_s.map(|dt| input.t_s + f64::from(dt))) {
        if let Ok(eval) = provider.attitude(&trajectory, t) {
            check_eval(eval);
        }
    }
    let circular = CircularTrajectory {
        sun: [
            1.5e11,
            0.0,
            1.0e8 * (1.0 + f64::from(input.offsets_s[0]) / 65_536.0),
        ],
    };
    let circular_law = match input.law % 8 {
        0 => GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).expect("GPS IIF law"),
        1 => GnssAttitudeLaw::for_block(GnssBlock::GpsIIA, Some(1 + input.prn.unwrap_or(0) % 32))
            .expect("GPS IIA law"),
        2 => GnssAttitudeLaw::for_block(GnssBlock::GpsIIR, None).expect("GPS IIR law"),
        3 => GnssAttitudeLaw::for_block(GnssBlock::GlonassM, None).expect("GLONASS-M law"),
        4 => GnssAttitudeLaw::for_block(GnssBlock::GalileoIov, None).expect("Galileo IOV law"),
        5 => GnssAttitudeLaw::GalileoIovYawRate {
            yaw_rate_rad_s: 0.003_5,
        },
        6 => GnssAttitudeLaw::for_block(GnssBlock::Beidou2Meo, None).expect("BeiDou-2 MEO law"),
        _ => GnssAttitudeLaw::OrbitNormal,
    };
    let mut provider = OrekitGnssAttitudeProvider::new(circular_law);
    for t in [
        0.0,
        1800.0,
        f64::from(input.offsets_s[0]),
        f64::NAN,
        f64::from(input.offsets_s[1]),
        f64::from(input.offsets_s[2]),
        0.0,
    ] {
        let result = provider.attitude(&circular, t);
        if t.is_nan() {
            assert!(matches!(
                result,
                Err(GnssAttitudeError::NonFinite { field: "t_s" })
            ));
        } else if let Ok(eval) = result {
            check_eval(eval);
        }
    }
});
