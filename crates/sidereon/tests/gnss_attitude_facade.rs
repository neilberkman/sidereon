//! GNSS satellite attitude through `sidereon::astro::attitude::gnss`.
//!
//! Every call goes through the facade path and is compared bit for bit with
//! the same call through `sidereon_core::astro::attitude::gnss`.

use std::f64::consts::{FRAC_PI_2, PI, TAU};

use sidereon::astro::attitude::gnss as facade;
use sidereon::astro::{coe2rv, ClassicalElements, OrbitType};
use sidereon_core::astro::attitude::gnss as engine;

/// Earth's gravitational parameter, km^3/s^2 (IERS Conventions 2010).
const MU_KM3_S2: f64 = 398_600.441_8;
/// Astronomical unit, metres (IAU 2012 Resolution B2).
const AU_M: f64 = 149_597_870_700.0;
/// GPS orbit semi-major axis, kilometres.
const GPS_A_KM: f64 = 26_559.7;

/// A circular orbit whose plane holds the Sun at elevation `beta_rad`, with
/// the Sun fixed along +X and the satellite at orbit noon at `t = 0`.
///
/// The ascending node lies on +Y and the inclination equals `beta_rad`, so the
/// orbit normal is `(sin beta, 0, cos beta)` and the argument of latitude at
/// noon is 270 degrees.
#[derive(Clone, Copy)]
struct Circular {
    a_km: f64,
    beta_rad: f64,
}

impl Circular {
    fn mean_motion_rad_s(self) -> f64 {
        (MU_KM3_S2 / (self.a_km * self.a_km * self.a_km)).sqrt()
    }

    fn sample(self, t_s: f64) -> facade::AttitudeSample {
        let elements = ClassicalElements {
            p: self.a_km,
            a: self.a_km,
            ecc: 0.0,
            incl: self.beta_rad,
            raan: FRAC_PI_2,
            argp: f64::NAN,
            nu: f64::NAN,
            arglat: (1.5 * PI + self.mean_motion_rad_s() * t_s).rem_euclid(TAU),
            truelon: f64::NAN,
            lonper: f64::NAN,
            orbit_type: OrbitType::CircularInclined,
        };
        let (position_km, velocity_km_s) =
            coe2rv(&elements, MU_KM3_S2).expect("circular inclined elements");
        facade::AttitudeSample {
            position_m: position_km.map(|x| x * 1000.0),
            velocity_m_s: velocity_km_s.map(|x| x * 1000.0),
            sun_position_m: [AU_M, 0.0, 0.0],
        }
    }

    fn trajectory(self) -> impl Fn(f64) -> Option<facade::AttitudeSample> {
        move |t_s| Some(self.sample(t_s))
    }
}

fn noon_pass() -> Circular {
    Circular {
        a_km: GPS_A_KM,
        beta_rad: 1.0_f64.to_radians(),
    }
}

/// Epochs from ten minutes before orbit noon to 29 minutes after it.
fn epochs_s() -> Vec<f64> {
    (0..40).map(|i| -600.0 + f64::from(i) * 60.0).collect()
}

fn vec_bits(v: [f64; 3]) -> [u64; 3] {
    v.map(f64::to_bits)
}

fn dyb_bits(dyb: Option<facade::DybAxes>) -> Option<[[u64; 3]; 3]> {
    dyb.map(|axes| [vec_bits(axes.d), vec_bits(axes.y), vec_bits(axes.b)])
}

type AttitudeBits = (
    facade::AttitudeMode,
    [u64; 4],
    [[u64; 3]; 3],
    Option<[[u64; 3]; 3]>,
);

fn attitude_bits(attitude: &facade::GnssAttitude) -> AttitudeBits {
    (
        attitude.mode,
        [
            attitude.yaw_rad,
            attitude.nominal_yaw_rad,
            attitude.beta_rad,
            attitude.orbit_angle_rad,
        ]
        .map(f64::to_bits),
        [
            vec_bits(attitude.body_x),
            vec_bits(attitude.body_y),
            vec_bits(attitude.body_z),
        ],
        dyb_bits(attitude.dyb),
    )
}

type EvaluationBits = (
    facade::AttitudeMode,
    [u64; 2],
    [Option<u64>; 2],
    [[u64; 3]; 3],
    Option<[[u64; 3]; 3]>,
);

fn evaluation_bits(evaluation: &facade::GnssAttitudeEvaluation) -> EvaluationBits {
    (
        evaluation.mode,
        [evaluation.yaw_rad, evaluation.beta_rad].map(f64::to_bits),
        [evaluation.nominal_yaw_rad, evaluation.orbit_angle_rad].map(|v| v.map(f64::to_bits)),
        [
            vec_bits(evaluation.body_x),
            vec_bits(evaluation.body_y),
            vec_bits(evaluation.body_z),
        ],
        dyb_bits(evaluation.dyb),
    )
}

fn attitudes_bits(attitudes: &[facade::GnssAttitude]) -> Vec<AttitudeBits> {
    attitudes.iter().map(attitude_bits).collect()
}

fn evaluations_bits(evaluations: &[facade::GnssAttitudeEvaluation]) -> Vec<EvaluationBits> {
    evaluations.iter().map(evaluation_bits).collect()
}

fn gps_iir() -> facade::GnssAttitudeLaw {
    facade::GnssAttitudeLaw::for_block(facade::GnssBlock::GpsIIR, None).expect("GPS IIR law")
}

#[test]
fn block_laws_and_constants_match_the_engine() {
    let blocks = [
        (facade::GnssBlock::GpsIIA, engine::GnssBlock::GpsIIA),
        (facade::GnssBlock::GpsIIR, engine::GnssBlock::GpsIIR),
        (facade::GnssBlock::GpsIIRM, engine::GnssBlock::GpsIIRM),
        (facade::GnssBlock::GpsIIF, engine::GnssBlock::GpsIIF),
        (facade::GnssBlock::GpsIII, engine::GnssBlock::GpsIII),
        (facade::GnssBlock::GlonassM, engine::GnssBlock::GlonassM),
        (facade::GnssBlock::GalileoIov, engine::GnssBlock::GalileoIov),
        (facade::GnssBlock::GalileoFoc, engine::GnssBlock::GalileoFoc),
        (facade::GnssBlock::Beidou2Geo, engine::GnssBlock::Beidou2Geo),
        (
            facade::GnssBlock::Beidou2Igso,
            engine::GnssBlock::Beidou2Igso,
        ),
        (facade::GnssBlock::Beidou2Meo, engine::GnssBlock::Beidou2Meo),
        (facade::GnssBlock::Beidou3Geo, engine::GnssBlock::Beidou3Geo),
        (
            facade::GnssBlock::Beidou3Igso,
            engine::GnssBlock::Beidou3Igso,
        ),
        (
            facade::GnssBlock::Beidou3Meo {
                manufacturer: Some(facade::BeidouManufacturer::Cast),
            },
            engine::GnssBlock::Beidou3Meo {
                manufacturer: Some(engine::BeidouManufacturer::Cast),
            },
        ),
        (
            facade::GnssBlock::Beidou3Meo {
                manufacturer: Some(facade::BeidouManufacturer::Secm),
            },
            engine::GnssBlock::Beidou3Meo {
                manufacturer: Some(engine::BeidouManufacturer::Secm),
            },
        ),
        (
            facade::GnssBlock::Beidou3Meo { manufacturer: None },
            engine::GnssBlock::Beidou3Meo { manufacturer: None },
        ),
    ];
    for (facade_block, engine_block) in blocks {
        assert_eq!(facade_block, engine_block);
        for prn in [None, Some(1), Some(33)] {
            assert_eq!(
                facade::GnssAttitudeLaw::for_block(facade_block, prn),
                engine::GnssAttitudeLaw::for_block(engine_block, prn),
                "{facade_block:?} PRN {prn:?}"
            );
        }
    }

    let constants = [
        (
            facade::GPS_IIA_DEFAULT_YAW_BIAS_RAD,
            engine::GPS_IIA_DEFAULT_YAW_BIAS_RAD,
        ),
        (
            facade::GPS_IIR_DEFAULT_YAW_RATE_RAD_S,
            engine::GPS_IIR_DEFAULT_YAW_RATE_RAD_S,
        ),
        (
            facade::GPS_IIF_DEFAULT_YAW_RATE_RAD_S,
            engine::GPS_IIF_DEFAULT_YAW_RATE_RAD_S,
        ),
        (
            facade::GPS_IIF_DEFAULT_YAW_BIAS_RAD,
            engine::GPS_IIF_DEFAULT_YAW_BIAS_RAD,
        ),
        (facade::GPS_SHADOW_LIMIT_RAD, engine::GPS_SHADOW_LIMIT_RAD),
        (
            facade::GLONASS_M_DEFAULT_YAW_RATE_RAD_S,
            engine::GLONASS_M_DEFAULT_YAW_RATE_RAD_S,
        ),
        (
            facade::GLONASS_M_SHADOW_LIMIT_RAD,
            engine::GLONASS_M_SHADOW_LIMIT_RAD,
        ),
        (
            facade::GALILEO_IOV_BETA_X_RAD,
            engine::GALILEO_IOV_BETA_X_RAD,
        ),
        (
            facade::GALILEO_IOV_BETA_Y_RAD,
            engine::GALILEO_IOV_BETA_Y_RAD,
        ),
        (facade::GPS_III_BETA_X_RAD, engine::GPS_III_BETA_X_RAD),
        (facade::GPS_III_BETA_Y_RAD, engine::GPS_III_BETA_Y_RAD),
        (
            facade::BEIDOU3_SECM_BETA0_RAD,
            engine::BEIDOU3_SECM_BETA0_RAD,
        ),
        (
            facade::BEIDOU2_YS_TO_ON_BETA_RAD,
            engine::BEIDOU2_YS_TO_ON_BETA_RAD,
        ),
        (
            facade::BEIDOU2_ON_TO_YS_BETA_RAD,
            engine::BEIDOU2_ON_TO_YS_BETA_RAD,
        ),
    ];
    for (index, (through_facade, through_engine)) in constants.into_iter().enumerate() {
        assert_eq!(
            through_facade.to_bits(),
            through_engine.to_bits(),
            "constant {index}"
        );
    }
    assert_eq!(facade::GALILEO_FOC_TURN, engine::GALILEO_FOC_TURN);
    assert_eq!(facade::BEIDOU3_CAST_MEO_TURN, engine::BEIDOU3_CAST_MEO_TURN);
    assert_eq!(
        facade::BEIDOU3_CAST_IGSO_TURN,
        engine::BEIDOU3_CAST_IGSO_TURN
    );
    assert_eq!(
        facade::GALILEO_FOC_TURN.start_angle,
        facade::CosineTurnStartAngle::Colinearity
    );
    for prn in 0..=33 {
        assert_eq!(
            facade::gps_iia_default_yaw_rate_rad_s(prn).map(f64::to_bits),
            engine::gps_iia_default_yaw_rate_rad_s(prn).map(f64::to_bits),
            "PRN {prn}"
        );
    }
    assert_eq!(facade::TurnTiming::default(), engine::TurnTiming::default());
}

#[test]
fn per_sample_models_match_the_engine() {
    let orbit = noon_pass();
    for t_s in epochs_s() {
        let sample = orbit.sample(t_s);
        let through_facade = facade::nominal_yaw(
            sample.position_m,
            sample.velocity_m_s,
            sample.sun_position_m,
        )
        .expect("nominal yaw through the facade");
        let through_engine = engine::nominal_yaw(
            sample.position_m,
            sample.velocity_m_s,
            sample.sun_position_m,
        )
        .expect("nominal yaw through the engine");
        let bits = |yaw: &facade::NominalYaw| {
            (
                [yaw.yaw_rad, yaw.beta_rad].map(f64::to_bits),
                [
                    vec_bits(yaw.body_x),
                    vec_bits(yaw.body_y),
                    vec_bits(yaw.body_z),
                ],
            )
        };
        assert_eq!(bits(&through_facade), bits(&through_engine), "t = {t_s}");

        let facade_axes = facade::dyb_axes(sample.position_m, sample.sun_position_m)
            .expect("DYB axes through the facade");
        let engine_axes = engine::dyb_axes(sample.position_m, sample.sun_position_m)
            .expect("DYB axes through the engine");
        assert_eq!(dyb_bits(Some(facade_axes)), dyb_bits(Some(engine_axes)));
    }

    assert_eq!(
        facade::dyb_axes([0.0; 3], [AU_M, 0.0, 0.0]),
        Err(facade::GnssAttitudeError::ZeroLength {
            field: "position_m"
        })
    );
}

#[test]
fn single_epoch_and_batch_attitudes_match_the_engine() {
    let law = gps_iir();
    let trajectory = noon_pass().trajectory();
    let epochs = epochs_s();

    let facade_batch = facade::gnss_attitude_batch(&law, &trajectory, &epochs)
        .expect("batch attitude through the facade");
    let engine_batch = engine::gnss_attitude_batch(&law, &trajectory, &epochs)
        .expect("batch attitude through the engine");
    assert_eq!(facade_batch.len(), epochs.len());
    assert_eq!(attitudes_bits(&facade_batch), attitudes_bits(&engine_batch));
    assert!(
        facade_batch
            .iter()
            .any(|attitude| attitude.mode == facade::AttitudeMode::NoonTurn),
        "the pass crosses a noon turn"
    );

    for &t_s in &epochs {
        let through_facade =
            facade::gnss_attitude(&law, &trajectory, t_s).expect("attitude through the facade");
        let through_engine =
            engine::gnss_attitude(&law, &trajectory, t_s).expect("attitude through the engine");
        assert_eq!(
            attitude_bits(&through_facade),
            attitude_bits(&through_engine),
            "t = {t_s}"
        );
    }

    for timing in [
        facade::TurnTiming::Geometric,
        facade::TurnTiming::OrekitSingleEpoch,
    ] {
        let facade_batch =
            facade::gnss_attitude_batch_with_turn_timing(&law, &trajectory, &epochs, timing)
                .expect("timed batch through the facade");
        let engine_batch =
            engine::gnss_attitude_batch_with_turn_timing(&law, &trajectory, &epochs, timing)
                .expect("timed batch through the engine");
        assert_eq!(facade_batch.len(), epochs.len());
        assert_eq!(
            evaluations_bits(&facade_batch),
            evaluations_bits(&engine_batch),
            "{timing:?}"
        );
        for (index, &t_s) in epochs.iter().enumerate() {
            let single = facade::gnss_attitude_with_turn_timing(&law, &trajectory, t_s, timing)
                .expect("timed attitude through the facade");
            let engine_single =
                engine::gnss_attitude_with_turn_timing(&law, &trajectory, t_s, timing)
                    .expect("timed attitude through the engine");
            assert_eq!(evaluation_bits(&single), evaluation_bits(&engine_single));
            if timing == facade::TurnTiming::OrekitSingleEpoch {
                assert_eq!(
                    evaluation_bits(&facade_batch[index]),
                    evaluation_bits(&single),
                    "batch element {index}"
                );
            }
        }
    }

    let invalid = facade::GnssAttitudeLaw::GpsIIR {
        yaw_rate_rad_s: 0.0,
    };
    assert_eq!(
        facade::gnss_attitude_batch(&invalid, &trajectory, &[]),
        engine::gnss_attitude_batch(&invalid, &trajectory, &[])
    );
    assert!(matches!(
        facade::gnss_attitude_batch(&invalid, &trajectory, &[]),
        Err(facade::GnssAttitudeError::InvalidParameter { .. })
    ));
}

#[test]
fn providers_match_the_engine() {
    let law = gps_iir();
    let trajectory = noon_pass().trajectory();
    let epochs = epochs_s();

    let mut facade_provider = facade::GnssAttitudeProvider::new(law);
    let mut engine_provider = engine::GnssAttitudeProvider::new(law);
    assert_eq!(facade_provider.law(), engine_provider.law());

    let facade_batch = facade_provider
        .attitude_batch(&trajectory, &epochs)
        .expect("provider batch through the facade");
    let engine_batch = engine_provider
        .attitude_batch(&trajectory, &epochs)
        .expect("provider batch through the engine");
    assert_eq!(attitudes_bits(&facade_batch), attitudes_bits(&engine_batch));

    let facade_evaluations = facade_provider
        .evaluation_batch(&trajectory, &epochs)
        .expect("provider evaluations through the facade");
    let engine_evaluations = engine_provider
        .evaluation_batch(&trajectory, &epochs)
        .expect("provider evaluations through the engine");
    assert_eq!(
        evaluations_bits(&facade_evaluations),
        evaluations_bits(&engine_evaluations)
    );

    facade_provider.clear_cache();
    engine_provider.clear_cache();
    for &t_s in &epochs {
        let attitude = facade_provider
            .attitude(&trajectory, t_s)
            .expect("provider attitude through the facade");
        let engine_attitude = engine_provider
            .attitude(&trajectory, t_s)
            .expect("provider attitude through the engine");
        assert_eq!(attitude_bits(&attitude), attitude_bits(&engine_attitude));
        let evaluation = facade_provider
            .evaluation(&trajectory, t_s)
            .expect("provider evaluation through the facade");
        let engine_evaluation = engine_provider
            .evaluation(&trajectory, t_s)
            .expect("provider evaluation through the engine");
        assert_eq!(
            evaluation_bits(&evaluation),
            evaluation_bits(&engine_evaluation)
        );
    }

    let mut facade_orekit = facade::OrekitGnssAttitudeProvider::new(law);
    let mut engine_orekit = engine::OrekitGnssAttitudeProvider::new(law);
    let facade_batch = facade_orekit
        .attitude_batch(&trajectory, &epochs)
        .expect("Orekit provider batch through the facade");
    let engine_batch = engine_orekit
        .attitude_batch(&trajectory, &epochs)
        .expect("Orekit provider batch through the engine");
    assert_eq!(facade_batch.len(), epochs.len());
    assert_eq!(
        evaluations_bits(&facade_batch),
        evaluations_bits(&engine_batch)
    );

    let mut facade_sequential = facade::OrekitGnssAttitudeProvider::new(law);
    let mut engine_sequential = engine::OrekitGnssAttitudeProvider::new(law);
    for (index, &t_s) in epochs.iter().enumerate() {
        let single = facade_sequential
            .attitude(&trajectory, t_s)
            .expect("Orekit provider attitude through the facade");
        let engine_single = engine_sequential
            .attitude(&trajectory, t_s)
            .expect("Orekit provider attitude through the engine");
        assert_eq!(evaluation_bits(&single), evaluation_bits(&engine_single));
        assert_eq!(
            evaluation_bits(&facade_batch[index]),
            evaluation_bits(&single),
            "batch element {index}"
        );
    }
}

/// A trajectory type defined against the facade's trait, with derivatives.
struct TwoBody(Circular);

impl facade::AttitudeTrajectory for TwoBody {
    fn sample(&self, t_s: f64) -> Option<facade::AttitudeSample> {
        Some(self.0.sample(t_s))
    }

    fn derivatives(&self, t_s: f64) -> Option<([f64; 3], [f64; 3])> {
        let sample = self.0.sample(t_s);
        let n = self.0.mean_motion_rad_s();
        Some((sample.position_m.map(|x| -n * n * x), [0.0; 3]))
    }
}

#[test]
fn trajectory_trait_and_orbit_adapter_are_reachable() {
    let law = gps_iir();
    let trajectory = TwoBody(noon_pass());
    let epochs = epochs_s();

    let facade_batch = facade::OrekitGnssAttitudeProvider::new(law)
        .attitude_batch(&trajectory, &epochs)
        .expect("Orekit provider batch through the facade");
    let engine_batch = engine::OrekitGnssAttitudeProvider::new(law)
        .attitude_batch(&trajectory, &epochs)
        .expect("Orekit provider batch through the engine");
    assert_eq!(
        evaluations_bits(&facade_batch),
        evaluations_bits(&engine_batch)
    );

    let dynamic: &dyn facade::AttitudeTrajectory = &trajectory;
    let through_facade = facade::gnss_attitude(&law, dynamic, 0.0).expect("dyn trajectory");
    let through_engine = engine::gnss_attitude(&law, dynamic, 0.0).expect("dyn trajectory");
    assert_eq!(
        attitude_bits(&through_facade),
        attitude_bits(&through_engine)
    );

    let gap = |_: f64| None::<facade::AttitudeSample>;
    assert_eq!(
        facade::gnss_attitude(&law, &gap, 0.0),
        engine::gnss_attitude(&law, &gap, 0.0)
    );
    assert!(matches!(
        facade::gnss_attitude(&law, &gap, 0.0),
        Err(facade::GnssAttitudeError::TrajectoryUnavailable { .. })
    ));

    let _adapter: Option<facade::OrbitAttitudeTrajectory<'static>> = None;
    let _block_error: Option<facade::GnssBlockError> = None;
    let _orbit_class: Option<facade::BeidouOrbitClass> = None;
}
