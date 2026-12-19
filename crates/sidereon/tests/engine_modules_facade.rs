//! Engine modules re-exported whole by the facade: `has`, `frame`,
//! `integrity` and `tolerances`, the engine error type, and the
//! issue-of-data broadcast trait under `sidereon::sbas`.
//!
//! Every call goes through the facade path and is compared with the same call
//! through `sidereon_core`.

use sidereon::astro::time::{GnssWeekTow, TimeScale};
use sidereon::{GnssSatelliteId, GnssSystem};

fn gps(prn: u8) -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid GPS satellite")
}

fn vec_bits(v: [f64; 3]) -> [u64; 3] {
    v.map(f64::to_bits)
}

mod has {
    use super::*;
    use sidereon::has as facade;
    use sidereon_core::has as engine;

    /// A HAS MT1 message with an inline mask for G01 on signals 0 and 9.
    fn message(sat: GnssSatelliteId) -> facade::HasMt1Message {
        facade::HasMt1Message {
            header: facade::HasMt1Header {
                toh_s: 10,
                mask: true,
                orbit: true,
                clock_full_set: true,
                clock_subset: false,
                code_bias: true,
                phase_bias: true,
                reserved: 0,
                mask_id: 2,
                iod_set_id: 5,
            },
            mask: Some(facade::HasMaskBlock {
                systems: vec![facade::HasGnssMask {
                    system: GnssSystem::Gps,
                    satellites: vec![sat.prn],
                    signals: vec![0, 9],
                    cell_mask: None,
                    nav_message: 0,
                }],
                reserved: 0,
            }),
            orbit: Some(facade::HasOrbitBlock {
                validity_interval: 5,
                records: vec![facade::HasOrbitCorrection {
                    sat,
                    nav_message: 0,
                    iode: 7,
                    radial_m: Some(1.25),
                    along_m: Some(-2.0),
                    cross_m: Some(3.0),
                }],
            }),
            clock_full_set: Some(facade::HasClockBlock {
                validity_interval: 5,
                systems: vec![facade::HasClockSystem {
                    system: GnssSystem::Gps,
                    multiplier_index: 0,
                }],
                records: vec![facade::HasClockCorrection {
                    sat,
                    nav_message: 0,
                    correction_m: Some(-0.75),
                    do_not_use: false,
                }],
            }),
            clock_subset: None,
            code_bias: Some(facade::HasCodeBiasBlock {
                validity_interval: 5,
                records: vec![
                    facade::HasCodeBias {
                        sat,
                        signal_id: 0,
                        bias_m: Some(0.24),
                    },
                    facade::HasCodeBias {
                        sat,
                        signal_id: 9,
                        bias_m: Some(-0.46),
                    },
                ],
            }),
            phase_bias: Some(facade::HasPhaseBiasBlock {
                validity_interval: 5,
                records: vec![
                    facade::HasPhaseBias {
                        sat,
                        signal_id: 0,
                        bias_cycles: Some(1.25),
                        discontinuity_indicator: 1,
                    },
                    facade::HasPhaseBias {
                        sat,
                        signal_id: 9,
                        bias_cycles: Some(-2.5),
                        discontinuity_indicator: 2,
                    },
                ],
            }),
            padding_bits: Vec::new(),
        }
    }

    fn reception() -> GnssWeekTow {
        GnssWeekTow::new(TimeScale::Gst, 2425, 3_620.0).expect("GST reception")
    }

    #[test]
    fn sentinels_and_helpers_match_the_engine() {
        assert_eq!(
            facade::HAS_ORBIT_RADIAL_INVALID,
            engine::HAS_ORBIT_RADIAL_INVALID
        );
        assert_eq!(
            facade::HAS_ORBIT_ALONG_CROSS_INVALID,
            engine::HAS_ORBIT_ALONG_CROSS_INVALID
        );
        assert_eq!(facade::HAS_CLOCK_INVALID, engine::HAS_CLOCK_INVALID);
        assert_eq!(facade::HAS_CLOCK_DO_NOT_USE, engine::HAS_CLOCK_DO_NOT_USE);
        assert_eq!(facade::HAS_CODE_BIAS_INVALID, engine::HAS_CODE_BIAS_INVALID);
        assert_eq!(
            facade::HAS_PHASE_BIAS_INVALID,
            engine::HAS_PHASE_BIAS_INVALID
        );

        for index in 0..=16 {
            assert_eq!(
                facade::has_validity_interval_s(index).map(f64::to_bits),
                engine::has_validity_interval_s(index).map(f64::to_bits),
                "validity index {index}"
            );
        }
        for value in 0..=4 {
            assert_eq!(
                facade::dcm_multiplier(value).to_bits(),
                engine::dcm_multiplier(value).to_bits(),
                "multiplier index {value}"
            );
        }

        for toh_s in [0, 10, 3599] {
            let through_facade = facade::has_mt1_reference_j2000_s(reception(), toh_s)
                .expect("reference epoch through the facade");
            let through_engine = engine::has_mt1_reference_j2000_s(reception(), toh_s)
                .expect("reference epoch through the engine");
            assert_eq!(through_facade.to_bits(), through_engine.to_bits());
        }
        let gps_reception = GnssWeekTow::new(TimeScale::Gpst, 2425, 3_620.0).expect("GPST");
        let refused: sidereon::CoreResult<f64> =
            facade::has_mt1_reference_j2000_s(gps_reception, 10);
        assert_eq!(
            refused,
            engine::has_mt1_reference_j2000_s(gps_reception, 10)
        );
        assert!(matches!(refused, Err(sidereon::CoreError::InvalidInput(_))));
    }

    #[test]
    fn message_codec_matches_the_engine() {
        let sat = gps(1);
        let message = message(sat);
        let bytes = message.encode().expect("encode HAS MT1");

        let through_facade = facade::HasMt1Message::decode(&bytes).expect("facade decode");
        let through_engine = engine::HasMt1Message::decode(&bytes).expect("engine decode");
        assert_eq!(through_facade, through_engine);
        assert_eq!(through_facade.header, message.header);
        assert_eq!(through_facade.mask, message.mask);
        assert_eq!(through_facade.encode().expect("encode decoded"), bytes);

        let (with_context, context) =
            facade::HasMt1Message::decode_with_context(&bytes, None).expect("facade decode");
        let (engine_with_context, engine_context) =
            engine::HasMt1Message::decode_with_context(&bytes, None).expect("engine decode");
        assert_eq!(with_context, engine_with_context);
        assert_eq!(context, engine_context);
        let context: facade::HasMt1Context = context.expect("an inline mask yields a context");
        assert_eq!(context.mask_id(), 2);
        assert_eq!(context.iod_set_id(), 5);
        assert_eq!(Some(context.mask()), message.mask.as_ref());

        // The same corrections sent without the mask decode against the context.
        let mut maskless = with_context.clone();
        maskless.header.mask = false;
        maskless.mask = None;
        let maskless_bytes = maskless
            .encode_with_context(Some(&context))
            .expect("encode against the context");
        let facade_maskless =
            facade::HasMt1Message::decode_with_context(&maskless_bytes, Some(&context))
                .expect("facade decode against the context");
        let engine_maskless =
            engine::HasMt1Message::decode_with_context(&maskless_bytes, Some(&context))
                .expect("engine decode against the context");
        assert_eq!(facade_maskless, engine_maskless);
        assert_eq!(facade_maskless.0.orbit, with_context.orbit);

        let phase = message.phase_bias.as_ref().expect("phase biases").records[0];
        let conversion: facade::HasPhaseBiasConversion = phase.conversion();
        let facade::HasPhaseBiasConversion::Available {
            bias_m,
            frequency_hz,
        } = conversion
        else {
            panic!("signal 0 of GPS has a carrier frequency");
        };
        assert_eq!(
            conversion,
            engine::HasPhaseBiasConversion::Available {
                bias_m,
                frequency_hz
            }
        );
        assert_eq!(phase.bias_m().map(f64::to_bits), Some(bias_m.to_bits()));

        let truncated: sidereon::CoreResult<facade::HasMt1Message> =
            facade::HasMt1Message::decode(&bytes[..2]);
        assert_eq!(truncated, engine::HasMt1Message::decode(&bytes[..2]));
        assert!(truncated.is_err());
    }

    #[test]
    fn correction_store_ingests_a_facade_message() {
        let sat = gps(1);
        let message = message(sat);

        let mut facade_store = sidereon::ssr::SsrCorrectionStore::new();
        let facade_report = facade_store
            .ingest_has_mt1_with_report(&message, reception())
            .expect("ingest through the facade");
        let mut engine_store = sidereon_core::ssr::SsrCorrectionStore::new();
        let engine_report = engine_store
            .ingest_has_mt1_with_report(&message, reception())
            .expect("ingest through the engine");
        assert_eq!(facade_report, engine_report);
        assert!(facade_store.orbit(sat).is_some());
        assert!(facade_store.clock(sat).is_some());
        assert_eq!(facade_store.orbit(sat), engine_store.orbit(sat));
        assert_eq!(facade_store.clock(sat), engine_store.clock(sat));

        let mut plain_store = sidereon::ssr::SsrCorrectionStore::new();
        plain_store
            .ingest_has_mt1(&message, reception())
            .expect("ingest through the facade");
        assert_eq!(plain_store.orbit(sat), engine_store.orbit(sat));
    }
}

mod frame {
    use super::*;
    use sidereon::frame as facade;
    use sidereon_core::frame as engine;

    #[test]
    fn geocentric_basis_matches_the_engine() {
        let positions = [
            [4_027_893.7, 307_045.6, 4_919_475.1],
            [-2_700_000.0, -4_300_000.0, 3_850_000.0],
            [6_378_137.0, 0.0, 0.0],
            [0.0, 0.0, 6_356_752.3],
            [0.0, 0.0, -6_356_752.3],
            [0.0; 3],
        ];
        for position in positions {
            let up = facade::geocentric_up(position);
            assert_eq!(vec_bits(up), vec_bits(engine::geocentric_up(position)));
            let east = facade::geocentric_east(up);
            assert_eq!(vec_bits(east), vec_bits(engine::geocentric_east(up)));
            let (north, basis_east, basis_up) = facade::geocentric_neu_basis(position);
            let (engine_north, engine_east, engine_up) = engine::geocentric_neu_basis(position);
            assert_eq!(vec_bits(north), vec_bits(engine_north));
            assert_eq!(vec_bits(basis_east), vec_bits(engine_east));
            assert_eq!(vec_bits(basis_up), vec_bits(engine_up));
            assert_eq!(vec_bits(basis_east), vec_bits(east));
            assert_eq!(vec_bits(basis_up), vec_bits(up));
        }
        // The polar axis and the geocentre select the documented fallbacks.
        assert_eq!(facade::geocentric_up([0.0; 3]), [0.0, 0.0, 1.0]);
        assert_eq!(facade::geocentric_east([0.0, 0.0, 1.0]), [1.0, 0.0, 0.0]);
    }

    #[test]
    fn value_types_are_the_root_types() {
        let position: sidereon::ItrfPositionM =
            facade::ItrfPositionM::new(4_027_893.7, 307_045.6, 4_919_475.1).expect("finite");
        let geodetic: sidereon::Wgs84Geodetic =
            facade::itrf_to_geodetic(position).expect("geodetic through the facade module");
        let engine_geodetic = engine::itrf_to_geodetic(position).expect("geodetic");
        assert_eq!(geodetic, engine_geodetic);
        let back: facade::ItrfPositionM =
            facade::geodetic_to_itrf(geodetic).expect("ITRF through the facade module");
        let root_back = sidereon::geodetic_to_itrf(geodetic).expect("ITRF through the root");
        assert_eq!(vec_bits(back.as_array()), vec_bits(root_back.as_array()));
        let refused: Result<facade::ItrfPositionM, sidereon::FrameValueError> =
            facade::ItrfPositionM::new(f64::NAN, 0.0, 0.0);
        assert_eq!(refused, engine::ItrfPositionM::new(f64::NAN, 0.0, 0.0));
        let _: facade::FrameValueError = refused.expect_err("a NaN coordinate is refused");
        let _velocity: Option<facade::ItrfVelocityMS> = None::<sidereon::ItrfVelocityMS>;
    }
}

mod integrity {
    use sidereon::integrity as facade;
    use sidereon_core::integrity as engine;

    fn ellipse_bits(ellipse: facade::ErrorEllipse2) -> [u64; 5] {
        [
            ellipse.confidence,
            ellipse.chi_square_scale,
            ellipse.semi_major,
            ellipse.semi_minor,
            ellipse.orientation_rad,
        ]
        .map(f64::to_bits)
    }

    #[test]
    fn error_ellipses_match_the_engine() {
        let covariances = [
            [[4.0, 1.5], [1.5, 2.25]],
            [[1.0, 0.0], [0.0, 1.0]],
            [[2.5e-3, -1.0e-3], [-1.0e-3, 9.0e-4]],
            [[0.0, 0.0], [0.0, 0.0]],
        ];
        for covariance in covariances {
            for confidence in [0.0, 0.5, 0.95, 0.999] {
                let through_facade = facade::error_ellipse_2x2(covariance, confidence)
                    .expect("ellipse through the facade");
                let through_engine = engine::error_ellipse_2x2(covariance, confidence)
                    .expect("ellipse through the engine");
                assert_eq!(ellipse_bits(through_facade), ellipse_bits(through_engine));
            }
            let unit: sidereon::dop::ErrorEllipse2 =
                facade::error_ellipse_2x2_unit(covariance).expect("unit ellipse");
            let engine_unit = engine::error_ellipse_2x2_unit(covariance).expect("unit ellipse");
            assert_eq!(ellipse_bits(unit), ellipse_bits(engine_unit));
        }

        let cases = [
            ([[4.0, 1.5], [1.5, 2.25]], 1.0),
            ([[4.0, 1.5], [1.5, 2.25]], -0.1),
            ([[f64::NAN, 0.0], [0.0, 1.0]], 0.95),
            ([[1.0, 2.0], [2.0, 1.0]], 0.95),
        ];
        for (covariance, confidence) in cases {
            let through_facade: Result<facade::ErrorEllipse2, facade::IntegrityError> =
                facade::error_ellipse_2x2(covariance, confidence);
            assert_eq!(
                through_facade,
                engine::error_ellipse_2x2(covariance, confidence)
            );
            assert!(through_facade.is_err(), "{covariance:?} at {confidence}");
        }
        assert_eq!(
            facade::error_ellipse_2x2([[1.0, 2.0], [2.0, 1.0]], 0.95),
            Err(facade::IntegrityError::NotPositiveSemidefinite)
        );
        assert_eq!(
            facade::error_ellipse_2x2_unit([[f64::INFINITY, 0.0], [0.0, 1.0]]),
            Err(facade::IntegrityError::NonFinite)
        );
    }

    #[test]
    fn gain_row_metrics_and_tail_functions_match_the_engine() {
        let gain_a = [0.31, -0.12, 0.44, 0.05, -0.27];
        let gain_b = [-0.08, 0.36, 0.11, -0.41, 0.19];
        let sigmas_m = [0.8, 1.1, 0.6, 2.4, 1.7];
        assert_eq!(
            facade::metric_sigma(&gain_a, &sigmas_m).to_bits(),
            engine::metric_sigma(&gain_a, &sigmas_m).to_bits()
        );
        assert_eq!(
            facade::metric_cross(&gain_a, &gain_b, &sigmas_m).to_bits(),
            engine::metric_cross(&gain_a, &gain_b, &sigmas_m).to_bits()
        );

        for x in [-3.0, 0.0, 1.0, 5.33, 12.0] {
            assert_eq!(facade::normal_q(x).to_bits(), engine::normal_q(x).to_bits());
        }
        for p in [1.0e-9, 1.0e-7, 0.05, 0.5, 0.999] {
            assert_eq!(
                facade::normal_q_inv(p).map(f64::to_bits),
                engine::normal_q_inv(p).map(f64::to_bits)
            );
            assert_eq!(
                facade::erfc_inv(p).map(f64::to_bits),
                engine::erfc_inv(p).map(f64::to_bits)
            );
        }
    }
}

mod tolerances {
    use sidereon::tolerances as facade;
    use sidereon_core::tolerances as engine;

    #[test]
    fn thresholds_match_the_engine() {
        let thresholds = [
            (
                "FREQUENCY_MATCH_EPS_HZ",
                facade::FREQUENCY_MATCH_EPS_HZ,
                engine::FREQUENCY_MATCH_EPS_HZ,
            ),
            (
                "FREQUENCY_DENOMINATOR_EPS_HZ",
                facade::FREQUENCY_DENOMINATOR_EPS_HZ,
                engine::FREQUENCY_DENOMINATOR_EPS_HZ,
            ),
            (
                "WHOLE_SECOND_EPS_S",
                facade::WHOLE_SECOND_EPS_S,
                engine::WHOLE_SECOND_EPS_S,
            ),
            (
                "ECCENTRICITY_ZERO_EPS",
                facade::ECCENTRICITY_ZERO_EPS,
                engine::ECCENTRICITY_ZERO_EPS,
            ),
            (
                "VECTOR_NORM_ZERO_EPS",
                facade::VECTOR_NORM_ZERO_EPS,
                engine::VECTOR_NORM_ZERO_EPS,
            ),
            (
                "YAW_SINGULARITY_EPS_RAD",
                facade::YAW_SINGULARITY_EPS_RAD,
                engine::YAW_SINGULARITY_EPS_RAD,
            ),
            (
                "GLONASS_TIME_EPS_S",
                facade::GLONASS_TIME_EPS_S,
                engine::GLONASS_TIME_EPS_S,
            ),
            (
                "DOPPLER_GRID_EDGE_EPS_HZ",
                facade::DOPPLER_GRID_EDGE_EPS_HZ,
                engine::DOPPLER_GRID_EDGE_EPS_HZ,
            ),
            (
                "SBAS_IGP_COORD_EPS_DEG",
                facade::SBAS_IGP_COORD_EPS_DEG,
                engine::SBAS_IGP_COORD_EPS_DEG,
            ),
            (
                "PPP_FREQUENCY_REL_EPS",
                facade::PPP_FREQUENCY_REL_EPS,
                engine::PPP_FREQUENCY_REL_EPS,
            ),
            (
                "PPP_FREQUENCY_ABS_EPS_HZ",
                facade::PPP_FREQUENCY_ABS_EPS_HZ,
                engine::PPP_FREQUENCY_ABS_EPS_HZ,
            ),
            (
                "LAMBDA_REDUCTION_EPS",
                facade::LAMBDA_REDUCTION_EPS,
                engine::LAMBDA_REDUCTION_EPS,
            ),
            (
                "REDUCED_ORBIT_SOLVER_TOL",
                facade::REDUCED_ORBIT_SOLVER_TOL,
                engine::REDUCED_ORBIT_SOLVER_TOL,
            ),
            (
                "REDUCED_ORBIT_KEPLER_STEP_EPS_RAD",
                facade::REDUCED_ORBIT_KEPLER_STEP_EPS_RAD,
                engine::REDUCED_ORBIT_KEPLER_STEP_EPS_RAD,
            ),
            (
                "PIVOT_EPSILON",
                facade::PIVOT_EPSILON,
                engine::PIVOT_EPSILON,
            ),
        ];
        for (name, through_facade, through_engine) in thresholds {
            assert_eq!(through_facade.to_bits(), through_engine.to_bits(), "{name}");
            assert!(through_facade > 0.0, "{name}");
        }
        assert_eq!(
            facade::PIVOT_EPSILON.to_bits(),
            sidereon::astro::tolerances::PIVOT_EPSILON.to_bits()
        );
    }
}

mod engine_error {
    use super::*;
    use sidereon::ephemeris::{EphemerisSource, PositionClock};
    use sidereon::Validated;

    /// A source whose fallible lookup is written against the facade's names.
    struct Refusing;

    impl EphemerisSource for Refusing {
        fn position_clock_at_j2000_s(
            &self,
            _sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            Some(([26_560_000.0, 0.0, 0.0], 1.0e-6))
        }

        fn try_position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> sidereon::CoreResult<Option<Validated<PositionClock>>> {
            Err(sidereon::CoreError::UnknownSatellite(sat))
        }
    }

    #[test]
    fn engine_error_and_result_are_the_engine_types() {
        let sat = gps(7);
        let refused = Refusing.try_position_clock_at_j2000_s(sat, 0.0);
        let error: sidereon::CoreError = refused.expect_err("the source refuses");
        let engine_error: sidereon_core::Error = error.clone();
        assert_eq!(error, engine_error);
        assert_eq!(error, sidereon_core::Error::UnknownSatellite(sat));

        let through_alias: sidereon::CoreResult<u8> = sidereon_core::Result::Ok(3);
        assert_eq!(through_alias, Ok(3));

        match sidereon::load_sp3(b"not a valid sp3 file") {
            Err(sidereon::Error::Sp3(inner)) => {
                let inner: sidereon::CoreError = inner;
                assert!(matches!(inner, sidereon::CoreError::Parse(_)), "{inner:?}");
            }
            other => panic!("expected an SP3 parse error, got {:?}", other.map(|_| ())),
        }
    }
}

#[cfg(sidereon_repo_tests)]
mod issue_aware_broadcast {
    use super::*;
    use sidereon::ephemeris::{BroadcastEphemeris, EphemerisSource};
    use sidereon::sbas::{IssueAwareBroadcast, SbasCorrectedEphemeris, SbasCorrectionStore};

    const NAV: &str =
        include_str!("../../sidereon-core/tests/fixtures/nav/BRDC00IGS_R_20261330000_ZIM2_GPS.rnx");

    /// A source that implements the trait with the facade's names only.
    struct Wrapped(BroadcastEphemeris);

    impl EphemerisSource for Wrapped {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            self.0.position_clock_at_j2000_s(sat, t_j2000_s)
        }
    }

    impl IssueAwareBroadcast for Wrapped {
        fn state_by_iode_at(
            &self,
            sat: GnssSatelliteId,
            iode: u8,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            IssueAwareBroadcast::state_by_iode_at(&self.0, sat, iode, t_j2000_s)
        }
    }

    fn state_bits(state: ([f64; 3], f64)) -> ([u64; 3], u64) {
        (vec_bits(state.0), state.1.to_bits())
    }

    #[test]
    fn issue_selected_states_match_the_engine() {
        let broadcast = sidereon::parse_rinex_nav(NAV).expect("NAV fixture");
        let record = broadcast
            .records()
            .iter()
            .find(|record| record.satellite_id.system == GnssSystem::Gps)
            .expect("a GPS record");
        let sat = record.satellite_id;
        let iode = u8::try_from(record.issue_of_data.expect("GPS issue of data").issue)
            .expect("GPS IODE fits eight bits");
        let t_j2000_s = f64::from(record.toe.week) * sidereon::constants::SECONDS_PER_WEEK
            + record.toe.tow_s
            - sidereon::constants::GPS_EPOCH_TO_J2000_S
            + 600.0;

        let through_facade = <BroadcastEphemeris as IssueAwareBroadcast>::state_by_iode_at(
            &broadcast, sat, iode, t_j2000_s,
        )
        .expect("state through the facade trait");
        let through_engine =
            <BroadcastEphemeris as sidereon_core::sbas::IssueAwareBroadcast>::state_by_iode_at(
                &broadcast, sat, iode, t_j2000_s,
            )
            .expect("state through the engine trait");
        assert_eq!(state_bits(through_facade), state_bits(through_engine));
        assert_eq!(
            IssueAwareBroadcast::state_by_iode_at(
                &broadcast,
                sat,
                iode.wrapping_add(101),
                t_j2000_s
            ),
            None
        );

        let wrapped = Wrapped(sidereon::parse_rinex_nav(NAV).expect("NAV fixture"));
        let facade_dyn: &dyn IssueAwareBroadcast = &wrapped;
        let engine_dyn: &dyn sidereon_core::sbas::IssueAwareBroadcast = &wrapped;
        assert_eq!(
            facade_dyn
                .state_by_iode_at(sat, iode, t_j2000_s)
                .map(state_bits),
            Some(state_bits(through_engine))
        );
        let group_delay = |state: Option<([f64; 3], f64, Option<f64>)>| {
            state.map(|(position, clock, delay)| {
                (vec_bits(position), clock.to_bits(), delay.map(f64::to_bits))
            })
        };
        assert_eq!(
            group_delay(facade_dyn.state_group_delay_by_iode_at(sat, iode, t_j2000_s)),
            group_delay(engine_dyn.state_group_delay_by_iode_at(sat, iode, t_j2000_s))
        );
        assert!(facade_dyn
            .state_group_delay_by_iode_at(sat, iode, t_j2000_s)
            .is_some());
        assert_eq!(facade_dyn.velocity_by_iode_at(sat, iode, t_j2000_s), None);
        assert_eq!(
            IssueAwareBroadcast::velocity_by_iode_at(&broadcast, sat, iode, t_j2000_s)
                .map(vec_bits),
            sidereon_core::sbas::IssueAwareBroadcast::velocity_by_iode_at(
                &broadcast, sat, iode, t_j2000_s
            )
            .map(vec_bits)
        );

        // The SBAS-corrected source accepts either as its broadcast input.
        let store = SbasCorrectionStore::new();
        let geo = GnssSatelliteId::new(GnssSystem::Sbas, 33).expect("valid SBAS satellite");
        let from_store = SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        let from_wrapped = SbasCorrectedEphemeris::new(&wrapped, &store, geo);
        let engine_source =
            sidereon_core::sbas::SbasCorrectedEphemeris::new(&broadcast, &store, geo);
        assert_eq!(
            from_store
                .position_clock_at_j2000_s(sat, t_j2000_s)
                .map(state_bits),
            engine_source
                .position_clock_at_j2000_s(sat, t_j2000_s)
                .map(state_bits)
        );
        assert_eq!(
            from_wrapped
                .position_clock_at_j2000_s(sat, t_j2000_s)
                .map(state_bits),
            engine_source
                .position_clock_at_j2000_s(sat, t_j2000_s)
                .map(state_bits)
        );
    }
}
