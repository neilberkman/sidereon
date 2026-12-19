use super::*;
use crate::navigation::lnav::{self, LnavNumber, LnavOptions, LnavParams};

/// A source that evaluates one record everywhere, by the evaluator of its message.
struct RecordSource {
    record: BroadcastRecord,
    /// Whether the clock leaves the relativistic term to the user, as a precise
    /// product clock does, and states it through `clock_relativity_for_state_s`.
    precise_clock: bool,
    /// The source has no state after this epoch.
    last_j2000_s: f64,
    time_scale: Option<TimeScale>,
    relativity_unavailable: bool,
    refuse: bool,
}

impl RecordSource {
    fn new(record: BroadcastRecord) -> Self {
        Self {
            record,
            precise_clock: false,
            last_j2000_s: f64::INFINITY,
            time_scale: Some(TimeScale::Gpst),
            relativity_unavailable: false,
            refuse: false,
        }
    }

    fn state(&self, t_j2000_s: f64) -> Option<SatelliteState> {
        if t_j2000_s > self.last_j2000_s {
            return None;
        }
        let tk_s = t_j2000_s - week_tow_j2000_s(self.record.toe);
        let rates = self.record.cnav.map(|cnav| CnavRates {
            adot_m_s: cnav.adot_m_s,
            delta_n0_dot_rad_s2: cnav.delta_n0_dot_rad_s2,
        });
        evaluate(
            &self.record.elements,
            rates.as_ref(),
            &self.record.clock,
            tk_s,
            tk_s,
        )
    }
}

impl EphemerisSource for RecordSource {
    fn query_time_scale(&self) -> Option<TimeScale> {
        self.time_scale
    }

    fn position_clock_at_j2000_s(
        &self,
        _sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        let state = self.state(t_j2000_s)?;
        let clock_s = if self.precise_clock {
            state.clock.dt_clock_poly_s
        } else {
            state.clock.dt_clock_poly_s + state.clock.dt_rel_s
        };
        Some(([state.orbit.x_m, state.orbit.y_m, state.orbit.z_m], clock_s))
    }

    fn try_position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<Option<crate::astro::time::Validated<crate::spp::PositionClock>>, crate::Error>
    {
        if self.refuse {
            return Err(crate::Error::Parse("refused".to_string()));
        }
        Ok(self
            .position_clock_at_j2000_s(sat, t_j2000_s)
            .map(crate::astro::time::Validated::ok))
    }

    fn clock_relativity_for_state_s(
        &self,
        _sat: GnssSatelliteId,
        t_j2000_s: f64,
        _position_m: [f64; 3],
    ) -> ClockRelativity {
        if self.relativity_unavailable {
            return ClockRelativity::Unavailable;
        }
        match self.state(t_j2000_s) {
            Some(state) if self.precise_clock => ClockRelativity::Term(state.clock.dt_rel_s),
            _ => ClockRelativity::NotApplicable,
        }
    }
}

fn g01() -> GnssSatelliteId {
    GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid GPS satellite")
}

fn gps_time(week: u32, tow_s: f64) -> GnssWeekTow {
    GnssWeekTow::new(TimeScale::Gpst, week, tow_s).expect("valid week and time of week")
}

/// The G01 LNAV record of 2026-06-29 02:00:00 GPST as the DLR broadcast product
/// `BRD400DLR_S_20261800000_01D_MN.rnx` states it, to its thirteen digits.
fn g01_lnav_stated() -> BroadcastRecord {
    let toe = gps_time(2425, 93_600.0);
    let parameters = OrbitParameters {
        elements: KeplerianElements {
            sqrt_a: 5.153_606_090_546e3,
            e: 1.796_920_900_233e-3,
            m0: -3.018_200_547_505,
            delta_n: 4.504_830_501_415e-9,
            omega0: 1.006_189_478_276,
            i0: 9.570_913_801_148e-1,
            omega: 2.057_624_824_219e-1,
            omega_dot: -8.280_702_067_336e-9,
            idot: 2.317_953_694_933e-10,
            cuc: 4.941_597_580_910e-6,
            cus: 1.812_353_730_202e-6,
            crc: 3.425_937_5e2,
            crs: 9.481_25e1,
            cic: -1.676_380_634_308e-8,
            cis: 1.676_380_634_308e-8,
            toe_sow: toe.tow_s,
        },
        rates: None,
    };
    let clock = ClockPolynomial {
        af0: 2.357_442_863_286e-4,
        af1: -9.890_754_881_781e-12,
        af2: 0.0,
        toc_sow: toe.tow_s,
    };
    fitted_record(
        BroadcastFitMessage::GpsLnav,
        g01(),
        toe,
        &parameters,
        clock,
        14_400.0,
    )
}

/// The G01 CNAV record of 2026-06-29 01:30:00 GPST from the same product.
fn g01_cnav_stated() -> BroadcastRecord {
    let toe = gps_time(2425, 91_800.0);
    let parameters = OrbitParameters {
        elements: KeplerianElements {
            sqrt_a: 5.153_605_301_108e3,
            e: 1.797_238_946_892e-3,
            m0: 3.002_905_234_279,
            delta_n: 4.521_259_757_188e-9,
            omega0: 1.006_204_385_411,
            i0: 9.570_909_719_607e-1,
            omega: 2.052_880_215_158e-1,
            omega_dot: -8.278_859_796_934e-9,
            idot: 2.317_953_694_933e-10,
            cuc: 4.973_262_548_447e-6,
            cus: 1.971_609_890_461e-6,
            crc: 3.388_320_312_5e2,
            crs: 9.717_187_5e1,
            cic: -1.490_116_119_385e-8,
            cis: 1.676_380_634_308e-8,
            toe_sow: toe.tow_s,
        },
        rates: Some(CnavRates {
            adot_m_s: 2.273_559_570_312e-3,
            delta_n0_dot_rad_s2: -2.846_972_661_500e-14,
        }),
    };
    let clock = ClockPolynomial {
        af0: 2.357_618_359_383e-4,
        af1: -9.851_675_031_314e-12,
        af2: 0.0,
        toc_sow: toe.tow_s,
    };
    fitted_record(
        BroadcastFitMessage::GpsCnav,
        g01(),
        toe,
        &parameters,
        clock,
        10_800.0,
    )
}

fn transmitted(stated: &BroadcastRecord) -> BroadcastRecord {
    quantize_broadcast_record(stated).expect("stated record is within its fields")
}

fn element_bits(elements: &KeplerianElements) -> [u64; 16] {
    [
        elements.sqrt_a,
        elements.e,
        elements.m0,
        elements.delta_n,
        elements.omega0,
        elements.i0,
        elements.omega,
        elements.omega_dot,
        elements.idot,
        elements.cuc,
        elements.cus,
        elements.crc,
        elements.crs,
        elements.cic,
        elements.cis,
        elements.toe_sow,
    ]
    .map(f64::to_bits)
}

fn clock_bits(clock: &ClockPolynomial) -> [u64; 4] {
    [clock.af0, clock.af1, clock.af2, clock.toc_sow].map(f64::to_bits)
}

fn rate_bits(record: &BroadcastRecord) -> Option<[u64; 2]> {
    record
        .cnav
        .map(|cnav| [cnav.adot_m_s, cnav.delta_n0_dot_rad_s2].map(f64::to_bits))
}

fn assert_same_parameters(actual: &BroadcastRecord, expected: &BroadcastRecord) {
    assert_eq!(
        element_bits(&actual.elements),
        element_bits(&expected.elements)
    );
    assert_eq!(clock_bits(&actual.clock), clock_bits(&expected.clock));
    assert_eq!(rate_bits(actual), rate_bits(expected));
}

fn assert_zero_accuracy(accuracy: &BroadcastFitAccuracy) {
    for value in [
        accuracy.position_max_m,
        accuracy.position_rms_m,
        accuracy.orbit_ure_max_m,
        accuracy.orbit_ure_rms_m,
        accuracy.clock_max_m,
        accuracy.clock_rms_m,
        accuracy.ure_max_m,
        accuracy.ure_rms_m,
    ] {
        assert_eq!(value, 0.0);
    }
}

/// Samples of a transmitted LNAV record have an exact answer: the record. The
/// solution in binary64 is within nanometres of the samples, and placing its fields
/// on the transmitted grid gives the record back bit for bit.
#[test]
fn fit_recovers_the_lnav_record_its_samples_came_from() {
    let record = transmitted(&g01_lnav_stated());
    let source = RecordSource::new(record);
    let fit = fit_broadcast_ephemeris(&source, g01(), record.toe, &BroadcastFitOptions::default())
        .expect("fit converges");

    assert!(fit.status > 0);
    assert_eq!(fit.sample_count, 49);
    assert!(fit.float.accuracy.position_max_m < 1.0e-6);
    assert!(fit.float.accuracy.clock_max_m < 1.0e-6);
    assert_same_parameters(&fit.quantized.record, &record);
    assert_zero_accuracy(&fit.quantized.accuracy);
    assert_eq!(fit.quantized.record.message, NavMessage::GpsLnav);
    assert_eq!(fit.quantized.record.toe, record.toe);
    assert_eq!(fit.quantized.record.toc, record.toe);
    assert_eq!(fit.quantized.record.fit_interval_s, Some(14_400.0));
    assert!(fit.quantized.record.cnav.is_none());
}

/// The same for CNAV, with its two rate terms and a clock drift rate of three
/// units of its scale factor.
#[test]
fn fit_recovers_the_cnav_record_its_samples_came_from() {
    let mut stated = g01_cnav_stated();
    stated.clock.af2 = 3.0 * two_pow(-60);
    let record = transmitted(&stated);
    let source = RecordSource::new(record);
    let options = BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav);
    assert_eq!(options.fit_interval_s, 10_800.0);
    let fit = fit_broadcast_ephemeris(&source, g01(), record.toe, &options).expect("fit converges");

    assert!(fit.status > 0);
    assert_eq!(fit.sample_count, 37);
    assert!(fit.float.accuracy.position_max_m < 1.0e-6);
    assert_same_parameters(&fit.quantized.record, &record);
    assert_zero_accuracy(&fit.quantized.accuracy);
    assert_eq!(fit.quantized.record.message, NavMessage::GpsCnav);
    assert_eq!(fit.quantized.record.fit_interval_s, None);
    assert_eq!(fit.quantized.record.issue_of_data, None);
}

/// With the eccentricity at two millionths the perigee is barely defined; the
/// unknowns `e·cos ω` and `e·sin ω` keep the solve regular, and the record still
/// comes back.
#[test]
fn fit_recovers_a_nearly_circular_orbit() {
    let mut stated = g01_lnav_stated();
    stated.elements.e = 20_000.0 * two_pow(-33);
    let record = transmitted(&stated);
    let source = RecordSource::new(record);
    let fit = fit_broadcast_ephemeris(&source, g01(), record.toe, &BroadcastFitOptions::default())
        .expect("fit converges");

    assert!(fit.float.accuracy.position_max_m < 1.0e-6);
    assert_same_parameters(&fit.quantized.record, &record);
}

/// A precise product clock leaves the relativistic term to the user and states it
/// through `clock_relativity_for_state_s`; a broadcast clock carries it. The fit
/// reads both as the clock the user applies, so the two give the same set.
#[test]
fn source_clock_relativity_is_applied_before_the_polynomial_fit() {
    let record = transmitted(&g01_lnav_stated());
    let carrying = RecordSource::new(record);
    let mut precise = RecordSource::new(record);
    precise.precise_clock = true;
    let options = BroadcastFitOptions::default();
    let from_carrying =
        fit_broadcast_ephemeris(&carrying, g01(), record.toe, &options).expect("fit converges");
    let from_precise =
        fit_broadcast_ephemeris(&precise, g01(), record.toe, &options).expect("fit converges");

    assert_same_parameters(&from_precise.float.record, &from_carrying.float.record);
    assert_same_parameters(&from_precise.quantized.record, &record);
}

fn float(value: f64) -> LnavNumber {
    LnavNumber::Float(value)
}

/// The LNAV grid is the one the subframe codec transmits: encoding a record's
/// values into subframes 1 to 3, decoding them and building the record a receiver
/// holds gives the fields `quantize_broadcast_record` gives, bit for bit.
#[test]
fn lnav_quantization_is_the_grid_of_the_subframe_codec() {
    let stated = g01_lnav_stated();
    let semicircles = |radians: f64| float(radians / core::f64::consts::PI);
    let elements = &stated.elements;
    let params = LnavParams {
        week_number: LnavNumber::Int(i64::from(stated.week % 1024)),
        l2_code: LnavNumber::Int(0),
        l2_p_data_flag: LnavNumber::Int(0),
        ura_index: LnavNumber::Int(0),
        sv_health: LnavNumber::Int(0),
        iodc: LnavNumber::Int(0),
        tgd: float(0.0),
        toc: float(stated.clock.toc_sow),
        af0: float(stated.clock.af0),
        af1: float(stated.clock.af1),
        af2: float(stated.clock.af2),
        iode: LnavNumber::Int(0),
        crs: float(elements.crs),
        delta_n: semicircles(elements.delta_n),
        m0: semicircles(elements.m0),
        cuc: float(elements.cuc),
        eccentricity: float(elements.e),
        cus: float(elements.cus),
        sqrt_a: float(elements.sqrt_a),
        toe: float(elements.toe_sow),
        fit_interval_flag: LnavNumber::Int(0),
        aodo: LnavNumber::Int(0),
        cic: float(elements.cic),
        omega0: semicircles(elements.omega0),
        cis: float(elements.cis),
        i0: semicircles(elements.i0),
        crc: float(elements.crc),
        omega: semicircles(elements.omega),
        omega_dot: semicircles(elements.omega_dot),
        idot: semicircles(elements.idot),
    };
    let options = LnavOptions::new(
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
    );
    let subframes = lnav::encode(&params, &options).expect("values fit their fields");
    let decoded = lnav::decode(&subframes[0], &subframes[1], &subframes[2])
        .expect("subframes pass their checks");
    let received =
        BroadcastRecord::from_lnav(&decoded, g01(), stated.week).expect("a usable LNAV record");

    let quantized = transmitted(&stated);
    assert_eq!(
        element_bits(&quantized.elements),
        element_bits(&received.elements)
    );
    assert_eq!(clock_bits(&quantized.clock), clock_bits(&received.clock));
    // The stated values are the transmitted ones to thirteen digits, so the grid
    // moves each by less than that.
    assert!((quantized.elements.sqrt_a - elements.sqrt_a).abs() < 1.0e-8);
    assert!((quantized.elements.m0 - elements.m0).abs() < 1.0e-11);
}

#[test]
fn quantization_leaves_a_transmitted_record_unchanged() {
    for stated in [g01_lnav_stated(), g01_cnav_stated()] {
        let once = transmitted(&stated);
        let twice = transmitted(&once);
        assert_same_parameters(&twice, &once);
        assert_eq!(twice, once);
    }
}

/// The CNAV fields that are stated against a reference value: `ΔA` against
/// `A_ref` and `ΔΩ̇` against `Ω̇_ref`.
#[test]
fn cnav_quantization_states_the_axis_and_node_rate_against_their_references() {
    let stated = g01_cnav_stated();
    let record = transmitted(&stated);

    let delta_a = record.elements.sqrt_a * record.elements.sqrt_a - GPS_CNAV_A_REF_M;
    let delta_a_count = (delta_a / two_pow(-9)).round();
    assert_eq!(delta_a_count, -31_949.0);
    assert_eq!(
        record.elements.sqrt_a.to_bits(),
        (GPS_CNAV_A_REF_M + delta_a_count * two_pow(-9))
            .sqrt()
            .to_bits()
    );

    let delta_omega_dot_count = ((record.elements.omega_dot / core::f64::consts::PI
        - GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S)
        / two_pow(-44))
    .round();
    assert_eq!(delta_omega_dot_count, -620.0);
    assert_eq!(
        record.elements.omega_dot.to_bits(),
        ((GPS_CNAV_OMEGA_DOT_REF_SEMICIRCLES_S + delta_omega_dot_count * two_pow(-44))
            * core::f64::consts::PI)
            .to_bits()
    );

    let cnav = record.cnav.expect("CNAV extension");
    assert_eq!(cnav.adot_m_s.to_bits(), (4_768.0 * two_pow(-21)).to_bits());
    assert_eq!(
        cnav.delta_n0_dot_rad_s2.to_bits(),
        (-1_306.0 * two_pow(-57) * core::f64::consts::PI).to_bits()
    );
    assert_eq!(
        record.clock.af0.to_bits(),
        (8_100_715.0 * two_pow(-35)).to_bits()
    );
    // Everything the fit does not estimate is kept.
    assert_eq!(cnav.top, stated.cnav.expect("CNAV extension").top);
    assert_eq!(record.group_delays, stated.group_delays);
}

#[test]
fn field_ranges_are_the_bit_widths() {
    assert_eq!(two_pow(-19).to_bits(), (1.0_f64 / 524_288.0).to_bits());
    assert_eq!(two_pow(4), 16.0);
    assert_eq!(two_pow(0), 1.0);
    assert_eq!(LNAV_AF0.range(), (-2_097_152.0, 2_097_151.0));
    assert_eq!(LNAV_AF2.range(), (-128.0, 127.0));
    assert_eq!(LNAV_SQRT_A.range(), (0.0, 4_294_967_295.0));
    assert_eq!(CNAV_E.range(), (0.0, 8_589_934_591.0));
    assert_eq!(CNAV_DELTA_A.range(), (-33_554_432.0, 33_554_431.0));

    // The ends of a two's-complement field are held; one unit past either is not.
    let lsb = two_pow(-55);
    assert_eq!(LNAV_AF2.quantize(127.0 * lsb, 0.0), Ok(127.0 * lsb));
    assert_eq!(LNAV_AF2.quantize(-128.0 * lsb, 0.0), Ok(-128.0 * lsb));
    assert!(LNAV_AF2.quantize(128.0 * lsb, 0.0).is_err());
    assert!(LNAV_AF2.quantize(-129.0 * lsb, 0.0).is_err());
    // A halfway value goes away from zero.
    assert_eq!(LNAV_AF2.quantize(2.5 * lsb, 0.0), Ok(3.0 * lsb));
    assert_eq!(LNAV_AF2.quantize(-2.5 * lsb, 0.0), Ok(-3.0 * lsb));
    assert!(LNAV_E.quantize(-two_pow(-33), 0.0).is_err());
}

#[test]
fn quantization_refuses_a_value_outside_its_field() {
    let refused = |edit: fn(&mut BroadcastRecord)| {
        let mut record = g01_lnav_stated();
        edit(&mut record);
        quantize_broadcast_record(&record)
    };
    assert_eq!(
        refused(|record| record.clock.af0 = 1.0e-3),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "af0",
            value: 1.0e-3
        })
    );
    assert_eq!(
        refused(|record| record.elements.e = 0.5),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "e",
            value: 0.5
        })
    );
    assert_eq!(
        refused(|record| record.elements.idot = 1.0e-8),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "idot",
            value: 1.0e-8
        })
    );
    assert!(matches!(
        refused(|record| record.elements.crc = f64::NAN),
        Err(BroadcastQuantizeError::OutOfRange { field: "crc", .. })
    ));
    assert!(matches!(
        refused(|record| record.elements.omega0 = f64::INFINITY),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "omega0",
            ..
        })
    ));

    let mut cnav = g01_cnav_stated();
    cnav.elements.sqrt_a = 5_300.0;
    assert_eq!(
        quantize_broadcast_record(&cnav),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "delta_a",
            value: 5_300.0
        })
    );
}

/// `M0`, `Ω0` and `ω` are angles: a whole turn away is the same angle, and half a
/// turn is stated at the negative end of the field, the only end it holds.
#[test]
fn an_angle_is_stated_within_half_a_turn_of_zero() {
    let pi = core::f64::consts::PI;
    assert_eq!(
        LNAV_M0.quantize_angle(pi).map(f64::to_bits),
        Ok((-pi).to_bits())
    );
    assert_eq!(
        LNAV_M0.quantize_angle(-pi).map(f64::to_bits),
        Ok((-pi).to_bits())
    );
    let quarter = LNAV_OMEGA.quantize_angle(0.5 * pi).expect("in range");
    assert_eq!(quarter.to_bits(), (0.5 * pi).to_bits());
    let turned = LNAV_OMEGA
        .quantize_angle(0.5 * pi + 2.0 * pi)
        .expect("in range");
    assert!((turned - quarter).abs() <= two_pow(-31) * pi);
    // The inclination is not brought back by a turn.
    assert!(LNAV_I0.quantize_semicircles(1.5 * pi).is_err());
}

#[test]
fn quantization_refuses_records_it_has_no_grid_for() {
    let mut off_grid = g01_lnav_stated();
    off_grid.elements.toe_sow = 93_608.0;
    assert_eq!(
        quantize_broadcast_record(&off_grid),
        Err(BroadcastQuantizeError::ReferenceTime {
            field: "toe",
            tow_s: 93_608.0,
            step_s: 16.0
        })
    );
    // 93 600 s is on the LNAV grid and on the CNAV grid; 93 616 s is on the LNAV
    // grid alone.
    let mut cnav = g01_cnav_stated();
    cnav.clock.toc_sow = 93_616.0;
    assert_eq!(
        quantize_broadcast_record(&cnav),
        Err(BroadcastQuantizeError::ReferenceTime {
            field: "toc",
            tow_s: 93_616.0,
            step_s: 300.0
        })
    );

    let mut galileo = g01_lnav_stated();
    galileo.satellite_id = GnssSatelliteId::new(GnssSystem::Galileo, 1).expect("valid satellite");
    assert!(matches!(
        quantize_broadcast_record(&galileo),
        Err(BroadcastQuantizeError::UnsupportedRecord { .. })
    ));
    let mut mismatched = g01_lnav_stated();
    mismatched.message = NavMessage::GpsCnav;
    assert_eq!(
        quantize_broadcast_record(&mismatched),
        Err(BroadcastQuantizeError::UnsupportedRecord {
            satellite: g01(),
            message: NavMessage::GpsCnav
        })
    );
}

#[test]
fn sample_offsets_span_the_fit_interval() {
    let offsets = sample_offsets(14_400.0, 300.0).expect("enough samples");
    assert_eq!(offsets.len(), 49);
    assert_eq!(offsets[0], -7_200.0);
    assert_eq!(offsets[24], 0.0);
    assert_eq!(offsets[48], 7_200.0);

    // A step that does not divide the interval: the last sample is at its end.
    assert_eq!(
        sample_offsets(2_000.0, 300.0).expect("enough samples"),
        [-1_000.0, -700.0, -400.0, -100.0, 200.0, 500.0, 800.0, 1_000.0]
    );
    assert_eq!(
        sample_offsets(1_000.0, 300.0),
        Err(BroadcastFitError::TooFewSamples {
            samples: 5,
            needed: 6
        })
    );
    assert!(matches!(
        sample_offsets(604_800.0, 1.0),
        Err(BroadcastFitError::InvalidInput {
            field: "sample_step_s",
            ..
        })
    ));
}

#[test]
fn fit_refuses_inputs_outside_its_domain() {
    let record = transmitted(&g01_lnav_stated());
    let source = RecordSource::new(record);
    let options = BroadcastFitOptions::default();
    let fit = |satellite, toe, options: &BroadcastFitOptions| {
        fit_broadcast_ephemeris(&source, satellite, toe, options)
    };

    let e01 = GnssSatelliteId::new(GnssSystem::Galileo, 1).expect("valid satellite");
    assert_eq!(
        fit(e01, record.toe, &options),
        Err(BroadcastFitError::NotGps(e01))
    );
    let galileo_time =
        GnssWeekTow::new(TimeScale::Gst, 2425, 93_600.0).expect("valid week and time of week");
    assert!(matches!(
        fit(g01(), galileo_time, &options),
        Err(BroadcastFitError::InvalidInput {
            field: "toe.system",
            ..
        })
    ));
    // The LNAV reference time has a 16 s grid and the CNAV one a 300 s grid.
    assert_eq!(
        fit(g01(), gps_time(2425, 93_608.0), &options),
        Err(BroadcastFitError::ReferenceTimeNotRepresentable {
            tow_s: 93_608.0,
            step_s: 16.0
        })
    );
    assert_eq!(
        fit(
            g01(),
            gps_time(2425, 93_616.0),
            &BroadcastFitOptions::for_message(BroadcastFitMessage::GpsCnav)
        ),
        Err(BroadcastFitError::ReferenceTimeNotRepresentable {
            tow_s: 93_616.0,
            step_s: 300.0
        })
    );
    assert!(matches!(
        fit(g01(), gps_time(2425, 604_800.0), &options),
        Err(BroadcastFitError::ReferenceTimeNotRepresentable { .. })
    ));

    type Edit = fn(&mut BroadcastFitOptions);
    let edits: [(&str, Edit); 8] = [
        ("fit_interval_s", |options| options.fit_interval_s = 0.0),
        ("fit_interval_s", |options| {
            options.fit_interval_s = f64::NAN
        }),
        ("fit_interval_s", |options| {
            options.fit_interval_s = 604_801.0
        }),
        ("sample_step_s", |options| options.sample_step_s = -1.0),
        ("ftol", |options| options.ftol = -1.0e-9),
        ("xtol", |options| options.xtol = f64::INFINITY),
        ("gtol", |options| options.gtol = f64::NAN),
        ("max_nfev", |options| options.max_nfev = 0),
    ];
    for (field, edit) in edits {
        let mut edited = options.clone();
        edit(&mut edited);
        match fit(g01(), record.toe, &edited) {
            Err(BroadcastFitError::InvalidInput { field: named, .. }) => assert_eq!(named, field),
            other => panic!("{field}: {other:?}"),
        }
    }

    let mut sparse = options.clone();
    sparse.sample_step_s = 3_600.0;
    assert_eq!(
        fit(g01(), record.toe, &sparse),
        Err(BroadcastFitError::TooFewSamples {
            samples: 5,
            needed: 6
        })
    );
}

#[test]
fn fit_reports_what_the_source_lacks() {
    let record = transmitted(&g01_lnav_stated());
    let toe_j2000_s = week_tow_j2000_s(record.toe);
    let options = BroadcastFitOptions::default();

    let mut gap = RecordSource::new(record);
    gap.last_j2000_s = toe_j2000_s + 3_600.0;
    assert_eq!(
        fit_broadcast_ephemeris(&gap, g01(), record.toe, &options),
        Err(BroadcastFitError::SourceGap {
            satellite: g01(),
            t_j2000_s: toe_j2000_s + 3_900.0
        })
    );

    let mut utc = RecordSource::new(record);
    utc.time_scale = Some(TimeScale::Utc);
    assert_eq!(
        fit_broadcast_ephemeris(&utc, g01(), record.toe, &options),
        Err(BroadcastFitError::UnsupportedTimeScale(TimeScale::Utc))
    );
    let mut undeclared = RecordSource::new(record);
    undeclared.time_scale = None;
    assert!(fit_broadcast_ephemeris(&undeclared, g01(), record.toe, &options).is_ok());

    let mut no_relativity = RecordSource::new(record);
    no_relativity.relativity_unavailable = true;
    assert_eq!(
        fit_broadcast_ephemeris(&no_relativity, g01(), record.toe, &options),
        Err(BroadcastFitError::ClockRelativityUnavailable {
            satellite: g01(),
            t_j2000_s: toe_j2000_s - 7_200.0
        })
    );

    let mut refusing = RecordSource::new(record);
    refusing.refuse = true;
    assert_eq!(
        fit_broadcast_ephemeris(&refusing, g01(), record.toe, &options),
        Err(BroadcastFitError::Source(crate::Error::Parse(
            "refused".to_string()
        )))
    );
}

/// One evaluation is the initial guess: the osculating elements at the reference
/// time. Their orbit departs from the samples by the perturbations the other nine
/// parameters describe, kilometres over two hours, and the fit so far is handed
/// back with the error.
#[test]
fn a_fit_out_of_evaluations_hands_back_the_fit_so_far() {
    let record = transmitted(&g01_lnav_stated());
    let source = RecordSource::new(record);
    let options = BroadcastFitOptions {
        max_nfev: 1,
        ..BroadcastFitOptions::default()
    };
    let Err(BroadcastFitError::DidNotConverge { result }) =
        fit_broadcast_ephemeris(&source, g01(), record.toe, &options)
    else {
        panic!("one evaluation does not converge");
    };
    assert_eq!(result.status, 0);
    assert_eq!(result.nfev, 1);
    let seed = &result.float.record.elements;
    assert_eq!(seed.delta_n, 0.0);
    assert_eq!(seed.omega_dot, 0.0);
    assert_eq!(seed.crc, 0.0);
    assert!((seed.sqrt_a - record.elements.sqrt_a).abs() < 1.0);
    assert!((seed.i0 - record.elements.i0).abs() < 1.0e-3);
    assert!(result.float.accuracy.position_max_m > 100.0);
    assert!(result.float.accuracy.position_max_m < 100_000.0);
}

/// A clock offset of two milliseconds is outside the 22-bit `af0` field. The
/// binary64 solution exists and comes back inside the error.
#[test]
fn a_set_outside_its_fields_hands_back_the_binary64_solution() {
    let mut stated = g01_lnav_stated();
    stated.clock.af0 = 2.0e-3;
    let source = RecordSource::new(stated);
    let Err(BroadcastFitError::NotRepresentable {
        source: field,
        float,
    }) = fit_broadcast_ephemeris(&source, g01(), stated.toe, &BroadcastFitOptions::default())
    else {
        panic!("a 2 ms clock offset has no LNAV representation");
    };
    assert!(matches!(
        field,
        BroadcastQuantizeError::OutOfRange { field: "af0", .. }
    ));
    assert!((float.record.clock.af0 - 2.0e-3).abs() < 1.0e-12);
    assert!(float.accuracy.position_max_m < 1.0e-6);
}

/// The record's own accuracy against a source that evaluates it is zero, with a
/// clock reference time an hour from the ephemeris reference time.
#[test]
fn record_accuracy_reads_the_record_about_its_own_reference_times() {
    let mut record = transmitted(&g01_lnav_stated());
    record.clock.toc_sow = record.elements.toe_sow - 3_600.0;
    record.toc = gps_time(record.toe.week, record.clock.toc_sow);
    let source = RecordSource {
        record: BroadcastRecord {
            // The source evaluates the clock about `toe`, so move the offset there.
            clock: ClockPolynomial {
                af0: record.clock.af0 + record.clock.af1 * 3_600.0,
                toc_sow: record.elements.toe_sow,
                ..record.clock
            },
            toc: record.toe,
            ..record
        },
        ..RecordSource::new(record)
    };
    let accuracy = broadcast_record_fit_accuracy(&source, &record, &BroadcastFitOptions::default())
        .expect("record has a state across the interval");
    assert_eq!(accuracy.position_max_m, 0.0);
    // The two polynomials are the same line stated about two epochs.
    assert!(accuracy.clock_max_m < 1.0e-6);

    let mut galileo = record;
    galileo.satellite_id = GnssSatelliteId::new(GnssSystem::Galileo, 1).expect("valid satellite");
    assert!(matches!(
        broadcast_record_fit_accuracy(&source, &galileo, &BroadcastFitOptions::default()),
        Err(BroadcastFitError::NotGps(_))
    ));
}
