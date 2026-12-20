use super::*;
use crate::navigation::lnav::{self, LnavNumber, LnavOptions, LnavParams};

/// A source that evaluates one record everywhere, by the evaluator of its message.
struct RecordSource {
    record: BroadcastRecord,
    /// Whether the clock leaves the relativistic term to the user, as a precise
    /// product clock does, and states it through `clock_relativity_for_state_s`.
    precise_clock: bool,
    /// The source has no state after this GPS-time epoch.
    last_j2000_s: f64,
    /// The scale the source states its epochs in: it is queried at the label of an
    /// instant in this scale and holds the state of that instant.
    time_scale: Option<TimeScale>,
    relativity_unavailable: bool,
    refuse: bool,
    /// Added to every position coordinate, metres.
    position_shift_m: f64,
    /// Every position is the geocentre.
    at_geocentre: bool,
}

/// The label of an instant of 2026-06-29 in `scale` less its GPS-time label,
/// seconds, to better than a millisecond for the scales a fixed offset defines and
/// to a few milliseconds for TCG, TDB and TCB.
///
/// - BeiDou time began 14 s behind GPS time and TAI is 19 s ahead of it.
/// - TT is TAI + 32.184 s.
/// - TAI - UTC has been 37 s since 2017-01-01 (IERS Bulletin C), so UTC is 18 s
///   behind GPS time, and GLONASS time is UTC + 3 h.
/// - TDB is within 1.7 ms of TT.
/// - TCG runs ahead of TT by `L_G = 6.969290134e-10` of the time since
///   1977-01-01 00:00:32.184 TT (IAU 2000 Resolution B1.9): 18 076 days and two
///   hours, 1.5618e9 s, give 1.088 s.
/// - TCB runs ahead of TDB by `L_B = 1.550519768e-8` of the same time (IAU 2006
///   Resolution B3), 24.216 s.
fn label_minus_gps_s(scale: TimeScale) -> f64 {
    match scale {
        TimeScale::Gpst | TimeScale::Qzsst | TimeScale::Gst => 0.0,
        TimeScale::Bdt => -14.0,
        TimeScale::Tai => 19.0,
        TimeScale::Tt | TimeScale::Tdb => 51.184,
        TimeScale::Utc => -18.0,
        TimeScale::Glonasst => 10_800.0 - 18.0,
        TimeScale::Tcg => 51.184 + 1.088,
        TimeScale::Tcb => 51.184 + 24.216,
    }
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
            position_shift_m: 0.0,
            at_geocentre: false,
        }
    }

    /// The GPS-time epoch of the instant the source states as `query_j2000_s`. In
    /// a scale with other labels than GPS time it is the whole second nearest the
    /// label less [`label_minus_gps_s`]: every epoch these tests read is a whole
    /// GPS second.
    fn gps_epoch_j2000_s(&self, query_j2000_s: f64) -> f64 {
        match self.time_scale.map(label_minus_gps_s) {
            None | Some(0.0) => query_j2000_s,
            Some(offset_s) => (query_j2000_s - offset_s).round(),
        }
    }

    fn state(&self, query_j2000_s: f64) -> Option<SatelliteState> {
        let t_j2000_s = self.gps_epoch_j2000_s(query_j2000_s);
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
        .ok()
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
        let position_m = if self.at_geocentre {
            [0.0; 3]
        } else {
            [state.orbit.x_m, state.orbit.y_m, state.orbit.z_m]
                .map(|coordinate_m| coordinate_m + self.position_shift_m)
        };
        Some((position_m, clock_s))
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

/// The ephemeris and clock values of `stated` as the input of the subframe codec.
fn lnav_params(stated: &BroadcastRecord) -> LnavParams {
    let semicircles = |radians: f64| float(radians / core::f64::consts::PI);
    let elements = &stated.elements;
    LnavParams {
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
    }
}

fn lnav_options() -> LnavOptions {
    LnavOptions::new(
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
        LnavNumber::Int(0),
    )
}

/// The record a receiver holds after `stated` is encoded into LNAV subframes 1 to
/// 3 and decoded from them.
fn through_the_subframe_codec(stated: &BroadcastRecord) -> BroadcastRecord {
    let subframes =
        lnav::encode(&lnav_params(stated), &lnav_options()).expect("values fit their fields");
    let decoded = lnav::decode(&subframes[0], &subframes[1], &subframes[2])
        .expect("subframes pass their checks");
    BroadcastRecord::from_lnav(&decoded, g01(), stated.week).expect("a usable LNAV record")
}

/// The LNAV grid is the one the subframe codec transmits: encoding a record's
/// values into subframes 1 to 3, decoding them and building the record a receiver
/// holds gives the fields `quantize_broadcast_record` gives, bit for bit.
#[test]
fn lnav_quantization_is_the_grid_of_the_subframe_codec() {
    let stated = g01_lnav_stated();
    let elements = &stated.elements;
    let received = through_the_subframe_codec(&stated);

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

/// A field holds an integer, and the integer zero decodes to positive zero. Every
/// two's complement field below is within half its scale factor below zero, and
/// each comes back as the positive zero the subframe codec gives, not as negative
/// zero.
#[test]
fn a_value_just_below_zero_is_the_positive_zero_of_the_subframe_codec() {
    let mut stated = g01_lnav_stated();
    // Half a scale factor: 2⁻³² semicircles = 7.3e-10 rad for the angles; 2⁻⁴⁴
    // semicircles/s = 1.8e-13 rad/s for the rates; 2⁻³⁰ = 9.3e-10 rad and 2⁻⁶ =
    // 0.016 m for the harmonics; 2⁻³² = 2.3e-10 s, 2⁻⁴⁴ = 5.7e-14 s/s and
    // 2⁻⁵⁶ = 1.4e-17 s/s² for the clock.
    stated.elements.m0 = -1.0e-10;
    stated.elements.omega0 = -1.0e-10;
    stated.elements.i0 = -1.0e-10;
    stated.elements.omega = -1.0e-10;
    stated.elements.delta_n = -1.0e-14;
    stated.elements.omega_dot = -1.0e-14;
    stated.elements.idot = -1.0e-14;
    stated.elements.cuc = -1.0e-10;
    stated.elements.cus = -1.0e-10;
    stated.elements.cic = -1.0e-10;
    stated.elements.cis = -1.0e-10;
    stated.elements.crc = -1.0e-3;
    stated.elements.crs = -1.0e-3;
    stated.clock.af0 = -1.0e-10;
    stated.clock.af1 = -1.0e-14;
    stated.clock.af2 = -1.0e-18;

    let received = through_the_subframe_codec(&stated);
    let quantized = transmitted(&stated);
    assert_eq!(
        element_bits(&quantized.elements),
        element_bits(&received.elements)
    );
    assert_eq!(clock_bits(&quantized.clock), clock_bits(&received.clock));
    let positive_zero = 0.0_f64.to_bits();
    let elements = element_bits(&quantized.elements);
    // Every element but `√A` and `e` (the first two) and `toe` (the last).
    assert_eq!(elements[2..15], [positive_zero; 13]);
    assert_eq!(clock_bits(&quantized.clock)[..3], [positive_zero; 3]);

    // The same value from just above zero.
    assert_eq!(
        LNAV_AF2.quantize(1.0e-18, 0.0).map(f64::to_bits),
        Ok(positive_zero)
    );
    assert_eq!(
        LNAV_AF2.quantize(-1.0e-18, 0.0).map(f64::to_bits),
        Ok(positive_zero)
    );
    assert_eq!(
        LNAV_IDOT.quantize_semicircles(-1.0e-14).map(f64::to_bits),
        Ok(positive_zero)
    );
    assert_eq!(
        LNAV_M0.quantize_angle(-1.0e-10).map(f64::to_bits),
        Ok(positive_zero)
    );
    assert_eq!(
        LNAV_M0.quantize_angle(-0.0).map(f64::to_bits),
        Ok(positive_zero)
    );
    // One unit below zero keeps its sign.
    assert_eq!(LNAV_AF2.quantize(-two_pow(-55), 0.0), Ok(-two_pow(-55)));
}

/// The unsigned fields `√A` and `e` hold no negative value. The subframe codec
/// refuses one however near zero, and so does the grid: a value within half a
/// scale factor below zero is not moved to zero. Negative zero is zero.
#[test]
fn an_unsigned_field_refuses_a_value_just_below_zero_as_the_subframe_codec_does() {
    type Edit = fn(&mut BroadcastRecord) -> f64;
    let edits: [(&str, Edit); 2] = [
        ("e", |record| {
            record.elements.e = -1.0e-11;
            record.elements.e
        }),
        ("sqrt_a", |record| {
            record.elements.sqrt_a = -1.0e-7;
            record.elements.sqrt_a
        }),
    ];
    for (field, edit) in edits {
        let mut stated = g01_lnav_stated();
        let value = edit(&mut stated);
        assert!(
            matches!(
                lnav::encode(&lnav_params(&stated), &lnav_options()),
                Err(lnav::LnavError::OutOfRange { .. })
            ),
            "{field}"
        );
        assert_eq!(
            quantize_broadcast_record(&stated),
            Err(BroadcastQuantizeError::OutOfRange { field, value })
        );
    }
    let mut cnav = g01_cnav_stated();
    cnav.elements.e = -1.0e-11;
    assert_eq!(
        quantize_broadcast_record(&cnav),
        Err(BroadcastQuantizeError::OutOfRange {
            field: "e",
            value: -1.0e-11
        })
    );

    let mut zero = g01_lnav_stated();
    zero.elements.e = -0.0;
    assert_eq!(
        transmitted(&zero).elements.e.to_bits(),
        through_the_subframe_codec(&zero).elements.e.to_bits()
    );
    assert_eq!(transmitted(&zero).elements.e.to_bits(), 0.0_f64.to_bits());
}

/// The CNAV fields have no codec here; a two's complement field holds the same
/// one zero, so each CNAV field within half its scale factor below zero is
/// positive zero as well.
#[test]
fn a_cnav_value_just_below_zero_is_positive_zero() {
    let mut stated = g01_cnav_stated();
    // Half a scale factor: 2⁻³³ semicircles = 3.7e-10 rad for the angles; 2⁻⁴⁵
    // semicircles/s = 8.9e-14 rad/s for `Δn0` and `IDOT`; 2⁻⁵⁸ semicircles/s² =
    // 1.1e-17 rad/s² for `Δṅ0`; 2⁻²² = 2.4e-7 m/s for `Ȧ`; 2⁻³¹ = 4.7e-10 rad and
    // 2⁻⁹ = 0.002 m for the harmonics; 2⁻³⁶ = 1.5e-11 s, 2⁻⁴⁹ = 1.8e-15 s/s and
    // 2⁻⁶¹ = 4.3e-19 s/s² for the clock.
    stated.elements.m0 = -1.0e-10;
    stated.elements.omega0 = -1.0e-10;
    stated.elements.i0 = -1.0e-10;
    stated.elements.omega = -1.0e-10;
    stated.elements.delta_n = -1.0e-14;
    stated.elements.idot = -1.0e-14;
    stated.elements.cuc = -1.0e-10;
    stated.elements.cus = -1.0e-10;
    stated.elements.cic = -1.0e-10;
    stated.elements.cis = -1.0e-10;
    stated.elements.crc = -1.0e-3;
    stated.elements.crs = -1.0e-3;
    stated.clock.af0 = -1.0e-11;
    stated.clock.af1 = -1.0e-15;
    stated.clock.af2 = -1.0e-19;
    let rates = stated.cnav.as_mut().expect("CNAV extension");
    rates.adot_m_s = -1.0e-7;
    rates.delta_n0_dot_rad_s2 = -1.0e-18;

    let quantized = transmitted(&stated);
    let positive_zero = 0.0_f64.to_bits();
    let elements = &quantized.elements;
    for (name, value) in [
        ("m0", elements.m0),
        ("omega0", elements.omega0),
        ("i0", elements.i0),
        ("omega", elements.omega),
        ("delta_n", elements.delta_n),
        ("idot", elements.idot),
        ("cuc", elements.cuc),
        ("cus", elements.cus),
        ("cic", elements.cic),
        ("cis", elements.cis),
        ("crc", elements.crc),
        ("crs", elements.crs),
        ("af0", quantized.clock.af0),
        ("af1", quantized.clock.af1),
        ("af2", quantized.clock.af2),
    ] {
        assert_eq!(value.to_bits(), positive_zero, "{name}");
    }
    assert_eq!(rate_bits(&quantized), Some([positive_zero; 2]));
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

/// No semi-major axis has a negative square root. The LNAV field is unsigned and
/// refuses one; CNAV transmits `ΔA = (√A)² - A_ref`, which has lost the sign, and
/// refuses it too instead of handing back the positive root.
#[test]
fn quantization_refuses_a_negative_sqrt_a_for_either_message() {
    for stated in [g01_lnav_stated(), g01_cnav_stated()] {
        let mut negated = stated;
        negated.elements.sqrt_a = -stated.elements.sqrt_a;
        assert_eq!(
            quantize_broadcast_record(&negated),
            Err(BroadcastQuantizeError::OutOfRange {
                field: "sqrt_a",
                value: negated.elements.sqrt_a
            }),
            "{:?}",
            stated.message
        );
    }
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

    // The epoch of a gap is reported in GPS time, whatever scale the source is in.
    let mut tai_gap = RecordSource::new(record);
    tai_gap.time_scale = Some(TimeScale::Tai);
    tai_gap.last_j2000_s = toe_j2000_s + 3_600.0;
    assert_eq!(
        fit_broadcast_ephemeris(&tai_gap, g01(), record.toe, &options),
        Err(BroadcastFitError::SourceGap {
            satellite: g01(),
            t_j2000_s: toe_j2000_s + 3_900.0
        })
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

fn accuracy_bits(accuracy: &BroadcastFitAccuracy) -> [u64; 8] {
    [
        accuracy.position_max_m,
        accuracy.position_rms_m,
        accuracy.orbit_ure_max_m,
        accuracy.orbit_ure_rms_m,
        accuracy.clock_max_m,
        accuracy.clock_rms_m,
        accuracy.ure_max_m,
        accuracy.ure_rms_m,
    ]
    .map(f64::to_bits)
}

/// A record the broadcast evaluator refuses has no accuracy. Each edit below makes
/// `satellite_state` refuse the record: a negative `√A`, an eccentricity outside
/// `[0, 1)`, a reference time outside the week, a field that is not finite. The
/// accuracy is the same refusal, at the first sample, and not a number.
#[test]
fn record_accuracy_refuses_a_record_the_lnav_evaluator_refuses() {
    let record = transmitted(&g01_lnav_stated());
    let source = RecordSource::new(record);
    let options = BroadcastFitOptions::default();

    type Edit = fn(&mut BroadcastRecord);
    let edits: [(&str, Edit); 8] = [
        ("elements.sqrt_a not positive", |record| {
            record.elements.sqrt_a = -record.elements.sqrt_a
        }),
        ("eccentricity out of range", |record| {
            record.elements.e = -record.elements.e
        }),
        ("eccentricity out of range", |record| {
            record.elements.e = 1.0
        }),
        ("eccentricity out of range", |record| {
            record.elements.e = 1.5
        }),
        ("elements.toe_sow out of range", |record| {
            record.elements.toe_sow = 700_000.0
        }),
        ("clock.toc_sow out of range", |record| {
            record.clock.toc_sow = -16.0
        }),
        ("elements.crc not finite", |record| {
            record.elements.crc = f64::NAN
        }),
        ("clock.af1 not finite", |record| {
            record.clock.af1 = f64::INFINITY
        }),
    ];
    for (reason, edit) in edits {
        let mut edited = record;
        edit(&mut edited);
        let refusal = crate::broadcast::satellite_state(
            &edited.elements,
            &edited.clock,
            &ConstellationConstants::GPS,
            edited.toe.tow_s,
            0.0,
            false,
        )
        .expect_err(reason);
        assert_eq!(refusal, crate::Error::InvalidInput(reason.to_string()));
        assert_eq!(
            broadcast_record_fit_accuracy(&source, &edited, &options),
            Err(BroadcastFitError::RecordState {
                tk_s: -7_200.0,
                source: refusal
            }),
            "{reason}"
        );
    }

    // The record is refused before the source is read.
    let mut negated = record;
    negated.elements.sqrt_a = -record.elements.sqrt_a;
    let mut refusing = RecordSource::new(record);
    refusing.refuse = true;
    assert!(matches!(
        broadcast_record_fit_accuracy(&refusing, &negated, &options),
        Err(BroadcastFitError::RecordState { .. })
    ));
    assert_eq!(
        broadcast_record_fit_accuracy(&refusing, &record, &options),
        Err(BroadcastFitError::Source(crate::Error::Parse(
            "refused".to_string()
        )))
    );
}

/// The same for CNAV, whose evaluator ran its validation already: a negative `√A`
/// is the same refusal for either message.
#[test]
fn record_accuracy_refuses_a_negative_sqrt_a_for_either_message() {
    for stated in [g01_lnav_stated(), g01_cnav_stated()] {
        let record = transmitted(&stated);
        let message = record_message(&record).expect("GPS LNAV or CNAV");
        let options = BroadcastFitOptions::for_message(message);
        let source = RecordSource::new(record);
        let mut negated = record;
        negated.elements.sqrt_a = -record.elements.sqrt_a;
        assert_eq!(
            broadcast_record_fit_accuracy(&source, &negated, &options),
            Err(BroadcastFitError::RecordState {
                tk_s: -0.5 * options.fit_interval_s,
                source: crate::Error::InvalidInput("elements.sqrt_a not positive".to_string())
            }),
            "{message:?}"
        );
    }
}

/// `actual` within `64 · 2⁻⁵³` of `expected`, relative. The tests below give every
/// one of the 49 samples the same difference `v`, so an RMS is `v` but for one
/// square, 48 additions, a division and a square root, at most 26 units of `2⁻⁵³`;
/// a length or a user range error at a sample, and the expected value it is
/// compared with, carry at most a few units each.
fn assert_within_rounding(actual: f64, expected: f64, what: &str) {
    let bound = 64.0 * (0.5 * f64::EPSILON);
    assert!(
        ((actual - expected) / expected).abs() <= bound,
        "{what}: {actual:e} against {expected:e}"
    );
}

/// A source moved `s` metres along each axis is `-s` metres from the record along
/// each axis at every sample: the record's coordinates, under 3e7 m, are below half
/// a unit in the last place of `s` (2.3e136 m at 3e152 m), so a moved coordinate is
/// `s`. The difference has length `s √3` and lies along the radial direction of the
/// source, so the orbit-only user range error is `0.98 s √3`. The clocks agree, so
/// the clock difference is zero and the user range error is the orbit-only one.
///
/// The sum of the squared lengths over the 49 samples passes the largest binary64
/// value from `s = 1.11e153`, and one squared length from `s = 7.75e153`. The
/// accuracy is finite while the length `s √3` is, up to `s = 1.04e308`; past that
/// the first sample has no length.
#[test]
fn record_accuracy_is_finite_wherever_the_position_differences_have_a_length() {
    let record = transmitted(&g01_lnav_stated());
    let options = BroadcastFitOptions::default();
    let mut far = RecordSource::new(record);
    for shift_m in [3.0e152, 3.0e153, 1.0e154, 1.0e200, 1.0e308] {
        far.position_shift_m = shift_m;
        let accuracy = broadcast_record_fit_accuracy(&far, &record, &options)
            .unwrap_or_else(|error| panic!("{shift_m:e}: {error}"));
        let length_m = shift_m * 3.0_f64.sqrt();
        assert_within_rounding(accuracy.position_max_m, length_m, "position max");
        assert_within_rounding(accuracy.position_rms_m, length_m, "position RMS");
        assert_within_rounding(accuracy.orbit_ure_max_m, 0.98 * length_m, "orbit URE max");
        assert_within_rounding(accuracy.orbit_ure_rms_m, 0.98 * length_m, "orbit URE RMS");
        assert_eq!(accuracy.clock_max_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(accuracy.clock_rms_m.to_bits(), 0.0_f64.to_bits());
        assert_eq!(
            accuracy.ure_max_m.to_bits(),
            accuracy.orbit_ure_max_m.to_bits()
        );
        assert_eq!(
            accuracy.ure_rms_m.to_bits(),
            accuracy.orbit_ure_rms_m.to_bits()
        );
    }
    far.position_shift_m = 1.1e308;
    assert_eq!(
        broadcast_record_fit_accuracy(&far, &record, &options),
        Err(BroadcastFitError::DifferenceNotFinite { tk_s: -7_200.0 })
    );
}

/// A record whose `af0` is moved to `a` seconds, with the orbit the source's, has
/// no position difference and a clock difference of `c a` metres at every sample:
/// `a` is past every other term of either clock, under 1e-3 s, by more than half a
/// unit in its last place. The square of `c a` passes the largest binary64 value
/// from `a = 4.47e145` s, and `c a` itself from `a = 6.00e299` s. The accuracy is
/// finite up to there; past that the first sample has no clock difference in
/// metres.
#[test]
fn record_accuracy_is_finite_wherever_the_clock_difference_is() {
    let record = transmitted(&g01_lnav_stated());
    let options = BroadcastFitOptions::default();
    let source = RecordSource::new(record);
    let mut moved = record;
    for af0_s in [1.0e146, 1.0e200, 1.0e299] {
        moved.clock.af0 = af0_s;
        let accuracy = broadcast_record_fit_accuracy(&source, &moved, &options)
            .unwrap_or_else(|error| panic!("{af0_s:e}: {error}"));
        let clock_m = C_M_S * af0_s;
        assert_eq!(accuracy.clock_max_m.to_bits(), clock_m.to_bits());
        assert_within_rounding(accuracy.clock_rms_m, clock_m, "clock RMS");
        assert_within_rounding(accuracy.ure_max_m, clock_m, "URE max");
        assert_within_rounding(accuracy.ure_rms_m, clock_m, "URE RMS");
        assert_zero_position(&accuracy);
    }
    moved.clock.af0 = 1.0e300;
    assert_eq!(
        broadcast_record_fit_accuracy(&source, &moved, &options),
        Err(BroadcastFitError::DifferenceNotFinite { tk_s: -7_200.0 })
    );
}

fn assert_zero_position(accuracy: &BroadcastFitAccuracy) {
    for value in [
        accuracy.position_max_m,
        accuracy.position_rms_m,
        accuracy.orbit_ure_max_m,
        accuracy.orbit_ure_rms_m,
    ] {
        assert_eq!(value.to_bits(), 0.0_f64.to_bits());
    }
}

/// A source state at the geocentre gives the user range error no radial direction,
/// so the record has no accuracy against it, though every position difference has
/// a length.
#[test]
fn record_accuracy_refuses_a_source_at_the_geocentre() {
    let record = transmitted(&g01_lnav_stated());
    let mut source = RecordSource::new(record);
    source.at_geocentre = true;
    assert_eq!(
        broadcast_record_fit_accuracy(&source, &record, &BroadcastFitOptions::default()),
        Err(BroadcastFitError::InvalidInput {
            field: "source",
            reason: "state at the geocentre"
        })
    );
}

/// The epoch a source is queried at is the label, in the scale the source declares,
/// of the GPS-time instant: the offsets of [`label_minus_gps_s`], and for UTC the
/// leap seconds of the day (17 s behind GPS time on 2016-12-31, 18 s from
/// 2017-01-01).
#[test]
fn a_source_is_queried_at_the_label_of_the_instant_in_its_time_scale() {
    let t = week_tow_j2000_s(gps_time(2425, 93_600.0));
    assert_eq!(source_epoch_j2000_s(None, t), Ok(t));
    for scale in [TimeScale::Gpst, TimeScale::Qzsst, TimeScale::Gst] {
        assert_eq!(source_epoch_j2000_s(Some(scale), t), Ok(t), "{scale:?}");
    }
    for scale in [
        TimeScale::Bdt,
        TimeScale::Tai,
        TimeScale::Utc,
        TimeScale::Glonasst,
    ] {
        assert_eq!(
            source_epoch_j2000_s(Some(scale), t),
            Ok(t + label_minus_gps_s(scale)),
            "{scale:?}"
        );
    }
    for scale in [
        TimeScale::Tt,
        TimeScale::Tcg,
        TimeScale::Tdb,
        TimeScale::Tcb,
    ] {
        let label = source_epoch_j2000_s(Some(scale), t).expect("a label");
        assert!(
            (label - (t + label_minus_gps_s(scale))).abs() < 3.0e-3,
            "{scale:?}: {}",
            label - t
        );
    }

    // 2016-12-31 00:00:00 and 2017-01-02 00:00:00 GPS time, 6208.5 and 6210.5 days
    // past J2000: either side of the leap second at the end of 2016.
    let before = 6_208.5 * 86_400.0;
    let after = 6_210.5 * 86_400.0;
    assert_eq!(
        source_epoch_j2000_s(Some(TimeScale::Utc), before),
        Ok(before - 17.0)
    );
    assert_eq!(
        source_epoch_j2000_s(Some(TimeScale::Utc), after),
        Ok(after - 18.0)
    );

    // An epoch with no label in the scale is a typed error, in GPS time.
    assert_eq!(
        source_epoch_j2000_s(Some(TimeScale::Tai), 1.0e30),
        Err(BroadcastFitError::SourceTimeUndefined {
            time_scale: TimeScale::Tai,
            t_j2000_s: 1.0e30
        })
    );
    assert!(matches!(
        source_epoch_j2000_s(Some(TimeScale::Utc), f64::NAN),
        Err(BroadcastFitError::SourceTimeUndefined {
            time_scale: TimeScale::Utc,
            ..
        })
    ));
}

/// A precise product states its epochs in its own time scale. A source in each
/// scale holds, at the label of an instant, the state the GPS-time source holds at
/// that instant, so the fit, and the accuracy of a record against it, are those of
/// the GPS-time source bit for bit.
#[test]
fn a_source_in_any_time_scale_gives_the_fit_of_the_gps_time_source() {
    let record = transmitted(&g01_lnav_stated());
    let options = BroadcastFitOptions::default();
    let mut other = record;
    other.elements.crc += 1.0;
    other.clock.af0 += two_pow(-31);

    let mut source = RecordSource::new(record);
    source.precise_clock = true;
    let expected =
        fit_broadcast_ephemeris(&source, g01(), record.toe, &options).expect("fit converges");
    let expected_accuracy = broadcast_record_fit_accuracy(&source, &other, &options)
        .expect("record has a state across the interval");
    assert!(expected_accuracy.position_max_m > 0.5);
    assert!(expected_accuracy.clock_max_m > 0.1);

    for scale in [
        TimeScale::Tai,
        TimeScale::Utc,
        TimeScale::Glonasst,
        TimeScale::Gst,
        TimeScale::Qzsst,
        TimeScale::Bdt,
        TimeScale::Tt,
        TimeScale::Tcg,
        TimeScale::Tdb,
        TimeScale::Tcb,
    ] {
        source.time_scale = Some(scale);
        let fit = fit_broadcast_ephemeris(&source, g01(), record.toe, &options)
            .unwrap_or_else(|error| panic!("{scale:?}: {error}"));
        for (solution, expected) in [
            (&fit.float, &expected.float),
            (&fit.quantized, &expected.quantized),
        ] {
            assert_eq!(
                element_bits(&solution.record.elements),
                element_bits(&expected.record.elements),
                "{scale:?}"
            );
            assert_eq!(
                clock_bits(&solution.record.clock),
                clock_bits(&expected.record.clock),
                "{scale:?}"
            );
            assert_eq!(
                accuracy_bits(&solution.accuracy),
                accuracy_bits(&expected.accuracy),
                "{scale:?}"
            );
        }
        assert_eq!(
            (fit.status, fit.nfev, fit.njev, fit.sample_count),
            (
                expected.status,
                expected.nfev,
                expected.njev,
                expected.sample_count
            ),
            "{scale:?}"
        );
        let accuracy = broadcast_record_fit_accuracy(&source, &other, &options)
            .unwrap_or_else(|error| panic!("{scale:?}: {error}"));
        assert_eq!(
            accuracy_bits(&accuracy),
            accuracy_bits(&expected_accuracy),
            "{scale:?}"
        );
    }
}

/// A record whose reference time is past every label of the source's scale has no
/// sample the source can be asked for.
#[test]
fn record_accuracy_reports_a_sample_with_no_label_in_the_source_scale() {
    let record = transmitted(&g01_lnav_stated());
    let mut source = RecordSource::new(record);
    source.time_scale = Some(TimeScale::Tai);
    let mut distant = record;
    distant.toe.tow_s = 1.0e30;
    distant.toc.tow_s = 1.0e30;
    assert_eq!(
        broadcast_record_fit_accuracy(&source, &distant, &BroadcastFitOptions::default()),
        Err(BroadcastFitError::SourceTimeUndefined {
            time_scale: TimeScale::Tai,
            t_j2000_s: week_tow_j2000_s(distant.toe)
        })
    );
}

#[test]
fn record_accuracy_does_not_read_solver_options() {
    let record = transmitted(&g01_lnav_stated());
    let source = RecordSource::new(record);
    let baseline = broadcast_record_fit_accuracy(&source, &record, &BroadcastFitOptions::default())
        .expect("baseline accuracy");

    let options = BroadcastFitOptions {
        max_nfev: 0,
        ftol: f64::NAN,
        xtol: -1.0,
        gtol: f64::INFINITY,
        ..BroadcastFitOptions::default()
    };
    let accuracy = broadcast_record_fit_accuracy(&source, &record, &options)
        .expect("unread solver options must not be validated");
    assert_eq!(accuracy_bits(&accuracy), accuracy_bits(&baseline));
}

#[test]
fn quantize_and_fit_normalize_negative_zero_reference_times() {
    let mut record = transmitted(&g01_lnav_stated());
    record.toe = gps_time(record.toe.week, -0.0);
    record.toc = gps_time(record.toc.week, -0.0);
    record.elements.toe_sow = -0.0;
    record.clock.toc_sow = -0.0;

    let quantized = quantize_broadcast_record(&record).expect("quantize LNAV at -0.0");
    let subframes =
        lnav::encode(&lnav_params(&record), &lnav_options()).expect("subframe encode at -0.0");
    let decoded = lnav::decode(&subframes[0], &subframes[1], &subframes[2]).expect("decode");
    let from_codec =
        BroadcastRecord::from_lnav(&decoded, record.satellite_id, record.week).expect("from_lnav");

    assert_eq!(
        quantized.elements.toe_sow.to_bits(),
        from_codec.elements.toe_sow.to_bits()
    );
    assert_eq!(
        quantized.clock.toc_sow.to_bits(),
        from_codec.clock.toc_sow.to_bits()
    );
    assert_eq!(quantized.toe.tow_s.to_bits(), 0.0_f64.to_bits());
    assert_eq!(quantized.toc.tow_s.to_bits(), 0.0_f64.to_bits());

    let mut cnav = transmitted(&g01_cnav_stated());
    cnav.toe = gps_time(cnav.toe.week, -0.0);
    cnav.toc = gps_time(cnav.toc.week, -0.0);
    cnav.elements.toe_sow = -0.0;
    cnav.clock.toc_sow = -0.0;
    let quantized_cnav = quantize_broadcast_record(&cnav).expect("quantize CNAV at -0.0");
    assert_eq!(quantized_cnav.elements.toe_sow.to_bits(), 0.0_f64.to_bits());
    assert_eq!(quantized_cnav.clock.toc_sow.to_bits(), 0.0_f64.to_bits());
    assert_eq!(quantized_cnav.toe.tow_s.to_bits(), 0.0_f64.to_bits());
    assert_eq!(quantized_cnav.toc.tow_s.to_bits(), 0.0_f64.to_bits());

    let source = RecordSource::new(record);
    let fit = fit_broadcast_ephemeris(
        &source,
        g01(),
        gps_time(record.toe.week, -0.0),
        &BroadcastFitOptions::default(),
    )
    .expect("fit at -0.0");
    for sol in [&fit.float, &fit.quantized] {
        assert_eq!(sol.record.elements.toe_sow.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sol.record.clock.toc_sow.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sol.record.toe.tow_s.to_bits(), 0.0_f64.to_bits());
        assert_eq!(sol.record.toc.tow_s.to_bits(), 0.0_f64.to_bits());
    }
}

#[test]
fn record_accuracy_is_finite_at_f64_max_radial_difference() {
    // Scaled vector [1, 1, z] with z = 0x1.6a09e667f3bccp+0 has x^2+y^2+z^2 = 4 - 2^-51,
    // whose square root is 2 - 2^-52 so |d| = scalbn(2 - 2^-52, 1023) == f64::MAX,
    // while dot(d, d) / sqrt(dot(d, d)) evaluates to 2.0 and would overflow scalbn.
    let z = f64::from_bits(0x3ff6_a09e_667f_3bcc);
    let src_pos = [
        libm::scalbn(-1.0, 1023),
        libm::scalbn(-1.0, 1023),
        libm::scalbn(-z, 1023),
    ];
    assert_eq!(scaled_norm3(src_pos).to_bits(), f64::MAX.to_bits());

    struct FixedSource([f64; 3]);
    impl EphemerisSource for FixedSource {
        fn position_clock_at_j2000_s(&self, _: GnssSatelliteId, _: f64) -> Option<([f64; 3], f64)> {
            Some((self.0, 0.0))
        }
    }

    let record = transmitted(&g01_lnav_stated());
    let accuracy = broadcast_record_fit_accuracy(
        &FixedSource(src_pos),
        &record,
        &BroadcastFitOptions::default(),
    )
    .expect("difference of length f64::MAX has finite accuracy");
    assert_eq!(accuracy.position_max_m.to_bits(), f64::MAX.to_bits());
    assert_within_rounding(accuracy.orbit_ure_max_m, 0.98 * f64::MAX, "orbit URE max");
    assert!(accuracy.position_rms_m.is_finite());
    assert!(accuracy.orbit_ure_rms_m.is_finite());
    assert!(accuracy.ure_max_m.is_finite());
    assert!(accuracy.ure_rms_m.is_finite());
}

#[test]
fn source_user_clock_overflow_is_reported_as_non_finite_source_state() {
    let record = transmitted(&g01_lnav_stated());
    struct OverflowRel(RecordSource);
    impl EphemerisSource for OverflowRel {
        fn position_clock_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Option<([f64; 3], f64)> {
            let (pos, _) = self.0.position_clock_at_j2000_s(sat, t_j2000_s)?;
            Some((pos, 1.0e308))
        }
        fn clock_relativity_for_state_s(
            &self,
            _: GnssSatelliteId,
            _: f64,
            _: [f64; 3],
        ) -> ClockRelativity {
            ClockRelativity::Term(1.0e308)
        }
    }

    let source = OverflowRel(RecordSource::new(record));
    let expected = BroadcastFitError::InvalidInput {
        field: "source",
        reason: "state is not finite",
    };
    assert_eq!(
        broadcast_record_fit_accuracy(&source, &record, &BroadcastFitOptions::default()),
        Err(expected.clone())
    );
    assert_eq!(
        fit_broadcast_ephemeris(&source, g01(), record.toe, &BroadcastFitOptions::default()),
        Err(expected)
    );
}
