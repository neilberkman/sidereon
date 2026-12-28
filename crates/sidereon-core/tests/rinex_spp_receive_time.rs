//! RINEX single-point assembly reads each receive label in the observation
//! file's time scale and carries it to GPS time for the broadcast queries and
//! model arguments, and to the product's own time scale for SP3 queries. The
//! expected values come from RTKLIB demo5 and ERFA 2.0.1, and for TT, TDB, TCG
//! and TCB products and observation labels from an mpmath derivation with a
//! stated bound (`fixtures-generators/rinex_receive_time_oracle`).

use std::path::PathBuf;

use serde_json::Value;
use sidereon_core::astro::time::{ExactEpoch, TimeScale};
use sidereon_core::ephemeris::{BroadcastEphemeris, PreciseEphemerisInterpolant, Sp3};
use sidereon_core::positioning::{
    solve_spp_from_rinex_obs, solve_spp_from_rinex_obs_exact,
    solve_spp_from_rinex_obs_exact_with_policy, spp_inputs_from_rinex_obs, EphemerisSource,
    ReceiverSolution, RinexSppAssemblySource, RinexSppBroadcastCorrections, RinexSppEpochInputs,
    RinexSppEpochSolution, RinexSppError, RinexSppOptions, RinexSppSource, SolvePolicy,
};
use sidereon_core::rinex::observations::{ObsEpochTime, ObservationFile};
use sidereon_core::scenario::{
    DeclaredScenarioSource, ScenarioExternalProduct, ScenarioExternalProductKind,
};
use sidereon_core::staleness::{select_sp3, StalenessPolicy};

fn fixture_path(parts: &[&str]) -> PathBuf {
    let mut path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
    for part in parts {
        path.push(part);
    }
    path
}

fn load_text(parts: &[&str]) -> String {
    let path = fixture_path(parts);
    std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read fixture {path:?}: {err}"))
}

fn hex(value: &Value) -> f64 {
    let text = value.as_str().expect("hex string");
    f64::from_bits(u64::from_str_radix(text, 16).expect("16 hex digits"))
}

/// One receive instant from the reference fixture.
struct Case {
    scale: String,
    label: ObsEpochTime,
    gps_j2000_s: f64,
    gps_sod_s: f64,
    gps_doy: f64,
    bdt_j2000_s: f64,
    utc_j2000_s: f64,
    glo_j2000_s: f64,
    tt_j2000_s: f64,
    tdb_j2000_s: f64,
    tcg_j2000_s: f64,
    tcb_j2000_s: f64,
}

impl Case {
    /// The query the reference gives a product in `time_system` (an SP3 `%c` label).
    fn product_j2000_s(&self, time_system: &str) -> f64 {
        match time_system {
            "GPS" => self.gps_j2000_s,
            "UTC" => self.utc_j2000_s,
            "BDT" => self.bdt_j2000_s,
            "GLO" => self.glo_j2000_s,
            other => panic!("no reference for {other}"),
        }
    }

    /// The query the derivation gives a product in a TT or coordinate time scale.
    fn coordinate_j2000_s(&self, scale: TimeScale) -> f64 {
        match scale {
            TimeScale::Tt => self.tt_j2000_s,
            TimeScale::Tdb => self.tdb_j2000_s,
            TimeScale::Tcg => self.tcg_j2000_s,
            TimeScale::Tcb => self.tcb_j2000_s,
            other => panic!("no derivation for {other:?}"),
        }
    }
}

fn fixture() -> Value {
    serde_json::from_str(&load_text(&["rinex_receive_time_oracle.json"]))
        .expect("parse receive-time fixture")
}

/// The observation label of a fixture case.
fn fixture_label(case: &Value) -> ObsEpochTime {
    let label = case["label"].as_array().expect("label");
    let field = |index: usize| label[index].as_i64().expect("label field");
    ObsEpochTime {
        year: i32::try_from(field(0)).unwrap(),
        month: u8::try_from(field(1)).unwrap(),
        day: u8::try_from(field(2)).unwrap(),
        hour: u8::try_from(field(3)).unwrap(),
        minute: u8::try_from(field(4)).unwrap(),
        second: hex(&case["second"]),
    }
}

fn cases() -> Vec<Case> {
    fixture()["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(|case| Case {
            scale: case["scale"].as_str().expect("scale").to_string(),
            label: fixture_label(case),
            gps_j2000_s: hex(&case["gps_j2000_s"]),
            gps_sod_s: hex(&case["gps_sod_s"]),
            gps_doy: hex(&case["gps_doy"]),
            bdt_j2000_s: hex(&case["bdt_j2000_s"]),
            utc_j2000_s: hex(&case["utc_j2000_s"]),
            glo_j2000_s: hex(&case["glo_j2000_s"]),
            tt_j2000_s: hex(&case["tt_j2000_s"]),
            tdb_j2000_s: hex(&case["tdb_j2000_s"]),
            tcg_j2000_s: hex(&case["tcg_j2000_s"]),
            tcb_j2000_s: hex(&case["tcb_j2000_s"]),
        })
        .collect()
}

const COORDINATE_SCALES: [TimeScale; 4] = [
    TimeScale::Tt,
    TimeScale::Tdb,
    TimeScale::Tcg,
    TimeScale::Tcb,
];

/// One observation label stated in TT, TDB, TCG or TCB, with the receive
/// instant the derivation gives it.
struct LabelCase {
    scale: TimeScale,
    label: ObsEpochTime,
    gps_j2000_s: f64,
    gps_sod_s: f64,
    gps_doy: f64,
    /// The instant's TT, TDB, TCG and TCB seconds past J2000, in
    /// [`COORDINATE_SCALES`] order.
    queries: [f64; 4],
}

impl LabelCase {
    fn query_j2000_s(&self, scale: TimeScale) -> f64 {
        let index = COORDINATE_SCALES
            .iter()
            .position(|&coordinate| coordinate == scale)
            .expect("a coordinate time scale");
        self.queries[index]
    }
}

fn coordinate_label_cases() -> Vec<LabelCase> {
    fixture()["coordinate_label_cases"]
        .as_array()
        .expect("coordinate label cases")
        .iter()
        .map(|case| LabelCase {
            scale: match case["scale"].as_str().expect("scale") {
                "TT" => TimeScale::Tt,
                "TDB" => TimeScale::Tdb,
                "TCG" => TimeScale::Tcg,
                "TCB" => TimeScale::Tcb,
                other => panic!("no coordinate time scale {other}"),
            },
            label: fixture_label(case),
            gps_j2000_s: hex(&case["gps_j2000_s"]),
            gps_sod_s: hex(&case["gps_sod_s"]),
            gps_doy: hex(&case["gps_doy"]),
            queries: ["tt", "tdb", "tcg", "tcb"].map(|key| hex(&case[format!("{key}_j2000_s")])),
        })
        .collect()
}

const FIRST_OBS: &str = "  2020     6    25     0     0    0.0000000     GPS";

fn first_obs_record(scale: &str, label: ObsEpochTime) -> String {
    format!(
        "{:6}{:6}{:6}{:6}{:6}{:13.7}     {scale}",
        label.year, label.month, label.day, label.hour, label.minute, label.second
    )
}

fn epoch_line(label: ObsEpochTime) -> String {
    format!(
        "> {:04} {:02} {:02} {:02} {:02}{:11.7}",
        label.year, label.month, label.day, label.hour, label.minute, label.second
    )
}

/// The first ESBC epoch, its measurements unchanged, labelled `label` in a file
/// whose time system is `scale`.
fn relabelled_obs(scale: &str, label: ObsEpochTime) -> ObservationFile {
    let source = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"]);
    let first_epoch_end = source.match_indices("\n>").nth(1).unwrap().0 + 1;
    let text = source[..first_epoch_end]
        .replace(FIRST_OBS, &first_obs_record(scale, label))
        .replace("> 2020 06 25 00 00 00.0000000", &epoch_line(label));
    ObservationFile::parse(&text).expect("parse relabelled observation")
}

/// The first ESBC epoch labelled `label` in `scale`, set on the parsed header:
/// RINEX names no code for TT, TDB, TCG or TCB.
fn obs_labelled_in(scale: TimeScale, label: ObsEpochTime) -> ObservationFile {
    let mut obs = relabelled_obs("GPS", label);
    let (first, _) = obs.header.time_of_first_obs.expect("TIME OF FIRST OBS");
    obs.header.time_of_first_obs = Some((first, scale));
    obs
}

const ALPHA_BEFORE: f64 = 1.0e-8;
const ALPHA_AFTER: f64 = 2.0e-8;
/// GPS time of the first ionosphere frame, 2016-12-31 00:00:00.
const FIRST_FRAME_GPS_J2000_S: f64 = 536_414_400.0;
/// GPS time of the second ionosphere frame, 2017-01-01 00:00:10: after the first
/// receive instant's UTC and BeiDou labels read as GPS time, before its GPS time.
const SECOND_FRAME_GPS_J2000_S: f64 = 536_500_810.0;

/// The GPS `alpha0` in effect at a GPS receive time: zero before the first frame.
fn alpha_in_effect(gps_j2000_s: f64) -> f64 {
    if gps_j2000_s >= SECOND_FRAME_GPS_J2000_S {
        ALPHA_AFTER
    } else if gps_j2000_s >= FIRST_FRAME_GPS_J2000_S {
        ALPHA_BEFORE
    } else {
        0.0
    }
}

/// A RINEX 4 navigation product holding two GPS ionosphere frames, the second
/// transmitted at 2017-01-01 00:00:10 GPS time.
fn ionosphere_frames() -> BroadcastEphemeris {
    ionosphere_frames_at("2016 12 31 00 00 00", "2017 01 01 00 00 10")
}

fn ionosphere_frames_at(first: &str, second: &str) -> BroadcastEphemeris {
    let frame = |epoch: &str, alpha0: &str| {
        format!(
            "> ION G01 LNAV\n    {epoch} {alpha0} 0.000000000000e+00 0.000000000000e+00\n     \
             0.000000000000e+00 9.625600000000e+04 0.000000000000e+00 0.000000000000e+00\n     \
             0.000000000000e+00\n"
        )
    };
    let text = format!(
        "{:<60}RINEX VERSION / TYPE\n{:<60}END OF HEADER\n{}{}",
        "     4.00           NAVIGATION DATA     M",
        "",
        frame(first, "1.000000000000e-08"),
        frame(second, "2.000000000000e-08"),
    );
    BroadcastEphemeris::from_nav(&text).expect("parse ionosphere frames")
}

fn sp3_in(time_system: &str) -> Sp3 {
    let text = load_text(&["sp3", "made_up_day_20201770000_01D_05M.sp3"]).replacen(
        "%c M  cc GPS",
        &format!("%c M  cc {time_system}"),
        1,
    );
    Sp3::parse(text.as_bytes()).expect("parse SP3 in another time system")
}

/// The GPS-time samples of the made-up day, relabelled in `scale`.
fn interpolant_in(scale: TimeScale) -> PreciseEphemerisInterpolant {
    let samples = sp3_in("GPS").precise_ephemeris_samples();
    PreciseEphemerisInterpolant::from_samples(samples.iter().map(|sample| {
        let mut sample = *sample;
        sample.epoch.scale = scale;
        sample
    }))
    .expect("relabelled samples")
}

fn assemble<S>(scale: &str, label: ObsEpochTime, source: &S) -> RinexSppEpochInputs
where
    S: RinexSppAssemblySource + ?Sized,
{
    assemble_obs(&relabelled_obs(scale, label), source)
}

fn assemble_obs<S>(obs: &ObservationFile, source: &S) -> RinexSppEpochInputs
where
    S: RinexSppAssemblySource + ?Sized,
{
    let options = RinexSppOptions::default_for(obs).unwrap();
    let mut epochs = spp_inputs_from_rinex_obs(obs, source, &options).expect("assemble");
    assert_eq!(epochs.len(), 1);
    epochs.remove(0)
}

/// An assembly source that declares no time scale.
struct Undeclared;

impl RinexSppAssemblySource for Undeclared {
    fn rinex_spp_broadcast_corrections(&self) -> RinexSppBroadcastCorrections {
        RinexSppBroadcastCorrections::default()
    }
}

fn assert_bits(context: &str, actual: f64, expected: f64) {
    assert_eq!(
        actual.to_bits(),
        expected.to_bits(),
        "{context}: {actual:?} != {expected:?}"
    );
}

/// The same measurements at UTC 2017-01-01 00:00:00, GPS 00:00:18, BeiDou
/// 00:00:04 and TAI 00:00:37, either side of GPS midnight, and across the
/// 2016-12-31 and 1981-06-30 leap seconds, assemble to the reference GPS second
/// of day, NAV J2000 seconds and day of year, and select the ionosphere frame in
/// effect at GPS time. The frame transmitted at 00:00:10 GPS time wins for every
/// label of 00:00:18, where reading the UTC, BeiDou or leap labels as GPS time
/// would take the earlier one. The UTC label 1981-06-30 23:59:60.5, where UTC
/// and GPS time agreed, takes the GPS second of day and day of year of
/// 1981-07-01 00:00:00.5.
#[test]
fn broadcast_assembly_takes_gps_time_for_every_observation_time_scale() {
    let nav = ionosphere_frames();
    for case in cases() {
        let context = format!("{} {:?}", case.scale, case.label);
        let epoch = assemble(&case.scale, case.label, &nav);
        assert_eq!(epoch.epoch, case.label, "{context}: original label kept");
        assert_bits(&context, epoch.inputs.t_rx_j2000_s, case.gps_j2000_s);
        assert_bits(&context, epoch.inputs.t_rx_second_of_day_s, case.gps_sod_s);
        assert_bits(&context, epoch.inputs.day_of_year, case.gps_doy);
        assert_bits(
            &context,
            epoch.inputs.klobuchar.alpha[0],
            alpha_in_effect(case.gps_j2000_s),
        );
        let exact = epoch.exact_solve_inputs().expect("exact receive label");
        assert_bits(
            &context,
            exact.receive_epoch.j2000_seconds(),
            case.gps_j2000_s,
        );
        assert_bits(&context, exact.inputs.t_rx_j2000_s, case.gps_j2000_s);
    }
    // The unshifted reading of the UTC and BeiDou labels of 00:00:18 GPS time
    // precedes the second frame, which the GPS reading follows.
    let first = &cases()[1];
    assert_eq!(first.scale, "UTC");
    let unshifted = sidereon_core::astro::time::j2000_seconds(2017, 1, 1, 0, 0, 0.0);
    assert!(unshifted < SECOND_FRAME_GPS_J2000_S && first.gps_j2000_s > SECOND_FRAME_GPS_J2000_S);
}

#[test]
fn historical_utc_uses_the_same_gps_day_for_queries_and_models() {
    let nav = ionosphere_frames_at("1978 12 31 00 00 00", "1979 01 01 00 00 00");
    let utc = ObsEpochTime {
        year: 1979,
        month: 1,
        day: 1,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let epoch = assemble("UTC", utc, &nav);
    let exact = epoch.exact_solve_inputs().expect("exact receive label");

    // ERFA 2.0.1 gives TAI - UTC = 18 s. With TAI - GPS = 19 s, RTKLIB
    // time2epoch and time2doy give the arguments of 1978-12-31 23:59:59 GPS.
    assert_eq!(
        exact.receive_epoch,
        ExactEpoch::from_civil(1978, 12, 31, 23, 59, 59.0).unwrap()
    );
    assert_bits("GPS query", epoch.inputs.t_rx_j2000_s, -662_731_201.0);
    assert_bits(
        "GPS ionosphere frame",
        epoch.inputs.klobuchar.alpha[0],
        ALPHA_BEFORE,
    );
    assert_bits(
        "GPS second of day",
        epoch.inputs.t_rx_second_of_day_s,
        86_399.0,
    );
    assert_bits(
        "GPS day of year",
        epoch.inputs.day_of_year,
        f64::from_bits(0x4076_dfff_f3dd_1bb0),
    );
}

/// Equivalent labels of one instant give the same exact receive epoch, and a
/// label that is already GPS time keeps its own. The fractional BeiDou label
/// at the 2016 year boundary shares the exact query of its equivalent GPS
/// label even though RTKLIB gives them different GPS seconds of day.
#[test]
fn equivalent_labels_give_one_exact_gps_receive_epoch() {
    let nav = ionosphere_frames();
    let all = cases();
    for case in &all {
        let gps = all
            .iter()
            .find(|gps| {
                gps.scale == "GPS" && gps.gps_j2000_s.to_bits() == case.gps_j2000_s.to_bits()
            })
            .expect("GPS label of the instant");
        let expected = ExactEpoch::from_civil(
            gps.label.year,
            i32::from(gps.label.month),
            i32::from(gps.label.day),
            i32::from(gps.label.hour),
            i32::from(gps.label.minute),
            gps.label.second,
        )
        .unwrap();
        let assembled = assemble(&case.scale, case.label, &nav);
        let exact = assembled.exact_solve_inputs().unwrap().receive_epoch;
        assert_eq!(exact, expected, "{} {:?}", case.scale, case.label);
    }
}

/// A GPS-time observation queries a UTC, BeiDou or GLO SP3 product at the
/// product's own label of the instant, directly and wrapped with broadcast
/// context, and a GPS product at the observation's own label. The GPS second
/// of day, day of year and the broadcast ionosphere frame stay GPS time's.
/// Every observation label is checked against every product, including the
/// labels either side of the new year.
#[test]
fn sp3_queries_follow_the_product_time_scale_directly_and_wrapped() {
    let nav = ionosphere_frames();
    for time_system in ["GPS", "UTC", "BDT", "GLO"] {
        let sp3 = sp3_in(time_system);
        let wrapped = RinexSppSource::with_broadcast_context(&sp3, &nav);
        for case in cases() {
            let expected = case.product_j2000_s(time_system);
            for (route, epoch) in [
                ("direct", assemble(&case.scale, case.label, &sp3)),
                ("wrapped", assemble(&case.scale, case.label, &wrapped)),
            ] {
                let context = format!("{time_system} {route} {} {:?}", case.scale, case.label);
                assert_eq!(epoch.epoch, case.label, "{context}");
                assert_bits(&context, epoch.inputs.t_rx_j2000_s, expected);
                assert_bits(&context, epoch.inputs.t_rx_second_of_day_s, case.gps_sod_s);
                assert_bits(&context, epoch.inputs.day_of_year, case.gps_doy);
                let exact = epoch.exact_solve_inputs().expect("exact receive label");
                assert_bits(&context, exact.receive_epoch.j2000_seconds(), expected);
                if route == "wrapped" {
                    assert_bits(
                        &context,
                        epoch.inputs.klobuchar.alpha[0],
                        alpha_in_effect(case.gps_j2000_s),
                    );
                }
            }
        }
    }
}

fn declared(sp3: &Sp3) -> DeclaredScenarioSource<'_, Sp3> {
    DeclaredScenarioSource::new(
        sp3,
        ScenarioExternalProduct {
            kind: ScenarioExternalProductKind::Sp3,
            product_id: "made_up_day_20201770000_01D_05M".to_string(),
            content_digest: "declared".to_string(),
        },
    )
}

/// A product selected by `select_sp3` and a declared scenario source name the
/// time scale of the SP3 product they hold, so RINEX assembly through them,
/// with and without broadcast context, queries a UTC, BeiDou or GLO product at
/// the product's own label of the instant, as it queries the bare product.
/// Solving one ESBC epoch through each gives the bare product's result.
#[test]
fn selected_and_declared_sp3_sources_query_the_product_time_scale() {
    let nav = ionosphere_frames();
    let esbc_nav =
        BroadcastEphemeris::from_nav(&load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
            .expect("parse ESBC NAV");
    let esbc = ObsEpochTime {
        year: 2020,
        month: 6,
        day: 25,
        hour: 0,
        minute: 0,
        second: 0.0,
    };
    let esbc_obs = relabelled_obs("GPS", esbc);
    let esbc_options = RinexSppOptions::default_for(&esbc_obs).unwrap();
    let noon = sidereon_core::astro::time::j2000_seconds(2020, 6, 25, 12, 0, 0.0);
    for time_system in ["UTC", "BDT", "GLO"] {
        let products = [sp3_in(time_system)];
        let bare = &products[0];
        let selection =
            select_sp3(&products, noon, StalenessPolicy::default()).expect("select the product");
        let declared = declared(bare);
        assert_eq!(selection.query_time_scale(), bare.query_time_scale());
        assert_eq!(declared.query_time_scale(), bare.query_time_scale());
        for case in cases() {
            let expected = case.product_j2000_s(time_system);
            for (route, epoch) in [
                (
                    "selection",
                    assemble(&case.scale, case.label, &RinexSppSource::new(&selection)),
                ),
                (
                    "selection with NAV",
                    assemble(
                        &case.scale,
                        case.label,
                        &RinexSppSource::with_broadcast_context(&selection, &nav),
                    ),
                ),
                (
                    "declared",
                    assemble(&case.scale, case.label, &RinexSppSource::new(&declared)),
                ),
                (
                    "declared with NAV",
                    assemble(
                        &case.scale,
                        case.label,
                        &RinexSppSource::with_broadcast_context(&declared, &nav),
                    ),
                ),
            ] {
                let context = format!("{time_system} {route} {} {:?}", case.scale, case.label);
                assert_bits(&context, epoch.inputs.t_rx_j2000_s, expected);
                assert_bits(&context, epoch.inputs.t_rx_second_of_day_s, case.gps_sod_s);
                assert_bits(&context, epoch.inputs.day_of_year, case.gps_doy);
                let exact = epoch.exact_solve_inputs().expect("exact receive label");
                assert_bits(&context, exact.receive_epoch.j2000_seconds(), expected);
            }
        }
        let bare_solution = exact_solution_text(
            &RinexSppSource::with_broadcast_context(bare, &esbc_nav),
            &esbc_obs,
            &esbc_options,
        );
        for (route, solution) in [
            (
                "selection",
                exact_solution_text(
                    &RinexSppSource::with_broadcast_context(&selection, &esbc_nav),
                    &esbc_obs,
                    &esbc_options,
                ),
            ),
            (
                "declared",
                exact_solution_text(
                    &RinexSppSource::with_broadcast_context(&declared, &esbc_nav),
                    &esbc_obs,
                    &esbc_options,
                ),
            ),
        ] {
            assert_eq!(solution, bare_solution, "{time_system} {route}");
        }
    }
}

/// The first epoch's exact solution as text, with every `f64` in the shortest
/// form that reads back as the same value, so equal text means equal bits.
fn exact_solution_text<S>(source: &S, obs: &ObservationFile, options: &RinexSppOptions) -> String
where
    S: EphemerisSource + RinexSppAssemblySource,
{
    let solutions = solve_spp_from_rinex_obs_exact(source, obs, options, true).expect("assemble");
    format!("{:?}", solutions[0].solution)
}

/// Precise samples in TT, TDB, TCG or TCB are queried at the product's label of
/// each receive instant, directly and with broadcast context, while the GPS
/// second of day, day of year and ionosphere frame stay GPS time's. These
/// conversions move the label by a fraction of a second, so the adapter from the
/// `f64` receive time gives no exact label.
#[test]
fn precise_samples_in_coordinate_time_scales_are_queried_at_their_own_labels() {
    let nav = ionosphere_frames();
    for scale in COORDINATE_SCALES {
        let interpolant = interpolant_in(scale);
        assert_eq!(interpolant.query_time_scale(), Some(scale));
        for case in cases() {
            let expected = case.coordinate_j2000_s(scale);
            for (route, epoch) in [
                (
                    "direct",
                    assemble(&case.scale, case.label, &RinexSppSource::new(&interpolant)),
                ),
                (
                    "with NAV",
                    assemble(
                        &case.scale,
                        case.label,
                        &RinexSppSource::with_broadcast_context(&interpolant, &nav),
                    ),
                ),
            ] {
                let context = format!("{scale:?} {route} {} {:?}", case.scale, case.label);
                assert_eq!(epoch.epoch, case.label, "{context}");
                assert_bits(&context, epoch.inputs.t_rx_j2000_s, expected);
                assert_bits(&context, epoch.inputs.t_rx_second_of_day_s, case.gps_sod_s);
                assert_bits(&context, epoch.inputs.day_of_year, case.gps_doy);
                assert!(epoch.exact_solve_inputs().is_none(), "{context}");
                if route == "with NAV" {
                    assert_bits(
                        &context,
                        epoch.inputs.klobuchar.alpha[0],
                        alpha_in_effect(case.gps_j2000_s),
                    );
                }
            }
        }
    }
}

/// The same measurements labelled in TT, TDB, TCG or TCB assemble at the GPS
/// time of the label: TCG and TCB go to TT and TDB at the IAU rates, TDB to TT
/// through the TDB - TT series, and TT to GPS time by 51.184 s. Broadcast
/// navigation is queried at that GPS time and precise samples in each coordinate
/// time scale at their own label of the instant, directly and with broadcast
/// context; a source that declares no scale keeps the label. The GPS second of
/// day, day of year and ionosphere frame are GPS time's: each label of 00:00:30
/// falls before GPS midnight and before the frame transmitted at 00:00:10 GPS
/// time, where read as GPS time it would fall after both. Only an unconverted
/// label is exact through the `f64` adapter, including a TDB query of a TT label,
/// which differs from it by less than half a second.
#[test]
fn coordinate_time_observation_labels_assemble_at_their_gps_time() {
    let nav = ionosphere_frames();
    let interpolants = COORDINATE_SCALES.map(|scale| (scale, interpolant_in(scale)));
    for case in coordinate_label_cases() {
        let obs = obs_labelled_in(case.scale, case.label);
        let label = case.label;
        let label_j2000_s = sidereon_core::astro::time::civil::j2000_seconds(
            label.year,
            i32::from(label.month),
            i32::from(label.day),
            i32::from(label.hour),
            i32::from(label.minute),
            label.second,
        );
        let label_epoch = ExactEpoch::from_civil(
            label.year,
            i32::from(label.month),
            i32::from(label.day),
            i32::from(label.hour),
            i32::from(label.minute),
            label.second,
        )
        .unwrap();
        assert_bits("own label", case.query_j2000_s(case.scale), label_j2000_s);
        let mut routes = vec![
            (
                "broadcast".to_string(),
                TimeScale::Gpst,
                case.gps_j2000_s,
                true,
                assemble_obs(&obs, &nav),
            ),
            (
                "undeclared".to_string(),
                case.scale,
                label_j2000_s,
                false,
                assemble_obs(&obs, &Undeclared),
            ),
        ];
        for (scale, interpolant) in &interpolants {
            let expected = case.query_j2000_s(*scale);
            routes.push((
                format!("{scale:?}"),
                *scale,
                expected,
                false,
                assemble_obs(&obs, &RinexSppSource::new(interpolant)),
            ));
            routes.push((
                format!("{scale:?} with NAV"),
                *scale,
                expected,
                true,
                assemble_obs(
                    &obs,
                    &RinexSppSource::with_broadcast_context(interpolant, &nav),
                ),
            ));
        }
        for (route, query_scale, expected, ionosphere, epoch) in routes {
            let context = format!("{:?} {label:?} {route}", case.scale);
            assert_eq!(epoch.epoch, label, "{context}: original label kept");
            assert_bits(&context, epoch.inputs.t_rx_j2000_s, expected);
            assert_bits(&context, epoch.inputs.t_rx_second_of_day_s, case.gps_sod_s);
            assert_bits(&context, epoch.inputs.day_of_year, case.gps_doy);
            if ionosphere {
                assert_bits(
                    &context,
                    epoch.inputs.klobuchar.alpha[0],
                    alpha_in_effect(case.gps_j2000_s),
                );
            }
            let exact = epoch.exact_solve_inputs();
            if query_scale == case.scale {
                let exact = exact.expect("unconverted receive label");
                assert_eq!(exact.receive_epoch, label_epoch, "{context}");
                assert_bits(&context, exact.inputs.t_rx_j2000_s, label_j2000_s);
            } else {
                assert!(exact.is_none(), "{context}");
            }
        }
        if label.hour == 0 {
            assert!(case.gps_j2000_s < SECOND_FRAME_GPS_J2000_S);
            assert!(label_j2000_s > SECOND_FRAME_GPS_J2000_S);
            assert!(case.gps_doy > 366.0);
        }
    }
}

/// The first ESBC epoch labelled in TT, TDB, TCG and TCB solves on broadcast
/// navigation through the ordinary entry point and both exact entry points,
/// the exact ones to the same bits. Each label names an instant within a
/// millisecond of the epoch's GPS label, and the TT label 00:00:51.184 names
/// it exactly and solves to the GPS label's bits.
#[test]
fn coordinate_time_observation_files_solve_through_every_entry_point() {
    let nav =
        BroadcastEphemeris::from_nav(&load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
            .expect("parse ESBC NAV");
    let policy = SolvePolicy::default();
    let first = |solutions: &[RinexSppEpochSolution]| {
        solution_bits(solutions[0].solution.as_ref().expect("solve"))
    };
    let solve = |obs: &ObservationFile| {
        let options = RinexSppOptions::default_for(obs).unwrap();
        let ordinary =
            solve_spp_from_rinex_obs(&nav, obs, &options, true, policy).expect("ordinary");
        let exact = solve_spp_from_rinex_obs_exact(&nav, obs, &options, true).expect("exact");
        let exact_with_policy =
            solve_spp_from_rinex_obs_exact_with_policy(&nav, obs, &options, true, policy)
                .expect("exact with policy");
        assert_eq!(first(&exact_with_policy), first(&exact));
        (first(&ordinary), first(&exact))
    };
    let label = |minute, second| ObsEpochTime {
        year: 2020,
        month: 6,
        day: 25,
        hour: 0,
        minute,
        second,
    };
    let gps = solve(&relabelled_obs("GPS", label(0, 0.0)));
    assert_eq!(
        solve(&obs_labelled_in(TimeScale::Tt, label(0, 51.184))),
        gps
    );
    for (scale, label) in [
        (TimeScale::Tdb, label(0, 51.1843)),
        (TimeScale::Tcg, label(0, 52.1403)),
        (TimeScale::Tcb, label(1, 12.4593)),
    ] {
        let obs = obs_labelled_in(scale, label);
        let receive = assemble_obs(&obs, &nav).inputs.t_rx_j2000_s;
        let gps_epoch = sidereon_core::astro::time::j2000_seconds(2020, 6, 25, 0, 0, 0.0);
        assert!((receive - gps_epoch).abs() < 1e-3, "{scale:?}: {receive}");
        solve(&obs);
    }
}

/// A GPS-time observation with a GPS product is assembled exactly as the file
/// states it.
#[test]
fn gps_observation_with_gps_products_is_unchanged() {
    let nav = ionosphere_frames();
    let sp3 = sp3_in("GPS");
    let label = ObsEpochTime {
        year: 2020,
        month: 6,
        day: 25,
        hour: 0,
        minute: 0,
        second: 0.1234567,
    };
    for epoch in [
        assemble("GPS", label, &nav),
        assemble("GPS", label, &sp3),
        assemble(
            "GPS",
            label,
            &RinexSppSource::with_broadcast_context(&sp3, &nav),
        ),
    ] {
        let time = &sidereon_core::astro::time::civil::j2000_seconds;
        assert_bits(
            "j2000",
            epoch.inputs.t_rx_j2000_s,
            time(2020, 6, 25, 0, 0, 0.1234567),
        );
        assert_bits(
            "second of day",
            epoch.inputs.t_rx_second_of_day_s,
            sidereon_core::astro::time::second_of_day(0, 0, 0.1234567),
        );
        assert_bits(
            "day of year",
            epoch.inputs.day_of_year,
            sidereon_core::astro::time::day_of_year(2020, 6, 25, 0, 0, 0.1234567),
        );
    }
}

/// An epoch that is not the instant of the receive time is found, and no exact inputs are
/// made of the two.
#[test]
fn a_row_epoch_beside_another_receive_time_is_found() {
    let source = ionosphere_frames();
    let label = ObsEpochTime {
        year: 2020,
        month: 6,
        day: 24,
        hour: 12,
        minute: 0,
        second: 0.0,
    };
    let scale = source.query_time_scale();
    assert_eq!(scale, Some(TimeScale::Gpst));
    let row = assemble("GPS", label, &source);
    assert!(row.epoch_states_receive_time(scale));
    assert!(row.exact_solve_inputs().is_some());

    for (hour, second) in [(12, 0.5), (12, 1.0), (13, 0.0), (0, 0.0)] {
        let mut other = row.clone();
        other.epoch.hour = hour;
        other.epoch.second = second;
        assert!(!other.epoch_states_receive_time(scale), "{hour}:{second}");
        assert!(other.exact_solve_inputs().is_none());
    }

    // The label of the same instant in UTC, 18 s behind GPS time.
    let mut utc = row.clone();
    utc.epoch.hour = 11;
    utc.epoch.minute = 59;
    utc.epoch.second = 42.0;
    assert!(utc.epoch_states_receive_time(scale));

    // A label that is no date.
    let mut no_date = row;
    no_date.epoch.month = 13;
    assert!(!no_date.epoch_states_receive_time(scale));
}

/// A GPS label whose UTC label would fall before 1960, where ERFA `eraDat`
/// defines no UTC, is refused for a UTC product with both scales named. GPS time
/// itself is defined there, so the broadcast assembly succeeds.
#[test]
fn undefined_receive_times_are_typed_errors() {
    let label = ObsEpochTime {
        year: 1959,
        month: 12,
        day: 31,
        hour: 12,
        minute: 0,
        second: 0.0,
    };
    let nav = ionosphere_frames();
    let obs = relabelled_obs("GPS", label);
    let options = RinexSppOptions::default_for(&obs).unwrap();
    let sp3 = sp3_in("UTC");
    assert_eq!(
        spp_inputs_from_rinex_obs(&obs, &sp3, &options).unwrap_err(),
        RinexSppError::UndefinedReceiveTime {
            epoch_index: 0,
            observation_scale: sidereon_core::astro::time::TimeScale::Gpst,
            target_scale: sidereon_core::astro::time::TimeScale::Utc,
        }
    );
    assert!(spp_inputs_from_rinex_obs(&obs, &nav, &options).is_ok());
}

/// The time system of the header in effect is read at every epoch, through an
/// event that changes other header records.
#[test]
fn utc_labels_convert_on_both_sides_of_an_event() {
    let source = load_text(&["obs", "ESBC00DNK_R_20201770000_01D_30S_MO_120epoch.rnx"]);
    let second_epoch_end = source.match_indices("\n>").nth(2).unwrap().0 + 1;
    let event = format!(
        "> 2020 06 24 23 59 50.0000000  4  1\n{:<60}MARKER NAME\n",
        "ESBC EVENT"
    );
    let first_end = source.match_indices("\n>").nth(1).unwrap().0 + 1;
    let text = format!(
        "{}{}{}",
        &source[..first_end],
        event,
        &source[first_end..second_epoch_end]
    )
    .replace(
        FIRST_OBS,
        "  2020     6    24    23    59   42.0000000     UTC",
    )
    .replace(
        "> 2020 06 25 00 00 00.0000000",
        "> 2020 06 24 23 59 42.0000000",
    )
    .replace(
        "> 2020 06 25 00 00 30.0000000",
        "> 2020 06 25 00 00 12.0000000",
    );
    let obs = ObservationFile::parse(&text).expect("parse UTC file with an event");
    let options = RinexSppOptions::default_for(&obs).unwrap();
    let nav = ionosphere_frames();
    let epochs = spp_inputs_from_rinex_obs(&obs, &nav, &options).unwrap();
    assert_eq!(epochs.len(), 2);
    let time = &sidereon_core::astro::time::civil::j2000_seconds;
    assert_eq!(epochs[0].epoch_index, 0);
    assert_eq!(epochs[1].epoch_index, 2);
    assert_bits(
        "before",
        epochs[0].inputs.t_rx_j2000_s,
        time(2020, 6, 25, 0, 0, 0.0),
    );
    assert_bits(
        "after",
        epochs[1].inputs.t_rx_j2000_s,
        time(2020, 6, 25, 0, 0, 30.0),
    );
}

fn solution_bits(solution: &ReceiverSolution) -> Vec<u64> {
    let mut bits: Vec<u64> = solution
        .position
        .as_array()
        .iter()
        .map(|value| value.to_bits())
        .collect();
    bits.push(solution.rx_clock_s.to_bits());
    bits.extend(solution.residuals_m.iter().map(|value| value.to_bits()));
    bits
}

/// One ESBC epoch labelled in GPS time, UTC and BeiDou time solves to the same
/// bits on broadcast and on SP3 with broadcast context, through the ordinary
/// entry point and both exact entry points, while each solution keeps its
/// file's own label.
#[test]
fn equivalent_observation_files_solve_to_the_same_bits() {
    let nav =
        BroadcastEphemeris::from_nav(&load_text(&["nav", "ESBC00DNK_R_20201770000_01D_MN.rnx"]))
            .expect("parse ESBC NAV");
    let sp3 = sidereon_core::ephemeris::Sp3::parse(
        &std::fs::read(fixture_path(&[
            "sp3",
            "made_up_day_20201770000_01D_05M.sp3",
        ]))
        .unwrap(),
    )
    .expect("parse COD SP3");
    let wrapped = RinexSppSource::with_broadcast_context(&sp3, &nav);
    let label = |day, hour, minute, second| ObsEpochTime {
        year: 2020,
        month: 6,
        day,
        hour,
        minute,
        second,
    };
    let files = [
        ("GPS", label(25, 0, 0, 0.0)),
        ("UTC", label(24, 23, 59, 42.0)),
        ("BDT", label(24, 23, 59, 46.0)),
    ];
    let mut broadcast = Vec::new();
    let mut precise = Vec::new();
    for (scale, label) in files {
        let obs = relabelled_obs(scale, label);
        let options = RinexSppOptions::default_for(&obs).unwrap();
        let policy = SolvePolicy::default();
        for (out, ordinary, exact, exact_with_policy) in [
            (
                &mut broadcast,
                solve_spp_from_rinex_obs(&nav, &obs, &options, true, policy),
                solve_spp_from_rinex_obs_exact(&nav, &obs, &options, true),
                solve_spp_from_rinex_obs_exact_with_policy(&nav, &obs, &options, true, policy),
            ),
            (
                &mut precise,
                solve_spp_from_rinex_obs(&wrapped, &obs, &options, true, policy),
                solve_spp_from_rinex_obs_exact(&wrapped, &obs, &options, true),
                solve_spp_from_rinex_obs_exact_with_policy(&wrapped, &obs, &options, true, policy),
            ),
        ] {
            let ordinary = ordinary.unwrap();
            let exact = exact.unwrap();
            let exact_with_policy = exact_with_policy.unwrap();
            assert_eq!(ordinary[0].epoch, label);
            assert_eq!(exact[0].epoch, label);
            assert_eq!(exact_with_policy[0].epoch, label);
            let exact_bits = solution_bits(exact[0].solution.as_ref().expect("exact solve"));
            assert_eq!(
                solution_bits(
                    exact_with_policy[0]
                        .solution
                        .as_ref()
                        .expect("exact solve with policy")
                ),
                exact_bits,
                "{scale}: both exact entry points solve at the converted label"
            );
            out.push((
                solution_bits(ordinary[0].solution.as_ref().expect("ordinary solve")),
                exact_bits,
            ));
        }
    }
    for solutions in [&broadcast, &precise] {
        assert!(solutions.iter().all(|bits| bits == &solutions[0]));
    }
    assert_ne!(broadcast[0], precise[0]);
}
