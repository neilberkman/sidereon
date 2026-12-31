//! SBAS ionospheric grid, fast and long-term corrections against RTKLIB demo5
//! `75a2e562`, built with `-ffp-contract=off` and the portable libm.
//!
//! `fixtures/rtk/rtklib_sbas_corrections.json` is written by
//! `fixtures-generators/rtklib_spp_oracle/generate_sbas_corrections.sh`. It holds
//! eight message scenarios: the captured bodies of `sbas_real_vectors.rs` placed in
//! a complete correction set by constructed masks, delays and corrections; the
//! records of the gLAB EMS format example across a GPS week boundary; a
//! constructed set of every correction type over the bands 0, 4, 5 and 8 between
//! 55 S and 55 N, with missing points, and the polar bands 9 and 10; bands 0 and 1
//! beyond 55 degrees with bands 9 and 10, which carry the same points on the 65,
//! 75 and 85 degree rows, sent in an order other than RTKLIB's band order,
//! together with fast corrections that withdraw satellites and type 6 indices
//! that restore some of them and withdraw others; bands 0, 1 and 9 under three
//! IODIs, with a mask change on band 0, delays under its old IODI, and delays under
//! its new IODI for some blocks only; a band 0 mask that leaves out points and is
//! restored before band 0's delays are sent again; a band 1 mask that is
//! changed, takes two blocks of delays, and is reverted; and a PRN mask under a
//! new IODP that leaves out G04, keeps G01 to G03 at their slots and moves G05 to
//! G10 to the slot before theirs, followed by a type 6 message and then
//! corrections under the new IODP. The three IGP mask scenarios have no satellite
//! corrections. RTKLIB `sbsdecodemsg` and `sbsupdatecorr` apply each message;
//! `sbsioncorr` is evaluated over receivers (grid edges, the antimeridian, both
//! polar regions), look directions and times, and `sbssatcorr`, `sbslongcorr` and
//! `sbsfastcorr` over satellites and times either side of RTKLIB's fast (30 s with
//! the system latency) and long-term (1800 s) limits. The PRN mask scenario is
//! evaluated in stages, after leading runs of its messages: before the new mask,
//! between it and the first corrections under the new IODP, and after them.
//!
//! The ionospheric grid points are those of ICAO Annex 10 and DO-229, which are not always
//! the points of `sbsioncorr`. The look directions with another delay or variance by the
//! Annex are listed in `fixtures/sbas_grid_points_rtklib.json`, written by
//! `fixtures-generators/generate_sbas_grid_points.py`, which decodes the messages and
//! selects the points on its own. Those are compared with the values listed there, and all
//! others with RTKLIB.
//!
//! Every RTKLIB value is compared with `to_bits`. Where a case carries a `reference`, the
//! RTKLIB state it comes from was fed the inputs on which RTKLIB departs from RTCA
//! DO-229, as the generator states, and that is the value the crate gives:
//!
//! - RTKLIB `decode_sbstype26` reads a vertical delay of 511 ("do not use") as a
//!   usable 0 m delay. The crate never uses the entry. The reference sends the entry
//!   with GIVEI 15 ("not monitored"), which RTKLIB skips in the same way.
//! - RTKLIB `decode_longcorrh` refuses a half without the velocity code that has
//!   an empty record slot, and a half of another IODP, and its `&&` then drops the
//!   rest of the message: the other record of that half, and for type 25 the
//!   second half. The crate applies every record a valid half carries. The
//!   reference is fed a message RTKLIB decodes completely that carries the same
//!   corrections.
//! - RTKLIB `searchigp` looks up a longitude outside [-180, 180) for a pierce point
//!   west of 180 W, and for an 85 S corner of a cell between 75 S and 85 S within
//!   50 degrees of the antimeridian (-230 or 220), where no grid point lies, and
//!   returns no correction or a three-point one. The crate wraps the longitude.
//!   The reference enters each grid point again at its longitude shifted by 360
//!   degrees, where RTKLIB finds it with its own arithmetic.
//! - RTKLIB `decode_sbstype18` keeps a band's entries at their index among the
//!   masked points whatever mask follows, and `searchigp` reads each one at the
//!   point the band's latest mask places at its index. Where that is the point the
//!   entry's delay message was sent for, the crate reads the entry too, whatever
//!   masks came between. Where the mask places another point there, RTKLIB passes
//!   the entry's delay, GIVE and epoch to that point, one no message gave them to,
//!   and the crate does not read the entry until a mask places its own point at its
//!   index again. The reference state sets such entries aside after each mask and
//!   puts them back when a later mask places their point at their index again, and
//!   RTKLIB evaluates the rest.
//! - RTKLIB `decode_sbstype1` rewrites only the satellite of each PRN mask slot and
//!   keeps fast corrections, type 7 indicators and long-term corrections by slot,
//!   so a satellite a new mask moves to another slot takes the corrections that
//!   slot held for another satellite, with that satellite's IODE, until
//!   corrections under the new IODP arrive. The crate keeps each satellite's own
//!   corrections. The reference state gives each slot, after each mask, the
//!   corrections the earlier masks' slots last held for its satellite. A satellite
//!   the mask leaves out has no slot in either state, and RTKLIB and the crate
//!   give it no correction.
#![cfg(sidereon_repo_tests)]

use serde_json::Value;
use sidereon_core::astro::time::model::{GnssWeekTow, TimeScale};
use sidereon_core::astro::time::ExactEpoch;
use sidereon_core::constants::{F_L1_HZ, GPS_EPOCH_TO_J2000_S, SECONDS_PER_WEEK};
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::positioning::EphemerisSource;
use sidereon_core::sbas::{
    sbas_prn_to_sat, IssueAwareBroadcast, SbasBlock, SbasCorrectedEphemeris, SbasCorrectionStore,
    SbasPolicy, SbasSolveMode, SbasWireForm,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};

const ANNEX_FIXTURE: &str = include_str!("fixtures/sbas_grid_points_rtklib.json");
const FIXTURE: &str = include_str!("fixtures/rtk/rtklib_sbas_corrections.json");

fn fixture() -> Value {
    serde_json::from_str(FIXTURE).expect("fixture parses")
}

fn bits(value: &Value) -> f64 {
    f64::from_bits(u64::from_str_radix(value.as_str().expect("hex string"), 16).expect("hex"))
}

fn bits3(value: &Value) -> [f64; 3] {
    let v = value.as_array().expect("array");
    [bits(&v[0]), bits(&v[1]), bits(&v[2])]
}

fn same(a: f64, b: f64) -> bool {
    a.to_bits() == b.to_bits()
}

fn same3(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|i| same(a[i], b[i]))
}

fn int(value: &Value) -> i64 {
    value.as_i64().expect("integer")
}

/// GPS week and binary time of week to J2000 seconds, in the order the store forms
/// a message epoch; every time in the fixture makes each step exact.
fn j2000(week: i64, tow: f64) -> f64 {
    week as f64 * SECONDS_PER_WEEK + tow - GPS_EPOCH_TO_J2000_S
}

fn time_j2000(time: &Value) -> f64 {
    j2000(int(&time["week"]), bits(&time["tow"]))
}

fn satellite(value: &Value) -> Option<GnssSatelliteId> {
    let prn = int(&value["prn"]);
    match value["system"].as_str().expect("system") {
        "GPS" => GnssSatelliteId::new(GnssSystem::Gps, u8::try_from(prn).ok()?).ok(),
        "GLONASS" => GnssSatelliteId::new(GnssSystem::Glonass, u8::try_from(prn).ok()?).ok(),
        "SBAS" => sbas_prn_to_sat(u16::try_from(prn).ok()?),
        _ => None,
    }
}

fn hex_bytes(hex: &str) -> Vec<u8> {
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).expect("hex byte"))
        .collect()
}

/// The scenario's messages ingested in order, as RTKLIB applied them. A gLAB EMS
/// record is decoded in its framed form, CRC included; its second record carries
/// the preamble 0xA9, which only the lenient policy reads.
fn ingest(scenario: &Value, store: &mut SbasCorrectionStore) -> GnssSatelliteId {
    ingest_leading(scenario, store, None)
}

/// [`ingest`] for the scenario's first `count` messages, or all of them for `None`.
fn ingest_leading(
    scenario: &Value,
    store: &mut SbasCorrectionStore,
    count: Option<usize>,
) -> GnssSatelliteId {
    let geo = sbas_prn_to_sat(u16::try_from(int(&scenario["geo_prn"])).unwrap()).unwrap();
    let messages = scenario["messages"].as_array().unwrap();
    for message in &messages[..count.unwrap_or(messages.len())] {
        let block = match message["record"].as_str() {
            Some(record) => {
                assert_eq!(message["record_crc_matches"], Value::Bool(true));
                SbasBlock::decode_with_policy(
                    &hex_bytes(record),
                    SbasWireForm::Framed250,
                    SbasPolicy::Lenient,
                )
            }
            None => SbasBlock::decode_with_policy(
                &hex_bytes(message["body"].as_str().unwrap()),
                SbasWireForm::Body226,
                SbasPolicy::Lenient,
            ),
        }
        .expect("the message decodes")
        .0;
        let epoch = GnssWeekTow::new(
            TimeScale::Gpst,
            int(&message["week"]) as u32,
            int(&message["tow"]) as f64,
        )
        .unwrap();
        store.ingest(&block.message, geo, epoch).expect("ingest");
    }
    geo
}

fn scenarios() -> Vec<Value> {
    fixture()["scenarios"].as_array().unwrap().clone()
}

/// Every field of a store; equal text means equal bits, since `Debug` writes the
/// shortest decimals that read back.
fn contents(store: &SbasCorrectionStore) -> String {
    format!("{store:?}")
}

#[test]
fn a_cloned_store_holds_the_same_corrections_and_stays_independent() {
    let mut changed = 0;
    for scenario in scenarios() {
        let count = scenario["messages"].as_array().unwrap().len();
        let mut source = SbasCorrectionStore::new().allow_partial(true);
        ingest_leading(&scenario, &mut source, Some(count / 2));
        let half = contents(&source);

        let mut clone = source.clone();
        assert_eq!(contents(&clone), half);

        // The clone takes the whole scenario as its source would.
        ingest(&scenario, &mut clone);
        changed += usize::from(contents(&clone) != half);
        assert_eq!(contents(&source), half);
        ingest(&scenario, &mut source);
        assert_eq!(contents(&source), contents(&clone));
    }
    assert!(changed > 0);
}

/// The scenarios that carry satellite corrections and cases.
fn satellite_scenarios() -> Vec<Value> {
    scenarios()
        .into_iter()
        .filter(|scenario| scenario.get("satellite_cases").is_some())
        .collect()
}

/// The RTKLIB result the crate reproduces: the reference where the case has one.
fn expected(case: &Value) -> &Value {
    case.get("reference").unwrap_or(case)
}

/// The number of leading messages of each of the scenario's stages.
fn stage_counts(scenario: &Value) -> Vec<usize> {
    scenario
        .get("stages")
        .and_then(Value::as_array)
        .map_or_else(Vec::new, |stages| {
            stages
                .iter()
                .map(|stage| int(&stage["applied"]) as usize)
                .collect()
        })
}

/// The stores a scenario's satellite cases are evaluated on, each built by `new`:
/// one with every message ingested, and one per stage with the stage's leading
/// messages.
struct Stores {
    geo: GnssSatelliteId,
    all: SbasCorrectionStore,
    stages: Vec<SbasCorrectionStore>,
}

impl Stores {
    fn new(scenario: &Value, new: impl Fn() -> SbasCorrectionStore) -> Self {
        let mut all = new();
        let geo = ingest(scenario, &mut all);
        let stages = stage_counts(scenario)
            .into_iter()
            .map(|count| {
                let mut store = new();
                ingest_leading(scenario, &mut store, Some(count));
                store
            })
            .collect();
        Self { geo, all, stages }
    }

    /// The store a case is evaluated on, and the corrections RTKLIB's reference
    /// state holds there.
    fn for_case<'a>(
        &'a self,
        scenario: &'a Value,
        case: &Value,
    ) -> (&'a SbasCorrectionStore, &'a Value) {
        match case.get("stage") {
            Some(stage) => {
                let k = int(stage) as usize;
                (
                    &self.stages[k],
                    &scenario["stages"][k]["reference_corrections"],
                )
            }
            None => (&self.all, &scenario["reference_corrections"]),
        }
    }
}

/// Every message RTKLIB applied and its scaled fields as RTKLIB `decode_sbstype*`
/// stores them: fast range corrections with their UDREI, IODF and epoch (the store
/// adds the message type 7 system latency), long-term deltas with RTKLIB's
/// `P2_11`, `P2_31` and `P2_39` scales and reference epochs, and GEO navigation.
/// A scenario with stages is also checked after each stage's leading messages,
/// for the satellites the mask of that stage lists.
#[test]
fn decoded_corrections_match_rtklib_sbsupdatecorr() {
    for scenario in satellite_scenarios() {
        let name = scenario["name"].as_str().unwrap();
        let mut store = SbasCorrectionStore::new();
        let geo = ingest(&scenario, &mut store);
        check_decoded(name, &store, geo, &scenario["reference_corrections"]);
        for (k, count) in stage_counts(&scenario).into_iter().enumerate() {
            let mut staged = SbasCorrectionStore::new();
            ingest_leading(&scenario, &mut staged, Some(count));
            check_decoded(
                &format!("{name} stage {k}"),
                &staged,
                geo,
                &scenario["stages"][k]["reference_corrections"],
            );
        }

        if let Some(geo_nav) = scenario.get("geo_nav") {
            let got = store.geo_nav(geo).expect("GEO navigation");
            assert!(same3(got.position_ecef_m, bits3(&geo_nav["pos"])));
            assert!(same3(got.velocity_ecef_m_s, bits3(&geo_nav["vel"])));
            assert!(same3(got.acceleration_ecef_m_s2, bits3(&geo_nav["acc"])));
            assert!(same(got.clock_offset_s, bits(&geo_nav["af0"])));
            assert!(same(got.clock_drift_s_s, bits(&geo_nav["af1"])), "GEO af1");
            assert!(same(got.t0_j2000_s, time_j2000(&geo_nav["t0"])));
            assert_eq!(i64::from(got.ura_index), int(&geo_nav["sva"]));
        }
    }
}

/// The stored fast and long-term corrections of every satellite RTKLIB's
/// `corrections` list, against that list.
fn check_decoded(
    name: &str,
    store: &SbasCorrectionStore,
    geo: GnssSatelliteId,
    corrections: &Value,
) {
    let latency_s = int(&corrections["tlat"]) as f64;
    let mut fast_checked = 0;
    let mut long_checked = 0;
    for entry in corrections["satellites"].as_array().unwrap() {
        let Some(sat) = satellite(&entry["sat"]) else {
            continue;
        };
        // A correction with UDREI 14 or 15 is kept as RTKLIB keeps it; only
        // `sbsfastcorr` refuses it.
        if let Some(fast) = entry.get("fast") {
            let udre = int(&fast["udre"]);
            let got = store.fast(geo, sat).expect("fast correction");
            assert!(same(got.prc_m, bits(&fast["prc"])), "{name} {sat} prc");
            assert_eq!(i64::from(got.udrei), udre - 1, "{name} {sat} udrei");
            assert_eq!(i64::from(got.iodf), int(&fast["iodf"]), "{name} {sat} iodf");
            assert!(
                same(got.t_of_j2000_s, time_j2000(&fast["t0"]) + latency_s),
                "{name} {sat} t0"
            );
            fast_checked += 1;
        }
        let long = store.long_term(geo, sat);
        match entry.get("long_term") {
            Some(rtklib) => {
                let got = long.unwrap_or_else(|| panic!("{name} {sat} long-term correction"));
                assert_eq!(i64::from(got.iode), int(&rtklib["iode"]), "{name} {sat}");
                assert!(
                    same3(got.delta_ecef_m, bits3(&rtklib["dpos"])),
                    "{name} {sat}"
                );
                assert!(
                    same3(got.delta_ecef_rate_m_s, bits3(&rtklib["dvel"])),
                    "{name} {sat} dvel"
                );
                assert!(same(got.delta_af0_s, bits(&rtklib["daf0"])), "{name} {sat}");
                assert!(
                    same(got.delta_af1_s_s, bits(&rtklib["daf1"])),
                    "{name} {sat}"
                );
                assert!(
                    same(got.t0_j2000_s, time_j2000(&rtklib["t0"])),
                    "{name} {sat}"
                );
                long_checked += 1;
            }
            None => assert!(long.is_none(), "{name} {sat} has no long-term correction"),
        }
    }
    assert!(fast_checked > 0 && long_checked > 0, "{name}");
}

/// `SbasIonoGrid::slant_delay_m` and `slant_variance_m2` at L1 against RTKLIB
/// `sbsioncorr`, delay and variance, bit for bit, and no delay exactly where RTKLIB gives no
/// correction. Where ICAO Annex 10 selects other grid points or weights than RTKLIB, the
/// values of the Annex count instead, computed by the fixture's generator. In four cases the
/// pierce point is within rounding of a grid line, the points that differ have weights of
/// about 1e-16, and the last digit of the result is another.
#[test]
fn iono_grid_matches_rtklib_sbsioncorr() {
    let mut cases = 0;
    let mut covered = 0;
    let mut dropped = 0;
    let mut recovered = 0;
    let mut reweighted = 0;
    let annex: Value = serde_json::from_str(ANNEX_FIXTURE).expect("fixture parses");
    let annex: std::collections::BTreeMap<(&str, usize), &Value> = annex["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let scenario = case["scenario"].as_str().unwrap();
            ((scenario, int(&case["case"]) as usize), case)
        })
        .collect();
    let mut by_annex = 0;
    let mut on_grid_lines = 0;
    for scenario in scenarios() {
        let Some(iono) = scenario.get("iono") else {
            continue;
        };
        let name = scenario["name"].as_str().unwrap();
        let mut store = SbasCorrectionStore::new();
        let geo = ingest(&scenario, &mut store);
        let grid = store
            .iono_grid(geo)
            .expect("ionospheric grid")
            .clone()
            .with_variance_model(sidereon_core::sbas::SbasIonoVarianceModel::RtklibAgeScaled);
        let receivers = scenario["receivers"].as_array().unwrap();
        let times = scenario["iono_times"].as_array().unwrap();
        for (index, case) in iono.as_array().unwrap().iter().enumerate() {
            let rx = &receivers[int(&case["rx"]) as usize];
            let receiver =
                Wgs84Geodetic::new(bits(&rx["lat"]), bits(&rx["lon"]), bits(&rx["h"])).unwrap();
            let t_j2000_s = time_j2000(&times[int(&case["t"]) as usize]);
            let (azimuth, elevation) = (bits(&case["az"]), bits(&case["el"]));
            let delay = grid.slant_delay_m(receiver, elevation, azimuth, F_L1_HZ);
            let variance = grid.slant_variance_m2(receiver, elevation, azimuth, F_L1_HZ, t_j2000_s);
            let want = expected(case);
            if let Some(listed) = annex.get(&(name, index)) {
                let do229 = grid.slant_variance_do229_m2(receiver, elevation, azimuth, F_L1_HZ);
                for (got, key) in [
                    (delay, "delay_m"),
                    (variance, "aged_variance_m2"),
                    (do229, "variance_m2"),
                ] {
                    match (got, listed[key].as_f64()) {
                        (Some(got), Some(exact)) => assert!(
                            (got - exact).abs() <= 1.0e-11 * exact,
                            "{name} {index} {key}: {got:e}, Annex {exact:e}"
                        ),
                        (got, exact) => assert_eq!(got, exact, "{name} {index} {key}"),
                    }
                }
                by_annex += 1;
            } else if int(&want["stat"]) == 1 {
                let (delay, variance) = (delay.expect("delay"), variance.expect("variance"));
                let rtklib = (bits(&want["delay"]), bits(&want["var"]));
                if !(same(delay, rtklib.0) && same(variance, rtklib.1)) {
                    assert!(
                        (delay / rtklib.0 - 1.0).abs() < 5.0e-16
                            && (variance / rtklib.1 - 1.0).abs() < 5.0e-16,
                        "{name} {case}: delay {delay:e}, variance {variance:e}, RTKLIB {rtklib:?}"
                    );
                    on_grid_lines += 1;
                }
                covered += 1;
            } else {
                assert!(delay.is_none() && variance.is_none(), "{name} {case}");
            }
            // RTKLIB as broadcast corrects with a do-not-use point the crate leaves
            // out or with an entry a mask change gave to another point, or finds no
            // corner at a longitude outside [-180, 180).
            if let Some(reference) = case.get("reference") {
                match (int(&case["stat"]), int(&reference["stat"])) {
                    (1, 0) => dropped += 1,
                    (0, 1) => recovered += 1,
                    _ => reweighted += 1,
                }
            }
            cases += 1;
        }
    }
    assert!(
        cases > 1000 && covered > 500,
        "{cases} cases, {covered} covered"
    );
    assert_eq!(by_annex, annex.len());
    assert_eq!(on_grid_lines, 4);
    assert!(
        dropped > 0 && recovered > 0 && reweighted > 0,
        "{dropped} dropped, {recovered} recovered, {reweighted} reweighted"
    );
}

/// A broadcast state that ignores the issue of data: RTKLIB `sbssatcorr` corrects
/// the state it is handed.
struct BaseState {
    sat: GnssSatelliteId,
    state: ([f64; 3], f64),
}

impl EphemerisSource for BaseState {
    fn position_clock_at_j2000_s(
        &self,
        sat: GnssSatelliteId,
        _t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        (sat == self.sat).then_some(self.state)
    }
}

impl IssueAwareBroadcast for BaseState {
    fn state_by_iode_at(
        &self,
        sat: GnssSatelliteId,
        _iode: u8,
        t_j2000_s: f64,
    ) -> Option<([f64; 3], f64)> {
        self.position_clock_at_j2000_s(sat, t_j2000_s)
    }
}

/// The corrected state and its variance against RTKLIB `sbssatcorr`: the
/// long-term position delta added to the base position, `dts + (dclk + prc / c)`
/// for the clock, and `varfcorr + degfcorr t² / 2` for the variance, where `t`
/// counts the system latency. Where RTKLIB refuses the satellite (a fast correction
/// past 30 s, a long-term one past 1800 s, none at all, a latest UDREI of 14 or 15)
/// the SBAS-only source returns no state, and a satellite a type 6 index restored
/// is corrected with the range correction its UDREI 14 or 15 message carried. A
/// satellite the latest PRN mask leaves out is refused too, and one it moves to
/// another slot is corrected with its own corrections. Both the scalar and the
/// exact-epoch paths are checked.
#[test]
fn corrected_states_match_rtklib_sbssatcorr() {
    let mut corrected = 0;
    let mut refused = 0;
    for scenario in satellite_scenarios() {
        let name = scenario["name"].as_str().unwrap();
        let stores = Stores::new(&scenario, SbasCorrectionStore::new);
        let geo = stores.geo;
        let times = scenario["sat_times"].as_array().unwrap();
        for case in scenario["satellite_cases"].as_array().unwrap() {
            let (store, _) = stores.for_case(&scenario, case);
            let sat = satellite(&case["sat"]).unwrap();
            let t_j2000_s = time_j2000(&times[int(&case["t"]) as usize]);
            let base = BaseState {
                sat,
                state: (bits3(&case["rs0"]), bits(&case["dts0"])),
            };
            let source =
                SbasCorrectedEphemeris::new(&base, store, geo).with_mode(SbasSolveMode::SbasOnly);
            let query = ExactEpoch::from_binary_j2000_seconds(t_j2000_s).unwrap();
            let scalar = source.position_clock_at_j2000_s(sat, t_j2000_s);
            let exact = source
                .try_position_clock_group_delay_selected_at_epoch_query(sat, &query, &query)
                .expect("exact query")
                .map(|state| (state.value.0, state.value.1));
            let want = expected(case);
            if int(&want["stat"]) == 1 {
                let rs = bits3(&want["rs"]);
                let dts = bits(&want["dts"]);
                let var = bits(&want["var"]);
                for (path, state) in [("scalar", scalar), ("exact", exact)] {
                    let (position, clock) = state.unwrap_or_else(|| panic!("{name} {case} {path}"));
                    assert!(
                        same3(position, rs),
                        "{name} {case} {path} position {position:?}"
                    );
                    assert!(same(clock, dts), "{name} {case} {path} clock {clock:e}");
                }
                let variance = source.ephemeris_variance_m2(sat, t_j2000_s, t_j2000_s);
                assert!(same(variance, var), "{name} {case} variance {variance:e}");
                let variance = source.ephemeris_variance_at_epoch_query(sat, &query, &query);
                assert!(
                    same(variance, var),
                    "{name} {case} exact variance {variance:e}"
                );
                corrected += 1;
            } else {
                assert!(scalar.is_none() && exact.is_none(), "{name} {case}");
                refused += 1;
            }
        }
    }
    assert!(
        corrected > 50 && refused > 50,
        "{corrected} corrected, {refused} refused"
    );
}

/// Whether the satellite's latest fast correction in RTKLIB's reference state
/// `corrections` carries UDREI 14 ("not monitored") or 15 ("do not use").
fn withdrawn(corrections: &Value, sat: GnssSatelliteId) -> bool {
    corrections["satellites"]
        .as_array()
        .unwrap()
        .iter()
        .any(|entry| {
            satellite(&entry["sat"]) == Some(sat)
                && entry
                    .get("fast")
                    .is_some_and(|fast| int(&fast["udre"]) >= 15)
        })
}

/// RTKLIB `sbslongcorr` and `sbsfastcorr` each on its own, through a store that
/// allows partial corrections over a zero base state: the position is the
/// long-term delta wherever RTKLIB gives one, the clock is the long-term clock
/// delta where the fast correction has expired, and the variance is the fast
/// correction's wherever RTKLIB gives one.
#[test]
fn long_term_and_fast_deltas_match_rtklib_each_alone() {
    let mut long_terms = 0;
    let mut fasts = 0;
    for scenario in satellite_scenarios() {
        let name = scenario["name"].as_str().unwrap();
        let stores = Stores::new(&scenario, || SbasCorrectionStore::new().allow_partial(true));
        let geo = stores.geo;
        let times = scenario["sat_times"].as_array().unwrap();
        for case in scenario["satellite_cases"].as_array().unwrap() {
            let (store, corrections) = stores.for_case(&scenario, case);
            let sat = satellite(&case["sat"]).unwrap();
            let t_j2000_s = time_j2000(&times[int(&case["t"]) as usize]);
            let base = BaseState {
                sat,
                state: ([0.0; 3], 0.0),
            };
            let source =
                SbasCorrectedEphemeris::new(&base, store, geo).with_mode(SbasSolveMode::SbasOnly);
            let state = source.position_clock_at_j2000_s(sat, t_j2000_s);
            let want = expected(case);
            let long = &want["long_term"];
            let fast = &want["fast"];
            // A latest UDREI of 14 or 15 withdraws the satellite, which then has no
            // state even with partial corrections allowed; RTKLIB `sbssatcorr`
            // refuses it too, and has no partial correction.
            if withdrawn(corrections, sat) {
                assert!(state.is_none(), "{name} {case}");
                continue;
            }
            let long_ok = int(&long["stat"]) == 1 && sat.system == GnssSystem::Gps;
            let fast_ok = int(&fast["stat"]) == 1;
            match state {
                None => assert!(!long_ok && !fast_ok, "{name} {case}"),
                Some((position, clock)) => {
                    assert!(long_ok || fast_ok, "{name} {case}");
                    if long_ok {
                        assert!(same3(position, bits3(&long["drs"])), "{name} {case} drs");
                        long_terms += 1;
                        if !fast_ok {
                            assert!(same(clock, bits(&long["ddts"])), "{name} {case} ddts");
                        }
                    }
                    if fast_ok {
                        let variance = source.ephemeris_variance_m2(sat, t_j2000_s, t_j2000_s);
                        assert!(same(variance, bits(&fast["var"])), "{name} {case} fast var");
                        fasts += 1;
                    }
                }
            }
        }
    }
    assert!(
        long_terms > 50 && fasts > 50,
        "{long_terms} long-term, {fasts} fast"
    );
}
