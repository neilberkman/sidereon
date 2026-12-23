#![cfg(sidereon_repo_tests)]

//! [`predict`] against compiled RTKLIB demo5 `75a2e562`.
//!
//! `fixtures-generators/rtklib_predict_oracle/generate.sh` writes
//! `tests/fixtures/rtk/rtklib_predict_oracle.json` in two steps. This test, run with
//! `SIDEREON_PREDICT_ORACLE_CASES` naming a file, writes every case [`predict`]
//! computes with the inputs RTKLIB takes from it: the transmission epoch of the
//! geometric light-time iteration, the flight time, and the satellite position and
//! velocity rotated into the reception-epoch frame over that flight time. RTKLIB has
//! neither the iteration nor the rotation, so those values are regression locks. The
//! compiled RTKLIB program then evaluates the satellite at that transmission epoch and
//! forms the geometry from the position [`predict`] ranges.
//!
//! The components compared with RTKLIB, bit for bit:
//!
//! - satellite position, velocity and clock at the transmission epoch: `peph2pos` with
//!   no antenna offset for SP3 (position, and velocity as the difference of the
//!   positions 1 ms apart over 1 ms) and `pephpos`'s product clock, which is
//!   `peph2pos`'s clock before its relativistic term; for broadcast records `satpos`
//!   with `EPHOPT_BRDC`, as `satposs` calls it, with the record selected at the
//!   reception epoch (`teph`) among the Galileo records of the E1 clocks that
//!   [`BroadcastEphemeris::from_nav`] keeps, and evaluated at the transmission epoch.
//!   Three broadcast reception epochs sit midway between two records' reference times,
//!   where `seleph` and `selgeph` keep the later record and the transmission epoch,
//!   before the midpoint, is nearer the earlier one. A fourth sits just after the
//!   reference time of a Galileo record, which `seleph` takes only once its `toe` is
//!   past, so the reception epoch selects it and the transmission epoch does not;
//! - `peph2pos`'s clock, as the product clock plus
//!   [`ObservableEphemerisSource::clock_relativity_s`];
//! - geometric range and line of sight: the `norm` and unit vector of `geodist` for the
//!   satellite position [`predict`] ranges, without `geodist`'s first-order Sagnac
//!   term, for which [`predict`] rotates the satellite instead;
//! - azimuth and elevation: `satazel` of that unit vector at `ecef2pos` of the
//!   receiver, in degrees as radians times `R2D`;
//! - range rate: `dot3` of the satellite velocity relative to the static receiver and
//!   the unit vector, the first term of `resdop`'s rate, without its first-order Sagnac
//!   term.
//!
//! Where light time and Sagnac correction are both on, the rotated position and
//! velocity are regression locks, and the unrotated ones, from
//! [`transmit_time_satellite_state`] and [`transmit_velocity_m_s`], are compared with
//! RTKLIB. Elsewhere the flight time is zero or the rotation is off, and [`predict`]'s
//! satellite position and velocity are RTKLIB's.
//!
//! The Doppler is a regression lock. RTKLIB forms no Doppler from a range rate: `resdop`
//! only turns a measured one into a rate, `-D * CLIGHT / freq`. [`predict`]'s Doppler is
//! `-range_rate * carrier_hz / C` with `carrier_hz` the GPS L1 frequency, two roundings
//! after the range rate compared with RTKLIB above, so the locked bits cover those two
//! roundings only.
//!
//! [`pseudorange_transmit_geometry`] and [`pseudorange_transmit_satellite_state`],
//! which place a pseudorange at a given transmission epoch, are compared with RTKLIB
//! `satposs` and `geodist` at the same transmission epochs, in every case: the same
//! `satpos` or `peph2pos` state, not rotated; the full `geodist` return with the Sagnac
//! term on, its norm with it off, the unit vector, and `satazel` of that unit vector at
//! `ecef2pos` of the receiver.

use serde_json::Value;
use sha2::{Digest, Sha256};
use sidereon_core::ephemeris::{BroadcastEphemeris, Sp3};
use sidereon_core::observables::{
    predict, predict_transmit_geometry, pseudorange_transmit_geometry,
    pseudorange_transmit_satellite_state, transmit_time_satellite_state, transmit_velocity_m_s,
    ObservableEphemerisSource, PredictOptions, TransmitTimeOptions,
};
use sidereon_core::{GnssSatelliteId, GnssSystem};
use std::fmt::Write as _;

const FIXTURE: &str = "tests/fixtures/rtk/rtklib_predict_oracle.json";
const SP3_PATH: &str = "tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3";
const NAV_PATH: &str = "tests/fixtures/nav/BRDM00DLR_S_20201760000_01D_MN.rnx";
const RTKLIB_REVISION: &str = "75a2e56275485b21a67bd35bc94bbeb8936e1a74";
const CASES_ENV: &str = "SIDEREON_PREDICT_ORACLE_CASES";

/// Receivers, ECEF metres: mid-latitude Europe, 79 degrees north, 78 degrees south,
/// either side of the antimeridian at 17 degrees south, and southern Africa.
const RECEIVERS_ECEF_M: [[f64; 3]; 6] = [
    [3_512_900.0, 780_500.0, 5_248_700.0],
    [1_202_433.9, 252_632.3, 6_237_772.5],
    [-1_311_703.2, 311_814.6, -6_213_255.2],
    [-6_101_195.0, 532.4, -1_852_810.0],
    [-6_101_195.0, -532.4, -1_852_810.0],
    [5_084_625.0, 2_670_366.0, -2_768_494.0],
];

/// Reception epochs, GPST seconds since J2000, on 2020-06-24: 03:17:30, 12:00:00,
/// 14:40:37.25 and 23:20:00.
const EPOCHS_J2000_S: [f64; 4] = [646_240_650.0, 646_272_000.0, 646_281_637.25, 646_312_800.0];

/// Broadcast reception epochs midway between two records' reference times, GPST seconds
/// since J2000, on 2020-06-24: 11:00:00, between the 10:00 and 12:00 GPS records of
/// G05, G21 and G30; 11:30:14, between the 11:00 and 12:00 BDT records of C01 and C11;
/// and 12:00:18, between the 11:45 and 12:15 UTC records of R07. RTKLIB selects the
/// later record there, and the transmission epoch of each, about 0.07 s earlier, is
/// nearer the earlier record.
const NAV_TIE_EPOCHS_J2000_S: [f64; 3] = [646_268_400.0, 646_270_214.0, 646_272_018.0];

/// A broadcast reception epoch just after a Galileo record's reference time, GPST
/// seconds since J2000: 11:00:00.05 on 2020-06-24, 0.05 s after the 11:00:00 GST
/// `toe` (298800 s of week) of the E11 and E24 I/NAV and F/NAV records. `seleph`
/// takes a Galileo record only if its `toe` is before the selection epoch, so it
/// selects the 11:00 record at this reception epoch, and the transmission epoch, at
/// least 0.077 s earlier for a Galileo orbit, falls before that `toe`, where the
/// latest record is the 10:50 one.
const NAV_GALILEO_TOE_EPOCHS_J2000_S: [f64; 1] = [646_268_400.05];

const SP3_SATELLITES: [&str; 6] = ["G05", "G21", "G30", "R07", "R19", "E11"];
const NAV_SATELLITES: [&str; 8] = ["G05", "G21", "G30", "E11", "E24", "C01", "C11", "R07"];

/// `(light_time, sagnac)`: the default for every case, and the other three for the
/// first receiver.
const OPTIONS: [(bool, bool); 4] = [(true, true), (true, false), (false, true), (false, false)];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Product {
    Sp3,
    Nav,
}

impl Product {
    fn token(self) -> &'static str {
        match self {
            Self::Sp3 => "sp3",
            Self::Nav => "nav",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct Case {
    product: Product,
    sat: GnssSatelliteId,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    light_time: bool,
    sagnac: bool,
}

impl Case {
    fn options(&self) -> PredictOptions {
        let mut options = PredictOptions::default();
        options.light_time = self.light_time;
        options.sagnac = self.sagnac;
        options
    }

    fn transmit_options(&self) -> TransmitTimeOptions {
        let mut options = TransmitTimeOptions::default();
        options.light_time = self.light_time;
        options.sagnac = self.sagnac;
        options
    }

    /// Whether [`predict`] rotates the satellite over a nonzero flight time.
    fn rotated(&self) -> bool {
        self.light_time && self.sagnac
    }

    fn label(&self) -> String {
        format!(
            "{} {} rx {:?} t {} lt {} sagnac {}",
            self.product.token(),
            self.sat,
            self.receiver_ecef_m,
            self.t_rx_j2000_s,
            self.light_time,
            self.sagnac
        )
    }
}

fn sat_id(token: &str) -> GnssSatelliteId {
    let mut chars = token.chars();
    let system = chars
        .next()
        .and_then(GnssSystem::from_letter)
        .unwrap_or_else(|| panic!("bad satellite token {token:?}"));
    let prn = chars
        .as_str()
        .parse::<u8>()
        .unwrap_or_else(|_| panic!("bad satellite token {token:?}"));
    GnssSatelliteId::new(system, prn).expect("valid satellite id")
}

fn grid() -> Vec<Case> {
    let nav_epochs: Vec<f64> = EPOCHS_J2000_S
        .into_iter()
        .chain(NAV_TIE_EPOCHS_J2000_S)
        .chain(NAV_GALILEO_TOE_EPOCHS_J2000_S)
        .collect();
    let mut cases = Vec::new();
    for (product, satellites, epochs) in [
        (Product::Sp3, &SP3_SATELLITES[..], &EPOCHS_J2000_S[..]),
        (Product::Nav, &NAV_SATELLITES[..], &nav_epochs[..]),
    ] {
        for (receiver_index, receiver_ecef_m) in RECEIVERS_ECEF_M.iter().enumerate() {
            let options = if receiver_index == 0 {
                &OPTIONS[..]
            } else {
                &OPTIONS[..1]
            };
            for &(light_time, sagnac) in options {
                for &t_rx_j2000_s in epochs {
                    for token in satellites {
                        cases.push(Case {
                            product,
                            sat: sat_id(token),
                            receiver_ecef_m: *receiver_ecef_m,
                            t_rx_j2000_s,
                            light_time,
                            sagnac,
                        });
                    }
                }
            }
        }
    }
    cases
}

fn fixture_path(relative_path: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(relative_path)
}

fn fixture_bytes(relative_path: &str) -> Vec<u8> {
    std::fs::read(fixture_path(relative_path)).expect("read fixture")
}

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

struct Sources {
    sp3: Sp3,
    nav: BroadcastEphemeris,
}

impl Sources {
    fn load() -> Self {
        let sp3 = Sp3::parse(&fixture_bytes(SP3_PATH)).expect("parse SP3 fixture");
        let nav_text = String::from_utf8(fixture_bytes(NAV_PATH)).expect("NAV fixture text");
        let mut nav = BroadcastEphemeris::from_nav(&nav_text).expect("parse NAV fixture");
        nav.set_selection_policy(
            sidereon_core::ephemeris::BroadcastSelectionPolicy::RtklibNearestReference,
        );
        Self { sp3, nav }
    }

    fn get(&self, product: Product) -> &dyn ObservableEphemerisSource {
        match product {
            Product::Sp3 => &self.sp3,
            Product::Nav => &self.nav,
        }
    }
}

fn bits(value: f64) -> String {
    format!("{:016x}", value.to_bits())
}

/// The inputs RTKLIB takes from [`predict`], one case per line:
/// `product satellite t_rx receiver_x receiver_y receiver_z light_time sagnac t_tx tau
/// rotated x y z vx vy vz doppler`, every binary64 as its 16 hexadecimal digits. The
/// generator writes the Doppler back unchanged as a regression lock.
fn write_cases(path: &str) {
    let sources = Sources::load();
    let mut text = String::new();
    let mut written = 0;
    for case in grid() {
        let source = sources.get(case.product);
        let Ok(prediction) = predict(
            source,
            case.sat,
            case.receiver_ecef_m,
            case.t_rx_j2000_s,
            case.options(),
        ) else {
            continue;
        };
        let geometry = predict_transmit_geometry(
            source,
            case.sat,
            case.receiver_ecef_m,
            case.t_rx_j2000_s,
            case.options(),
            0.0,
        )
        .expect("transmit geometry of a predicted case");
        assert_eq!(
            geometry.transmit_time_j2000_s.to_bits(),
            prediction.transmit_time_j2000_s.to_bits()
        );
        write!(
            text,
            "{} {} {} {} {} {} {} {} {} {} {}",
            case.product.token(),
            case.sat,
            bits(case.t_rx_j2000_s),
            bits(case.receiver_ecef_m[0]),
            bits(case.receiver_ecef_m[1]),
            bits(case.receiver_ecef_m[2]),
            u8::from(case.light_time),
            u8::from(case.sagnac),
            bits(prediction.transmit_time_j2000_s),
            bits(geometry.signal_flight_time_s),
            u8::from(case.rotated()),
        )
        .unwrap();
        for value in prediction
            .sat_pos_ecef_m
            .into_iter()
            .chain(prediction.sat_velocity_m_s)
        {
            write!(text, " {}", bits(value)).unwrap();
        }
        write!(text, " {}", bits(prediction.doppler_hz)).unwrap();
        text.push('\n');
        written += 1;
    }
    std::fs::write(path, text).expect("write prediction oracle cases");
    eprintln!("wrote {written} prediction oracle cases to {path}");
}

fn hex(value: &Value) -> f64 {
    let text = value.as_str().expect("hexadecimal binary64");
    f64::from_bits(u64::from_str_radix(text, 16).expect("16 hexadecimal digits"))
}

fn hex3(value: &Value) -> [f64; 3] {
    let values = value.as_array().expect("three binary64");
    assert_eq!(values.len(), 3);
    [hex(&values[0]), hex(&values[1]), hex(&values[2])]
}

fn assert_bits(label: &str, got: f64, want: f64) {
    assert_eq!(
        got.to_bits(),
        want.to_bits(),
        "{label}: {got:?} != {want:?}"
    );
}

fn assert_bits3(label: &str, got: [f64; 3], want: [f64; 3]) {
    for axis in 0..3 {
        assert_bits(&format!("{label}[{axis}]"), got[axis], want[axis]);
    }
}

fn assert_provenance(document: &Value) {
    let provenance = &document["provenance"];
    assert_eq!(provenance["commit"], RTKLIB_REVISION);
    let flags = provenance["compiler_flags"]
        .as_str()
        .expect("compiler flags");
    assert!(flags.contains("-ffp-contract=off"), "{flags}");
    assert!(flags.contains("portable-math/math.h"), "{flags}");
    assert_eq!(provenance["portable_libm_version"], "0.2.16");
    assert_eq!(
        document["sp3"],
        SP3_PATH.trim_start_matches("tests/fixtures/")
    );
    assert_eq!(
        document["nav"],
        NAV_PATH.trim_start_matches("tests/fixtures/")
    );
    assert_eq!(document["sp3_sha256"], sha256_hex(&fixture_bytes(SP3_PATH)));
    assert_eq!(document["nav_sha256"], sha256_hex(&fixture_bytes(NAV_PATH)));
}

fn load_fixture() -> Value {
    let document: Value = serde_json::from_str(
        &std::fs::read_to_string(fixture_path(FIXTURE)).expect("read prediction oracle"),
    )
    .expect("parse prediction oracle");
    assert_provenance(&document);
    document
}

fn column_of(document: &Value, name: &str) -> usize {
    document["fields"]
        .as_array()
        .expect("fields")
        .iter()
        .position(|field| *field == name)
        .unwrap_or_else(|| panic!("no field {name}"))
}

#[test]
fn predict_matches_rtklib_geometry_at_its_transmission_epoch() {
    if let Ok(path) = std::env::var(CASES_ENV) {
        write_cases(&path);
        return;
    }
    let document = load_fixture();
    let column = |name: &str| column_of(&document, name);
    let sources = Sources::load();

    let rows = document["cases"].as_array().expect("cases");
    let grid = grid();
    // Every grid case [`predict`] computes is in the fixture, in grid order.
    let mut rows_iter = rows.iter().peekable();
    let mut counts = [[0usize; 2]; 2];
    for case in &grid {
        let source = sources.get(case.product);
        let prediction = predict(
            source,
            case.sat,
            case.receiver_ecef_m,
            case.t_rx_j2000_s,
            case.options(),
        );
        let Some(row) = rows_iter
            .peek()
            .map(|row| row.as_array().expect("case row"))
        else {
            assert!(
                prediction.is_err(),
                "{case:?} predicted but not in the fixture"
            );
            continue;
        };
        let row_matches = row[column("product")] == case.product.token()
            && row[column("sat")] == case.sat.to_string()
            && hex(&row[column("t_rx_j2000_s")]).to_bits() == case.t_rx_j2000_s.to_bits()
            && hex3(&row[column("receiver_ecef_m")]).map(f64::to_bits)
                == case.receiver_ecef_m.map(f64::to_bits)
            && row[column("light_time")] == case.light_time
            && row[column("sagnac")] == case.sagnac;
        if !row_matches {
            assert!(
                prediction.is_err(),
                "{case:?} predicted but not in the fixture"
            );
            continue;
        }
        rows_iter.next();
        let label = case.label();
        let prediction = prediction.unwrap_or_else(|err| panic!("{label}: {err}"));
        let field = |name: &str| &row[column(name)];

        // Regression locks: this crate's light-time iteration and rotation.
        let t_tx = hex(field("transmit_time_j2000_s"));
        assert_bits(
            &format!("{label} transmit epoch"),
            prediction.transmit_time_j2000_s,
            t_tx,
        );
        let geometry = predict_transmit_geometry(
            source,
            case.sat,
            case.receiver_ecef_m,
            case.t_rx_j2000_s,
            case.options(),
            0.0,
        )
        .unwrap_or_else(|err| panic!("{label}: {err}"));
        assert_bits(
            &format!("{label} flight time"),
            geometry.signal_flight_time_s,
            hex(field("flight_time_s")),
        );
        assert_eq!(field("rotated"), &Value::Bool(case.rotated()), "{label}");
        assert_bits3(
            &format!("{label} satellite position"),
            prediction.sat_pos_ecef_m,
            hex3(field("sat_pos_ecef_m")),
        );
        assert_bits3(
            &format!("{label} satellite velocity"),
            prediction.sat_velocity_m_s,
            hex3(field("sat_velocity_m_s")),
        );

        // RTKLIB: the satellite state at the transmission epoch.
        let rtklib_position = hex3(field("rtklib_position_ecef_m"));
        let rtklib_velocity = hex3(field("rtklib_velocity_m_s"));
        if !case.rotated() {
            assert_bits3(
                &format!("{label} RTKLIB position"),
                prediction.sat_pos_ecef_m,
                rtklib_position,
            );
            assert_bits3(
                &format!("{label} RTKLIB velocity"),
                prediction.sat_velocity_m_s,
                rtklib_velocity,
            );
        }
        let transmit = transmit_time_satellite_state(
            source,
            case.sat,
            case.receiver_ecef_m,
            case.t_rx_j2000_s,
            case.transmit_options(),
        )
        .unwrap_or_else(|err| panic!("{label}: {err}"));
        assert_bits3(
            &format!("{label} RTKLIB unrotated position"),
            transmit.transmit_position_ecef_m,
            rtklib_position,
        );
        let velocity = transmit_velocity_m_s(source, case.sat, &geometry, false)
            .unwrap_or_else(|err| panic!("{label}: {err}"));
        assert_bits3(
            &format!("{label} RTKLIB unrotated velocity"),
            velocity,
            rtklib_velocity,
        );
        let clock_s = prediction.sat_clock_s.expect("satellite clock");
        assert_bits(
            &format!("{label} RTKLIB clock"),
            clock_s,
            hex(field("rtklib_clock_s")),
        );
        if case.product == Product::Sp3 {
            let term = source
                .clock_relativity_s(case.sat, t_tx)
                .term()
                .unwrap_or_else(|| panic!("{label}: peph2pos relativistic term"));
            assert_bits(
                &format!("{label} RTKLIB peph2pos clock"),
                clock_s + term,
                hex(field("rtklib_peph2pos_clock_s")),
            );
        } else {
            assert_eq!(field("rtklib_peph2pos_clock_s"), &Value::Null, "{label}");
        }

        // RTKLIB: the geometry of the position `predict` ranges.
        assert_bits(
            &format!("{label} geodist norm"),
            prediction.geometric_range_m,
            hex(field("rtklib_norm_m")),
        );
        assert_bits3(
            &format!("{label} geodist unit vector"),
            prediction.los_unit,
            hex3(field("rtklib_los_unit")),
        );
        assert_bits(
            &format!("{label} satazel azimuth"),
            prediction.azimuth_deg,
            hex(field("rtklib_azimuth_deg")),
        );
        assert_bits(
            &format!("{label} satazel elevation"),
            prediction.elevation_deg,
            hex(field("rtklib_elevation_deg")),
        );
        assert_bits(
            &format!("{label} range rate"),
            prediction.range_rate_m_s,
            hex(field("rtklib_range_rate_m_s")),
        );
        // Regression lock: the Doppler scaling of the range rate compared above.
        assert_bits(
            &format!("{label} Doppler"),
            prediction.doppler_hz,
            hex(field("doppler_hz")),
        );
        counts[usize::from(case.product == Product::Nav)][usize::from(case.rotated())] += 1;
    }
    assert!(rows_iter.next().is_none(), "fixture cases outside the grid");
    // Every grid case: the SP3 product and the broadcast records cover these satellites
    // over the whole day.
    assert_eq!(counts, [[72, 144], [192, 384]], "compared cases");
}

#[test]
fn pseudorange_placement_matches_rtklib_satposs_and_geodist() {
    let document = load_fixture();
    let column = |name: &str| column_of(&document, name);
    let sources = Sources::load();
    let rows = document["cases"].as_array().expect("cases");
    let grid = grid();
    // `predict_matches_rtklib_geometry_at_its_transmission_epoch` finds every grid case
    // in the fixture, in grid order.
    assert_eq!(rows.len(), grid.len(), "fixture cases");
    for (case, row) in grid.iter().zip(rows) {
        let row = row.as_array().expect("case row");
        let field = |name: &str| &row[column(name)];
        let label = case.label();
        assert_eq!(field("product"), case.product.token(), "{label}");
        assert_eq!(field("sat"), case.sat.to_string().as_str(), "{label}");
        assert_eq!(
            hex(field("t_rx_j2000_s")).to_bits(),
            case.t_rx_j2000_s.to_bits(),
            "{label}"
        );
        assert_eq!(
            hex3(field("receiver_ecef_m")).map(f64::to_bits),
            case.receiver_ecef_m.map(f64::to_bits),
            "{label}"
        );
        assert_eq!(
            field("light_time"),
            &Value::Bool(case.light_time),
            "{label}"
        );
        assert_eq!(field("sagnac"), &Value::Bool(case.sagnac), "{label}");

        let source = sources.get(case.product);
        let t_tx = hex(field("transmit_time_j2000_s"));
        let position = hex3(field("rtklib_position_ecef_m"));
        let velocity = hex3(field("rtklib_velocity_m_s"));
        let clock = hex(field("rtklib_clock_s"));
        let los = hex3(field("rtklib_satposs_los_unit"));
        // `geodist` returns the norm plus `OMGE * (rs[0] * rr[1] - rs[1] * rr[0]) /
        // CLIGHT`; without Sagnac correction the placed range is the norm alone.
        for (sagnac, range_field) in [
            (true, "rtklib_satposs_geodist_m"),
            (false, "rtklib_satposs_norm_m"),
        ] {
            let label = format!("{label} placed sagnac {sagnac}");
            let range = hex(field(range_field));
            let placed = pseudorange_transmit_geometry(
                source,
                case.sat,
                case.receiver_ecef_m,
                case.t_rx_j2000_s,
                t_tx,
                sagnac,
            )
            .unwrap_or_else(|err| panic!("{label}: {err}"));
            assert_bits3(
                &format!("{label} satposs position"),
                placed.sat_pos_ecef_m,
                position,
            );
            assert_bits(
                &format!("{label} satposs clock"),
                placed.sat_clock_s.expect("satellite clock"),
                clock,
            );
            assert_bits(
                &format!("{label} geodist range"),
                placed.geometric_range_m,
                range,
            );
            assert_bits3(
                &format!("{label} geodist unit vector"),
                placed.los_unit,
                los,
            );
            assert_bits(
                &format!("{label} satazel azimuth"),
                placed.azimuth_deg,
                hex(field("rtklib_satposs_azimuth_deg")),
            );
            assert_bits(
                &format!("{label} satazel elevation"),
                placed.elevation_deg,
                hex(field("rtklib_satposs_elevation_deg")),
            );

            let state = pseudorange_transmit_satellite_state(
                source,
                case.sat,
                case.receiver_ecef_m,
                case.t_rx_j2000_s,
                t_tx,
                sagnac,
            )
            .unwrap_or_else(|err| panic!("{label}: {err}"));
            assert_bits3(
                &format!("{label} satposs state position"),
                state.position_ecef_m,
                position,
            );
            assert_bits3(
                &format!("{label} satposs velocity"),
                state.velocity_m_s,
                velocity,
            );
            assert_bits(
                &format!("{label} satposs state range"),
                state.geometric_range_m,
                range,
            );
            assert_bits3(
                &format!("{label} satposs state unit vector"),
                state.los_unit,
                los,
            );
        }
    }
}
