#![cfg(sidereon_repo_tests)]
//! Per-epoch satellite observations and pass events from Skyfield 1.54.
//!
//! The reference covers the 2018 ISS, a Molniya and a low-inclination
//! deep-space orbit from London and Kampala. The built-in timescale applies
//! zero polar motion. Skyfield's `EarthSatellite` and these APIs initialise
//! SGP4 with `twoline2rv` in improved mode.
//!
//! Per-epoch frames, stations, TEME states, look angles, ground tracks,
//! visibility lists, and default pass events are pinned bit for bit against
//! Skyfield 1.54 with the portable libm and Netlib FlexiBLAS.

use serde_json::Value;
use sidereon_core::astro::coverage::look_angles_batch;
use sidereon_core::astro::frames::transforms::{
    gcrs_to_itrs_matrix, geodetic_to_itrs, teme_to_gcrs_compute, TemeStateKm,
};
use sidereon_core::astro::math::mat3::{inline_mxmxm, Mat3};
use sidereon_core::astro::passes::{
    find_passes, find_passes_batch_parallel, find_passes_batch_serial, find_passes_for_satellite,
    find_passes_for_satellite_with_validity, find_passes_with_opsmode, find_passes_with_validity,
    ground_track, look_angle, look_angle_arc, look_angle_batch_parallel, look_angle_batch_serial,
    predict_passes, predict_passes_with_opsmode, predict_passes_with_validity, propagate_teme_arc,
    propagate_teme_batch_parallel, propagate_teme_batch_serial, visible_from_constellation,
    visible_from_satellites, ConstellationMember, GroundStation, LookAngle, PassFinderOptions,
    PassPredictionOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::{ElementSet, OpsMode, Satellite};
use sidereon_core::astro::time::ValidityMode;
use sidereon_core::astro::tle;

const FIXTURE: &str = include_str!("fixtures/skyfield_passes/skyfield_passes.json");

fn fixture() -> Value {
    let fx: Value = serde_json::from_str(FIXTURE).expect("fixture parses");
    assert_eq!(fx["skyfield"], "1.54");
    assert_eq!(fx["sgp4"], "2.22");
    fx
}

fn hexf(v: &Value) -> f64 {
    let s = v.as_str().expect("hex float");
    let (neg, rest) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let rest = rest.strip_prefix("0x").expect("0x prefix");
    let (mant, exp) = rest.split_once('p').expect("exponent");
    let (int_part, frac_part) = mant.split_once('.').unwrap_or((mant, ""));
    let digits = format!("{int_part}{frac_part}");
    let mantissa = u64::from_str_radix(&digits, 16).expect("hex digits") as f64;
    let exp: i32 = exp.parse().expect("exponent digits");
    let value = mantissa
        * simba::scalar::ComplexField::powi(
            sidereon_core::astro::math::portable::Portable(2.0),
            exp - 4 * frac_part.len() as i32,
        )
        .0;
    if neg {
        -value
    } else {
        value
    }
}

fn hex3(v: &Value) -> [f64; 3] {
    let a = v.as_array().expect("three values");
    [hexf(&a[0]), hexf(&a[1]), hexf(&a[2])]
}

struct Case {
    satellite: Satellite,
    elements: ElementSet,
}

fn case(fx: &Value, name: &str) -> Case {
    let sat = &fx["satellites"][name];
    let (l1, l2) = (
        sat["line1"].as_str().unwrap(),
        sat["line2"].as_str().unwrap(),
    );
    Case {
        satellite: Satellite::from_tle(l1, l2).expect("TLE initialises"),
        elements: tle::parse(l1, l2)
            .expect("TLE parses")
            .elements
            .to_element_set()
            .expect("element set"),
    }
}

fn station(fx: &Value, name: &str) -> GroundStation {
    let s = &fx["stations"][name];
    GroundStation {
        latitude_deg: s["latitude_deg"].as_f64().unwrap(),
        longitude_deg: s["longitude_deg"].as_f64().unwrap(),
        altitude_m: s["altitude_m"].as_f64().unwrap(),
    }
}

fn station_itrs_km(ground: GroundStation) -> [f64; 3] {
    let (x, y, z) = geodetic_to_itrs(
        ground.latitude_deg,
        ground.longitude_deg,
        ground.altitude_m / 1000.0,
    )
    .unwrap();
    [x, y, z]
}

fn group_rows<'a>(fx: &'a Value, sat: &str, station: &str) -> Vec<&'a Value> {
    fx["epochs"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|row| row["satellite"] == sat && row["station"] == station)
        .collect()
}

fn groups(fx: &Value) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = Vec::new();
    for row in fx["epochs"].as_array().unwrap() {
        let key = (
            row["satellite"].as_str().unwrap().to_string(),
            row["station"].as_str().unwrap().to_string(),
        );
        if !out.contains(&key) {
            out.push(key);
        }
    }
    out
}

fn instants(rows: &[&Value]) -> Vec<UtcInstant> {
    rows.iter()
        .map(|row| UtcInstant::from_unix_microseconds(row["unix_us"].as_i64().unwrap()))
        .collect()
}

fn assert_bits<const N: usize>(label: &str, got: [f64; N], want: [f64; N]) {
    assert_eq!(got.map(f64::to_bits), want.map(f64::to_bits), "{label}");
}

#[test]
fn frames_and_station_match_skyfield_bits() {
    let fx = fixture();
    for row in fx["epochs"].as_array().unwrap() {
        let ts = UtcInstant::from_unix_microseconds(row["unix_us"].as_i64().unwrap())
            .try_time_scales()
            .unwrap();

        let itrs = gcrs_to_itrs_matrix(&ts).unwrap();
        for (i, values) in itrs.into_iter().enumerate() {
            assert_bits("GCRS to ITRS", values, hex3(&row["gcrs_to_itrs"][i]));
        }

        let (position, velocity) = teme_to_gcrs_compute(
            &TemeStateKm {
                position_km: hex3(&row["teme_position_km"]),
                velocity_km_s: hex3(&row["teme_velocity_km_s"]),
            },
            &ts,
            false,
        )
        .unwrap();
        let (x, y, z) = position;
        assert_bits("GCRS position", [x, y, z], hex3(&row["gcrs_position_km"]));
        let (x, y, z) = velocity;
        assert_bits("GCRS velocity", [x, y, z], hex3(&row["gcrs_velocity_km_s"]));

        let ground = station(&fx, row["station"].as_str().unwrap());
        assert_bits(
            "station",
            station_itrs_km(ground),
            hex3(&row["station_itrs_km"]),
        );
    }
}

#[test]
fn teme_rotation_preserves_skyfield_signed_zeros() {
    let fx = fixture();
    let row = &fx["teme_signed_zero"];
    let ts = UtcInstant::from_unix_microseconds(row["unix_us"].as_i64().unwrap())
        .try_time_scales()
        .unwrap();
    let (position, velocity) = teme_to_gcrs_compute(
        &TemeStateKm {
            position_km: hex3(&row["teme_position_km"]),
            velocity_km_s: hex3(&row["teme_velocity_km_s"]),
        },
        &ts,
        false,
    )
    .unwrap();
    let (x, y, z) = position;
    assert_bits("GCRS position", [x, y, z], hex3(&row["gcrs_position_km"]));
    let (x, y, z) = velocity;
    assert_bits("GCRS velocity", [x, y, z], hex3(&row["gcrs_velocity_km_s"]));
}

#[test]
fn triple_product_matches_skyfield_under_cancellation() {
    let fx = fixture();
    let row = &fx["triple_contraction"];
    let matrix = |value: &Value| -> Mat3 { core::array::from_fn(|i| hex3(&value[i])) };
    let [a, b, c] = core::array::from_fn(|i| matrix(&row["inputs"][i]));
    for (got, expected) in inline_mxmxm(&a, &b, &c)
        .into_iter()
        .zip(matrix(&row["result"]))
    {
        assert_bits("triple contraction", got, expected);
    }
}

#[test]
fn teme_states_match_vallado_bits() {
    let fx = fixture();
    let all: Vec<Satellite> = ["25544", "08195", "23599"]
        .iter()
        .map(|name| case(&fx, name).satellite)
        .collect();
    let mut states = 0;
    for (sat_name, station_name) in groups(&fx) {
        let rows = group_rows(&fx, &sat_name, &station_name);
        let grid = instants(&rows);
        let sat = case(&fx, &sat_name).satellite;
        let arc = propagate_teme_arc(&sat, &grid).unwrap();

        let index = ["25544", "08195", "23599"]
            .iter()
            .position(|n| *n == sat_name)
            .unwrap();
        for batch in [
            propagate_teme_batch_serial(&all, &grid),
            propagate_teme_batch_parallel(&all, &grid),
        ] {
            assert_eq!(batch[index].as_ref().unwrap(), &arc);
        }

        for (row, prediction) in rows.iter().zip(&arc) {
            assert_bits(
                "TEME position",
                prediction.position,
                hex3(&row["teme_position_km"]),
            );
            assert_bits(
                "TEME velocity",
                prediction.velocity,
                hex3(&row["teme_velocity_km_s"]),
            );
            states += 1;
        }
    }
    assert_eq!(states, 190);
}

#[test]
fn teme_states_match_portable_sgp4_bits() {
    let inputs = fixture();
    let events = event_fixture();
    for (name, row) in events["teme_states"].as_object().unwrap() {
        let grid = [UtcInstant::from_unix_microseconds(row[0].as_i64().unwrap())];
        let states = propagate_teme_arc(&case(&inputs, name).satellite, &grid).unwrap();
        for axis in 0..3 {
            assert_eq!(
                states[0].position[axis].to_bits(),
                bits(&row[1][axis]),
                "{name}"
            );
            assert_eq!(
                states[0].velocity[axis].to_bits(),
                bits(&row[2][axis]),
                "{name}"
            );
        }
    }
}

fn check_look(what: &str, got: LookAngle, row: &Value) {
    assert_bits(
        what,
        [got.azimuth_deg, got.elevation_deg, got.range_km],
        ["azimuth_deg", "elevation_deg", "range_km"].map(|key| hexf(&row[key])),
    );
}

#[test]
fn look_angles_match_skyfield_bits() {
    let fx = fixture();
    let mut checked = 0;
    for (sat_name, station_name) in groups(&fx) {
        let rows = group_rows(&fx, &sat_name, &station_name);
        let grid = instants(&rows);
        let c = case(&fx, &sat_name);
        let ground = station(&fx, &station_name);

        let arc = look_angle_arc(&c.satellite, ground, &grid).unwrap();
        let sats = std::slice::from_ref(&c.satellite);
        for batch in [
            look_angle_batch_serial(sats, ground, &grid),
            look_angle_batch_parallel(sats, ground, &grid),
        ] {
            assert_eq!(batch[0].as_ref().unwrap(), &arc);
        }

        for ((row, instant), from_arc) in rows.iter().zip(&grid).zip(&arc) {
            let single = look_angle(&c.elements, ground, *instant).unwrap();
            assert_eq!(&single, from_arc);
            let cell = look_angles_batch(sats, &[ground], *instant);
            assert_eq!(cell[0][0].as_ref().unwrap(), &single);

            let what = format!("{sat_name} from {station_name} at {}", row["unix_us"]);
            check_look(&what, single, row);
            checked += 1;
        }
    }
    assert_eq!(checked, 190);
}

#[test]
fn ground_tracks_match_skyfield_bits() {
    let fx = fixture();
    let mut checked = 0;
    for (sat_name, station_name) in groups(&fx) {
        let rows = group_rows(&fx, &sat_name, &station_name);
        let grid = instants(&rows);
        let c = case(&fx, &sat_name);
        let track = ground_track(&c.satellite, &grid).unwrap();
        for (row, point) in rows.iter().zip(&track) {
            assert_bits(
                &format!("{sat_name} at {}", row["unix_us"]),
                [point.lat_rad, point.lon_rad, point.height_m],
                ["latitude_rad", "longitude_rad", "height_m"].map(|key| hexf(&row[key])),
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 190);
}

#[test]
fn visibility_lists_match_skyfield_bits() {
    let fx = fixture();
    let names = ["25544", "08195", "23599"];
    let cases: Vec<Case> = names.iter().map(|n| case(&fx, n)).collect();
    let members: Vec<ConstellationMember> = names
        .iter()
        .zip(&cases)
        .map(|(n, c)| ConstellationMember {
            catalog_number: n.to_string(),
            elements: c.elements.clone(),
        })
        .collect();
    let satellites: Vec<Satellite> = cases.iter().map(|c| c.satellite.clone()).collect();
    let ids: Vec<String> = names.iter().map(|n| n.to_string()).collect();

    for list in fx["visible"].as_array().unwrap() {
        let instant = UtcInstant::from_unix_microseconds(list["unix_us"].as_i64().unwrap());
        let station_name = list["station"].as_str().unwrap();
        let ground = station(&fx, station_name);
        let rows: Vec<&Value> = list["satellites"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|row| row.get("error").is_none())
            .collect();

        for min_elevation in [-90.0, 0.0] {
            let mut expected: Vec<&&Value> = rows
                .iter()
                .filter(|row| hexf(&row["elevation_deg"]) >= min_elevation)
                .collect();
            expected.sort_by(|a, b| {
                hexf(&b["elevation_deg"])
                    .partial_cmp(&hexf(&a["elevation_deg"]))
                    .unwrap()
            });

            let from_members =
                visible_from_constellation(&members, ground, instant, min_elevation).unwrap();
            let from_satellites =
                visible_from_satellites(&satellites, &ids, ground, instant, min_elevation).unwrap();
            assert_eq!(from_members, from_satellites);
            assert_eq!(
                from_members
                    .iter()
                    .map(|v| v.catalog_number.as_str())
                    .collect::<Vec<_>>(),
                expected
                    .iter()
                    .map(|row| row["satellite"].as_str().unwrap())
                    .collect::<Vec<_>>(),
                "{station_name} at {}",
                list["unix_us"]
            );
            for (got, row) in from_members.iter().zip(&expected) {
                let what = format!(
                    "{} from {station_name} at {}",
                    got.catalog_number, list["unix_us"]
                );
                check_look(
                    &what,
                    LookAngle {
                        azimuth_deg: got.azimuth_deg,
                        elevation_deg: got.elevation_deg,
                        range_km: got.range_km,
                    },
                    row,
                );
                assert_bits(&what, got.position_km, hex3(&row["teme_position_km"]));
            }
        }
    }
}

struct PassWindow {
    sat_name: String,
    station_name: String,
    ground: GroundStation,
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
}

fn pass_windows(fx: &Value) -> Vec<PassWindow> {
    fx["passes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| {
            let station_name = case["station"].as_str().unwrap().to_string();
            PassWindow {
                sat_name: case["satellite"].as_str().unwrap().to_string(),
                ground: station(fx, &station_name),
                station_name,
                start: UtcInstant::from_unix_microseconds(case["start_unix_us"].as_i64().unwrap()),
                end: UtcInstant::from_unix_microseconds(case["end_unix_us"].as_i64().unwrap()),
                mask: case["mask_deg"].as_f64().unwrap(),
            }
        })
        .collect()
}

type PassBits = (i64, i64, i64, u64);

fn event_fixture() -> Value {
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/skyfield_events.json")).unwrap();
    assert_eq!(fixture["skyfield"], "1.54");
    assert_eq!(fixture["flexiblas_backend"], "NETLIB");
    assert!(
        fixture["portable_math_shim"]["intercepted_functions"]["atan2"]
            .as_u64()
            .unwrap()
            > 0
    );
    fixture
}

fn bits(word: &Value) -> u64 {
    u64::from_str_radix(word.as_str().unwrap(), 16).unwrap()
}

/// Passes from the reference's rise (0), culmination (1) and set (2) events.
/// A satellite above the mask at the window start, or at the mask and
/// rising, opens a pass there. One that falls to the mask at the window end
/// closes its pass there.
fn reference_passes(
    window: &Value,
    start: UtcInstant,
    end: UtcInstant,
    mask: f64,
) -> Vec<PassBits> {
    let opening = (
        start.unix_microseconds(),
        bits(&window["opening_elevation"][0]),
    );
    let after_opening = f64::from_bits(bits(&window["opening_elevation"][1]));
    let up_at_opening = match f64::from_bits(opening.1) {
        height if height == mask => after_opening > mask,
        height => height > mask,
    };
    let [before_closing, closing] =
        [0, 1].map(|i| f64::from_bits(bits(&window["closing_elevation"][i])));
    let down_at_closing = closing == mask && before_closing > mask;
    let events = window["events"].as_array().unwrap();
    let mut groups: Vec<&[Value]> = events.split_inclusive(|event| event[1] == 2).collect();
    if groups
        .last()
        .is_none_or(|rows| rows.last().is_some_and(|event| event[1] == 2))
    {
        groups.push(&[]);
    }
    groups
        .into_iter()
        .enumerate()
        .filter_map(|(i, rows)| {
            let set = match rows.last() {
                Some(event) if event[1] == 2 => event[0].as_i64()?,
                _ if down_at_closing => end.unix_microseconds(),
                _ => return None,
            };
            let rise = rows.iter().find(|event| event[1] == 0);
            let clamped = i == 0 && rise.is_none() && up_at_opening;
            let rise = if clamped {
                opening.0
            } else {
                rise?[0].as_i64()?
            };
            let (peak, height) = rows
                .iter()
                .filter(|event| event[1] == 1)
                .map(|event| (event[0].as_i64().unwrap(), bits(&event[2])))
                .filter(|&(time, _)| time >= rise)
                .chain(clamped.then_some(opening))
                .max_by(|a, b| {
                    f64::from_bits(a.1)
                        .total_cmp(&f64::from_bits(b.1))
                        .then_with(|| b.0.cmp(&a.0))
                })?;
            Some((rise, set, peak, height))
        })
        .collect()
}

fn found_pass_bits(found: &[sidereon_core::astro::passes::SatellitePass]) -> Vec<PassBits> {
    found
        .iter()
        .map(|p| {
            (
                p.aos.unix_microseconds(),
                p.los.unix_microseconds(),
                p.culmination.unix_microseconds(),
                p.max_elevation_deg.to_bits(),
            )
        })
        .collect()
}

fn special_passes(row: &Value) -> (Vec<PassBits>, Vec<PassBits>) {
    let w = &row["window"];
    let start = UtcInstant::from_unix_microseconds(w["start_unix_us"].as_i64().unwrap());
    let end = UtcInstant::from_unix_microseconds(w["end_unix_us"].as_i64().unwrap());
    let mask = w["mask_deg"].as_f64().unwrap();
    let satellite = Satellite::from_tle(
        row["tle"][0].as_str().unwrap(),
        row["tle"][1].as_str().unwrap(),
    )
    .unwrap();
    let mut options = PassFinderOptions::default();
    options.elevation_mask_deg = mask;
    let station = &row["station"];
    let found = find_passes_for_satellite(
        &satellite,
        GroundStation {
            latitude_deg: station["latitude_deg"].as_f64().unwrap(),
            longitude_deg: station["longitude_deg"].as_f64().unwrap(),
            altitude_m: station["altitude_m"].as_f64().unwrap(),
        },
        start,
        end,
        options,
    )
    .unwrap();
    (
        found_pass_bits(&found),
        reference_passes(row, start, end, mask),
    )
}

#[test]
fn pre_j2000_passes_match_skyfield() {
    let events = event_fixture();
    let (actual, expected) = special_passes(&events["special_pass_windows"]["pre_j2000"]);
    assert!(!expected.is_empty());
    assert_eq!(actual, expected);
}

#[test]
fn grazing_rise_at_culmination_keeps_the_pass() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["grazing"];
    let (actual, expected) = special_passes(row);
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].0, expected[0].2);
    assert_eq!(actual, expected);
}

#[test]
fn falling_at_opening_mask_does_not_create_a_pass() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["falling_at_open"];
    let mask = row["window"]["mask_deg"].as_f64().unwrap();
    assert_eq!(bits(&row["opening_elevation"][0]), mask.to_bits());
    assert!(f64::from_bits(bits(&row["opening_elevation"][1])) < mask);
    assert_eq!(row["events"].as_array().unwrap().len(), 1);
    assert_eq!(row["events"][0][1], 2);
    let (actual, expected) = special_passes(row);
    assert!(expected.is_empty());
    assert_eq!(actual, expected);
}

#[test]
fn rising_at_opening_mask_starts_a_pass() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["rising_at_open"];
    let mask = row["window"]["mask_deg"].as_f64().unwrap();
    assert_eq!(bits(&row["opening_elevation"][0]), mask.to_bits());
    assert!(f64::from_bits(bits(&row["opening_elevation"][1])) > mask);
    let raw: Vec<_> = row["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| event[1].as_u64().unwrap())
        .collect();
    assert_eq!(raw, [1, 2]);
    let (actual, expected) = special_passes(row);
    let start = row["window"]["start_unix_us"].as_i64().unwrap();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].0, start);
    assert_eq!(actual, expected);
}

#[test]
fn falling_to_closing_mask_ends_a_pass() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["setting_at_close"];
    let mask = row["window"]["mask_deg"].as_f64().unwrap();
    assert_eq!(bits(&row["closing_elevation"][1]), mask.to_bits());
    assert!(f64::from_bits(bits(&row["closing_elevation"][0])) > mask);
    let raw: Vec<_> = row["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| event[1].as_u64().unwrap())
        .collect();
    assert_eq!(raw, [0, 1]);
    let (actual, expected) = special_passes(row);
    let end = row["window"]["end_unix_us"].as_i64().unwrap();
    assert_eq!(expected.len(), 1);
    assert_eq!(expected[0].1, end);
    assert_eq!(actual, expected);
}

#[test]
fn rising_to_closing_mask_does_not_end_a_pass() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["rising_at_close"];
    let mask = row["window"]["mask_deg"].as_f64().unwrap();
    assert_eq!(bits(&row["closing_elevation"][1]), mask.to_bits());
    assert!(f64::from_bits(bits(&row["closing_elevation"][0])) < mask);
    let raw: Vec<_> = row["events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|event| event[1].as_u64().unwrap())
        .collect();
    assert_eq!(raw, [0]);
    let (actual, expected) = special_passes(row);
    assert!(expected.is_empty());
    assert_eq!(actual, expected);
}

#[test]
fn north_pole_passes_match_skyfield() {
    let events = event_fixture();
    let row = &events["special_pass_windows"]["north_pole"];
    assert_eq!(row["station"]["latitude_deg"].as_f64(), Some(90.0));
    let (actual, expected) = special_passes(row);
    assert!(!expected.is_empty());
    assert_eq!(actual, expected);
}

/// Windows that end on the UT1 table's last day (2027-07-03 00:00 UTC) or
/// two minutes before it, and that start on its first day (1973-01-02 00:00
/// UTC) or two minutes after it, against the reference's timescale built
/// from the same table, including passes above the mask and sloping
/// monotonically at the table boundary. Only the exterior samples one step
/// beyond the window fall outside the table, so a strict search keeps every
/// other sample on the reference grid and reproduces the reference's passes.
#[test]
fn passes_at_the_ut1_table_edges_match_skyfield() {
    let events = event_fixture();
    for (key, departure, count) in [
        ("table_end", "AfterCoverage", 18),
        ("table_end_early", "AfterCoverage", 18),
        ("table_start", "BeforeCoverage", 19),
        ("table_start_late", "BeforeCoverage", 19),
        ("table_start_descending", "BeforeCoverage", 19),
        ("table_start_descending_short", "BeforeCoverage", 1),
        ("table_end_ascending", "AfterCoverage", 15),
    ] {
        let row = &events["special_pass_windows"][key];
        if key.starts_with("table_start_descending") {
            let [open, next] = [0, 1].map(|i| f64::from_bits(bits(&row["opening_elevation"][i])));
            assert!(open > 0.0 && open > next, "{key}");
        }
        if key == "table_end_ascending" {
            let [prev, close] = [0, 1].map(|i| f64::from_bits(bits(&row["closing_elevation"][i])));
            assert!(close > 0.0 && close > prev, "{key}");
        }
        let w = &row["window"];
        let start = UtcInstant::from_unix_microseconds(w["start_unix_us"].as_i64().unwrap());
        let end = UtcInstant::from_unix_microseconds(w["end_unix_us"].as_i64().unwrap());
        let (line1, line2) = (
            row["tle"][0].as_str().unwrap(),
            row["tle"][1].as_str().unwrap(),
        );
        let satellite = Satellite::from_tle(line1, line2).unwrap();
        let elements = tle::parse(line1, line2)
            .unwrap()
            .elements
            .to_element_set()
            .unwrap();
        let station = &row["station"];
        let ground = GroundStation {
            latitude_deg: station["latitude_deg"].as_f64().unwrap(),
            longitude_deg: station["longitude_deg"].as_f64().unwrap(),
            altitude_m: station["altitude_m"].as_f64().unwrap(),
        };
        let expected = reference_passes(row, start, end, 0.0);
        assert_eq!(expected.len(), count, "{key}");
        let options = PassFinderOptions::default();
        for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
            let found = find_passes_for_satellite_with_validity(
                &satellite, ground, start, end, options, mode,
            )
            .unwrap();
            let predicted = predict_passes_with_validity(
                &elements,
                ground,
                start,
                end,
                PassPredictionOptions::default(),
                OpsMode::Improved,
                mode,
            )
            .unwrap();
            let reported = found.degraded.map(|reason| format!("{reason:?}"));
            let expected_report = (mode == ValidityMode::Permissive).then(|| departure.to_owned());
            assert_eq!(reported, expected_report, "{key} {mode:?}");
            assert_eq!(predicted.degraded, found.degraded, "{key} {mode:?}");
            assert_eq!(found_pass_bits(&found.value), expected, "{key} {mode:?}");
            let predicted: Vec<_> = predicted
                .value
                .iter()
                .map(|p| {
                    (
                        p.rise.unix_microseconds(),
                        p.set.unix_microseconds(),
                        p.max_elevation_time.unix_microseconds(),
                        p.max_elevation_deg.to_bits(),
                    )
                })
                .collect();
            assert_eq!(predicted, expected, "{key} {mode:?}");
        }
    }
}

#[test]
fn find_passes_match_skyfield() {
    let inputs = fixture();
    let events = event_fixture();
    let windows = pass_windows(&inputs);
    for (key, step) in [
        ("passes", PassFinderOptions::default().coarse_step_seconds),
        ("passes_30_seconds", 30.0),
        ("passes_10_seconds", 10.0),
    ] {
        let reference = events[key].as_array().unwrap();
        assert_eq!(windows.len(), reference.len());
        for (w, row) in windows.iter().zip(reference) {
            let expected = reference_passes(row, w.start, w.end, w.mask);
            let c = case(&inputs, &w.sat_name);
            let mut options = PassFinderOptions::default();
            options.elevation_mask_deg = w.mask;
            options.coarse_step_seconds = step;
            let one = std::slice::from_ref(&c.elements);
            let t = ValidityMode::Strict;
            let op = OpsMode::Improved;
            for found in [
                find_passes(&c.elements, w.ground, w.start, w.end, options).unwrap(),
                find_passes_with_opsmode(&c.elements, w.ground, w.start, w.end, options, op)
                    .unwrap(),
                find_passes_with_validity(&c.elements, w.ground, w.start, w.end, options, op, t)
                    .unwrap()
                    .value,
                find_passes_for_satellite(&c.satellite, w.ground, w.start, w.end, options).unwrap(),
                find_passes_for_satellite_with_validity(
                    &c.satellite,
                    w.ground,
                    w.start,
                    w.end,
                    options,
                    t,
                )
                .unwrap()
                .value,
                find_passes_batch_serial(one, w.ground, w.start, w.end, options)
                    .remove(0)
                    .unwrap(),
                find_passes_batch_parallel(one, w.ground, w.start, w.end, options)
                    .remove(0)
                    .unwrap(),
            ] {
                let actual = found_pass_bits(&found);
                assert_eq!(
                    actual, expected,
                    "{} from {} mask {}, step {step}",
                    w.sat_name, w.station_name, w.mask
                );
            }
        }
    }
}

#[test]
fn predict_passes_match_skyfield() {
    let inputs = fixture();
    let events = event_fixture();
    for (w, row) in pass_windows(&inputs)
        .into_iter()
        .zip(events["passes"].as_array().unwrap())
        .filter(|(w, _)| w.mask == 0.0)
    {
        let c = case(&inputs, &w.sat_name);
        let reference = reference_passes(row, w.start, w.end, w.mask);
        for min_elevation_deg in [0.0, 10.0] {
            let mut options = PassPredictionOptions::default();
            options.min_elevation_deg = min_elevation_deg;
            let expected: Vec<_> = reference
                .iter()
                .copied()
                .filter(|row| f64::from_bits(row.3) >= min_elevation_deg)
                .collect();
            let op = OpsMode::Improved;
            for predicted in [
                predict_passes(&c.elements, w.ground, w.start, w.end, options).unwrap(),
                predict_passes_with_opsmode(&c.elements, w.ground, w.start, w.end, options, op)
                    .unwrap(),
                predict_passes_with_validity(
                    &c.elements,
                    w.ground,
                    w.start,
                    w.end,
                    options,
                    op,
                    ValidityMode::Strict,
                )
                .unwrap()
                .value,
            ] {
                let actual: Vec<_> = predicted
                    .iter()
                    .map(|p| {
                        (
                            p.rise.unix_microseconds(),
                            p.set.unix_microseconds(),
                            p.max_elevation_time.unix_microseconds(),
                            p.max_elevation_deg.to_bits(),
                        )
                    })
                    .collect();
                assert_eq!(
                    actual, expected,
                    "{} from {} minimum {min_elevation_deg}",
                    w.sat_name, w.station_name
                );
            }
        }
    }
}

/// On 23599 the AFSPC and improved modes put the satellite up to a kilometre
/// apart, so a pass search in AFSPC mode does not reproduce Skyfield's.
#[test]
fn the_afspc_mode_moves_the_low_inclination_deep_space_passes() {
    let fx = fixture();
    let w = pass_windows(&fx)
        .into_iter()
        .find(|w| w.sat_name == "23599" && w.station_name == "kampala" && w.mask == 0.0)
        .unwrap();
    let c = case(&fx, "23599");
    let options = PassFinderOptions::default();
    let improved = find_passes(&c.elements, w.ground, w.start, w.end, options).unwrap();
    let afspc = find_passes_with_opsmode(
        &c.elements,
        w.ground,
        w.start,
        w.end,
        options,
        OpsMode::Afspc,
    )
    .unwrap();
    assert_eq!(improved.len(), afspc.len());
    assert_ne!(improved, afspc);
}
