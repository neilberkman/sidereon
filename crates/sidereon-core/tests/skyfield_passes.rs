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
    find_exact_passes, find_exact_passes_batch_parallel,
    find_exact_passes_batch_parallel_with_opsmode, find_exact_passes_batch_parallel_with_validity,
    find_exact_passes_batch_serial, find_exact_passes_batch_serial_with_opsmode,
    find_exact_passes_batch_serial_with_validity, find_exact_passes_for_satellite,
    find_exact_passes_for_satellite_with_validity, find_exact_passes_with_opsmode,
    find_exact_passes_with_validity, find_passes, find_passes_batch_parallel,
    find_passes_batch_serial, find_passes_for_satellite, find_passes_for_satellite_with_validity,
    find_passes_with_opsmode, find_passes_with_validity, ground_track, look_angle, look_angle_arc,
    look_angle_arc_at_instants, look_angle_arc_at_instants_with_validity, look_angle_at_instant,
    look_angle_at_instant_with_validity, look_angle_batch_at_instants_parallel,
    look_angle_batch_at_instants_parallel_with_validity, look_angle_batch_at_instants_serial,
    look_angle_batch_at_instants_serial_with_validity, look_angle_batch_parallel,
    look_angle_batch_serial, pass_instant_to_utc_epoch, predict_passes,
    predict_passes_with_opsmode, predict_passes_with_validity, propagate_teme_arc,
    propagate_teme_batch_parallel, propagate_teme_batch_serial, visible_from_constellation,
    visible_from_satellites, ConstellationMember, ExactSatellitePass, GroundStation, LookAngle,
    LookAngleError, PassFinderOptions, PassPredictionOptions, UtcInstant,
};
use sidereon_core::astro::sgp4::{ElementSet, OpsMode, Satellite};
use sidereon_core::astro::time::{Instant, InstantRepr, JulianDateSplit, TimeScale, ValidityMode};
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

fn tt_split_bits(instant: Instant) -> (u64, u64) {
    match (instant.scale, instant.repr) {
        (TimeScale::Tt, InstantRepr::JulianDate(split)) => {
            (split.jd_whole.to_bits(), split.fraction.to_bits())
        }
        (TimeScale::Utc, InstantRepr::Nanos(nanos)) => {
            assert_eq!(
                nanos % 1_000,
                0,
                "clipped UTC edge must be whole microseconds"
            );
            const UNIX_J2000_US: i128 = 946_728_000_000_000;
            let utc = UtcInstant::from_unix_microseconds((nanos / 1_000 + UNIX_J2000_US) as i64);
            let ts = utc.try_time_scales().expect("valid UTC edge");
            (ts.jd_whole.to_bits(), ts.tt_fraction.to_bits())
        }
        other => panic!("unexpected pass event instant {other:?}"),
    }
}

type ExactPassBits = ((u64, u64), (u64, u64), (u64, u64), u64);

fn exact_pass_bits(passes: &[ExactSatellitePass]) -> Vec<ExactPassBits> {
    passes
        .iter()
        .map(|p| {
            (
                tt_split_bits(p.aos),
                tt_split_bits(p.culmination),
                tt_split_bits(p.los),
                p.max_elevation_deg.to_bits(),
            )
        })
        .collect()
}

#[test]
fn exact_passes_and_look_angles_match_skyfield_bits() {
    let fx: Value =
        serde_json::from_str(include_str!("fixtures/skyfield_exact_passes.json")).unwrap();
    assert_eq!(fx["skyfield"], "1.54");
    assert_eq!(fx["sgp4"], "2.22");
    assert_eq!(fx["flexiblas_backend"], "NETLIB");
    assert!(
        fx["portable_math_shim"]["intercepted_functions"]["atan2"]
            .as_u64()
            .unwrap()
            > 0
    );

    let mut total_passes = 0usize;
    let mut total_events = 0usize;
    let mut saw_high_elevation = false;
    let mut saw_polar_station = false;

    for case in fx["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let sat_name = case["satellite"].as_str().unwrap();
        let st_name = case["station"].as_str().unwrap();
        let tle = fx["satellites"][sat_name].as_array().unwrap();
        let (l1, l2) = (tle[0].as_str().unwrap(), tle[1].as_str().unwrap());
        let satellite = Satellite::from_tle(l1, l2).unwrap();
        let elements = tle::parse(l1, l2)
            .unwrap()
            .elements
            .to_element_set()
            .unwrap();
        let st = &fx["stations"][st_name];
        let ground = GroundStation {
            latitude_deg: st["latitude_deg"].as_f64().unwrap(),
            longitude_deg: st["longitude_deg"].as_f64().unwrap(),
            altitude_m: st["altitude_m"].as_f64().unwrap(),
        };
        if ground.latitude_deg.abs() == 90.0 {
            saw_polar_station = true;
        }

        let start = UtcInstant::from_unix_microseconds(case["start_unix_us"].as_i64().unwrap());
        let end = UtcInstant::from_unix_microseconds(case["end_unix_us"].as_i64().unwrap());
        let mask = f64::from_bits(bits(&case["mask_deg_bits"]));
        let mut options = PassFinderOptions::default();
        options.elevation_mask_deg = mask;

        let one = std::slice::from_ref(&elements);
        let op = OpsMode::Improved;
        let strict = ValidityMode::Strict;
        let variants = [
            find_exact_passes(&elements, ground, start, end, options).unwrap(),
            find_exact_passes_with_opsmode(&elements, ground, start, end, options, op).unwrap(),
            find_exact_passes_with_validity(&elements, ground, start, end, options, op, strict)
                .unwrap()
                .value,
            find_exact_passes_for_satellite(&satellite, ground, start, end, options).unwrap(),
            find_exact_passes_for_satellite_with_validity(
                &satellite, ground, start, end, options, strict,
            )
            .unwrap()
            .value,
            find_exact_passes_batch_serial(one, ground, start, end, options)
                .remove(0)
                .unwrap(),
            find_exact_passes_batch_serial_with_opsmode(one, ground, start, end, options, op)
                .remove(0)
                .unwrap(),
            find_exact_passes_batch_serial_with_validity(
                one, ground, start, end, options, op, strict,
            )
            .remove(0)
            .unwrap()
            .value,
            find_exact_passes_batch_parallel(one, ground, start, end, options)
                .remove(0)
                .unwrap(),
            find_exact_passes_batch_parallel_with_opsmode(one, ground, start, end, options, op)
                .remove(0)
                .unwrap(),
            find_exact_passes_batch_parallel_with_validity(
                one, ground, start, end, options, op, strict,
            )
            .remove(0)
            .unwrap()
            .value,
        ];

        let expected_rows = case["passes"].as_array().unwrap();
        let expected_bits: Vec<_> = expected_rows
            .iter()
            .map(|p| {
                (
                    (
                        bits(&p["aos"]["whole_bits"]),
                        bits(&p["aos"]["tt_fraction_bits"]),
                    ),
                    (
                        bits(&p["culmination"]["whole_bits"]),
                        bits(&p["culmination"]["tt_fraction_bits"]),
                    ),
                    (
                        bits(&p["los"]["whole_bits"]),
                        bits(&p["los"]["tt_fraction_bits"]),
                    ),
                    bits(&p["max_elevation_deg_bits"]),
                )
            })
            .collect();

        for (variant_idx, found) in variants.iter().enumerate() {
            assert_eq!(
                exact_pass_bits(found),
                expected_bits,
                "{name} variant {variant_idx}"
            );
        }

        let exact = &variants[0];
        let legacy = find_passes_for_satellite(&satellite, ground, start, end, options).unwrap();
        assert_eq!(exact.len(), legacy.len(), "{name}: legacy count");

        let sats = std::slice::from_ref(&satellite);
        for ((pass, legacy_pass), row) in exact.iter().zip(&legacy).zip(expected_rows) {
            total_passes += 1;
            if pass.max_elevation_deg > 88.0 {
                saw_high_elevation = true;
            }
            let converted = pass.to_utc_pass().expect("pass converts to UtcInstant");
            assert_eq!(converted, *legacy_pass, "{name}: to_utc_pass vs legacy");

            let grid = [pass.aos, pass.culmination, pass.los];
            let arc = look_angle_arc_at_instants(&satellite, ground, &grid).unwrap();
            let arc_v = look_angle_arc_at_instants_with_validity(&satellite, ground, &grid, strict)
                .unwrap()
                .value;
            let serial = look_angle_batch_at_instants_serial(sats, ground, &grid)
                .remove(0)
                .unwrap();
            let serial_v =
                look_angle_batch_at_instants_serial_with_validity(sats, ground, &grid, strict)
                    .remove(0)
                    .unwrap()
                    .value;
            let parallel = look_angle_batch_at_instants_parallel(sats, ground, &grid)
                .remove(0)
                .unwrap();
            let parallel_v =
                look_angle_batch_at_instants_parallel_with_validity(sats, ground, &grid, strict)
                    .remove(0)
                    .unwrap()
                    .value;
            assert_eq!(arc, arc_v, "{name}: arc validity");
            assert_eq!(arc, serial, "{name}: serial batch");
            assert_eq!(arc, serial_v, "{name}: serial batch validity");
            assert_eq!(arc, parallel, "{name}: parallel batch");
            assert_eq!(arc, parallel_v, "{name}: parallel batch validity");

            for ((kind, inst), look_from_arc) in
                ["aos", "culmination", "los"].into_iter().zip(grid).zip(arc)
            {
                total_events += 1;
                let single = look_angle_at_instant(&elements, ground, inst).unwrap();
                let single_v = look_angle_at_instant_with_validity(&elements, ground, inst, strict)
                    .unwrap()
                    .value;
                assert_eq!(single, single_v, "{name} {kind}: single validity");
                assert_eq!(single, look_from_arc, "{name} {kind}: single vs arc");

                let ev = &row[kind];
                assert_eq!(
                    [
                        single.elevation_deg.to_bits(),
                        single.azimuth_deg.to_bits(),
                        single.range_km.to_bits(),
                    ],
                    [
                        bits(&ev["elevation_deg_bits"]),
                        bits(&ev["azimuth_deg_bits"]),
                        bits(&ev["range_km_bits"]),
                    ],
                    "{name} {kind}: altaz bits"
                );

                let rtk = pass_instant_to_utc_epoch(inst).expect("UTC RTKLIB epoch");
                let (j2000_s, frac_s) = rtk.parts();
                assert_eq!(
                    j2000_s,
                    ev["utc_j2000_s"].as_i64().unwrap(),
                    "{name} {kind}: UTC J2000 second"
                );
                assert_eq!(
                    frac_s.to_bits(),
                    bits(&ev["utc_frac_s_bits"]),
                    "{name} {kind}: UTC subsecond bits"
                );
            }
        }
    }

    assert!(saw_high_elevation);
    assert!(saw_polar_station);
    assert_eq!(total_passes, 24);
    assert_eq!(total_events, 72);
}

#[test]
fn look_angle_at_instant_supports_utc_nanos_and_rejects_non_finite() {
    let fx = fixture();
    let c = case(&fx, "25544");
    let ground = station(&fx, "london");
    let utc = UtcInstant::from_utc(2018, 7, 4, 6, 8, 18, 250_000).unwrap();
    let legacy = look_angle(&c.elements, ground, utc).unwrap();

    const UNIX_J2000_US: i128 = 946_728_000_000_000;
    let instant_utc = Instant::from_nanos(
        TimeScale::Utc,
        (i128::from(utc.unix_microseconds()) - UNIX_J2000_US) * 1_000,
    );
    let exact = look_angle_at_instant(&c.elements, ground, instant_utc).unwrap();
    assert_bits(
        "look_angle_at_instant on UTC nanos matches look_angle",
        [exact.azimuth_deg, exact.elevation_deg, exact.range_km],
        [legacy.azimuth_deg, legacy.elevation_deg, legacy.range_km],
    );

    let bad = Instant::from_julian_date(
        TimeScale::Tt,
        JulianDateSplit {
            jd_whole: f64::NAN,
            fraction: 0.0,
        },
    );
    assert!(look_angle_at_instant(&c.elements, ground, bad).is_err());
    assert!(pass_instant_to_utc_epoch(bad).is_none());
}

#[test]
fn look_angle_and_pass_epoch_accept_tcg_tdb_tcb_end_of_minute_split_jd() {
    let fx = fixture();
    let c = case(&fx, "25544");
    let ground = station(&fx, "london");

    // 2024-12-19 12:00:00 minus 3e-20 days (~2.59 fs), inside the last 3.55 fs
    // of minute 11:59 where 59.0 + frac_s reaches 60.0 in binary64, plus -1e-22
    // days where the second fraction reaches 1.0.
    for scale in [TimeScale::Tcg, TimeScale::Tdb, TimeScale::Tcb] {
        let noon = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: 2_460_664.0,
                fraction: 0.0,
            },
        );
        let ref_look = look_angle_at_instant(&c.elements, ground, noon).expect("noon look angle");
        for fraction in [-3.0e-20, -1.0e-22] {
            let inst = Instant::from_julian_date(
                scale,
                JulianDateSplit {
                    jd_whole: 2_460_664.0,
                    fraction,
                },
            );
            let look = look_angle_at_instant(&c.elements, ground, inst)
                .expect("end-of-minute split JD must be accepted");
            assert!((look.azimuth_deg - ref_look.azimuth_deg).abs() < 1.0e-11);
            assert!((look.elevation_deg - ref_look.elevation_deg).abs() < 1.0e-11);
            assert!((look.range_km - ref_look.range_km).abs() < 1.0e-11);

            let epoch = pass_instant_to_utc_epoch(inst)
                .expect("end-of-minute split JD must convert to UTC epoch");
            let (_, frac_s) = epoch.parts();
            assert!(
                (0.0..1.0).contains(&frac_s),
                "{scale:?} frac={fraction:e}: expected fraction in [0, 1), got {frac_s}"
            );
        }
    }
}

#[test]
fn pass_instant_to_utc_epoch_normalizes_unit_fraction_and_cancelling_utc_split() {
    // Fraction strictly below 0 that carries to 1.0 in binary64 seconds must
    // normalize into [0, 1) on the next whole second.
    let near_noon = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 2_459_025.0,
            fraction: -1.0e-22,
        },
    );
    let epoch = pass_instant_to_utc_epoch(near_noon).expect("UTC split converts");
    assert_eq!(epoch.parts().0, 646_272_000);
    assert_eq!(epoch.parts().1.to_bits(), 0.0_f64.to_bits());

    // Large cancelling UTC split JD must resolve immediately without hanging.
    let cancelling = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 1.0e24,
            fraction: -1.0e24,
        },
    );
    let epoch = pass_instant_to_utc_epoch(cancelling).expect("cancelling UTC split converts");
    assert_eq!(epoch.parts().0, -211_813_488_000);
    assert_eq!(epoch.parts().1.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn exact_satellite_pass_to_utc_pass_returns_none_when_out_of_i64_microsecond_range() {
    let fx = fixture();
    let c = case(&fx, "25544");
    let ground = station(&fx, "london");
    let start = UtcInstant::from_utc(2018, 7, 4, 0, 0, 0, 0).unwrap();
    let end = UtcInstant::from_utc(2018, 7, 5, 0, 0, 0, 0).unwrap();
    let base = find_exact_passes(
        &c.elements,
        ground,
        start,
        end,
        PassFinderOptions::default(),
    )
    .unwrap()[0];

    for bad_jd in [1.0e10, -1.0e10, 1.0e15, -1.0e15] {
        let out_of_range = Instant::from_julian_date(
            TimeScale::Tt,
            JulianDateSplit {
                jd_whole: bad_jd,
                fraction: 0.0,
            },
        );
        let mut mutated = base;
        mutated.aos = out_of_range;
        assert_eq!(
            mutated.to_utc_pass(),
            None,
            "out-of-range aos jd={bad_jd:e} must return None"
        );
        let mut mutated_los = base;
        mutated_los.los = out_of_range;
        assert_eq!(mutated_los.to_utc_pass(), None);
        let mut mutated_culm = base;
        mutated_culm.culmination = out_of_range;
        assert_eq!(mutated_culm.to_utc_pass(), None);
    }
}

#[test]
fn look_angle_at_instant_utc_nanos_is_continuous_pre_1972_and_consistent_at_year_10000() {
    let fx = fixture();
    let c = case(&fx, "25544");
    let ground = station(&fx, "london");

    // Epoch 1970-01-01 00:00:00 UTC (JD 2_440_587.5): 0 ns vs +1 ns must not
    // jump across different pre-1972 leap-second models.
    let mut elements_1970 = c.elements.clone();
    elements_1970.epoch = sidereon_core::astro::sgp4::JulianDate(2_440_587.5, 0.0);
    let utc_1970 = UtcInstant::from_utc(1970, 1, 1, 0, 0, 0, 0).unwrap();
    const UNIX_J2000_US: i128 = 946_728_000_000_000;
    let base_ns = (i128::from(utc_1970.unix_microseconds()) - UNIX_J2000_US) * 1_000;
    let at_zero = look_angle_at_instant_with_validity(
        &elements_1970,
        ground,
        Instant::from_nanos(TimeScale::Utc, base_ns),
        ValidityMode::Permissive,
    )
    .expect("1970 +0 ns")
    .value;
    let at_one_ns = look_angle_at_instant_with_validity(
        &elements_1970,
        ground,
        Instant::from_nanos(TimeScale::Utc, base_ns + 1),
        ValidityMode::Permissive,
    )
    .expect("1970 +1 ns")
    .value;
    assert!(
        (at_one_ns.elevation_deg - at_zero.elevation_deg).abs() < 1.0e-8,
        "elevation jumped by {} deg over 1 ns",
        (at_one_ns.elevation_deg - at_zero.elevation_deg).abs()
    );
    assert!(
        (at_one_ns.azimuth_deg - at_zero.azimuth_deg).abs() < 1.0e-8,
        "azimuth jumped by {} deg over 1 ns",
        (at_one_ns.azimuth_deg - at_zero.azimuth_deg).abs()
    );
    assert!(
        (at_one_ns.range_km - at_zero.range_km).abs() < 1.0e-7,
        "range jumped by {} km over 1 ns",
        (at_one_ns.range_km - at_zero.range_km).abs()
    );

    // Calendar year 10000-01-01 00:00:00 UTC (+0 ns and +1 ns) must be refused
    // identically by epoch validation.
    let days_2000_to_10000: i128 = 20 * 146_097; // 20 Gregorian 400-year cycles
    let year_10000_ns = (days_2000_to_10000 * 86_400 - 43_200) * 1_000_000_000;
    let err_zero = look_angle_at_instant_with_validity(
        &c.elements,
        ground,
        Instant::from_nanos(TimeScale::Utc, year_10000_ns),
        ValidityMode::Permissive,
    );
    let err_one = look_angle_at_instant_with_validity(
        &c.elements,
        ground,
        Instant::from_nanos(TimeScale::Utc, year_10000_ns + 1),
        ValidityMode::Permissive,
    );
    assert!(matches!(err_zero, Err(LookAngleError::InvalidInput { .. })));
    assert!(matches!(err_one, Err(LookAngleError::InvalidInput { .. })));
}

#[test]
fn pass_instant_to_utc_epoch_handles_all_leap_boundaries_across_scales() {
    use sidereon_core::astro::time::TimeTables;

    const NANOS_PER_S: i128 = 1_000_000_000;
    const GLONASST_MINUS_UTC_NS: i128 = 3 * 3_600 * NANOS_PER_S;
    const TT_MINUS_TAI_NS: i128 = 32_184_000_000;
    const GPST_TAI_OFFSET_NS: i128 = 19 * NANOS_PER_S;
    const BDT_TAI_OFFSET_NS: i128 = 33 * NANOS_PER_S;

    let table = TimeTables::embedded().leap_seconds;
    assert_eq!(table.len(), 28, "expected 1972-01-01 plus 27 leap seconds");

    // 1. Every one of the 27 inserted leap seconds (1972-07-01 through 2017-01-01):
    //    exact post-leap 00:00:00.000_000_000 UTC must succeed with fraction == 0.0,
    //    exact 23:59:60.xxx UTC must return None, and 23:59:59.999_999_999 UTC
    //    must return the preceding second across every non-UTC nanos scale.
    for entry in &table[1..] {
        let midnight_j2000_s = (i128::from(entry.mjd) - 51_544) * 86_400 - 43_200;
        let tai_utc_s = entry.tai_utc as i128;
        let midnight_utc_ns = midnight_j2000_s * NANOS_PER_S;
        let midnight_tai_ns = (midnight_j2000_s + tai_utc_s) * NANOS_PER_S;

        let post_leap_instants = [
            Instant::from_nanos(TimeScale::Glonasst, midnight_utc_ns + GLONASST_MINUS_UTC_NS),
            Instant::from_nanos(TimeScale::Tai, midnight_tai_ns),
            Instant::from_nanos(TimeScale::Tt, midnight_tai_ns + TT_MINUS_TAI_NS),
            Instant::from_nanos(TimeScale::Gpst, midnight_tai_ns - GPST_TAI_OFFSET_NS),
            Instant::from_nanos(TimeScale::Gst, midnight_tai_ns - GPST_TAI_OFFSET_NS),
            Instant::from_nanos(TimeScale::Qzsst, midnight_tai_ns - GPST_TAI_OFFSET_NS),
            Instant::from_nanos(TimeScale::Bdt, midnight_tai_ns - BDT_TAI_OFFSET_NS),
        ];
        for inst in post_leap_instants {
            let epoch = pass_instant_to_utc_epoch(inst).unwrap_or_else(|| {
                panic!(
                    "mjd={} scale={:?}: post-leap 00:00:00 UTC must convert",
                    entry.mjd, inst.scale
                )
            });
            assert_eq!(
                epoch.parts().0,
                midnight_j2000_s as i64,
                "mjd={} scale={:?}: whole second",
                entry.mjd,
                inst.scale
            );
            assert_eq!(
                epoch.parts().1.to_bits(),
                0.0_f64.to_bits(),
                "mjd={} scale={:?}: fraction must be exact 0.0",
                entry.mjd,
                inst.scale
            );
        }

        // Inside the inserted leap second: [midnight_tai - 1 s, midnight_tai).
        for offset_ns in [0_i128, 500_000_000, NANOS_PER_S - 1] {
            let leap_tai_ns = midnight_tai_ns - NANOS_PER_S + offset_ns;
            let leap_instants = [
                Instant::from_nanos(TimeScale::Tai, leap_tai_ns),
                Instant::from_nanos(TimeScale::Tt, leap_tai_ns + TT_MINUS_TAI_NS),
                Instant::from_nanos(TimeScale::Gpst, leap_tai_ns - GPST_TAI_OFFSET_NS),
                Instant::from_nanos(TimeScale::Gst, leap_tai_ns - GPST_TAI_OFFSET_NS),
                Instant::from_nanos(TimeScale::Qzsst, leap_tai_ns - GPST_TAI_OFFSET_NS),
                Instant::from_nanos(TimeScale::Bdt, leap_tai_ns - BDT_TAI_OFFSET_NS),
            ];
            for inst in leap_instants {
                assert_eq!(
                    pass_instant_to_utc_epoch(inst),
                    None,
                    "mjd={} offset_ns={offset_ns} scale={:?}: inserted leap second must return None",
                    entry.mjd,
                    inst.scale
                );
            }
        }

        // 1 ns before the inserted leap second (23:59:59.999_999_999 UTC).
        let before_tai_ns = midnight_tai_ns - NANOS_PER_S - 1;
        let expected_frac_bits = (999_999_999.0_f64 / 1.0e9).to_bits();
        for inst in [
            Instant::from_nanos(TimeScale::Tai, before_tai_ns),
            Instant::from_nanos(TimeScale::Tt, before_tai_ns + TT_MINUS_TAI_NS),
            Instant::from_nanos(TimeScale::Gpst, before_tai_ns - GPST_TAI_OFFSET_NS),
            Instant::from_nanos(TimeScale::Bdt, before_tai_ns - BDT_TAI_OFFSET_NS),
        ] {
            let epoch = pass_instant_to_utc_epoch(inst).unwrap_or_else(|| {
                panic!(
                    "mjd={} scale={:?}: 23:59:59.999999999 UTC must convert",
                    entry.mjd, inst.scale
                )
            });
            assert_eq!(epoch.parts().0, (midnight_j2000_s - 1) as i64);
            assert_eq!(epoch.parts().1.to_bits(), expected_frac_bits);
        }
    }

    // 2. Half-day split-JD representations at 2015-07-01 00:00:00 UTC (J2000 488_980_800).
    let glonass_exact = Instant::from_julian_date(
        TimeScale::Glonasst,
        JulianDateSplit {
            jd_whole: 2_457_204.5,
            fraction: 0.125,
        },
    );
    let glonass_epoch = pass_instant_to_utc_epoch(glonass_exact).expect("GLONASST 2015-07-01");
    assert_eq!(glonass_epoch.parts().0, 488_980_800);
    assert_eq!(glonass_epoch.parts().1.to_bits(), 0.0_f64.to_bits());

    // Half-day splits strictly after 2015-07-01 00:00:00 UTC must succeed
    // without losing sub-picosecond precision into the preceding leap second,
    // while the adjacent binary64 values strictly below midnight (inside
    // 2015-06-30 23:59:60 UTC) must return None.
    for (scale, after_midnight, inside_leap) in [
        (
            TimeScale::Tai,
            36.0_f64 / 86_400.0,
            (36.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Tai,
            (36.0_f64 / 86_400.0).next_up(),
            (36.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Tt,
            (68.184_f64 / 86_400.0).next_up(),
            68.184_f64 / 86_400.0,
        ),
        (
            TimeScale::Gpst,
            17.0_f64 / 86_400.0,
            (17.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Gpst,
            (17.0_f64 / 86_400.0).next_up(),
            (17.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Gst,
            (17.0_f64 / 86_400.0).next_up(),
            (17.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Qzsst,
            (17.0_f64 / 86_400.0).next_up(),
            (17.0_f64 / 86_400.0).next_down(),
        ),
        (
            TimeScale::Bdt,
            (3.0_f64 / 86_400.0).next_up(),
            3.0_f64 / 86_400.0,
        ),
    ] {
        let inst_after = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: 2_457_204.5,
                fraction: after_midnight,
            },
        );
        let epoch = pass_instant_to_utc_epoch(inst_after)
            .unwrap_or_else(|| panic!("{scale:?} half-day split at 2015-07-01 must convert"));
        assert_eq!(epoch.parts().0, 488_980_800, "{scale:?} whole second");
        assert!(
            epoch.parts().1 > 0.0 && epoch.parts().1 < 1.0e-13,
            "{scale:?} fraction={}",
            epoch.parts().1
        );

        let inst_inside = Instant::from_julian_date(
            scale,
            JulianDateSplit {
                jd_whole: 2_457_204.5,
                fraction: inside_leap,
            },
        );
        assert_eq!(
            pass_instant_to_utc_epoch(inst_inside),
            None,
            "{scale:?} half-day split strictly inside leap second must return None"
        );
    }

    // 3. Split-JD TAI instants ~8.64e-19 s before leap and 1972 boundaries where
    //    residual fraction rounds to 1.0_f64: must classify tai_whole before carrying.
    let tai_split_just_before = |jd_midnight: f64, sec_of_day: i64| {
        let a = jd_midnight + sec_of_day as f64 / 86_400.0;
        let r = a - jd_midnight;
        let b = (sec_of_day as f64 - r * 86_400.0) / 86_400.0 - 1.0e-23;
        Instant::from_julian_date(
            TimeScale::Tai,
            JulianDateSplit {
                jd_whole: a,
                fraction: b,
            },
        )
    };
    let before_leap = tai_split_just_before(2_457_754.5, 36);
    let before_epoch = pass_instant_to_utc_epoch(before_leap).expect("valid second before leap");
    assert_eq!(before_epoch.parts().0, 536_500_800);
    assert_eq!(before_epoch.parts().1.to_bits(), 0.0_f64.to_bits());

    let inside_leap = tai_split_just_before(2_457_754.5, 37);
    assert_eq!(pass_instant_to_utc_epoch(inside_leap), None);

    let before_1972 = tai_split_just_before(2_441_317.5, 10);
    assert_eq!(pass_instant_to_utc_epoch(before_1972), None);

    // Exact 1972-01-01 00:00:00 UTC (1972-01-01 00:00:10 TAI) succeeds, while
    // 1 ns earlier (before integer leap seconds) returns None.
    let mjd_1972 = i128::from(table[0].mjd);
    let utc_1972_s = (mjd_1972 - 51_544) * 86_400 - 43_200;
    let tai_1972_ns = (utc_1972_s + 10) * NANOS_PER_S;
    let at_1972 = pass_instant_to_utc_epoch(Instant::from_nanos(TimeScale::Tai, tai_1972_ns))
        .expect("1972-01-01 00:00:00 UTC");
    assert_eq!(at_1972.parts().0, utc_1972_s as i64);
    assert_eq!(at_1972.parts().1.to_bits(), 0.0_f64.to_bits());
    assert_eq!(
        pass_instant_to_utc_epoch(Instant::from_nanos(TimeScale::Tai, tai_1972_ns - 1)),
        None
    );

    // 4. Large cancelling GLONASST split resolves immediately without hanging.
    let cancelling_glonass = Instant::from_julian_date(
        TimeScale::Glonasst,
        JulianDateSplit {
            jd_whole: 1.0e24,
            fraction: -1.0e24,
        },
    );
    let glonass_cancel =
        pass_instant_to_utc_epoch(cancelling_glonass).expect("cancelling GLONASST resolves");
    assert_eq!(glonass_cancel.parts().0, -211_813_488_000 - 10_800);
    assert_eq!(glonass_cancel.parts().1.to_bits(), 0.0_f64.to_bits());
}

#[test]
fn look_angle_at_instant_utc_julian_date_matches_utc_nanos_and_legacy_pre_1972_and_year_10000() {
    let fx = fixture();
    let c = case(&fx, "25544");
    let ground = station(&fx, "london");
    const UNIX_J2000_US: i128 = 946_728_000_000_000;

    // Pre-1972 (rubber leap seconds) and pre-1960 (clamped leap seconds):
    // Instant::from_utc_civil (Utc::JulianDate), Instant::from_nanos(Utc, ...),
    // and look_angle_with_validity(UtcInstant) must agree bit for bit.
    for (year, epoch_jd) in [(1970, 2_440_587.5), (1959, 2_436_569.5)] {
        let mut elements = c.elements.clone();
        elements.epoch = sidereon_core::astro::sgp4::JulianDate(epoch_jd, 0.0);
        let sat = Satellite::from_elements_with_opsmode(&elements, OpsMode::Improved).unwrap();

        let utc_legacy = UtcInstant::from_utc(year, 1, 1, 0, 0, 0, 0).unwrap();
        let utc_nanos = Instant::from_nanos(
            TimeScale::Utc,
            (i128::from(utc_legacy.unix_microseconds()) - UNIX_J2000_US) * 1_000,
        );
        let utc_civil = Instant::from_utc_civil(year, 1, 1, 0, 0, 0.0).unwrap();
        assert!(matches!(utc_civil.repr, InstantRepr::JulianDate(_)));

        let legacy = sidereon_core::astro::passes::look_angle_with_validity(
            &elements,
            ground,
            utc_legacy,
            ValidityMode::Permissive,
        )
        .expect("legacy look_angle")
        .value;
        let from_nanos = look_angle_at_instant_with_validity(
            &elements,
            ground,
            utc_nanos,
            ValidityMode::Permissive,
        )
        .expect("Utc::Nanos look_angle")
        .value;
        let from_civil = look_angle_at_instant_with_validity(
            &elements,
            ground,
            utc_civil,
            ValidityMode::Permissive,
        )
        .expect("Utc::JulianDate look_angle")
        .value;

        assert_bits(
            &format!("{year}-01-01 Utc::JulianDate vs legacy"),
            [
                from_civil.azimuth_deg,
                from_civil.elevation_deg,
                from_civil.range_km,
            ],
            [legacy.azimuth_deg, legacy.elevation_deg, legacy.range_km],
        );
        assert_bits(
            &format!("{year}-01-01 Utc::JulianDate vs Utc::Nanos"),
            [
                from_civil.azimuth_deg,
                from_civil.elevation_deg,
                from_civil.range_km,
            ],
            [
                from_nanos.azimuth_deg,
                from_nanos.elevation_deg,
                from_nanos.range_km,
            ],
        );

        let arc = look_angle_arc_at_instants_with_validity(
            &sat,
            ground,
            &[utc_civil, utc_nanos],
            ValidityMode::Permissive,
        )
        .expect("arc at Utc::JulianDate and Utc::Nanos")
        .value;
        assert_eq!(arc[0], arc[1]);

        let sats = [sat];
        let serial = look_angle_batch_at_instants_serial_with_validity(
            &sats,
            ground,
            &[utc_civil, utc_nanos],
            ValidityMode::Permissive,
        );
        let parallel = look_angle_batch_at_instants_parallel_with_validity(
            &sats,
            ground,
            &[utc_civil, utc_nanos],
            ValidityMode::Permissive,
        );
        assert_eq!(serial[0].as_ref().unwrap().value, arc);
        assert_eq!(parallel[0].as_ref().unwrap().value, arc);
    }

    // Calendar year 10000-01-01 00:00:00 UTC must be refused by epoch validation
    // with the exact same error for both Utc::JulianDate and Utc::Nanos.
    let days_2000_to_10000: i128 = 20 * 146_097;
    let year_10000_ns = (days_2000_to_10000 * 86_400 - 43_200) * 1_000_000_000;
    let err_nanos = look_angle_at_instant_with_validity(
        &c.elements,
        ground,
        Instant::from_nanos(TimeScale::Utc, year_10000_ns),
        ValidityMode::Permissive,
    )
    .unwrap_err();
    let err_civil = look_angle_at_instant_with_validity(
        &c.elements,
        ground,
        Instant::from_utc_civil(10000, 1, 1, 0, 0, 0.0).unwrap(),
        ValidityMode::Permissive,
    )
    .unwrap_err();
    assert_eq!(
        err_civil,
        LookAngleError::InvalidInput {
            field: "instant",
            reason: "invalid instant",
        }
    );
    assert_eq!(err_civil, err_nanos);

    // An explicit UTC leap-second split-JD label (2016-12-31 23:59:60.0 UTC)
    // remains accepted by look_angle_at_instant and matches TAI 2017-01-01 00:00:36.
    let mut elements_2017 = c.elements.clone();
    elements_2017.epoch = sidereon_core::astro::sgp4::JulianDate(2_457_754.5, 0.0);
    let leap_utc = Instant::from_julian_date(
        TimeScale::Utc,
        JulianDateSplit {
            jd_whole: 2_457_753.5,
            fraction: 1.0,
        },
    );
    let leap_tai = Instant::from_nanos(TimeScale::Tai, (536_500_800 + 36) * 1_000_000_000);
    let look_utc = look_angle_at_instant(&elements_2017, ground, leap_utc).expect("UTC leap label");
    let look_tai = look_angle_at_instant(&elements_2017, ground, leap_tai).expect("TAI leap");
    assert!((look_utc.elevation_deg - look_tai.elevation_deg).abs() < 1.0e-11);
    assert!((look_utc.azimuth_deg - look_tai.azimuth_deg).abs() < 1.0e-11);
    assert!((look_utc.range_km - look_tai.range_km).abs() < 1.0e-11);
    assert_eq!(pass_instant_to_utc_epoch(leap_utc), None);
}
