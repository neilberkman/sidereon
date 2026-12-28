#![cfg(sidereon_repo_tests)]

//! No value a caller can set in a message or product ends a writer in a panic, and a
//! number that is not finite is refused.

use std::fmt::Debug;
use std::panic::{catch_unwind, AssertUnwindSafe};

use sidereon_core::antex::Antex;
use sidereon_core::astro::time::model::{Instant, JulianDateSplit, TimeScale};
use sidereon_core::astro::{cdm, oem, omm, opm, tdm, tle};
use sidereon_core::atmosphere::Ionex;
use sidereon_core::bias::{
    write_bias_sinex, write_code_dcb, BiasSet, BiasSinexHeader, CodeDcbOptions,
};
use sidereon_core::ephemeris::Sp3;
use sidereon_core::gnss_almanac::{AlmanacParseOptions, GnssAlmanac};
use sidereon_core::nmea::{self, Gga, Gns, Gst, Hdt, NmeaTalker, NmeaTime, Rot, Ths, Vtg};
use sidereon_core::ntrip::{format_gga, GgaPosition};
use sidereon_core::rinex::clock::{ClockPoint, RinexClock};
use sidereon_core::rinex::crinex;
use sidereon_core::rinex::observations::{ObsLeapSeconds, ObsPhaseShift, ObsScaleFactor, RinexObs};
use sidereon_core::tides::OceanLoadingBlq;

const NOT_FINITE: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
const EXTREME: [f64; 10] = [
    f64::MAX,
    f64::MIN,
    f64::MIN_POSITIVE,
    -5.0e-324,
    -0.0,
    1.0e100,
    -1.0e19,
    9.999_999_999_999_999e9,
    -0.5,
    86_400.0,
];
const INTEGERS: [i128; 14] = [
    i64::MIN as i128,
    i64::MAX as i128,
    u64::MAX as i128,
    i32::MIN as i128,
    i32::MAX as i128,
    u32::MAX as i128,
    -1,
    0,
    13,
    20,
    61,
    255,
    65_535,
    999_999_999,
];

/// A field that takes a number.
trait Number {
    fn number(value: f64) -> Self;
}
impl Number for f64 {
    fn number(value: f64) -> Self {
        value
    }
}
impl Number for Option<f64> {
    fn number(value: f64) -> Self {
        Some(value)
    }
}

/// A field that takes a whole number; one it cannot hold is wrapped into it.
trait Whole {
    fn whole(value: i128) -> Self;
}
macro_rules! whole {
    ($($kind:ty),*) => {$(
        impl Whole for $kind {
            fn whole(value: i128) -> Self {
                value as $kind
            }
        }
        impl Whole for Option<$kind> {
            fn whole(value: i128) -> Self {
                Some(value as $kind)
            }
        }
    )*};
}
whole!(i8, u8, u16, i32, u32, i64, u64, usize);

type Setters<T, V> = Vec<(&'static str, fn(&mut T, V))>;

macro_rules! numbers {
    ($kind:ty: $(($($path:tt)+))*) => {
        {
            let setters: Setters<$kind, f64> =
                vec![$((stringify!($($path)+), |t, v| t.$($path)+ = Number::number(v))),*];
            setters
        }
    };
}
macro_rules! integers {
    ($kind:ty: $(($($path:tt)+))*) => {
        {
            let setters: Setters<$kind, i128> =
                vec![$((stringify!($($path)+), |t, v| t.$($path)+ = Whole::whole(v))),*];
            setters
        }
    };
}

/// Sets each field to each value and collects what the writer does wrong.
fn faults<T: Clone, E: Debug>(
    name: &str,
    base: &T,
    numbers: Setters<T, f64>,
    integers: Setters<T, i128>,
    write: impl Fn(&T) -> Result<String, E>,
) -> Vec<String> {
    write(base).unwrap_or_else(|error| panic!("{name}: the unchanged value: {error:?}"));
    let mut faults = Vec::new();
    let mut check = |field: &str, value: String, changed: T, refused: bool| match catch_unwind(
        AssertUnwindSafe(|| write(&changed)),
    ) {
        Err(_) => faults.push(format!("{name}: {field} = {value} panics")),
        Ok(Ok(_)) if refused => faults.push(format!("{name}: {field} = {value} is written")),
        Ok(_) => {}
    };
    for (field, set) in numbers {
        for (value, refused) in NOT_FINITE
            .map(|value| (value, true))
            .into_iter()
            .chain(EXTREME.map(|value| (value, false)))
        {
            let mut changed = base.clone();
            set(&mut changed, value);
            check(field, format!("{value:e}"), changed, refused);
        }
    }
    for (field, set) in integers {
        for value in INTEGERS {
            let mut changed = base.clone();
            set(&mut changed, value);
            check(field, value.to_string(), changed, false);
        }
    }
    faults
}

fn none(faults: Vec<String>) {
    assert!(faults.is_empty(), "{}", faults.join("\n"));
}

fn fixture(path: &str) -> String {
    let path = format!("{}/tests/fixtures/{path}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{path}: {error}"))
}

#[test]
fn orbit_parameter_messages() {
    let base = opm::parse_kvn(&fixture("opm/osprey.kvn")).expect("read");
    let numbers = || {
        numbers![opm::Opm:
            (state.position_km[0]) (state.position_km[2]) (state.velocity_km_s[1])
            (keplerian.as_mut().unwrap().semi_major_axis_km)
            (keplerian.as_mut().unwrap().eccentricity)
            (keplerian.as_mut().unwrap().inclination_deg)
            (keplerian.as_mut().unwrap().ra_of_asc_node_deg)
            (keplerian.as_mut().unwrap().arg_of_pericenter_deg)
            (keplerian.as_mut().unwrap().gm_km3_s2)
            (spacecraft.as_mut().unwrap().mass_kg)
            (spacecraft.as_mut().unwrap().solar_rad_area_m2)
            (spacecraft.as_mut().unwrap().solar_rad_coeff)
            (spacecraft.as_mut().unwrap().drag_area_m2)
            (spacecraft.as_mut().unwrap().drag_coeff)
            (covariance.as_mut().unwrap().lower_triangle[0])
            (covariance.as_mut().unwrap().lower_triangle[20])
            (maneuvers[0].duration_s) (maneuvers[1].delta_mass_kg) (maneuvers[0].dv_km_s[2])
        ]
    };
    let mut all = faults("OPM KVN", &base, numbers(), vec![], opm::encode_kvn);
    all.extend(faults("OPM XML", &base, numbers(), vec![], opm::encode_xml));
    let anomaly: Setters<opm::Opm, f64> = vec![
        ("anomaly", |t, v| {
            t.keplerian.as_mut().unwrap().anomaly = opm::OpmAnomaly::True(v)
        }),
        ("anomaly", |t, v| {
            t.keplerian.as_mut().unwrap().anomaly = opm::OpmAnomaly::Mean(v)
        }),
    ];
    all.extend(faults(
        "OPM KVN",
        &base,
        anomaly.clone(),
        vec![],
        opm::encode_kvn,
    ));
    all.extend(faults("OPM XML", &base, anomaly, vec![], opm::encode_xml));
    none(all);
}

#[test]
fn orbit_ephemeris_messages() {
    let mut base = oem::parse_kvn(&fixture("oem/gps.kvn")).expect("read");
    base.segments[0].states[0].acceleration_km_s2 = Some([0.0; 3]);
    let numbers = || {
        numbers![oem::Oem:
            (segments[0].states[0].position_km[0]) (segments[0].states[0].velocity_km_s[2])
            (segments[0].states[0].acceleration_km_s2.as_mut().unwrap()[1])
            (segments[0].covariances[0].lower_triangle[0])
            (segments[0].covariances[0].lower_triangle[20])
        ]
    };
    let integers = || integers![oem::Oem: (segments[0].metadata.interpolation_degree)];
    let mut all = faults("OEM KVN", &base, numbers(), integers(), oem::encode_kvn);
    all.extend(faults(
        "OEM XML",
        &base,
        numbers(),
        integers(),
        oem::encode_xml,
    ));
    none(all);
}

#[test]
fn conjunction_messages() {
    let mut base = cdm::parse_kvn(&fixture("cdm/ccsds_example2.kvn")).expect("read");
    base.object1.drag_covariance_rtn = Some([0.0; 7]);
    base.object1.srp_covariance_rtn = Some([0.0; 8]);
    base.object1.thrust_covariance_rtn = Some([0.0; 9]);
    base.object1
        .velocity_covariance_rtn
        .get_or_insert([0.0; 15]);
    let numbers = || {
        numbers![cdm::CdmKvn:
            (miss_distance_m) (relative_speed_m_s) (relative_position_rtn_m[0])
            (relative_velocity_rtn_m_s[2]) (screen_volume_m[1]) (collision_probability)
            (hard_body_radius_m)
            (object1.od_parameters.recommended_od_span_d)
            (object1.od_parameters.actual_od_span_d)
            (object1.od_parameters.residuals_accepted_pct)
            (object1.od_parameters.weighted_rms)
            (object2.additional_parameters.area_pc_m2)
            (object2.additional_parameters.area_drg_m2)
            (object2.additional_parameters.area_srp_m2)
            (object2.additional_parameters.mass_kg)
            (object2.additional_parameters.cd_area_over_mass_m2_kg)
            (object2.additional_parameters.cr_area_over_mass_m2_kg)
            (object2.additional_parameters.thrust_acceleration_m_s2)
            (object2.additional_parameters.sedr_w_kg)
            (object1.state.0.0) (object2.state.1.2) (object1.covariance_rtn[0])
            (object1.velocity_covariance_rtn.as_mut().unwrap()[14])
            (object1.drag_covariance_rtn.as_mut().unwrap()[6])
            (object1.srp_covariance_rtn.as_mut().unwrap()[7])
            (object1.thrust_covariance_rtn.as_mut().unwrap()[8])
        ]
    };
    let integers = || {
        integers![cdm::CdmKvn:
            (object1.od_parameters.obs_available) (object1.od_parameters.obs_used)
            (object2.od_parameters.tracks_available) (object2.od_parameters.tracks_used)
        ]
    };
    let mut all = faults("CDM KVN", &base, numbers(), integers(), cdm::encode_kvn);
    all.extend(faults(
        "CDM XML",
        &base,
        numbers(),
        integers(),
        cdm::encode_xml,
    ));
    none(all);
}

#[test]
fn mean_element_messages() {
    let text = fixture("omm/24876.kvn");
    let covariance: String = (0..6)
        .flat_map(|row| (0..=row).map(move |column| (row, column)))
        .map(|(row, column)| {
            let name = |i: usize| ["X", "Y", "Z", "X_DOT", "Y_DOT", "Z_DOT"][i];
            format!("C{}_{} = 0\n", name(row), name(column))
        })
        .collect();
    let base = omm::parse_kvn(&format!("{text}\n{covariance}"))
        .or_else(|_| omm::parse_kvn(&text))
        .expect("read");
    let base = omm::Omm {
        creation_date: Some("2026-06-16T05:00:00".to_string()),
        originator: Some("SIDEREON".to_string()),
        ..base
    };
    let numbers = || {
        numbers![omm::Omm:
            (mean_motion) (semi_major_axis_km) (eccentricity) (inclination_deg)
            (ra_of_asc_node_deg) (arg_of_pericenter_deg) (mean_anomaly_deg) (gm_km3_s2)
            (bstar) (bterm_m2_kg) (mean_motion_dot) (mean_motion_ddot) (agom_m2_kg)
        ]
    };
    let integers = || {
        integers![omm::Omm:
            (epoch.year) (epoch.month) (epoch.day) (epoch.hour) (epoch.minute) (epoch.second)
            (epoch.microsecond) (epoch.femtosecond) (ephemeris_type) (norad_cat_id)
            (element_set_no) (rev_at_epoch)
        ]
    };
    type Write = fn(&omm::Omm) -> Result<String, omm::OmmError>;
    let writers: [(&str, Write); 7] = [
        ("OMM KVN", omm::encode_kvn),
        ("OMM KVN lenient", omm::encode_kvn_lenient),
        ("OMM XML", omm::encode_xml),
        ("OMM XML lenient", omm::encode_xml_lenient),
        ("OMM JSON", omm::encode_json),
        ("OMM JSON array", |omm| {
            omm::encode_json_array(std::slice::from_ref(omm))
        }),
        ("OMM CSV", |omm| omm::encode_csv(std::slice::from_ref(omm))),
    ];
    let mut all = Vec::new();
    for (name, write) in writers {
        all.extend(faults(name, &base, numbers(), integers(), write));
    }
    let mut spacecraft = base.clone();
    spacecraft.spacecraft = Some(omm::OmmSpacecraft {
        comments: vec![],
        mass_kg: Some(1.0),
        solar_rad_area_m2: Some(1.0),
        solar_rad_coeff: Some(1.0),
        drag_area_m2: Some(1.0),
        drag_coeff: Some(1.0),
    });
    spacecraft.covariance = Some(omm::OmmCovariance {
        comments: vec![],
        cov_ref_frame: None,
        lower_triangle: [0.0; 21],
    });
    for (name, write) in writers {
        all.extend(faults(
            name,
            &spacecraft,
            numbers![omm::Omm:
                (spacecraft.as_mut().unwrap().mass_kg)
                (spacecraft.as_mut().unwrap().solar_rad_area_m2)
                (spacecraft.as_mut().unwrap().solar_rad_coeff)
                (spacecraft.as_mut().unwrap().drag_area_m2)
                (spacecraft.as_mut().unwrap().drag_coeff)
                (covariance.as_mut().unwrap().lower_triangle[0])
                (covariance.as_mut().unwrap().lower_triangle[20])
            ],
            vec![],
            write,
        ));
    }
    none(all);
}

#[test]
fn tracking_data_messages() {
    let base = tdm::parse_kvn(&fixture("tdm/annex_e_01.kvn")).expect("read");
    let mut all = faults(
        "TDM",
        &base,
        numbers![tdm::Tdm: (segments[0].data.records[0].value.value)],
        integers![tdm::Tdm: (segments[0].metadata.participants[0].index)],
        tdm::encode_kvn,
    );
    for text in ["NaN", "inf", "1e999", "-", "e5", "1e-99999999999", "é", ""] {
        let mut changed = base.clone();
        changed.segments[0].data.records[0].value.text = text.to_string();
        changed.segments[0].data.records[0].value.value = text.parse().unwrap_or(0.0);
        match catch_unwind(AssertUnwindSafe(|| tdm::encode_kvn(&changed))) {
            Err(_) => all.push(format!("TDM: the text {text:?} panics")),
            Ok(Ok(_)) => all.push(format!("TDM: the text {text:?} is written")),
            Ok(Err(_)) => {}
        }
    }
    none(all);
}

#[test]
fn two_line_elements() {
    let text = fixture("omm/25544.tle");
    let lines: Vec<&str> = text.lines().filter(|l| l.len() >= 69).collect();
    let base = tle::parse(lines[0], lines[1]).expect("read").elements;
    none(faults(
        "TLE",
        &base,
        numbers![tle::TleElements:
            (epoch_day_of_year) (mean_motion_dot) (mean_motion_double_dot) (bstar)
            (inclination_deg) (raan_deg) (eccentricity) (arg_perigee_deg) (mean_anomaly_deg)
            (mean_motion)
        ],
        integers![tle::TleElements: (epoch_year) (ephemeris_type) (elset_number) (rev_number)],
        |elements| tle::encode(elements).map(|(a, b)| format!("{a}\n{b}")),
    ));
}

#[test]
fn nmea_sentences() {
    let talker = NmeaTalker::Combined;
    let position = GgaPosition {
        lat_deg: 45.0,
        lon_deg: -120.5,
        height_m: 100.0,
        fix_quality: 1,
        num_satellites: 10,
        hdop: 1.0,
    };
    let time = NmeaTime::from_seconds_of_day_floor_centis(3_661.25).expect("time");
    let mut all = faults(
        "NTRIP GGA",
        &(position.clone(), 3_661.25),
        vec![
            ("lat_deg", |t, v| t.0.lat_deg = v),
            ("lon_deg", |t, v| t.0.lon_deg = v),
            ("height_m", |t, v| t.0.height_m = v),
            ("hdop", |t, v| t.0.hdop = v),
            ("utc_seconds_of_day", |t, v| t.1 = v),
        ],
        vec![
            ("fix_quality", |t, v| t.0.fix_quality = v as u8),
            ("num_satellites", |t, v| t.0.num_satellites = v as u8),
        ],
        |(position, seconds)| format_gga(position, *seconds).map(|b| format!("{b:?}")),
    );
    let gga: Gga = {
        let line = String::from_utf8(format_gga(&position, 3_661.25).expect("GGA")).unwrap();
        match nmea::parse_message(&line).expect("read").value.body {
            nmea::NmeaMessageBody::Gga(gga) => gga,
            other => panic!("{other:?}"),
        }
    };
    all.extend(faults(
        "GGA",
        &gga,
        numbers![Gga: (hdop) (altitude_msl_m) (geoid_separation_m) (differential_age_s)],
        integers![Gga:
            (time.as_mut().unwrap().hour) (time.as_mut().unwrap().minute)
            (time.as_mut().unwrap().second) (time.as_mut().unwrap().nanos)
            (time.as_mut().unwrap().decimals)
            (latitude.as_mut().unwrap().degrees) (latitude.as_mut().unwrap().minutes_scaled)
            (latitude.as_mut().unwrap().decimals) (longitude.as_mut().unwrap().degrees)
            (longitude.as_mut().unwrap().minutes_scaled) (longitude.as_mut().unwrap().decimals)
            (satellites_used) (differential_station_id)
        ],
        |gga| nmea::write_gga(talker, gga),
    ));
    let mut gns = Gns::new();
    gns.mode_indicator = vec![nmea::GnsMode::Autonomous; 6];
    gns.time = Some(time);
    gns.latitude = gga.latitude;
    gns.longitude = gga.longitude;
    all.extend(faults(
        "GNS",
        &gns,
        numbers![Gns: (hdop) (altitude_msl_m) (geoid_separation_m) (differential_age_s)],
        integers![Gns:
            (time.as_mut().unwrap().hour) (time.as_mut().unwrap().nanos)
            (time.as_mut().unwrap().decimals)
            (latitude.as_mut().unwrap().degrees) (latitude.as_mut().unwrap().minutes_scaled)
            (latitude.as_mut().unwrap().decimals) (longitude.as_mut().unwrap().decimals)
            (satellites_used) (differential_station_id)
        ],
        |gns| nmea::write_gns(talker, gns),
    ));
    let read = |line: &str| nmea::parse_message(line).expect(line).value.body;
    let nmea::NmeaMessageBody::Gst(gst) =
        read("$GPGST,024603.00,3.2,6.6,4.7,47.3,5.8,5.6,22.0*58\r\n")
    else {
        panic!("GST");
    };
    all.extend(faults(
        "GST",
        &gst,
        numbers![Gst:
            (rms_range_residual_m) (semi_major_error_m) (semi_minor_error_m) (orientation_deg)
            (latitude_sigma_m) (longitude_sigma_m) (altitude_sigma_m)
        ],
        integers![Gst: (time.as_mut().unwrap().decimals) (time.as_mut().unwrap().nanos)],
        |gst| nmea::write_gst(talker, gst),
    ));
    let nmea::NmeaMessageBody::Vtg(vtg) = read("$GPVTG,054.7,T,034.4,M,005.5,N,010.2,K,A*25\r\n")
    else {
        panic!("VTG");
    };
    all.extend(faults(
        "VTG",
        &vtg,
        numbers![Vtg: (course_true_deg) (course_magnetic_deg) (speed_kn) (speed_kmh)],
        vec![],
        |vtg| nmea::write_vtg(talker, vtg),
    ));
    let hdt = Hdt::new(Some(1.0)).expect("HDT");
    all.extend(faults(
        "HDT",
        &hdt,
        numbers![Hdt: (heading_true_deg)],
        vec![],
        |hdt| nmea::write_hdt(talker, hdt),
    ));
    let ths = Ths::new(Some(1.0), Some(nmea::ThsMode::Autonomous)).expect("THS");
    all.extend(faults(
        "THS",
        &ths,
        numbers![Ths: (heading_true_deg)],
        vec![],
        |ths| nmea::write_ths(talker, ths),
    ));
    let rot = Rot::new(Some(1.0), Some(nmea::RmcStatus::Valid)).expect("ROT");
    all.extend(faults(
        "ROT",
        &rot,
        numbers![Rot: (rate_of_turn_deg_min)],
        vec![],
        |rot| nmea::write_rot(talker, rot),
    ));
    none(all);
}

#[test]
fn observation_files() {
    let mut all = Vec::new();
    for path in ["obs/fractional_gaps.rnx", "obs/crinex_event_clocks_v2.rnx"] {
        let mut base = RinexObs::parse(&fixture(path)).expect("read");
        base.header.approx_position_m.get_or_insert([0.0; 3]);
        base.header.antenna_delta_hen_m.get_or_insert([0.0; 3]);
        let at = base
            .epochs
            .iter()
            .position(|epoch| epoch.epoch.is_some() && !epoch.sats.is_empty())
            .expect("an epoch with observations");
        base.epochs = vec![base.epochs[at].clone()];
        base.header.time_of_last_obs = None;
        let first = base.epochs[0].epoch.expect("an epoch time");
        base.header
            .time_of_first_obs
            .get_or_insert((first, TimeScale::Gpst));
        base.header.glonass_cod_phs_bis = Some(vec![("C1C".to_string(), Some(0.0))]);
        base.header.leap_seconds = Some(ObsLeapSeconds {
            current: 18,
            delta_future: None,
            week: None,
            day: None,
            time_system: None,
        });
        let (&system, codes) = base.header.obs_codes.iter().next().expect("codes");
        let code = codes[0].clone();
        base.header.phase_shifts = vec![ObsPhaseShift {
            system,
            code: Some(code.clone()),
            correction_cycles: Some(0.25),
            satellites: Vec::new(),
            unrepresentable_satellites: Vec::new(),
        }];
        if base.header.version >= 3.0 {
            base.header.scale_factors = vec![ObsScaleFactor {
                system,
                factor: 10.0,
                codes: vec![code],
            }];
        } else {
            base.header.phase_shifts.clear();
            base.header.glonass_cod_phs_bis = None;
        }
        all.extend(faults(
            path,
            &base,
            numbers![RinexObs:
                (header.version) (header.approx_position_m.as_mut().unwrap()[0])
                (header.antenna_delta_hen_m.as_mut().unwrap()[2]) (header.interval_s)
                (header.time_of_first_obs.as_mut().unwrap().0.second)
                (epochs[0].epoch.as_mut().unwrap().second) (epochs[0].rcv_clock_offset_s)
                (epochs[0].sats.values_mut().next().unwrap()[0].value)
            ],
            integers![RinexObs:
                (header.time_of_first_obs.as_mut().unwrap().0.year)
                (header.time_of_first_obs.as_mut().unwrap().0.month)
                (header.n_satellites) (epochs[0].epoch.as_mut().unwrap().year)
                (epochs[0].epoch.as_mut().unwrap().month) (epochs[0].epoch.as_mut().unwrap().day)
                (epochs[0].epoch.as_mut().unwrap().hour)
                (epochs[0].epoch.as_mut().unwrap().minute) (epochs[0].flag)
                (epochs[0].epoch_picoseconds) (epochs[0].declared_record_count)
                (epochs[0].sats.values_mut().next().unwrap()[0].lli)
                (epochs[0].sats.values_mut().next().unwrap()[0].ssi)
            ],
            RinexObs::to_rinex_string,
        ));
        if base.header.version >= 3.0 {
            all.extend(faults(
                path,
                &base,
                numbers![RinexObs:
                    (header.glonass_cod_phs_bis.as_mut().unwrap()[0].1)
                    (header.phase_shifts[0].correction_cycles) (header.scale_factors[0].factor)
                ],
                vec![],
                RinexObs::to_rinex_string,
            ));
        }
        all.extend(faults(
            path,
            &base,
            vec![],
            integers![RinexObs:
                (header.leap_seconds.as_mut().unwrap().current)
                (header.leap_seconds.as_mut().unwrap().delta_future)
                (header.leap_seconds.as_mut().unwrap().week)
                (header.leap_seconds.as_mut().unwrap().day)
            ],
            RinexObs::to_rinex_string,
        ));
    }
    none(all);
}

#[test]
fn compact_observation_files() {
    let base = crinex::parse_stream(&fixture("obs/crinex_event_clocks_v3.crx")).expect("read");
    let mut all = Vec::new();
    for value in INTEGERS {
        let mut changed = base.clone();
        for epoch in &mut changed.epochs {
            if let crinex::EpochRecord::Obs(epoch) = epoch {
                epoch.clock = Some(value as i64);
                for value_held in epoch.sats.iter_mut().flat_map(|sat| &mut sat.values) {
                    *value_held = Some(value as i64);
                }
            }
        }
        let written = catch_unwind(AssertUnwindSafe(|| {
            crinex::decode(&crinex::encode_stream(&changed))
        }));
        if written.is_err() {
            all.push(format!("CRINEX: {value} panics"));
        }
    }
    none(all);
}

#[test]
fn clock_files() {
    let point = |bias, rate, fraction| {
        ClockPoint::new(
            Instant::from_julian_date(
                TimeScale::Gpst,
                JulianDateSplit::new(2_459_024.5, fraction).expect("split"),
            ),
            bias,
            vec![rate],
        )
    };
    let write = |points: Vec<ClockPoint>| {
        RinexClock::from_clock_points(TimeScale::Gpst, vec![("G01".to_string(), points)])
            .and_then(|clock| clock.to_rinex_string())
    };
    let mut all = faults(
        "clock",
        &(1.0e-4, 1.0e-12, 0.25),
        vec![
            ("bias_s", |t, v| t.0 = v),
            ("additional_values", |t, v| t.1 = v),
        ],
        vec![],
        |&(bias, rate, fraction)| write(vec![point(bias, rate, fraction)]),
    );
    all.extend(faults(
        "clock from GPS seconds",
        &(1.0e9, 1.0e-4),
        vec![("gps_seconds", |t, v| t.0 = v), ("bias_s", |t, v| t.1 = v)],
        vec![],
        |&(seconds, bias)| {
            RinexClock::from_series_rows(vec![("G01".to_string(), vec![(seconds, bias)])])
                .and_then(|clock| clock.to_rinex_string())
        },
    ));
    let read = RinexClock::parse(&fixture("clk/synthetic_rinex_clock.clk")).expect("read");
    all.extend(faults(
        "clock record",
        &(read, 1.0e-4),
        vec![("values", |t, v| t.1 = v)],
        vec![],
        |(clock, value)| {
            let mut clock = clock.clone();
            clock
                .set_record_values(0, vec![*value])
                .and_then(|()| clock.to_rinex_string())
        },
    ));
    none(all);
}

#[test]
fn precise_ephemeris_files() {
    let base = Sp3::parse(fixture("sp3/go_static_accuracy_c.sp3").as_bytes()).expect("read");
    let numbers = || {
        numbers![Sp3:
            (header.seconds_of_week) (header.epoch_interval_s) (header.mjd_fraction)
            (header.pos_vel_base) (header.clock_rate_base)
        ]
    };
    let integers = || {
        integers![Sp3:
            (header.num_epochs) (header.gnss_week) (header.mjd)
            (header.satellite_accuracy_codes[0]) (header.satellites[0].prn)
        ]
    };
    let mut all = faults("SP3", &base, numbers(), integers(), Sp3::to_sp3_string);
    all.extend(faults("SP3 rounded", &base, numbers(), integers(), |sp3| {
        sp3.to_sp3_string_with_rounding().map(|(text, _)| text)
    }));
    let epochs: Setters<Sp3, f64> = vec![("epochs", |sp3, value| {
        let whole = Instant::from_julian_date(
            sp3.epochs[0].scale,
            JulianDateSplit {
                jd_whole: value,
                fraction: 0.0,
            },
        );
        sp3.epochs[0] = whole;
    })];
    all.extend(faults("SP3", &base, epochs, vec![], Sp3::to_sp3_string));
    for change in [
        |sp3: &mut Sp3| {
            sp3.epochs.pop();
        },
        |sp3: &mut Sp3| {
            sp3.epochs.push(sp3.epochs[0]);
            sp3.header.num_epochs += 1;
        },
        |sp3: &mut Sp3| sp3.epochs.clear(),
        |sp3: &mut Sp3| sp3.header.satellites.clear(),
    ] {
        let mut changed = base.clone();
        change(&mut changed);
        if !matches!(
            catch_unwind(AssertUnwindSafe(|| changed.to_sp3_string())),
            Ok(Err(_))
        ) {
            all.push("SP3: lists of other lengths are not refused".to_string());
        }
    }
    none(all);
}

#[test]
fn antenna_files() {
    let text = fixture("antex/igs20_wettzell_trim.atx");
    let read = Antex::parse(&text).expect("read");
    let version: Setters<Antex, f64> = numbers![Antex: (header.version.as_mut().unwrap().version)];
    none(faults("ANTEX", &read, version, vec![], Antex::encode));
}

#[test]
fn almanac_files() {
    let read = GnssAlmanac::parse_yuma_with_reference_week(
        &fixture("gnss_almanac/navcen_2026_w402.alm"),
        2_450,
        AlmanacParseOptions::default(),
    )
    .expect("read");
    let numbers = || {
        numbers![GnssAlmanac:
            (records[0].toa_s) (records[0].eccentricity) (records[0].inclination_rad)
            (records[0].omega_dot_rad_s) (records[0].sqrt_a_m_sqrt) (records[0].omega0_rad)
            (records[0].argument_of_perigee_rad) (records[0].mean_anomaly_rad) (records[0].af0_s)
            (records[0].af1_s_s)
        ]
    };
    let integers = || {
        integers![GnssAlmanac:
            (records[0].satellite.prn) (records[0].prn) (records[0].svn) (records[0].ura)
            (records[0].health) (records[0].satellite_config) (records[0].week)
            (records[0].raw_week)
        ]
    };
    let mut all = faults("YUMA", &read, numbers(), integers(), GnssAlmanac::to_yuma);
    let mut one = read;
    one.records.truncate(1);
    one.records[0].svn = Some(1);
    one.records[0].ura = Some(0);
    one.records[0].satellite_config = Some(1);
    all.extend(faults("SEM", &one, numbers(), integers(), |almanac| {
        almanac.to_sem("TITLE")
    }));
    none(all);
}

#[test]
fn ionosphere_maps() {
    let base = Ionex::parse_str(&fixture("ionex/synthetic_2map_7x7.20i"))
        .expect("read")
        .tec_grid_samples();
    type Samples = sidereon_core::atmosphere::TecGridSamples;
    none(faults(
        "IONEX",
        &base,
        numbers![Samples:
            (lat_nodes_deg[0]) (lon_nodes_deg[1]) (dlat_deg) (dlon_deg) (shell_height_km)
            (base_radius_km) (tec_maps[0][0][0]) (header.version) (header.elevation_cutoff_deg)
        ],
        integers![Samples:
            (exponent) (header.interval_s) (header.station_count) (header.satellite_count)
            (header.maps_in_file)
        ],
        |samples| {
            Ionex::from_samples(samples.clone())
                .map_err(|error| error.to_string())
                .and_then(|ionex| ionex.to_ionex_string().map_err(|error| error.to_string()))
        },
    ));
}

#[test]
fn ocean_loading_blocks() {
    let base = OceanLoadingBlq::from_blq_block(&fixture("zim2_ocean_loading.blq")).expect("read");
    type Block = sidereon_core::tides::OceanLoadingBlqBlock;
    none(faults(
        "BLQ",
        &base,
        numbers![Block: (coefficients.amplitude_m[0][0]) (coefficients.phase_deg[2][10])],
        vec![],
        Block::to_blq_block,
    ));
}

#[test]
fn bias_files() {
    let text = fixture("bias/made_up_p1c1_202606.dcb");
    let options = |year: i32, month: u8| {
        CodeDcbOptions::new(
            ("P1".to_string(), "C1".to_string()),
            year,
            month,
            TimeScale::Gpst,
        )
    };
    let mut all = faults(
        "CODE DCB",
        &(2026_i32, 6_u8),
        vec![],
        vec![
            ("year", |t, v| t.0 = v as i32),
            ("month", |t, v| t.1 = v as u8),
        ],
        |&(year, month)| {
            BiasSet::parse_code_dcb(text.as_bytes(), Some(options(year, month)))
                .and_then(|read| write_code_dcb(&read.value))
        },
    );
    let osb = BiasSet::parse_bias_sinex(include_bytes!("fixtures/bias/made_up_osb_202606.bia"))
        .expect("read")
        .value;
    all.extend(faults(
        "CODE DCB of a set read from Bias-SINEX",
        &(2026_i32, 6_u8),
        vec![],
        vec![
            ("year", |t, v| t.0 = v as i32),
            ("month", |t, v| t.1 = v as u8),
        ],
        |&(year, month)| {
            let mut set = osb.clone();
            let refused = set
                .set_dcb_meta(options(year, month))
                .and_then(|()| write_code_dcb(&set));
            Ok::<_, ()>(format!("{refused:?}"))
        },
    ));
    let mut dcb = BiasSet::parse_code_dcb(text.as_bytes(), Some(options(2026, 6)))
        .expect("read")
        .value;
    let header: BiasSinexHeader = osb.header().sinex.clone().expect("header");
    let written = catch_unwind(AssertUnwindSafe(|| {
        dcb.set_sinex_header(header)
            .and_then(|()| write_bias_sinex(&dcb))
    }));
    if written.is_err() {
        all.push("Bias-SINEX of a DCB set panics".to_string());
    }
    none(all);
}
