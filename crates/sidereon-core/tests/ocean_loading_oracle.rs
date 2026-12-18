#![cfg(sidereon_repo_tests)]

#[path = "common/rtklib_provenance.rs"]
mod rtklib_provenance;

use serde_json::Value;
use sidereon_core::astro::time::civil::j2000_seconds;
use sidereon_core::ephemeris::Sp3;
use sidereon_core::ppp_corrections::{
    self, CivilDateTime, PoleTideOptions, PppCorrectionEpoch, PppCorrectionsOptions,
};
use sidereon_core::tides::{
    ocean_tide_loading, ocean_tide_loading_arg2, ocean_tide_loading_rtklib,
    parse_ocean_loading_blq_block, station_displacement_ecef_m, OceanLoadingBlq,
    StationDisplacementEpoch, StationDisplacementOptions, StationDisplacementPosition, TideError,
    TideInputErrorKind,
};

#[test]
fn hardisp_scales_large_m2_admittance() {
    let mut coefficients = OceanLoadingBlq {
        amplitude_m: [[0.0; 11]; 3],
        phase_deg: [[0.0; 11]; 3],
    };
    coefficients.amplitude_m[0][0] = 1e200;
    let displacement =
        ocean_tide_loading_rtklib(&[6378137.0, 0.0, 0.0], 2026, 5, 13, 0.5, &coefficients).unwrap();
    assert_eq!(
        displacement.map(f64::to_bits),
        [0xe953_81d7_0f59_23ed, 0, 0]
    );
}

#[test]
fn ocean_loading_matches_rtklib_tidedisp() {
    let station =
        parse_ocean_loading_blq_block(include_str!("fixtures/zim2_ocean_loading.blq")).unwrap();
    let document: Value =
        serde_json::from_str(include_str!("fixtures/rtklib_ocean_loading.json")).unwrap();
    rtklib_provenance::assert_provenance(
        &document,
        "75a2e56275485b21a67bd35bc94bbeb8936e1a74",
        "fixtures-generators/generate_rtklib_dops_and_ocean_loading.sh",
        false,
    );
    let bits = |field: &Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    let receiver =
        core::array::from_fn(|i| f64::from_bits(bits(&document["receiver_ecef_m_bits"][i])));
    let position = StationDisplacementPosition::from_ecef_m(receiver).unwrap();
    let sp3 = Sp3::parse(include_bytes!(
        "fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
    ))
    .unwrap();
    let mut station_options = StationDisplacementOptions::default();
    station_options.solid_earth_tide = false;
    station_options.ocean_loading = Some(&station.coefficients);
    let mut ppp_options = PppCorrectionsOptions::new();
    ppp_options.ocean_loading = Some(station.coefficients);
    for case in document["cases"].as_array().unwrap() {
        let [year, month, day] = core::array::from_fn(|i| case["date"][i].as_i64().unwrap() as i32);
        let hour = case["hour"].as_u64().unwrap() as u8;
        let minute = case["minute"].as_u64().unwrap() as u8;
        let second = f64::from_bits(bits(&case["second_bits"]));
        let expected = core::array::from_fn(|i| bits(&case["displacement_ecef_m_bits"][i]));
        if second == 0.0 {
            let fractional_hour = f64::from(hour) + f64::from(minute) / 60.0;
            let displacement = ocean_tide_loading_rtklib(
                &receiver,
                year,
                month,
                day,
                fractional_hour,
                &station.coefficients,
            );
            if year <= 2099 {
                assert_eq!(displacement.unwrap().map(f64::to_bits), expected, "{case}");
            } else {
                assert_eq!(
                    displacement,
                    Err(TideError::InvalidInput {
                        field: "year",
                        kind: TideInputErrorKind::OutOfRange,
                    })
                );
            }

            let default = ocean_tide_loading(
                &receiver,
                year,
                month,
                day,
                fractional_hour,
                &station.coefficients,
            )
            .unwrap();
            assert_eq!(default.map(f64::to_bits), expected, "{case}");
        }

        let mut epoch =
            StationDisplacementEpoch::from_utc(year, month as u8, day as u8, hour, minute, second);
        let mut station_options = station_options;
        let mut ppp_options = ppp_options.clone();
        if second == 60.0_f64.next_down() {
            epoch = epoch.with_polar_motion_arcsec(0.0, 0.0);
            station_options.solid_earth_tide = true;
            station_options.pole_tide = true;
            ppp_options.solid_earth_tide = true;
            ppp_options.pole_tide = Some(PoleTideOptions::new(0.0, 0.0));
        }
        let station = station_displacement_ecef_m(position, epoch, station_options).unwrap();
        assert_eq!(
            station.ocean_loading_ecef_m.unwrap().map(f64::to_bits),
            expected,
            "{case}"
        );

        let ppp_epoch = PppCorrectionEpoch {
            epoch: CivilDateTime {
                year,
                month: month as u8,
                day: day as u8,
                hour,
                minute,
                second,
            },
            t_rx_j2000_s: j2000_seconds(
                year,
                month,
                day,
                i32::from(hour),
                i32::from(minute),
                second,
            ),
            observations: Vec::new(),
        };
        let ppp = ppp_corrections::build(&sp3, &[ppp_epoch], receiver, &ppp_options).unwrap();
        assert_eq!(
            ppp.ocean_loading[0].vector_m.map(f64::to_bits),
            expected,
            "{case}"
        );
    }
}

#[test]
fn ocean_loading_keeps_hardisp_across_rtklib_calendar_limits() {
    // RTKLIB's epoch2time accepts 1970 through 2099. The default keeps the
    // HARDISP arithmetic on both sides of those limits. 1970-01-01T00:00:00,
    // 2099-12-31T23:59:59 and 2100-01-01T00:00:00 are RTKLIB's own bits; the
    // generator reaches 2100 by adding one second to the last second of 2099.
    // RTKLIB cannot represent 1969-12-31T23:59:59, so that instant is a
    // regression lock on the same arithmetic.
    const BEFORE_1970_REGRESSION_LOCK: [u64; 3] = [
        0x3f1d_6448_967a_330e,
        0x3f48_7151_6611_6410,
        0x3f34_c58f_e4d7_149d,
    ];
    let station =
        parse_ocean_loading_blq_block(include_str!("fixtures/zim2_ocean_loading.blq")).unwrap();
    let document: Value =
        serde_json::from_str(include_str!("fixtures/rtklib_ocean_loading.json")).unwrap();
    let bits = |field: &Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    let receiver =
        core::array::from_fn(|i| f64::from_bits(bits(&document["receiver_ecef_m_bits"][i])));
    let position = StationDisplacementPosition::from_ecef_m(receiver).unwrap();
    let mut station_options = StationDisplacementOptions::default();
    station_options.solid_earth_tide = false;
    station_options.ocean_loading = Some(&station.coefficients);
    let rtklib = |date: [i32; 3], hour: u8, minute: u8, second: f64| {
        let case = document["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|case| {
                (0..3).all(|i| case["date"][i].as_i64() == Some(i64::from(date[i])))
                    && case["hour"].as_u64() == Some(u64::from(hour))
                    && case["minute"].as_u64() == Some(u64::from(minute))
                    && bits(&case["second_bits"]) == second.to_bits()
            })
            .expect("RTKLIB case");
        core::array::from_fn(|i| bits(&case["displacement_ecef_m_bits"][i]))
    };

    for (date, hour, minute, second) in [
        ([1969, 12, 31], 23, 59, 59.0),
        ([1970, 1, 1], 0, 0, 0.0),
        ([2099, 12, 31], 23, 59, 59.0),
        ([2100, 1, 1], 0, 0, 0.0),
    ] {
        let expected = if date[0] < 1970 {
            BEFORE_1970_REGRESSION_LOCK
        } else {
            rtklib(date, hour, minute, second)
        };
        let [year, month, day] = date;
        let seconds = f64::from(hour) * 3600.0 + f64::from(minute) * 60.0 + second;
        let fractional_hour = seconds / 3600.0;
        // The hour converts back to the same whole second, so both entry
        // points evaluate the same instant.
        assert_eq!(fractional_hour * 3600.0, seconds);
        let displacement = ocean_tide_loading(
            &receiver,
            year,
            month,
            day,
            fractional_hour,
            &station.coefficients,
        )
        .unwrap();
        assert_eq!(
            displacement.map(f64::to_bits),
            expected,
            "{date:?} {hour}:{minute}:{second}: {:#018x?}",
            displacement.map(f64::to_bits),
        );

        let epoch =
            StationDisplacementEpoch::from_utc(year, month as u8, day as u8, hour, minute, second);
        let total = station_displacement_ecef_m(position, epoch, station_options).unwrap();
        assert_eq!(
            total.ocean_loading_ecef_m.unwrap().map(f64::to_bits),
            expected
        );
        assert_eq!(total.ecef_m.map(f64::to_bits), expected);
    }
}

#[test]
fn arg2_keeps_its_values_within_the_hardisp_model_difference() {
    // ARG2, the model `ocean_tide_loading` evaluated in 4.3.0, omits HARDISP's
    // nodal modulation and minor constituents, and RTKLIB does not evaluate
    // it. Its displacement stays within 0.7 mm of RTKLIB's HARDISP on these
    // epochs, and the exact bits are a regression lock.
    const REGRESSION_LOCKS: [(f64, [u64; 3]); 4] = [
        (
            0.5,
            [
                0xbf73_5b58_d1c3_01ec,
                0xbf6b_91eb_87ea_c700,
                0xbf73_da58_6218_c8e0,
            ],
        ),
        (
            6.0,
            [
                0x3f72_8cc6_0c91_325a,
                0x3f6c_298c_4786_a6ab,
                0x3f76_9fa5_b579_94c3,
            ],
        ),
        (
            12.5,
            [
                0xbf6b_1829_d886_ba5e,
                0xbf68_66ee_d277_d31b,
                0xbf6f_9c07_cc3b_7c6d,
            ],
        ),
        (
            18.0,
            [
                0x3f68_21f2_2a02_7d85,
                0x3f69_491e_576d_8eb3,
                0x3f6a_d25c_50a0_796d,
            ],
        ),
    ];
    let station =
        parse_ocean_loading_blq_block(include_str!("fixtures/zim2_ocean_loading.blq")).unwrap();
    let document: Value =
        serde_json::from_str(include_str!("fixtures/rtklib_ocean_loading.json")).unwrap();
    let bits = |field: &Value| u64::from_str_radix(field.as_str().unwrap(), 16).unwrap();
    let receiver =
        core::array::from_fn(|i| f64::from_bits(bits(&document["receiver_ecef_m_bits"][i])));
    let cases: Vec<_> = document["cases"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|case| {
            case["date"] == serde_json::json!([2026, 5, 13]) && bits(&case["second_bits"]) == 0
        })
        .collect();
    assert_eq!(cases.len(), REGRESSION_LOCKS.len());
    for (case, (hour, lock)) in cases.into_iter().zip(REGRESSION_LOCKS) {
        let fractional_hour =
            case["hour"].as_f64().unwrap() + case["minute"].as_f64().unwrap() / 60.0;
        assert_eq!(fractional_hour, hour);
        let arg2 =
            ocean_tide_loading_arg2(&receiver, 2026, 5, 13, hour, &station.coefficients).unwrap();
        let hardisp: [f64; 3] =
            core::array::from_fn(|i| f64::from_bits(bits(&case["displacement_ecef_m_bits"][i])));
        #[allow(clippy::disallowed_methods)] // literal exponent
        let difference = arg2
            .into_iter()
            .zip(hardisp)
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(difference < 7.0e-4, "UTC hour {hour}: {difference:e} m");
        assert_eq!(
            arg2.map(f64::to_bits),
            lock,
            "UTC hour {hour}: {:#018x?}",
            arg2.map(f64::to_bits)
        );
    }
}
