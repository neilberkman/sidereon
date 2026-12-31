#![no_main]

mod compute_common;

use arbitrary::Arbitrary;
use compute_common::{assert_all_finite, assert_ok_finite_or_err};
use libfuzzer_sys::fuzz_target;
use sidereon_core::astro::time::ValidityMode;
use sidereon_core::tides::{
    ocean_tide_loading, ocean_tide_loading_arg2, ocean_tide_loading_rtklib,
    parse_ocean_loading_blq_block, parse_ocean_loading_blq_blocks, solid_earth_pole_tide,
    solid_earth_tide, solid_earth_tide_with_constants, station_displacement_ecef_m,
    station_displacement_ecef_m_batch, station_displacement_ecef_m_with_validity,
    write_ocean_loading_blq_blocks, BlqParseErrorKind, OceanLoadingBlq, StationDisplacement,
    StationDisplacementEpoch, StationDisplacementOptions, StationDisplacementPosition,
    StationTideConstants, TideError,
};
use sidereon_core::Wgs84Geodetic;

#[derive(Debug, Arbitrary)]
struct Input<'a> {
    station: [f64; 3],
    year: i16,
    month: u8,
    day: u8,
    hour: f64,
    amplitude_m: [[f64; 11]; 3],
    phase_deg: [[f64; 11]; 3],
    sun: [f64; 3],
    moon: [f64; 3],
    pole_arcsec: [f64; 2],
    second: f64,
    minute: u8,
    controls: u8,
    blq_text: &'a [u8],
}

struct Case {
    station: [f64; 3],
    date: [i32; 3],
    hour: f64,
    blq: OceanLoadingBlq,
    sun: [f64; 3],
    moon: [f64; 3],
    pole_arcsec: [f64; 2],
}

fn bits(v: [f64; 3]) -> [u64; 3] {
    v.map(f64::to_bits)
}

/// `v` with the given length, or the X axis where its direction is undefined.
fn with_length(v: [f64; 3], length: f64) -> [f64; 3] {
    let largest = v.iter().fold(0.0_f64, |m, x| m.max(x.abs()));
    let unit = v.map(|x| x / largest);
    let norm = unit.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm.is_finite() && norm > 0.0 {
        unit.map(|x| x / norm * length)
    } else {
        [length, 0.0, 0.0]
    }
}

/// Every evaluator at one epoch; returns the solid Earth tide.
fn check_evaluators(case: &Case) -> Option<[f64; 3]> {
    let Case {
        station,
        date: [year, month, day],
        hour,
        blq,
        sun,
        moon,
        pole_arcsec: [xp, yp],
    } = case;
    let (year, month, day, hour) = (*year, *month, *day, *hour);
    let hardisp = ocean_tide_loading(station, year, month, day, hour, blq);
    let rtklib = ocean_tide_loading_rtklib(station, year, month, day, hour, blq);
    if (1970..=2099).contains(&year) {
        // Both evaluate the same model with the same arithmetic there.
        assert_eq!(
            hardisp.as_ref().map(|&v| bits(v)).ok(),
            rtklib.as_ref().map(|&v| bits(v)).ok()
        );
    } else {
        assert!(rtklib.is_err());
    }
    assert_ok_finite_or_err("ocean_tide_loading", hardisp);
    assert_ok_finite_or_err("ocean_tide_loading_rtklib", rtklib);
    assert_ok_finite_or_err(
        "ocean_tide_loading_arg2",
        ocean_tide_loading_arg2(station, year, month, day, hour, blq),
    );
    assert_ok_finite_or_err(
        "solid_earth_pole_tide",
        solid_earth_pole_tide(station, year, month, day, hour, *xp, *yp),
    );
    let solid = solid_earth_tide(station, year, month, day, hour, sun, moon);
    let conventions = solid_earth_tide_with_constants(
        station,
        year,
        month,
        day,
        hour,
        sun,
        moon,
        StationTideConstants::Conventions,
    );
    assert_eq!(
        solid.as_ref().map(|&v| bits(v)).ok(),
        conventions.map(bits).ok()
    );
    assert_ok_finite_or_err(
        "solid_earth_tide_with_constants",
        solid_earth_tide_with_constants(
            station,
            year,
            month,
            day,
            hour,
            sun,
            moon,
            StationTideConstants::IersRoutine,
        ),
    );
    let solid = solid.ok();
    if let Some(solid) = solid {
        assert_all_finite("solid_earth_tide", solid);
    }
    solid
}

fn displacement_values(value: &StationDisplacement) -> Vec<f64> {
    [
        Some(value.ecef_m),
        value.solid_earth_tide_ecef_m,
        value.pole_tide_ecef_m,
        value.ocean_loading_ecef_m,
    ]
    .into_iter()
    .flatten()
    .flatten()
    .collect()
}

fn check_station_displacement(
    input: &Input<'_>,
    position: StationDisplacementPosition,
    epoch: StationDisplacementEpoch,
    blq: &OceanLoadingBlq,
) {
    let constants = if input.controls & 8 == 0 {
        StationTideConstants::Conventions
    } else {
        StationTideConstants::IersRoutine
    };
    let options = StationDisplacementOptions::default()
        .with_solid_earth_tide(input.controls & 1 == 0)
        .with_pole_tide(input.controls & 2 != 0)
        .with_ocean_loading((input.controls & 4 != 0).then_some(blq))
        .with_solid_earth_tide_constants(constants);
    let strict = station_displacement_ecef_m(position, epoch, options);
    let permissive = station_displacement_ecef_m_with_validity(
        position,
        epoch,
        options,
        ValidityMode::Permissive,
    );
    if let Ok(value) = &strict {
        assert_all_finite("station_displacement_ecef_m", displacement_values(value));
        assert_eq!(
            value.solid_earth_tide_ecef_m.is_some(),
            options.solid_earth_tide
        );
        assert_eq!(value.pole_tide_ecef_m.is_some(), options.pole_tide);
        assert_eq!(
            value.ocean_loading_ecef_m.is_some(),
            options.ocean_loading.is_some()
        );
        let permissive = permissive
            .as_ref()
            .expect("permissive accepts strict epochs");
        assert!(permissive.degraded.is_none());
        assert_eq!(&permissive.value, value);
    }
    if let Ok(value) = &permissive {
        assert_all_finite(
            "station_displacement_ecef_m_with_validity",
            displacement_values(&value.value),
        );
    }
    let batch = station_displacement_ecef_m_batch(position, &[epoch, epoch], options);
    assert_eq!(batch, [strict.clone(), strict]);
}

/// Blocks that parse are written, and read back equal. Text of comments alone
/// has no block.
fn check_blq_text(text: &str) -> Option<OceanLoadingBlq> {
    let blocks = parse_ocean_loading_blq_blocks(text).ok()?;
    if blocks.is_empty() {
        assert_eq!(
            parse_ocean_loading_blq_block(text),
            Err(TideError::BlqParse {
                line: 0,
                kind: BlqParseErrorKind::Empty,
            })
        );
        return None;
    }
    let written = write_ocean_loading_blq_blocks(&blocks).expect("parsed blocks are written");
    assert_eq!(
        parse_ocean_loading_blq_blocks(&written).as_ref(),
        Ok(&blocks)
    );
    let single = parse_ocean_loading_blq_block(text);
    assert_eq!(single.is_ok(), blocks.len() == 1);
    for block in &blocks {
        let values = block.coefficients;
        assert_all_finite("BLQ amplitudes", values.amplitude_m.into_iter().flatten());
        assert_all_finite("BLQ phases", values.phase_deg.into_iter().flatten());
        let written = block.to_blq_block().expect("a parsed block is written");
        assert_eq!(parse_ocean_loading_blq_block(&written).as_ref(), Ok(block));
    }
    Some(blocks[0].coefficients)
}

fuzz_target!(|input: Input| {
    let parsed = std::str::from_utf8(input.blq_text)
        .ok()
        .and_then(check_blq_text);
    let raw_blq = OceanLoadingBlq {
        amplitude_m: input.amplitude_m,
        phase_deg: input.phase_deg,
    };
    check_evaluators(&Case {
        station: input.station,
        date: [
            i32::from(input.year),
            i32::from(input.month),
            i32::from(input.day),
        ],
        hour: input.hour,
        blq: raw_blq,
        sun: input.sun,
        moon: input.moon,
        pole_arcsec: input.pole_arcsec,
    });

    let bounded = OceanLoadingBlq {
        amplitude_m: input.amplitude_m.map(|row| row.map(|x| x % 0.5)),
        phase_deg: input.phase_deg.map(|row| row.map(|x| x % 360.0)),
    };
    let date = [
        1970 + i32::from(input.year).rem_euclid(130),
        1 + i32::from(input.month) % 12,
        1 + i32::from(input.day) % 28,
    ];
    let solid = check_evaluators(&Case {
        station: [4.1e6, 5.0e5, 4.8e6],
        date,
        hour: input.hour.abs() % 24.0,
        blq: parsed.unwrap_or(bounded),
        sun: with_length(input.sun, 1.496e11),
        moon: with_length(input.moon, 3.844e8),
        pole_arcsec: input.pole_arcsec.map(|x| x % 1.0),
    });
    if let Some(solid) = solid {
        // The degree 2 and 3 tides of Sun and Moon stay below half a metre
        // at the mean distances.
        let length = solid.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(length < 0.5, "solid Earth tide of {length} m");
    }

    let raw_epoch = StationDisplacementEpoch::from_utc(
        i32::from(input.year),
        input.month,
        input.day,
        input.minute / 10,
        input.minute,
        input.second,
    );
    let epoch = StationDisplacementEpoch::from_utc(
        date[0],
        date[1] as u8,
        date[2] as u8,
        input.minute % 24,
        input.minute % 60,
        input.second.abs() % 60.0,
    );
    let [xp, yp] = input.pole_arcsec;
    let with_pole = |epoch: StationDisplacementEpoch| {
        if input.controls & 16 == 0 {
            epoch.with_polar_motion_arcsec(xp, yp)
        } else {
            epoch
        }
    };
    let mut positions = Vec::new();
    positions.extend(StationDisplacementPosition::from_ecef_m(input.station));
    positions.extend(StationDisplacementPosition::from_ecef_m([
        4.1e6, 5.0e5, 4.8e6,
    ]));
    if let Ok(geodetic) = Wgs84Geodetic::new(input.station[0], input.station[1], input.station[2]) {
        positions.push(geodetic.into());
    }
    for position in positions {
        for (epoch, blq) in [(raw_epoch, &raw_blq), (epoch, &raw_blq), (epoch, &bounded)] {
            check_station_displacement(&input, position, with_pole(epoch), blq);
        }
    }
});
