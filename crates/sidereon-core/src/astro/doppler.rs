//! Doppler and range-rate computations for satellite-ground links.
//!
//! Positive range rate means the satellite is receding from the station.
//! Positive Doppler ratio means the transmitter is approaching the station.
//! The range rate follows Skyfield 1.54's `frame_latlon_and_rates(topos)`.
//! The station's position and velocity are subtracted in GCRS. Both relative
//! vectors then rotate into the station's north, east and up axes, where
//! the frame rate contributes to the velocity before the radial projection.

use crate::astro::constants::{astro::AU_KM, time::SECONDS_PER_DAY, units::M_PER_KM};
use crate::astro::frames::transforms::{
    gcrs_to_itrs_matrix, mat3_vec3_mul_unchecked, non_finite, validate_geodetic_degrees_km,
    validate_vec3, FrameTransformError, GeodeticStationKm, Topos,
};
use crate::astro::math::dyadic::{scale_exact, sqrt_ratio, BINARY64_SHIFT};
use crate::astro::math::vec3::{dot3, norm3, sub3};
use crate::astro::time::scales::TimeScales;
use crate::constants::C_M_S;
use crate::validate;
use num_bigint::{BigInt, Sign};

/// Speed of light in km/s.
const C_KM_S: f64 = C_M_S / M_PER_KM;
const KM_S_PER_AU_DAY: f64 = AU_KM / SECONDS_PER_DAY;

/// Range-rate and Doppler shift result for a carrier frequency.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DopplerShift {
    /// Range rate in km/s; positive means receding from the station.
    pub range_rate_km_s: f64,
    /// Doppler shift in Hz; positive means a frequency increase.
    pub doppler_hz: f64,
    /// Dimensionless Doppler ratio; positive means approaching the station.
    pub doppler_ratio: f64,
}

/// Error while computing Doppler shift.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DopplerError {
    /// A frame transformation failed.
    #[error("doppler frame transform failed: {0}")]
    FrameTransform(#[from] FrameTransformError),
}

/// Compute range rate and dimensionless Doppler ratio from a GCRS state.
///
/// Position is in km, velocity is in km/s, station latitude/longitude are in
/// degrees, and station altitude is in km. Positive range rate means receding;
/// positive Doppler ratio means approaching. A target coincident with the
/// station has no radial direction and returns an error.
pub fn range_rate_and_ratio(
    gcrs_position_km: [f64; 3],
    gcrs_velocity_km_s: [f64; 3],
    station_lat_deg: f64,
    station_lon_deg: f64,
    station_alt_km: f64,
    ts: &TimeScales,
) -> Result<(f64, f64), DopplerError> {
    let itrs = gcrs_to_itrs_matrix(ts)?;
    validate_vec3("vector", &gcrs_position_km)?;
    validate_vec3("vector", &gcrs_velocity_km_s)?;
    validate_geodetic_degrees_km(station_lat_deg, station_lon_deg, station_alt_km)?;
    let topos = Topos::new(&GeodeticStationKm {
        latitude_deg: station_lat_deg,
        longitude_deg: station_lon_deg,
        altitude_km: station_alt_km,
    });
    let (site, site_velocity) = topos.gcrs_state(&itrs);
    if gcrs_position_km == site.map(|x| x * AU_KM) {
        return Err(FrameTransformError::InvalidInput {
            field: "topocentric",
            reason: "coincident station and target",
        }
        .into());
    }

    // Skyfield's Distance(km=...) and Velocity(km_per_s=...) conversions.
    let offset = sub3(gcrs_position_km.map(|x| x / AU_KM), site);
    let velocity = sub3(
        gcrs_velocity_km_s.map(|v| v * SECONDS_PER_DAY / AU_KM),
        site_velocity,
    );
    let rotation = topos.rotation_at(&itrs);
    let r = mat3_vec3_mul_unchecked(&rotation, &offset);
    let v = mat3_vec3_mul_unchecked(&rotation, &velocity);
    let transport = mat3_vec3_mul_unchecked(&topos.rate_matrix(), &r);
    // A velocity can overflow in the conversion to AU per day.
    let local_velocity = core::array::from_fn(|i| v[i] + transport[i]);

    let distance = norm3(r);
    // Skyfield's sum starts at positive zero, including for a zero rate.
    let radial = (dot3(r, local_velocity) + 0.0) / distance;
    let mut rate = radial * KM_S_PER_AU_DAY;
    if !distance.is_finite() || !rate.is_finite() {
        // If the length or projection is undefined at the AU scale, project
        // in GCRS. The frame-rate term is perpendicular to the line of sight.
        rate = recover_range_rate(gcrs_position_km, gcrs_velocity_km_s, site, site_velocity)
            .ok_or(FrameTransformError::InvalidInput {
                field: "topocentric",
                reason: "undefined radial direction",
            })?;
    }
    validate::finite(rate, "range_rate_km_s").map_err(non_finite)?;
    Ok((rate, -rate / C_KM_S))
}

fn recover_range_rate(
    position_km: [f64; 3],
    velocity_km_s: [f64; 3],
    site_au: [f64; 3],
    site_au_day: [f64; 3],
) -> Option<f64> {
    // Keep both differences in units of 2^-2148 so even the station
    // contributions survive cancellation of the satellite products.
    let integer = |x| scale_exact(BigInt::from(1), x);
    let mut dot = BigInt::ZERO;
    let mut length_sq = BigInt::ZERO;
    for i in 0..3 {
        let r = (integer(position_km[i])? << BINARY64_SHIFT)
            - scale_exact(integer(site_au[i])?, AU_KM)?;
        let v = (integer(velocity_km_s[i])? << BINARY64_SHIFT)
            - scale_exact(integer(site_au_day[i])?, KM_S_PER_AU_DAY)?;
        length_sq += &r * &r;
        dot += r * v;
    }
    if length_sq == BigInt::ZERO {
        return None;
    }

    // dot² / length_sq has units of 2^-4296. Express it in 2^-2148
    // units for the single binary64 conversion, including at MAX.
    let denominator = length_sq.magnitude() << (2 * BINARY64_SHIFT);
    let speed = sqrt_ratio(&dot.magnitude().pow(2), &denominator);
    Some(if dot.sign() == Sign::Minus {
        -speed
    } else {
        speed
    })
}

/// Compute range rate, Doppler ratio, and carrier Doppler shift.
///
/// The carrier Doppler shift is `frequency_hz` multiplied by the Doppler
/// ratio. The frequency and the resulting shift must be finite.
pub fn doppler_shift(
    gcrs_position_km: [f64; 3],
    gcrs_velocity_km_s: [f64; 3],
    station_lat_deg: f64,
    station_lon_deg: f64,
    station_alt_km: f64,
    ts: &TimeScales,
    frequency_hz: f64,
) -> Result<DopplerShift, DopplerError> {
    let (range_rate_km_s, doppler_ratio) = range_rate_and_ratio(
        gcrs_position_km,
        gcrs_velocity_km_s,
        station_lat_deg,
        station_lon_deg,
        station_alt_km,
        ts,
    )?;

    validate::finite(frequency_hz, "frequency_hz").map_err(non_finite)?;
    let doppler_hz = doppler_ratio * frequency_hz;
    validate::finite(doppler_hz, "doppler_hz").map_err(non_finite)?;
    Ok(DopplerShift {
        range_rate_km_s,
        doppler_hz,
        doppler_ratio,
    })
}

#[cfg(test)]
mod tests {
    #![allow(clippy::excessive_precision)]

    use super::*;
    use crate::astro::frames::transforms::{gcrs_to_itrs_matrix, geodetic_to_itrs, mat3_vec3_mul};

    const GCRS_POSITION_KM: [f64; 3] = [
        3700.211211203995390,
        2015.912218120605530,
        5309.513078070447591,
    ];
    const GCRS_VELOCITY_KM_S: [f64; 3] =
        [-3.398428894395407, 6.869656830559572, -0.239850181126689];
    const STATION_LAT_DEG: f64 = 40.0;
    const STATION_LON_DEG: f64 = -74.0;
    const STATION_ALT_KM: f64 = 0.0;
    const FREQUENCY_HZ: f64 = 437.0e6;

    fn fixed_time_scales() -> TimeScales {
        TimeScales::from_utc(2018, 7, 4, 0, 0, 0.0).expect("valid UTC instant")
    }

    #[test]
    fn numerical_derivative_oracle() {
        let stn =
            geodetic_to_itrs(STATION_LAT_DEG, STATION_LON_DEG, STATION_ALT_KM).expect("station");

        let range_at = |t_off: f64| {
            let ts =
                TimeScales::from_utc(2018, 7, 4, 0, 0, 30.0 + t_off).expect("valid UTC instant");
            let r = gcrs_to_itrs_matrix(&ts).expect("valid frame transform");
            let pos_gcrs = [
                GCRS_POSITION_KM[0] + GCRS_VELOCITY_KM_S[0] * t_off,
                GCRS_POSITION_KM[1] + GCRS_VELOCITY_KM_S[1] * t_off,
                GCRS_POSITION_KM[2] + GCRS_VELOCITY_KM_S[2] * t_off,
            ];
            let p = mat3_vec3_mul(&r, &pos_gcrs).expect("matrix-vector multiply");
            let d = [p[0] - stn.0, p[1] - stn.1, p[2] - stn.2];
            (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt()
        };

        let h = 0.01;
        let numerical = (range_at(h) - range_at(-h)) / (2.0 * h);

        let ts = TimeScales::from_utc(2018, 7, 4, 0, 0, 30.0).expect("valid UTC instant");
        let (analytic_range_rate, _) = range_rate_and_ratio(
            GCRS_POSITION_KM,
            GCRS_VELOCITY_KM_S,
            STATION_LAT_DEG,
            STATION_LON_DEG,
            STATION_ALT_KM,
            &ts,
        )
        .expect("valid Doppler computation");

        // Skyfield 1.54 pins this state in skyfield_topocentric_doppler.
        // A +omega x r transport sign would fail this by roughly 4.5e-3 km/s.
        assert!((analytic_range_rate - numerical).abs() < 1.0e-6);
    }

    #[test]
    fn consistent_with_oracle_gated_gnss_range_rate() {
        use crate::astro::constants::models::pz90::OMEGA_E_RAD_S;
        use crate::precise_positioning::velocity::{
            predict_range_rate_m_s, ReceiverVelocityState, VelocityObservation,
        };
        use crate::{GnssSatelliteId, GnssSystem};

        let ts = TimeScales::from_utc(2018, 7, 4, 0, 0, 30.0).expect("valid UTC instant");
        let r = gcrs_to_itrs_matrix(&ts).expect("valid frame transform");
        let pos_ecef = mat3_vec3_mul(&r, &GCRS_POSITION_KM).expect("matrix-vector multiply");
        let vel_rot = mat3_vec3_mul(&r, &GCRS_VELOCITY_KM_S).expect("matrix-vector multiply");
        let vel_ecef = [
            vel_rot[0] + OMEGA_E_RAD_S * pos_ecef[1],
            vel_rot[1] - OMEGA_E_RAD_S * pos_ecef[0],
            vel_rot[2],
        ];
        let stn =
            geodetic_to_itrs(STATION_LAT_DEG, STATION_LON_DEG, STATION_ALT_KM).expect("station");

        let obs = VelocityObservation {
            sat: GnssSatelliteId::new(GnssSystem::Gps, 1).expect("valid satellite id"),
            satellite_position_m: pos_ecef.map(|x| x * M_PER_KM),
            satellite_velocity_m_s: vel_ecef.map(|x| x * M_PER_KM),
            measured_range_rate_m_s: 0.0,
            sigma_m_s: 1.0,
            satellite_clock_drift_m_s: 0.0,
        };
        let receiver = ReceiverVelocityState {
            position_m: [stn.0, stn.1, stn.2].map(|x| x * M_PER_KM),
            velocity_m_s: [0.0; 3],
            clock_drift_m_s: 0.0,
        };
        let pred = predict_range_rate_m_s(&obs, receiver).expect("nonzero line of sight");

        let (rr, _) = range_rate_and_ratio(
            GCRS_POSITION_KM,
            GCRS_VELOCITY_KM_S,
            STATION_LAT_DEG,
            STATION_LON_DEG,
            STATION_ALT_KM,
            &ts,
        )
        .expect("valid Doppler computation");

        // Skyfield 1.54 pins this state in skyfield_topocentric_doppler.
        assert!((rr - pred.range_rate_m_s / M_PER_KM).abs() < 1.0e-12);
    }

    #[test]
    #[cfg(sidereon_repo_tests)]
    fn skyfield_topocentric_doppler() {
        use crate::astro::passes::UtcInstant;
        use serde_json::Value;

        fn bits(value: &Value) -> u64 {
            u64::from_str_radix(value.as_str().unwrap(), 16).unwrap()
        }

        let fixture: Value =
            serde_json::from_str(include_str!("../../tests/fixtures/skyfield_events.json"))
                .unwrap();
        let rows = fixture["doppler"].as_array().unwrap();
        assert!(!rows.is_empty());
        for row in rows {
            let us = row["unix_us"].as_i64().unwrap();
            let ts = UtcInstant::from_unix_microseconds(us)
                .try_time_scales()
                .unwrap();
            let vector = |key: &str| core::array::from_fn(|i| f64::from_bits(bits(&row[key][i])));
            let position = vector("position_km");
            let velocity = vector("velocity_km_s");
            let [lat, lon, alt] = vector("station_deg_deg_km");
            let frequency = f64::from_bits(bits(&row["frequency_hz"]));
            let (rate, ratio) =
                range_rate_and_ratio(position, velocity, lat, lon, alt, &ts).unwrap();
            let shift = doppler_shift(position, velocity, lat, lon, alt, &ts, frequency).unwrap();

            assert_eq!(rate.to_bits(), bits(&row["range_rate_km_s"]), "{us}");
            assert_eq!(ratio.to_bits(), bits(&row["doppler_ratio"]), "{us}");
            assert_eq!(shift.range_rate_km_s.to_bits(), rate.to_bits(), "{us}");
            assert_eq!(shift.doppler_ratio.to_bits(), ratio.to_bits(), "{us}");
            assert_eq!(shift.doppler_hz.to_bits(), bits(&row["doppler_hz"]), "{us}");
        }
    }

    #[test]
    fn range_rate_at_zero_and_extreme_separations() {
        let ts = fixed_time_scales();
        let height = -crate::astro::constants::earth::WGS84_A_M / M_PER_KM;
        let evaluate =
            |x| range_rate_and_ratio([x, 0.0, 0.0], [-2.0, 1.0, 0.0], 0.0, 0.0, height, &ts);
        assert!(matches!(
            evaluate(0.0),
            Err(DopplerError::FrameTransform(
                FrameTransformError::InvalidInput {
                    field: "topocentric",
                    ..
                }
            ))
        ));
        // The station is at the origin. The line of sight is exactly +X,
        // even when the squared distance in AU vanishes or overflows.
        for x in [f64::from_bits(1), 1e-200, 1e200, f64::MAX] {
            assert_eq!(evaluate(x).unwrap().0.to_bits(), (-2.0_f64).to_bits());
        }
        // Only the X component contributes, even for a large transverse speed.
        let (rate, _) = range_rate_and_ratio(
            [1.0, 0.0, 0.0],
            [1e-200, f64::MAX, 0.0],
            0.0,
            0.0,
            height,
            &ts,
        )
        .unwrap();
        assert_eq!(rate.to_bits(), 1e-200_f64.to_bits());
        // [2, 2, 1] has length 3 and its dot product with [1, 1, -1] is 3.
        let (rate, _) = range_rate_and_ratio(
            [2.0, 2.0, 1.0],
            [f64::MAX, f64::MAX, -f64::MAX],
            0.0,
            0.0,
            height,
            &ts,
        )
        .unwrap();
        assert_eq!(rate.to_bits(), f64::MAX.to_bits());
        // The direction [1, 2, 2] / 3 projects the smallest negative
        // subnormal to opposite sides of the midpoint next to zero.
        let tiny = -f64::from_bits(1);
        for (v, expected) in [([tiny, 0.0, 0.0], -0.0), ([0.0, tiny, 0.0], tiny)] {
            let (rate, _) =
                range_rate_and_ratio([1e200, 2e200, 2e200], v, 0.0, 0.0, height, &ts).unwrap();
            assert_eq!(rate.to_bits(), expected.to_bits());
        }
    }

    #[test]
    fn recovery_retains_station_terms_after_cancellation() {
        // The satellite's own dot product vanishes. Regression lock for
        // (p - s) · (v - u) / |p - s| with Skyfield's GCRS station (s, u)
        // and 460 decimal digits in mpmath.
        let position = [1e200, 1e200, 0.0];
        let velocity = [1e200, -1e200, 0.0];
        let ts = fixed_time_scales();
        let (rate, ratio) = range_rate_and_ratio(position, velocity, 0.0, 0.0, 0.0, &ts).unwrap();
        assert_eq!(rate.to_bits(), 0xc0b4_d499_4d86_37db);
        assert_eq!(ratio.to_bits(), 0x3f92_36eb_fb91_934c);
        let shift = doppler_shift(position, velocity, 0.0, 0.0, 0.0, &ts, FREQUENCY_HZ).unwrap();
        assert_eq!(shift.range_rate_km_s.to_bits(), rate.to_bits());
        assert_eq!(shift.doppler_hz.to_bits(), (ratio * FREQUENCY_HZ).to_bits());
    }

    #[test]
    fn recovery_at_the_binary64_limit() {
        let ts = fixed_time_scales();
        let height = -crate::astro::constants::earth::WGS84_A_M / M_PER_KM;
        // At the origin the projection is (MAX + y) / sqrt(3). Regression
        // lock at 0.09921 ULP below MAX, with two more ULP in y putting
        // the rate above the overflow midpoint.
        let y = 0x7fe7_6cf5_d0b0_9954;
        let velocity = |bits| [f64::MAX, f64::from_bits(bits), 0.0];
        let (rate, ratio) =
            range_rate_and_ratio([1.0; 3], velocity(y), 0.0, 0.0, height, &ts).unwrap();
        assert_eq!(rate.to_bits(), f64::MAX.to_bits());
        assert_eq!(ratio.to_bits(), (-f64::MAX / C_KM_S).to_bits());
        let shift = doppler_shift([1.0; 3], velocity(y), 0.0, 0.0, height, &ts, 1.0).unwrap();
        assert_eq!(shift.range_rate_km_s.to_bits(), rate.to_bits());
        assert_eq!(shift.doppler_hz.to_bits(), ratio.to_bits());
        assert!(matches!(
            range_rate_and_ratio([1.0; 3], velocity(y + 2), 0.0, 0.0, height, &ts),
            Err(DopplerError::FrameTransform(
                FrameTransformError::InvalidInput {
                    field: "range_rate_km_s",
                    ..
                }
            ))
        ));
    }

    #[test]
    fn rejects_undefined_carrier_shift() {
        let ts = fixed_time_scales();
        for frequency in [f64::NAN, f64::INFINITY, f64::MAX] {
            let result = doppler_shift(
                [7000.0, 0.0, 0.0],
                [1e7, 0.0, 0.0],
                0.0,
                0.0,
                0.0,
                &ts,
                frequency,
            );
            assert!(matches!(
                result,
                Err(DopplerError::FrameTransform(
                    FrameTransformError::InvalidInput { .. }
                ))
            ));
        }
    }

    #[test]
    fn sign_and_physics_sanity() {
        let ts = fixed_time_scales();

        let (range_rate_km_s, doppler_ratio) = range_rate_and_ratio(
            GCRS_POSITION_KM,
            GCRS_VELOCITY_KM_S,
            STATION_LAT_DEG,
            STATION_LON_DEG,
            STATION_ALT_KM,
            &ts,
        )
        .expect("valid Doppler computation");
        let shift = doppler_shift(
            GCRS_POSITION_KM,
            GCRS_VELOCITY_KM_S,
            STATION_LAT_DEG,
            STATION_LON_DEG,
            STATION_ALT_KM,
            &ts,
            FREQUENCY_HZ,
        )
        .expect("valid Doppler shift");

        assert!(range_rate_km_s.abs() <= 8.0);
        assert!(shift.doppler_hz.abs() <= 12_000.0);
        assert_eq!(
            doppler_ratio.to_bits(),
            (-range_rate_km_s / C_KM_S).to_bits()
        );
        assert_eq!(
            shift.doppler_hz.to_bits(),
            (doppler_ratio * FREQUENCY_HZ).to_bits()
        );
    }
}
