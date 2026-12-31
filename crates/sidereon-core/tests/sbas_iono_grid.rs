//! Closed forms of the interpolation of SBAS ionospheric delays on hand-built grids. The
//! bits of the same path are pinned to RTKLIB `sbsioncorr`, where it takes the same grid
//! points, by `sbas_rtklib_corrections.rs`.

use sidereon_core::constants::F_L1_HZ;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::sbas::{SbasIgp, SbasIonoGrid, SbasIonoVarianceModel};

fn igp(lat_deg: f64, lon_deg: f64, vertical_delay_m: f64) -> SbasIgp {
    SbasIgp {
        lat_deg,
        lon_deg,
        vertical_delay_m,
        give_variance_m2: None,
        t0_j2000_s: 0.0,
    }
}

fn zenith_delay(grid: &SbasIonoGrid, lat_deg: f64, lon_deg: f64) -> Option<f64> {
    let receiver = Wgs84Geodetic::new(lat_deg.to_radians(), lon_deg.to_radians(), 0.0)
        .expect("valid receiver");
    grid.slant_delay_m(receiver, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
}

/// A zenith look pierces the shell within an ulp of the receiver, where the
/// obliquity factor is 1.
#[test]
fn four_point_stencil_interpolates_at_zenith_ipp() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(0.0, 0.0, 1.0),
            igp(0.0, 5.0, 2.0),
            igp(5.0, 0.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    );
    let delay = zenith_delay(&grid, 2.5, 2.5).expect("covered IPP");
    assert!((delay - 2.5).abs() < 1.0e-12);
}

/// Without the north-east corner the south-west corner has the weight
/// `1 - x - y`, the north-west `y` and the south-east `x`, and there is no delay
/// where `1 - x - y` is negative.
#[test]
fn three_point_stencil_uses_plane_through_active_points() {
    let grid = SbasIonoGrid::new(
        vec![igp(0.0, 0.0, 1.0), igp(0.0, 5.0, 2.0), igp(5.0, 0.0, 3.0)],
        0,
    );
    let delay = zenith_delay(&grid, 1.25, 2.5).expect("inside the triangle");
    assert!((delay - 2.0).abs() < 1.0e-12, "{delay}");
    assert!(zenith_delay(&grid, 2.5, 3.75).is_none());
}

/// Between 75 and 85 degrees the 85-degree points are 90 degrees apart without a point
/// that only band 9 has, and are interpolated to the longitudes of those at 75: half of 3 m
/// and half of 6 + 2 * 5 / 90 m.
#[test]
fn near_pole_cell_interpolates() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(75.0, 0.0, 2.0),
            igp(75.0, 10.0, 4.0),
            igp(85.0, 0.0, 6.0),
            igp(85.0, 90.0, 8.0),
        ],
        0,
    );
    let delay = zenith_delay(&grid, 80.0, 5.0).expect("covered IPP");
    assert!((delay - 82.0 / 18.0).abs() < 1.0e-12, "{delay}");
}

/// Beyond 85 degrees the four points at 85 degrees are taken. At the pole each weighs a
/// quarter; at 87 N 9 E, `y` is 0.2 and `x` 0.1 * 0.6 + 0.2 = 0.26.
#[test]
fn above_85_degrees_takes_the_four_polar_points() {
    let mut points = vec![
        igp(85.0, 0.0, 1.0),
        igp(85.0, 90.0, 2.0),
        igp(85.0, -180.0, 4.0),
        igp(85.0, -90.0, 8.0),
    ];
    let grid = SbasIonoGrid::new(points.clone(), 0);
    let pole = zenith_delay(&grid, 90.0, 10.0).expect("pole");
    assert!((pole - 3.75).abs() < 1.0e-12, "{pole}");
    let delay = zenith_delay(&grid, 87.0, 9.0).expect("polar cap");
    let expected = 0.74 * 0.8 + 0.26 * 0.8 * 2.0 + 0.26 * 0.2 * 4.0 + 0.74 * 0.2 * 8.0;
    assert!((delay - expected).abs() < 1.0e-12, "{delay}");
    points.pop();
    assert!(zenith_delay(&SbasIonoGrid::new(points, 0), 87.0, 9.0).is_none());
}

/// At 59.9 N 2.5 E the cell from 55 to 60 N is taken, not the one from 55 to 65 N, whose
/// points give 5.92 m.
#[test]
fn a_cell_of_5_degrees_comes_first_beyond_55_degrees() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(55.0, 0.0, 2.0),
            igp(55.0, 5.0, 2.0),
            igp(55.0, 10.0, 2.0),
            igp(60.0, 0.0, 2.0),
            igp(60.0, 5.0, 2.0),
            igp(65.0, 0.0, 10.0),
            igp(65.0, 10.0, 10.0),
        ],
        0,
    );
    let delay = zenith_delay(&grid, 59.9, 2.5).expect("covered");
    assert!((delay - 2.0).abs() < 1.0e-12, "{delay}");
}

#[test]
fn under_determined_cell_returns_none() {
    let grid = SbasIonoGrid::new(vec![igp(0.0, 0.0, 1.0), igp(0.0, 5.0, 2.0)], 0);
    assert!(zenith_delay(&grid, 2.5, 2.5).is_none());
}

fn unit_cell() -> SbasIonoGrid {
    let mut points = vec![
        igp(0.0, 0.0, 1.0),
        igp(0.0, 5.0, 2.0),
        igp(5.0, 0.0, 3.0),
        igp(5.0, 5.0, 4.0),
    ];
    for point in &mut points {
        point.give_variance_m2 = Some(0.5);
    }
    SbasIonoGrid::new(points, 0)
}

/// A receiver at or above the 350 km shell has no pierce point ahead of it at
/// any elevation. RTKLIB `ionppp` computes one behind the receiver there: at
/// 400 km and an elevation of 0.5 rad its `rp` is 0.884 and its angle `ap` at
/// the Earth's centre is about -0.014 rad, and `sbsioncorr` gives a delay.
#[test]
fn receiver_at_or_above_the_shell_returns_none() {
    let grid = unit_cell();
    for height_m in [350_000.0, 400_000.0] {
        let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), height_m)
            .expect("valid receiver");
        for elevation in [0.1, 0.5, 1.0, core::f64::consts::FRAC_PI_2] {
            assert!(
                grid.slant_delay_m(receiver, elevation, 0.0, F_L1_HZ)
                    .is_none(),
                "{height_m} m, {elevation} rad"
            );
            assert!(grid
                .slant_variance_m2(receiver, elevation, 0.0, F_L1_HZ, 10.0)
                .is_none());
        }
    }
    let below = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 349_999.0)
        .expect("valid receiver");
    assert!(grid
        .slant_delay_m(below, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
        .is_some());
}

/// The variance is `|t - t0|` times the GIVE variance; an epoch that is not
/// finite has none, with or without a GIVE variance at the points.
#[test]
fn non_finite_epoch_has_no_variance() {
    let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 0.0)
        .expect("valid receiver");
    let zenith = core::f64::consts::FRAC_PI_2;
    // Only the RTKLIB variance reads the epoch.
    let rtklib = SbasIonoVarianceModel::RtklibAgeScaled;
    let with_give = unit_cell().with_variance_model(rtklib);
    let without_give = SbasIonoGrid::new(
        vec![
            igp(0.0, 0.0, 1.0),
            igp(0.0, 5.0, 2.0),
            igp(5.0, 0.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    )
    .with_variance_model(rtklib);
    for grid in [&with_give, &without_give] {
        assert!(grid
            .slant_variance_m2(receiver, zenith, 0.0, F_L1_HZ, 10.0)
            .is_some_and(f64::is_finite));
        for t_j2000_s in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(
                grid.slant_variance_m2(receiver, zenith, 0.0, F_L1_HZ, t_j2000_s)
                    .is_none(),
                "{t_j2000_s}"
            );
        }
    }
    let stale = SbasIonoGrid::new(
        unit_cell()
            .igps()
            .iter()
            .cloned()
            .map(|mut point| {
                point.t0_j2000_s = f64::NAN;
                point
            })
            .collect(),
        0,
    )
    .with_variance_model(rtklib);
    assert!(stale
        .slant_variance_m2(receiver, zenith, 0.0, F_L1_HZ, 10.0)
        .is_none());
}

/// A grid longitude counts modulo a full turn at every size: `2^600` leaves the
/// remainder 1 on division by 9, so `40 * 2^600` degrees is the meridian of 40.
#[test]
fn grid_longitudes_of_many_turns_are_reduced() {
    let delay = |west: f64| {
        let grid = SbasIonoGrid::new(
            vec![
                igp(0.0, west, 1.0),
                igp(0.0, 45.0, 2.0),
                igp(5.0, west, 3.0),
                igp(5.0, 45.0, 4.0),
            ],
            0,
        );
        zenith_delay(&grid, 2.5, 42.5).expect("covered").to_bits()
    };
    let near = delay(40.0);
    for west in [400.0, 3640.0, -3560.0, libm::scalbn(40.0, 600)] {
        assert_eq!(delay(west), near, "{west}");
    }
}

#[test]
fn a_delay_beyond_binary64_is_none() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(0.0, 0.0, 1.0),
            igp(0.0, 5.0, 2.0),
            igp(5.0, 0.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    );
    let receiver = Wgs84Geodetic::new(0.04, 0.04, 0.0).expect("valid receiver");
    let delay = |frequency_hz| grid.slant_delay_m(receiver, 1.0, 0.0, frequency_hz);
    assert!(delay(1.0e-140).is_some_and(f64::is_finite));
    assert_eq!(delay(1.0e-150), None);
}

/// The squared frequency ratio, its square, or a sum is beyond binary64 here, and
/// the delay or the variance is not.
#[test]
fn delays_and_variances_within_binary64_are_given() {
    let corners = [(0.0, 0.0), (0.0, 5.0), (5.0, 0.0), (5.0, 5.0)];
    let grid = |delay_m: f64, variance_m2: f64| {
        let points = corners.map(|(lat, lon)| SbasIgp {
            give_variance_m2: Some(variance_m2),
            ..igp(lat, lon, delay_m)
        });
        SbasIonoGrid::new(points.to_vec(), 0)
            .with_variance_model(SbasIonoVarianceModel::RtklibAgeScaled)
    };
    let receiver = Wgs84Geodetic::new(0.04, 0.04, 0.0).expect("valid receiver");
    let zenith = core::f64::consts::FRAC_PI_2;
    let delay = |delay_m, frequency_hz| {
        grid(delay_m, 1.0).slant_delay_m(receiver, zenith, 0.0, frequency_hz)
    };
    let close = |value: Option<f64>, expected: f64| {
        let value = value.expect("within binary64");
        assert!(
            (value / expected - 1.0).abs() < 1e-14,
            "{value:e} {expected:e}"
        );
    };

    for frequency_hz in [4.04e-148, 1e-300, f64::from_bits(1)] {
        assert_eq!(delay(0.0, frequency_hz), Some(0.0));
    }
    // `8e-68 (1575.42e6 / 4e-159)^2`, exactly evaluated.
    close(delay(8.0e-68, 4.0e-159), 1.2409740882e268);
    close(delay(-8.0e-68, 4.0e-159), -1.2409740882e268);
    // The slant delay on L1 is beyond binary64, a sixteenth of it is not.
    let slant = |frequency_hz| {
        grid(1.7e308, 1.0)
            .slant_delay_m(receiver, 1.0, 0.0, frequency_hz)
            .map(|delay| delay / 1.7e308)
    };
    let unit = grid(1.0, 1.0)
        .slant_delay_m(receiver, 1.0, 0.0, 4.0 * F_L1_HZ)
        .expect("covered");
    close(slant(4.0 * F_L1_HZ), unit);
    assert_eq!(slant(F_L1_HZ), None);

    let do229 = |variance_m2: f64, frequency_hz| {
        grid(1.0, variance_m2).slant_variance_do229_m2(receiver, zenith, 0.0, frequency_hz)
    };
    assert_eq!(do229(0.0, 1e-100), Some(0.0));
    // (1575.42e6 / 1575.42e-74)^4 = 1e320.
    close(do229(1.0e-100, 1575.42e-74), 1.0e220);
    assert_eq!(do229(1.0, 1575.42e-74), None);
    let rtklib = |variance_m2: f64, frequency_hz| {
        grid(1.0, variance_m2).slant_variance_m2(receiver, zenith, 0.0, frequency_hz, 1.0e9)
    };
    assert_eq!(rtklib(0.0, 1e-100), Some(0.0));
    // Times 9e-8 and an age of 1e9 s.
    close(rtklib(1.0e-100, 1575.42e-74), 9.0e221);
}

/// The remainders on division by 360 of the receiver longitudes in degrees are 24,
/// 176 and 314.487827058183, with the sign of the longitude: the delay is the one
/// at that meridian.
#[test]
fn receiver_longitudes_of_many_turns_are_reduced() {
    let points = [0.0, 5.0].into_iter().flat_map(|lat_deg| {
        (-36..36).map(move |column| {
            let lon_deg = f64::from(column) * 5.0;
            igp(lat_deg, lon_deg, 280.0 + lon_deg)
        })
    });
    let grid = SbasIonoGrid::new(points.collect(), 0);
    let delay = |lon_rad: f64| {
        let mut receiver = Wgs84Geodetic::new(0.04, 0.0, 0.0).expect("valid receiver");
        receiver.lon_rad = lon_rad;
        grid.slant_delay_m(receiver, core::f64::consts::FRAC_PI_2, 0.0, F_L1_HZ)
    };
    for (lon_rad, meridian_deg) in [
        (1.0e155, 24.0_f64),
        (1.0e300, 176.0),
        (25_000.0, 314.487_827_058_183_03 - 360.0),
    ] {
        for sign in [1.0, -1.0] {
            let far = delay(sign * lon_rad).expect("covered");
            let near = delay(sign * meridian_deg.to_radians()).expect("covered");
            assert!(
                (far - near).abs() < 1.0e-9,
                "{sign} {lon_rad:e}: {far} {near}"
            );
        }
    }
    assert_eq!(delay(1.0e307), None);
}
