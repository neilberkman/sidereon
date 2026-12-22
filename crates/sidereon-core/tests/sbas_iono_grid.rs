//! Closed forms of the RTKLIB `sbsioncorr` interpolation on hand-built grids. The
//! bits of the same path are pinned to RTKLIB itself by `sbas_rtklib_corrections.rs`.

use sidereon_core::constants::F_L1_HZ;
use sidereon_core::frame::Wgs84Geodetic;
use sidereon_core::sbas::{SbasIgp, SbasIonoGrid};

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

/// Without the north-east corner, RTKLIB weighs the south-west corner
/// `1 - x - y`, the north-west `y` and the south-east `x`, and gives no delay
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

/// Between 75 and 85 degrees the 85-degree corners are 90 degrees apart, and
/// the pierce point's fractions are taken in the 10-degree cell.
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
    assert!((delay - 5.0).abs() < 1.0e-12, "{delay}");
}

/// RTKLIB gives no correction above 85 degrees.
#[test]
fn above_85_degrees_returns_none() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(85.0, 0.0, 1.0),
            igp(85.0, 90.0, 1.0),
            igp(85.0, -90.0, 1.0),
            igp(85.0, -180.0, 1.0),
        ],
        0,
    );
    assert!(zenith_delay(&grid, 87.0, 10.0).is_none());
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
    let with_give = unit_cell();
    let without_give = SbasIonoGrid::new(
        vec![
            igp(0.0, 0.0, 1.0),
            igp(0.0, 5.0, 2.0),
            igp(5.0, 0.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    );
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
    );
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
