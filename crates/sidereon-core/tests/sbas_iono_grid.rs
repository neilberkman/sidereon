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

/// A receiver at or above the 350 km shell has no pierce point below it.
#[test]
fn receiver_above_the_shell_returns_none() {
    let grid = SbasIonoGrid::new(
        vec![
            igp(0.0, 0.0, 1.0),
            igp(0.0, 5.0, 2.0),
            igp(5.0, 0.0, 3.0),
            igp(5.0, 5.0, 4.0),
        ],
        0,
    );
    let receiver = Wgs84Geodetic::new(2.5_f64.to_radians(), 2.5_f64.to_radians(), 400_000.0)
        .expect("valid receiver");
    assert!(grid.slant_delay_m(receiver, 0.1, 0.0, F_L1_HZ).is_none());
}
