#![no_main]

use libfuzzer_sys::fuzz_target;
use sidereon_core::geoid::{GeoidGrid, GeoidInterpolation};

fn exercise_grid(grid: &GeoidGrid) {
    let lat = 0.5 * (grid.node_lat_min_deg() + grid.node_lat_max_deg());
    let lon = 0.5 * (grid.node_lon_min_deg() + grid.node_lon_max_deg());
    for method in [
        GeoidInterpolation::Bilinear,
        GeoidInterpolation::BilinearProjFused,
        GeoidInterpolation::NgsBiquadratic,
        GeoidInterpolation::NgsIntgSpline,
    ] {
        if let Ok(val) = grid.undulation_checked_deg(lat, lon, method) {
            assert!(val.is_finite());
        }
        if let Ok(val) = grid.undulation_checked_rad(lat.to_radians(), lon.to_radians(), method) {
            assert!(val.is_finite());
        }
        if let Ok(Some(val)) = grid.undulation_or_gap_deg(lat, lon, method) {
            assert!(val.is_finite());
        }
    }
}

fuzz_target!(|data: &[u8]| {
    let _ = GeoidGrid::from_egm96_dac(data);
    if let Ok(grid) = GeoidGrid::from_proj_gtx(data) {
        exercise_grid(&grid);
    }
    if let Ok(grid) = GeoidGrid::from_ngs_bin(data) {
        exercise_grid(&grid);
    }
    if let Ok(grid) = GeoidGrid::from_isg(data) {
        exercise_grid(&grid);
    }
    if let Ok(text) = core::str::from_utf8(data) {
        if let Ok(grid) = GeoidGrid::from_text(text) {
            exercise_grid(&grid);
        }
    }
});
