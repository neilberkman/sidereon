//! Verify `sidereon::terrain_horizon` re-exports the complete horizon-mask API.

use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use sidereon::terrain::DtedTerrain;
use sidereon::terrain_horizon::{
    horizon_mask, HorizonCoveragePolicy, HorizonEarthModel, HorizonMask, HorizonMaskOptions,
    HorizonStation, HorizonVerdict,
};
use sidereon::Wgs84Geodetic;

#[test]
fn facade_reexports_terrain_horizon_api() {
    let nonce = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "sidereon-facade-horizon-{}-{nonce}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).unwrap();

    let mut bytes = vec![b' '; 80 + 648 + 2700];
    bytes[0..4].copy_from_slice(b"UHL1");
    bytes[4..12].copy_from_slice(b"1070000W");
    bytes[12..20].copy_from_slice(b"0360000N");
    bytes[47..55].copy_from_slice(b"00020002");
    for lon_i in 0u16..2 {
        let mut block = vec![0u8; 16];
        block[0] = 0xAA;
        block[3] = lon_i as u8;
        block[4..6].copy_from_slice(&lon_i.to_be_bytes());
        for lat_i in 0..2 {
            block[8 + 2 * lat_i..10 + 2 * lat_i].copy_from_slice(&900i16.to_be_bytes());
        }
        let sum: i32 = block[..12].iter().map(|&b| i32::from(b)).sum();
        block[12..16].copy_from_slice(&sum.to_be_bytes());
        bytes.extend_from_slice(&block);
    }
    fs::write(dir.join("n36_w107_1arc_v3.dt2"), bytes).unwrap();

    let mut terrain = DtedTerrain::new(&dir);
    let station = HorizonStation::Geodetic(
        Wgs84Geodetic::new(36.5_f64.to_radians(), (-106.5_f64).to_radians(), 400.0).unwrap(),
    );
    let mut options = HorizonMaskOptions::default();
    options.azimuth_step_deg = 90.0;
    options.min_range_m = 500.0;
    options.max_range_m = 2_000.0;
    options.range_step_m = 500.0;
    options.earth_model = HorizonEarthModel::Wgs84Egm96OneDegree;
    options.coverage = HorizonCoveragePolicy::RequireComplete;

    let a = HorizonMask::compute(&mut terrain, station, &options).unwrap();
    let b = horizon_mask(&mut terrain, station, &options).unwrap();
    assert_eq!(a, b);
    assert_eq!(a.len(), 4);
    assert_eq!(a.verdict_deg(0.0, 2.0).unwrap(), HorizonVerdict::Blocked);
    assert_eq!(a.verdict_deg(0.0, 50.0).unwrap(), HorizonVerdict::Clear);

    fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn facade_reexports_geoid_nodata_horizon_variants() {
    use sidereon::terrain_horizon::{HorizonMaskError, UnknownHorizonReason};

    let sample_err = HorizonMaskError::GeoidNoData {
        lat_deg: 36.5,
        lon_deg: -106.5,
        azimuth_deg: 0.0,
        horizontal_range_m: 1_000.0,
    };
    let station_err = HorizonMaskError::StationGeoidNoData {
        lat_deg: 36.5,
        lon_deg: -106.5,
    };
    assert!(matches!(sample_err, HorizonMaskError::GeoidNoData { .. }));
    assert!(matches!(
        station_err,
        HorizonMaskError::StationGeoidNoData { .. }
    ));
    assert_eq!(
        UnknownHorizonReason::GeoidNoData,
        UnknownHorizonReason::GeoidNoData
    );
}
