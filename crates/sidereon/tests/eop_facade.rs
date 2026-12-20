use sidereon::astro::frames::transforms::{
    gcrs_to_itrs_matrix, greenwich_mean_sidereal_time_radians,
};
use sidereon::astro::time::{TimeScales, TimeTables};
use sidereon::eop::{
    parse_finals2000a, parse_iers_leap_second_dat, FinalsConversionOptions,
    LeapSecondExpirationStatus,
};
use sidereon::Iers2010EarthOrientationProvider;

#[test]
fn facade_exposes_eop_parsers_and_providers() {
    let finals_bytes: &[u8] = concat!(
        "261216 61390.00 I  0.089190 0.000043  0.345320 0.000043  I-0.1050881 0.0000142  1.2277 0.0105  P     0.434    0.128     0.082    0.160                                                     \n",
        "261217 61391.00 I  0.088283 0.000041  0.345652 0.000041  I-0.1064926 0.0000156                 P     0.431    0.128     0.079    0.160                                                     \n",
    )
    .as_bytes();
    let leap_bytes: &[u8] = concat!(
        "#  File expires on 28 June 2027\n",
        "    41317.0    1  1 1972       10\n",
        "    57754.0    1  1 2017       37\n",
    )
    .as_bytes();

    let finals = parse_finals2000a(finals_bytes).expect("parse finals2000A via facade");
    let leaps = parse_iers_leap_second_dat(leap_bytes).expect("parse Leap_Second.dat via facade");
    assert_eq!(
        leaps.expiration_status_at_mjd(61390),
        LeapSecondExpirationStatus::Valid { expires_mjd: 61584 }
    );

    let ut1 = finals.to_ut1_entries(&FinalsConversionOptions::default());
    let leap_entries = leaps.to_leap_second_entries();
    let tables = TimeTables::new(&leap_entries, &ut1).expect("TimeTables");
    let ts = TimeScales::from_utc_with_tables(2026, 12, 16, 12, 0, 0.0, tables).expect("scales");
    let gmst = greenwich_mean_sidereal_time_radians(&ts).expect("GMST");
    let rot = gcrs_to_itrs_matrix(&ts).expect("GCRS->ITRS");
    assert!(gmst.is_finite() && rot[0][0].is_finite());

    let provider: Iers2010EarthOrientationProvider = finals
        .to_iers2010_provider_with_leap_seconds(leap_entries, &FinalsConversionOptions::default())
        .expect("Iers2010 provider");
    let eo = provider
        .orientation_at_utc_mjd(61390, 43_200.0)
        .expect("orientation");
    assert_eq!(eo.ut1_degraded(), None);
}
