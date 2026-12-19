#![cfg(sidereon_repo_tests)]

//! Beta angles and eclipse seasons against published values for named GPS
//! satellites and orbital planes.
//!
//! - Dilssner F., Springer T., Weiss J., Gienger G., Enderle W. (2012) GNSS
//!   satellite attitude characteristics during eclipse season. IGS Workshop
//!   2012, Olsztyn, 26 July 2012: beta of twelve GPS satellites on
//!   2012-03-13, to 0.1 deg.
//! - Montenbruck O., Duan B., Steigenberger P., Hugentobler U. (2026)
//!   Improved attitude modeling for GPS III satellites in the eclipse season.
//!   Advances in Space Research 77(4):4901-4908: the eclipse season of SVN
//!   G074 in January 2025, and a noon turn and a midnight turn of SVN G075 at
//!   near-zero beta on 3 March 2025.
//! - IGS satellite metadata, `igs_satellite_metadata.snx` release 2448: the
//!   PRN of each SVN on those days and its orbital plane and slot.
//!
//! The orbits are the CODE final orbit products of those days (see
//! `fixtures/sp3/PROVENANCE.md`). A season spans weeks, so the state of each
//! satellite at 12:00 GPS time starts an Eckstein-Hechler orbit, which keeps
//! the zonal precession of the orbit plane.

use sidereon_core::astro::attitude::gnss::{
    AttitudeSample, AttitudeTrajectory, GnssAttitudeLaw, GnssBlock, OrbitAttitudeTrajectory,
};
use sidereon_core::astro::events::season::{
    eclipse_seasons, gnss_turn_seasons, season_geometry, EclipseSeason, SeasonOptions, SeasonSpan,
};
use sidereon_core::astro::frames::TdbEarthOrientationProvider;
use sidereon_core::astro::propagator::analytic::{
    EcksteinHechlerPropagator, MeanConversionOptions, ZonalHarmonics,
};
use sidereon_core::astro::state::CartesianState;
use sidereon_core::astro::time::{j2000_seconds, tdb_from_tt_j2000_seconds};
use sidereon_core::ephemeris::Sp3;

const DAY_S: f64 = 86_400.0;

/// TDB seconds past J2000 of a calendar instant of GPS time.
fn gps_tdb(year: i32, month: i32, day: i32, hour: i32) -> f64 {
    tdb_from_tt_j2000_seconds(j2000_seconds(year, month, day, hour, 0, 0.0) + 51.184)
}

/// The GCRF state of a satellite at the product's middle epoch, 12:00 GPS
/// time, with the Sun.
fn midday_sample(product: &Sp3, satellite: &str, tdb_s: f64) -> AttitudeSample {
    let epochs = product.epochs_j2000_seconds();
    assert_eq!(epochs.len(), 13);
    assert_eq!(tdb_from_tt_j2000_seconds(epochs[6] + 51.184), tdb_s);
    let orientation = TdbEarthOrientationProvider::new();
    OrbitAttitudeTrajectory::from_sp3(product, satellite.parse().unwrap(), &orientation)
        .sample(tdb_s)
        .unwrap()
}

fn orbit_through(sample: &AttitudeSample, tdb_s: f64) -> EcksteinHechlerPropagator {
    let state = CartesianState::new(
        tdb_s,
        sample.position_m.map(|x| x / 1000.0),
        sample.velocity_m_s.map(|x| x / 1000.0),
    );
    EcksteinHechlerPropagator::new(
        &state,
        &ZonalHarmonics::earth(),
        MeanConversionOptions::ECKSTEIN_HECHLER_DEFAULT,
    )
    .unwrap()
}

fn beta_deg(sample: &AttitudeSample) -> f64 {
    season_geometry(sample, &SeasonOptions::default())
        .unwrap()
        .beta_rad
        .to_degrees()
}

fn holds(span: &SeasonSpan, t_s: f64) -> bool {
    span.entry_s <= t_s && t_s <= span.exit_s
}

fn in_season(seasons: &[EclipseSeason], t_s: f64) -> bool {
    seasons.iter().any(|season| holds(&season.span, t_s))
}

#[test]
fn beta_of_twelve_gps_satellites_rounds_to_the_published_values() {
    let product = Sp3::parse(include_bytes!("fixtures/sp3/COD16792_1030_1330.EPH")).unwrap();
    let t0 = gps_tdb(2012, 3, 13, 12);
    // SVN, PRN on 2012-03-13, plane and slot, published beta in deg. The
    // metadata gives SVN G027 no plane.
    let table = [
        (23, "G32", "E5", -51.7),
        (26, "G26", "F2", -42.6),
        (27, "G27", "", -0.3),
        (33, "G03", "C2", 43.8),
        (34, "G04", "D4", -4.5),
        (35, "G30", "B4", 41.8),
        (36, "G06", "C1", 41.8),
        (38, "G08", "A3", 6.2),
        (39, "G09", "A1", 1.0),
        (40, "G10", "E3", -49.5),
        (62, "G25", "B2", 45.0),
        (63, "G01", "D2A", -4.3),
    ];
    let options = SeasonOptions::default().with_shadow_passes(false);
    let mut eclipsing_planes = Vec::new();
    for (svn, prn, slot, published) in table {
        let sample = midday_sample(&product, prn, t0);
        let beta = beta_deg(&sample);
        assert_eq!(
            (beta * 10.0).round(),
            (published * 10.0_f64).round(),
            "SVN {svn} ({prn}): beta {beta} deg, published {published} deg"
        );

        // On that day planes A and D were in their eclipse seasons and
        // planes B, C, E and F were not.
        let orbit = orbit_through(&sample, t0);
        let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
        let (start, end) = (t0 - 25.0 * DAY_S, t0 + 25.0 * DAY_S);
        let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
        let eclipsing = in_season(&seasons, t0);
        assert_eq!(eclipsing, published.abs() < 10.0, "SVN {svn}");
        if !eclipsing {
            assert!(seasons.is_empty(), "SVN {svn} within 25 days of a season");
            continue;
        }
        eclipsing_planes.extend(slot.chars().next());

        // The GPS IIA and IIF laws: the shadow-crossing law applies to all
        // five satellites, the noon turn to those within Kouba's limit for
        // the satellite's yaw rate (3.9 to 4.4 deg for these five).
        let block = if svn >= 62 {
            GnssBlock::GpsIIF
        } else {
            GnssBlock::GpsIIA
        };
        let law = GnssAttitudeLaw::for_block(block, Some(prn[1..].parse().unwrap())).unwrap();
        let turns = gnss_turn_seasons(&law, &trajectory, start, end, &options).unwrap();
        assert!(turns.midnight.iter().any(|turn| holds(&turn.span, t0)));
        let noon_turn = turns.noon.iter().any(|turn| holds(&turn.span, t0));
        assert_eq!(noon_turn, published.abs() < 4.4, "SVN {svn}");
    }
    eclipsing_planes.sort_unstable();
    assert_eq!(eclipsing_planes, ['A', 'A', 'D', 'D']);
}

#[test]
fn svn_g074_eclipse_season_is_in_january_2025() {
    // SVN G074 is PRN G04, in plane F (slot F4).
    let january = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0OPSFIN_20250151030_03H_15M_ORB_G04.SP3"
    ))
    .unwrap();
    let t0 = gps_tdb(2025, 1, 15, 12);
    let sample = midday_sample(&january, "G04", t0);
    let orbit = orbit_through(&sample, t0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default();
    let (new_year, february) = (gps_tdb(2025, 1, 1, 0), gps_tdb(2025, 2, 1, 0));

    let seasons =
        eclipse_seasons(&trajectory, t0 - 25.0 * DAY_S, t0 + 35.0 * DAY_S, &options).unwrap();
    assert_eq!(seasons.len(), 1);
    let span = seasons[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    // The season starts in January, beta passes through zero in January, and
    // three weeks of the season are January days.
    assert!(new_year < span.entry_s && span.entry_s < february);
    assert!(new_year < span.min_abs_beta_epoch_s && span.min_abs_beta_epoch_s < february);
    assert!(span.min_abs_beta_rad < 1.0e-9);
    assert!(february - span.entry_s > 21.0 * DAY_S);
    // It runs from 9 January to 7 February, with beta zero on 23 January.
    let day_of_january = |t_s: f64| 1.0 + (t_s - new_year) / DAY_S;
    assert!((day_of_january(span.entry_s) - 9.07).abs() < 0.25);
    assert!((day_of_january(span.min_abs_beta_epoch_s) - 23.72).abs() < 0.25);
    assert!((day_of_january(span.exit_s) - 38.45).abs() < 0.25);
    // One shadow crossing per revolution, the longest near beta zero.
    assert!((57..=60).contains(&seasons[0].passes.len()));
    let longest = seasons[0].longest_pass().unwrap();
    assert!((longest.deepest_s - span.min_abs_beta_epoch_s).abs() < 0.5 * DAY_S);
    assert!((3380.0..3420.0).contains(&longest.duration_s));

    // The rate-limited turns of the GPS III law (below 5.8 deg) all fall in
    // January.
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None).unwrap();
    let turns = gnss_turn_seasons(
        &law,
        &trajectory,
        t0 - 25.0 * DAY_S,
        t0 + 35.0 * DAY_S,
        &options,
    )
    .unwrap();
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert_eq!(turns.noon[0].span, turns.midnight[0].span);
    let turn = turns.noon[0].span;
    assert!(new_year < turn.entry_s && turn.exit_s < february);
    assert!(span.entry_s < turn.entry_s && turn.exit_s < span.exit_s);
    for beta in [turn.entry_beta_rad, turn.exit_beta_rad] {
        assert!((beta.abs().to_degrees() - 5.8).abs() < 1.0e-6);
    }

    // The orbit of 3 March, 47 days later: the plane carried forward from
    // January has its beta, and the season found backward from March is the
    // same season.
    let march = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0OPSFIN_20250621030_03H_15M_ORB_G04_G18.SP3"
    ))
    .unwrap();
    let t1 = gps_tdb(2025, 3, 3, 12);
    let later = midday_sample(&march, "G04", t1);
    let carried = trajectory.sample(t1).unwrap();
    assert!((beta_deg(&later) - 36.41).abs() < 0.01);
    assert!((beta_deg(&carried) - beta_deg(&later)).abs() < 0.05);
    let orbit = orbit_through(&later, t1);
    let backward = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let again = eclipse_seasons(
        &backward,
        t1 - 65.0 * DAY_S,
        t1 - 10.0 * DAY_S,
        &options.with_shadow_passes(false),
    )
    .unwrap();
    assert_eq!(again.len(), 1);
    assert!((again[0].span.entry_s - span.entry_s).abs() < 0.1 * DAY_S);
    assert!((again[0].span.exit_s - span.exit_s).abs() < 0.1 * DAY_S);
    assert!((again[0].span.min_abs_beta_epoch_s - span.min_abs_beta_epoch_s).abs() < 0.1 * DAY_S);
}

#[test]
fn svn_g075_beta_is_near_zero_on_3_march_2025() {
    // SVN G075 is PRN G18, in plane D (slot D3).
    let march = Sp3::parse(include_bytes!(
        "fixtures/sp3/COD0OPSFIN_20250621030_03H_15M_ORB_G04_G18.SP3"
    ))
    .unwrap();
    let t0 = gps_tdb(2025, 3, 3, 12);
    let sample = midday_sample(&march, "G18", t0);
    assert!((beta_deg(&sample) - 0.67).abs() < 0.01);
    let orbit = orbit_through(&sample, t0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    // Beta stays within a degree of zero through the whole day.
    for hour in [0, 6, 12, 18, 24] {
        let at = trajectory
            .sample(gps_tdb(2025, 3, 3, 0) + 3600.0 * f64::from(hour))
            .unwrap();
        assert!(beta_deg(&at).abs() < 1.0, "beta at {hour} h");
    }

    let options = SeasonOptions::default();
    let (start, end) = (t0 - 30.0 * DAY_S, t0 + 32.0 * DAY_S);
    let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!(seasons.len(), 1);
    let span = seasons[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    assert!(holds(&span, t0));
    // Beta passes through zero on 4 March, in the middle of a season of
    // seven weeks.
    assert!((span.min_abs_beta_epoch_s - t0 - 1.17 * DAY_S).abs() < 0.25 * DAY_S);
    assert!((49.0..52.0).contains(&(span.duration_s() / DAY_S)));
    // The shadow crossings of 3 March, with beta within a degree of zero,
    // are within 15 s of the longest of the season.
    let longest = seasons[0].longest_pass().unwrap();
    assert!((3350.0..3400.0).contains(&longest.duration_s));
    let on_the_day: Vec<_> = seasons[0]
        .passes
        .iter()
        .filter(|pass| (pass.deepest_s - t0).abs() < 0.5 * DAY_S)
        .collect();
    assert_eq!(on_the_day.len(), 2);
    for pass in on_the_day {
        assert!(longest.duration_s - pass.duration_s < 15.0);
        assert!(pass.umbra_duration_s > 3200.0);
    }

    // The noon and midnight turns of the GPS III law apply on that day.
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None).unwrap();
    let turns = gnss_turn_seasons(&law, &trajectory, start, end, &options).unwrap();
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert!(holds(&turns.noon[0].span, t0) && holds(&turns.midnight[0].span, t0));
    assert!((19.0..21.5).contains(&(turns.noon[0].span.duration_s() / DAY_S)));
}
