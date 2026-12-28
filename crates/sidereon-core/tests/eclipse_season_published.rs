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
//!   Advances in Space Research 77(4):4901-4908. Its Fig. 6 shows noon turns
//!   at high, intermediate and low beta angles "during the eclipse season of
//!   SVN G074 in January 2025"; its Fig. 3 shows SVN G075 "for a noon turn
//!   (top) and a midnight turn (bottom) at near-zero beta angle on March 3,
//!   2025"; and its text says that rate-limited yaw slews "are performed over
//!   a period of roughly two to three weeks around the center of the eclipse
//!   period". The paper gives no day of the month for a season and no value
//!   of beta.
//! - IGS satellite metadata, `igs_satellite_metadata.snx` release 2448: the
//!   PRN of each SVN on those days and its orbital plane and slot.
//!
//! The orbits are the CODE final orbit products of those days (see
//! `fixtures/sp3/PROVENANCE.md`). A season spans weeks, so the state of each
//! satellite at 12:00 GPS time starts an Eckstein-Hechler orbit, which keeps
//! the zonal precession of the orbit plane.
//!
//! No public source gives the days on which these seasons start and end or
//! the lengths of their shadow crossings. Those are checked against bounds
//! derived here from the shadow geometry: the number of crossings from the
//! season's length, and the time in shadow of each crossing from the width
//! of the shadow and the satellite's rate.

use sidereon_core::astro::attitude::gnss::{
    AttitudeSample, AttitudeTrajectory, GnssAttitudeLaw, GnssBlock, OrbitAttitudeTrajectory,
};
use sidereon_core::astro::constants::astro::IAU_2015_SOLAR_RADIUS_KM;
use sidereon_core::astro::constants::earth::MEAN_EARTH_RADIUS_M;
use sidereon_core::astro::events::eclipse::EarthShadowModel;
use sidereon_core::astro::events::season::{
    eclipse_seasons, gnss_turn_seasons, season_geometry, EclipseSeason, SeasonOptions, SeasonSpan,
    ShadowPass,
};
use sidereon_core::astro::frames::TdbEarthOrientationProvider;
use sidereon_core::astro::math::vec3::{cross3, dot3, norm3};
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

/// The time in shadow of a crossing: in the penumbra, or in the umbra.
type PassDuration = fn(&ShadowPass) -> f64;

/// Time in the Earth's shadow of a crossing on a near-circular orbit, from
/// the geometry at its deepest instant, with the half-width of the shadow:
/// penumbra included, or the umbra alone.
///
/// Seen from the satellite at radius `r` the Earth's limb has the radius
/// `asin(R_earth / r)` and the Sun the radius `asin(R_sun / distance)`. The
/// satellite is in the penumbra while the Sun's centre is within the sum of
/// the two of the Earth's centre, and in the umbra while it is within their
/// difference. The Sun is `d + r` from the satellite and the Earth's centre
/// `r`, with `d` the Sun's distance from the Earth, so that angle is
/// `1 / (1 + r / d)` of the angle at the Earth's centre between the satellite
/// and the shadow axis, and the shadow has the half-width
/// `w = (limb +- sun) (1 + r / d)` about its axis. The axis is `|beta|` from
/// the orbit plane, so the orbit is inside the shadow over the arc
/// `2 acos(cos w / cos beta)`, which the satellite covers at its orbital rate
/// less the rate of the Sun about the orbit normal.
fn crossing_model_s(
    trajectory: &OrbitAttitudeTrajectory<'_>,
    pass: &ShadowPass,
    umbra: bool,
) -> (f64, f64) {
    let at = trajectory.sample(pass.deepest_s).unwrap();
    let radius_m = norm3(at.position_m);
    let momentum = cross3(at.position_m, at.velocity_m_s);
    let orbital_rate = norm3(momentum) / (radius_m * radius_m);
    let to_sun = [0, 1, 2].map(|axis| at.sun_position_m[axis] - at.position_m[axis]);
    let limb = libm::asin(MEAN_EARTH_RADIUS_M / radius_m);
    let sun = libm::asin(IAU_2015_SOLAR_RADIUS_KM * 1000.0 / norm3(to_sun));
    let apparent = if umbra { limb - sun } else { limb + sun };
    let half_width = apparent * (1.0 + radius_m / norm3(at.sun_position_m));
    // The Sun's angle in the orbit plane from the direction opposite the
    // satellite, ten minutes before and after.
    let normal = momentum.map(|x| x / norm3(momentum));
    let opposite = at.position_m.map(|x| -x / radius_m);
    let ahead = cross3(normal, opposite);
    let sun_angle = |t_s: f64| {
        let sun = trajectory.sample(t_s).unwrap().sun_position_m;
        libm::atan2(dot3(sun, ahead), dot3(sun, opposite))
    };
    let sun_rate = (sun_angle(pass.deepest_s + 600.0) - sun_angle(pass.deepest_s - 600.0)) / 1200.0;
    let arc = 2.0 * libm::acos(libm::cos(half_width) / libm::cos(pass.beta_rad));
    (arc / (orbital_rate - sun_rate), half_width)
}

/// The geometry of a season that no public source dates: its ends, the
/// number of its crossings and the time in shadow of each.
fn assert_season_follows_the_geometry(
    trajectory: &OrbitAttitudeTrajectory<'_>,
    season: &EclipseSeason,
) {
    // The model of the time in shadow has a spherical Earth.
    let options = SeasonOptions::default().with_earth(EarthShadowModel::Spherical);
    let span = season.span;
    let geometry_at = |t_s: f64| season_geometry(&trajectory.sample(t_s).unwrap(), &options);

    // Beta passes through zero in the season: its zero is found to 1 ms, and
    // beta moves by less than 2e-7 rad/s.
    assert!(span.entry_s < span.min_abs_beta_epoch_s && span.min_abs_beta_epoch_s < span.exit_s);
    assert!(span.min_abs_beta_rad < 1.0e-9);
    assert!(span.entry_beta_rad * span.exit_beta_rad < 0.0);
    // At each end the osculating orbit touches the penumbra. The end is
    // found to 1 ms, in which the Sun moves 2e-10 rad.
    for t_s in [span.entry_s, span.exit_s] {
        assert!(geometry_at(t_s).unwrap().penumbra_clearance_rad.abs() < 1.0e-9);
    }

    // One crossing for each revolution of the satellite against the Sun:
    // the first within one such revolution of the season's start and the
    // last within one of its end, so their number is within one of the
    // season's length in those revolutions. The Sun turns about the orbit
    // normal by at most 1.06 deg a day, the regression of the node
    // included, against the satellite's 720, so that revolution is within
    // 0.15 % of the orbital period.
    let period_s = geometry_at(span.entry_s).unwrap().period_s;
    let revolutions = span.duration_s() / period_s;
    assert!(
        (season.passes.len() as f64 - revolutions).abs() < 1.0 + 0.0015 * revolutions,
        "{} crossings in {revolutions} revolutions",
        season.passes.len()
    );

    // The time in shadow of every crossing at least half as long as the
    // longest, in the penumbra and in the umbra. The model takes the radius
    // and the orbital rate of the deepest instant. On an orbit of
    // eccentricity `e` both change along the crossing; the parts of first
    // order in the orbit angle are opposite on the two sides of the deepest
    // instant and cancel in the duration, and what is left is below `e w^2`
    // of it. The small-angle form of the parallax, `r w^2 / 6 d` of the
    // half-width, and the change of beta within a crossing move the
    // half-width by less than 1e-5 of itself, which a crossing half as long
    // as the longest magnifies four times.
    let kinds: [(bool, PassDuration); 2] = [
        (false, |pass| pass.duration_s),
        (true, |pass| pass.umbra_duration_s),
    ];
    for (umbra, duration) in kinds {
        let longest = season.passes.iter().map(duration).fold(0.0, f64::max);
        let mut checked = 0;
        for pass in &season.passes {
            if duration(pass) < 0.5 * longest {
                continue;
            }
            let eccentricity = geometry_at(pass.deepest_s).unwrap().eccentricity;
            let (model_s, half_width) = crossing_model_s(trajectory, pass, umbra);
            let bound = eccentricity * half_width * half_width + 1.0e-4;
            assert!(
                (duration(pass) / model_s - 1.0).abs() < bound,
                "crossing of {} s at beta {} deg, model {model_s} s",
                duration(pass),
                pass.beta_rad.to_degrees()
            );
            checked += 1;
        }
        assert!(checked > 40, "{checked} crossings checked");
    }
    // The time in shadow falls as |beta| grows, and the crossings are a
    // revolution apart: the longest is within half a revolution of beta
    // zero.
    let longest = season.longest_pass().unwrap();
    assert!((longest.deepest_s - span.min_abs_beta_epoch_s).abs() < 0.51 * period_s);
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
        let turns =
            gnss_turn_seasons(&law, &trajectory, start, end, &SeasonOptions::default()).unwrap();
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
    // The model of the time in shadow has a spherical Earth.
    let options = SeasonOptions::default().with_earth(EarthShadowModel::Spherical);
    let (new_year, february) = (gps_tdb(2025, 1, 1, 0), gps_tdb(2025, 2, 1, 0));

    let seasons =
        eclipse_seasons(&trajectory, t0 - 25.0 * DAY_S, t0 + 35.0 * DAY_S, &options).unwrap();
    assert_eq!(seasons.len(), 1);
    let span = seasons[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    // The paper places the season in January 2025 and names no day. That is
    // read here as: the season starts in January and beta passes through
    // zero in January.
    assert!(new_year < span.entry_s && span.entry_s < february);
    assert!(new_year < span.min_abs_beta_epoch_s && span.min_abs_beta_epoch_s < february);
    assert_season_follows_the_geometry(&trajectory, &seasons[0]);

    // The rate-limited turns of the GPS III law, below 5.8 deg. The paper
    // shows noon turns of this season in January, at high beta as at low,
    // and puts the rate-limited slews in "roughly two to three weeks around
    // the center of the eclipse period": read here as a turn season that
    // starts in January, holds the zero of beta, and lasts between one and a
    // half and three and a half weeks.
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None).unwrap();
    let turns = gnss_turn_seasons(
        &law,
        &trajectory,
        t0 - 25.0 * DAY_S,
        t0 + 35.0 * DAY_S,
        &SeasonOptions::default(),
    )
    .unwrap();
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert_eq!(turns.noon[0].span, turns.midnight[0].span);
    let turn = turns.noon[0].span;
    assert!(new_year < turn.entry_s && turn.entry_s < february);
    assert!(span.entry_s < turn.entry_s && turn.exit_s < span.exit_s);
    assert!(holds(&turn, span.min_abs_beta_epoch_s));
    assert!((10.5..24.5).contains(&(turn.duration_s() / DAY_S)));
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
    // The paper calls beta near zero on that day and gives no value: taken
    // here as within one degree of zero, at noon and through the day.
    assert!(beta_deg(&sample).abs() < 1.0);
    let orbit = orbit_through(&sample, t0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    for hour in [0, 6, 12, 18, 24] {
        let at = trajectory
            .sample(gps_tdb(2025, 3, 3, 0) + 3600.0 * f64::from(hour))
            .unwrap();
        assert!(beta_deg(&at).abs() < 1.0, "beta at {hour} h");
    }

    // The model of the time in shadow has a spherical Earth.
    let options = SeasonOptions::default().with_earth(EarthShadowModel::Spherical);
    let (start, end) = (t0 - 30.0 * DAY_S, t0 + 32.0 * DAY_S);
    let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!(seasons.len(), 1);
    let span = seasons[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    assert!(holds(&span, t0));
    assert_season_follows_the_geometry(&trajectory, &seasons[0]);
    // Beta is the arcsine of `sin(tilt) sin(u)`, with `tilt` the angle
    // between the orbit plane and the ecliptic and `u` the Sun's angle from
    // their line of nodes. It changes one way through a season, and for a
    // steady `u` fastest at its zero; the Sun's rate changes by less than
    // 2 % within a season. From within a degree of zero beta is therefore at
    // zero in less than one part in `|beta at the season's end|`, in degrees,
    // of the time between the zero and that end, to that 2 %.
    let zero_s = span.min_abs_beta_epoch_s;
    let to_an_end = (zero_s - span.entry_s).max(span.exit_s - zero_s);
    let at_an_end = span.entry_beta_rad.abs().min(span.exit_beta_rad.abs());
    assert!((zero_s - t0).abs() < 1.05 * to_an_end / at_an_end.to_degrees());
    // The crossings of that day, two revolutions, reach the umbra.
    let on_the_day: Vec<_> = seasons[0]
        .passes
        .iter()
        .filter(|pass| (pass.deepest_s - t0).abs() < 0.5 * DAY_S)
        .collect();
    assert!((2..=3).contains(&on_the_day.len()));
    for pass in on_the_day {
        assert!(pass.beta_rad.abs() < 1.0_f64.to_radians());
        assert!(pass.umbra_entry_s.is_some());
    }

    // The noon and midnight turns of the GPS III law apply on that day, in
    // a turn season that holds the zero of beta and lasts "roughly two to
    // three weeks", read as for SVN G074.
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None).unwrap();
    let turns =
        gnss_turn_seasons(&law, &trajectory, start, end, &SeasonOptions::default()).unwrap();
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert_eq!(turns.noon[0].span, turns.midnight[0].span);
    let turn = turns.noon[0].span;
    assert!(holds(&turn, t0) && holds(&turn, zero_s));
    assert!(span.entry_s < turn.entry_s && turn.exit_s < span.exit_s);
    assert!((10.5..24.5).contains(&(turn.duration_s() / DAY_S)));
    for beta in [turn.entry_beta_rad, turn.exit_beta_rad] {
        assert!((beta.abs().to_degrees() - 5.8).abs() < 1.0e-6);
    }
}
