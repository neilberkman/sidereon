use super::*;
use crate::astro::angles::beta_angle_from_state;
use crate::astro::attitude::gnss::{
    gnss_attitude_batch, BeidouManufacturer, GnssBlock, OrbitAttitudeTrajectory,
    BEIDOU2_ON_TO_YS_BETA_RAD, BEIDOU2_YS_TO_ON_BETA_RAD, GALILEO_FOC_TURN,
    GLONASS_M_DEFAULT_YAW_RATE_RAD_S, GPS_IIF_DEFAULT_YAW_RATE_RAD_S,
    GPS_IIR_DEFAULT_YAW_RATE_RAD_S,
};
use crate::astro::bodies::sun_moon::sun_moon_gcrs_at_tdb_seconds;
use crate::astro::constants::astro::IAU_2015_SOLAR_RADIUS_KM;
use crate::astro::constants::earth::{GM_EARTH_KM3_S2, MEAN_EARTH_RADIUS_M};
use crate::astro::events::eclipse::{orekit_earth_lighting_ratio_m, status, EclipseStatus};
use crate::astro::propagator::analytic::{
    CircularElements, EcksteinHechlerPropagator, KeplerianElements, ZonalHarmonics,
};

const DAY_S: f64 = 86_400.0;
/// 2025-01-01 12:00 TDB, in seconds past J2000.
const START_2025: f64 = 9_132.0 * DAY_S;
const SUN_RADIUS_M: f64 = IAU_2015_SOLAR_RADIUS_KM * 1000.0;
/// Margin of Orekit's eclipse detectors, rad.
const ANGULAR_MARGIN: f64 = 1.0e-10;
const ASTRONOMICAL_UNIT_M: f64 = 1.495_978_707e11;

fn deg(angle: f64) -> f64 {
    angle.to_radians()
}

fn angle_between(a: [f64; 3], b: [f64; 3]) -> f64 {
    libm::atan2(norm3(cross3(a, b)), dot3(a, b))
}

fn eckstein_hechler(
    a_km: f64,
    eccentricity: (f64, f64),
    i_deg: f64,
    raan_deg: f64,
) -> EcksteinHechlerPropagator {
    EcksteinHechlerPropagator::from_mean_elements(
        START_2025,
        CircularElements {
            a_km,
            ex: eccentricity.0,
            ey: eccentricity.1,
            i_rad: deg(i_deg),
            raan_rad: deg(raan_deg),
            mean_latitude_argument_rad: 0.4,
        },
        &ZonalHarmonics::earth(),
    )
    .unwrap()
}

fn gps_like(raan_deg: f64) -> EcksteinHechlerPropagator {
    eckstein_hechler(26_560.0, (0.003, -0.004), 55.0, raan_deg)
}

/// A two-body orbit on a fixed ellipse with the analytic Sun.
fn two_body(
    elements: KeplerianElements,
    epoch_s: f64,
) -> impl Fn(f64) -> Option<AttitudeSample> + Sync {
    let mean_motion = (GM_EARTH_KM3_S2 / (elements.a_km * elements.a_km * elements.a_km)).sqrt();
    move |t_s: f64| {
        let mut at = elements;
        at.mean_anomaly_rad = elements.mean_anomaly_rad + mean_motion * (t_s - epoch_s);
        let (position_km, velocity_km_s) = at.to_cartesian(GM_EARTH_KM3_S2).ok()?;
        Some(AttitudeSample {
            position_m: position_km.map(|x| x * 1000.0),
            velocity_m_s: velocity_km_s.map(|x| x * 1000.0),
            sun_position_m: sun_moon_gcrs_at_tdb_seconds(t_s).ok()?.sun,
        })
    }
}

/// A circular orbit in a fixed plane, with the Sun at one astronomical unit
/// and at elevation `beta_deg(days)` above that plane, `days` being the time
/// in days.
fn steered_sun(
    radius_m: f64,
    beta_deg: impl Fn(f64) -> f64 + Sync,
) -> impl Fn(f64) -> Option<AttitudeSample> + Sync {
    let mean_motion = (GM_EARTH_M3_S2 / (radius_m * radius_m * radius_m)).sqrt();
    let speed = radius_m * mean_motion;
    move |t_s: f64| {
        let (sin_u, cos_u) = (libm::sin(mean_motion * t_s), libm::cos(mean_motion * t_s));
        let beta = deg(beta_deg(t_s / DAY_S));
        let longitude = 0.3 + 2.0e-7 * t_s;
        let in_plane = ASTRONOMICAL_UNIT_M * libm::cos(beta);
        Some(AttitudeSample {
            position_m: [radius_m * cos_u, radius_m * sin_u, 0.0],
            velocity_m_s: [-speed * sin_u, speed * cos_u, 0.0],
            sun_position_m: [
                in_plane * libm::cos(longitude),
                in_plane * libm::sin(longitude),
                ASTRONOMICAL_UNIT_M * libm::sin(beta),
            ],
        })
    }
}

/// The options for comparisons with formulas of a spherical Earth.
fn spherical_earth() -> SeasonOptions {
    SeasonOptions::default().with_earth(EarthShadowModel::Spherical)
}

#[test]
fn the_default_earth_is_that_of_the_radiation_pressure_models() {
    use crate::astro::forces::SolarRadiationPressure;

    let earth = SeasonOptions::default().earth;
    assert_eq!(earth, EarthShadowModel::Wgs84Oblate);
    assert_eq!(earth, EarthShadowModel::default());
    let pressure = SolarRadiationPressure::new(1.3, 0.02).unwrap();
    assert_eq!(earth, pressure.earth_shadow_model());

    // The ellipsoid lies inside the sphere: its seasons are shorter.
    let orbit = gps_like(0.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let [oblate, sphere] = [SeasonOptions::default(), spherical_earth()].map(|options| {
        let end = START_2025 + 200.0 * DAY_S;
        eclipse_seasons(
            &trajectory,
            START_2025,
            end,
            &options.with_shadow_passes(false),
        )
        .unwrap()
    });
    assert_eq!(oblate.len(), sphere.len());
    assert!(!oblate.is_empty());
    for (oblate, sphere) in oblate.iter().zip(&sphere) {
        let cut = sphere.span.duration_s() - oblate.span.duration_s();
        assert!((60.0..14_400.0).contains(&cut), "{cut} s");
    }
}

fn lighting(sample: &AttitudeSample) -> f64 {
    orekit_earth_lighting_ratio_m(
        sample.position_m,
        sample.sun_position_m,
        EarthShadowModel::Spherical,
    )
    .unwrap()
}

/// The intervals in which a state holds, from the event finder's uniform
/// scan. An interval under way at either end of the window is left out.
fn finder_intervals<T, P>(
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    step_s: f64,
    state: P,
) -> Vec<(f64, f64)>
where
    T: AttitudeTrajectory + ?Sized,
    P: Fn(&AttitudeSample) -> bool,
{
    let changes = EventFinder::new(start_s, end_s, step_s, 1.0e-3)
        .unwrap()
        .find_state_changes(|t_s: f64| state(&trajectory.sample(t_s).unwrap()))
        .unwrap();
    let mut intervals = Vec::new();
    let mut entry = None;
    for change in changes {
        if change.next_state {
            entry = Some(change.time_seconds);
        } else if let Some(entry) = entry.take() {
            intervals.push((entry, change.time_seconds));
        }
    }
    intervals
}

/// Every interval of the event finder is a crossing of the seasons, and every
/// crossing long enough for the finder's scan to see is one of its intervals.
fn assert_passes_match_finder(
    seasons: &[EclipseSeason],
    intervals: &[(f64, f64)],
    step_s: f64,
    tolerance_s: f64,
    bounds: impl Fn(&ShadowPass) -> Option<(f64, f64)>,
) {
    let passes: Vec<(f64, f64)> = seasons
        .iter()
        .flat_map(|season| season.passes.iter().filter_map(&bounds))
        .collect();
    let matches = |a: (f64, f64), b: (f64, f64)| {
        (a.0 - b.0).abs() <= tolerance_s && (a.1 - b.1).abs() <= tolerance_s
    };
    for &interval in intervals {
        assert!(
            passes.iter().any(|&pass| matches(pass, interval)),
            "finder interval {interval:?} is not a crossing"
        );
    }
    let mut seen = 0;
    for &pass in &passes {
        if pass.1 - pass.0 > 2.0 * step_s {
            assert!(
                intervals.iter().any(|&interval| matches(pass, interval)),
                "crossing {pass:?} is not a finder interval"
            );
            seen += 1;
        }
    }
    assert!(seen > 0, "no crossing long enough for the finder's scan");
}

/// The crossings of a season follow each other revolution by revolution from
/// its entry to its exit, and all lie inside it.
fn assert_season_holds_its_passes(season: &EclipseSeason, period_s: f64) {
    let span = season.span;
    let passes = &season.passes;
    assert!(!passes.is_empty());
    let slack = 2.0e-3;
    for pass in passes {
        assert!(pass.penumbra_entry_s >= span.entry_s - slack);
        assert!(pass.penumbra_exit_s <= span.exit_s + slack);
        assert!(pass.penumbra_entry_s < pass.deepest_s && pass.deepest_s < pass.penumbra_exit_s);
        assert_eq!(
            pass.duration_s.to_bits(),
            (pass.penumbra_exit_s - pass.penumbra_entry_s).to_bits()
        );
        match (pass.umbra_entry_s, pass.umbra_exit_s) {
            (Some(entry), Some(exit)) => {
                assert!(pass.penumbra_entry_s < entry && entry < exit);
                assert!(exit < pass.penumbra_exit_s);
                assert_eq!(pass.umbra_duration_s.to_bits(), (exit - entry).to_bits());
            }
            (None, None) => assert_eq!(pass.umbra_duration_s, 0.0),
            _ => panic!("umbra entry and exit come together"),
        }
    }
    for pair in passes.windows(2) {
        let gap = pair[1].deepest_s - pair[0].deepest_s;
        assert!(
            gap > 0.5 * period_s && gap < 1.5 * period_s,
            "crossings {gap} s apart on an orbit of period {period_s} s"
        );
    }
    if span.entry_in_window {
        assert!(passes[0].penumbra_entry_s - span.entry_s < 1.1 * period_s);
    }
    if span.exit_in_window {
        assert!(span.exit_s - passes[passes.len() - 1].penumbra_exit_s < 1.1 * period_s);
    }
}

/// The time in shadow of a crossing: in the penumbra, or in the umbra.
type PassDuration = fn(&ShadowPass) -> f64;

/// Time in the Earth's shadow of a crossing on a near-circular orbit, from
/// the geometry at its deepest instant: penumbra included, or the umbra
/// alone.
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
fn crossing_model_s<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    pass: &ShadowPass,
    umbra: bool,
) -> (f64, f64) {
    let at = trajectory.sample(pass.deepest_s).unwrap();
    let radius_m = norm3(at.position_m);
    let momentum = cross3(at.position_m, at.velocity_m_s);
    let orbital_rate = norm3(momentum) / (radius_m * radius_m);
    let limb = libm::asin(MEAN_EARTH_RADIUS_M / radius_m);
    let sun = libm::asin(SUN_RADIUS_M / norm3(sub3(at.sun_position_m, at.position_m)));
    let apparent = if umbra { limb - sun } else { limb + sun };
    let half_width = apparent * (1.0 + radius_m / norm3(at.sun_position_m));
    // The Sun's angle in the orbit plane from the direction opposite the
    // satellite, ten minutes before and after.
    let normal = scale3(momentum, 1.0 / norm3(momentum));
    let opposite = scale3(at.position_m, -1.0 / radius_m);
    let ahead = cross3(normal, opposite);
    let sun_angle = |t_s: f64| {
        let sun = trajectory.sample(t_s).unwrap().sun_position_m;
        libm::atan2(dot3(sun, ahead), dot3(sun, opposite))
    };
    let sun_rate = (sun_angle(pass.deepest_s + 600.0) - sun_angle(pass.deepest_s - 600.0)) / 1200.0;
    let arc = 2.0 * libm::acos(libm::cos(half_width) / libm::cos(pass.beta_rad));
    (arc / (orbital_rate - sun_rate), half_width)
}

/// Every crossing of `season` at least half as long as its longest lasts as
/// [`crossing_model_s`] gives, in the penumbra and in the umbra. Returns the
/// number of crossings checked.
///
/// The model takes the radius and the orbital rate of the deepest instant.
/// On an orbit of eccentricity `e` both change along the crossing; the parts
/// of first order in the orbit angle are opposite on the two sides of the
/// deepest instant and cancel in the duration, and what is left is below
/// `e w^2` of it. The small-angle form of the parallax, `r w^2 / 6 d` of the
/// half-width, and the change of beta within a crossing move the half-width
/// by less than 1e-5 of itself, which a crossing half as long as the longest
/// magnifies four times.
fn assert_crossings_follow_the_model<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    season: &EclipseSeason,
) -> usize {
    let longest = |duration: PassDuration| season.passes.iter().map(duration).fold(0.0, f64::max);
    let kinds: [(bool, PassDuration); 2] = [
        (false, |pass| pass.duration_s),
        (true, |pass| pass.umbra_duration_s),
    ];
    let mut checked = 0;
    for (umbra, duration) in kinds {
        let least = 0.5 * longest(duration);
        for pass in season.passes.iter().filter(|pass| duration(pass) >= least) {
            let eccentricity = season_geometry(
                &trajectory.sample(pass.deepest_s).unwrap(),
                &SeasonOptions::default(),
            )
            .unwrap()
            .eccentricity;
            let (model_s, half_width) = crossing_model_s(trajectory, pass, umbra);
            let bound = eccentricity * half_width * half_width + 1.0e-4;
            assert!(
                (duration(pass) / model_s - 1.0).abs() < bound,
                "crossing of {} s at beta {} deg, model {model_s} s",
                duration(pass),
                pass.beta_rad.to_degrees()
            );
            checked += usize::from(!umbra);
        }
    }
    checked
}

fn circular_sample(radius_m: f64, beta_rad: f64, sun_distance_m: f64) -> AttitudeSample {
    let speed = (GM_EARTH_M3_S2 / radius_m).sqrt();
    let (sin_u, cos_u) = (libm::sin(1.1), libm::cos(1.1));
    let (sin_l, cos_l) = (libm::sin(0.7), libm::cos(0.7));
    AttitudeSample {
        position_m: [radius_m * cos_u, radius_m * sin_u, 0.0],
        velocity_m_s: [-speed * sin_u, speed * cos_u, 0.0],
        sun_position_m: [
            sun_distance_m * libm::cos(beta_rad) * cos_l,
            sun_distance_m * libm::cos(beta_rad) * sin_l,
            sun_distance_m * libm::sin(beta_rad),
        ],
    }
}

#[test]
fn circular_orbit_clearance_is_that_of_orbit_midnight() {
    for radius_m in [6.778e6, 2.656e7, 4.2164e7] {
        for beta_deg in [0.0, 0.3, 5.0, 13.0, 14.5, -20.0, 60.0, -80.0, 90.0] {
            for sun_distance_m in [1.471e11, 1.521e11] {
                let beta = deg(beta_deg);
                let sample = circular_sample(radius_m, beta, sun_distance_m);
                let geometry = season_geometry(&sample, &spherical_earth()).unwrap();

                // Orbit midnight: the point of the orbit opposite the Sun's
                // projection on the orbit plane.
                let midnight = [-radius_m * libm::cos(0.7), -radius_m * libm::sin(0.7), 0.0];
                let to_sun = sub3(sample.sun_position_m, midnight);
                let separation = angle_between(to_sun, scale3(midnight, -1.0));
                let limb = libm::asin(MEAN_EARTH_RADIUS_M / radius_m);
                let sun_radius = libm::asin(SUN_RADIUS_M / norm3(to_sun));
                let penumbra = separation - limb - sun_radius + ANGULAR_MARGIN;
                let umbra = separation - limb + sun_radius - ANGULAR_MARGIN;

                assert!((geometry.beta_rad - beta).abs() < 1.0e-14);
                // The angle of `astro::angles`, in degrees.
                let from_state = beta_angle_from_state(
                    sample.position_m,
                    sample.velocity_m_s,
                    sample.sun_position_m,
                )
                .unwrap();
                assert!((geometry.beta_rad.to_degrees() - from_state).abs() < 1.0e-9);
                // At the satellite itself the orbit is no deeper than its
                // clearance.
                assert!(geometry.penumbra_clearance_rad <= geometry.penumbra_function_rad);
                assert!(geometry.umbra_clearance_rad <= geometry.umbra_function_rad);
                assert!(
                    geometry.umbra_function_rad - geometry.penumbra_function_rad > 2.0 * 0.0045
                );
                assert!(
                    (geometry.penumbra_clearance_rad - penumbra).abs() < 1.0e-10,
                    "{radius_m} {beta_deg}: {} vs {penumbra}",
                    geometry.penumbra_clearance_rad
                );
                assert!((geometry.umbra_clearance_rad - umbra).abs() < 1.0e-10);
                // To the parallax of the orbit radius the limit is the
                // Earth's apparent radius widened or narrowed by the Sun's.
                let parallax = radius_m / sun_distance_m;
                assert!(
                    (geometry.penumbra_clearance_rad - (beta.abs() - limb - sun_radius)).abs()
                        < 1.01 * parallax + 1.0e-9
                );
                assert!(geometry.eccentricity < 1.0e-12);
                let mean_motion = (GM_EARTH_M3_S2 / (radius_m * radius_m * radius_m)).sqrt();
                assert!((geometry.period_s * mean_motion / TAU - 1.0).abs() < 1.0e-12);
                let rates = [geometry.noon_rate_rad_s, geometry.midnight_rate_rad_s];
                if beta_deg == 90.0 {
                    // With the Sun along the orbit normal the orbit has no
                    // noon and no midnight.
                    assert_eq!(rates, [None, None]);
                } else {
                    for rate in rates {
                        assert!((rate.unwrap() / mean_motion - 1.0).abs() < 1.0e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn circular_limits_for_gps_and_geostationary_orbits() {
    // Beta at which the clearance changes sign, by bisection.
    let limit = |radius_m: f64, umbra: bool| {
        let (mut low, mut high) = (0.0_f64, deg(30.0));
        for _ in 0..60 {
            let mid = 0.5 * (low + high);
            let geometry = season_geometry(
                &circular_sample(radius_m, mid, 1.495_978_707e11),
                &spherical_earth(),
            )
            .unwrap();
            let clearance = if umbra {
                geometry.umbra_clearance_rad
            } else {
                geometry.penumbra_clearance_rad
            };
            if clearance < 0.0 {
                low = mid;
            } else {
                high = mid;
            }
        }
        low.to_degrees()
    };
    assert!((limit(2.656e7, false) - 14.15).abs() < 0.01);
    assert!((limit(2.656e7, true) - 13.61).abs() < 0.01);
    assert!((limit(4.2164e7, false) - 8.96).abs() < 0.01);
    assert!((limit(4.2164e7, true) - 8.43).abs() < 0.01);
}

#[test]
fn eccentric_orbit_clearance_is_the_least_over_the_orbit() {
    let elements = KeplerianElements {
        a_km: 20_000.0,
        e: 0.6,
        i_rad: deg(40.0),
        raan_rad: deg(30.0),
        arg_perigee_rad: deg(100.0),
        mean_anomaly_rad: 1.0,
    };
    let (position_km, velocity_km_s) = elements.to_cartesian(GM_EARTH_KM3_S2).unwrap();
    let mut reaches_penumbra = 0;
    for month in 0..12 {
        let sun = sun_moon_gcrs_at_tdb_seconds(START_2025 + 30.4 * DAY_S * f64::from(month))
            .unwrap()
            .sun;
        let sample = AttitudeSample {
            position_m: position_km.map(|x| x * 1000.0),
            velocity_m_s: velocity_km_s.map(|x| x * 1000.0),
            sun_position_m: sun,
        };
        let geometry = season_geometry(&sample, &spherical_earth()).unwrap();
        assert!((geometry.eccentricity - 0.6).abs() < 1.0e-12);

        // A dense scan of the ellipse in eccentric anomaly.
        let (mut penumbra, mut umbra) = (f64::INFINITY, f64::INFINITY);
        let mut lit_everywhere = true;
        let points = 20_000;
        for index in 0..points {
            let eccentric_anomaly = TAU * f64::from(index) / f64::from(points);
            let mut at = elements;
            at.mean_anomaly_rad = eccentric_anomaly - 0.6 * libm::sin(eccentric_anomaly);
            let (point_km, _) = at.to_cartesian(GM_EARTH_KM3_S2).unwrap();
            let point = point_km.map(|x| x * 1000.0);
            let g = |umbra| {
                switching_function(point, sun, EarthShadowModel::Spherical, umbra, None).unwrap()
            };
            penumbra = penumbra.min(g(false));
            umbra = umbra.min(g(true));
            lit_everywhere &=
                orekit_earth_lighting_ratio_m(point, sun, EarthShadowModel::Spherical).unwrap()
                    == 1.0;
        }
        for (clearance, scanned) in [
            (geometry.penumbra_clearance_rad, penumbra),
            (geometry.umbra_clearance_rad, umbra),
        ] {
            assert!(
                clearance <= scanned + 1.0e-12,
                "{clearance} above {scanned}"
            );
            assert!(clearance >= scanned - 1.0e-6, "{clearance} below {scanned}");
        }
        if geometry.penumbra_clearance_rad.abs() > 1.0e-5 {
            assert_eq!(geometry.penumbra_clearance_rad < 0.0, !lit_everywhere);
        }
        reaches_penumbra += usize::from(geometry.penumbra_clearance_rad < 0.0);
    }
    assert!(reaches_penumbra > 0 && reaches_penumbra < 12);
}

#[test]
fn an_eccentric_orbit_has_its_rates_at_noon_and_midnight() {
    let elements = KeplerianElements {
        a_km: 20_000.0,
        e: 0.6,
        i_rad: deg(40.0),
        raan_rad: deg(30.0),
        arg_perigee_rad: deg(100.0),
        mean_anomaly_rad: 1.0,
    };
    let state = |mean_anomaly_rad: f64| {
        let mut at = elements;
        at.mean_anomaly_rad = mean_anomaly_rad;
        let (position_km, velocity_km_s) = at.to_cartesian(GM_EARTH_KM3_S2).unwrap();
        (
            position_km.map(|x| x * 1000.0),
            velocity_km_s.map(|x| x * 1000.0),
        )
    };
    let (position_m, velocity_m_s) = state(1.0);
    let sun = sun_moon_gcrs_at_tdb_seconds(START_2025).unwrap().sun;
    let geometry = season_geometry(
        &AttitudeSample {
            position_m,
            velocity_m_s,
            sun_position_m: sun,
        },
        &SeasonOptions::default(),
    )
    .unwrap();

    // The radius of the ellipse at true anomaly `nu` is `p / (1 + e cos nu)`
    // and the orbital rate there `|r x v| / radius^2`. Orbit noon is at the
    // true anomaly of the Sun's projection on the orbit plane, counted from
    // the perigee, and orbit midnight half a revolution on.
    let momentum = cross3(position_m, velocity_m_s);
    let normal = scale3(momentum, 1.0 / norm3(momentum));
    let (perigee_m, _) = state(0.0);
    let toward_perigee = scale3(perigee_m, 1.0 / norm3(perigee_m));
    let ahead_of_perigee = cross3(normal, toward_perigee);
    let noon_anomaly = libm::atan2(dot3(sun, ahead_of_perigee), dot3(sun, toward_perigee));
    let rate_at = |true_anomaly: f64| {
        let radius_m = 2.0e7 * (1.0 - 0.36) / (1.0 + 0.6 * libm::cos(true_anomaly));
        norm3(momentum) / (radius_m * radius_m)
    };
    let noon = geometry.noon_rate_rad_s.unwrap();
    let midnight = geometry.midnight_rate_rad_s.unwrap();
    assert!((noon / rate_at(noon_anomaly) - 1.0).abs() < 1.0e-12);
    assert!((midnight / rate_at(noon_anomaly + PI) - 1.0).abs() < 1.0e-12);
    assert!((noon / midnight - 1.0).abs() > 0.1);
}

#[test]
fn an_orbit_with_the_sun_along_its_normal_has_no_noon() {
    let elements = KeplerianElements {
        a_km: 20_000.0,
        e: 0.6,
        i_rad: deg(40.0),
        raan_rad: deg(30.0),
        arg_perigee_rad: deg(100.0),
        mean_anomaly_rad: 0.0,
    };
    let state = |eccentric_anomaly: f64| {
        let mut at = elements;
        at.mean_anomaly_rad = eccentric_anomaly - 0.6 * libm::sin(eccentric_anomaly);
        let (position_km, velocity_km_s) = at.to_cartesian(GM_EARTH_KM3_S2).unwrap();
        (
            position_km.map(|x| x * 1000.0),
            velocity_km_s.map(|x| x * 1000.0),
        )
    };
    let options = spherical_earth();
    let (perigee_m, perigee_velocity) = state(0.0);
    let momentum = cross3(perigee_m, perigee_velocity);
    let normal = scale3(momentum, 1.0 / norm3(momentum));
    let sun = scale3(normal, ASTRONOMICAL_UNIT_M);
    // With the Sun on the normal the penumbra function over the orbit is
    // least where the Earth's limb is widest, at the perigee.
    let at_perigee =
        switching_function(perigee_m, sun, EarthShadowModel::Spherical, false, None).unwrap();

    // The satellite at true anomalies of 0, 90 and 180 deg: eccentric
    // anomalies of 0, 2 atan(sqrt((1 - e) / (1 + e))) and pi.
    for eccentric_anomaly in [0.0, 2.0 * libm::atan(0.5), PI] {
        let (position_m, velocity_m_s) = state(eccentric_anomaly);
        let geometry = season_geometry(
            &AttitudeSample {
                position_m,
                velocity_m_s,
                sun_position_m: sun,
            },
            &options,
        )
        .unwrap();
        assert_eq!(geometry.noon_rate_rad_s, None);
        assert_eq!(geometry.midnight_rate_rad_s, None);
        // Everything else is defined, and belongs to the orbit whatever the
        // satellite's place on it.
        assert!((geometry.beta_rad - FRAC_PI_2).abs() < 1.0e-12);
        assert!((geometry.eccentricity - 0.6).abs() < 1.0e-12);
        assert!((geometry.penumbra_clearance_rad - at_perigee).abs() < 1.0e-12);
        assert!(geometry.umbra_clearance_rad > geometry.penumbra_clearance_rad);
    }

    // A rate-limited turn compares |beta| with atan(orbital rate / yaw rate)
    // at orbit noon. With the Sun 5e-13 rad off the normal the orbit has no
    // noon, |beta| is pi/2 - 5e-13 and tan|beta| is 2e12. The rates of the
    // perigee (radius 8000 km) and the apogee (32000 km) are 16 to 1.
    let (position_m, velocity_m_s) = state(1.3);
    let toward_perigee = scale3(perigee_m, 1.0 / norm3(perigee_m));
    let tilted = AttitudeSample {
        position_m,
        velocity_m_s,
        sun_position_m: add3(sun, scale3(toward_perigee, 5.0e-13 * ASTRONOMICAL_UNIT_M)),
    };
    assert_eq!(
        season_geometry(&tilted, &options).unwrap().noon_rate_rad_s,
        None
    );
    let geometry = Geometry::from_sample(&tilted, None, GM_EARTH_M3_S2).unwrap();
    let rate_at = |radius_m: f64| geometry.momentum / (radius_m * radius_m);
    let (perigee_rate, apogee_rate) = (rate_at(8.0e6), rate_at(3.2e7));
    // A yaw rate whose limit is above |beta| at the perigee (the ratio of
    // the rates is 8e12) and below it at the apogee (5e11): whether a turn
    // is due depends on where noon is, and that is undefined.
    let between = (perigee_rate * apogee_rate).sqrt() / 2.0e12;
    for noon in [true, false] {
        assert!(matches!(
            geometry.yaw_rate_margin(between, noon),
            Err(SeasonError::DegenerateGeometry { t_s: None, .. })
        ));
        // Ten times the yaw rate: no turn wherever noon is.
        let no_turn = geometry.yaw_rate_margin(10.0 * between, noon).unwrap();
        assert!((0.0..1.0e-12).contains(&no_turn), "{no_turn}");
        // A tenth of it: a turn wherever noon is.
        let turn = geometry.yaw_rate_margin(0.1 * between, noon).unwrap();
        assert!(turn < 0.0 && turn > -1.0e-12, "{turn}");
        // The yaw rate of a GPS IIR satellite: no turn, by the margin of
        // the perigee, where the limit is highest.
        let gps = geometry
            .yaw_rate_margin(GPS_IIR_DEFAULT_YAW_RATE_RAD_S, noon)
            .unwrap();
        let at_perigee = libm::atan(perigee_rate / GPS_IIR_DEFAULT_YAW_RATE_RAD_S);
        assert!((gps - (geometry.beta.abs() - at_perigee)).abs() < 1.0e-12);
        assert!(gps > deg(70.0));
    }

    // A window that starts with the Sun on the normal of a GPS orbit has no
    // rate-limited turn season, and the search does not fail.
    let trajectory = steered_sun(2.656e7, |days| 90.0 - days);
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIIR, None).unwrap();
    let turns = gnss_turn_seasons(
        &law,
        &trajectory,
        0.0,
        3.0 * DAY_S,
        &SeasonOptions::default(),
    )
    .unwrap();
    assert!(turns.noon.is_empty() && turns.midnight.is_empty());
}

#[test]
fn gps_seasons_bracket_the_event_finder_shadow_intervals() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let (start, end) = (START_2025, START_2025 + 400.0 * DAY_S);
    let seasons = eclipse_seasons(&trajectory, start, end, &spherical_earth()).unwrap();
    let period_s = season_geometry(&trajectory.sample(start).unwrap(), &spherical_earth())
        .unwrap()
        .period_s;

    // Two seasons a year, about seven weeks each, bounded near 14 deg.
    assert_eq!(seasons.len(), 2);
    for season in &seasons {
        let span = season.span;
        assert!(span.entry_in_window && span.exit_in_window);
        assert!((44.0..54.0).contains(&(span.duration_s() / DAY_S)));
        for beta in [span.entry_beta_rad, span.exit_beta_rad] {
            assert!((beta.abs().to_degrees() - 14.15).abs() < 0.1);
        }
        assert!(span.entry_beta_rad * span.exit_beta_rad < 0.0);
        assert!(span.min_abs_beta_rad < 1.0e-9);
        assert!(span.entry_s < span.min_abs_beta_epoch_s);
        assert!(span.min_abs_beta_epoch_s < span.exit_s);
        assert_season_holds_its_passes(season, period_s);
        assert!(assert_crossings_follow_the_model(&trajectory, season) > 60);
        // The longest crossing is at the least |beta|, below an hour.
        let longest = season.longest_pass().unwrap();
        assert!((longest.deepest_s - span.min_abs_beta_epoch_s).abs() < period_s);
        assert!((3300.0..3500.0).contains(&longest.duration_s));
        assert!((3150.0..longest.duration_s).contains(&longest.umbra_duration_s));
        // The crossings at the ends of the season stay in the penumbra.
        assert!(season.passes[0].umbra_entry_s.is_none());
        assert!(season.passes[season.passes.len() - 1]
            .umbra_entry_s
            .is_none());
    }

    // The event finder on the lighting ratio, over the whole window.
    let step_s = 240.0;
    let penumbra = finder_intervals(&trajectory, start, end, step_s, |sample| {
        lighting(sample) < 1.0
    });
    let umbra = finder_intervals(&trajectory, start, end, step_s, |sample| {
        lighting(sample) <= 0.0
    });
    assert!(penumbra.len() > 180);
    assert_passes_match_finder(&seasons, &penumbra, step_s, 2.5e-3, |pass| {
        Some((pass.penumbra_entry_s, pass.penumbra_exit_s))
    });
    assert_passes_match_finder(&seasons, &umbra, step_s, 2.5e-3, |pass| {
        pass.umbra_entry_s.zip(pass.umbra_exit_s)
    });
    // No shadow outside the seasons.
    for &(entry, exit) in &penumbra {
        assert!(seasons
            .iter()
            .any(|season| season.span.entry_s <= entry && exit <= season.span.exit_s));
    }

    // The conical shadow of `status` has its own cone and solar radius; its
    // intervals are the same crossings within a second.
    let conical = finder_intervals(&trajectory, start, end, step_s, |sample| {
        status(
            sample.position_m.map(|x| x / 1000.0),
            sample.sun_position_m.map(|x| x / 1000.0),
        )
        .unwrap()
            != EclipseStatus::Sunlit
    });
    assert_passes_match_finder(&seasons, &conical, step_s + 2.0, 1.0, |pass| {
        Some((pass.penumbra_entry_s, pass.penumbra_exit_s))
    });
}

#[test]
fn low_orbit_seasons_stop_where_beta_exceeds_the_limit() {
    // A 420 km orbit at 51.6 deg: beta reaches 75 deg near the solstices,
    // above the 70 deg at which the orbit clears the shadow.
    let orbit = eckstein_hechler(6_798.0, (0.0005, 0.0003), 51.6, 250.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let (start, end) = (START_2025 + 140.0 * DAY_S, START_2025 + 215.0 * DAY_S);
    let options = spherical_earth();
    let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    let period_s = season_geometry(&trajectory.sample(start).unwrap(), &options)
        .unwrap()
        .period_s;
    assert!(seasons.len() >= 2, "{} seasons", seasons.len());
    assert!(!seasons[0].span.entry_in_window);
    assert!(!seasons[seasons.len() - 1].span.exit_in_window);
    for season in &seasons {
        assert_season_holds_its_passes(season, period_s);
        let span = season.span;
        for (in_window, beta) in [
            (span.entry_in_window, span.entry_beta_rad),
            (span.exit_in_window, span.exit_beta_rad),
        ] {
            if in_window {
                assert!((beta.abs().to_degrees() - 69.9).abs() < 0.5, "{beta}");
            }
        }
    }
    for pair in seasons.windows(2) {
        assert!(pair[1].span.entry_s - pair[0].span.exit_s >= period_s);
    }

    let step_s = 30.0;
    let penumbra = finder_intervals(&trajectory, start, end, step_s, |sample| {
        lighting(sample) < 1.0
    });
    assert!(penumbra.len() > 900);
    assert_passes_match_finder(&seasons, &penumbra, step_s, 2.5e-3, |pass| {
        Some((pass.penumbra_entry_s, pass.penumbra_exit_s))
    });
    for &(entry, exit) in &penumbra {
        assert!(seasons
            .iter()
            .any(|season| season.span.entry_s <= entry && exit <= season.span.exit_s));
    }
}

#[test]
fn eccentric_orbit_seasons_bracket_the_event_finder_shadow_intervals() {
    let elements = KeplerianElements {
        a_km: 20_000.0,
        e: 0.6,
        i_rad: deg(40.0),
        raan_rad: deg(30.0),
        arg_perigee_rad: deg(100.0),
        mean_anomaly_rad: 1.0,
    };
    let trajectory = two_body(elements, START_2025);
    let options = spherical_earth();
    let period_s = season_geometry(&trajectory(START_2025).unwrap(), &options)
        .unwrap()
        .period_s;

    // The limits of beta differ with the direction of the perigee from the
    // Sun: no single |beta| bounds the seasons of an eccentric orbit.
    let spans_only = options.with_shadow_passes(false);
    let long = eclipse_seasons(
        &trajectory,
        START_2025,
        START_2025 + 640.0 * DAY_S,
        &spans_only,
    )
    .unwrap();
    assert_eq!(long.len(), 3);
    // At each end of a season the orbit touches the penumbra: over a scan of
    // the ellipse in eccentric anomaly, with the Sun of that instant, the
    // least penumbra function is zero. The end is found to 1 ms, in which
    // the Sun moves 2e-10 rad. The scan's points are 3.1e-4 rad apart, so
    // the lowest of them is within half the function's second derivative
    // (below 10 on this orbit) times the square of 1.6e-4 rad of the least
    // value: 1.3e-7 rad.
    let least_over_the_ellipse = |t_s: f64| {
        let sun = sun_moon_gcrs_at_tdb_seconds(t_s).unwrap().sun;
        let points = 20_000;
        (0..points)
            .map(|index| {
                let eccentric_anomaly = TAU * f64::from(index) / f64::from(points);
                let mut at = elements;
                at.mean_anomaly_rad = eccentric_anomaly - 0.6 * libm::sin(eccentric_anomaly);
                let (point_km, _) = at.to_cartesian(GM_EARTH_KM3_S2).unwrap();
                let point = point_km.map(|x| x * 1000.0);
                switching_function(point, sun, EarthShadowModel::Spherical, false, None).unwrap()
            })
            .fold(f64::INFINITY, f64::min)
    };
    let (mut entries, mut exits) = (Vec::new(), Vec::new());
    for season in &long {
        let span = season.span;
        if span.entry_in_window {
            assert!(least_over_the_ellipse(span.entry_s).abs() < 2.0e-7);
            entries.push(span.entry_beta_rad.abs().to_degrees());
        }
        if span.exit_in_window {
            assert!(least_over_the_ellipse(span.exit_s).abs() < 2.0e-7);
            exits.push(span.exit_beta_rad.abs().to_degrees());
        }
    }
    assert_eq!((entries.len(), exits.len()), (2, 2));
    // On this orbit a season starts and ends more than a degree of |beta|
    // apart.
    for entry in &entries {
        for exit in &exits {
            assert!((entry - exit).abs() > 1.0, "{entries:?} {exits:?}");
        }
    }

    // The end of the first season and the start of the second.
    let (start, end) = (START_2025 + 150.0 * DAY_S, START_2025 + 290.0 * DAY_S);
    let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!(seasons.len(), 2);
    assert!(!seasons[0].span.entry_in_window && seasons[0].span.exit_in_window);
    assert!(seasons[1].span.entry_in_window && !seasons[1].span.exit_in_window);
    assert!((seasons[0].span.exit_s - long[0].span.exit_s).abs() < 2.0e-3);
    assert!((seasons[1].span.entry_s - long[1].span.entry_s).abs() < 2.0e-3);
    for season in &seasons {
        assert_season_holds_its_passes(season, period_s);
    }

    let step_s = 60.0;
    let penumbra = finder_intervals(&trajectory, start, end, step_s, |sample| {
        lighting(sample) < 1.0
    });
    assert!(penumbra.len() > 100);
    assert_passes_match_finder(&seasons, &penumbra, step_s, 2.5e-3, |pass| {
        Some((pass.penumbra_entry_s, pass.penumbra_exit_s))
    });
    for &(entry, exit) in &penumbra {
        assert!(seasons
            .iter()
            .any(|season| season.span.entry_s <= entry && exit <= season.span.exit_s));
    }
}

#[test]
fn geostationary_seasons_are_centred_on_the_equinoxes() {
    let elements = KeplerianElements {
        a_km: 42_164.17,
        e: 0.0,
        i_rad: 0.0,
        raan_rad: 0.0,
        arg_perigee_rad: 0.0,
        mean_anomaly_rad: 0.3,
    };
    let trajectory = two_body(elements, START_2025);
    let options = spherical_earth();
    let seasons = eclipse_seasons(
        &trajectory,
        START_2025,
        START_2025 + 365.0 * DAY_S,
        &options,
    )
    .unwrap();
    assert_eq!(seasons.len(), 2);

    // The equinoxes of 2025: 20 March 09:01 UTC and 22 September 18:19 UTC,
    // 69.184 s behind TDB. The orbit lies in the GCRS equator, which the
    // Sun crosses within half a day of the equinox of date.
    let utc = |day_of_2025: f64, hour: f64, minute: f64| {
        START_2025 + (day_of_2025 - 1.0) * DAY_S + (hour - 12.0) * 3600.0 + minute * 60.0 + 69.184
    };
    let equinoxes = [utc(79.0, 9.0, 1.0), utc(265.0, 18.0, 19.0)];
    let radius_m = 4.216_417e7;
    let mean_motion = (GM_EARTH_M3_S2 / (radius_m * radius_m * radius_m)).sqrt();
    for (season, equinox) in seasons.iter().zip(equinoxes) {
        let span = season.span;
        assert!(span.entry_in_window && span.exit_in_window);
        assert!(span.min_abs_beta_rad < 1.0e-9);
        assert!((span.min_abs_beta_epoch_s - equinox).abs() < 0.5 * DAY_S);
        // About 23 days either side of the equinox.
        assert!((45.0..47.5).contains(&(span.duration_s() / DAY_S)));
        assert!(((span.entry_s + span.exit_s) * 0.5 - equinox).abs() < DAY_S);
        for beta in [span.entry_beta_rad, span.exit_beta_rad] {
            assert!((beta.abs().to_degrees() - 8.96).abs() < 0.02);
        }
        assert_season_holds_its_passes(season, TAU / mean_motion);

        // The crossings last as the shadow's width and the satellite's rate
        // against the Sun give; the longest is the one nearest beta zero.
        assert!(assert_crossings_follow_the_model(&trajectory, season) > 30);
        let longest = season.longest_pass().unwrap();
        assert!((longest.deepest_s - span.min_abs_beta_epoch_s).abs() < 0.51 * TAU / mean_motion);
        assert!((4250.0..4330.0).contains(&longest.duration_s));
        assert!((4000.0..4080.0).contains(&longest.umbra_duration_s));
    }
}

#[test]
fn fixed_beta_limit_bounds_the_season_at_that_beta() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let limit = deg(13.5);
    let options =
        SeasonOptions::default().with_limit(EclipseSeasonLimit::Beta { limit_rad: limit });
    let (start, end) = (START_2025, START_2025 + 200.0 * DAY_S);
    let seasons = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!(seasons.len(), 1);
    let span = seasons[0].span;
    // Beta moves by at most 1.2e-7 rad/s, so 1 ms is 1.2e-10 rad.
    assert!((span.entry_beta_rad.abs() - limit).abs() < 2.0e-10);
    assert!((span.exit_beta_rad.abs() - limit).abs() < 2.0e-10);
    assert!(seasons[0]
        .passes
        .iter()
        .all(|pass| span.entry_s <= pass.deepest_s && pass.deepest_s <= span.exit_s));

    // The umbra season lies inside the penumbra season.
    let penumbra = eclipse_seasons(&trajectory, start, end, &SeasonOptions::default()).unwrap();
    let options = SeasonOptions::default().with_limit(EclipseSeasonLimit::Umbra);
    let umbra = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!((penumbra.len(), umbra.len()), (1, 1));
    assert!(penumbra[0].span.entry_s < umbra[0].span.entry_s);
    assert!(umbra[0].span.exit_s < penumbra[0].span.exit_s);
    assert!((umbra[0].span.entry_beta_rad.abs().to_degrees() - 13.61).abs() < 0.1);
    // Every crossing that reaches the umbra is deepest inside the umbra
    // season, and the umbra season lists no crossing from outside it.
    let with_umbra: Vec<_> = penumbra[0]
        .passes
        .iter()
        .filter(|pass| pass.umbra_entry_s.is_some())
        .collect();
    assert_eq!(with_umbra.len(), umbra[0].passes.len());
    for (a, b) in with_umbra.iter().zip(&umbra[0].passes) {
        assert_eq!(**a, *b);
    }
    assert!(umbra[0].span.entry_s <= with_umbra[0].deepest_s);
    assert!(with_umbra[with_umbra.len() - 1].deepest_s <= umbra[0].span.exit_s);

    // Without the crossings the spans are the same.
    let options = SeasonOptions::default().with_shadow_passes(false);
    let bare = eclipse_seasons(&trajectory, start, end, &options).unwrap();
    assert_eq!(bare.len(), 1);
    assert_eq!(bare[0].span, penumbra[0].span);
    assert!(bare[0].passes.is_empty());
    assert!(bare[0].longest_pass().is_none());
}

#[test]
fn a_season_under_way_is_cut_at_the_window() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default();
    let whole = eclipse_seasons(
        &trajectory,
        START_2025,
        START_2025 + 200.0 * DAY_S,
        &options,
    )
    .unwrap();
    let span = whole[0].span;
    let (inside_a, inside_b) = (span.entry_s + 5.3 * DAY_S, span.exit_s - 7.1 * DAY_S);

    let cut = eclipse_seasons(&trajectory, inside_a, inside_b, &options).unwrap();
    assert_eq!(cut.len(), 1);
    let cut_span = cut[0].span;
    assert_eq!((cut_span.entry_s, cut_span.exit_s), (inside_a, inside_b));
    assert!(!cut_span.entry_in_window && !cut_span.exit_in_window);
    assert!(cut_span.min_abs_beta_rad < 1.0e-9);
    assert!((cut_span.min_abs_beta_epoch_s - span.min_abs_beta_epoch_s).abs() < 2.0e-3);
    // The crossings wholly inside the window are those of the whole season.
    let expected: Vec<_> = whole[0]
        .passes
        .iter()
        .filter(|pass| pass.penumbra_entry_s > inside_a && pass.penumbra_exit_s < inside_b)
        .collect();
    assert_eq!(cut[0].passes.len(), expected.len());
    for (a, b) in cut[0].passes.iter().zip(expected) {
        assert!((a.penumbra_entry_s - b.penumbra_entry_s).abs() < 2.0e-3);
        assert!((a.penumbra_exit_s - b.penumbra_exit_s).abs() < 2.0e-3);
    }

    // A window that ends before beta reaches zero: the least |beta| is at
    // its end.
    let early = eclipse_seasons(
        &trajectory,
        span.entry_s - DAY_S,
        span.entry_s + 4.0 * DAY_S,
        &options,
    )
    .unwrap();
    assert_eq!(early.len(), 1);
    assert!(early[0].span.entry_in_window && !early[0].span.exit_in_window);
    assert!((early[0].span.entry_s - span.entry_s).abs() < 2.0e-3);
    assert_eq!(early[0].span.min_abs_beta_epoch_s, early[0].span.exit_s);
    assert_eq!(
        early[0].span.min_abs_beta_rad,
        early[0].span.exit_beta_rad.abs()
    );

    // A window outside every season.
    let none = eclipse_seasons(
        &trajectory,
        span.exit_s + DAY_S,
        span.exit_s + 30.0 * DAY_S,
        &options,
    )
    .unwrap();
    assert!(none.is_empty());
}

/// Whether the seasons of `[start_s, end_s]` hold a crossing with the entry
/// and exit of `pass`.
fn window_holds_pass<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    pass: &ShadowPass,
) -> bool {
    eclipse_seasons(trajectory, start_s, end_s, &SeasonOptions::default())
        .unwrap()
        .iter()
        .flat_map(|season| &season.passes)
        .any(|found| {
            (found.penumbra_entry_s - pass.penumbra_entry_s).abs() < 2.0e-3
                && (found.penumbra_exit_s - pass.penumbra_exit_s).abs() < 2.0e-3
        })
}

#[test]
fn crossings_in_the_first_and_last_step_of_a_window_are_found() {
    // A GPS orbit: the shadow search steps by a sixteenth of the period,
    // 2670 s. The crossings at the ends of a season are shorter than that.
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let whole = eclipse_seasons(
        &trajectory,
        START_2025,
        START_2025 + 200.0 * DAY_S,
        &SeasonOptions::default(),
    )
    .unwrap();
    let short: Vec<ShadowPass> = whole[0]
        .passes
        .iter()
        .copied()
        .filter(|pass| pass.duration_s < 2600.0)
        .collect();
    assert!(short.len() >= 6, "{} short crossings", short.len());
    assert!(short.iter().any(|pass| pass.umbra_entry_s.is_some()));
    for pass in &short {
        let (entry, exit) = (pass.penumbra_entry_s, pass.penumbra_exit_s);
        // A window of one step around the crossing.
        assert!(
            window_holds_pass(&trajectory, entry - 100.0, exit + 100.0, pass),
            "crossing of {} s alone in its window",
            pass.duration_s
        );
        // Two days that start just before the crossing, or end just after.
        for margin in [30.0, 300.0, 1200.0] {
            let start = entry - margin;
            assert!(
                window_holds_pass(&trajectory, start, start + 2.0 * DAY_S, pass),
                "crossing of {} s, {margin} s after the window start",
                pass.duration_s
            );
            let end = exit + margin;
            assert!(
                window_holds_pass(&trajectory, end - 2.0 * DAY_S, end, pass),
                "crossing of {} s, {margin} s before the window end",
                pass.duration_s
            );
        }
    }

    // A geostationary orbit: the step is 5385 s and every crossing is
    // shorter. One-day windows that start five minutes before a crossing.
    let elements = KeplerianElements {
        a_km: 42_164.17,
        e: 0.0,
        i_rad: 0.0,
        raan_rad: 0.0,
        arg_perigee_rad: 0.0,
        mean_anomaly_rad: 0.3,
    };
    let trajectory = two_body(elements, START_2025);
    let spring = eclipse_seasons(
        &trajectory,
        START_2025 + 40.0 * DAY_S,
        START_2025 + 110.0 * DAY_S,
        &SeasonOptions::default(),
    )
    .unwrap();
    assert_eq!(spring.len(), 1);
    assert!(spring[0].passes.len() > 40);
    for pass in &spring[0].passes {
        assert!(pass.duration_s < 4400.0);
        let start = pass.penumbra_entry_s - 300.0;
        assert!(
            window_holds_pass(&trajectory, start, start + DAY_S, pass),
            "crossing at {} s",
            pass.penumbra_entry_s
        );
        let end = pass.penumbra_exit_s + 300.0;
        assert!(
            window_holds_pass(&trajectory, end - DAY_S, end, pass),
            "crossing at {} s",
            pass.penumbra_entry_s
        );
    }
}

/// A window of one instant gives the season under way at it, and none outside one.
#[test]
fn a_window_with_equal_ends_is_one_instant() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions {
        shadow_passes: false,
        ..SeasonOptions::default()
    };
    let end = START_2025 + 200.0 * DAY_S;
    let seasons = eclipse_seasons(&trajectory, START_2025, end, &options).unwrap();
    let season = seasons
        .iter()
        .map(|season| season.span)
        .find(|span| span.entry_in_window && span.exit_in_window)
        .expect("a whole season");
    let at = |t| eclipse_seasons(&trajectory, t, t, &options).unwrap().len();
    assert_eq!(at(0.5 * (season.entry_s + season.exit_s)), 1);
    assert_eq!(at(season.entry_s - DAY_S), 0);
}

#[test]
fn invalid_inputs_and_orbits_are_typed_errors() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default();
    let run = |start: f64, end: f64, options: &SeasonOptions| {
        eclipse_seasons(&trajectory, start, end, options).unwrap_err()
    };
    let field = |error: SeasonError| match error {
        SeasonError::InvalidInput { field, .. } => field,
        other => panic!("{other:?}"),
    };
    assert_eq!(field(run(f64::NAN, 1.0, &options)), "start_s");
    assert_eq!(field(run(0.0, f64::INFINITY, &options)), "end_s");
    assert_eq!(field(run(5.0, 4.0, &options)), "end_s");
    let with = |change: fn(&mut SeasonOptions)| {
        let mut options = SeasonOptions::default();
        change(&mut options);
        options
    };
    let (start, end) = (START_2025, START_2025 + DAY_S);
    assert_eq!(
        field(run(start, end, &with(|o| o.time_tolerance_s = 0.0))),
        "time_tolerance_s"
    );
    assert_eq!(
        field(run(start, end, &with(|o| o.scan_step_s = Some(f64::NAN)))),
        "scan_step_s"
    );
    assert_eq!(
        field(run(start, end, &with(|o| o.gm_m3_s2 = -1.0))),
        "gm_m3_s2"
    );
    for limit_rad in [0.0, 1.6, f64::NAN] {
        let options = SeasonOptions::default().with_limit(EclipseSeasonLimit::Beta { limit_rad });
        assert_eq!(field(run(start, end, &options)), "limit_rad");
    }
    // More scan steps than the event finder samples.
    assert!(matches!(
        run(start, end, &with(|o| o.scan_step_s = Some(1.0e-3))),
        SeasonError::Finder(_)
    ));
    assert_eq!(
        field(
            season_geometry(
                &trajectory.sample(start).unwrap(),
                &with(|o| o.gm_m3_s2 = 0.0)
            )
            .unwrap_err()
        ),
        "gm_m3_s2"
    );

    // A trajectory that ends inside the window.
    let limit = START_2025 + 10.0 * DAY_S;
    let short = |t_s: f64| (t_s <= limit).then(|| trajectory.sample(t_s)).flatten();
    match eclipse_seasons(&short, START_2025, START_2025 + 20.0 * DAY_S, &options).unwrap_err() {
        SeasonError::TrajectoryUnavailable { t_s } => assert!(t_s > limit),
        other => panic!("{other:?}"),
    }

    let state = trajectory.sample(start).unwrap();
    let geometry_error = |sample: AttitudeSample| season_geometry(&sample, &options).unwrap_err();
    // An escape velocity.
    let mut fast = state;
    fast.velocity_m_s = state.velocity_m_s.map(|x| 1.5 * x);
    match geometry_error(fast) {
        SeasonError::OpenOrbit { t_s, eccentricity } => {
            assert_eq!(t_s, None);
            assert!(eccentricity > 1.0);
        }
        other => panic!("{other:?}"),
    }
    // An orbit whose perigee is inside the Earth.
    let mut slow = state;
    slow.velocity_m_s = state.velocity_m_s.map(|x| 0.3 * x);
    assert!(matches!(
        geometry_error(slow),
        SeasonError::Shadow { t_s: None, .. }
    ));
    // No orbit plane, no Sun, and a state that is not finite.
    let mut radial = state;
    radial.velocity_m_s = state.position_m.map(|x| x / 8192.0);
    let mut no_sun = state;
    no_sun.sun_position_m = [0.0; 3];
    let mut nan = state;
    nan.position_m[1] = f64::NAN;
    for sample in [radial, no_sun, nan] {
        assert!(matches!(
            geometry_error(sample),
            SeasonError::DegenerateGeometry { t_s: None, .. }
        ));
    }
    // The same failures carry the instant when they come from a trajectory.
    let escaping = |t_s: f64| {
        trajectory.sample(t_s).map(|mut sample| {
            sample.velocity_m_s = sample.velocity_m_s.map(|x| 1.5 * x);
            sample
        })
    };
    assert!(matches!(
        eclipse_seasons(&escaping, start, end, &options).unwrap_err(),
        SeasonError::OpenOrbit { t_s: Some(t_s), .. } if t_s == start
    ));
}

#[test]
fn season_geometry_recovers_beta_when_sun_cross_normal_overflows() {
    // Circular GPS-radius orbit with a large finite Sun position whose
    // sun x (r x v) squared norm exceeds f64::MAX while |r|, |v|, |h| and
    // |sun| all remain normal.
    let r = 26_560_000.0;
    let v = (GM_EARTH_M3_S2 / r).sqrt();
    let sample = AttitudeSample {
        position_m: [r, 0.0, 0.0],
        velocity_m_s: [0.0, v, 0.0],
        sun_position_m: [1e145, 0.0, 1e147],
    };
    let geometry = season_geometry(&sample, &SeasonOptions::default()).unwrap();
    // Exact angle from the orbit normal is atan(1/100). The scaled angle
    // error is bounded by 12 * f64::EPSILON.
    let expected = FRAC_PI_2 - libm::atan(0.01);
    assert!((geometry.beta_rad - expected).abs() <= 12.0 * f64::EPSILON);
}

#[test]
fn turn_limits_follow_the_attitude_laws() {
    let limits =
        |block| gnss_turn_limits(&GnssAttitudeLaw::for_block(block, Some(3)).unwrap()).unwrap();
    let rate = |mode, yaw_rate_rad_s| {
        Some(TurnLimit {
            mode,
            limit: BetaLimit::YawRate { yaw_rate_rad_s },
        })
    };
    let fixed = |mode, limit_deg: f64| {
        move |turn: Option<TurnLimit>| {
            let turn = turn.unwrap();
            assert_eq!(turn.mode, mode);
            match turn.limit {
                BetaLimit::Fixed { limit_rad } => {
                    assert!((limit_rad.to_degrees() - limit_deg).abs() < 1.0e-12)
                }
                other => panic!("{other:?}"),
            }
        }
    };

    let iia = limits(GnssBlock::GpsIIA);
    assert_eq!(iia.noon, rate(AttitudeMode::NoonTurn, deg(0.1230)));
    fixed(AttitudeMode::Shadow, 13.25)(iia.midnight);
    assert_eq!(iia.low_beta, None);

    for block in [GnssBlock::GpsIIR, GnssBlock::GpsIIRM] {
        let iir = limits(block);
        assert_eq!(
            iir.noon,
            rate(AttitudeMode::NoonTurn, GPS_IIR_DEFAULT_YAW_RATE_RAD_S)
        );
        assert_eq!(
            iir.midnight,
            rate(AttitudeMode::MidnightTurn, GPS_IIR_DEFAULT_YAW_RATE_RAD_S)
        );
        assert_eq!(iir.low_beta, None);
    }

    let iif = limits(GnssBlock::GpsIIF);
    assert_eq!(
        iif.noon,
        rate(AttitudeMode::NoonTurn, GPS_IIF_DEFAULT_YAW_RATE_RAD_S)
    );
    fixed(AttitudeMode::Shadow, 13.25)(iif.midnight);

    let glonass = limits(GnssBlock::GlonassM);
    assert_eq!(
        glonass.noon,
        rate(AttitudeMode::NoonTurn, GLONASS_M_DEFAULT_YAW_RATE_RAD_S)
    );
    fixed(AttitudeMode::Shadow, 14.2)(glonass.midnight);

    for (block, limit_deg) in [
        (GnssBlock::GpsIII, 5.8),
        (GnssBlock::GalileoIov, 2.0),
        (GnssBlock::GalileoFoc, 4.1),
        (GnssBlock::Beidou3Igso, 3.0),
        (
            GnssBlock::Beidou3Meo {
                manufacturer: Some(BeidouManufacturer::Cast),
            },
            3.0,
        ),
    ] {
        let both = limits(block);
        fixed(AttitudeMode::NoonTurn, limit_deg)(both.noon);
        fixed(AttitudeMode::MidnightTurn, limit_deg)(both.midnight);
        assert_eq!(both.low_beta, None, "{block}");
    }

    for block in [GnssBlock::Beidou2Igso, GnssBlock::Beidou2Meo] {
        let switch = limits(block);
        assert_eq!((switch.noon, switch.midnight), (None, None));
        assert_eq!(
            switch.low_beta,
            Some(TurnLimit {
                mode: AttitudeMode::OrbitNormal,
                limit: BetaLimit::Hysteresis {
                    enter_rad: BEIDOU2_YS_TO_ON_BETA_RAD,
                    exit_rad: BEIDOU2_ON_TO_YS_BETA_RAD,
                },
            })
        );
    }

    let secm = limits(GnssBlock::Beidou3Meo {
        manufacturer: Some(BeidouManufacturer::Secm),
    });
    assert_eq!((secm.noon, secm.midnight), (None, None));
    fixed(AttitudeMode::ModifiedYawSteering, 3.0)(secm.low_beta);

    let unknown = limits(GnssBlock::Beidou3Meo { manufacturer: None });
    fixed(AttitudeMode::NoonTurn, 3.0)(unknown.noon);
    fixed(AttitudeMode::MidnightTurn, 3.0)(unknown.midnight);
    fixed(AttitudeMode::ModifiedYawSteering, 3.0)(unknown.low_beta);

    for block in [GnssBlock::Beidou2Geo, GnssBlock::Beidou3Geo] {
        let geo = limits(block);
        assert_eq!((geo.noon, geo.midnight, geo.low_beta), (None, None, None));
    }

    let orekit_galileo = gnss_turn_limits(&GnssAttitudeLaw::GalileoIovYawRate {
        yaw_rate_rad_s: 0.004,
    })
    .unwrap();
    assert_eq!(orekit_galileo.noon, rate(AttitudeMode::NoonTurn, 0.004));
    assert_eq!(
        orekit_galileo.midnight,
        rate(AttitudeMode::MidnightTurn, 0.004)
    );

    // Law parameters are checked as the attitude evaluation checks them.
    let invalid = GnssAttitudeLaw::GpsIIR {
        yaw_rate_rad_s: -1.0,
    };
    assert_eq!(
        gnss_turn_limits(&invalid).unwrap_err(),
        SeasonError::Law(GnssAttitudeError::InvalidParameter {
            field: "yaw_rate_rad_s",
            value: -1.0,
        })
    );
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    assert!(matches!(
        gnss_turn_seasons(
            &invalid,
            &trajectory,
            START_2025,
            START_2025 + DAY_S,
            &SeasonOptions::default()
        ),
        Err(SeasonError::Law(_))
    ));
}

#[test]
fn options_a_season_call_does_not_read_are_refused() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let state = trajectory.sample(START_2025).unwrap();
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, Some(3)).unwrap();
    let end = START_2025 + 5.0 * DAY_S;
    let default = SeasonOptions::default();
    let beta = EclipseSeasonLimit::Beta { limit_rad: 0.1 };
    let refused = |result: Result<(), SeasonError>| match result {
        Err(SeasonError::InvalidInput { field, .. }) => Some(field),
        Ok(()) => None,
        Err(other) => panic!("{other:?}"),
    };
    let geometry = |options: SeasonOptions| refused(season_geometry(&state, &options).map(|_| ()));
    let turns = |options: SeasonOptions| {
        refused(gnss_turn_seasons(&law, &trajectory, START_2025, end, &options).map(|_| ()))
    };
    let tolerance = SeasonOptions {
        time_tolerance_s: 0.5,
        ..default
    };
    for (options, of_geometry, of_turns) in [
        (default, None, None),
        (default.with_limit(beta), Some("limit"), Some("limit")),
        (spherical_earth(), None, Some("earth")),
        (
            default.with_shadow_passes(false),
            Some("shadow_passes"),
            Some("shadow_passes"),
        ),
        (default.with_scan_step_s(3600.0), Some("scan_step_s"), None),
        (tolerance, Some("time_tolerance_s"), None),
    ] {
        assert_eq!(geometry(options), of_geometry, "{options:?}");
        assert_eq!(turns(options), of_turns, "{options:?}");
        // One set of options serves both kinds of season of a constellation.
        let both = constellation_seasons_serial(
            &[Some(law)],
            |_| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit),
            START_2025,
            end,
            &options,
        );
        both[0].as_ref().unwrap();
    }
}

#[test]
fn rate_limits_are_the_published_ones_at_the_published_rates() {
    // Kouba (2009): GPS orbital rate 0.00836 deg/s; maximum yaw rates of
    // 0.20 deg/s for GPS IIR and 0.10 to 0.13 deg/s for GPS IIA, 0.11 deg/s
    // for GPS IIF in `eclips.f`. Dilssner et al. (2011): GLONASS-M at
    // 0.25 deg/s on an orbit of 0.00888 deg/s.
    let limit = |orbital_deg_s: f64, yaw_deg_s: f64| {
        yaw_rate_beta_limit_rad(deg(orbital_deg_s), deg(yaw_deg_s))
            .unwrap()
            .to_degrees()
    };
    assert!((limit(0.00836, 0.20) - 2.39).abs() < 0.005);
    assert!((limit(0.00836, 0.13) - 3.68).abs() < 0.005);
    assert!((limit(0.00836, 0.10) - 4.78).abs() < 0.005);
    assert!((limit(0.00836, 0.11) - 4.35).abs() < 0.005);
    assert!((limit(0.00888, 0.25) - 2.03).abs() < 0.005);
}

#[test]
fn rate_limit_of_rates_outside_their_domain_is_a_typed_error() {
    let field =
        |orbital_rate: f64, yaw_rate: f64| match yaw_rate_beta_limit_rad(orbital_rate, yaw_rate) {
            Err(SeasonError::InvalidInput { field, .. }) => field,
            other => panic!("{other:?}"),
        };
    for yaw_rate in [-2.0e-3, 0.0, -0.0, f64::NAN, f64::INFINITY] {
        assert_eq!(field(1.0e-4, yaw_rate), "yaw_rate_rad_s");
    }
    assert_eq!(field(0.0, 0.0), "yaw_rate_rad_s");
    for orbital_rate in [-1.0e-4, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(field(orbital_rate, 2.0e-3), "orbital_rate_rad_s");
    }
    // An orbital rate of zero never outruns the yaw rate, and a ratio of
    // rates beyond the largest number has the limit of a quarter turn.
    assert_eq!(yaw_rate_beta_limit_rad(0.0, 2.0e-3), Ok(0.0));
    assert_eq!(yaw_rate_beta_limit_rad(1.0e300, 1.0e-300), Ok(FRAC_PI_2));
}

/// The modes `law` takes on a grid over `[start_s, end_s]`.
fn attitude_modes<T: AttitudeTrajectory + ?Sized>(
    law: &GnssAttitudeLaw,
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    step_s: f64,
) -> Vec<(f64, AttitudeMode, f64)> {
    let count = ((end_s - start_s) / step_s).floor() as usize;
    let epochs: Vec<f64> = (0..=count)
        .map(|index| start_s + step_s * index as f64)
        .collect();
    gnss_attitude_batch(law, trajectory, &epochs)
        .unwrap()
        .into_iter()
        .zip(epochs)
        .map(|(attitude, t_s)| (t_s, attitude.mode, attitude.beta_rad))
        .collect()
}

/// Every instant the law spends in `season.mode` lies in the season, to a
/// revolution, and every revolution well inside the season has the mode.
fn assert_modes_follow_season(
    modes: &[(f64, AttitudeMode, f64)],
    seasons: &[YawTurnSeason],
    period_s: f64,
    late_s: f64,
) {
    assert!(!seasons.is_empty());
    let mode = seasons[0].mode;
    let mut in_mode = 0;
    for &(t_s, at, _) in modes {
        if at == mode {
            in_mode += 1;
            assert!(
                seasons.iter().any(|season| {
                    season.span.entry_s - period_s <= t_s
                        && t_s <= season.span.exit_s + period_s + late_s
                }),
                "{mode:?} at {t_s} outside its seasons"
            );
        }
    }
    assert!(in_mode > 0);
    for season in seasons {
        let span = season.span;
        let mut revolution = span.entry_s + 2.0 * period_s + late_s;
        let mut checked = 0;
        while revolution + period_s < span.exit_s - 2.0 * period_s {
            assert!(
                modes.iter().any(|&(t_s, at, _)| at == mode
                    && t_s >= revolution
                    && t_s < revolution + period_s),
                "no {mode:?} in the revolution from {revolution}"
            );
            revolution += period_s;
            checked += 1;
        }
        assert!(checked > 2, "{mode:?} season of {} s", span.duration_s());
    }
}

/// The span of a 200 day window in which `|beta|` is below `limit_deg`.
fn low_beta_span(trajectory: &OrbitAttitudeTrajectory<'_>, limit_deg: f64) -> SeasonSpan {
    let options = SeasonOptions::default()
        .with_limit(EclipseSeasonLimit::Beta {
            limit_rad: deg(limit_deg),
        })
        .with_shadow_passes(false);
    let spans =
        eclipse_seasons(trajectory, START_2025, START_2025 + 200.0 * DAY_S, &options).unwrap();
    assert_eq!(
        spans.len(),
        1,
        "one span below {limit_deg} deg in the window"
    );
    spans[0].span
}

/// The turn seasons of `block` and the modes its law takes on a grid, over
/// the part of a 200 day window in which `|beta|` is below `window_deg`.
fn turn_season_case(
    block: GnssBlock,
    orbit: &EcksteinHechlerPropagator,
    window_deg: f64,
    grid_s: f64,
) -> (GnssTurnSeasons, Vec<(f64, AttitudeMode, f64)>, f64) {
    let law = GnssAttitudeLaw::for_block(block, Some(3)).unwrap();
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(orbit);
    let options = SeasonOptions::default();
    let period_s = season_geometry(&trajectory.sample(START_2025).unwrap(), &options)
        .unwrap()
        .period_s;
    let window = low_beta_span(&trajectory, window_deg);
    let (from, to) = (window.entry_s, window.exit_s);
    let turns = gnss_turn_seasons(&law, &trajectory, from, to, &options).unwrap();
    let modes = attitude_modes(&law, &trajectory, from, to, grid_s);
    (turns, modes, period_s)
}

#[test]
fn gps_iif_turn_seasons_are_where_the_law_turns() {
    let orbit = gps_like(30.0);
    let (turns, modes, period_s) = turn_season_case(GnssBlock::GpsIIF, &orbit, 5.5, 120.0);
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert!(turns.low_beta.is_empty());
    let (noon, shadow) = (turns.noon[0], turns.midnight[0]);
    assert_eq!(noon.mode, AttitudeMode::NoonTurn);
    assert_eq!(shadow.mode, AttitudeMode::Shadow);
    // Kouba's limit at the orbit's rate at noon.
    for beta in [noon.span.entry_beta_rad, noon.span.exit_beta_rad] {
        assert!((beta.abs().to_degrees() - 4.35).abs() < 0.05, "{beta}");
    }
    assert!(noon.span.entry_in_window && noon.span.exit_in_window);
    assert!(noon.span.min_abs_beta_rad < 1.0e-9);
    // The shadow-crossing law applies through the whole window.
    assert!(!shadow.span.entry_in_window && !shadow.span.exit_in_window);
    assert_modes_follow_season(&modes, &turns.noon, period_s, 0.0);
    assert_modes_follow_season(&modes, &turns.midnight, period_s, 0.0);

    // The ends of the shadow-crossing season, at the law's shadow limit.
    let law = GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None).unwrap();
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default();
    let limit = low_beta_span(&trajectory, 13.25);
    for (from, to) in [
        (limit.entry_s - 1.5 * DAY_S, limit.entry_s + 3.5 * DAY_S),
        (limit.exit_s - 3.5 * DAY_S, limit.exit_s + 1.5 * DAY_S),
    ] {
        let turns = gnss_turn_seasons(&law, &trajectory, from, to, &options).unwrap();
        assert!(turns.noon.is_empty());
        assert_eq!(turns.midnight.len(), 1);
        let span = turns.midnight[0].span;
        assert_ne!(span.entry_in_window, span.exit_in_window);
        let (edge_s, edge_beta) = if span.entry_in_window {
            (span.entry_s, span.entry_beta_rad)
        } else {
            (span.exit_s, span.exit_beta_rad)
        };
        assert!((edge_beta.abs().to_degrees() - 13.25).abs() < 1.0e-6);
        assert!(
            (edge_s - limit.entry_s)
                .abs()
                .min((edge_s - limit.exit_s).abs())
                < 2.0e-3
        );
        let modes = attitude_modes(&law, &trajectory, from, to, 120.0);
        assert_modes_follow_season(&modes, &turns.midnight, period_s, 0.0);
    }
}

#[test]
fn gps_iir_and_glonass_m_turn_seasons_are_where_the_laws_turn() {
    let orbit = gps_like(30.0);
    let (turns, modes, period_s) = turn_season_case(GnssBlock::GpsIIR, &orbit, 3.4, 120.0);
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    assert_eq!(turns.midnight[0].mode, AttitudeMode::MidnightTurn);
    for season in [turns.noon[0], turns.midnight[0]] {
        for beta in [season.span.entry_beta_rad, season.span.exit_beta_rad] {
            assert!((beta.abs().to_degrees() - 2.39).abs() < 0.05, "{beta}");
        }
    }
    // The orbit is eccentric: the rates at noon and midnight differ, and the
    // two seasons with them.
    assert_ne!(turns.noon[0].span.entry_s, turns.midnight[0].span.entry_s);
    assert_modes_follow_season(&modes, &turns.noon, period_s, 0.0);
    assert_modes_follow_season(&modes, &turns.midnight, period_s, 0.0);

    let glonass = eckstein_hechler(25_508.0, (0.0004, 0.0003), 64.8, 20.0);
    let (turns, modes, period_s) = turn_season_case(GnssBlock::GlonassM, &glonass, 3.0, 120.0);
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    for beta in [
        turns.noon[0].span.entry_beta_rad,
        turns.noon[0].span.exit_beta_rad,
    ] {
        assert!((beta.abs().to_degrees() - 2.03).abs() < 0.05, "{beta}");
    }
    assert_eq!(turns.midnight[0].mode, AttitudeMode::Shadow);
    assert!(!turns.midnight[0].span.entry_in_window);
    assert_modes_follow_season(&modes, &turns.noon, period_s, 0.0);
    assert_modes_follow_season(&modes, &turns.midnight, period_s, 0.0);
}

#[test]
fn galileo_and_beidou_turn_seasons_are_where_the_laws_turn() {
    let galileo = eckstein_hechler(29_600.0, (0.0002, 0.0001), 56.0, 40.0);
    let (turns, modes, period_s) = turn_season_case(GnssBlock::GalileoFoc, &galileo, 5.1, 180.0);
    assert_eq!((turns.noon.len(), turns.midnight.len()), (1, 1));
    for season in [turns.noon[0], turns.midnight[0]] {
        assert_eq!(
            season.limit,
            BetaLimit::Fixed {
                limit_rad: GALILEO_FOC_TURN.beta_limit_rad
            }
        );
        for beta in [season.span.entry_beta_rad, season.span.exit_beta_rad] {
            assert!((beta.abs().to_degrees() - 4.1).abs() < 1.0e-6);
        }
    }
    assert_eq!(turns.noon[0].span, turns.midnight[0].span);
    assert_modes_follow_season(&modes, &turns.noon, period_s, 0.0);
    assert_modes_follow_season(&modes, &turns.midnight, period_s, 0.0);

    // BeiDou-2 MEO: orbit-normal mode from 4.1 deg on the way in to 3.9 deg
    // on the way out, each switch made at the next orbit quadrature.
    let beidou = eckstein_hechler(27_906.0, (0.0003, 0.0002), 55.0, 40.0);
    let (turns, modes, period_s) = turn_season_case(GnssBlock::Beidou2Meo, &beidou, 5.1, 300.0);
    assert!(turns.noon.is_empty() && turns.midnight.is_empty());
    assert_eq!(turns.low_beta.len(), 1);
    let span = turns.low_beta[0].span;
    assert_eq!(turns.low_beta[0].mode, AttitudeMode::OrbitNormal);
    assert!((span.entry_beta_rad.abs().to_degrees() - 4.1).abs() < 1.0e-6);
    assert!((span.exit_beta_rad.abs().to_degrees() - 3.9).abs() < 1.0e-6);
    assert_modes_follow_season(&modes, &turns.low_beta, period_s, 0.0);
    // Between the switches the mode holds at every instant.
    for &(t_s, mode, _) in &modes {
        if t_s > span.entry_s + period_s && t_s < span.exit_s {
            assert_eq!(mode, AttitudeMode::OrbitNormal, "at {t_s}");
        }
    }

    // BeiDou-3 SECM: modified yaw steering below 3 deg, at every instant.
    let secm = GnssBlock::Beidou3Meo {
        manufacturer: Some(BeidouManufacturer::Secm),
    };
    let (turns, modes, _) = turn_season_case(secm, &beidou, 4.0, 300.0);
    assert_eq!(turns.low_beta.len(), 1);
    let span = turns.low_beta[0].span;
    assert_eq!(turns.low_beta[0].mode, AttitudeMode::ModifiedYawSteering);
    let mut modified = 0;
    for &(t_s, mode, _) in &modes {
        let inside = t_s > span.entry_s + 1.0 && t_s < span.exit_s - 1.0;
        let outside = t_s < span.entry_s - 1.0 || t_s > span.exit_s + 1.0;
        if inside {
            assert_eq!(mode, AttitudeMode::ModifiedYawSteering, "at {t_s}");
            modified += 1;
        } else if outside {
            assert_eq!(mode, AttitudeMode::Nominal, "at {t_s}");
        }
    }
    assert!(modified > 100 && modified < modes.len() - 100);
}

#[test]
fn hysteresis_limits_follow_the_side_beta_came_from() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default();
    let seasons_of = |enter_deg: f64, exit_deg: f64, start: f64, end: f64| {
        let law = GnssAttitudeLaw::BeidouOrbitNormalSwitch {
            ys_to_on_beta_rad: deg(enter_deg),
            on_to_ys_beta_rad: deg(exit_deg),
        };
        gnss_turn_seasons(&law, &trajectory, start, end, &options)
            .unwrap()
            .low_beta
    };
    let (start, end) = (START_2025, START_2025 + 200.0 * DAY_S);
    let whole = seasons_of(4.1, 3.9, start, end);
    assert_eq!(whole.len(), 1);
    let span = whole[0].span;
    assert!((span.entry_beta_rad.abs().to_degrees() - 4.1).abs() < 1.0e-6);
    assert!((span.exit_beta_rad.abs().to_degrees() - 3.9).abs() < 1.0e-6);

    // Entered at the lower angle and left at the higher one.
    let wide = seasons_of(3.9, 4.1, start, end);
    assert!((wide[0].span.entry_beta_rad.abs().to_degrees() - 3.9).abs() < 1.0e-6);
    assert!((wide[0].span.exit_beta_rad.abs().to_degrees() - 4.1).abs() < 1.0e-6);

    // Windows that start with |beta| between the two angles. On the way in
    // (|beta| falling) the 4.1 deg limit is behind and the 3.9 deg one ahead;
    // on the way out the two limits change places.
    let fixed = |limit_deg: f64| {
        let options = options
            .with_limit(EclipseSeasonLimit::Beta {
                limit_rad: deg(limit_deg),
            })
            .with_shadow_passes(false);
        eclipse_seasons(&trajectory, start, end, &options).unwrap()[0].span
    };
    let (outer, inner) = (fixed(4.1), fixed(3.9));
    let on_the_way_in = 0.5 * (outer.entry_s + inner.entry_s);
    let on_the_way_out = 0.5 * (inner.exit_s + outer.exit_s);
    let late = outer.exit_s + 5.0 * DAY_S;

    let entered = seasons_of(4.1, 3.9, on_the_way_in, late);
    assert_eq!(entered.len(), 1);
    assert!(!entered[0].span.entry_in_window);
    assert_eq!(entered[0].span.entry_s, on_the_way_in);
    assert!((entered[0].span.exit_s - inner.exit_s).abs() < 2.0e-3);
    assert!(seasons_of(4.1, 3.9, on_the_way_out, late).is_empty());

    let not_yet = seasons_of(3.9, 4.1, on_the_way_in, late);
    assert_eq!(not_yet.len(), 1);
    assert!(not_yet[0].span.entry_in_window);
    assert!((not_yet[0].span.entry_s - inner.entry_s).abs() < 2.0e-3);
    let still = seasons_of(3.9, 4.1, on_the_way_out, late);
    assert_eq!(still.len(), 1);
    assert!(!still[0].span.entry_in_window);
    assert!((still[0].span.exit_s - outer.exit_s).abs() < 2.0e-3);
}

#[test]
fn a_span_between_two_switch_limits_ends_and_starts_where_beta_turns() {
    // A BeiDou-2 MEO orbit radius. The law holds orbit-normal mode below
    // 4.1 deg while |beta| falls and at or below 3.9 deg while it rises.
    let radius_m = 2.7906e7;
    let period_s = TAU / (GM_EARTH_M3_S2 / (radius_m * radius_m * radius_m)).sqrt();
    let options = SeasonOptions::default();
    let law = GnssAttitudeLaw::for_block(GnssBlock::Beidou2Meo, None).unwrap();
    let day = |t_s: f64| t_s / DAY_S;
    let beta_deg = |beta_rad: f64| beta_rad.abs().to_degrees();

    // |beta| falls to 4.0 deg at day 15, between the limits, and rises
    // again: it is 4.1 deg at day 13. The mode is taken up at 4.1 deg and
    // given up where |beta| turns.
    let dip = steered_sun(radius_m, |days| 4.0 + 0.025 * (days - 15.0) * (days - 15.0));
    let turns = gnss_turn_seasons(&law, &dip, 0.0, 60.0 * DAY_S, &options).unwrap();
    assert!(turns.noon.is_empty() && turns.midnight.is_empty());
    assert_eq!(turns.low_beta.len(), 1);
    let span = turns.low_beta[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    assert!(
        (day(span.entry_s) - 13.0).abs() < 1.0e-4,
        "{}",
        span.entry_s
    );
    assert!((day(span.exit_s) - 15.0).abs() < 1.0e-4, "{}", span.exit_s);
    assert!((beta_deg(span.entry_beta_rad) - 4.1).abs() < 1.0e-6);
    assert!((beta_deg(span.exit_beta_rad) - 4.0).abs() < 1.0e-9);
    assert!((beta_deg(span.min_abs_beta_rad) - 4.0).abs() < 1.0e-9);
    // The law itself: orbit normal through the span from the first
    // quadrature after its start, and nominal from a revolution after its
    // end, when the law has seen |beta| rise over a whole revolution.
    let modes = attitude_modes(&law, &dip, 0.0, 60.0 * DAY_S, 600.0);
    let (mut held, mut nominal_after) = (0, 0);
    for &(t_s, mode, _) in &modes {
        if t_s > span.entry_s + period_s && t_s < span.exit_s {
            assert_eq!(mode, AttitudeMode::OrbitNormal, "at day {}", day(t_s));
            held += 1;
        } else if t_s < span.entry_s || t_s > span.exit_s + period_s {
            assert_eq!(mode, AttitudeMode::Nominal, "at day {}", day(t_s));
            nominal_after += usize::from(t_s > span.exit_s);
        }
    }
    assert!(held > 100 && nominal_after > 5000);

    // The dip reaches 3.89999 deg: |beta| is below 3.9 deg for 0.04 days,
    // less than the scan step of an eighth of a revolution, and the span
    // ends where it rises through 3.9 deg, 0.02 days after the minimum.
    let graze = steered_sun(radius_m, |days| {
        3.899_99 + 0.025 * (days - 15.0) * (days - 15.0)
    });
    let turns = gnss_turn_seasons(&law, &graze, 0.0, 60.0 * DAY_S, &options).unwrap();
    assert_eq!(turns.low_beta.len(), 1);
    let span = turns.low_beta[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    assert!((day(span.exit_s) - 15.02).abs() < 1.0e-4, "{}", span.exit_s);
    assert!((beta_deg(span.exit_beta_rad) - 3.9).abs() < 1.0e-6);
    assert!((beta_deg(span.min_abs_beta_rad) - 3.899_99).abs() < 1.0e-9);

    // |beta| rises to 4.0 deg at day 15 and falls again: it is 3.9 deg at
    // days 13 and 17. The mode is given up at 3.9 deg on the way up and
    // taken up again where |beta| turns, below 4.1 deg and falling.
    let peak = steered_sun(radius_m, |days| 4.0 - 0.025 * (days - 15.0) * (days - 15.0));
    let (from, to) = (5.0 * DAY_S, 25.0 * DAY_S);
    let turns = gnss_turn_seasons(&law, &peak, from, to, &options).unwrap();
    assert_eq!(turns.low_beta.len(), 2);
    let (first, second) = (turns.low_beta[0].span, turns.low_beta[1].span);
    assert!(!first.entry_in_window && first.exit_in_window);
    assert_eq!(first.entry_s, from);
    assert!(
        (day(first.exit_s) - 13.0).abs() < 1.0e-4,
        "{}",
        first.exit_s
    );
    assert!((beta_deg(first.exit_beta_rad) - 3.9).abs() < 1.0e-6);
    assert!(second.entry_in_window && !second.exit_in_window);
    assert!(
        (day(second.entry_s) - 15.0).abs() < 1.0e-4,
        "{}",
        second.entry_s
    );
    assert!((beta_deg(second.entry_beta_rad) - 4.0).abs() < 1.0e-9);
    assert_eq!(second.exit_s, to);
    let modes = attitude_modes(&law, &peak, from, to, 600.0);
    let (mut nominal, mut held) = (0, 0);
    for &(t_s, mode, _) in &modes {
        if t_s > first.exit_s + period_s && t_s < second.entry_s {
            assert_eq!(mode, AttitudeMode::Nominal, "at day {}", day(t_s));
            nominal += 1;
        } else if t_s < first.exit_s || t_s > second.entry_s + period_s {
            assert_eq!(mode, AttitudeMode::OrbitNormal, "at day {}", day(t_s));
            held += 1;
        }
    }
    assert!(nominal > 100 && held > 2000);

    // The limits swapped, 3.9 deg while |beta| falls and
    // 4.1 deg while it rises: over the dip the mode is taken up where
    // |beta| turns, at day 15, and given up at 4.1 deg, at day 17.
    let wide = GnssAttitudeLaw::BeidouOrbitNormalSwitch {
        ys_to_on_beta_rad: deg(3.9),
        on_to_ys_beta_rad: deg(4.1),
    };
    let turns = gnss_turn_seasons(&wide, &dip, 0.0, 60.0 * DAY_S, &options).unwrap();
    assert_eq!(turns.low_beta.len(), 1);
    let span = turns.low_beta[0].span;
    assert!(span.entry_in_window && span.exit_in_window);
    assert!(
        (day(span.entry_s) - 15.0).abs() < 1.0e-4,
        "{}",
        span.entry_s
    );
    assert!((day(span.exit_s) - 17.0).abs() < 1.0e-4, "{}", span.exit_s);
    assert!((beta_deg(span.exit_beta_rad) - 4.1).abs() < 1.0e-6);
    let modes = attitude_modes(&wide, &dip, 0.0, 60.0 * DAY_S, 600.0);
    let mut held = 0;
    for &(t_s, mode, _) in &modes {
        if t_s > span.entry_s + period_s && t_s < span.exit_s {
            assert_eq!(mode, AttitudeMode::OrbitNormal, "at day {}", day(t_s));
            held += 1;
        } else if t_s < span.entry_s || t_s > span.exit_s + period_s {
            assert_eq!(mode, AttitudeMode::Nominal, "at day {}", day(t_s));
        }
    }
    assert!(held > 100);
}

#[test]
fn spans_less_than_a_period_apart_are_one_season() {
    let orbit = gps_like(30.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
    let options = SeasonOptions::default().with_scan_step_s(600.0);
    let search = Search::new(&trajectory, 0.0, 400_000.0, &options).unwrap();
    let period = search.period_s;
    assert!((43_000.0..43_200.0).contains(&period));
    // A margin that falls through zero near t = 100000 s with a ripple that
    // takes it back above zero three times, then rises again near 300000 s.
    let margin = |t_s: f64| -> Result<f64, SeasonError> {
        let slow = if t_s < 200_000.0 {
            (100_000.0 - t_s) / 100_000.0
        } else {
            (t_s - 300_000.0) / 100_000.0
        };
        Ok(slow + 0.05 * libm::sin(TAU * t_s / 5_000.0))
    };
    let joined = spans(&search, margin).unwrap();
    assert_eq!(joined.len(), 1);
    assert!((95_000.0..100_000.0).contains(&joined[0].entry_s));
    assert!((300_000.0..305_000.0).contains(&joined[0].exit_s));
    assert!(joined[0].entry_in_window && joined[0].exit_in_window);
    assert!(margin(joined[0].entry_s).unwrap().abs() < 1.0e-6);
    assert!(margin(joined[0].exit_s).unwrap().abs() < 1.0e-6);
    // On the scan grid the margin changes sign more than twice.
    let grid_changes = (0..666)
        .filter(|&index| {
            let at = |index: i32| margin(600.0 * f64::from(index)).unwrap() < 0.0;
            at(index) != at(index + 1)
        })
        .count();
    assert!(grid_changes >= 6, "{grid_changes} changes of sign");

    // Two dips more than a period apart stay two spans.
    let dips =
        |t_s: f64| -> Result<f64, SeasonError> { Ok(0.5 - libm::cos(TAU * t_s / 400_000.0).abs()) };
    let apart = spans(&search, dips).unwrap();
    assert_eq!(apart.len(), 3);
    assert!(!apart[0].entry_in_window && apart[0].exit_in_window);
    assert!(apart[1].entry_in_window && apart[1].exit_in_window);
    assert!(apart[2].entry_in_window && !apart[2].exit_in_window);
    assert!(apart[1].entry_s - apart[0].exit_s > period);

    // A failure of the margin is the search's failure.
    let failing = |t_s: f64| -> Result<f64, SeasonError> {
        if t_s > 250_000.0 {
            Err(SeasonError::TrajectoryUnavailable { t_s })
        } else {
            margin(t_s)
        }
    };
    assert!(matches!(
        spans(&search, failing),
        Err(SeasonError::TrajectoryUnavailable { t_s }) if t_s > 250_000.0
    ));
}

#[test]
fn constellation_batches_match_single_calls() {
    let orbits: Vec<EcksteinHechlerPropagator> = [30.0, 90.0, 150.0, 210.0, 270.0, 330.0]
        .into_iter()
        .map(gps_like)
        .collect();
    let laws: Vec<Option<GnssAttitudeLaw>> = [
        Some(GnssBlock::GpsIIR),
        Some(GnssBlock::GpsIIRM),
        Some(GnssBlock::GpsIIF),
        Some(GnssBlock::GpsIII),
        None,
        Some(GnssBlock::GpsIIA),
    ]
    .into_iter()
    .map(|block| block.map(|block| GnssAttitudeLaw::for_block(block, Some(3)).unwrap()))
    .collect();
    let trajectory =
        |satellite: usize| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbits[satellite]);
    let (start, end) = (START_2025, START_2025 + 190.0 * DAY_S);
    let options = SeasonOptions::default().with_shadow_passes(false);

    let serial = constellation_seasons_serial(&laws, trajectory, start, end, &options);
    let parallel = constellation_seasons_parallel(&laws, trajectory, start, end, &options);
    assert_eq!(serial, parallel);
    assert_eq!(serial.len(), laws.len());
    let mut under_way_at_start = 0;
    for (satellite, result) in serial.iter().enumerate() {
        let seasons = result.as_ref().unwrap();
        let single = trajectory(satellite);
        assert_eq!(
            seasons.eclipse,
            eclipse_seasons(&single, start, end, &options).unwrap()
        );
        match &laws[satellite] {
            Some(law) => {
                assert_eq!(
                    seasons.turns,
                    gnss_turn_seasons(law, &single, start, end, &SeasonOptions::default()).unwrap()
                );
                assert!(!seasons.turns.noon.is_empty());
            }
            None => assert_eq!(seasons.turns, GnssTurnSeasons::default()),
        }
        // Each plane has an eclipse season in half a year, at its own time.
        assert!(!seasons.eclipse.is_empty());
        under_way_at_start += usize::from(!seasons.eclipse[0].span.entry_in_window);
    }
    assert!(under_way_at_start <= 2);
    let entries: Vec<f64> = serial
        .iter()
        .map(|result| result.as_ref().unwrap().eclipse[0].span.entry_s)
        .collect();
    for (index, entry) in entries.iter().enumerate() {
        assert!(entries[..index].iter().all(|other| other != entry));
    }

    // One failing satellite does not stop the others, and an invalid law is
    // that satellite's failure.
    let limit = START_2025 + 10.0 * DAY_S;
    let partly = |satellite: usize| {
        let orbit = &orbits[satellite];
        move |t_s: f64| {
            (satellite != 1 || t_s <= limit)
                .then(|| OrbitAttitudeTrajectory::from_eckstein_hechler(orbit).sample(t_s))
                .flatten()
        }
    };
    let mut laws = laws;
    laws[2] = Some(GnssAttitudeLaw::GpsIIR {
        yaw_rate_rad_s: 0.0,
    });
    let results = constellation_seasons_parallel(&laws, partly, start, end, &options);
    assert_eq!(results[0], serial[0]);
    assert!(matches!(
        results[1],
        Err(SeasonError::TrajectoryUnavailable { t_s }) if t_s > limit
    ));
    assert!(matches!(results[2], Err(SeasonError::Law(_))));
    assert_eq!(results[3..], serial[3..]);
    assert!(constellation_seasons_serial(&[], partly, start, end, &options).is_empty());
}

#[test]
fn shadow_passes_umbra_stays_within_loose_time_tolerance() {
    let leo = eckstein_hechler(6_798.0, (0.0005, 0.0003), 51.6, 250.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&leo);
    let end = START_2025 + 2.0 * DAY_S;
    let tight = eclipse_seasons(&trajectory, START_2025, end, &SeasonOptions::default()).unwrap();
    let tol = 60.0;
    let loose = eclipse_seasons(
        &trajectory,
        START_2025,
        end,
        &SeasonOptions::default().with_time_tolerance_s(tol),
    )
    .unwrap();
    assert_eq!(tight.len(), loose.len());
    assert_eq!(tight[0].passes.len(), loose[0].passes.len());
    for (p_tight, p_loose) in tight[0].passes.iter().zip(&loose[0].passes) {
        assert!(p_loose.penumbra_entry_s <= p_loose.deepest_s);
        assert!(p_loose.deepest_s <= p_loose.penumbra_exit_s);
        if let (Some(ut_in), Some(ut_out), Some(ul_in), Some(ul_out)) = (
            p_tight.umbra_entry_s,
            p_tight.umbra_exit_s,
            p_loose.umbra_entry_s,
            p_loose.umbra_exit_s,
        ) {
            assert!(
                p_loose.penumbra_entry_s <= ul_in
                    && ul_in <= p_loose.deepest_s
                    && p_loose.deepest_s <= ul_out
                    && ul_out <= p_loose.penumbra_exit_s,
                "ordering broken: {p_loose:?}"
            );
            assert!(
                (ul_in - ut_in).abs() <= tol,
                "umbra entry error {} s exceeds tolerance {tol} s",
                (ul_in - ut_in).abs()
            );
            assert!(
                (ul_out - ut_out).abs() <= tol,
                "umbra exit error {} s exceeds tolerance {tol} s",
                (ul_out - ut_out).abs()
            );
        }
    }
}

#[test]
fn season_geometry_keeps_finite_period_on_wide_orbit_and_refuses_overflowing_period() {
    // At r = 1e105 m, r^3 overflows f64::MAX while the true Keplerian period
    // TAU * r * sqrt(r / GM) (~3.147e151 s) is finite.
    let r = 1.0e105_f64;
    let v = (GM_EARTH_M3_S2 / r).sqrt();
    let sample = AttitudeSample {
        position_m: [r, 0.0, 0.0],
        velocity_m_s: [0.0, v, 0.0],
        sun_position_m: [ASTRONOMICAL_UNIT_M, 0.0, 0.0],
    };
    let geom = season_geometry(&sample, &SeasonOptions::default()).unwrap();
    let expected_period = std::f64::consts::TAU * r * (r / GM_EARTH_M3_S2).sqrt();
    assert!(geom.period_s.is_finite(), "period overflowed: {geom:?}");
    assert!(
        (geom.period_s / expected_period - 1.0).abs() < 1.0e-14,
        "{} vs {expected_period}",
        geom.period_s
    );

    // Where even TAU * a * sqrt(a / gm) exceeds f64::MAX, season_geometry must
    // refuse the state rather than returning Ok with period_s = inf.
    let r_huge = 1.0e140_f64;
    let gm_tiny = 1.0e-200_f64;
    let v_huge = (gm_tiny / r_huge).sqrt();
    let overflow_sample = AttitudeSample {
        position_m: [r_huge, 0.0, 0.0],
        velocity_m_s: [0.0, v_huge, 0.0],
        sun_position_m: [ASTRONOMICAL_UNIT_M, 0.0, 0.0],
    };
    let res = season_geometry(
        &overflow_sample,
        &SeasonOptions::default().with_gm_m3_s2(gm_tiny),
    );
    assert!(
        matches!(res, Err(SeasonError::DegenerateGeometry { .. })),
        "expected DegenerateGeometry for overflowing period, got {res:?}"
    );
}

#[test]
fn cosine_turn_colinearity_caps_beta_limit_at_start_angle() {
    use crate::astro::attitude::gnss::{gnss_attitude, CosineTurnParameters, CosineTurnStartAngle};

    let params = CosineTurnParameters {
        beta_limit_rad: deg(10.0),
        beta_limit_inclusive: false,
        start_angle: CosineTurnStartAngle::Colinearity,
        start_angle_rad: deg(5.0),
        period_s: 5656.0,
    };
    let cos_law = GnssAttitudeLaw::CosineTurn(params);
    let limits = gnss_turn_limits(&cos_law).unwrap();
    assert_eq!(
        limits.noon.unwrap().limit,
        BetaLimit::Fixed {
            limit_rad: deg(5.0)
        }
    );
    assert_eq!(
        limits.midnight.unwrap().limit,
        BetaLimit::Fixed {
            limit_rad: deg(5.0)
        }
    );

    let unknown_law = GnssAttitudeLaw::Beidou3MeoUnknownManufacturer {
        cast: params,
        secm_beta0_rad: deg(3.0),
    };
    let unknown_limits = gnss_turn_limits(&unknown_law).unwrap();
    assert_eq!(
        unknown_limits.noon.unwrap().limit,
        BetaLimit::Fixed {
            limit_rad: deg(5.0)
        }
    );

    // At beta = 7 deg (above start_angle 5 deg, below beta_limit 10 deg),
    // colinearity stays >= 7 deg > 5 deg so gnss_attitude stays Nominal everywhere;
    // gnss_turn_seasons must report no noon or midnight turn seasons.
    let a = 26_559_700.0_f64;
    let traj = steered_sun(a, |_| 7.0);
    let period = std::f64::consts::TAU * (a * a * a / GM_EARTH_M3_S2).sqrt();
    for k in 0..72 {
        let t = f64::from(k) * period / 72.0;
        assert_eq!(
            gnss_attitude(&cos_law, &traj, t).unwrap().mode,
            AttitudeMode::Nominal
        );
    }
    let seasons =
        gnss_turn_seasons(&cos_law, &traj, 0.0, period, &SeasonOptions::default()).unwrap();
    assert!(seasons.noon.is_empty(), "phantom noon season: {seasons:?}");
    assert!(
        seasons.midnight.is_empty(),
        "phantom midnight season: {seasons:?}"
    );
}

#[test]
fn excessive_knot_steps_return_finder_error_immediately() {
    let leo = eckstein_hechler(6_798.0, (0.0005, 0.0003), 51.6, 250.0);
    let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&leo);

    // Hysteresis law (Beidou-2) with > 1,000,000 scan steps must return Finder,
    // matching the rustdoc and the non-hysteresis path.
    let bds2 = GnssAttitudeLaw::for_block(GnssBlock::Beidou2Meo, None).unwrap();
    let res_hyst = gnss_turn_seasons(
        &bds2,
        &trajectory,
        START_2025,
        START_2025 + 2.0e6,
        &SeasonOptions::default().with_scan_step_s(1.0),
    );
    assert!(
        matches!(res_hyst, Err(SeasonError::Finder(_))),
        "expected Finder error for >1M hysteresis steps, got {res_hyst:?}"
    );

    // A 15-year LEO window with shadow_passes=true exceeds 1,000,000 pass steps
    // even when scan_step_s is large, and must return Finder immediately.
    let res_pass = eclipse_seasons(
        &trajectory,
        START_2025,
        START_2025 + 15.0 * 365.25 * DAY_S,
        &SeasonOptions::default().with_scan_step_s(100.0 * DAY_S),
    );
    assert!(
        matches!(res_pass, Err(SeasonError::Finder(_))),
        "expected Finder error for >1M shadow-pass steps, got {res_pass:?}"
    );
}

#[test]
fn period_survives_underflowing_and_cross_scale_semi_major_axis() {
    // Circular orbit at r = 1e-110 m, gm = 1.0: a^3 / gm = 1e-330 underflows to
    // 0.0, while the true Keplerian period TAU * a * sqrt(a / gm) (~6.283e-165 s)
    // is finite and normal.
    let r = 1.0e-110_f64;
    let v = 1.0e55_f64;
    let gm = 1.0_f64;
    let sample = AttitudeSample {
        position_m: [r, 0.0, 0.0],
        velocity_m_s: [0.0, v, 0.0],
        sun_position_m: [1.5e11, 0.0, 0.0],
    };
    let expected_period = std::f64::consts::TAU * r * (r / gm).sqrt();
    let geom = Geometry::from_sample(&sample, Some(0.0), gm).unwrap();
    let period = geom.period_s(gm);
    assert!(
        period.is_normal() && (period / expected_period - 1.0).abs() < 1.0e-14,
        "underflowing a^3/gm period {period:e} vs {expected_period:e}"
    );

    let constant = move |_t_s: f64| Some(sample);
    let beta_opts = SeasonOptions {
        limit: EclipseSeasonLimit::Beta {
            limit_rad: deg(10.0),
        },
        shadow_passes: false,
        gm_m3_s2: gm,
        scan_step_s: Some(1.0),
        time_tolerance_s: 1.0e-3,
        ..SeasonOptions::default()
    };
    let seasons = eclipse_seasons(&constant, 0.0, 10.0, &beta_opts).unwrap();
    assert_eq!(seasons.len(), 1);
    let turns = gnss_turn_seasons(
        &GnssAttitudeLaw::FixedBetaYawSteering {
            beta0_rad: deg(10.0),
        },
        &constant,
        0.0,
        10.0,
        &SeasonOptions {
            limit: SeasonOptions::default().limit,
            shadow_passes: true,
            ..beta_opts
        },
    )
    .unwrap();
    assert_eq!(turns.low_beta.len(), 1);

    // At r = 1e-105 m, gm = 1.0, a^3 / gm = 1e-315 is subnormal so the direct
    // cube loses ~22 bits of precision; the scaled formula keeps full accuracy.
    let r_sub = 1.0e-105_f64;
    let v_sub = (gm / r_sub).sqrt();
    let sub_sample = AttitudeSample {
        position_m: [r_sub, 0.0, 0.0],
        velocity_m_s: [0.0, v_sub, 0.0],
        sun_position_m: [1.5e11, 0.0, 0.0],
    };
    let expected_sub = std::f64::consts::TAU * r_sub * (r_sub / gm).sqrt();
    let sub_period = Geometry::from_sample(&sub_sample, None, gm)
        .unwrap()
        .period_s(gm);
    assert!(
        (sub_period / expected_sub - 1.0).abs() < 1.0e-14,
        "subnormal a^3/gm period {sub_period:e} vs {expected_sub:e}"
    );

    // Cross-scale: r = 1e100 m, gm = 1e-250 m^3/s^2 so a / gm = 1e350 overflows
    // while TAU * a * (sqrt(a) / sqrt(gm)) = 2 * pi * 1e275 s is finite.
    let r_wide = 1.0e100_f64;
    let gm_tiny = 1.0e-250_f64;
    let wide_sample = AttitudeSample {
        position_m: [r_wide, 0.0, 0.0],
        velocity_m_s: [0.0, gm_tiny.sqrt() / r_wide.sqrt(), 0.0],
        sun_position_m: [ASTRONOMICAL_UNIT_M, 0.0, 0.0],
    };
    let wide_geom = season_geometry(
        &wide_sample,
        &SeasonOptions::default().with_gm_m3_s2(gm_tiny),
    )
    .unwrap();
    let expected_wide = std::f64::consts::TAU * r_wide * (r_wide.sqrt() / gm_tiny.sqrt());
    assert!(
        (wide_geom.period_s / expected_wide - 1.0).abs() < 1.0e-14,
        "cross-scale period {} vs {expected_wide:e}",
        wide_geom.period_s
    );
}

#[test]
fn orbital_rate_survives_radius_squared_overflow_and_underflow() {
    // Wide eccentric Earth orbit: perigee r_p = 1e150 m, e = 0.99999,
    // apogee r_a = 2e155 m (at orbit noon) where r_a^2 overflows f64::MAX
    // while (h / r_a) / r_a is positive and normal (~7.0587e-229 rad/s).
    let r_p = 1.0e150_f64;
    let e = 0.99999_f64;
    let v_p = (GM_EARTH_M3_S2 * (1.0 + e) / r_p).sqrt();
    let sample = AttitudeSample {
        position_m: [r_p, 0.0, 0.0],
        velocity_m_s: [0.0, v_p, 0.0],
        sun_position_m: [-1.5e11, 0.0, 0.0],
    };
    let geom = season_geometry(&sample, &SeasonOptions::default()).unwrap();
    let momentum = r_p * v_p;
    let parameter = momentum * momentum / GM_EARTH_M3_S2;
    let r_a = parameter / (1.0 - e);
    let expected_noon = (momentum / r_a) / r_a;
    let expected_midnight = momentum / (r_p * r_p);
    let noon = geom.noon_rate_rad_s.expect("noon rate");
    let midnight = geom.midnight_rate_rad_s.expect("midnight rate");
    assert!(noon > 0.0, "noon rate must be positive, got {noon:e}");
    assert!(
        (noon / expected_noon - 1.0).abs() < 1.0e-9,
        "noon rate {noon:e} vs {expected_noon:e}"
    );
    let r_a_from_geom = parameter / (1.0 - geom.eccentricity);
    let expected_noon_from_geom = (momentum / r_a_from_geom) / r_a_from_geom;
    assert!(
        (noon / expected_noon_from_geom - 1.0).abs() < 1.0e-14,
        "noon rate {noon:e} vs osculating {expected_noon_from_geom:e}"
    );
    assert!(
        (midnight / expected_midnight - 1.0).abs() < 1.0e-14,
        "midnight rate {midnight:e} vs {expected_midnight:e}"
    );

    // Rate-limited turn margin at noon uses the positive apogee rate rather than 0.0.
    // With beta = 5 deg and yaw_rate = 1e-228 rad/s, atan(7.06e-229 / 1e-228) ~ 35.2 deg > 5 deg.
    let tilted_sun = [
        -1.5e11 * libm::cos(deg(5.0)),
        0.0,
        1.5e11 * libm::sin(deg(5.0)),
    ];
    let tilted_sample = AttitudeSample {
        sun_position_m: tilted_sun,
        ..sample
    };
    let tilted_traj = move |_t_s: f64| Some(tilted_sample);
    let turns = gnss_turn_seasons(
        &GnssAttitudeLaw::GpsIIR {
            yaw_rate_rad_s: 1.0e-228,
        },
        &tilted_traj,
        0.0,
        10.0,
        &SeasonOptions {
            scan_step_s: Some(1.0),
            time_tolerance_s: 1.0e-3,
            ..SeasonOptions::default()
        },
    )
    .unwrap();
    assert_eq!(turns.noon.len(), 1, "expected noon turn season: {turns:?}");

    // Sun along orbit normal exercises yaw_rate_margin's apogee/perigee fallback.
    let normal_sample = AttitudeSample {
        sun_position_m: [0.0, 0.0, 1.5e11],
        ..sample
    };
    let normal_geom = Geometry::from_sample(&normal_sample, None, GM_EARTH_M3_S2).unwrap();
    assert!(normal_geom.rate_rad_s(true).is_none());
    let normal_margin = normal_geom.yaw_rate_margin(1.0e-228, true).unwrap();
    assert!(normal_margin.is_finite() && normal_margin > 0.0);

    // Small eccentric orbit starting at apogee r_a = 1e-152 m, e = 1 - 1e-10,
    // gm = 1.0: perigee r_p ~ 5e-163 m has r_p^2 underflow to 0.0 while
    // (h / r_p) / r_p ~ 4e243 rad/s is finite and positive.
    let r_small_a = 1.0e-152_f64;
    let one_minus_e = 1.0e-10_f64;
    let gm = 1.0_f64;
    let v_small_a = (gm * one_minus_e / r_small_a).sqrt();
    let small_sample = AttitudeSample {
        position_m: [r_small_a, 0.0, 0.0],
        velocity_m_s: [0.0, v_small_a, 0.0],
        sun_position_m: [-1.5e11, 0.0, 0.0],
    };
    let small_geom = Geometry::from_sample(&small_sample, None, gm).unwrap();
    let h_small = r_small_a * v_small_a;
    let p_small = h_small * h_small / gm;
    let r_small_p = p_small / (1.0 + small_geom.eccentricity);
    let expected_small_noon = (h_small / r_small_p) / r_small_p;
    let small_noon = small_geom.rate_rad_s(true).expect("small noon rate");
    assert!(
        small_noon.is_finite()
            && small_noon > 0.0
            && (small_noon / expected_small_noon - 1.0).abs() < 1.0e-12,
        "small orbit perigee rate {small_noon:e} vs {expected_small_noon:e}"
    );
    let small_traj = move |_t_s: f64| Some(small_sample);
    let small_turns = gnss_turn_seasons(
        &GnssAttitudeLaw::GpsIIR {
            yaw_rate_rad_s: 1.0e244,
        },
        &small_traj,
        0.0,
        10.0,
        &SeasonOptions {
            gm_m3_s2: gm,
            scan_step_s: Some(1.0),
            time_tolerance_s: 1.0e-3,
            ..SeasonOptions::default()
        },
    )
    .unwrap();
    assert_eq!(small_turns.noon.len(), 1);
}
