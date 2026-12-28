//! Eclipse seasons of an Earth orbit and yaw-turn seasons of GNSS satellites.
//!
//! An eclipse season is a span of time in which the Sun's elevation above the
//! orbit plane, beta, is small enough for the orbit to cross the Earth's
//! shadow on each revolution. [`eclipse_seasons`] finds the seasons of a
//! trajectory in a time window, with their entry and exit instants, the least
//! `|beta|`, and the shadow crossing of each revolution. For a GNSS satellite
//! [`gnss_turn_seasons`] finds the spans in which its attitude law leaves
//! nominal yaw steering around orbit noon and orbit midnight, at the beta
//! limits of that law. [`constellation_seasons_serial`] and
//! [`constellation_seasons_parallel`] do both for every satellite of a
//! constellation.
//!
//! The trajectory is an [`AttitudeTrajectory`]: satellite position and
//! velocity and the geocentric Sun position, in one geocentric inertial frame,
//! as a function of time in seconds on a uniform scale.
//! [`OrbitAttitudeTrajectory`](crate::astro::attitude::gnss::OrbitAttitudeTrajectory)
//! supplies these for SP3 products, broadcast ephemerides, analytic
//! propagators and dense output on the TDB seconds past J2000 axis, with the
//! Sun from the analytic series of
//! [`sun_moon_gcrs_at_tdb_seconds`](crate::astro::bodies::sun_moon::sun_moon_gcrs_at_tdb_seconds)
//! or a JPL DE ephemeris. Every closure `Fn(f64) -> Option<AttitudeSample>`
//! is a trajectory too. A window is given by two instants on the trajectory's
//! time axis; [`j2000_seconds`](crate::astro::time::j2000_seconds) and
//! [`tdb_from_tt_j2000_seconds`](crate::astro::time::tdb_from_tt_j2000_seconds)
//! turn a calendar date of TT (GPS time plus 51.184 s) into TDB seconds past
//! J2000.
//!
//! # Quantities and their references
//!
//! - **Beta** is `pi / 2` less the angle between the Sun position and the
//!   orbital angular momentum `r x v`, as Orekit 13.1.10 forms it in
//!   `BetaAngleDetector.calculateBetaAngle` and `GNSSAttitudeContext`
//!   (Hipparchus 4.0.3 `Vector3D.angle` and `FastMath`). It is positive on the
//!   `r x v` side of the plane. The values are those of the Orekit timing of
//!   [`crate::astro::attitude::gnss`], and agree with
//!   [`beta_angle_from_state`](crate::astro::angles::beta_angle_from_state),
//!   which forms the same angle in degrees as `90 - acos`, to rounding.
//! - **Sun** positions come from the trajectory. The analytic series is the
//!   low-precision solar series of Montenbruck and Gill (2000), Section
//!   3.3.2, as RTKLIB carries it, rotated to GCRS.
//! - **Shadow** boundaries are the zeros of the switching functions of Orekit
//!   13.1.10's `EclipseDetector` as `SolarRadiationPressure` configures them:
//!   `separation - limb radius - Sun radius + 1e-10` for the penumbra and
//!   `separation - limb radius + Sun radius - 1e-10` for the umbra, in
//!   radians, from `OccultationEngine.angles`. The separation is the angle at
//!   the satellite between the Sun and the Earth's centre, the limb radius the
//!   apparent radius of the Earth's limb toward the Sun, and the Sun radius
//!   the apparent radius of a Sun of the IAU 2015 nominal radius. The Earth is
//!   the sphere or ellipsoid of [`EarthShadowModel`], as in
//!   [`orekit_earth_lighting_ratio_m`](crate::astro::events::eclipse::orekit_earth_lighting_ratio_m):
//!   that lighting ratio is partly masked exactly where the penumbra function
//!   is negative and zero exactly where the umbra function is not positive.
//!   The eclipse events of the numerical propagator use the same switching
//!   functions. The Moon's shadow is not considered.
//! - **Turn limits** are those of the attitude laws of
//!   [`crate::astro::attitude::gnss`]; see [`gnss_turn_limits`].
//!
//! # Season definition
//!
//! No reference implementation computes eclipse seasons. The definition here
//! applies the shadow geometry above to the osculating orbit:
//!
//! At an instant the satellite's position and velocity define a Kepler
//! ellipse about the Earth's centre (with [`SeasonOptions::gm_m3_s2`]). With
//! the Sun held at its position of that instant, the *clearance* of the orbit
//! is the least value of the penumbra (or umbra) switching function over the
//! ellipse, in radians: negative where some point of the orbit lies inside the
//! shadow cone. The season is the span in which the clearance is negative.
//! [`season_geometry`] returns the clearances at one instant.
//!
//! For a circular orbit of radius `r` the deepest point is orbit midnight,
//! where the Sun is `|beta|` from the direction of the Earth's centre less
//! the parallax of the orbit radius, so the season is, to that parallax,
//! `|beta| < asin(R_earth / r) + asin(R_sun / d_sun)` for the penumbra and
//! `|beta| < asin(R_earth / r) - asin(R_sun / d_sun)` for the umbra: 14.15 and
//! 13.61 deg for a GPS orbit of radius 26560 km, 8.96 and 8.43 deg for a
//! geostationary orbit. On an eccentric orbit the limit depends on where the
//! perigee lies from the Sun, and the clearance follows it.
//! [`EclipseSeasonLimit::Beta`] bounds the season by a fixed `|beta|` instead.
//!
//! The clearance is scanned on a uniform grid and its changes of sign are
//! bisected with the shared [`EventFinder`]. The osculating orbit of a
//! perturbed trajectory varies within a revolution, which can move the
//! clearance through zero more than once where beta changes slowly; spans
//! less than one orbital period apart are reported as one season.
//!
//! The shadow crossings are found on the trajectory itself. The penumbra
//! switching function along the trajectory is sampled on a uniform grid and
//! its minimum in each revolution, near orbit midnight, is refined; between
//! neighbouring samples and minima it is monotone, and each change of sign
//! is bisected, so a grazing crossing shorter than the grid step is found
//! from its minimum. A minimum is looked for in the first and the last step
//! of the window as well, where it has a sample on one side only, so every
//! crossing that starts and ends inside the window is found, whatever the
//! window's length. The satellite is a point of its own osculating orbit,
//! so the clearance is negative wherever the satellite is in the shadow, and
//! every crossing lies inside a season: where a crossing falls in a dip of
//! the clearance shorter than the scan step, its season is found from the
//! crossing. With [`SeasonOptions::shadow_passes`] off the seasons come from
//! the scan alone.
//!
//! # References
//!
//! - Kouba J. (2009) A simplified yaw-attitude model for eclipsing GPS
//!   satellites. GPS Solutions 13:1-12.
//! - Montenbruck O., Gill E. (2000) Satellite Orbits. Springer. Sections
//!   3.3.2 and 3.4.2.
//! - Orekit 13.1.10, `org.orekit.propagation.events.BetaAngleDetector`,
//!   `org.orekit.propagation.events.EclipseDetector`,
//!   `org.orekit.utils.OccultationEngine` and
//!   `org.orekit.forces.radiation.SolarRadiationPressure` (Apache-2.0).
//! - The references of [`crate::astro::attitude::gnss`] for the attitude
//!   laws.

use std::cell::RefCell;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

#[cfg(feature = "parallel")]
use rayon::prelude::*;

use crate::astro::attitude::gnss::{
    orekit_beta_rad, AttitudeMode, AttitudeSample, AttitudeTrajectory, CosineTurnParameters,
    CosineTurnStartAngle, GnssAttitudeError, GnssAttitudeLaw,
};
use crate::astro::constants::earth::GM_EARTH_M3_S2;
use crate::astro::events::eclipse::orekit::eclipse_detector_g;
use crate::astro::events::eclipse::{EarthShadowModel, EclipseError};
use crate::astro::events::root::{try_bisect_crossing_until, RootError};
use crate::astro::events::{CrossingDirection, EventFinder, EventFinderError};
use crate::astro::math::ad::Vec3;
use crate::astro::math::vec3::{add3, cross3, dot3, norm3, scale3, sub3};

/// Points of the osculating orbit sampled before the clearance is refined.
const ORBIT_SCAN_POINTS: usize = 48;
/// Golden-section steps that refine the clearance of the osculating orbit.
const ORBIT_REFINE_STEPS: usize = 40;
/// Golden-section steps allowed for an instant refined to the time tolerance.
const REFINE_STEPS: usize = 128;
/// Steps a search for the turning points of a function samples at most.
const MAX_KNOT_STEPS: f64 = 1.0e6;
/// The Sun's direction is taken to lie along the orbit normal where its
/// projection on the orbit plane is no longer than this, as a fraction of its
/// length. The orbit then has no noon and no midnight.
const SUN_ON_NORMAL: f64 = 1.0e-12;
/// `(sqrt(5) - 1) / 2`.
const INVERSE_GOLDEN_RATIO: f64 = 0.618_033_988_749_894_9;
/// The scan of a window uses this many steps per orbital period by default.
const SEASON_STEPS_PER_PERIOD: f64 = 8.0;
/// The shadow-crossing search uses this many steps per orbital period on a
/// circular orbit.
const PASS_STEPS_PER_PERIOD: f64 = 16.0;

/// What bounds an eclipse season.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum EclipseSeasonLimit {
    /// The osculating orbit reaches the Earth's penumbra.
    Penumbra,
    /// The osculating orbit reaches the Earth's umbra.
    Umbra,
    /// `|beta|` is below a fixed angle, in `(0, pi / 2]` rad.
    Beta {
        /// The limit of `|beta|`, rad.
        limit_rad: f64,
    },
}

/// Controls of a season search.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SeasonOptions {
    /// What bounds an eclipse season. The default is
    /// [`EclipseSeasonLimit::Penumbra`].
    pub limit: EclipseSeasonLimit,
    /// The Earth figure of the shadow. The default is
    /// [`EarthShadowModel::Wgs84Oblate`], as for the radiation pressure models.
    pub earth: EarthShadowModel,
    /// Step of the scan over the window, in seconds. `None`, the default,
    /// takes one eighth of the osculating orbital period at the window start.
    /// A season shorter than the step can be missed unless a shadow crossing
    /// found with `shadow_passes` lies in it.
    pub scan_step_s: Option<f64>,
    /// Tolerance of every instant returned, in seconds. The default is 1 ms.
    pub time_tolerance_s: f64,
    /// Whether [`eclipse_seasons`] finds the shadow crossings of the window.
    /// The default is `true`. The crossings are searched over the whole
    /// window, at a sixteenth of the orbital period or less.
    pub shadow_passes: bool,
    /// Gravitational parameter of the osculating orbit, m^3/s^2. The default
    /// is the WGS84 value
    /// [`GM_EARTH_M3_S2`].
    pub gm_m3_s2: f64,
}

impl Default for SeasonOptions {
    fn default() -> Self {
        Self {
            limit: EclipseSeasonLimit::Penumbra,
            earth: EarthShadowModel::default(),
            scan_step_s: None,
            time_tolerance_s: 1.0e-3,
            shadow_passes: true,
            gm_m3_s2: GM_EARTH_M3_S2,
        }
    }
}

impl SeasonOptions {
    /// Set what bounds an eclipse season.
    #[must_use]
    pub fn with_limit(mut self, limit: EclipseSeasonLimit) -> Self {
        self.limit = limit;
        self
    }

    /// Set the Earth figure of the shadow.
    #[must_use]
    pub fn with_earth(mut self, earth: EarthShadowModel) -> Self {
        self.earth = earth;
        self
    }

    /// Set the step of the scan over the window, in seconds.
    #[must_use]
    pub fn with_scan_step_s(mut self, scan_step_s: f64) -> Self {
        self.scan_step_s = Some(scan_step_s);
        self
    }

    /// Set the tolerance of every instant returned, in seconds.
    #[must_use]
    pub fn with_time_tolerance_s(mut self, time_tolerance_s: f64) -> Self {
        self.time_tolerance_s = time_tolerance_s;
        self
    }

    /// Set whether [`eclipse_seasons`] finds the shadow crossings.
    #[must_use]
    pub fn with_shadow_passes(mut self, shadow_passes: bool) -> Self {
        self.shadow_passes = shadow_passes;
        self
    }

    /// Set the gravitational parameter of the osculating orbit, m^3/s^2.
    #[must_use]
    pub fn with_gm_m3_s2(mut self, gm_m3_s2: f64) -> Self {
        self.gm_m3_s2 = gm_m3_s2;
        self
    }
}

/// Why a season search failed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum SeasonError {
    /// A window bound, step, tolerance, limit, rate or gravitational
    /// parameter is outside its domain.
    #[error("invalid season input {field}: {reason}")]
    InvalidInput {
        /// The input.
        field: &'static str,
        /// What is wrong with it.
        reason: &'static str,
    },
    /// The trajectory returned no state at an instant the search needs.
    #[error("trajectory has no state at t = {t_s} s")]
    TrajectoryUnavailable {
        /// The instant requested from the trajectory.
        t_s: f64,
    },
    /// A state is not finite, or its position, Sun position or angular
    /// momentum has zero length, so no orbit plane or beta is defined; or the
    /// Sun lies along the orbit normal where a result depends on the place of
    /// orbit noon.
    #[error("degenerate orbit or Sun geometry: {reason}")]
    DegenerateGeometry {
        /// The instant, when the state came from a trajectory.
        t_s: Option<f64>,
        /// What is degenerate.
        reason: &'static str,
    },
    /// The osculating orbit is not an ellipse.
    #[error("osculating orbit is not closed: eccentricity {eccentricity}")]
    OpenOrbit {
        /// The instant, when the state came from a trajectory.
        t_s: Option<f64>,
        /// The osculating eccentricity.
        eccentricity: f64,
    },
    /// The shadow geometry is undefined at a point of the trajectory or of
    /// its osculating orbit, as where that point lies inside the Earth.
    #[error("shadow geometry is undefined: {source}")]
    Shadow {
        /// The instant, when the state came from a trajectory.
        t_s: Option<f64>,
        /// The failure of the shadow geometry.
        source: EclipseError,
    },
    /// The attitude law's parameters are outside their domain.
    #[error("invalid attitude law: {0}")]
    Law(GnssAttitudeError),
    /// The scan could not be carried out, as where the window holds more
    /// than a million scan steps.
    #[error("season search failed: {0}")]
    Finder(EventFinderError),
}

/// A span in which `|beta|` stays below a limit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SeasonSpan {
    /// Start of the span, in the trajectory's seconds: the instant the limit
    /// is met, or the window start where the span was already under way.
    pub entry_s: f64,
    /// End of the span: the instant the limit is left, or the window end
    /// where the span continues past it.
    pub exit_s: f64,
    /// Whether `entry_s` is the instant the limit is met. `false` where the
    /// span was already under way at the window start.
    pub entry_in_window: bool,
    /// Whether `exit_s` is the instant the limit is left. `false` where the
    /// span continues past the window end.
    pub exit_in_window: bool,
    /// Beta at `entry_s`, rad.
    pub entry_beta_rad: f64,
    /// Beta at `exit_s`, rad.
    pub exit_beta_rad: f64,
    /// The least `|beta|` of the span, rad: its value at
    /// `min_abs_beta_epoch_s`.
    pub min_abs_beta_rad: f64,
    /// The instant of the least `|beta|`: where beta changes sign, or else
    /// where the scan finds `|beta|` least, refined to the time tolerance.
    pub min_abs_beta_epoch_s: f64,
}

impl SeasonSpan {
    /// Length of the span, `exit_s - entry_s`, in seconds.
    #[must_use]
    pub fn duration_s(&self) -> f64 {
        self.exit_s - self.entry_s
    }
}

/// One crossing of the Earth's shadow.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ShadowPass {
    /// The instant the satellite enters the penumbra.
    pub penumbra_entry_s: f64,
    /// The instant the satellite leaves the penumbra.
    pub penumbra_exit_s: f64,
    /// The instant the satellite enters the umbra; `None` for a crossing that
    /// stays in the penumbra.
    pub umbra_entry_s: Option<f64>,
    /// The instant the satellite leaves the umbra; `None` for a crossing that
    /// stays in the penumbra.
    pub umbra_exit_s: Option<f64>,
    /// The instant the penumbra switching function is least, near orbit
    /// midnight.
    pub deepest_s: f64,
    /// Beta at `deepest_s`, rad.
    pub beta_rad: f64,
    /// Time in the shadow, penumbra included:
    /// `penumbra_exit_s - penumbra_entry_s`, in seconds.
    pub duration_s: f64,
    /// Time in the umbra, in seconds; zero for a crossing that stays in the
    /// penumbra.
    pub umbra_duration_s: f64,
}

/// An eclipse season.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct EclipseSeason {
    /// When the season runs, and beta through it.
    pub span: SeasonSpan,
    /// The shadow crossings whose deepest instant lies in the season, in time
    /// order, one per revolution: every crossing that starts and ends inside
    /// the window. A crossing under way at either end of the window is left
    /// out. Empty where [`SeasonOptions::shadow_passes`] is `false`.
    pub passes: Vec<ShadowPass>,
}

impl EclipseSeason {
    /// The crossing with the longest time in shadow, penumbra included.
    #[must_use]
    pub fn longest_pass(&self) -> Option<&ShadowPass> {
        self.passes
            .iter()
            .max_by(|a, b| a.duration_s.total_cmp(&b.duration_s))
    }
}

/// Orbit and shadow geometry of one state, as the season search reads it.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SeasonGeometry {
    /// Sun elevation above the orbit plane, positive on the `r x v` side,
    /// rad.
    pub beta_rad: f64,
    /// The penumbra switching function at the satellite, rad: Orekit's
    /// `EclipseDetector` value with the penumbra margin of
    /// `SolarRadiationPressure`. Negative where the satellite is in the
    /// penumbra or the umbra.
    pub penumbra_function_rad: f64,
    /// The umbra switching function at the satellite, rad: Orekit's
    /// `EclipseDetector` value with the umbra margin of
    /// `SolarRadiationPressure`. Negative where the satellite is in the
    /// umbra.
    pub umbra_function_rad: f64,
    /// Least value of the penumbra switching function over the osculating
    /// orbit, rad. Negative where the orbit reaches the penumbra.
    pub penumbra_clearance_rad: f64,
    /// Least value of the umbra switching function over the osculating
    /// orbit, rad. Negative where the orbit reaches the umbra.
    pub umbra_clearance_rad: f64,
    /// Eccentricity of the osculating orbit.
    pub eccentricity: f64,
    /// Period of the osculating orbit, in seconds.
    pub period_s: f64,
    /// Orbital angular rate of the osculating orbit at orbit noon, the point
    /// of the orbit in the direction of the Sun's projection on the orbit
    /// plane, rad/s. `None` where the Sun's direction is within 1e-12 rad of
    /// the orbit normal: its projection on the orbit plane is then lost to
    /// rounding, and the orbit has no noon.
    pub noon_rate_rad_s: Option<f64>,
    /// Orbital angular rate of the osculating orbit at orbit midnight, the
    /// point opposite orbit noon, rad/s. `None` where `noon_rate_rad_s` is.
    pub midnight_rate_rad_s: Option<f64>,
}

/// The beta limit below which an attitude law leaves nominal yaw steering.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum BetaLimit {
    /// `|beta|` below a fixed angle.
    Fixed {
        /// The limit of `|beta|`, rad.
        limit_rad: f64,
    },
    /// `|beta|` below `atan(orbital rate / yaw rate)` (Kouba 2009), where the
    /// nominal yaw rate at orbit noon or midnight, `orbital rate /
    /// tan|beta|`, exceeds the maximum yaw rate. The orbital rate is that of
    /// the osculating orbit at orbit noon for a noon turn and at orbit
    /// midnight for a midnight turn. With the Sun along the orbit normal the
    /// orbit has no noon; `|beta|` is then compared with the limits at the
    /// rates of perigee and apogee, between which every other rate lies.
    YawRate {
        /// The maximum yaw rate, rad/s.
        yaw_rate_rad_s: f64,
    },
    /// Below one angle while `|beta|` falls and at or below another while it
    /// rises: the span starts where `|beta|` falls through `enter_rad` and
    /// ends where it rises through `exit_rad`. Where `|beta|` turns between
    /// the two angles the limit changes with its direction, and a span ends
    /// or starts at the turning point: with `enter_rad` above `exit_rad` a
    /// span ends at a minimum of `|beta|` and starts at a maximum, and with
    /// `enter_rad` below `exit_rad` it starts at a minimum and ends at a
    /// maximum.
    Hysteresis {
        /// The limit of `|beta|` while it falls, rad.
        enter_rad: f64,
        /// The limit of `|beta|` while it rises, rad.
        exit_rad: f64,
    },
}

/// One departure of an attitude law from nominal yaw steering and its beta
/// limit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct TurnLimit {
    /// The part of the law that applies below the limit.
    pub mode: AttitudeMode,
    /// The beta limit.
    pub limit: BetaLimit,
}

/// The beta limits of an attitude law.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GnssTurnLimits {
    /// The turn around orbit noon.
    pub noon: Option<TurnLimit>,
    /// The turn around orbit midnight, or the shadow-crossing law.
    pub midnight: Option<TurnLimit>,
    /// A mode held over the whole orbit at low beta: orbit-normal mode or
    /// yaw steering with a modified Sun elevation.
    pub low_beta: Option<TurnLimit>,
}

/// A span in which an attitude law leaves nominal yaw steering on each
/// revolution.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct YawTurnSeason {
    /// The part of the law that applies in the span.
    pub mode: AttitudeMode,
    /// The beta limit that bounds the span.
    pub limit: BetaLimit,
    /// When the span runs, and beta through it.
    pub span: SeasonSpan,
}

/// The yaw-turn seasons of a GNSS satellite.
#[derive(Debug, Clone, PartialEq, Default)]
#[non_exhaustive]
pub struct GnssTurnSeasons {
    /// Spans with a turn around orbit noon.
    pub noon: Vec<YawTurnSeason>,
    /// Spans with a turn around orbit midnight or a shadow-crossing law.
    pub midnight: Vec<YawTurnSeason>,
    /// Spans with a mode held over the whole orbit at low beta.
    pub low_beta: Vec<YawTurnSeason>,
}

/// The seasons of one satellite of a constellation.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SatelliteSeasons {
    /// Its eclipse seasons, in time order.
    pub eclipse: Vec<EclipseSeason>,
    /// Its yaw-turn seasons; empty for a satellite given no attitude law.
    pub turns: GnssTurnSeasons,
}

/// The beta limit `atan(orbital rate / yaw rate)` below which the nominal yaw
/// rate at orbit noon or midnight exceeds a maximum yaw rate (Kouba 2009),
/// rad.
///
/// With the GPS orbital rate of 0.00836 deg/s it is 2.39 deg for the GPS IIR
/// rate of 0.20 deg/s and 4.35 deg for the GPS IIF rate of 0.11 deg/s.
///
/// Errors: an orbital rate that is negative or not finite, or a yaw rate that
/// is not finite and positive ([`SeasonError::InvalidInput`]).
pub fn yaw_rate_beta_limit_rad(
    orbital_rate_rad_s: f64,
    yaw_rate_rad_s: f64,
) -> Result<f64, SeasonError> {
    if !(orbital_rate_rad_s.is_finite() && orbital_rate_rad_s >= 0.0) {
        return Err(invalid(
            "orbital_rate_rad_s",
            "must be finite and not negative",
        ));
    }
    if !(yaw_rate_rad_s.is_finite() && yaw_rate_rad_s > 0.0) {
        return Err(invalid("yaw_rate_rad_s", "must be finite and positive"));
    }
    Ok(libm::atan(orbital_rate_rad_s / yaw_rate_rad_s))
}

/// The beta limits at which `law` leaves nominal yaw steering.
///
/// - GPS IIA, IIF and GLONASS-M: a noon turn below
///   `atan(orbital rate / yaw rate)` (Kouba 2009; Dilssner et al. 2011) and
///   the shadow-crossing law below `pi` less the law's shadow limit, the
///   largest Sun-satellite angle an orbit of that beta reaches (13.25 deg for
///   GPS, 14.2 deg for GLONASS-M).
/// - GPS IIR and IIR-M, and Orekit's rate-parameterized Galileo law: noon and
///   midnight turns below `atan(orbital rate / yaw rate)`.
/// - Galileo IOV and GPS III: noon and midnight turns below `beta_y`.
/// - Galileo FOC and BeiDou-3 CAST: noon and midnight turns below the cosine
///   turn's beta limit.
/// - BeiDou-2 IGSO and MEO: orbit-normal mode, below the yaw-steering to
///   orbit-normal limit while `|beta|` falls and at or below the orbit-normal
///   to yaw-steering limit while it rises ([`BetaLimit::Hysteresis`]). The
///   law makes each switch at the orbit quadrature after the limit is
///   passed, and takes the direction of `|beta|` from its change over the
///   last revolution.
/// - BeiDou-3 SECM: modified yaw steering below `beta_0`.
/// - A BeiDou-3 MEO of unknown manufacturer: the CAST turns and the SECM
///   modified yaw steering, each as its manufacturer would apply it.
/// - Orbit-normal mode at all times: no limit.
///
/// The law's parameters are checked as the attitude evaluation checks them.
pub fn gnss_turn_limits(law: &GnssAttitudeLaw) -> Result<GnssTurnLimits, SeasonError> {
    law.validate().map_err(SeasonError::Law)?;
    let turn = |mode, limit| Some(TurnLimit { mode, limit });
    let rate = |yaw_rate_rad_s| BetaLimit::YawRate { yaw_rate_rad_s };
    let fixed = |limit_rad| BetaLimit::Fixed { limit_rad };
    let cosine_limit = |parameters: CosineTurnParameters| match parameters.start_angle {
        CosineTurnStartAngle::OrbitAngle => parameters.beta_limit_rad,
        CosineTurnStartAngle::Colinearity => {
            parameters.beta_limit_rad.min(parameters.start_angle_rad)
        }
    };
    let none = GnssTurnLimits {
        noon: None,
        midnight: None,
        low_beta: None,
    };
    Ok(match *law {
        GnssAttitudeLaw::GpsIIA {
            yaw_rate_rad_s,
            shadow_limit_rad,
            ..
        }
        | GnssAttitudeLaw::GpsIIF {
            yaw_rate_rad_s,
            shadow_limit_rad,
            ..
        }
        | GnssAttitudeLaw::GlonassM {
            yaw_rate_rad_s,
            shadow_limit_rad,
        } => GnssTurnLimits {
            noon: turn(AttitudeMode::NoonTurn, rate(yaw_rate_rad_s)),
            midnight: turn(AttitudeMode::Shadow, fixed(PI - shadow_limit_rad)),
            ..none
        },
        GnssAttitudeLaw::GpsIIR { yaw_rate_rad_s }
        | GnssAttitudeLaw::GalileoIovYawRate { yaw_rate_rad_s } => GnssTurnLimits {
            noon: turn(AttitudeMode::NoonTurn, rate(yaw_rate_rad_s)),
            midnight: turn(AttitudeMode::MidnightTurn, rate(yaw_rate_rad_s)),
            ..none
        },
        GnssAttitudeLaw::GalileoIov { beta_y_rad, .. } => GnssTurnLimits {
            noon: turn(AttitudeMode::NoonTurn, fixed(beta_y_rad)),
            midnight: turn(AttitudeMode::MidnightTurn, fixed(beta_y_rad)),
            ..none
        },
        GnssAttitudeLaw::CosineTurn(parameters) => {
            let limit = cosine_limit(parameters);
            GnssTurnLimits {
                noon: turn(AttitudeMode::NoonTurn, fixed(limit)),
                midnight: turn(AttitudeMode::MidnightTurn, fixed(limit)),
                ..none
            }
        }
        GnssAttitudeLaw::BeidouOrbitNormalSwitch {
            ys_to_on_beta_rad,
            on_to_ys_beta_rad,
        } => GnssTurnLimits {
            low_beta: turn(
                AttitudeMode::OrbitNormal,
                BetaLimit::Hysteresis {
                    enter_rad: ys_to_on_beta_rad,
                    exit_rad: on_to_ys_beta_rad,
                },
            ),
            ..none
        },
        GnssAttitudeLaw::FixedBetaYawSteering { beta0_rad } => GnssTurnLimits {
            low_beta: turn(AttitudeMode::ModifiedYawSteering, fixed(beta0_rad)),
            ..none
        },
        GnssAttitudeLaw::Beidou3MeoUnknownManufacturer {
            cast,
            secm_beta0_rad,
        } => {
            let cast_limit = cosine_limit(cast);
            GnssTurnLimits {
                noon: turn(AttitudeMode::NoonTurn, fixed(cast_limit)),
                midnight: turn(AttitudeMode::MidnightTurn, fixed(cast_limit)),
                low_beta: turn(AttitudeMode::ModifiedYawSteering, fixed(secm_beta0_rad)),
            }
        }
        GnssAttitudeLaw::OrbitNormal => none,
    })
}

/// Orbit and Sun geometry of one state.
#[derive(Debug, Clone, Copy)]
struct Geometry {
    t_s: Option<f64>,
    position: [f64; 3],
    sun: [f64; 3],
    beta: f64,
    /// `|r x v|`.
    momentum: f64,
    /// Semi-latus rectum of the osculating orbit.
    parameter: f64,
    eccentricity: f64,
    /// Unit vector in the orbit plane away from the Sun's projection on it:
    /// the direction of orbit midnight. With the Sun along the orbit normal
    /// it is the satellite's own direction, a reference for `orbit_point`
    /// only.
    midnight: [f64; 3],
    /// Whether the Sun's projection on the orbit plane gives the orbit a
    /// noon and a midnight.
    sun_in_plane: bool,
    /// Unit vector in the orbit plane a quarter revolution after `midnight`.
    quadrature: [f64; 3],
    /// Components of the eccentricity vector along `midnight` and
    /// `quadrature`.
    eccentricity_midnight: f64,
    eccentricity_quadrature: f64,
}

impl Geometry {
    fn from_sample(
        sample: &AttitudeSample,
        t_s: Option<f64>,
        gm_m3_s2: f64,
    ) -> Result<Self, SeasonError> {
        let degenerate = |reason| SeasonError::DegenerateGeometry { t_s, reason };
        let position = sample.position_m;
        let velocity = sample.velocity_m_s;
        let sun = sample.sun_position_m;
        if !position
            .iter()
            .chain(&velocity)
            .chain(&sun)
            .all(|component| component.is_finite())
        {
            return Err(degenerate("state is not finite"));
        }
        let radius = norm3(position);
        let sun_distance = norm3(sun);
        let momentum_vector = cross3(position, velocity);
        let momentum = norm3(momentum_vector);
        if !radius.is_normal() || !sun_distance.is_normal() || !momentum.is_normal() {
            return Err(degenerate(
                "position, Sun position or angular momentum has no finite non-zero length",
            ));
        }
        let beta = orekit_beta_rad(sample);
        let normal = scale3(momentum_vector, 1.0 / momentum);
        let parameter = momentum * momentum / gm_m3_s2;
        let eccentricity_vector = sub3(
            scale3(cross3(velocity, momentum_vector), 1.0 / gm_m3_s2),
            scale3(position, 1.0 / radius),
        );
        let eccentricity = norm3(eccentricity_vector);
        if !beta.is_finite() || !parameter.is_normal() || !eccentricity.is_finite() {
            return Err(degenerate("orbit elements are not finite"));
        }
        if eccentricity >= 1.0 {
            return Err(SeasonError::OpenOrbit { t_s, eccentricity });
        }
        let sun_direction = scale3(sun, 1.0 / sun_distance);
        let sun_in_plane = sub3(sun_direction, scale3(normal, dot3(sun_direction, normal)));
        let in_plane = norm3(sun_in_plane);
        // With the Sun along the orbit normal every in-plane direction is as
        // far from it; the satellite's own direction then stands in.
        let midnight = if in_plane > SUN_ON_NORMAL {
            scale3(sun_in_plane, -1.0 / in_plane)
        } else {
            let radial = scale3(position, 1.0 / radius);
            let in_plane_radial = sub3(radial, scale3(normal, dot3(radial, normal)));
            scale3(in_plane_radial, 1.0 / norm3(in_plane_radial))
        };
        let quadrature = cross3(normal, midnight);
        Ok(Self {
            t_s,
            position,
            sun,
            beta,
            momentum,
            parameter,
            eccentricity,
            midnight,
            sun_in_plane: in_plane > SUN_ON_NORMAL,
            quadrature,
            eccentricity_midnight: dot3(eccentricity_vector, midnight),
            eccentricity_quadrature: dot3(eccentricity_vector, quadrature),
        })
    }

    fn at<T: AttitudeTrajectory + ?Sized>(
        trajectory: &T,
        t_s: f64,
        gm_m3_s2: f64,
    ) -> Result<Self, SeasonError> {
        let sample = trajectory
            .sample(t_s)
            .ok_or(SeasonError::TrajectoryUnavailable { t_s })?;
        Self::from_sample(&sample, Some(t_s), gm_m3_s2)
    }

    fn period_s(&self, gm_m3_s2: f64) -> f64 {
        let semi_major_axis = self.parameter / (1.0 - self.eccentricity * self.eccentricity);
        let ratio_cubed = semi_major_axis * semi_major_axis * semi_major_axis / gm_m3_s2;
        let direct = TAU * ratio_cubed.sqrt();
        if ratio_cubed.is_normal() && direct.is_normal() {
            direct
        } else {
            let scaled = semi_major_axis * (semi_major_axis.sqrt() / gm_m3_s2.sqrt());
            if scaled.is_normal() {
                TAU * scaled
            } else {
                (TAU * semi_major_axis) * (semi_major_axis.sqrt() / gm_m3_s2.sqrt())
            }
        }
    }

    fn angular_rate_at_radius(&self, radius: f64) -> f64 {
        let radius_sq = radius * radius;
        if radius_sq.is_normal() {
            self.momentum / radius_sq
        } else {
            (self.momentum / radius) / radius
        }
    }

    /// Orbital angular rate of the osculating orbit at orbit noon or orbit
    /// midnight; `None` with the Sun along the orbit normal.
    fn rate_rad_s(&self, noon: bool) -> Option<f64> {
        let along = if noon {
            -self.eccentricity_midnight
        } else {
            self.eccentricity_midnight
        };
        let radius = self.parameter / (1.0 + along);
        self.sun_in_plane
            .then(|| self.angular_rate_at_radius(radius))
    }

    /// `|beta|` less the limit of a rate-limited turn at orbit noon or orbit
    /// midnight, `atan(orbital rate / yaw rate)`.
    ///
    /// With the Sun along the orbit normal the orbit has no noon. The rate at
    /// every point of the orbit lies between those of apogee and perigee;
    /// where the two give the difference one sign, the value nearer zero is
    /// returned, and where they do not the result is undefined.
    fn yaw_rate_margin(&self, yaw_rate_rad_s: f64, noon: bool) -> Result<f64, SeasonError> {
        let margin = |rate_rad_s: f64| -> Result<f64, SeasonError> {
            if !(rate_rad_s.is_finite() && rate_rad_s > 0.0) {
                return Err(SeasonError::DegenerateGeometry {
                    t_s: self.t_s,
                    reason: "osculating orbital rate is not finite and positive",
                });
            }
            Ok(self.beta.abs() - yaw_rate_beta_limit_rad(rate_rad_s, yaw_rate_rad_s)?)
        };
        if let Some(rate_rad_s) = self.rate_rad_s(noon) {
            return margin(rate_rad_s);
        }
        let at_perigee =
            margin(self.angular_rate_at_radius(self.parameter / (1.0 + self.eccentricity)))?;
        let at_apogee =
            margin(self.angular_rate_at_radius(self.parameter / (1.0 - self.eccentricity)))?;
        if at_perigee >= 0.0 {
            Ok(at_perigee)
        } else if at_apogee < 0.0 {
            Ok(at_apogee)
        } else {
            Err(SeasonError::DegenerateGeometry {
                t_s: self.t_s,
                reason: "the Sun is along the orbit normal: the orbit has no noon or midnight",
            })
        }
    }

    /// The point of the osculating orbit at in-plane angle `angle` from orbit
    /// midnight in the direction of motion.
    fn orbit_point(&self, angle: f64) -> [f64; 3] {
        let (sin, cos) = (libm::sin(angle), libm::cos(angle));
        let radius = self.parameter
            / (1.0 + self.eccentricity_midnight * cos + self.eccentricity_quadrature * sin);
        add3(
            scale3(self.midnight, radius * cos),
            scale3(self.quadrature, radius * sin),
        )
    }

    fn detector(
        &self,
        position: [f64; 3],
        earth: EarthShadowModel,
        umbra: bool,
    ) -> Result<f64, SeasonError> {
        switching_function(position, self.sun, earth, umbra, self.t_s)
    }

    /// Least value of the switching function over the osculating orbit.
    fn clearance(&self, earth: EarthShadowModel, umbra: bool) -> Result<f64, SeasonError> {
        let at = |angle: f64| self.detector(self.orbit_point(angle), earth, umbra);
        let step = TAU / ORBIT_SCAN_POINTS as f64;
        let mut least = f64::INFINITY;
        let mut least_angle = 0.0;
        for index in 0..ORBIT_SCAN_POINTS {
            let angle = -PI + step * index as f64;
            let value = at(angle)?;
            if value < least {
                least = value;
                least_angle = angle;
            }
        }
        let (mut low, mut high) = (least_angle - step, least_angle + step);
        let mut left = high - INVERSE_GOLDEN_RATIO * (high - low);
        let mut right = low + INVERSE_GOLDEN_RATIO * (high - low);
        let (mut left_value, mut right_value) = (at(left)?, at(right)?);
        for _ in 0..ORBIT_REFINE_STEPS {
            if left_value < right_value {
                high = right;
                right = left;
                right_value = left_value;
                left = high - INVERSE_GOLDEN_RATIO * (high - low);
                left_value = at(left)?;
            } else {
                low = left;
                left = right;
                left_value = right_value;
                right = low + INVERSE_GOLDEN_RATIO * (high - low);
                right_value = at(right)?;
            }
        }
        // The satellite is a point of its own osculating orbit.
        let own = self.detector(self.position, earth, umbra)?;
        Ok(least.min(left_value).min(right_value).min(own))
    }
}

/// Orekit's `EclipseDetector` switching function for the Earth, in radians,
/// positions in metres.
fn switching_function(
    position: [f64; 3],
    sun: [f64; 3],
    earth: EarthShadowModel,
    umbra: bool,
    t_s: Option<f64>,
) -> Result<f64, SeasonError> {
    let vector = |[x, y, z]: [f64; 3]| Vec3::new(x, y, z);
    let value = eclipse_detector_g(vector(position), vector(sun), None, earth, umbra)
        .map_err(|source| SeasonError::Shadow { t_s, source })?;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(SeasonError::DegenerateGeometry {
            t_s,
            reason: "shadow switching function is not finite",
        })
    }
}

/// The orbit and shadow geometry of one state: beta, the penumbra and umbra
/// switching functions at the satellite, the clearances of the osculating
/// orbit from the penumbra and the umbra, and the osculating orbit's
/// eccentricity, period and orbital rates at orbit noon and midnight. With
/// the Sun along the orbit normal the orbit has no noon or midnight and the
/// two rates are `None`; every other quantity is defined there.
///
/// Beta and the two switching functions at the satellite are those of Orekit
/// 13.1.10 bit for bit (see the module documentation).
///
/// Uses the Earth figure and gravitational parameter of `options`. Another
/// option with a value other than the default is refused, because one state has
/// no window to search.
///
/// Errors: such an option, or a gravitational parameter that is not finite and
/// positive ([`SeasonError::InvalidInput`]); a state that is not finite or has no
/// orbit plane ([`SeasonError::DegenerateGeometry`]); an osculating orbit
/// that is not an ellipse ([`SeasonError::OpenOrbit`]) or passes inside the
/// Earth ([`SeasonError::Shadow`]).
pub fn season_geometry(
    sample: &AttitudeSample,
    options: &SeasonOptions,
) -> Result<SeasonGeometry, SeasonError> {
    let default = SeasonOptions::default();
    let unread = [
        ("limit", options.limit != default.limit),
        ("scan_step_s", options.scan_step_s != default.scan_step_s),
        (
            "time_tolerance_s",
            options.time_tolerance_s != default.time_tolerance_s,
        ),
        (
            "shadow_passes",
            options.shadow_passes != default.shadow_passes,
        ),
    ];
    refuse_unread(&unread, "not read for the geometry of one state")?;
    validate_gm(options.gm_m3_s2)?;
    let geometry = Geometry::from_sample(sample, None, options.gm_m3_s2)?;
    let period_s = geometry.period_s(options.gm_m3_s2);
    let noon_rate_rad_s = geometry.rate_rad_s(true);
    let midnight_rate_rad_s = geometry.rate_rad_s(false);
    if !(period_s.is_finite() && period_s > 0.0)
        || noon_rate_rad_s.is_some_and(|rate| !(rate.is_finite() && rate > 0.0))
        || midnight_rate_rad_s.is_some_and(|rate| !(rate.is_finite() && rate > 0.0))
    {
        return Err(SeasonError::DegenerateGeometry {
            t_s: None,
            reason: "osculating orbit period or orbital rate is not finite and positive",
        });
    }
    Ok(SeasonGeometry {
        beta_rad: geometry.beta,
        penumbra_function_rad: geometry.detector(geometry.position, options.earth, false)?,
        umbra_function_rad: geometry.detector(geometry.position, options.earth, true)?,
        penumbra_clearance_rad: geometry.clearance(options.earth, false)?,
        umbra_clearance_rad: geometry.clearance(options.earth, true)?,
        eccentricity: geometry.eccentricity,
        period_s,
        noon_rate_rad_s,
        midnight_rate_rad_s,
    })
}

/// Refuses the first option stated, by a value other than the default, for a
/// call that does not read it.
fn refuse_unread(
    options: &[(&'static str, bool)],
    reason: &'static str,
) -> Result<(), SeasonError> {
    match options.iter().find(|(_, stated)| *stated) {
        Some((field, _)) => Err(invalid(field, reason)),
        None => Ok(()),
    }
}

fn invalid(field: &'static str, reason: &'static str) -> SeasonError {
    SeasonError::InvalidInput { field, reason }
}

fn validate_gm(gm_m3_s2: f64) -> Result<(), SeasonError> {
    if gm_m3_s2.is_finite() && gm_m3_s2 > 0.0 {
        Ok(())
    } else {
        Err(invalid("gm_m3_s2", "must be finite and positive"))
    }
}

/// A validated search: the window, the scan step and the options.
#[derive(Debug, Clone, Copy)]
struct Search {
    start_s: f64,
    end_s: f64,
    step_s: f64,
    tolerance_s: f64,
    /// Osculating period at the window start.
    period_s: f64,
    /// Osculating eccentricity at the window start.
    eccentricity: f64,
    options: SeasonOptions,
}

impl Search {
    fn new<T: AttitudeTrajectory + ?Sized>(
        trajectory: &T,
        start_s: f64,
        end_s: f64,
        options: &SeasonOptions,
    ) -> Result<Self, SeasonError> {
        if !start_s.is_finite() {
            return Err(invalid("start_s", "not finite"));
        }
        if !end_s.is_finite() {
            return Err(invalid("end_s", "not finite"));
        }
        if end_s < start_s {
            return Err(invalid("end_s", "before start_s"));
        }
        if !(options.time_tolerance_s.is_finite() && options.time_tolerance_s > 0.0) {
            return Err(invalid("time_tolerance_s", "must be finite and positive"));
        }
        if let Some(step) = options.scan_step_s {
            if !(step.is_finite() && step > 0.0) {
                return Err(invalid("scan_step_s", "must be finite and positive"));
            }
        }
        if let EclipseSeasonLimit::Beta { limit_rad } = options.limit {
            if !(limit_rad > 0.0 && limit_rad <= FRAC_PI_2) {
                return Err(invalid("limit_rad", "must be in (0, pi / 2]"));
            }
        }
        validate_gm(options.gm_m3_s2)?;
        let first = Geometry::at(trajectory, start_s, options.gm_m3_s2)?;
        let period_s = first.period_s(options.gm_m3_s2);
        if !(period_s.is_finite() && period_s > 0.0) {
            return Err(SeasonError::DegenerateGeometry {
                t_s: Some(start_s),
                reason: "osculating period is not finite",
            });
        }
        Ok(Self {
            start_s,
            end_s,
            step_s: options
                .scan_step_s
                .unwrap_or(period_s / SEASON_STEPS_PER_PERIOD),
            tolerance_s: options.time_tolerance_s,
            period_s,
            eccentricity: first.eccentricity,
            options: *options,
        })
    }

    fn finder(&self, start_s: f64, end_s: f64, step_s: f64) -> Result<EventFinder, SeasonError> {
        EventFinder::new(start_s, end_s, step_s, self.tolerance_s).map_err(SeasonError::Finder)
    }

    /// Step of the shadow-crossing search: a sixteenth of the period, less on
    /// an eccentric orbit by the ratio of the mean motion to the orbital rate
    /// at perigee.
    fn pass_step_s(&self) -> f64 {
        let e = self.eccentricity;
        let slow = ((1.0 - e) * (1.0 - e) * (1.0 - e) / (1.0 + e)).sqrt();
        (self.period_s / PASS_STEPS_PER_PERIOD * slow).min(self.step_s)
    }
}

/// A span before its beta values are filled in.
#[derive(Debug, Clone, Copy)]
struct RawSpan {
    entry_s: f64,
    exit_s: f64,
    entry_in_window: bool,
    exit_in_window: bool,
}

/// Run a scalar function through the event finder's crossing search, carrying
/// the function's own failure out.
fn crossings<F>(finder: EventFinder, value: F) -> Result<Vec<(f64, CrossingDirection)>, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let failure = RefCell::new(None);
    let found = finder.find_crossings(
        |t_s: f64| match value(t_s) {
            Ok(value) => value,
            Err(error) => {
                failure.borrow_mut().get_or_insert(error);
                f64::NAN
            }
        },
        0.0,
    );
    if let Some(error) = failure.into_inner() {
        return Err(error);
    }
    Ok(found
        .map_err(SeasonError::Finder)?
        .into_iter()
        .map(|event| (event.time_seconds, event.direction))
        .collect())
}

fn bisect<F>(low: f64, high: f64, tolerance_s: f64, value: F) -> Result<f64, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    try_bisect_crossing_until(
        low,
        high,
        value,
        |a, b| (a + b) * 0.5,
        |a, b| (b - a).abs() <= tolerance_s,
    )
    .map_err(|error| match error {
        RootError::InvalidInput { field, reason } => {
            SeasonError::Finder(EventFinderError::InvalidInput { field, reason })
        }
        RootError::Predicate(error) => error,
    })
}

/// The least value of a function with one minimum in `[low, high]` and its
/// instant, by golden-section search to the time tolerance.
fn least_value<F>(
    mut low: f64,
    mut high: f64,
    tolerance_s: f64,
    value: F,
) -> Result<(f64, f64), SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let mut left = high - INVERSE_GOLDEN_RATIO * (high - low);
    let mut right = low + INVERSE_GOLDEN_RATIO * (high - low);
    let (mut left_value, mut right_value) = (value(left)?, value(right)?);
    for _ in 0..REFINE_STEPS {
        if high - low <= tolerance_s || !(low < left && left < right && right < high) {
            break;
        }
        if left_value < right_value {
            high = right;
            right = left;
            right_value = left_value;
            left = high - INVERSE_GOLDEN_RATIO * (high - low);
            left_value = value(left)?;
        } else {
            low = left;
            left = right;
            left_value = right_value;
            right = low + INVERSE_GOLDEN_RATIO * (high - low);
            right_value = value(right)?;
        }
    }
    Ok(if left_value < right_value {
        (left, left_value)
    } else {
        (right, right_value)
    })
}

/// The spans in which a margin is negative.
fn spans<F>(search: &Search, margin: F) -> Result<Vec<RawSpan>, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let finder = search.finder(search.start_s, search.end_s, search.step_s)?;
    let inside = margin(search.start_s)? < 0.0;
    let events = crossings(finder, &margin)?
        .into_iter()
        .map(|(t_s, direction)| (t_s, direction == CrossingDirection::Falling))
        .collect();
    Ok(spans_between(search, inside, events))
}

/// The spans between events in time order, of which `true` starts a span and
/// `false` ends one; `inside` says whether a span is under way at the window
/// start.
fn spans_between(search: &Search, inside: bool, events: Vec<(f64, bool)>) -> Vec<RawSpan> {
    let mut found: Vec<RawSpan> = Vec::new();
    let mut open = inside.then_some((search.start_s, false));
    for (t_s, starts) in events {
        match (starts, open) {
            (true, None) => open = Some((t_s, true)),
            (false, Some((entry_s, entry_in_window))) => {
                found.push(RawSpan {
                    entry_s,
                    exit_s: t_s,
                    entry_in_window,
                    exit_in_window: true,
                });
                open = None;
            }
            _ => {}
        }
    }
    if let Some((entry_s, entry_in_window)) = open {
        found.push(RawSpan {
            entry_s,
            exit_s: search.end_s,
            entry_in_window,
            exit_in_window: false,
        });
    }
    join_close(found, search.period_s)
}

/// Which turning points of a sampled function are refined between its
/// samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Turning {
    /// Its minima.
    Minima,
    /// Its minima and its maxima.
    Both,
}

/// `value` on a uniform grid over the window, of `step_s` or less, together
/// with its turning points between the samples, refined to the time
/// tolerance: pairs of instant and value in time order.
///
/// A turning point is looked for around each sample that is no further from
/// it than both neighbours, and in the first and the last step, where a
/// turning point has a sample on one side only. With no more than one turning
/// point in two steps the function is monotone between neighbouring knots, so
/// each crossing of a level lies between two knots that straddle it, however
/// short the stretch beyond the level.
fn check_knot_steps(search: &Search, step_s: f64) -> Result<usize, SeasonError> {
    let length = search.end_s - search.start_s;
    let intervals = (length / step_s).ceil();
    if !intervals.is_finite() || intervals > MAX_KNOT_STEPS {
        return Err(SeasonError::Finder(EventFinderError::InvalidInput {
            field: "step_seconds",
            reason: "too many samples",
        }));
    }
    Ok((intervals as usize).max(1))
}

fn knots<F>(
    search: &Search,
    step_s: f64,
    turning: Turning,
    value: F,
) -> Result<Vec<(f64, f64)>, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let length = search.end_s - search.start_s;
    let intervals = check_knot_steps(search, step_s)?;
    let time = |index: usize| {
        if index == intervals {
            search.end_s
        } else {
            search.start_s + length * (index as f64 / intervals as f64)
        }
    };
    let mut samples = Vec::with_capacity(intervals + intervals / 4 + 3);
    for index in 0..=intervals {
        let t_s = time(index);
        samples.push((t_s, value(t_s)?));
    }

    // The turning point of `value` inside `(low_s, high_s)`, where it lies
    // beyond `bound`.
    let turn = |low_s: f64,
                high_s: f64,
                bound: f64,
                minimum: bool|
     -> Result<Option<(f64, f64)>, SeasonError> {
        let sign = if minimum { 1.0 } else { -1.0 };
        let (t_s, least) = least_value(low_s, high_s, search.tolerance_s, |t_s| {
            Ok(sign * value(t_s)?)
        })?;
        Ok((least < sign * bound && t_s > low_s && t_s < high_s).then_some((t_s, sign * least)))
    };
    let kinds: &[bool] = match turning {
        Turning::Minima => &[true],
        Turning::Both => &[true, false],
    };
    let last = intervals;
    let mut turns = Vec::new();
    for &minimum in kinds {
        // Whether `a` lies beyond `b` toward the turning point.
        let beyond = |a: f64, b: f64| if minimum { a < b } else { a > b };
        let (first, second) = (samples[0], samples[1]);
        if last == 1 || beyond(first.1, second.1) {
            let bound = if beyond(second.1, first.1) {
                second.1
            } else {
                first.1
            };
            turns.extend(turn(first.0, second.0, bound, minimum)?);
        }
        let (before, at) = (samples[last - 1], samples[last]);
        if last > 1 && beyond(at.1, before.1) {
            turns.extend(turn(before.0, at.0, at.1, minimum)?);
        }
        for index in 1..last {
            let (before, at, after) = (samples[index - 1], samples[index], samples[index + 1]);
            let turns_here = !beyond(before.1, at.1)
                && !beyond(after.1, at.1)
                && (beyond(at.1, before.1) || beyond(at.1, after.1));
            if turns_here {
                let found = turn(before.0, after.0, at.1, minimum)?;
                turns.extend(found.filter(|found| found.0 != at.0));
            }
        }
    }
    samples.extend(turns);
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    samples.dedup_by(|later, earlier| later.0 == earlier.0);
    Ok(samples)
}

/// The spans of a limit that depends on the direction of `|beta|`
/// ([`BetaLimit::Hysteresis`]): below `enter_rad` while `|beta|` falls and at
/// or below `exit_rad` while it rises. A level `|beta|` counts as falling, as
/// the attitude law counts it.
///
/// `|beta|` is monotone between its knots, so the limit of each stretch is
/// one angle: a span starts or ends where `|beta|` passes that angle inside a
/// stretch, and at a knot where `|beta|` turns and the other angle decides
/// otherwise.
fn hysteresis_spans<F>(
    search: &Search,
    abs_beta: F,
    enter_rad: f64,
    exit_rad: f64,
) -> Result<Vec<RawSpan>, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let knots = knots(search, search.step_s, Turning::Both, &abs_beta)?;
    let holds = |falling: bool, value: f64| {
        if falling {
            value < enter_rad
        } else {
            value <= exit_rad
        }
    };
    let mut events: Vec<(f64, bool)> = Vec::new();
    let mut state = None;
    let mut inside = false;
    for pair in knots.windows(2) {
        let ((t_a, value_a), (t_b, value_b)) = (pair[0], pair[1]);
        let falling = value_b <= value_a;
        let at_a = holds(falling, value_a);
        match state {
            None => inside = at_a,
            Some(before) if before != at_a => events.push((t_a, at_a)),
            Some(_) => {}
        }
        let at_b = holds(falling, value_b);
        if at_b != at_a {
            // Zero is on the side of the knot at `t_a` in both directions.
            let t_s = if falling {
                bisect(t_a, t_b, search.tolerance_s, |t_s| {
                    Ok(abs_beta(t_s)? - enter_rad)
                })?
            } else {
                bisect(t_a, t_b, search.tolerance_s, |t_s| {
                    Ok(exit_rad - abs_beta(t_s)?)
                })?
            };
            events.push((t_s, at_b));
        }
        state = Some(at_b);
    }
    Ok(spans_between(search, inside, events))
}

/// Join spans less than an orbital period apart: they are one season.
fn join_close(mut found: Vec<RawSpan>, period_s: f64) -> Vec<RawSpan> {
    found.sort_by(|a, b| a.entry_s.total_cmp(&b.entry_s));
    let mut joined: Vec<RawSpan> = Vec::with_capacity(found.len());
    for span in found {
        match joined.last_mut() {
            Some(last) if span.entry_s - last.exit_s < period_s => {
                if span.exit_s > last.exit_s {
                    last.exit_s = span.exit_s;
                    last.exit_in_window = span.exit_in_window;
                }
            }
            _ => joined.push(span),
        }
    }
    joined
}

/// The span around `inside_s`, an instant at which `margin` is negative,
/// found by stepping away from it to the nearest scan step at which the
/// margin is not negative, or to the window's end.
fn span_around<F>(search: &Search, inside_s: f64, margin: F) -> Result<RawSpan, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let edge = |direction: f64, limit_s: f64| -> Result<(f64, bool), SeasonError> {
        let mut near = inside_s;
        loop {
            let far = if direction < 0.0 {
                (near - search.step_s).max(limit_s)
            } else {
                (near + search.step_s).min(limit_s)
            };
            if margin(far)? >= 0.0 {
                let (low, high) = if direction < 0.0 {
                    (far, near)
                } else {
                    (near, far)
                };
                return Ok((bisect(low, high, search.tolerance_s, &margin)?, true));
            }
            if far == limit_s || far == near {
                return Ok((limit_s, false));
            }
            near = far;
        }
    };
    let (entry_s, entry_in_window) = edge(-1.0, search.start_s)?;
    let (exit_s, exit_in_window) = edge(1.0, search.end_s)?;
    Ok(RawSpan {
        entry_s,
        exit_s,
        entry_in_window,
        exit_in_window,
    })
}

/// The least `|beta|` over `[start_s, end_s]` and its instant.
fn least_abs_beta<F>(
    search: &Search,
    start_s: f64,
    end_s: f64,
    beta: F,
) -> Result<(f64, f64), SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let length = end_s - start_s;
    let intervals = ((length / search.step_s).ceil()).clamp(1.0, 1.0e6) as usize;
    let time = |index: usize| {
        if index == intervals {
            end_s
        } else {
            start_s + length * (index as f64 / intervals as f64)
        }
    };
    let mut values = Vec::with_capacity(intervals + 1);
    for index in 0..=intervals {
        values.push(beta(time(index))?);
    }
    // Where beta changes sign its zero is the least `|beta|`.
    for index in 0..intervals {
        let (a, b) = (values[index], values[index + 1]);
        if a == 0.0 {
            return Ok((0.0, time(index)));
        }
        if (a < 0.0) != (b < 0.0) && b != 0.0 {
            let zero = bisect(time(index), time(index + 1), search.tolerance_s, &beta)?;
            return Ok((beta(zero)?.abs(), zero));
        }
    }
    if values[intervals] == 0.0 {
        return Ok((0.0, end_s));
    }
    let mut least = 0;
    for index in 1..=intervals {
        if values[index].abs() < values[least].abs() {
            least = index;
        }
    }
    let abs_beta = |t_s: f64| beta(t_s).map(f64::abs);
    let (refined, refined_value) = least_value(
        time(least.saturating_sub(1)),
        time((least + 1).min(intervals)),
        search.tolerance_s,
        abs_beta,
    )?;
    if refined_value < values[least].abs() {
        Ok((refined_value, refined))
    } else {
        Ok((values[least].abs(), time(least)))
    }
}

fn finish_span<F>(search: &Search, raw: RawSpan, beta: F) -> Result<SeasonSpan, SeasonError>
where
    F: Fn(f64) -> Result<f64, SeasonError>,
{
    let (min_abs_beta_rad, min_abs_beta_epoch_s) =
        least_abs_beta(search, raw.entry_s, raw.exit_s, &beta)?;
    Ok(SeasonSpan {
        entry_s: raw.entry_s,
        exit_s: raw.exit_s,
        entry_in_window: raw.entry_in_window,
        exit_in_window: raw.exit_in_window,
        entry_beta_rad: beta(raw.entry_s)?,
        exit_beta_rad: beta(raw.exit_s)?,
        min_abs_beta_rad,
        min_abs_beta_epoch_s,
    })
}

/// The shadow crossings of the trajectory that start and end in the window. A
/// crossing under way at either end of the window is left out.
fn shadow_passes<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    search: &Search,
) -> Result<Vec<ShadowPass>, SeasonError> {
    let gm = search.options.gm_m3_s2;
    let earth = search.options.earth;
    let detector = |t_s: f64, umbra: bool| -> Result<f64, SeasonError> {
        let geometry = Geometry::at(trajectory, t_s, gm)?;
        geometry.detector(geometry.position, earth, umbra)
    };
    let penumbra = |t_s: f64| detector(t_s, false);
    let umbra = |t_s: f64| detector(t_s, true);

    // The penumbra function is sampled on a uniform grid and its minimum in
    // each revolution, near orbit midnight, is refined, in the first and the
    // last step of the window as well. Between neighbouring knots (samples
    // and minima) it is monotone, with at most one change of sign, so a
    // crossing shorter than the grid step is found from its minimum.
    let knots = knots(search, search.pass_step_s(), Turning::Minima, penumbra)?;

    let mut passes = Vec::new();
    // The entry of the crossing under way, the outer non-negative knot before
    // it, and its deepest knot so far.
    let mut open: Option<(f64, f64, (f64, f64))> = None;
    for pair in knots.windows(2) {
        let ((t_a, g_a), (t_b, g_b)) = (pair[0], pair[1]);
        if let Some((_, _, deepest)) = open.as_mut() {
            if g_a < deepest.1 {
                *deepest = (t_a, g_a);
            }
        }
        if g_a >= 0.0 && g_b < 0.0 {
            let entry = bisect(t_a, t_b, search.tolerance_s, penumbra)?;
            open = Some((entry, t_a, (t_b, g_b)));
        } else if g_a < 0.0 && g_b >= 0.0 {
            let Some((penumbra_entry_s, entry_outer_s, (deepest_s, _))) = open.take() else {
                continue;
            };
            let penumbra_exit_s = bisect(t_a, t_b, search.tolerance_s, penumbra)?;
            let (umbra_entry_s, umbra_exit_s) = if umbra(deepest_s)? < 0.0 {
                // Under a coarse time tolerance, the bisected penumbra crossing
                // can stop inside the umbra; fall back to the outer penumbra
                // bracket knot (where penumbra >= 0 implies umbra > 0) so umbra
                // bisection still sees opposite signs.
                let entry_s = if umbra(penumbra_entry_s)? < 0.0 {
                    bisect(entry_outer_s, deepest_s, search.tolerance_s, umbra)?
                        .clamp(penumbra_entry_s, deepest_s)
                } else {
                    bisect(penumbra_entry_s, deepest_s, search.tolerance_s, umbra)?
                };
                let exit_s = if umbra(penumbra_exit_s)? < 0.0 {
                    bisect(deepest_s, t_b, search.tolerance_s, umbra)?
                        .clamp(deepest_s, penumbra_exit_s)
                } else {
                    bisect(deepest_s, penumbra_exit_s, search.tolerance_s, umbra)?
                };
                (Some(entry_s), Some(exit_s))
            } else {
                (None, None)
            };
            passes.push(ShadowPass {
                penumbra_entry_s,
                penumbra_exit_s,
                umbra_entry_s,
                umbra_exit_s,
                deepest_s,
                beta_rad: Geometry::at(trajectory, deepest_s, gm)?.beta,
                duration_s: penumbra_exit_s - penumbra_entry_s,
                umbra_duration_s: match (umbra_entry_s, umbra_exit_s) {
                    (Some(entry), Some(exit)) => exit - entry,
                    _ => 0.0,
                },
            });
        }
    }
    Ok(passes)
}

/// The eclipse seasons of `trajectory` in `[start_s, end_s]`, in time order.
///
/// A season is a span in which the osculating orbit reaches the Earth's
/// shadow (see the module documentation), or in which `|beta|` is below a
/// fixed limit under [`EclipseSeasonLimit::Beta`]. Each season carries its
/// entry and exit instants, beta there, the least `|beta|`, and, unless
/// [`SeasonOptions::shadow_passes`] is `false`, the shadow crossing of each
/// revolution with its time in the penumbra and in the umbra.
///
/// `start_s` and `end_s` are instants on the trajectory's time axis, TDB
/// seconds past J2000 for an
/// [`OrbitAttitudeTrajectory`](crate::astro::attitude::gnss::OrbitAttitudeTrajectory).
/// A season under way at either end of the window is cut there and marked by
/// [`SeasonSpan::entry_in_window`] or [`SeasonSpan::exit_in_window`].
///
/// Errors: a window, step, tolerance, limit or gravitational parameter
/// outside its domain ([`SeasonError::InvalidInput`]); an instant in the
/// window the trajectory cannot supply
/// ([`SeasonError::TrajectoryUnavailable`]); a state with no orbit plane, an
/// osculating orbit that is not an ellipse or one that passes inside the
/// Earth; and a window of more than a million scan steps
/// ([`SeasonError::Finder`]).
///
/// # Example
///
/// ```
/// use sidereon_core::astro::attitude::gnss::OrbitAttitudeTrajectory;
/// use sidereon_core::astro::events::season::{eclipse_seasons, SeasonOptions};
/// use sidereon_core::astro::propagator::analytic::{
///     CircularElements, EcksteinHechlerPropagator, ZonalHarmonics,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // A GPS-like orbit from 2025-01-01 12:00 TDB over 200 days.
/// let start = 25.0 * 365.25 * 86_400.0;
/// let orbit = EcksteinHechlerPropagator::from_mean_elements(
///     start,
///     CircularElements {
///         a_km: 26_560.0,
///         ex: 0.0,
///         ey: 0.0,
///         i_rad: 55.0_f64.to_radians(),
///         raan_rad: 0.0,
///         mean_latitude_argument_rad: 0.0,
///     },
///     &ZonalHarmonics::earth(),
/// )?;
/// let trajectory = OrbitAttitudeTrajectory::from_eckstein_hechler(&orbit);
/// let seasons = eclipse_seasons(
///     &trajectory,
///     start,
///     start + 200.0 * 86_400.0,
///     &SeasonOptions::default(),
/// )?;
/// let season = &seasons[0];
/// assert!(season.span.min_abs_beta_rad < 14.0_f64.to_radians());
/// let longest = season.longest_pass().expect("the season has shadow crossings");
/// assert!(longest.duration_s < 3600.0);
/// # Ok(())
/// # }
/// ```
pub fn eclipse_seasons<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Result<Vec<EclipseSeason>, SeasonError> {
    let search = Search::new(trajectory, start_s, end_s, options)?;
    if options.shadow_passes {
        check_knot_steps(&search, search.pass_step_s())?;
    }
    let gm = options.gm_m3_s2;
    let beta = |t_s: f64| Geometry::at(trajectory, t_s, gm).map(|geometry| geometry.beta);
    let margin = |t_s: f64| -> Result<f64, SeasonError> {
        let geometry = Geometry::at(trajectory, t_s, gm)?;
        match options.limit {
            EclipseSeasonLimit::Penumbra => geometry.clearance(options.earth, false),
            EclipseSeasonLimit::Umbra => geometry.clearance(options.earth, true),
            EclipseSeasonLimit::Beta { limit_rad } => Ok(geometry.beta.abs() - limit_rad),
        }
    };
    let mut raw = spans(&search, margin)?;
    let passes = if options.shadow_passes {
        shadow_passes(trajectory, &search)?
    } else {
        Vec::new()
    };
    // The clearance is negative wherever the satellite is in the shadow. A
    // crossing in a dip of the clearance shorter than the scan step has its
    // span found from the crossing.
    let reaches_limit = |pass: &ShadowPass| match options.limit {
        EclipseSeasonLimit::Penumbra => true,
        EclipseSeasonLimit::Umbra => pass.umbra_entry_s.is_some(),
        EclipseSeasonLimit::Beta { .. } => false,
    };
    let mut recovered = false;
    for pass in passes.iter().filter(|pass| reaches_limit(pass)) {
        let t_s = pass.deepest_s;
        if !raw
            .iter()
            .any(|span| span.entry_s <= t_s && t_s <= span.exit_s)
        {
            raw.push(span_around(&search, t_s, margin)?);
            recovered = true;
        }
    }
    if recovered {
        raw = join_close(raw, search.period_s);
    }
    let mut passes = passes.into_iter().peekable();
    let mut seasons = Vec::with_capacity(raw.len());
    for raw in raw {
        let mut inside = Vec::new();
        while let Some(pass) = passes.next_if(|pass| pass.deepest_s <= raw.exit_s) {
            if pass.deepest_s >= raw.entry_s {
                inside.push(pass);
            }
        }
        seasons.push(EclipseSeason {
            span: finish_span(&search, raw, beta)?,
            passes: inside,
        });
    }
    Ok(seasons)
}

fn turn_spans<T: AttitudeTrajectory + ?Sized>(
    trajectory: &T,
    search: &Search,
    turn: TurnLimit,
    noon: bool,
) -> Result<Vec<YawTurnSeason>, SeasonError> {
    let gm = search.options.gm_m3_s2;
    let beta = |t_s: f64| Geometry::at(trajectory, t_s, gm).map(|geometry| geometry.beta);
    let abs_beta = |t_s: f64| beta(t_s).map(f64::abs);
    let raw = match turn.limit {
        BetaLimit::Fixed { limit_rad } => spans(search, |t_s| Ok(abs_beta(t_s)? - limit_rad))?,
        BetaLimit::YawRate { yaw_rate_rad_s } => spans(search, |t_s| {
            Geometry::at(trajectory, t_s, gm)?.yaw_rate_margin(yaw_rate_rad_s, noon)
        })?,
        BetaLimit::Hysteresis {
            enter_rad,
            exit_rad,
        } => hysteresis_spans(search, abs_beta, enter_rad, exit_rad)?,
    };
    raw.into_iter()
        .map(|raw| {
            Ok(YawTurnSeason {
                mode: turn.mode,
                limit: turn.limit,
                span: finish_span(search, raw, beta)?,
            })
        })
        .collect()
}

/// The yaw-turn seasons of a GNSS satellite under `law` in
/// `[start_s, end_s]`: the spans in which `|beta|` is below the limits of
/// [`gnss_turn_limits`], so that the law leaves nominal yaw steering around
/// orbit noon, around orbit midnight, or over the whole orbit, on each
/// revolution.
///
/// The limit of a rate-limited turn is `atan(orbital rate / yaw rate)` with
/// the orbital rate of the osculating orbit at orbit noon or midnight, so it
/// follows the orbit's eccentricity. Each span is found like an eclipse
/// season under [`EclipseSeasonLimit::Beta`], with the scan step and time
/// tolerance of `options`; spans less than an orbital period apart are one
/// season. [`SeasonOptions::limit`], [`SeasonOptions::earth`] and
/// [`SeasonOptions::shadow_passes`] belong to eclipse seasons: a value other
/// than the default is refused with [`SeasonError::InvalidInput`]. The
/// functions for a constellation take one set of options for both kinds of
/// season and accept them.
///
/// The spans of a law with two switch limits ([`BetaLimit::Hysteresis`])
/// follow the direction of `|beta|`, whose turning points are refined
/// between the scan steps: a span ends or starts where `|beta|` turns between
/// the two limits, as the law leaves or takes up its mode there.
///
/// Errors are those of [`eclipse_seasons`]; [`SeasonError::Law`] for attitude
/// law parameters outside their domain; and
/// [`SeasonError::DegenerateGeometry`] where the Sun lies along the normal of
/// an eccentric orbit and the limits of a rate-limited turn at perigee and
/// at apogee fall on opposite sides of `|beta|`.
pub fn gnss_turn_seasons<T: AttitudeTrajectory + ?Sized>(
    law: &GnssAttitudeLaw,
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Result<GnssTurnSeasons, SeasonError> {
    let default = SeasonOptions::default();
    let unread = [
        ("limit", options.limit != default.limit),
        ("earth", options.earth != default.earth),
        (
            "shadow_passes",
            options.shadow_passes != default.shadow_passes,
        ),
    ];
    refuse_unread(&unread, "not read for yaw-turn seasons")?;
    turn_seasons(law, trajectory, start_s, end_s, options)
}

/// [`gnss_turn_seasons`] with options that also serve [`eclipse_seasons`].
fn turn_seasons<T: AttitudeTrajectory + ?Sized>(
    law: &GnssAttitudeLaw,
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Result<GnssTurnSeasons, SeasonError> {
    let limits = gnss_turn_limits(law)?;
    let search = Search::new(trajectory, start_s, end_s, options)?;
    let find = |turn: Option<TurnLimit>, noon: bool| match turn {
        Some(turn) => turn_spans(trajectory, &search, turn, noon),
        None => Ok(Vec::new()),
    };
    Ok(GnssTurnSeasons {
        noon: find(limits.noon, true)?,
        midnight: find(limits.midnight, false)?,
        low_beta: find(limits.low_beta, false)?,
    })
}

fn satellite_seasons<T: AttitudeTrajectory + ?Sized>(
    law: Option<&GnssAttitudeLaw>,
    trajectory: &T,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Result<SatelliteSeasons, SeasonError> {
    Ok(SatelliteSeasons {
        eclipse: eclipse_seasons(trajectory, start_s, end_s, options)?,
        turns: match law {
            Some(law) => turn_seasons(law, trajectory, start_s, end_s, options)?,
            None => GnssTurnSeasons::default(),
        },
    })
}

/// The eclipse seasons and yaw-turn seasons of every satellite of a
/// constellation in `[start_s, end_s]`, serially.
///
/// `laws[i]` is the attitude law of satellite `i`, or `None` for a satellite
/// with no attitude law, whose turn seasons are then empty; `trajectory(i)`
/// builds its trajectory. Result element `i` belongs to satellite `i` and
/// holds what [`eclipse_seasons`] and [`gnss_turn_seasons`] return for it. A
/// failure of one satellite does not stop the others.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::attitude::gnss::{
///     GnssAttitudeLaw, GnssBlock, OrbitAttitudeTrajectory,
/// };
/// use sidereon_core::astro::events::season::{constellation_seasons_serial, SeasonOptions};
/// use sidereon_core::astro::propagator::analytic::{
///     CircularElements, EcksteinHechlerPropagator, ZonalHarmonics,
/// };
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// // Two GPS-like planes 60 deg apart, from 2025-01-01 12:00 TDB.
/// let start = 25.0 * 365.25 * 86_400.0;
/// let mut orbits = Vec::new();
/// for raan_deg in [0.0_f64, 60.0] {
///     orbits.push(EcksteinHechlerPropagator::from_mean_elements(
///         start,
///         CircularElements {
///             a_km: 26_560.0,
///             ex: 0.0,
///             ey: 0.0,
///             i_rad: 55.0_f64.to_radians(),
///             raan_rad: raan_deg.to_radians(),
///             mean_latitude_argument_rad: 0.0,
///         },
///         &ZonalHarmonics::earth(),
///     )?);
/// }
/// let laws = [
///     Some(GnssAttitudeLaw::for_block(GnssBlock::GpsIIF, None)?),
///     Some(GnssAttitudeLaw::for_block(GnssBlock::GpsIII, None)?),
/// ];
/// let options = SeasonOptions::default().with_shadow_passes(false);
/// let seasons = constellation_seasons_serial(
///     &laws,
///     |satellite| OrbitAttitudeTrajectory::from_eckstein_hechler(&orbits[satellite]),
///     start,
///     start + 200.0 * 86_400.0,
///     &options,
/// );
/// for satellite in &seasons {
///     let satellite = satellite.as_ref().map_err(Clone::clone)?;
///     // The noon-turn season lies inside the eclipse season.
///     let (eclipse, noon) = (satellite.eclipse[0].span, satellite.turns.noon[0].span);
///     assert!(eclipse.entry_s <= noon.entry_s && noon.exit_s <= eclipse.exit_s);
/// }
/// # Ok(())
/// # }
/// ```
pub fn constellation_seasons_serial<F, T>(
    laws: &[Option<GnssAttitudeLaw>],
    trajectory: F,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Vec<Result<SatelliteSeasons, SeasonError>>
where
    F: Fn(usize) -> T,
    T: AttitudeTrajectory,
{
    laws.iter()
        .enumerate()
        .map(|(satellite, law)| {
            satellite_seasons(
                law.as_ref(),
                &trajectory(satellite),
                start_s,
                end_s,
                options,
            )
        })
        .collect()
}

/// The eclipse seasons and yaw-turn seasons of every satellite of a
/// constellation in `[start_s, end_s]`, in parallel.
///
/// Each result is the one [`constellation_seasons_serial`] returns, and
/// result element `i` belongs to satellite `i`. Each satellite's trajectory
/// is built by `trajectory(i)` on the thread that searches it, so the
/// trajectory itself need not be `Sync`: an
/// [`OrbitAttitudeTrajectory`](crate::astro::attitude::gnss::OrbitAttitudeTrajectory)
/// can borrow one shared SP3 product or one propagator per satellite.
/// Without the `parallel` feature this is [`constellation_seasons_serial`].
pub fn constellation_seasons_parallel<F, T>(
    laws: &[Option<GnssAttitudeLaw>],
    trajectory: F,
    start_s: f64,
    end_s: f64,
    options: &SeasonOptions,
) -> Vec<Result<SatelliteSeasons, SeasonError>>
where
    F: Fn(usize) -> T + Sync,
    T: AttitudeTrajectory,
{
    #[cfg(feature = "parallel")]
    let laws = laws.par_iter();
    #[cfg(not(feature = "parallel"))]
    let laws = laws.iter();
    laws.enumerate()
        .map(|(satellite, law)| {
            satellite_seasons(
                law.as_ref(),
                &trajectory(satellite),
                start_s,
                end_s,
                options,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests;
