//! GNSS geometry primitives.

use crate::sagnac as range;

use crate::astro::frames::transforms::itrs_to_geodetic_compute;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;
use std::sync::{Mutex, PoisonError};

use crate::astro::angles::normalize_geodetic_lon_rad;

use crate::constants::{C_M_S, F_L1_HZ, KM_TO_M, OMEGA_E_DOT_RAD_S};
pub use crate::dop::{
    dop, dop_rtklib, dop_with_convention, error_ellipse_2x2, error_ellipse_2x2_unit,
    error_ellipse_from_geometry, geometry_cofactor, geometry_cofactor_with_convention,
    horizontal_error_ellipse, line_of_sight_from_az_el_deg, position_covariance_from_geometry_m2,
    rotate_covariance_ecef_to_enu_m2, try_dop_rtklib, Dop, DopError, EnuConvention, ErrorEllipse2,
    GeometryCofactor, HorizontalErrorEllipse, LineOfSight, PositionCovariance,
};
pub use crate::frame::{ItrfPositionM, ItrfVelocityMS, Wgs84Geodetic};
pub use crate::geofence::{
    containment, containment_probability, containment_probability_with_options, crossing,
    crossing_probability, crossing_probability_with_options, distance_to_boundary, CrossingEvent,
    CrossingKind, Fence, GeofenceError, GeofencePositionEstimate, PositionUncertainty,
    ProbabilityHysteresis, ProbabilityMethod, ProbabilityOptions, GEOFENCE_BOUNDARY_TOLERANCE_M,
    PLANAR_FAST_PATH_MAX_RADIUS_M,
};
use crate::observables::{predict, PredictOptions};
pub use crate::observables::{
    transmit_time_satellite_state, ObservableEphemerisSource, ObservableState, ObservablesError,
    TransmitTimeOptions, TransmitTimeSatelliteState,
};
use crate::sample_grid::{
    regular_times, reserved, try_push, GridError, RepeatedTime, DEFAULT_LIST_BYTES,
};
use crate::validate;
use crate::{GnssSatelliteId, GnssSystem};

/// Error type returned by DOP calculations.
pub type Error = DopError;

/// Most samples [`dop_series`], [`visibility_series`] and [`passes`] take,
/// 2^32: thirteen centuries at one step in ten seconds.
///
/// The list of the sampled times alone took 64 GiB of memory at this length in
/// the releases without a limit. On targets with 32-bit addresses the number is
/// 2^26, which took 1 GiB. The `_with_limit` form of each function takes another
/// number.
pub const DEFAULT_MAX_SERIES_SAMPLES: u64 =
    DEFAULT_LIST_BYTES / core::mem::size_of::<(u64, f64)>() as u64;

const DEFAULT_ELEVATION_MASK_DEG: f64 = 5.0;
const DEG_TO_RAD: f64 = PI / 180.0;
const RAD_TO_DEG: f64 = 180.0 / PI;

/// RTKLIB topocentric azimuth and elevation, in radians.
///
/// Both positions are ECEF metres. Undefined angles are returned as NaNs,
/// including every angle from a receiver RTKLIB places at the geocentre.
/// Use [`try_azimuth_elevation_rtklib`] to report an input error.
pub fn azimuth_elevation_rtklib(receiver: [f64; 3], satellite: [f64; 3]) -> [f64; 2] {
    try_azimuth_elevation_rtklib(receiver, satellite).unwrap_or([f64::NAN; 2])
}

/// RTKLIB topocentric azimuth and elevation, in radians, from ECEF metres.
///
/// Returns an error for coincident positions, non-finite coordinates or
/// undefined angles. The local frame is undefined at a receiver whose RTKLIB
/// geodetic height is at or below `-RE_WGS84`, which only receivers within
/// half a unit in the last place of `RE_WGS84` of the geocentre reach.
/// RTKLIB's `satazel` puts every satellite at the zenith there.
pub fn try_azimuth_elevation_rtklib(
    receiver: [f64; 3],
    satellite: [f64; 3],
) -> Result<[f64; 2], DopError> {
    use crate::estimation::substrate::frames::{
        rtklib_ecef2pos, rtklib_local_frame_defined, rtklib_range_and_los, rtklib_satazel,
    };
    validate::finite_vec3(receiver, "receiver").map_err(map_geometry_input)?;
    validate::finite_vec3(satellite, "satellite").map_err(map_geometry_input)?;
    if receiver == satellite {
        return Err(DopError::InvalidInput {
            field: "satellite",
            reason: "coincident with receiver",
        });
    }
    let geodetic = rtklib_ecef2pos(receiver);
    if !rtklib_local_frame_defined(geodetic) {
        return Err(undefined_local_frame("receiver"));
    }
    let result = rtklib_satazel(geodetic, rtklib_range_and_los(receiver, satellite).1);
    validate::finite_slice(&result, "azimuth_elevation").map_err(map_geometry_input)?;
    Ok(result)
}

/// Returns whether an elevation is at or above an elevation mask.
pub fn visible_at_elevation_mask(elevation_deg: f64, mask_deg: f64) -> bool {
    visible_at_elevation_mask_rad(elevation_deg * DEG_TO_RAD, mask_deg * DEG_TO_RAD)
}

/// Returns whether a radian elevation is at or above a radian mask.
///
/// This is the direct comparison used by RTKLIB after both quantities have
/// been formed in radians. No equality envelope is applied.
pub(crate) fn visible_at_elevation_mask_rad(elevation_rad: f64, mask_rad: f64) -> bool {
    elevation_rad >= mask_rad
}

/// Closed-form Sagnac/Earth-rotation transport of a transmit-time ECEF satellite
/// position into the receive-time ECEF frame.
///
/// Uses the canonical WGS84 Earth sidereal rate [`OMEGA_E_DOT_RAD_S`] and the
/// same `+omega*tau` Z rotation used by SPP and observable prediction.
pub fn sagnac_rotate_ecef_m(position_ecef_m: [f64; 3], signal_flight_time_s: f64) -> [f64; 3] {
    sagnac_rotate_ecef_m_with_rate(position_ecef_m, signal_flight_time_s, OMEGA_E_DOT_RAD_S)
}

/// Closed-form Sagnac/Earth-rotation transport with an explicit Earth rotation
/// rate in radians per second.
pub fn sagnac_rotate_ecef_m_with_rate(
    position_ecef_m: [f64; 3],
    signal_flight_time_s: f64,
    omega_rad_s: f64,
) -> [f64; 3] {
    range::sagnac_rotate_exact(position_ecef_m, signal_flight_time_s, omega_rad_s)
}

/// First-order RTKLIB-style scalar Sagnac range correction.
///
/// Returns the Euclidean satellite-receiver range plus
/// `omega * (sat_x * recv_y - sat_y * recv_x) / c`, using
/// [`OMEGA_E_DOT_RAD_S`] and [`C_M_S`].
pub fn sagnac_range_first_order_m(satellite_ecef_m: [f64; 3], receiver_ecef_m: [f64; 3]) -> f64 {
    sagnac_range_first_order_m_with_rate(
        satellite_ecef_m,
        receiver_ecef_m,
        OMEGA_E_DOT_RAD_S,
        C_M_S,
    )
}

/// First-order RTKLIB-style scalar Sagnac range correction with explicit
/// rotation rate and light speed.
pub fn sagnac_range_first_order_m_with_rate(
    satellite_ecef_m: [f64; 3],
    receiver_ecef_m: [f64; 3],
    omega_rad_s: f64,
    c_m_s: f64,
) -> f64 {
    range::sagnac_range_first_order(satellite_ecef_m, receiver_ecef_m, omega_rad_s, c_m_s)
}

/// Visibility planning options for SP3-derived GNSS geometry.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct VisibilityOptions {
    /// Minimum topocentric elevation, degrees.
    pub elevation_mask_deg: f64,
    /// Optional constellation filter. `None` keeps all systems.
    pub systems: Option<BTreeSet<GnssSystem>>,
}

impl Default for VisibilityOptions {
    fn default() -> Self {
        Self {
            elevation_mask_deg: DEFAULT_ELEVATION_MASK_DEG,
            systems: None,
        }
    }
}

/// DOP weighting policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DopWeighting {
    /// Unweighted geometric DOP.
    #[default]
    Unit,
    /// Elevation weighting with `sin(elevation)^2`.
    Elevation,
}

/// DOP planning options.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct DopOptions {
    /// Visibility scan options used when no explicit satellite list is supplied.
    pub visibility: VisibilityOptions,
    /// DOP row weighting policy.
    pub weighting: DopWeighting,
    /// Apply light-time and Sagnac corrections when forming the line of sight.
    pub light_time: bool,
}

impl Default for DopOptions {
    fn default() -> Self {
        Self {
            visibility: VisibilityOptions::default(),
            weighting: DopWeighting::Unit,
            light_time: false,
        }
    }
}

/// One visible satellite row.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibleSatellite {
    /// Satellite identifier.
    pub satellite: GnssSatelliteId,
    /// Topocentric elevation, degrees.
    pub elevation_deg: f64,
    /// Topocentric azimuth, degrees in `[0, 360)`.
    pub azimuth_deg: f64,
}

/// DOP result plus the exact satellites that contributed rows.
#[derive(Debug, Clone, PartialEq)]
pub struct DopAtEpoch {
    /// DOP scalars.
    pub dop: Dop,
    /// Satellites with successful predicted line-of-sight rows.
    pub satellites: Vec<GnssSatelliteId>,
}

/// DOP result for one sampled epoch.
#[derive(Debug, Clone, PartialEq)]
pub struct DopSeriesPoint {
    /// Zero-based sample index from the series start.
    pub step_index: usize,
    /// DOP result at this sample.
    pub geometry: DopAtEpoch,
}

/// Visible-satellite count for one sampled epoch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VisibilitySeriesPoint {
    /// Zero-based sample index from the series start.
    pub step_index: usize,
    /// Number of satellites visible at this sample.
    pub n_visible: usize,
}

/// One sampled visibility pass.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VisibilityPass {
    /// Satellite identifier.
    pub satellite: GnssSatelliteId,
    /// Zero-based sample index of the first above-mask sample.
    pub rise_step_index: usize,
    /// Zero-based sample index of the last above-mask sample.
    pub set_step_index: usize,
    /// Maximum sampled elevation in the pass, degrees.
    pub peak_elevation_deg: f64,
    /// Zero-based sample index of the maximum sampled elevation.
    pub peak_step_index: usize,
}

#[derive(Debug, Clone, Copy)]
struct VisibilitySample {
    step_index: usize,
    elevation_deg: f64,
}

/// List satellites visible from a static receiver at one epoch.
///
/// A non-finite reception epoch or receiver, or a receiver at the geocentre
/// where the local frame is undefined, returns [`DopError::InvalidInput`].
/// A satellite named twice in the list is refused with [`DopError::InvalidInput`], field
/// `satellites`, and its name in the reason.
///
/// A precise product is taken up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn visible(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    options: &VisibilityOptions,
) -> Result<Vec<VisibleSatellite>, DopError> {
    validate_visibility_options(options)?;
    refuse_repeated_satellites(satellites)?;
    let receiver = validate_rtklib_receiver_frame(receiver_ecef_m)?;
    validate::finite(t_rx_j2000_s, "t_rx_j2000_s").map_err(map_geometry_input)?;

    let mask_rad = options.elevation_mask_deg * DEG_TO_RAD;
    let mut visible = Vec::new();
    for &sat in satellites {
        if !system_allowed(sat, options.systems.as_ref()) {
            continue;
        }

        let Some([azimuth, elevation]) =
            angles_at_epoch(source, sat, receiver_ecef_m, receiver, t_rx_j2000_s)
        else {
            continue;
        };
        if visible_at_elevation_mask_rad(elevation, mask_rad) {
            visible.push(VisibleSatellite {
                satellite: sat,
                elevation_deg: elevation * RAD_TO_DEG,
                azimuth_deg: azimuth_degrees(azimuth),
            });
        }
    }

    visible.sort_by(|a, b| b.elevation_deg.total_cmp(&a.elevation_deg));
    Ok(visible)
}

/// RTKLIB azimuth in degrees, in `[0, 360)`. Adding `2 pi` to a tiny
/// negative angle gives exactly `2 pi` in binary64; that direction is
/// reported as zero.
fn azimuth_degrees(azimuth_rad: f64) -> f64 {
    let degrees = azimuth_rad * RAD_TO_DEG;
    if degrees >= 360.0 {
        0.0
    } else {
        degrees
    }
}

fn angles_at_epoch(
    source: &dyn ObservableEphemerisSource,
    satellite: GnssSatelliteId,
    receiver: [f64; 3],
    geodetic: Wgs84Geodetic,
    epoch: f64,
) -> Option<[f64; 2]> {
    use crate::estimation::substrate::frames::{rtklib_geodist, rtklib_satazel};

    if !epoch.is_finite() {
        return None;
    }
    let position = source
        .observable_state_at_j2000_s(satellite, epoch)
        .ok()?
        .position_ecef_m;
    let (range, los) = rtklib_geodist(receiver, position)?;
    if !range.is_finite() || !los.iter().all(|value| value.is_finite()) || los == [0.0; 3] {
        return None;
    }
    let angles = rtklib_satazel(geodetic, los);
    angles
        .iter()
        .all(|value| value.is_finite())
        .then_some(angles)
}

/// Compute DOP at one epoch from either an explicit satellite set or a visibility scan.
///
/// Unit-weight DOP without light-time correction forms the local normal
/// matrix in the supplied satellite order. A non-finite receiver, or one at
/// the geocentre where the local frame is undefined, returns
/// [`DopError::InvalidInput`].
/// A satellite named twice in the list is refused with [`DopError::InvalidInput`], field
/// `satellites`, and its name in the reason.
///
/// A precise product is taken up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn dop_at_epoch(
    source: &dyn ObservableEphemerisSource,
    all_satellites: &[GnssSatelliteId],
    explicit_satellites: Option<&[GnssSatelliteId]>,
    receiver_ecef_m: [f64; 3],
    t_rx_j2000_s: f64,
    options: &DopOptions,
) -> Result<DopAtEpoch, DopError> {
    let rtklib_unit_dop = options.weighting == DopWeighting::Unit && !options.light_time;
    let receiver = validate_rtklib_receiver_frame(receiver_ecef_m)?;
    validate_visibility_options(&options.visibility)?;
    refuse_repeated_satellites(explicit_satellites.unwrap_or(all_satellites))?;

    if rtklib_unit_dop {
        let mask_rad = options.visibility.elevation_mask_deg * DEG_TO_RAD;
        let selected = explicit_satellites.unwrap_or(all_satellites);
        let mut rows = Vec::new();
        for &sat in selected {
            if explicit_satellites.is_none()
                && !system_allowed(sat, options.visibility.systems.as_ref())
            {
                continue;
            }
            if let Some(angles) =
                angles_at_epoch(source, sat, receiver_ecef_m, receiver, t_rx_j2000_s).filter(
                    |angles| angles[1] > 0.0 && visible_at_elevation_mask_rad(angles[1], mask_rad),
                )
            {
                rows.push((sat, angles));
            }
        }
        let dop = crate::dop::try_dop_rtklib_iter(rows.iter().map(|row| row.1), mask_rad)?;
        if explicit_satellites.is_none() {
            rows.sort_by(|a, b| b.1[1].total_cmp(&a.1[1]));
        }
        return Ok(DopAtEpoch {
            dop,
            satellites: rows.into_iter().map(|row| row.0).collect(),
        });
    }

    let selected: Vec<GnssSatelliteId> = match explicit_satellites {
        Some(satellites) => satellites.to_vec(),
        None => visible(
            source,
            all_satellites,
            receiver_ecef_m,
            t_rx_j2000_s,
            &options.visibility,
        )?
        .into_iter()
        .map(|sat| sat.satellite)
        .collect(),
    };

    let mut line_of_sight = Vec::new();
    let mut weights = Vec::new();
    let mut used = Vec::new();
    for sat in selected {
        let prediction = predict(
            source,
            sat,
            receiver_ecef_m,
            t_rx_j2000_s,
            PredictOptions {
                carrier_hz: F_L1_HZ,
                light_time: options.light_time,
                sagnac: options.light_time,
                extrapolate: true,
            },
        );
        let Ok(obs) = prediction else {
            continue;
        };
        // RTKLIB `dops` rejects the horizon (`el <= 0`) before applying its
        // configured mask. Form both values once in radians so weighting never
        // receives a negative elevation.
        let elevation_rad = obs.elevation_deg * DEG_TO_RAD;
        let mask_rad = options.visibility.elevation_mask_deg * DEG_TO_RAD;
        if elevation_rad <= 0.0 || !visible_at_elevation_mask_rad(elevation_rad, mask_rad) {
            continue;
        }
        line_of_sight.push(LineOfSight::new(
            obs.los_unit[0],
            obs.los_unit[1],
            obs.los_unit[2],
        ));
        weights.push(weight_for(options.weighting, obs.elevation_deg));
        used.push(sat);
    }

    let receiver = receiver_geodetic(receiver_ecef_m)?;
    let dop = dop(&line_of_sight, &weights, receiver)?;
    Ok(DopAtEpoch {
        dop,
        satellites: used,
    })
}

/// Sample DOP over an inclusive time window, skipping singular or underdetermined samples.
///
/// A non-finite receiver, or one at the geocentre where the local frame is
/// undefined, returns [`DopError::InvalidInput`].
/// A satellite named twice in the list is refused with [`DopError::InvalidInput`], field
/// `satellites`, and its name in the reason.
/// More than [`DEFAULT_MAX_SERIES_SAMPLES`] samples in the window are refused
/// with [`DopError::InvalidInput`] naming `step_seconds`, before any of them is
/// evaluated.
///
/// A precise product is taken up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn dop_series(
    source: &dyn ObservableEphemerisSource,
    all_satellites: &[GnssSatelliteId],
    explicit_satellites: Option<&[GnssSatelliteId]>,
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &DopOptions,
) -> Result<Vec<DopSeriesPoint>, DopError> {
    dop_series_with_limit(
        source,
        all_satellites,
        explicit_satellites,
        receiver_ecef_m,
        window_j2000_s,
        step_seconds,
        options,
        DEFAULT_MAX_SERIES_SAMPLES,
    )
}

/// [`dop_series`] with the most samples the window may hold.
///
/// `max_samples` counts the samples of the window, its end included where the
/// steps fall short of it. A longer window is refused with
/// [`DopError::InvalidInput`] naming `step_seconds`, before any sample is
/// evaluated.
#[allow(clippy::too_many_arguments)]
pub fn dop_series_with_limit(
    source: &dyn ObservableEphemerisSource,
    all_satellites: &[GnssSatelliteId],
    explicit_satellites: Option<&[GnssSatelliteId]>,
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &DopOptions,
    max_samples: u64,
) -> Result<Vec<DopSeriesPoint>, DopError> {
    validate_rtklib_receiver_frame(receiver_ecef_m)?;
    validate_visibility_options(&options.visibility)?;
    refuse_repeated_satellites(explicit_satellites.unwrap_or(all_satellites))?;

    let mut out = Vec::new();
    for (step_index, t_rx_j2000_s) in sample_times(window_j2000_s, step_seconds, max_samples)?
        .into_iter()
        .enumerate()
    {
        if let Ok(geometry) = dop_at_epoch(
            source,
            all_satellites,
            explicit_satellites,
            receiver_ecef_m,
            t_rx_j2000_s,
            options,
        ) {
            let point = DopSeriesPoint {
                step_index,
                geometry,
            };
            try_push(&mut out, point).map_err(refused_samples)?;
        }
    }
    Ok(out)
}

/// Count visible satellites over an inclusive sampled time window.
///
/// A non-finite receiver, or one at the geocentre where the local frame is
/// undefined, returns [`DopError::InvalidInput`].
/// A satellite named twice in the list is refused with [`DopError::InvalidInput`], field
/// `satellites`, and its name in the reason.
/// More than [`DEFAULT_MAX_SERIES_SAMPLES`] samples in the window are refused
/// with [`DopError::InvalidInput`] naming `step_seconds`, before any of them is
/// evaluated.
///
/// A precise product is taken up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn visibility_series(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &VisibilityOptions,
) -> Result<Vec<VisibilitySeriesPoint>, DopError> {
    visibility_series_with_limit(
        source,
        satellites,
        receiver_ecef_m,
        window_j2000_s,
        step_seconds,
        options,
        DEFAULT_MAX_SERIES_SAMPLES,
    )
}

/// [`visibility_series`] with the most samples the window may hold.
///
/// `max_samples` counts the samples of the window, its end included where the
/// steps fall short of it. A longer window is refused with
/// [`DopError::InvalidInput`] naming `step_seconds`, before any sample is
/// evaluated.
#[allow(clippy::too_many_arguments)]
pub fn visibility_series_with_limit(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &VisibilityOptions,
    max_samples: u64,
) -> Result<Vec<VisibilitySeriesPoint>, DopError> {
    validate_visibility_options(options)?;
    refuse_repeated_satellites(satellites)?;
    validate_rtklib_receiver_frame(receiver_ecef_m)?;

    let times = sample_times(window_j2000_s, step_seconds, max_samples)?;
    let mut out = reserved(times.len()).map_err(refused_samples)?;
    for (step_index, t_rx_j2000_s) in times.into_iter().enumerate() {
        let visible = visible(source, satellites, receiver_ecef_m, t_rx_j2000_s, options)?;
        out.push(VisibilitySeriesPoint {
            step_index,
            n_visible: visible.len(),
        });
    }
    Ok(out)
}

/// Build sampled rise/set/peak visibility passes over an inclusive time window.
///
/// A non-finite receiver, or one at the geocentre where the local frame is
/// undefined, returns [`DopError::InvalidInput`].
/// A satellite named twice in the list is refused with [`DopError::InvalidInput`], field
/// `satellites`, and its name in the reason.
/// More than [`DEFAULT_MAX_SERIES_SAMPLES`] samples in the window are refused
/// with [`DopError::InvalidInput`] naming `step_seconds`, before any of them is
/// evaluated.
///
/// A precise product is taken up to 900 seconds past the records of a satellite, where
/// the orbit error can reach decimetres.
/// [`ObservableEphemerisSource::extrapolates_at_j2000_s`] tells whether it is.
pub fn passes(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &VisibilityOptions,
) -> Result<Vec<VisibilityPass>, DopError> {
    passes_with_limit(
        source,
        satellites,
        receiver_ecef_m,
        window_j2000_s,
        step_seconds,
        options,
        DEFAULT_MAX_SERIES_SAMPLES,
    )
}

/// [`passes`] with the most samples the window may hold.
///
/// `max_samples` counts the samples of the window, its end included where the
/// steps fall short of it. A longer window is refused with
/// [`DopError::InvalidInput`] naming `step_seconds`, before any sample is
/// evaluated.
#[allow(clippy::too_many_arguments)]
pub fn passes_with_limit(
    source: &dyn ObservableEphemerisSource,
    satellites: &[GnssSatelliteId],
    receiver_ecef_m: [f64; 3],
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    options: &VisibilityOptions,
    max_samples: u64,
) -> Result<Vec<VisibilityPass>, DopError> {
    validate_visibility_options(options)?;
    refuse_repeated_satellites(satellites)?;
    validate_rtklib_receiver_frame(receiver_ecef_m)?;

    let samples = sample_times(window_j2000_s, step_seconds, max_samples)?;
    let mut out = Vec::new();

    for &sat in satellites {
        if !system_allowed(sat, options.systems.as_ref()) {
            continue;
        }

        let mut current_run: Vec<VisibilitySample> = Vec::new();
        for (step_index, &t_rx_j2000_s) in samples.iter().enumerate() {
            let prediction = predict(
                source,
                sat,
                receiver_ecef_m,
                t_rx_j2000_s,
                PredictOptions {
                    carrier_hz: F_L1_HZ,
                    light_time: false,
                    sagnac: true,
                    extrapolate: true,
                },
            );
            let above = match prediction {
                Ok(obs)
                    if visible_at_elevation_mask(obs.elevation_deg, options.elevation_mask_deg) =>
                {
                    Some(VisibilitySample {
                        step_index,
                        elevation_deg: obs.elevation_deg,
                    })
                }
                Ok(_) | Err(_) => None,
            };

            match above {
                Some(sample) => {
                    try_push(&mut current_run, sample).map_err(refused_samples)?;
                }
                None if !current_run.is_empty() => {
                    try_push(&mut out, pass_from_run(sat, &current_run))
                        .map_err(refused_samples)?;
                    current_run.clear();
                }
                None => {}
            }
        }

        if !current_run.is_empty() {
            try_push(&mut out, pass_from_run(sat, &current_run)).map_err(refused_samples)?;
        }
    }

    out.sort_by_key(|pass| pass.rise_step_index);
    Ok(out)
}

/// Refuse a satellite named twice in a list, which would count twice.
fn refuse_repeated_satellites(satellites: &[GnssSatelliteId]) -> Result<(), DopError> {
    let mut seen = BTreeSet::new();
    match satellites
        .iter()
        .find(|&&satellite| !seen.insert(satellite))
    {
        Some(&satellite) => Err(DopError::InvalidInput {
            field: "satellites",
            reason: named_twice(satellite),
        }),
        None => Ok(()),
    }
}

/// `"G05 is named twice"`. The error holds static texts, so each satellite's is made
/// once and kept.
fn named_twice(satellite: GnssSatelliteId) -> &'static str {
    static TEXTS: Mutex<BTreeMap<GnssSatelliteId, &'static str>> = Mutex::new(BTreeMap::new());
    TEXTS
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(satellite)
        .or_insert_with(|| Box::leak(format!("{satellite} is named twice").into_boxed_str()))
}

fn system_allowed(sat: GnssSatelliteId, systems: Option<&BTreeSet<GnssSystem>>) -> bool {
    systems.is_none_or(|systems| systems.contains(&sat.system))
}

fn weight_for(weighting: DopWeighting, elevation_deg: f64) -> f64 {
    match weighting {
        DopWeighting::Unit => 1.0,
        DopWeighting::Elevation => {
            let s = libm::sin(elevation_deg * DEG_TO_RAD);
            s * s
        }
    }
}

fn validate_visibility_options(options: &VisibilityOptions) -> Result<(), DopError> {
    validate::finite_in_range(
        options.elevation_mask_deg,
        -90.0,
        90.0,
        "elevation_mask_deg",
    )
    .map(|_| ())
    .map_err(map_geometry_input)
}

/// Rejects a receiver without an RTKLIB local frame: a non-finite position, or
/// one whose RTKLIB geodetic height is at or below `-RE_WGS84`.
fn validate_rtklib_receiver_frame(receiver_ecef_m: [f64; 3]) -> Result<Wgs84Geodetic, DopError> {
    use crate::estimation::substrate::frames::{rtklib_ecef2pos, rtklib_local_frame_defined};
    validate::finite_vec3(receiver_ecef_m, "receiver_ecef_m").map_err(map_geometry_input)?;
    let geodetic = rtklib_ecef2pos(receiver_ecef_m);
    if !rtklib_local_frame_defined(geodetic) {
        return Err(undefined_local_frame("receiver_ecef_m"));
    }
    Ok(geodetic)
}

fn undefined_local_frame(field: &'static str) -> DopError {
    DopError::InvalidInput {
        field,
        reason: "local frame undefined at the geocentre",
    }
}

fn receiver_geodetic(receiver_ecef_m: [f64; 3]) -> Result<Wgs84Geodetic, DopError> {
    let (lat_deg, lon_deg, _height_km) = itrs_to_geodetic_compute(
        receiver_ecef_m[0] / KM_TO_M,
        receiver_ecef_m[1] / KM_TO_M,
        receiver_ecef_m[2] / KM_TO_M,
    )
    .map_err(|_| invalid_receiver_geodetic())?;
    let lon_rad = normalize_geodetic_lon_rad(lon_deg * DEG_TO_RAD);
    Wgs84Geodetic::new(lat_deg * DEG_TO_RAD, lon_rad, 0.0).map_err(|_| invalid_receiver_geodetic())
}

fn invalid_receiver_geodetic() -> DopError {
    DopError::InvalidInput {
        field: "receiver_ecef_m",
        reason: "invalid geodetic",
    }
}

/// The sampled receive times. The position of a time in the list is its step
/// index.
fn sample_times(
    window_j2000_s: (f64, f64),
    step_seconds: u64,
    max_samples: u64,
) -> Result<Vec<f64>, DopError> {
    validate::positive_step(step_seconds as f64, "step_seconds").map_err(map_geometry_input)?;

    let (t0, t1) = window_j2000_s;
    validate::finite(t0, "window_j2000_s.0").map_err(map_geometry_input)?;
    validate::finite(t1, "window_j2000_s.1").map_err(map_geometry_input)?;
    if t1 < t0 {
        return Err(DopError::InvalidInput {
            field: "window_j2000_s",
            reason: "end before start",
        });
    }

    regular_times(t0, t1, step_seconds as f64, max_samples, RepeatedTime::Keep)
        .map_err(refused_samples)
}

fn refused_samples(error: GridError) -> DopError {
    DopError::InvalidInput {
        field: "step_seconds",
        reason: error.reason(),
    }
}

fn map_geometry_input(error: validate::FieldError) -> DopError {
    DopError::InvalidInput {
        field: error.field(),
        reason: error.reason(),
    }
}

fn pass_from_run(sat: GnssSatelliteId, run: &[VisibilitySample]) -> VisibilityPass {
    let rise = run[0];
    let set = run[run.len() - 1];
    let mut peak = run[0];
    for &sample in &run[1..] {
        if sample.elevation_deg > peak.elevation_deg {
            peak = sample;
        }
    }

    VisibilityPass {
        satellite: sat,
        rise_step_index: rise.step_index,
        set_step_index: set.step_index,
        peak_elevation_deg: peak.elevation_deg,
        peak_step_index: peak.step_index,
    }
}

#[cfg(test)]
mod sampling_tests {
    use super::*;
    use crate::observables::{ObservableState, ObservablesError};

    const RECEIVER_ECEF_M: [f64; 3] = [6_378_137.0, 0.0, 0.0];
    const RANGE_M: f64 = 20_200_000.0;
    const ANTI_MERIDIAN_DOPS_FIXTURE: &str =
        include_str!("../tests/fixtures/rtklib_antimeridian_dops.json");

    #[test]
    fn visibility_rejects_nonfinite_epochs_before_lookup() {
        struct Source(std::cell::Cell<usize>);
        impl ObservableEphemerisSource for Source {
            fn observable_state_at_j2000_s(
                &self,
                satellite: GnssSatelliteId,
                _: f64,
            ) -> Result<ObservableState, ObservablesError> {
                self.0.set(self.0.get() + 1);
                if satellite.prn == 1 {
                    Ok(ObservableState {
                        position_ecef_m: [RECEIVER_ECEF_M[0] + RANGE_M, 0.0, 0.0],
                        clock_s: None,
                    })
                } else {
                    Err(ObservablesError::NoEphemeris)
                }
            }
        }
        let source = Source(std::cell::Cell::new(0));
        let gps = [sat(1), sat(2)];
        let filtered = VisibilityOptions {
            systems: Some(BTreeSet::from([GnssSystem::Galileo])),
            ..VisibilityOptions::default()
        };
        let default = VisibilityOptions::default();
        // Regression lock for rejecting invalid reception epochs before lookup.
        for epoch in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for (satellites, options) in [
                (gps.as_slice(), &default),
                (&[], &default),
                (&gps, &filtered),
            ] {
                assert!(matches!(
                    visible(&source, satellites, RECEIVER_ECEF_M, epoch, options),
                    Err(DopError::InvalidInput {
                        field: "t_rx_j2000_s",
                        ..
                    }),
                ));
                assert_eq!(source.0.get(), 0);
            }
        }
        let view = visible(&source, &gps, RECEIVER_ECEF_M, 0.0, &default).unwrap();
        assert_eq!(source.0.get(), 2);
        assert_eq!(view.len(), 1);
        assert_eq!(view[0].satellite, gps[0]);
    }

    #[test]
    fn visibility_azimuth_stays_below_360_degrees() {
        use core::f64::consts::TAU;
        assert_eq!(azimuth_degrees(TAU).to_bits(), 0);
        let below = f64::from_bits(TAU.to_bits() - 1);
        assert_eq!(
            azimuth_degrees(below).to_bits(),
            (below * RAD_TO_DEG).to_bits()
        );
        assert!(azimuth_degrees(below) < 360.0);
    }

    #[test]
    fn rtklib_angles_preserve_direction_for_extreme_ranges() {
        for east in [1e200, f64::from_bits(1)] {
            let angles =
                try_azimuth_elevation_rtklib(RECEIVER_ECEF_M, [RECEIVER_ECEF_M[0], east, 0.0])
                    .expect("due east");
            assert_eq!(
                angles.map(f64::to_bits),
                [core::f64::consts::FRAC_PI_2.to_bits(), 0]
            );
        }
        assert!(try_azimuth_elevation_rtklib([0.0; 3], [0.0; 3]).is_err());
        assert!(azimuth_elevation_rtklib([0.0; 3], [0.0; 3])
            .iter()
            .all(|v| v.is_nan()));
    }

    #[test]
    fn rtklib_angles_are_undefined_at_the_geocentre() {
        let satellite = [2.0e7, 1.0e7, -5.0e6];
        // Closer to the geocentre than half a unit in the last place of
        // RE_WGS84, RTKLIB's binary64 height is exactly -RE_WGS84.
        for receiver in [
            [0.0; 3],
            [-0.0, 0.0, -0.0],
            [1.0e-10, 0.0, 0.0],
            [0.0, 0.0, 1.0e-200],
        ] {
            assert_eq!(
                try_azimuth_elevation_rtklib(receiver, satellite),
                Err(DopError::InvalidInput {
                    field: "receiver",
                    reason: "local frame undefined at the geocentre",
                }),
                "{receiver:?}"
            );
            assert!(azimuth_elevation_rtklib(receiver, satellite)
                .iter()
                .all(|v| v.is_nan()));
        }
        let angles = try_azimuth_elevation_rtklib([1.0e-9, 0.0, 0.0], satellite).unwrap();
        assert!(angles.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rtklib_dop_reports_undefined_geometry() {
        use core::f64::consts::FRAC_PI_2;
        let bits = |dop: &Dop| [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits);
        let zero = [0.0_f64.to_bits(); 5];
        let mask = 5.0_f64.to_radians();
        let geometry = [
            [0.0, 1.2],
            [FRAC_PI_2, 0.4],
            [2.0 * FRAC_PI_2, 0.6],
            [3.0 * FRAC_PI_2, 0.3],
            [1.0, 0.9],
        ];
        let defined = dop_rtklib(&geometry, mask);
        assert!(defined.gdop > 0.0);
        assert_eq!(
            bits(&try_dop_rtklib(&geometry, mask).unwrap()),
            bits(&defined)
        );

        // Pairs below the mask or the horizon do not enter.
        let mut ignored = geometry.to_vec();
        ignored.extend([
            [f64::NAN, 0.01],
            [f64::INFINITY, -1.0],
            [0.0, f64::NEG_INFINITY],
        ]);
        assert_eq!(
            bits(&try_dop_rtklib(&ignored, mask).unwrap()),
            bits(&defined)
        );
        assert_eq!(
            bits(&try_dop_rtklib(&geometry, f64::NEG_INFINITY).unwrap()),
            bits(&dop_rtklib(&geometry, 0.0))
        );

        assert_eq!(bits(&dop_rtklib(&geometry, f64::NAN)), zero);
        assert_eq!(
            try_dop_rtklib(&geometry, f64::NAN),
            Err(DopError::InvalidInput {
                field: "elevation_mask_rad",
                reason: "not a number",
            })
        );
        for (pair, reason) in [
            ([0.5, f64::NAN], "not a number"),
            ([f64::INFINITY, 0.5], "not finite"),
            ([0.5, f64::INFINITY], "not finite"),
        ] {
            let mut invalid = geometry.to_vec();
            invalid.push(pair);
            assert_eq!(bits(&dop_rtklib(&invalid, mask)), zero);
            assert_eq!(
                try_dop_rtklib(&invalid, mask),
                Err(DopError::InvalidInput {
                    field: "azimuth_elevation_rad",
                    reason,
                }),
                "{pair:?}"
            );
        }

        // An empty or underdetermined geometry, and a design with a zero
        // east column, have no DOP.
        let singular = [[0.0, 0.3], [0.0, 0.6], [0.0, 0.9], [0.0, 1.2]];
        for (pairs, elevation_mask_rad, error) in [
            (&[][..], mask, DopError::TooFewSatellites),
            (&geometry[..3], mask, DopError::TooFewSatellites),
            (&geometry[..], f64::INFINITY, DopError::TooFewSatellites),
            (&singular[..], mask, DopError::Singular),
        ] {
            assert_eq!(bits(&dop_rtklib(pairs, elevation_mask_rad)), zero);
            assert_eq!(try_dop_rtklib(pairs, elevation_mask_rad), Err(error));
        }

        // Elevations of about 2^-1023 rad have a VDOP near the end of the
        // binary64 range, and smaller ones have a VDOP beyond it.
        let low = |elevation: f64| {
            [0.0, 1.0, 2.0, 3.0]
                .map(|quarter| [quarter * FRAC_PI_2, elevation * (1.0 + quarter % 2.0)])
        };
        let representable = low(f64::MIN_POSITIVE / 2.0);
        let dop = dop_rtklib(&representable, 0.0);
        assert!(dop.gdop > 8e307 && dop.gdop.is_finite());
        assert_eq!(
            bits(&try_dop_rtklib(&representable, 0.0).unwrap()),
            bits(&dop)
        );
        for elevation in [f64::MIN_POSITIVE / 4.0, f64::from_bits(1)] {
            let beyond = low(elevation);
            assert_eq!(bits(&dop_rtklib(&beyond, 0.0)), zero);
            assert_eq!(try_dop_rtklib(&beyond, 0.0), Err(DopError::Singular));
        }
    }

    #[test]
    fn checked_dop_refuses_coplanar_directions() {
        use core::f64::consts::{FRAC_PI_4, PI, TAU};
        for pairs in [
            [[0.0, 0.1], [0.0, 0.3], [0.1, 0.1], [0.1, 0.3]],
            [
                [FRAC_PI_4, 0.2],
                [5.0 * FRAC_PI_4, 0.4],
                [FRAC_PI_4, 0.6],
                [5.0 * FRAC_PI_4, 1.2],
            ],
            [[0.0, 0.2], [1.4, 0.4], [1.0, 0.6], [1.0 - TAU, 0.6]],
            [[0.0, 0.6], [1.0, 0.6], [2.0, 0.6], [PI, 0.6]],
        ] {
            assert_eq!(
                try_dop_rtklib(&pairs, 0.0),
                Err(DopError::Singular),
                "{pairs:?}"
            );
        }
    }

    #[test]
    fn checked_dop_refuses_one_nonzero_bearing() {
        let pairs = [[0.5, 0.3], [0.5, 0.6], [0.5, 0.9], [0.5, 1.2]];
        assert_eq!(try_dop_rtklib(&pairs, 0.0), Err(DopError::Singular));
    }

    #[test]
    fn checked_dop_refuses_repeated_zenith() {
        use core::f64::consts::FRAC_PI_2;
        let pairs = [[0.2, 0.2], [1.4, 0.4], [0.0, FRAC_PI_2], [2.0, FRAC_PI_2]];
        assert_eq!(try_dop_rtklib(&pairs, 0.0), Err(DopError::Singular));
    }

    #[test]
    fn checked_dop_preserves_rtklib_for_distinct_elevations_with_the_same_sine() {
        // RTKLIB demo5 75a2e562 dops with portable libm 0.2.16 and FP
        // contraction disabled. TDOP is sqrt(Q[15]) from the same call.
        for (elevation, azimuth, reference) in [
            (
                0.54_f64,
                [0.0, 1.0, 2.0, 3.0],
                [
                    0x4194_33ed_c319_b1e9,
                    0x4191_f79c_fbcb_f1eb,
                    0x3ffa_02e9_f89f_5516,
                    0x4191_f79c_fbcb_f1e9,
                    0x4182_79a7_4590_331c,
                ],
            ),
            (
                1.41,
                [4.7, 0.0, 1.4, 3.0],
                [
                    0x4190_002c_311d_26b2,
                    0x4186_c658_a433_f557,
                    0x4019_05b1_82af_843e,
                    0x4186_c658_a433_f520,
                    0x4186_7b22_a81e_6255,
                ],
            ),
        ] {
            let height = f64::from_bits(elevation.to_bits() + 1);
            assert_eq!(libm::sin(height).to_bits(), libm::sin(elevation).to_bits());
            let mut pairs = azimuth.map(|a| [a, elevation]);
            pairs[0][1] = height;
            if elevation == 1.41 {
                pairs.rotate_left(1);
            }
            let dop = try_dop_rtklib(&pairs, 0.0).unwrap();
            assert_eq!(
                [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits),
                reference,
            );
        }
    }

    #[test]
    fn checked_dop_recovers_when_the_north_column_matches_the_clock() {
        #[allow(clippy::disallowed_methods)] // literal exponent
        let a = 2.0_f64.powi(-30);
        let pairs = [[0.0, a], [-a, a], [a, a], [0.0, 2.0 * a]];
        for [azimuth, elevation] in pairs {
            assert_eq!(
                (libm::cos(azimuth) * libm::cos(elevation)).to_bits(),
                1.0_f64.to_bits()
            );
        }
        let actual = try_dop_rtklib(&pairs, 0.0).unwrap();
        // Regression lock from mpmath at 100 decimal digits. The input
        // angles are multiplied by exact 2π over binary64 TAU and the five
        // norms are formed from the diagonal of the inverse Gram matrix.
        assert_eq!(
            [
                actual.gdop,
                actual.pdop,
                actual.hdop,
                actual.vdop,
                actual.tdop
            ]
            .map(f64::to_bits),
            [
                0x43cb_b67a_e858_4caa,
                0x43c3_988e_1409_212e,
                0x43c3_988e_1409_212e,
                0x41e8_a85c_24f7_0659,
                0x43c3_988e_1409_212e,
            ]
        );
    }

    #[test]
    fn geometry_apis_reject_a_receiver_without_a_local_frame() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let visibility = VisibilityOptions::default();
        let dop_options = DopOptions::default();
        // The last receiver is the geocentre once scaled to astronomical units.
        let geocentric = [[0.0; 3], [-0.0, 0.0, -0.0], [0.0, f64::from_bits(1), 0.0]];
        let non_finite = [
            [f64::NAN, 0.0, 0.0],
            [0.0, f64::INFINITY, 0.0],
            [0.0, 0.0, f64::NEG_INFINITY],
        ];
        for (receiver, reason) in geocentric
            .map(|receiver| (receiver, "local frame undefined at the geocentre"))
            .into_iter()
            .chain(non_finite.map(|receiver| (receiver, "not finite")))
        {
            let expected = DopError::InvalidInput {
                field: "receiver_ecef_m",
                reason,
            };
            assert_eq!(
                visible(&source, &sats, receiver, 0.0, &visibility),
                Err(expected)
            );
            assert_eq!(
                visibility_series(&source, &sats, receiver, (0.0, 10.0), 10, &visibility),
                Err(expected)
            );
            assert_eq!(
                passes(&source, &sats, receiver, (0.0, 10.0), 10, &visibility),
                Err(expected)
            );
            assert_eq!(
                dop_at_epoch(&source, &sats, None, receiver, 0.0, &dop_options),
                Err(expected)
            );
            assert_eq!(
                dop_series(
                    &source,
                    &sats,
                    None,
                    receiver,
                    (0.0, 10.0),
                    10,
                    &dop_options
                ),
                Err(expected)
            );
        }
    }

    #[test]
    fn rtklib_geometry_paths_reject_receivers_at_or_below_negative_earth_radius() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let visibility = VisibilityOptions::default();
        let dop_options = DopOptions::default();
        let expected = DopError::InvalidInput {
            field: "receiver_ecef_m",
            reason: "local frame undefined at the geocentre",
        };
        for receiver in [[1.0e-10, 0.0, 0.0], [0.0, 0.0, 1.0e-200]] {
            assert_eq!(
                visible(&source, &sats, receiver, 0.0, &visibility),
                Err(expected),
                "{receiver:?}"
            );
            assert_eq!(
                visibility_series(&source, &sats, receiver, (0.0, 10.0), 10, &visibility),
                Err(expected),
                "{receiver:?}"
            );
            assert_eq!(
                dop_at_epoch(&source, &sats, None, receiver, 0.0, &dop_options),
                Err(expected),
                "{receiver:?}"
            );
            assert_eq!(
                dop_at_epoch(&source, &sats, Some(&sats), receiver, 0.0, &dop_options),
                Err(expected),
                "{receiver:?}"
            );
            assert_eq!(
                dop_series(
                    &source,
                    &sats,
                    None,
                    receiver,
                    (0.0, 10.0),
                    10,
                    &dop_options
                ),
                Err(expected),
                "{receiver:?}"
            );
            assert_eq!(
                dop_series(
                    &source,
                    &sats,
                    Some(&sats),
                    receiver,
                    (0.0, 10.0),
                    10,
                    &dop_options
                ),
                Err(expected),
                "{receiver:?}"
            );
            // `passes` and the weighted and light-time DOP read their angles from
            // `predict`, which forms them at the same RTKLIB geodetic position.
            assert_eq!(
                passes(&source, &sats, receiver, (0.0, 10.0), 10, &visibility),
                Err(expected),
                "{receiver:?}"
            );
            for options in [
                DopOptions {
                    weighting: DopWeighting::Elevation,
                    ..DopOptions::default()
                },
                DopOptions {
                    light_time: true,
                    ..DopOptions::default()
                },
            ] {
                assert_eq!(
                    dop_at_epoch(&source, &sats, Some(&sats), receiver, 0.0, &options),
                    Err(expected),
                    "{receiver:?}"
                );
                assert_eq!(
                    dop_series(
                        &source,
                        &sats,
                        Some(&sats),
                        receiver,
                        (0.0, 10.0),
                        10,
                        &options
                    ),
                    Err(expected),
                    "{receiver:?}"
                );
            }
        }
    }

    #[test]
    fn rtklib_dop_takes_the_square_root_before_unscaling() {
        use core::f64::consts::FRAC_PI_2;
        // The cofactor follows from the two opposing cardinal pairs and the
        // elevation difference a. Allow rounding in the scaled LU inverse.
        for exponent in [512, 530, 600] {
            let a = libm::scalbn(1.0, -exponent);
            let dop = dop_rtklib(
                &[
                    [0.0, a],
                    [FRAC_PI_2, 2.0 * a],
                    [2.0 * FRAC_PI_2, a],
                    [3.0 * FRAC_PI_2, 2.0 * a],
                ],
                0.0,
            );
            let vertical = libm::scalbn(1.0, exponent).to_bits();
            for (actual, expected) in [
                (dop.vdop, vertical),
                (dop.pdop, vertical),
                (dop.gdop, vertical),
                (dop.hdop, 1.0f64.to_bits()),
                (dop.tdop, 2.5f64.sqrt().to_bits()),
            ] {
                let difference = actual.to_bits().abs_diff(expected);
                assert!(difference <= 8, "{actual:e}: {difference} ULP");
            }
        }
    }

    #[test]
    fn rtklib_dop_at_epoch_and_series_reject_overflowed_dops() {
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let y_subnormal = f64::from_bits(0x0000_0010_0000_0000);
        let cases = [
            [
                [2.0e7, 0.0, 5.0e6],
                [2.0e7, 1.0e-300, 1.0e7],
                [2.0e7, 2.0e-300, 1.5e7],
                [2.0e7, 3.000001e-300, 2.0e7],
            ],
            [
                [2.0e7, 0.0, 5.0e6],
                [2.0e7, y_subnormal, 1.0e7],
                [2.0e7, 2.0 * y_subnormal, 1.5e7],
                [2.0e7, 4.0 * y_subnormal, 2.0e7],
            ],
        ];
        let unit_options = DopOptions::default();
        let elevation_options = DopOptions {
            weighting: DopWeighting::Elevation,
            ..DopOptions::default()
        };

        for positions in cases {
            let source = AntimeridianSource(positions);
            assert_eq!(
                dop_at_epoch(&source, &sats, None, RECEIVER_ECEF_M, 0.0, &unit_options),
                Err(DopError::Singular)
            );
            assert_eq!(
                dop_at_epoch(
                    &source,
                    &sats,
                    Some(&sats),
                    RECEIVER_ECEF_M,
                    0.0,
                    &unit_options
                ),
                Err(DopError::Singular)
            );
            assert_eq!(
                dop_at_epoch(
                    &source,
                    &sats,
                    Some(&sats),
                    RECEIVER_ECEF_M,
                    0.0,
                    &elevation_options
                ),
                Err(DopError::Singular)
            );
            assert!(dop_series(
                &source,
                &sats,
                None,
                RECEIVER_ECEF_M,
                (0.0, 10.0),
                10,
                &unit_options
            )
            .expect("dop_series")
            .is_empty());
            assert!(dop_series(
                &source,
                &sats,
                Some(&sats),
                RECEIVER_ECEF_M,
                (0.0, 10.0),
                10,
                &unit_options
            )
            .expect("dop_series")
            .is_empty());
        }

        // `dop_series` skips overflowing epochs and retains finite ones.
        struct OverflowThenWellConditioned([[f64; 3]; 4]);
        impl ObservableEphemerisSource for OverflowThenWellConditioned {
            fn observable_state_at_j2000_s(
                &self,
                sat: GnssSatelliteId,
                t_j2000_s: f64,
            ) -> Result<ObservableState, ObservablesError> {
                let position_ecef_m = if t_j2000_s < 5.0 {
                    self.0[usize::from(sat.prn) - 1]
                } else {
                    let los = final_los(sat);
                    [
                        RECEIVER_ECEF_M[0] + RANGE_M * los[0],
                        RECEIVER_ECEF_M[1] + RANGE_M * los[1],
                        RECEIVER_ECEF_M[2] + RANGE_M * los[2],
                    ]
                };
                Ok(ObservableState {
                    position_ecef_m,
                    clock_s: Some(0.0),
                })
            }
        }

        let mixed = OverflowThenWellConditioned(cases[0]);
        let series = dop_series(
            &mixed,
            &sats,
            None,
            RECEIVER_ECEF_M,
            (0.0, 10.0),
            10,
            &unit_options,
        )
        .expect("mixed dop_series");
        assert_eq!(series.len(), 1);
        assert_eq!(series[0].step_index, 1);
        let d = &series[0].geometry.dop;
        assert!([d.gdop, d.pdop, d.hdop, d.vdop, d.tdop]
            .into_iter()
            .all(|v| v.is_finite() && v > 0.0));
    }

    #[test]
    fn public_sagnac_helpers_match_explicit_formulas() {
        let sat = [15_600_000.0, -20_400_000.0, 9_800_000.0];
        let recv = [4_027_894.0, 307_046.0, 4_919_474.0];
        let tau = 0.072_345;
        let theta = OMEGA_E_DOT_RAD_S * tau;
        let c = libm::cos(theta);
        let s = libm::sin(theta);
        let rotated = sagnac_rotate_ecef_m(sat, tau);
        assert_eq!(
            rotated.map(f64::to_bits),
            [
                (c * sat[0] + s * sat[1]).to_bits(),
                (-s * sat[0] + c * sat[1]).to_bits(),
                sat[2].to_bits(),
            ]
        );

        let dx = sat[0] - recv[0];
        let dy = sat[1] - recv[1];
        let dz = sat[2] - recv[2];
        let euclid = (dx * dx + dy * dy + dz * dz).sqrt();
        let want = euclid + OMEGA_E_DOT_RAD_S * (sat[0] * recv[1] - sat[1] * recv[0]) / C_M_S;
        assert_eq!(
            sagnac_range_first_order_m(sat, recv).to_bits(),
            want.to_bits()
        );
    }

    #[test]
    fn elevation_mask_predicate_is_inclusive() {
        assert!(visible_at_elevation_mask(10.0, 10.0));
        assert!(visible_at_elevation_mask(10.000_001, 10.0));
        assert!(!visible_at_elevation_mask(9.999_999, 10.0));
        assert!(!visible_at_elevation_mask(f64::NAN, 10.0));
    }

    struct FinalOnlySource {
        visible_from_s: f64,
    }

    impl ObservableEphemerisSource for FinalOnlySource {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            let los = if t_j2000_s >= self.visible_from_s {
                final_los(sat)
            } else {
                [-1.0, 0.0, 0.0]
            };
            Ok(ObservableState {
                position_ecef_m: [
                    RECEIVER_ECEF_M[0] + RANGE_M * los[0],
                    RECEIVER_ECEF_M[1] + RANGE_M * los[1],
                    RECEIVER_ECEF_M[2] + RANGE_M * los[2],
                ],
                clock_s: Some(0.0),
            })
        }
    }

    struct AntimeridianSource([[f64; 3]; 4]);

    impl ObservableEphemerisSource for AntimeridianSource {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            Ok(ObservableState {
                position_ecef_m: self.0[usize::from(sat.prn) - 1],
                clock_s: Some(0.0),
            })
        }
    }

    #[test]
    fn sample_times_includes_partial_end_without_duplicating_exact_end() {
        let sample_times = |window, step| {
            super::sample_times(window, step, u64::MAX)
                .map(|times| times.into_iter().enumerate().collect::<Vec<_>>())
        };
        assert_eq!(
            sample_times((0.0, 25.0), 10).expect("partial window"),
            vec![(0, 0.0), (1, 10.0), (2, 20.0), (3, 25.0)]
        );
        assert_eq!(
            sample_times((0.0, 20.0), 10).expect("exact window"),
            vec![(0, 0.0), (1, 10.0), (2, 20.0)]
        );
        assert_eq!(
            sample_times((5.0, 5.0), 10).expect("one instant"),
            [(0, 5.0)]
        );
    }

    #[test]
    fn a_satellite_named_twice_is_refused_with_its_name() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let list = [sat(1), sat(5), sat(1)];
        let refused = DopError::InvalidInput {
            field: "satellites",
            reason: "G01 is named twice",
        };
        let visibility = VisibilityOptions::default();
        let window = (0.0, 10.0);
        assert_eq!(
            visible(&source, &list, RECEIVER_ECEF_M, 0.0, &visibility),
            Err(refused)
        );
        assert_eq!(
            visibility_series(&source, &list, RECEIVER_ECEF_M, window, 10, &visibility),
            Err(refused)
        );
        assert_eq!(
            passes(&source, &list, RECEIVER_ECEF_M, window, 10, &visibility),
            Err(refused)
        );
        for weighting in [DopWeighting::Unit, DopWeighting::Elevation] {
            let options = DopOptions {
                weighting,
                ..DopOptions::default()
            };
            for (all, explicit) in [(&list[..], None), (&list[..2], Some(&list[..]))] {
                assert_eq!(
                    dop_at_epoch(&source, all, explicit, RECEIVER_ECEF_M, 0.0, &options),
                    Err(refused)
                );
                assert_eq!(
                    dop_series(
                        &source,
                        all,
                        explicit,
                        RECEIVER_ECEF_M,
                        window,
                        10,
                        &options
                    ),
                    Err(refused)
                );
            }
            // The list that is not read is not checked.
            assert_ne!(
                dop_at_epoch(
                    &source,
                    &list,
                    Some(&list[..2]),
                    RECEIVER_ECEF_M,
                    0.0,
                    &options
                ),
                Err(refused)
            );
        }
    }

    #[test]
    fn sampled_series_refuse_a_reversed_window() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let receiver = [6_378_137.0, 0.0, 0.0];
        let options = VisibilityOptions::default();
        let window = (10.0, 0.0);
        let refused = DopError::InvalidInput {
            field: "window_j2000_s",
            reason: "end before start",
        };
        assert_eq!(
            visibility_series(&source, &[sat(1)], receiver, window, 10, &options),
            Err(refused)
        );
        assert_eq!(
            passes(&source, &[sat(1)], receiver, window, 10, &options),
            Err(refused)
        );
        assert_eq!(
            dop_series(
                &source,
                &[sat(1)],
                None,
                receiver,
                window,
                10,
                &DopOptions::default()
            ),
            Err(refused)
        );
    }

    #[test]
    fn sampled_series_refuse_a_window_above_the_limit() {
        let source = FinalOnlySource {
            visible_from_s: 25.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let options = VisibilityOptions::default();
        let dop_options = DopOptions::default();
        let refused = |reason| DopError::InvalidInput {
            field: "step_seconds",
            reason,
        };

        // The window holds four samples, the last at its end.
        let window = (0.0, 25.0);
        for limit in 0..6 {
            let dop = dop_series_with_limit(
                &source,
                &sats,
                None,
                RECEIVER_ECEF_M,
                window,
                10,
                &dop_options,
                limit,
            );
            let visibility = visibility_series_with_limit(
                &source,
                &sats,
                RECEIVER_ECEF_M,
                window,
                10,
                &options,
                limit,
            );
            let found =
                passes_with_limit(&source, &sats, RECEIVER_ECEF_M, window, 10, &options, limit);
            if limit < 4 {
                assert_eq!(dop, Err(refused("too many samples")));
                assert_eq!(visibility, Err(refused("too many samples")));
                assert_eq!(found, Err(refused("too many samples")));
            } else {
                assert_eq!(
                    dop,
                    dop_series(
                        &source,
                        &sats,
                        None,
                        RECEIVER_ECEF_M,
                        window,
                        10,
                        &dop_options
                    )
                );
                assert_eq!(
                    visibility,
                    visibility_series(&source, &sats, RECEIVER_ECEF_M, window, 10, &options)
                );
                assert_eq!(
                    found,
                    passes(&source, &sats, RECEIVER_ECEF_M, window, 10, &options)
                );
            }
        }

        // The default stops windows that no memory holds, those whose step
        // does not advance the time among them.
        assert_eq!(
            DEFAULT_MAX_SERIES_SAMPLES,
            if usize::BITS < 64 { 1 << 26 } else { 1 << 32 }
        );
        for window in [
            (0.0, 4_294_967_300.0),
            (0.0, f64::MAX),
            (-f64::MAX, f64::MAX),
            (1.0e300, 1.0e300),
        ] {
            assert_eq!(
                dop_series(
                    &source,
                    &sats,
                    None,
                    RECEIVER_ECEF_M,
                    window,
                    1,
                    &dop_options
                ),
                Err(refused("too many samples"))
            );
            assert_eq!(
                visibility_series(&source, &sats, RECEIVER_ECEF_M, window, 1, &options),
                Err(refused("too many samples"))
            );
            assert_eq!(
                passes(&source, &sats, RECEIVER_ECEF_M, window, 1, &options),
                Err(refused("too many samples"))
            );
        }
    }

    #[test]
    fn partial_window_end_sample_feeds_all_geometry_series() {
        let source = FinalOnlySource {
            visible_from_s: 25.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let window = (0.0, 25.0);

        let visibility = visibility_series(
            &source,
            &sats,
            RECEIVER_ECEF_M,
            window,
            10,
            &VisibilityOptions::default(),
        )
        .expect("visibility series");
        assert_eq!(
            visibility
                .iter()
                .map(|sample| (sample.step_index, sample.n_visible))
                .collect::<Vec<_>>(),
            [(0, 0), (1, 0), (2, 0), (3, 4)]
        );

        let passes = passes(
            &source,
            &sats,
            RECEIVER_ECEF_M,
            window,
            10,
            &VisibilityOptions::default(),
        )
        .expect("passes");
        assert_eq!(passes.len(), sats.len());
        for pass in &passes {
            assert_eq!(pass.rise_step_index, 3);
            assert_eq!(pass.set_step_index, 3);
            assert_eq!(pass.peak_step_index, 3);
        }

        let dop = dop_series(
            &source,
            &sats,
            None,
            RECEIVER_ECEF_M,
            window,
            10,
            &DopOptions::default(),
        )
        .expect("DOP series");
        assert_eq!(dop.len(), 1);
        assert_eq!(dop[0].step_index, 3);
        assert_eq!(dop[0].geometry.satellites.len(), sats.len());
    }

    #[test]
    fn dop_rejects_non_finite_receiver_coordinates() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let cases = [
            [f64::NAN, RECEIVER_ECEF_M[1], RECEIVER_ECEF_M[2]],
            [RECEIVER_ECEF_M[0], f64::INFINITY, RECEIVER_ECEF_M[2]],
            [RECEIVER_ECEF_M[0], RECEIVER_ECEF_M[1], f64::NEG_INFINITY],
        ];

        for receiver in cases {
            assert_invalid_receiver(dop_at_epoch(
                &source,
                &sats,
                Some(&sats),
                receiver,
                0.0,
                &DopOptions::default(),
            ));
            assert_invalid_receiver(dop_series(
                &source,
                &sats,
                Some(&sats),
                receiver,
                (0.0, 10.0),
                10,
                &DopOptions::default(),
            ));
        }
    }

    #[test]
    fn dop_handles_antimeridian_receiver_coordinates() {
        let fixture: serde_json::Value =
            serde_json::from_str(ANTI_MERIDIAN_DOPS_FIXTURE).expect("valid RTKLIB fixture");
        let bits =
            |value: &serde_json::Value| u64::from_str_radix(value.as_str().unwrap(), 16).unwrap();
        let ecef =
            |values: &serde_json::Value| core::array::from_fn(|i| f64::from_bits(bits(&values[i])));
        let receiver = ecef(&fixture["receiver_ecef_m_bits"]);
        let source = AntimeridianSource(core::array::from_fn(|i| {
            ecef(&fixture["satellite_ecef_m_bits"][i])
        }));
        let sats = [sat(1), sat(2), sat(3), sat(4)];

        let epoch = dop_at_epoch(
            &source,
            &sats,
            Some(&sats),
            receiver,
            0.0,
            &DopOptions::default(),
        )
        .expect("above-horizon antimeridian geometry");
        assert_eq!(
            [
                epoch.dop.gdop,
                epoch.dop.pdop,
                epoch.dop.hdop,
                epoch.dop.vdop
            ]
            .map(f64::to_bits),
            core::array::from_fn(|i| bits(&fixture["dop_bits"][i])),
        );

        let series = dop_series(
            &source,
            &sats,
            Some(&sats),
            receiver,
            (0.0, 0.0),
            10,
            &DopOptions::default(),
        )
        .expect("antimeridian receiver DOP series");
        assert_eq!(series.len(), 1);
        assert_eq!(series[0].geometry.dop, epoch.dop);
    }

    #[test]
    fn geometry_apis_reject_invalid_elevation_masks() {
        let source = FinalOnlySource {
            visible_from_s: 0.0,
        };
        let sats = [sat(1), sat(2), sat(3), sat(4)];
        let invalid_masks = [
            (f64::NAN, "not finite"),
            (f64::INFINITY, "not finite"),
            (-91.0, "out of range"),
            (91.0, "out of range"),
        ];

        for (mask, reason) in invalid_masks {
            let visibility = VisibilityOptions {
                elevation_mask_deg: mask,
                systems: None,
            };
            let dop_options = DopOptions {
                visibility: visibility.clone(),
                weighting: DopWeighting::Unit,
                light_time: false,
            };

            assert_invalid_elevation_mask(
                visible(&source, &sats, RECEIVER_ECEF_M, 0.0, &visibility),
                reason,
            );
            assert_invalid_elevation_mask(
                visibility_series(
                    &source,
                    &sats,
                    RECEIVER_ECEF_M,
                    (0.0, 10.0),
                    10,
                    &visibility,
                ),
                reason,
            );
            assert_invalid_elevation_mask(
                passes(
                    &source,
                    &sats,
                    RECEIVER_ECEF_M,
                    (0.0, 10.0),
                    10,
                    &visibility,
                ),
                reason,
            );
            assert_invalid_elevation_mask(
                dop_at_epoch(
                    &source,
                    &sats,
                    Some(&sats),
                    RECEIVER_ECEF_M,
                    0.0,
                    &dop_options,
                ),
                reason,
            );
            assert_invalid_elevation_mask(
                dop_series(
                    &source,
                    &sats,
                    Some(&sats),
                    RECEIVER_ECEF_M,
                    (0.0, 10.0),
                    10,
                    &dop_options,
                ),
                reason,
            );
        }
    }

    fn sat(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite id")
    }

    fn final_los(sat: GnssSatelliteId) -> [f64; 3] {
        let a = std::f64::consts::FRAC_1_SQRT_2;
        match sat.prn {
            1 => [1.0, 0.0, 0.0],
            2 => [a, a, 0.0],
            3 => [a, -a, 0.0],
            4 => [a, 0.0, a],
            _ => [-1.0, 0.0, 0.0],
        }
    }

    fn assert_invalid_receiver<T>(result: Result<T, DopError>) {
        match result {
            Err(DopError::InvalidInput { field, reason }) => {
                assert_eq!(field, "receiver_ecef_m");
                assert_eq!(reason, "not finite");
            }
            Err(other) => panic!("expected invalid receiver input, got {other:?}"),
            Ok(_) => panic!("expected invalid receiver input"),
        }
    }

    fn assert_invalid_elevation_mask<T>(result: Result<T, DopError>, expected_reason: &str) {
        match result {
            Err(DopError::InvalidInput { field, reason }) => {
                assert_eq!(field, "elevation_mask_deg");
                assert_eq!(reason, expected_reason);
            }
            Err(other) => panic!("expected invalid elevation mask input, got {other:?}"),
            Ok(_) => panic!("expected invalid elevation mask input"),
        }
    }

    struct StaticConstellation {
        positions: Vec<(GnssSatelliteId, [f64; 3])>,
    }

    impl ObservableEphemerisSource for StaticConstellation {
        fn observable_state_at_j2000_s(
            &self,
            sat: GnssSatelliteId,
            _t_j2000_s: f64,
        ) -> Result<ObservableState, ObservablesError> {
            let (_, position_ecef_m) = self
                .positions
                .iter()
                .find(|(id, _)| *id == sat)
                .copied()
                .ok_or(ObservablesError::NoEphemeris)?;
            Ok(ObservableState {
                position_ecef_m,
                clock_s: Some(0.0),
            })
        }
    }

    #[test]
    fn dop_at_epoch_and_series_succeed_at_an_on_axis_receiver() {
        use crate::constants::{WGS84_A_M, WGS84_F};

        let b_m = WGS84_A_M * (1.0 - WGS84_F);
        let ids: Vec<_> = (1..=5).map(sat).collect();
        let options = DopOptions {
            light_time: false,
            ..DopOptions::default()
        };
        for sign in [1.0_f64, -1.0_f64] {
            let rx = [0.0, 0.0, sign * b_m];
            let source = StaticConstellation {
                positions: vec![
                    (ids[0], [15_000_000.0, 0.0, sign * (b_m + 15_000_000.0)]),
                    (ids[1], [-15_000_000.0, 0.0, sign * (b_m + 15_000_000.0)]),
                    (ids[2], [0.0, 15_000_000.0, sign * (b_m + 15_000_000.0)]),
                    (ids[3], [0.0, -15_000_000.0, sign * (b_m + 15_000_000.0)]),
                    (
                        ids[4],
                        [5_000_000.0, 5_000_000.0, sign * (b_m + 20_000_000.0)],
                    ),
                ],
            };
            let epoch = dop_at_epoch(&source, &ids, None, rx, 0.0, &options)
                .expect("on-axis dop_at_epoch succeeds");
            assert_eq!(epoch.satellites.len(), 5);
            assert!(epoch.dop.gdop.is_finite() && epoch.dop.gdop > 0.0);
            assert!(epoch.dop.hdop.is_finite() && epoch.dop.hdop > 0.0);
            assert!(epoch.dop.vdop.is_finite() && epoch.dop.vdop > 0.0);

            let los: Vec<_> = source
                .positions
                .iter()
                .map(|(_, p)| {
                    let d = [p[0] - rx[0], p[1] - rx[1], p[2] - rx[2]];
                    let r = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
                    LineOfSight::new(d[0] / r, d[1] / r, d[2] / r)
                })
                .collect();
            let weights = vec![1.0; los.len()];
            let rotated = dop(
                &los,
                &weights,
                Wgs84Geodetic::new(sign * core::f64::consts::FRAC_PI_2, 1.2345, 0.0).unwrap(),
            )
            .expect("arbitrary polar longitude dop");
            assert!((epoch.dop.hdop - rotated.hdop).abs() < 1.0e-12);
            assert!((epoch.dop.vdop - rotated.vdop).abs() < 1.0e-12);

            let series = dop_series(&source, &ids, None, rx, (0.0, 60.0), 60, &options)
                .expect("on-axis dop_series succeeds");
            assert_eq!(series.len(), 2);
        }
    }
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests {
    use super::*;
    use crate::observables::j2000_seconds_from_split;
    use crate::sp3::Sp3;
    use serde_json::Value;

    const APPLICATION_GOLDEN: &str =
        include_str!("../tests/fixtures/sidereon_gnss_application_golden.json");
    const SPP_TRACE: &str = include_str!("../tests/fixtures/spp_trace_L2_tropo.json");

    fn sp3_fixture() -> Sp3 {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/sp3/GRG0MGXFIN_20201760000_01D_15M_ORB.SP3"
        );
        let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("read SP3 fixture {path}: {e}"));
        Sp3::parse(&bytes).expect("parse SP3 fixture")
    }

    fn application_case() -> Value {
        let doc: Value = serde_json::from_str(APPLICATION_GOLDEN).expect("parse golden");
        doc["sp3_application"].clone()
    }

    fn parse_hex_float(s: &str) -> f64 {
        let s = s.strip_prefix("0x").unwrap_or(s);
        let (mantissa, exp_part) = s.split_once('p').expect("hex float exponent");
        let exp: i32 = exp_part.parse().expect("hex float exponent integer");
        let (whole, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let mut value = u64::from_str_radix(whole, 16).expect("hex float whole") as f64;
        let mut scale = 1.0 / 16.0;
        for c in frac.chars() {
            let digit = c.to_digit(16).expect("hex float fraction digit") as f64;
            value += digit * scale;
            scale /= 16.0;
        }
        value * crate::astro::math::powi(2.0, exp)
    }

    fn hexf(value: &Value) -> f64 {
        parse_hex_float(value.as_str().expect("hex float string"))
    }

    fn hex_bits(value: &Value) -> f64 {
        let raw = value.as_str().expect("hex bits string");
        let hex = raw.strip_prefix("0x").unwrap_or(raw);
        f64::from_bits(u64::from_str_radix(hex, 16).expect("hex bits"))
    }

    fn receiver(case: &Value) -> [f64; 3] {
        [
            hexf(&case["receiver_ecef_m"][0]),
            hexf(&case["receiver_ecef_m"][1]),
            hexf(&case["receiver_ecef_m"][2]),
        ]
    }

    fn trace_receiver() -> [f64; 3] {
        let doc: Value = serde_json::from_str(SPP_TRACE).expect("parse SPP trace");
        let truth = &doc["fixture"]["final_solution"]["truth_x"];
        [
            hex_bits(&truth[0]),
            hex_bits(&truth[1]),
            hex_bits(&truth[2]),
        ]
    }

    fn gps_options(mask: f64) -> VisibilityOptions {
        VisibilityOptions {
            elevation_mask_deg: mask,
            systems: Some(BTreeSet::from([GnssSystem::Gps])),
        }
    }

    fn sat(system: GnssSystem, prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(system, prn).expect("valid satellite id")
    }

    fn j2000(jd_whole: f64, jd_fraction: f64) -> f64 {
        j2000_seconds_from_split(jd_whole, jd_fraction).expect("valid split Julian date")
    }

    #[test]
    fn weighted_dop_matches_application_golden_bits() {
        let sp3 = sp3_fixture();
        let case = application_case();
        let rx = receiver(&case);
        let t = j2000(2_459_024.5, 0.5);
        let dop_case = &case["dop_weighted"];
        let satellites = dop_case["satellites"]
            .as_array()
            .expect("satellites")
            .iter()
            .map(|value| {
                let token = value.as_str().expect("satellite token");
                let prn: u8 = token[1..].parse().expect("satellite PRN");
                sat(GnssSystem::Gps, prn)
            })
            .collect::<Vec<_>>();

        let got = dop_at_epoch(
            &sp3,
            sp3.satellites(),
            Some(&satellites),
            rx,
            t,
            &DopOptions {
                visibility: gps_options(10.0),
                weighting: DopWeighting::Elevation,
                light_time: true,
            },
        )
        .expect("weighted DOP");
        assert_eq!(got.satellites, satellites);

        // The application golden rounded each transmission epoch to whole microseconds
        // and used the 4.3.0 SP3 recipe and geodetic conversion. The default prediction
        // keeps every bit of the flight time and forms the RTKLIB `geodist` line of sight
        // and `satazel` angles, which moves each line of sight by under a nanoradian and
        // the DOP by far less than a part in 1e9. Default parsed `Sp3` and unweighted
        // RTKLIB geometry/DOP are pinned bit for bit in `tests/rtklib_sp3_node_oracle.rs`,
        // the prediction in `tests/rtklib_predict_oracle.rs`, and weighted DOP is
        // regression-locked immediately below. Its inverse and DOP scalars are pinned
        // to NumPy in `dop::tests::dop_matches_numpy_netlib_bits`.
        for (label, exact, golden) in [
            ("gdop", got.dop.gdop, hexf(&dop_case["gdop"])),
            ("pdop", got.dop.pdop, hexf(&dop_case["pdop"])),
            ("hdop", got.dop.hdop, hexf(&dop_case["hdop"])),
            ("vdop", got.dop.vdop, hexf(&dop_case["vdop"])),
            ("tdop", got.dop.tdop, hexf(&dop_case["tdop"])),
        ] {
            assert!(
                (exact - golden).abs() <= 1.0e-9 * golden,
                "{label}: default SP3 {exact} against application golden {golden}"
            );
        }
        let got_bits = [
            got.dop.gdop,
            got.dop.pdop,
            got.dop.hdop,
            got.dop.vdop,
            got.dop.tdop,
        ]
        .map(f64::to_bits);
        assert_eq!(
            got_bits,
            [
                0x4017a3e59e5f995c,
                0x4012ae5c34b574a3,
                0x400110f3499997c2,
                0x40109e4bdb1dd41c,
                0x400cf9689d82a2cc,
            ],
            "weighted DOP default SP3 bits: {got_bits:#x?}"
        );
    }

    #[test]
    fn visibility_series_matches_pinned_sampling_counts() {
        let sp3 = sp3_fixture();
        let rx = trace_receiver();
        let window = (
            j2000(2_459_024.5, 0.5),
            j2000(2_459_024.5, 0.5) + crate::constants::SECONDS_PER_HOUR,
        );

        let got = visibility_series(&sp3, sp3.satellites(), rx, window, 300, &gps_options(5.0))
            .expect("valid visibility step");
        let counts: Vec<usize> = got.iter().map(|sample| sample.n_visible).collect();
        assert_eq!(counts, [9, 9, 9, 9, 10, 11, 11, 11, 11, 11, 11, 11, 11]);
        assert_eq!(
            got.iter()
                .map(|sample| sample.step_index)
                .collect::<Vec<_>>(),
            (0..13).collect::<Vec<_>>()
        );
    }

    #[test]
    fn dop_series_matches_pinned_first_sample_bits() {
        let sp3 = sp3_fixture();
        let rx = trace_receiver();
        let window = (
            j2000(2_459_024.5, 0.5),
            j2000(2_459_024.5, 0.5) + crate::constants::SECONDS_PER_HOUR,
        );

        let got = dop_series(
            &sp3,
            sp3.satellites(),
            None,
            rx,
            window,
            300,
            &DopOptions {
                visibility: gps_options(5.0),
                weighting: DopWeighting::Unit,
                light_time: false,
            },
        )
        .expect("valid DOP step");

        assert_eq!(got.len(), 13);
        let first = &got[0];
        assert_eq!(first.step_index, 0);
        assert_eq!(
            first
                .geometry
                .satellites
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>(),
            ["G21", "G16", "G26", "G20", "G27", "G18", "G10", "G08", "G07"]
        );
        let dop = &first.geometry.dop;
        let got_bits = [dop.gdop, dop.pdop, dop.hdop, dop.vdop, dop.tdop].map(f64::to_bits);
        assert_eq!(
            got_bits,
            [
                0x4000c042642e3cb9,
                0x3ffd34cde2c7e3fa,
                0x3ff257e7df346f86,
                0x3ff6ba2ad4e50ed6,
                0x3ff069acbf06750a,
            ],
            "{got_bits:#x?}"
        );
    }

    #[test]
    fn passes_match_pinned_sampled_rise_set_peak_rows() {
        let sp3 = sp3_fixture();
        let rx = trace_receiver();
        let window = (
            j2000(2_459_024.5, 0.0),
            j2000(2_459_024.5, 0.9895833333333334),
        );

        let got = passes(&sp3, sp3.satellites(), rx, window, 900, &gps_options(10.0))
            .expect("valid pass step");
        assert_eq!(got.len(), 51);
        let expected = [
            ("G02", 0, 0, 0, 0x4024d26040469f11),
            ("G05", 0, 10, 0, 0x40513cd3dd1db88d),
            ("G07", 0, 6, 0, 0x4046e04ff1cbbbb6),
            ("G09", 0, 1, 0, 0x402fdced384ce22c),
            ("G13", 0, 19, 8, 0x4054b61de01d1883),
            ("G15", 0, 22, 11, 0x4053483acded109b),
            ("G28", 0, 16, 7, 0x404d9cd4900a6848),
            ("G30", 0, 11, 0, 0x4053eb9157f75172),
        ];
        let got_rows: Vec<_> = got
            .iter()
            .take(expected.len())
            .map(|row| {
                (
                    row.satellite.to_string(),
                    row.rise_step_index,
                    row.set_step_index,
                    row.peak_step_index,
                    row.peak_elevation_deg.to_bits(),
                )
            })
            .collect();
        let want_rows: Vec<_> = expected
            .iter()
            .map(|&(sat, rise, set, peak, bits)| (sat.to_string(), rise, set, peak, bits))
            .collect();
        assert_eq!(got_rows, want_rows, "pass rows: {got_rows:#x?}");
    }

    #[test]
    fn sampled_geometry_rejects_zero_step() {
        let sp3 = sp3_fixture();
        let rx = trace_receiver();
        let window = (
            j2000(2_459_024.5, 0.5),
            j2000(2_459_024.5, 0.5) + crate::constants::SECONDS_PER_HOUR,
        );

        assert_invalid_geometry_field(
            visibility_series(&sp3, sp3.satellites(), rx, window, 0, &gps_options(5.0))
                .unwrap_err(),
            "step_seconds",
            "not positive",
        );
        assert_invalid_geometry_field(
            dop_series(
                &sp3,
                sp3.satellites(),
                None,
                rx,
                window,
                0,
                &DopOptions::default(),
            )
            .unwrap_err(),
            "step_seconds",
            "not positive",
        );
        assert_invalid_geometry_field(
            passes(&sp3, sp3.satellites(), rx, window, 0, &gps_options(10.0)).unwrap_err(),
            "step_seconds",
            "not positive",
        );
    }

    #[test]
    fn sampled_geometry_rejects_non_finite_window_bounds() {
        let sp3 = sp3_fixture();
        let rx = trace_receiver();
        let t = j2000(2_459_024.5, 0.5);
        let cases = [
            ((f64::NAN, t + 300.0), "window_j2000_s.0"),
            ((f64::NEG_INFINITY, t + 300.0), "window_j2000_s.0"),
            ((t, f64::INFINITY), "window_j2000_s.1"),
        ];

        for (window, field) in cases {
            assert_invalid_geometry_field(
                visibility_series(&sp3, sp3.satellites(), rx, window, 300, &gps_options(5.0))
                    .unwrap_err(),
                field,
                "not finite",
            );
            assert_invalid_geometry_field(
                dop_series(
                    &sp3,
                    sp3.satellites(),
                    None,
                    rx,
                    window,
                    300,
                    &DopOptions::default(),
                )
                .unwrap_err(),
                field,
                "not finite",
            );
            assert_invalid_geometry_field(
                passes(&sp3, sp3.satellites(), rx, window, 300, &gps_options(10.0)).unwrap_err(),
                field,
                "not finite",
            );
        }
    }

    fn assert_invalid_geometry_field(
        error: DopError,
        expected: &'static str,
        expected_reason: &'static str,
    ) {
        match error {
            DopError::InvalidInput { field, reason } => {
                assert_eq!(field, expected);
                assert_eq!(reason, expected_reason);
            }
            other => panic!("expected invalid geometry input for {expected}, got {other:?}"),
        }
    }
}
