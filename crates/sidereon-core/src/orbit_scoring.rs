//! Orbit accuracy against a final precise product, by prediction horizon.
//!
//! [`score_orbit`] differences an orbit source against a reference SP3 product
//! issued later (a rapid or final product) and reports the differences per
//! satellite and per constellation as a function of prediction horizon: the
//! time elapsed since the source's prediction origin, the last instant its orbit
//! rests on observations. The source is anything that implements
//! [`OrbitSource`]. Three are provided: a predicted SP3 product such as the
//! predicted half of an ultra-rapid ([`PredictedSp3`]), a broadcast ephemeris
//! ([`BroadcastOrbit`]), and a caller's own trajectory ([`OrbitTrajectory`]).
//!
//! # Orbit frame
//!
//! Each position difference `source - reference` is resolved into radial,
//! transverse and normal components of the reference orbit:
//!
//! - radial `R` along the reference position,
//! - normal `N` along the orbital angular momentum `r x v`,
//! - transverse `T = N x R`, in the orbit plane and within the flight-path
//!   angle of the velocity.
//!
//! This is the frame [`crate::astro::covariance::rtn_to_eci_rotation`] builds,
//! and Orekit's `LOFType.QSW` (`Q = R`, `S = T`, `W = N`). Orekit's
//! `LOFType.TNW` is a different frame: its first axis is the velocity itself and
//! its second axis is `W x T`, so for a circular orbit `T_TNW = T` and
//! `N_TNW = -R`, and for an eccentric orbit the two in-plane axes are rotated
//! from `(R, T)` by the flight-path angle. Along-track and cross-track are other
//! names for `T` and `N` here.
//!
//! With [`TriadVelocity::Inertial`] (the default), [`score_orbit`] evaluates
//! the reference SP3 state with positions-only Hermite interpolation through up
//! to 11 available records per satellite (returning the record position and clock directly at
//! a record epoch), transforms the reference state and position difference from
//! ITRF to GCRF with the IERS 2010 transformation using zero daily EOP
//! corrections (zero dUT1, polar motion, LOD and celestial pole offsets, with
//! the IERS 2010 direct subdaily tidal corrections), and projects onto Orekit's
//! `LOFType.QSW` quaternion frame. [`score_orbit_with_earth_orientation`]
//! evaluates a caller-supplied [`Iers2010EarthOrientationProvider`] instead;
//! [`score_orbit_with_hermite_reference`] accepts an orientation callback and
//! also exposes the Hermite reference on [`TriadVelocity::EarthFixed`].
//!
//! With [`TriadVelocity::EarthFixed`], [`score_orbit`] takes the reference
//! velocity from a centered finite difference over `2 * velocity_half_step_s`
//! (one-sided where only one neighbour exists) and builds the frame from the
//! Earth-fixed velocity as it stands, reproducing
//! [`crate::broadcast_comparison`] bit for bit: radial and the 3D magnitude
//! are the same, and `T` and `N` are rotated about the radial axis by the angle
//! between the two velocities.
//!
//! # Signal-in-space range error
//!
//! The orbit-only and combined signal-in-space range errors follow Montenbruck,
//! Steigenberger and Hauschild (2015, 2018):
//!
//! ```text
//! SISRE(orb) = sqrt( w_R^2 R^2 + w_AC^2 (T^2 + N^2) )
//! SISRE      = sqrt( (w_R R - c dt)^2 + w_AC^2 (T^2 + N^2) )
//! ```
//!
//! with `c dt` the clock difference `source - reference` in meters. The weights
//! are the global averages of the line-of-sight projection for the altitude of
//! the constellation, as tabulated by Montenbruck et al. (2015) and used in the
//! 2018 assessment ([`SisreWeights::montenbruck_2018`]), or caller-supplied.
//! Both errors depend on `T` and `N` only through `T^2 + N^2`, so they are the
//! same for either [`TriadVelocity`].
//!
//! A clock difference between two products carries the offset between their
//! reference clocks, which a receiver clock absorbs. With
//! [`ClockDatum::EpochSystemMedian`] (the default) the median of the clock
//! differences of a constellation's satellites at an epoch is removed from each
//! of them, and an epoch with a single clocked satellite of a constellation has
//! no clock error to report. A source clock that already carries the periodic
//! relativistic term, as a broadcast clock does, is compared with the reference
//! clock plus the same term.
//!
//! # Reference points
//!
//! An SP3 position is the satellite's centre of mass. A broadcast position is
//! the antenna phase centre, up to a few meters nearer the Earth. The comparison applies no antenna offset, so for a
//! broadcast source the radial mean carries that offset;
//! [`OrbitScoreReport::source_reference_point`] states which point the source
//! refers to.
//!
//! # Coverage
//!
//! Every satellite and epoch asked for is accounted for. A pair that is not
//! scored is counted under the reason in [`ScoreCoverage`], or, with
//! [`GapPolicy::Refuse`], returned as the typed error naming the satellite, the
//! epoch and the product. A source in a different time system or coordinate
//! frame than the reference is refused with a typed error.
//!
//! # References
//!
//! - O. Montenbruck, P. Steigenberger, A. Hauschild, "Multi-GNSS signal-in-space
//!   range error assessment - Methodology and results", Advances in Space
//!   Research 61(12), 2018, 3020-3038, doi:10.1016/j.asr.2018.03.041.
//! - O. Montenbruck, P. Steigenberger, A. Hauschild, "Broadcast versus precise
//!   ephemerides: a multi-GNSS perspective", GPS Solutions 19, 2015, 321-333,
//!   doi:10.1007/s10291-014-0390-8.
//! - Orekit 13.1.10 `LOFType.QSW` and `LOFType.TNW`.

use std::borrow::Cow;
use std::collections::BTreeMap;

use crate::astro::constants::earth::WGS84_A_M;
use crate::astro::constants::MU_EARTH;
use crate::astro::frames::iers2010::{
    date::Offset,
    rotation::{orthogonal_matrix_quaternion, Rotation},
    Hermite, Iers2010EarthOrientationProvider,
};
use crate::astro::frames::orientation::EarthOrientation;
use crate::astro::frames::transforms::FrameTransformError;
use crate::astro::math::ad::{ScaledF64, ScaledVec3, Vec3};
use crate::astro::math::vec3::{cross3, dot3, norm3, scale3, sub3, unit3};
use crate::astro::math::wide::{cross, norm_sq, Real, Wide};
use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::ValidityMode;
use crate::constants::{C_M_S, OMEGA_E_DOT_RAD_S};
use crate::ephemeris::{BroadcastEphemeris, Sp3};
use crate::frame_catalog::{self, FrameCatalogError, TerrestrialFrame, TerrestrialPositionM};
use crate::observables::ObservableEphemerisSource;
use crate::sp3::{
    instant_to_j2000_seconds, record_epoch_j2000_seconds, record_epoch_tt,
    sp3_coordinate_label_frame, sp3_decimal_year, sp3_epoch_j2000_seconds,
    Sp3FrameReconciliationOptions, Sp3State, Sp3TimeSystem,
};
use crate::{Error, GnssSatelliteId, GnssSystem};

pub(crate) mod attitude;

// ---------------------------------------------------------------------------
// Difference kernel shared with `broadcast_comparison`.
// ---------------------------------------------------------------------------

/// Combine the neighbour positions into a velocity: a centered difference when
/// both neighbours are available, a one-sided difference (using the epoch position
/// `r0`) when only one is, and `None` when neither is. Pure arithmetic, split out
/// from the evaluation so the operation order can be pinned independently.
pub(crate) fn finite_difference_velocity(
    rp: Option<[f64; 3]>,
    rm: Option<[f64; 3]>,
    r0: [f64; 3],
    half_s: f64,
) -> Option<[f64; 3]> {
    match (rp, rm) {
        (Some(rp), Some(rm)) => Some(scale3(sub3(rp, rm), 1.0 / (2.0 * half_s))),
        (Some(rp), None) => Some(scale3(sub3(rp, r0), 1.0 / half_s)),
        (None, Some(rm)) => Some(scale3(sub3(r0, rm), 1.0 / half_s)),
        (None, None) => None,
    }
}

/// The largest magnitude in `values`, `0.0` for none; a NaN is passed over.
pub(crate) fn largest_magnitude(values: &[f64]) -> f64 {
    values
        .iter()
        .fold(0.0_f64, |largest, x| largest.max(x.abs()))
}

/// The exponent `e` with `2^e <= largest < 2^(e + 1)`, for a positive finite
/// `largest`.
pub(crate) fn binary_exponent(largest: f64) -> Option<i32> {
    (largest.is_finite() && largest > 0.0).then(|| libm::ilogb(largest))
}

/// `v` scaled by the power of two `2^-e` that brings its largest component
/// into `[1, 2)`, with `e`; `None` for a zero or non-finite vector.
///
/// Scaling by a power of two is exact, so a direction formed from the result
/// rounds exactly as the direction of `v` does wherever the squares and
/// products of `v` neither overflow nor underflow, and stays finite where
/// they would. A component more than `2^1022` times smaller than the largest
/// loses low bits to the subnormal range, far below the last place of the
/// direction or the length.
pub(crate) fn exponent_split(v: [f64; 3]) -> Option<([f64; 3], i32)> {
    if !finite3(v) {
        return None;
    }
    let exponent = binary_exponent(largest_magnitude(&v))?;
    Some((v.map(|c| libm::scalbn(c, -exponent)), exponent))
}

/// The vector of [`exponent_split`] without its exponent.
fn exponent_normalized(v: [f64; 3]) -> Option<[f64; 3]> {
    exponent_split(v).map(|(scaled, _)| scaled)
}

/// `|v|` with no overflow or underflow in the squares: [`norm3`] of `v` scaled
/// by a power of two, scaled back. It equals [`norm3`] bit for bit wherever
/// that neither overflows nor underflows.
pub(crate) fn scaled_norm3(v: [f64; 3]) -> f64 {
    match binary_exponent(largest_magnitude(&v)) {
        Some(exponent) => libm::scalbn(norm3(v.map(|c| libm::scalbn(c, -exponent))), exponent),
        None => norm3(v),
    }
}

/// `a b - c d` within about a unit in the last place of the result however
/// far the two products cancel: the rounding error of `c d` is recovered
/// exactly with a fused multiply-add and added back (Kahan). That holds where
/// neither product overflows or underflows.
fn difference_of_products(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cd = c * d;
    let cd_error = libm::fma(-c, d, cd);
    libm::fma(a, b, -cd) + cd_error
}

/// `a b - c d` of four finite factors of any magnitude, as `m` and `e` with
/// `a b - c d = m 2^e` to about a unit in the last place of `m`; `(0.0, 0)`
/// where both products are zero.
///
/// Each factor is scaled by a power of two so that the larger product falls
/// in `[1, 4)` and both products keep their exponents relative to each other,
/// and [`difference_of_products`] of the scaled factors gives `m`. Neither
/// scaled product overflows. The smaller one reaches the subnormal range only
/// where it is more than `2^1020` times smaller than the larger, far below the
/// last place of `m`; and two scaled products that cancel are multiples of
/// `2^-105`, so a difference that is not zero is at least that and `m` never
/// underflows.
fn scaled_difference_of_products(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
    let product_exponent =
        |x: f64, y: f64| (x != 0.0 && y != 0.0).then(|| libm::ilogb(x) + libm::ilogb(y));
    let Some(exponent) = product_exponent(a, b).max(product_exponent(c, d)) else {
        return (0.0, 0);
    };
    let scaled = |x: f64, y: f64| {
        if x == 0.0 || y == 0.0 {
            (0.0, 0.0)
        } else {
            let x_exponent = libm::ilogb(x);
            (
                libm::scalbn(x, -x_exponent),
                libm::scalbn(y, x_exponent - exponent),
            )
        }
    };
    let (a, b) = scaled(a, b);
    let (c, d) = scaled(c, d);
    (difference_of_products(a, b, c, d), exponent)
}

/// `r x v` of two finite vectors as `m` and `e` with `r x v = m 2^e` and the
/// largest component of `m` in `[1, 2)`; `None` where `r x v` is the zero
/// vector, a zero vector or two parallel ones.
///
/// Each component is a [`scaled_difference_of_products`] of the components of
/// `r` and `v` as given, so it is within about a unit in its last place
/// however near parallel the two are and however far their magnitudes, or the
/// magnitudes of their components, spread over the exponent range.
fn scaled_cross(r: [f64; 3], v: [f64; 3]) -> Option<([f64; 3], i32)> {
    let components = [
        scaled_difference_of_products(r[1], v[2], r[2], v[1]),
        scaled_difference_of_products(r[2], v[0], r[0], v[2]),
        scaled_difference_of_products(r[0], v[1], r[1], v[0]),
    ];
    let exponent = components
        .iter()
        .filter(|(m, _)| *m != 0.0)
        .map(|(m, e)| libm::ilogb(*m) + e)
        .max()?;
    Some((
        components.map(|(m, e)| libm::scalbn(m, e - exponent)),
        exponent,
    ))
}

/// The unit normal `(r x v) / |r x v|` of the plane of two vectors; `None`
/// for a zero or non-finite vector, or two parallel ones.
///
/// Where the two are more than 30 degrees from parallel this is the plain
/// cross product of the vectors scaled by powers of two ([`exponent_split`]),
/// whose rounding is a few units in the last place of the result. Nearer to
/// parallel the plain products cancel and the rounding turns the direction,
/// so the normal is then the direction of [`scaled_cross`] of the vectors as
/// given: each component is rounded once, which keeps the normal at right
/// angles to `r` to the last place, and no component underflows or is lost to
/// the scaling however small the angle is.
fn orbit_normal_direction(r: [f64; 3], v: [f64; 3]) -> Option<[f64; 3]> {
    let r_scaled = exponent_normalized(r)?;
    let v_scaled = exponent_normalized(v)?;
    let plain = cross3(r_scaled, v_scaled);
    let normal = if norm3(plain) >= 0.5 * norm3(r_scaled) * norm3(v_scaled) {
        unit3(plain)
    } else {
        unit3(scaled_cross(r, v)?.0)
    }?;
    finite3(normal).then_some(normal)
}

/// The unit orbit normal of `(r, v)` with the sine of the angle between the
/// two; `None` for a zero or non-finite vector, or two parallel ones.
///
/// Both come from [`scaled_cross`], and the sine is
/// `|r x v| / (|r| |v|)` formed from the scaled vectors with the powers of two
/// applied once at the end, so it holds its last places for vectors of any
/// magnitude however near parallel they are. It underflows to zero only
/// below `2^-1074`.
fn orbit_normal(r: [f64; 3], v: [f64; 3]) -> Option<([f64; 3], f64)> {
    let (r_scaled, r_exponent) = exponent_split(r)?;
    let (v_scaled, v_exponent) = exponent_split(v)?;
    let (momentum, momentum_exponent) = scaled_cross(r, v)?;
    let normal = unit3(momentum)?;
    let sine = libm::scalbn(
        norm3(momentum) / (norm3(r_scaled) * norm3(v_scaled)),
        momentum_exponent - r_exponent - v_exponent,
    );
    Some((normal, sine))
}

/// The unit vectors of the orbit frame of `(r, v)`: the radial direction
/// wherever `r` is a non-zero finite vector, and the along-track and
/// cross-track directions where `v` is one too and is not parallel to `r`.
///
/// The radial direction is formed from `r` scaled by a power of two and the
/// cross-track one by [`orbit_normal_direction`], which leaves every rounding
/// of a navigation state as it is and keeps a state of any finite magnitude,
/// or a velocity a hair from the position, from losing its frame.
#[allow(clippy::type_complexity)]
fn orbit_frame(r: [f64; 3], v: [f64; 3]) -> (Option<[f64; 3]>, Option<([f64; 3], [f64; 3])>) {
    let radial_hat = exponent_normalized(r).and_then(unit3);
    let plane = orbit_normal_direction(r, v)
        .zip(radial_hat)
        .map(|(cross_hat, radial_hat)| (cross3(cross_hat, radial_hat), cross_hat));
    (radial_hat, plane)
}

/// Project a difference vector onto the radial/along-track/cross-track triad of
/// the orbit defined by position `r` and velocity `v`. Radial is along `r`,
/// cross-track along the angular momentum `r x v`, along-track completes the
/// right-handed set; an axis `(r, v)` does not define ([`orbit_frame`]) is the
/// zero vector.
///
/// `d` is scaled by a power of two before it is projected and the components
/// are scaled back, so a difference whose length is finite has finite
/// components; for any other the scaling is exact and changes nothing.
pub(crate) fn project_rac(d: [f64; 3], r: [f64; 3], v: [f64; 3]) -> (f64, f64, f64) {
    let (radial_hat, plane) = orbit_frame(r, v);
    let radial_hat = radial_hat.unwrap_or([0.0, 0.0, 0.0]);
    let (along_hat, cross_hat) = plane.unwrap_or(([0.0, 0.0, 0.0], [0.0, 0.0, 0.0]));
    let exponent = binary_exponent(largest_magnitude(&d)).unwrap_or(0);
    let d_scaled = d.map(|c| libm::scalbn(c, -exponent));
    let component = |axis: [f64; 3]| libm::scalbn(dot3(d_scaled, axis), exponent);
    (
        component(radial_hat),
        component(along_hat),
        component(cross_hat),
    )
}

/// One source-minus-reference difference: the position difference resolved on
/// the reference triad, its magnitude, and the clock difference in meters where
/// both clocks exist.
#[derive(Debug, Clone, Copy)]
pub(crate) struct OrbitDifference {
    pub(crate) orbit_3d: f64,
    pub(crate) radial: f64,
    pub(crate) along: f64,
    pub(crate) cross: f64,
    pub(crate) clock_m: Option<f64>,
}

/// Difference a source state against a reference state on the triad of the
/// reference position and `triad_velocity`.
pub(crate) fn orbit_difference(
    source_position_m: [f64; 3],
    source_clock_s: Option<f64>,
    reference_position_m: [f64; 3],
    reference_clock_s: Option<f64>,
    triad_velocity_m_s: [f64; 3],
) -> OrbitDifference {
    let d = sub3(source_position_m, reference_position_m);
    let (radial, along, cross) = project_rac(d, reference_position_m, triad_velocity_m_s);

    let clock_m = match (source_clock_s, reference_clock_s) {
        (Some(sc), Some(rc)) => Some((sc - rc) * C_M_S),
        _ => None,
    };

    OrbitDifference {
        orbit_3d: scaled_norm3(d),
        radial,
        along,
        cross,
        clock_m,
    }
}

/// Reference position and clock of `sat` at `t_j2000_s`, seconds since J2000 in
/// the reference product's time scale.
///
/// With `with_relativity` the clock carries the relativistic term RTKLIB
/// `peph2pos` applies to a precise clock, for comparison with a source clock that
/// carries its own; without the term (within 1 ms of the end of coverage) the
/// epoch then has no reference clock.
pub(crate) fn reference_state_at(
    reference: &Sp3,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
    with_relativity: bool,
) -> Result<([f64; 3], Option<f64>), Error> {
    let state = reference.position_at_j2000_seconds(sat, t_j2000_s)?;
    let clock_s = if with_relativity {
        state.clock_s.and_then(|clock_s| {
            match ObservableEphemerisSource::clock_relativity_s(reference, sat, t_j2000_s) {
                crate::spp::ClockRelativity::Term(term_s) => Some(clock_s + term_s),
                crate::spp::ClockRelativity::NotApplicable => Some(clock_s),
                crate::spp::ClockRelativity::Unavailable => None,
            }
        })
    } else {
        state.clock_s
    };
    Ok((state.position.as_array(), clock_s))
}

/// Reference position only, or `None` where the product serves none.
pub(crate) fn reference_position_at(
    reference: &Sp3,
    sat: GnssSatelliteId,
    t_j2000_s: f64,
) -> Option<[f64; 3]> {
    reference
        .position_at_j2000_seconds(sat, t_j2000_s)
        .ok()
        .map(|state| state.position.as_array())
}

/// Root-mean-square over a non-empty slice, folding left from `0.0`.
///
/// The values are scaled by the power of two of the largest magnitude before
/// they are squared and the result is scaled back, so a series whose squares
/// overflow or underflow keeps its RMS; elsewhere the scaling is exact and
/// the result is that of the plain fold bit for bit.
pub(crate) fn rms(values: &[f64]) -> f64 {
    let exponent = binary_exponent(largest_magnitude(values)).unwrap_or(0);
    let sum_sq = values.iter().fold(0.0, |acc, &x| {
        let scaled = libm::scalbn(x, -exponent);
        acc + scaled * scaled
    });
    libm::scalbn((sum_sq / values.len() as f64).sqrt(), exponent)
}

/// Mean over a non-empty slice, folding left from `0.0` with the same
/// power-of-two scaling as [`rms`].
fn mean(values: &[f64]) -> f64 {
    let exponent = binary_exponent(largest_magnitude(values)).unwrap_or(0);
    let sum = values
        .iter()
        .fold(0.0, |acc, &x| acc + libm::scalbn(x, -exponent));
    libm::scalbn(sum / values.len() as f64, exponent)
}

/// Maximum absolute value over a non-empty slice.
pub(crate) fn max_abs(values: &[f64]) -> f64 {
    values
        .iter()
        .map(|v| v.abs())
        .reduce(f64::max)
        .expect("max_abs requires a non-empty slice")
}

/// Median of a slice (`None` if empty); even counts average the two middles.
pub(crate) fn median(values: &[f64]) -> Option<f64> {
    let mut sorted = values.to_vec();
    crate::astro::math::robust::median_sorting_in_place(&mut sorted)
}

/// Per-epoch median of `(epoch_index, value)` entries: `None` for an epoch with
/// fewer than `min_count` entries.
pub(crate) fn median_by_epoch(
    entries: impl IntoIterator<Item = (usize, f64)>,
    n_epochs: usize,
    min_count: usize,
) -> Vec<Option<f64>> {
    let mut buckets: Vec<Vec<f64>> = vec![Vec::new(); n_epochs];
    for (epoch_index, value) in entries {
        buckets[epoch_index].push(value);
    }
    buckets
        .iter()
        .map(|values| {
            if values.len() < min_count {
                None
            } else {
                median(values)
            }
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// Which of the two compared products a finding concerns.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScoredProduct {
    /// The orbit source being scored.
    Source,
    /// The reference SP3 product.
    Reference,
}

impl core::fmt::Display for ScoredProduct {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            ScoredProduct::Source => "orbit source",
            ScoredProduct::Reference => "reference product",
        })
    }
}

/// Why an orbit could not be scored.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[non_exhaustive]
pub enum OrbitScoreError {
    /// An argument is non-finite or outside its domain.
    #[error("invalid orbit scoring {field}: {reason}")]
    InvalidInput {
        /// The rejected argument.
        field: &'static str,
        /// Why it was rejected.
        reason: &'static str,
    },
    /// The orbit source and the reference product are in different time systems.
    #[error(
        "orbit source time system {} does not match reference time system {}",
        .orbit_source.abbrev(),
        .reference.abbrev()
    )]
    TimeSystemMismatch {
        /// Time scale of the orbit source.
        orbit_source: TimeScale,
        /// Time scale of the reference product.
        reference: TimeScale,
    },
    /// The orbit source and the reference product are read on the same time
    /// axis but state different SP3 time systems, such as an `IRN` product
    /// against a `GPS` one.
    #[error(
        "orbit source time system {} does not match reference time system {}",
        .orbit_source.label(),
        .reference.label()
    )]
    TimeSystemLabelMismatch {
        /// SP3 time system of the orbit source.
        orbit_source: Sp3TimeSystem,
        /// SP3 time system of the reference product.
        reference: Sp3TimeSystem,
    },
    /// An instant is tagged with a time scale other than the one it is read in.
    #[error(
        "{field} is in {}, expected {}",
        .found.abbrev(),
        .expected.abbrev()
    )]
    InstantTimeSystemMismatch {
        /// The instant: `"epochs"`, `"cutoff"`, `"prediction_origin"` or
        /// `"samples"`.
        field: &'static str,
        /// Index of the instant in its list, zero for a single instant.
        index: usize,
        /// Time scale the instant is tagged with.
        found: TimeScale,
        /// Time scale it has to be in.
        expected: TimeScale,
    },
    /// The orbit source and the reference product state different coordinate
    /// frames, and the frame options name no way to reconcile them.
    #[error("orbit source frame {orbit_source:?} does not match reference frame {reference:?}")]
    FrameMismatch {
        /// Frame label of the orbit source.
        orbit_source: String,
        /// Frame label of the reference product.
        reference: String,
    },
    /// A catalog transformation between the two frames failed.
    #[error("frame transformation failed: {0}")]
    FrameTransform(FrameCatalogError),
    /// Earth orientation or transformation of the reference state failed.
    #[error("Earth orientation failed: {0}")]
    EarthOrientation(FrameTransformError),
    /// A requested satellite has no data at all in one of the products.
    #[error("satellite {satellite} is not in the {product}")]
    MissingSatellite {
        /// The product that lacks the satellite.
        product: ScoredProduct,
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// One of the products has no state for a satellite at an epoch.
    #[error("the {product} has no state for {satellite} at epoch {epoch_index}: {error}")]
    MissingEpoch {
        /// The product that lacks the state.
        product: ScoredProduct,
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the evaluation epochs.
        epoch_index: usize,
        /// What the product reported.
        error: Error,
    },
    /// The orbit source states no prediction origin for a satellite.
    #[error("the orbit source has no prediction origin for satellite {satellite}")]
    NoPredictionOrigin {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// The published weight table has no row for a satellite's constellation and
    /// orbit regime.
    #[error("no published SISRE weights for satellite {satellite} in a {regime} orbit")]
    NoSisreWeights {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// The orbit regime found for it.
        regime: OrbitRegime,
    },
    /// The reference state of a satellite is not a bound orbit, so it has no
    /// orbit regime.
    #[error("the reference state of satellite {satellite} gives no orbit regime")]
    UndeterminedOrbitRegime {
        /// The satellite.
        satellite: GnssSatelliteId,
    },
    /// An orbit source returned a non-finite position or clock.
    #[error("the orbit source state of {satellite} at epoch {epoch_index} is not finite")]
    NonFiniteSourceState {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the evaluation epochs.
        epoch_index: usize,
    },
    /// The reference position and velocity of a satellite define no orbit frame
    /// (a zero position, or a velocity parallel to it).
    #[error("the reference state of {satellite} at epoch {epoch_index} defines no orbit frame")]
    DegenerateReferenceState {
        /// The satellite.
        satellite: GnssSatelliteId,
        /// Index of the epoch in the evaluation epochs.
        epoch_index: usize,
    },
    /// A difference or a statistic overflowed.
    #[error("an orbit difference of {satellite} is not finite")]
    NonFiniteResult {
        /// The satellite whose differences overflowed.
        satellite: GnssSatelliteId,
    },
}

fn invalid_input(field: &'static str, reason: &'static str) -> OrbitScoreError {
    OrbitScoreError::InvalidInput { field, reason }
}

pub(crate) fn finite3(v: [f64; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

// ---------------------------------------------------------------------------
// Orbit frame.
// ---------------------------------------------------------------------------

/// The velocity the radial/transverse/normal frame is built from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TriadVelocity {
    /// Build the orbital frame in GCRF using Orekit's `LOFType.QSW` rotation
    /// and the derivative of an 11-record positions-only SP3 Hermite
    /// interpolant. [`score_orbit`] transforms the reference state and position
    /// difference with the IERS 2010 transformation using zero daily EOP
    /// corrections (zero dUT1, polar motion, LOD and celestial pole offsets,
    /// with the direct subdaily tidal corrections).
    /// [`score_orbit_with_earth_orientation`] evaluates a caller-supplied
    /// [`Iers2010EarthOrientationProvider`], and
    /// [`score_orbit_with_hermite_reference`] accepts an orientation callback.
    #[default]
    Inertial,
    /// The Earth-fixed velocity as the reference product gives it. `T` and `N`
    /// are then aligned with the ground track, not the orbit plane. In
    /// [`score_orbit`] and [`score_orbit_with_earth_orientation`] this uses the
    /// finite difference governed by [`OrbitScoreOptions::velocity_half_step_s`],
    /// matching [`crate::broadcast_comparison`] bit for bit.
    EarthFixed,
}

/// A position difference resolved on the orbit frame, meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RtnComponents {
    /// Component along the position vector.
    pub radial_m: f64,
    /// Component along `N x R`, in the orbit plane (along-track).
    pub transverse_m: f64,
    /// Component along the angular momentum `r x v` (cross-track).
    pub normal_m: f64,
}

/// Resolve `difference_m` on the radial/transverse/normal frame of the orbit
/// state `(position_m, velocity_m_s)`.
///
/// The three vectors are in one frame. For the orbital frame the velocity is the
/// inertial one; [`inertial_velocity_from_earth_fixed`] forms it from an
/// Earth-fixed state. The projection matches Orekit's `LOFType.QSW` on
/// the tested states.
///
/// The frame depends only on the directions of the position and velocity.
/// Extreme inputs use rescaling or a scaled projection when needed.
///
/// Errors with [`OrbitScoreError::InvalidInput`] for a non-finite input, a zero
/// position, a zero velocity or one parallel to the position, or a result that
/// overflows.
pub fn rtn_components(
    difference_m: [f64; 3],
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
) -> Result<RtnComponents, OrbitScoreError> {
    if !finite3(difference_m) {
        return Err(invalid_input("difference_m", "not finite"));
    }
    if !finite3(position_m) {
        return Err(invalid_input("position_m", "not finite"));
    }
    if !finite3(velocity_m_s) {
        return Err(invalid_input("velocity_m_s", "not finite"));
    }
    if !triad_is_defined(position_m, velocity_m_s) {
        return Err(invalid_input(
            "position_m",
            "zero, or parallel to the velocity",
        ));
    }
    let [radial_m, transverse_m, normal_m] =
        local_orbital_components(difference_m, position_m, velocity_m_s, false);
    if !(radial_m.is_finite() && transverse_m.is_finite() && normal_m.is_finite()) {
        return Err(invalid_input("difference_m", "components overflow"));
    }
    Ok(RtnComponents {
        radial_m,
        transverse_m,
        normal_m,
    })
}

/// Return the tangential, normal, and momentum components in metres, in
/// `[T, N, W]` order.
///
/// The tangential axis follows velocity, the third axis follows orbital
/// angular momentum, and the second axis completes the right-handed triad.
/// The projection matches Orekit's `LOFType.TNW` on the tested states and
/// uses rescaling or a scaled projection for extreme inputs.
/// Invalid states and overflowing components have the same error behavior as
/// [`rtn_components`].
pub fn tnw_components(
    difference_m: [f64; 3],
    position_m: [f64; 3],
    velocity_m_s: [f64; 3],
) -> Result<[f64; 3], OrbitScoreError> {
    if !finite3(difference_m) || !finite3(position_m) || !finite3(velocity_m_s) {
        return Err(invalid_input("state or difference", "not finite"));
    }
    if !triad_is_defined(position_m, velocity_m_s) {
        return Err(invalid_input(
            "position_m",
            "zero, or parallel to the velocity",
        ));
    }
    let components = local_orbital_components(difference_m, position_m, velocity_m_s, true);
    if !finite3(components) {
        return Err(invalid_input("difference_m", "components overflow"));
    }
    Ok(components)
}

fn local_orbital_components(d: [f64; 3], r: [f64; 3], v: [f64; 3], tnw: bool) -> [f64; 3] {
    let Some(rotation) = local_orbital_rotation(r, v, tnw) else {
        return recovered_orbital_components(d, r, v, tnw).unwrap_or([f64::NAN; 3]);
    };
    let components = rotation.apply(d);
    if finite3(components) {
        return components;
    }
    // Scale the orbit normal independently of the position and velocity.
    if tnw {
        let (t, n, w) = project_rac(d, v, r);
        [t, -n, -w]
    } else {
        let (r, t, n) = project_rac(d, r, v);
        [r, t, n]
    }
}

fn local_orbital_rotation(r: [f64; 3], v: [f64; 3], tnw: bool) -> Option<Rotation> {
    local_orbital_rotation_with(r, v, tnw, cross, reference_frame_unit)
}

/// Orekit's `LOFType.QSW.rotationFromInertial` in binary64: `None` where an
/// axis of Hipparchus' two-pair rotation has a zero or non-finite squared
/// norm, so that Hipparchus throws or carries a non-finite intermediate.
pub(crate) fn qsw_reference_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    local_orbital_rotation(r, v, false)
}

/// The `LOFType.QSW` rotation from inertial axes of a finite state; `None`
/// where `r` is zero or `r x v` is the zero vector.
///
/// This is [`qsw_reference_rotation`] wherever that completes. Elsewhere it is
/// [`qsw_unbounded_rotation`], the same construction with an unbounded
/// exponent, and where that meets a zero axis too (Hipparchus' compensated
/// cross product cancelling to zero), the extended-exponent rotation of
/// [`recovered_orbital_axes`].
pub(crate) fn qsw_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    if !triad_is_defined(r, v) {
        return None;
    }
    qsw_reference_rotation(r, v)
        .or_else(|| qsw_unbounded_rotation(r, v))
        .or_else(|| {
            let axes = recovered_orbital_axes(r, v, false)?;
            let q = recovered_orbital_quaternion(axes.map(unit_scaled_axis)).map(ScaledF64::to_f64);
            q.iter()
                .all(|c| c.is_finite())
                .then(|| Rotation::from_components(q))
        })
}

/// [`qsw_reference_rotation`] evaluated in [`Wide`] arithmetic: Hipparchus'
/// operations, in Hipparchus' order, each rounded to 53 bits without overflow
/// or underflow, and the quaternion rounded once to binary64. It equals the
/// binary64 rotation wherever every binary64 intermediate is zero or normal,
/// and it is unchanged by scaling `r` and `v` by powers of two. `None` where an
/// axis is zero.
pub(crate) fn qsw_unbounded_rotation(r: [f64; 3], v: [f64; 3]) -> Option<Rotation> {
    let unit = |axis: [Wide; 3]| {
        // `Vector3D.normalize`: `scalarMultiply(1 / getNorm())`.
        let norm_sq = norm_sq(axis);
        (!norm_sq.is_zero()).then(|| {
            let inverse = Wide::from(1.0) / norm_sq.sqrt();
            axis.map(|c| inverse * c)
        })
    };
    local_orbital_rotation_with(r.map(Wide::from), v.map(Wide::from), false, cross, unit)
}

fn reference_frame_unit(axis: [f64; 3]) -> Option<[f64; 3]> {
    let [x, y, z] = axis;
    let axis = Vec3::new(x, y, z);
    let norm_sq = axis.norm_sq();
    (norm_sq > 0.0 && norm_sq.is_finite())
        .then(|| axis.normalize())
        .flatten()
        .map(|unit| [unit.x, unit.y, unit.z])
}

/// Hipparchus `Rotation(u1, u2, PLUS_I, PLUS_K)` with `u1` the position (QSW)
/// or the velocity (TNW) and `u2` the momentum `r x v`, in binary64 or
/// [`Wide`] arithmetic, with the given cross product and normalization.
fn local_orbital_rotation_with<T: Real>(
    r: [T; 3],
    v: [T; 3],
    tnw: bool,
    mut cross: impl FnMut([T; 3], [T; 3]) -> [T; 3],
    mut unit: impl FnMut([T; 3]) -> Option<[T; 3]>,
) -> Option<Rotation> {
    let momentum = cross(r, v);
    let mut axes = |first: [T; 3], second| -> Option<[[T; 3]; 3]> {
        let third = unit(cross(first, second))?;
        let second = unit(cross(third, first))?;
        let first = unit(first)?;
        Some([first, second, third])
    };
    let (zero, one) = (T::from(0.0), T::from(1.0));
    let source = axes(if tnw { v } else { r }, momentum)?;
    let target = axes([one, zero, zero], [zero, zero, one])?;
    let matrix = std::array::from_fn(|i| {
        std::array::from_fn(|j| {
            T::linear_combination_3(
                source[0][j],
                target[0][i],
                source[1][j],
                target[1][i],
                source[2][j],
                target[2][i],
            )
        })
    });
    let q = orthogonal_matrix_quaternion(matrix).map(T::to_f64);
    q.iter()
        .all(|c| c.is_finite())
        .then(|| Rotation::from_components(q))
}

/// Whether the rotation is recovered or its binary64 frame has normal intermediates.
#[cfg(any(feature = "orbit-scoring-fuzz", test))]
#[doc(hidden)]
pub fn rtn_length_check_applies(r: [f64; 3], v: [f64; 3]) -> bool {
    use std::cell::Cell;

    fn least_bit_exponent(x: f64) -> i32 {
        let bits = x.to_bits();
        let field = ((bits >> 52) & 0x7ff) as i32;
        let significand = (bits & ((1_u64 << 52) - 1)) | (u64::from(field != 0) << 52);
        field.max(1) - 1075 + significand.trailing_zeros() as i32
    }

    let normal = |x: f64| x == 0.0 || x.is_normal();
    let clean = Cell::new(r.into_iter().chain(v).all(normal));
    let certified_cross = |a: [f64; 3], b: [f64; 3]| {
        // The compensated cross product also uses the low parts of each
        // product. Certify their range using the smallest possible nonzero
        // term, including in a cancellation.
        for (i, j) in [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)] {
            let (a, b) = (a[i], b[j]);
            if a != 0.0
                && b != 0.0
                && (least_bit_exponent(a) + least_bit_exponent(b) < -1022 || !(a * b).is_finite())
            {
                clean.set(false);
            }
        }
        let result = cross(a, b);
        clean.set(clean.get() && result.into_iter().all(normal));
        result
    };
    let certified_unit = |axis: [f64; 3]| {
        let result = reference_frame_unit(axis)?;
        clean.set(
            clean.get()
                && axis.into_iter().all(|c| c == 0.0 || (c * c).is_normal())
                && axis
                    .into_iter()
                    .zip(result)
                    // A matrix entry can be halved twice in the quaternion formula.
                    .all(|(a, b)| a == 0.0 || (b.is_normal() && least_bit_exponent(b) >= -1020)),
        );
        Some(result)
    };
    local_orbital_rotation_with(r, v, false, certified_cross, certified_unit).is_none()
        || clean.get()
}

/// Form the reference rotation's basis in extended-exponent arithmetic.
/// The momentum and the two in-plane axes each retain their own exponents.
fn recovered_orbital_axes(
    r: [f64; 3],
    v: [f64; 3],
    tnw: bool,
) -> Option<[(ScaledVec3, ScaledF64); 3]> {
    let scaled = |[x, y, z]: [f64; 3]| ScaledVec3::from_vec3(Vec3::new(x, y, z));
    let r = scaled(r);
    let v = scaled(v);
    let first = if tnw { v } else { r };
    let with_norm = |axis: ScaledVec3| {
        let norm_sq = axis
            .x
            .mul(axis.x)
            .add(axis.y.mul(axis.y))
            .add(axis.z.mul(axis.z));
        (!norm_sq.is_zero()).then(|| (axis, norm_sq.sqrt()))
    };
    let transverse = with_norm(r.cross(v).cross(first))?;
    let normal = with_norm(first.cross(unit_scaled_axis(transverse)))?;
    Some([with_norm(first)?, transverse, normal])
}

fn unit_scaled_axis((axis, norm): (ScaledVec3, ScaledF64)) -> ScaledVec3 {
    axis.scalar_mul(ScaledF64::from_f64(1.0).div(norm))
}

fn project_scaled_axis(axis: ScaledVec3, difference: ScaledVec3) -> ScaledF64 {
    // Scale the largest coordinate to one and divide by the norm after the
    // dot product. Equal-magnitude coordinates then share an exact scale.
    let largest = [axis.x, axis.y, axis.z]
        .into_iter()
        .filter(|c| !c.is_zero())
        .max_by(|a, b| a.e.cmp(&b.e).then_with(|| a.m.abs().total_cmp(&b.m.abs())))
        .expect("nonzero recovered axis");
    let axis = axis.scalar_div(scaled_magnitude(largest));
    axis.dot(difference).div(axis.dot(axis).sqrt())
}

fn scaled_magnitude(c: ScaledF64) -> ScaledF64 {
    ScaledF64 {
        m: c.m.abs(),
        e: c.e,
    }
}

fn recovered_orbital_quaternion([x, y, z]: [ScaledVec3; 3]) -> [ScaledF64; 4] {
    let one = ScaledF64::from_f64(1.0);
    let half = ScaledF64::from_f64(0.5);
    let quarter = ScaledF64::from_f64(0.25);
    let threshold = ScaledF64::from_f64(-0.19);
    let trace = x.x.add(y.y).add(z.z);
    let a = |trace: ScaledF64| half.mul(trace.add(one).sqrt());
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            q,
            s.mul(y.z.sub(z.y)),
            s.mul(z.x.sub(x.z)),
            s.mul(x.y.sub(y.x)),
        ];
    }
    let trace = x.x.sub(y.y).sub(z.z);
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            s.mul(y.z.sub(z.y)),
            q,
            s.mul(x.y.add(y.x)),
            s.mul(x.z.add(z.x)),
        ];
    }
    let trace = y.y.sub(x.x).sub(z.z);
    if trace.sub(threshold).m > 0.0 {
        let q = a(trace);
        let s = quarter.div(q);
        return [
            s.mul(z.x.sub(x.z)),
            s.mul(x.y.add(y.x)),
            q,
            s.mul(y.z.add(z.y)),
        ];
    }
    let q = a(z.z.sub(x.x).sub(y.y));
    let s = quarter.div(q);
    [
        s.mul(x.y.sub(y.x)),
        s.mul(x.z.add(z.x)),
        s.mul(y.z.add(z.y)),
        q,
    ]
}

fn recovered_orbital_components(
    d: [f64; 3],
    r: [f64; 3],
    v: [f64; 3],
    tnw: bool,
) -> Option<[f64; 3]> {
    let axes = recovered_orbital_axes(r, v, tnw)?;
    let [x, y, z] = d.map(ScaledF64::from_f64);
    let difference = ScaledVec3 { x, y, z };
    let projected = axes.map(|(axis, _)| project_scaled_axis(axis, difference));
    let [a, b, c, e] = recovered_orbital_quaternion(axes.map(unit_scaled_axis));
    let s = b.mul(x).add(c.mul(y)).add(e.mul(z));
    let two = ScaledF64::from_f64(2.0);
    let rotated = [
        two.mul(a.mul(x.mul(a).sub(c.mul(z).sub(e.mul(y)))).add(s.mul(b)))
            .sub(x),
        two.mul(a.mul(y.mul(a).sub(e.mul(x).sub(b.mul(z)))).add(s.mul(c)))
            .sub(y),
        two.mul(a.mul(z.mul(a).sub(b.mul(y).sub(c.mul(x)))).add(s.mul(e)))
            .sub(z),
    ];
    // The quaternion formula can cancel large terms when an axis is nearly
    // aligned with a coordinate direction. Use the axis projections if that
    // cancellation or a subnormal difference limits component accuracy.
    let tolerance = ScaledF64::from_f64(16.0 * f64::EPSILON);
    let roundoff_only = rotated.into_iter().zip(projected).all(|(a, b)| {
        scaled_magnitude(a.sub(b))
            .sub(tolerance.mul(scaled_magnitude(b)))
            .m
            <= 0.0
    });
    if roundoff_only && !d.iter().any(|c| c.is_subnormal()) {
        let components = rotated.map(ScaledF64::to_f64);
        if finite3(components) {
            return Some(components);
        }
    }
    Some(projected.map(ScaledF64::to_f64))
}

/// Whether `(r, v)` has a radial direction and an orbit normal, as
/// [`project_rac`] forms them.
pub(crate) fn triad_is_defined(r: [f64; 3], v: [f64; 3]) -> bool {
    orbit_frame(r, v).1.is_some()
}

/// The inertial velocity of an Earth-fixed state, in the Earth-fixed axes at
/// that instant: `v + omega x r` with `omega` the nominal Earth rotation rate
/// about the Earth-fixed z-axis ([`crate::constants::OMEGA_E_DOT_RAD_S`]).
///
/// Polar motion (the rotation axis is within about 3e-6 rad of the Earth-fixed
/// z-axis) and the excess length of day (parts in 1e8 of the rate) are not
/// modelled.
///
/// Errors with [`OrbitScoreError::InvalidInput`] for a non-finite input or a
/// result that overflows.
pub fn inertial_velocity_from_earth_fixed(
    position_ecef_m: [f64; 3],
    velocity_ecef_m_s: [f64; 3],
) -> Result<[f64; 3], OrbitScoreError> {
    if !finite3(position_ecef_m) {
        return Err(invalid_input("position_ecef_m", "not finite"));
    }
    if !finite3(velocity_ecef_m_s) {
        return Err(invalid_input("velocity_ecef_m_s", "not finite"));
    }
    let velocity = add_earth_rotation(position_ecef_m, velocity_ecef_m_s);
    if !finite3(velocity) {
        return Err(invalid_input(
            "velocity_ecef_m_s",
            "inertial velocity overflows",
        ));
    }
    Ok(velocity)
}

/// `v + omega x r` about the Earth-fixed z-axis, unchecked.
pub(crate) fn add_earth_rotation(
    position_ecef_m: [f64; 3],
    velocity_ecef_m_s: [f64; 3],
) -> [f64; 3] {
    [
        velocity_ecef_m_s[0] - OMEGA_E_DOT_RAD_S * position_ecef_m[1],
        velocity_ecef_m_s[1] + OMEGA_E_DOT_RAD_S * position_ecef_m[0],
        velocity_ecef_m_s[2],
    ]
}

// ---------------------------------------------------------------------------
// SISRE weights.
// ---------------------------------------------------------------------------

/// Orbit regime of a navigation satellite, as far as the SISRE weights
/// distinguish it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitRegime {
    /// Medium Earth orbit.
    Meo,
    /// Inclined geosynchronous orbit.
    Igso,
    /// Geostationary orbit.
    Geo,
}

impl core::fmt::Display for OrbitRegime {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            OrbitRegime::Meo => "MEO",
            OrbitRegime::Igso => "IGSO",
            OrbitRegime::Geo => "GEO",
        })
    }
}

/// Semi-major axis above which an orbit is geosynchronous for the weight table,
/// meters: between the highest navigation MEO (Galileo, 29 600 km) and the
/// geosynchronous radius (42 164 km).
const GEOSYNCHRONOUS_MIN_SEMI_MAJOR_AXIS_M: f64 = 35_000_000.0;

/// Cosine of the inclination below which a geosynchronous orbit is
/// geostationary for the weight table: 15 degrees, between the few degrees the
/// geostationary navigation satellites reach and the 27 degrees and more of the
/// inclined ones.
const GEOSTATIONARY_MIN_COS_INCLINATION: f64 = 0.965_925_826_289_068_3;

impl OrbitRegime {
    /// The regime of the orbit through an inertial state, from its semi-major
    /// axis (vis-viva) and its inclination to the Earth-fixed z-axis.
    ///
    /// `None` for a state that is not an orbit about the Earth: a zero or
    /// non-finite position, a zero velocity or one along the position (no
    /// angular momentum, so no orbit plane), a state that is not bound, or a
    /// bound one whose perigee is below the Earth's equatorial radius, which
    /// meets the Earth before it completes a revolution.
    ///
    /// A state of any finite magnitude is classified by these rules: the
    /// radius, speed, semi-major axis and perigee are formed from the vectors
    /// scaled by powers of two, so none of them overflows or underflows on the
    /// way, and a semi-major axis or perigee beyond the largest `f64` compares
    /// as the infinity it rounds to.
    pub fn from_inertial_state(
        position_m: [f64; 3],
        inertial_velocity_m_s: [f64; 3],
    ) -> Option<Self> {
        let mu_m3_s2 = MU_EARTH * 1.0e9;
        let (normal, sine) = orbit_normal(position_m, inertial_velocity_m_s)?;
        let (position, position_exponent) = exponent_split(position_m)?;
        let (velocity, velocity_exponent) = exponent_split(inertial_velocity_m_s)?;
        let radius = norm3(position);
        let speed = norm3(velocity);
        // `nu = r v^2 / mu`: vis-viva gives `a = r / (2 - nu)`, and the
        // semi-latus rectum is `p = a nu (2 - nu) sin^2(angle of r and v)`.
        let nu = libm::scalbn(
            radius / mu_m3_s2 * speed * speed,
            position_exponent + 2 * velocity_exponent,
        );
        if !(nu.is_finite() && nu < 2.0) {
            return None;
        }
        let semi_major_axis_m = libm::scalbn(radius / (2.0 - nu), position_exponent);
        // The perigee `a (1 - e)` is `p / (1 + e)`, so `r nu sin^2 / (1 + e)`:
        // no `1 - e` to cancel on a very eccentric orbit, and a factor of `r`
        // that is at most one, since the perigee is no farther than `r`.
        let eccentricity = (1.0 - nu * (2.0 - nu) * sine * sine).max(0.0).sqrt();
        let perigee_m = libm::scalbn(
            radius * (nu * sine * sine / (1.0 + eccentricity)),
            position_exponent,
        );
        if perigee_m.is_nan() || perigee_m < WGS84_A_M {
            return None;
        }
        if semi_major_axis_m < GEOSYNCHRONOUS_MIN_SEMI_MAJOR_AXIS_M {
            Some(OrbitRegime::Meo)
        } else if normal[2] >= GEOSTATIONARY_MIN_COS_INCLINATION {
            Some(OrbitRegime::Geo)
        } else {
            Some(OrbitRegime::Igso)
        }
    }
}

/// Weights of the signal-in-space range error: the global-average projections
/// of a radial and of an along-track or cross-track orbit error on the line of
/// sight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SisreWeights {
    radial: f64,
    transverse_normal_squared: f64,
}

impl SisreWeights {
    /// Weights from the radial factor `w_R` and the squared along-track and
    /// cross-track factor `w_AC^2`.
    ///
    /// Both are projections, so each has to be finite and within `0..=1`.
    pub fn new(radial: f64, transverse_normal_squared: f64) -> Result<Self, OrbitScoreError> {
        if !(radial.is_finite() && (0.0..=1.0).contains(&radial)) {
            return Err(invalid_input("sisre_weights.radial", "not within 0..=1"));
        }
        if !(transverse_normal_squared.is_finite()
            && (0.0..=1.0).contains(&transverse_normal_squared))
        {
            return Err(invalid_input(
                "sisre_weights.transverse_normal_squared",
                "not within 0..=1",
            ));
        }
        Ok(Self {
            radial,
            transverse_normal_squared,
        })
    }

    /// The radial weight `w_R`.
    pub fn radial(&self) -> f64 {
        self.radial
    }

    /// The squared along-track and cross-track weight `w_AC^2`.
    pub fn transverse_normal_squared(&self) -> f64 {
        self.transverse_normal_squared
    }

    /// The global-average weights tabulated by Montenbruck, Steigenberger and
    /// Hauschild (2015) and used in their 2018 assessment, for a constellation
    /// and orbit regime; `None` where there is no row.
    ///
    /// | Constellation | Regime | `w_R` | `w_AC^2` |
    /// |---|---|---|---|
    /// | GPS | MEO | 0.98 | 1/49 |
    /// | GLONASS | MEO | 0.98 | 1/45 |
    /// | Galileo | MEO | 0.98 | 1/61 |
    /// | BeiDou | MEO | 0.98 | 1/54 |
    /// | BeiDou, QZSS | IGSO, GEO | 0.99 | 1/126 |
    /// | NavIC, SBAS | IGSO, GEO | 0.99 | 1/126 |
    ///
    /// The weights are averages over the Earth visible from the satellite, so
    /// they depend on the orbit radius alone. With users spread uniformly by
    /// area over the cap that sees the satellite above a 0 degree elevation
    /// mask, and `eta` the nadir angle at which the satellite sees a user,
    /// `w_R^2` is the mean of `cos^2(eta)` and `w_AC^2` the mean of
    /// `sin^2(eta) / 2` (the along-track and cross-track axes share the
    /// off-nadir part equally over azimuth). For a mean Earth radius of
    /// 6371 km that gives, at each constellation's orbit radius:
    ///
    /// | Orbit radius | `w_R` | `1 / w_AC^2` | Row |
    /// |---|---|---|---|
    /// | 25 510 km | 0.9776 | 45.10 | GLONASS |
    /// | 26 560 km | 0.9794 | 49.02 | GPS |
    /// | 27 910 km | 0.9814 | 54.30 | BeiDou MEO |
    /// | 29 600 km | 0.9835 | 61.28 | Galileo |
    /// | 42 164 km | 0.9921 | 126.45 | geosynchronous |
    ///
    /// Rounded to the two decimals and the whole number the table is published
    /// to, these are its rows; `sisre_weights_follow_from_the_orbit_radius`
    /// checks the derivation. The published geosynchronous row covers BeiDou
    /// and QZSS; NavIC and SBAS satellites fly at the same radius and take the
    /// same row.
    pub fn montenbruck_2018(system: GnssSystem, regime: OrbitRegime) -> Option<Self> {
        let (radial, inverse_transverse_normal_squared) = match (system, regime) {
            (GnssSystem::Gps, OrbitRegime::Meo) => (0.98, 49.0),
            (GnssSystem::Glonass, OrbitRegime::Meo) => (0.98, 45.0),
            (GnssSystem::Galileo, OrbitRegime::Meo) => (0.98, 61.0),
            (GnssSystem::BeiDou, OrbitRegime::Meo) => (0.98, 54.0),
            (
                GnssSystem::BeiDou | GnssSystem::Qzss | GnssSystem::Navic | GnssSystem::Sbas,
                OrbitRegime::Igso | OrbitRegime::Geo,
            ) => (0.99, 126.0),
            _ => return None,
        };
        Some(Self {
            radial,
            transverse_normal_squared: 1.0 / inverse_transverse_normal_squared,
        })
    }

    /// Orbit-only signal-in-space range error, meters:
    /// `sqrt(w_R^2 R^2 + w_AC^2 (T^2 + N^2))`.
    ///
    /// Errors with [`OrbitScoreError::InvalidInput`] for a non-finite component
    /// or an error larger than the largest `f64`.
    pub fn orbit_only_m(&self, components: RtnComponents) -> Result<f64, OrbitScoreError> {
        check_components(components)?;
        finite_sisre(self.orbit_only_unchecked(components))
    }

    /// Signal-in-space range error with the clock, meters:
    /// `sqrt((w_R R - c dt)^2 + w_AC^2 (T^2 + N^2))`, with `clock_m` the clock
    /// difference `c dt` in meters, in the same sense as the orbit difference.
    ///
    /// Errors with [`OrbitScoreError::InvalidInput`] for a non-finite component
    /// or clock difference, or an error larger than the largest `f64`.
    pub fn with_clock_m(
        &self,
        components: RtnComponents,
        clock_m: f64,
    ) -> Result<f64, OrbitScoreError> {
        check_components(components)?;
        if !clock_m.is_finite() {
            return Err(invalid_input("clock_m", "not finite"));
        }
        finite_sisre(self.with_clock_unchecked(components, clock_m))
    }

    fn orbit_only_unchecked(&self, components: RtnComponents) -> f64 {
        self.range_error(self.radial * components.radial_m, components)
    }

    fn with_clock_unchecked(&self, components: RtnComponents, clock_m: f64) -> f64 {
        self.range_error(self.radial * components.radial_m - clock_m, components)
    }

    /// `sqrt(range^2 + w_AC^2 (T^2 + N^2))`, as the length of
    /// `(range, w_AC T, w_AC N)` with the three scaled by a power of two first,
    /// so no square overflows or underflows: the result is finite exactly when
    /// the error is, and a zero weight takes no part however large `T` and `N`
    /// are.
    fn range_error(&self, range_m: f64, components: RtnComponents) -> f64 {
        let weight = self.transverse_normal_squared.sqrt();
        scaled_norm3([
            range_m,
            weight * components.transverse_m,
            weight * components.normal_m,
        ])
    }
}

fn check_components(components: RtnComponents) -> Result<(), OrbitScoreError> {
    if finite3([
        components.radial_m,
        components.transverse_m,
        components.normal_m,
    ]) {
        Ok(())
    } else {
        Err(invalid_input("components", "not finite"))
    }
}

fn finite_sisre(value: f64) -> Result<f64, OrbitScoreError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(invalid_input("components", "SISRE overflows"))
    }
}

/// Which SISRE weights a satellite is scored with.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum SisreWeightSelection {
    /// [`SisreWeights::montenbruck_2018`] for the satellite's constellation and
    /// the orbit regime of its reference state
    /// ([`OrbitRegime::from_inertial_state`]). A satellite the table has no row
    /// for is refused with [`OrbitScoreError::NoSisreWeights`].
    #[default]
    Montenbruck2018,
    /// The same caller-supplied weights for every satellite.
    Fixed(SisreWeights),
}

// ---------------------------------------------------------------------------
// Orbit sources.
// ---------------------------------------------------------------------------

/// The coordinate frame an orbit source states its positions in.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OrbitFrame {
    /// A terrestrial frame named as an SP3 header names it, such as `IGS20`.
    Label(String),
    /// The broadcast datum of each constellation (WGS 84, PZ-90.11, GTRF, BDCS
    /// and their kin), each aligned with the ITRF at the centimeter level. It is
    /// compared with any reference frame as it stands; the difference between
    /// the datums is part of what the comparison measures.
    BroadcastDatums,
}

/// The point of the satellite an orbit source's positions refer to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OrbitReferencePoint {
    /// The centre of mass, as in an SP3 product.
    CenterOfMass,
    /// The antenna phase centre, as in a broadcast ephemeris.
    AntennaPhaseCenter,
}

/// One state of an orbit source.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OrbitSourceState {
    /// Earth-fixed position, meters.
    pub position_ecef_m: [f64; 3],
    /// Satellite clock offset, seconds, where the source has one.
    pub clock_s: Option<f64>,
}

/// An orbit that can be scored against a reference product.
///
/// Time is seconds since J2000 in [`Self::time_scale`], the axis
/// [`Sp3::position_at_j2000_seconds`] is queried on.
pub trait OrbitSource {
    /// The time scale of the source's time axis.
    fn time_scale(&self) -> TimeScale;

    /// The SP3 time-system label of the source, where it has one that
    /// [`Self::time_scale`] does not name exactly. An SP3 product in IRNSS
    /// time (`IRN`) is read on the GPS time axis but is not in GPS time, and
    /// says so here. `None` (the default) is the label of
    /// [`Self::time_scale`].
    fn sp3_time_system(&self) -> Option<Sp3TimeSystem> {
        None
    }

    /// The coordinate frame of the positions.
    fn frame(&self) -> OrbitFrame;

    /// The point of the satellite the positions refer to.
    fn reference_point(&self) -> OrbitReferencePoint {
        OrbitReferencePoint::CenterOfMass
    }

    /// Whether the clock already carries the periodic relativistic term. A
    /// product clock (SP3, RINEX clock) does not; a broadcast clock does.
    fn clock_includes_relativity(&self) -> bool {
        false
    }

    /// The state of `satellite` at `t_j2000_s`.
    ///
    /// [`Error::UnknownSatellite`] says the source has nothing for the
    /// satellite; any other error says it has no state at that instant.
    fn state_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error>;

    /// The state at the given instant, preferring the product record when one
    /// exists. Sources without distinct record and interpolated states can
    /// use the default.
    fn state_at_record_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        self.state_at_j2000_s(satellite, t_j2000_s)
    }

    /// The state at a record epoch with its original time label. The default
    /// uses the nominal seconds since J2000. UTC and GLO sources can use the
    /// label to distinguish a leap second from the following minute.
    fn state_at_record_instant(
        &self,
        satellite: GnssSatelliteId,
        _epoch: Instant,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        self.state_at_record_j2000_s(satellite, t_j2000_s)
    }

    /// The instant the prediction of `satellite` starts from, or `None` where
    /// the source states none. The prediction horizon of an epoch is its time
    /// past this instant.
    fn prediction_origin_j2000_s(&self, satellite: GnssSatelliteId) -> Option<f64>;

    /// The original UTC or GLO prediction origin, when known. Scoring uses it to
    /// measure elapsed seconds across leap seconds. The nominal origin is
    /// still required and is used when no civil label is supplied.
    fn prediction_origin_instant(&self, _satellite: GnssSatelliteId) -> Option<Instant> {
        None
    }
}

/// The SP3 time-system label that names `scale` exactly, where there is one.
fn sp3_time_system_of(scale: TimeScale) -> Option<Sp3TimeSystem> {
    match scale {
        TimeScale::Gpst => Some(Sp3TimeSystem::Gps),
        TimeScale::Glonasst => Some(Sp3TimeSystem::Glonass),
        TimeScale::Gst => Some(Sp3TimeSystem::Galileo),
        TimeScale::Tai => Some(Sp3TimeSystem::Tai),
        TimeScale::Utc => Some(Sp3TimeSystem::Utc),
        TimeScale::Qzsst => Some(Sp3TimeSystem::Qzss),
        TimeScale::Bdt => Some(Sp3TimeSystem::Beidou),
        _ => None,
    }
}

/// Seconds since J2000 of an instant on the time axis the reference product's
/// record epochs are on.
///
/// An instant an SP3 epoch record states exactly, as every parsed record epoch
/// is, is placed where the SP3 reader places that record. A split Julian date
/// can otherwise reduce to a unit in the last place away from its whole
/// second, and a UTC `23:59:60` label reduces to the second before it. Other
/// instants use their nominal seconds since J2000.
fn axis_seconds(instant: &Instant) -> Option<f64> {
    sp3_time_system_of(instant.scale)
        .and_then(|system| record_epoch_j2000_seconds(instant, system))
        .or_else(|| instant_to_j2000_seconds(instant))
}

/// Seconds since J2000 of an instant that has to be in `expected`, on the
/// axis of [`axis_seconds`].
fn seconds_in_scale(
    instant: &Instant,
    expected: TimeScale,
    field: &'static str,
    index: usize,
) -> Result<f64, OrbitScoreError> {
    if instant.scale != expected {
        return Err(OrbitScoreError::InstantTimeSystemMismatch {
            field,
            index,
            found: instant.scale,
            expected,
        });
    }
    match axis_seconds(instant) {
        Some(seconds) if seconds.is_finite() => Ok(seconds),
        _ => Err(invalid_input(
            field,
            "not representable as seconds since J2000",
        )),
    }
}

/// The parsed epochs of an SP3 product as seconds since J2000, one per epoch.
fn sp3_epoch_seconds(product: &Sp3, field: &'static str) -> Result<Vec<f64>, OrbitScoreError> {
    product
        .epochs
        .iter()
        .enumerate()
        .map(|(index, epoch)| {
            sp3_epoch_j2000_seconds(product, index, epoch)
                .filter(|seconds| seconds.is_finite())
                .ok_or_else(|| {
                    invalid_input(
                        field,
                        "an epoch is not representable as seconds since J2000",
                    )
                })
        })
        .collect()
}

fn utc_record_offset(epoch: Instant, seconds: f64) -> Option<Offset> {
    (epoch.scale == TimeScale::Utc)
        .then(|| civil_record_offset(epoch, seconds))
        .flatten()
}

fn civil_record_offset(epoch: Instant, seconds: f64) -> Option<Offset> {
    let system = match epoch.scale {
        TimeScale::Utc => Sp3TimeSystem::Utc,
        TimeScale::Glonasst => Sp3TimeSystem::Glonass,
        _ => return None,
    };
    record_epoch_tt(epoch, system, seconds).or_else(|| Offset::tt_from_instant(epoch, seconds))
}

/// Where the prediction of an SP3 product starts.
#[derive(Debug, Clone, PartialEq)]
enum Sp3Origin {
    /// Per satellite, from the orbit-prediction flags of its records.
    Flags(BTreeMap<GnssSatelliteId, EvalEpoch>),
    /// One instant for every satellite.
    Cutoff(EvalEpoch),
}

/// An SP3 product scored as a prediction.
///
/// The prediction origin is either read from the product's orbit-prediction
/// flags ([`Self::from_prediction_flags`]) or given by the caller
/// ([`Self::with_cutoff`]). States are the product's interpolated positions and
/// clocks.
#[derive(Debug, Clone)]
pub struct PredictedSp3<'a> {
    product: &'a Sp3,
    origin: Sp3Origin,
    civil_records: BTreeMap<Offset, usize>,
}

impl<'a> PredictedSp3<'a> {
    fn new(product: &'a Sp3, origin: Sp3Origin) -> Self {
        let civil_records = if matches!(
            product.header.time_scale,
            TimeScale::Utc | TimeScale::Glonasst
        ) {
            product
                .epochs
                .iter()
                .copied()
                .enumerate()
                .filter_map(|(index, epoch)| {
                    Some((civil_record_offset(epoch, axis_seconds(&epoch)?)?, index))
                })
                .collect()
        } else {
            BTreeMap::new()
        };
        Self {
            product,
            origin,
            civil_records,
        }
    }

    /// Take each satellite's prediction origin from the SP3 orbit-prediction
    /// flag: the last record of the satellite not flagged predicted that
    /// precedes its first predicted record.
    ///
    /// A satellite with no predicted record has its last record as origin, so
    /// none of its epochs is at a positive horizon. A satellite whose first
    /// record is already predicted has no origin; its epochs are counted under
    /// [`ScoreCoverage::no_prediction_origin`].
    pub fn from_prediction_flags(product: &'a Sp3) -> Result<Self, OrbitScoreError> {
        let epochs = product
            .epochs
            .iter()
            .copied()
            .zip(sp3_epoch_seconds(product, "source.epochs")?)
            .map(|(instant, seconds)| {
                EvalEpoch::prediction_origin(instant, seconds, "source.epochs")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mut first_predicted: BTreeMap<GnssSatelliteId, EvalEpoch> = BTreeMap::new();
        for (index, &epoch) in epochs.iter().enumerate() {
            let states = product
                .states_at(index)
                .map_err(|_| invalid_input("source.epochs", "epoch index out of range"))?;
            for (&sat, state) in states {
                if state.flags.orbit_predicted {
                    let first = first_predicted.entry(sat).or_insert(epoch);
                    if epoch.is_before(*first) {
                        *first = epoch;
                    }
                }
            }
        }
        let mut origins: BTreeMap<GnssSatelliteId, EvalEpoch> = BTreeMap::new();
        for (index, &epoch) in epochs.iter().enumerate() {
            let states = product
                .states_at(index)
                .map_err(|_| invalid_input("source.epochs", "epoch index out of range"))?;
            for (&sat, state) in states {
                if state.flags.orbit_predicted {
                    continue;
                }
                if first_predicted
                    .get(&sat)
                    .is_some_and(|&first| !epoch.is_before(first))
                {
                    continue;
                }
                let origin = origins.entry(sat).or_insert(epoch);
                if origin.is_before(epoch) {
                    *origin = epoch;
                }
            }
        }
        Ok(Self::new(product, Sp3Origin::Flags(origins)))
    }

    /// Take `cutoff` as the prediction origin of every satellite, whatever the
    /// product's flags say. `cutoff` is in the product's time scale.
    pub fn with_cutoff(product: &'a Sp3, cutoff: Instant) -> Result<Self, OrbitScoreError> {
        let cutoff_s = seconds_in_scale(&cutoff, product.header.time_scale, "cutoff", 0)?;
        let origin = EvalEpoch::prediction_origin(cutoff, cutoff_s, "cutoff")?;
        Ok(Self::new(product, Sp3Origin::Cutoff(origin)))
    }

    /// The SP3 product.
    pub fn product(&self) -> &'a Sp3 {
        self.product
    }

    fn prediction_origin(&self, satellite: GnssSatelliteId) -> Option<EvalEpoch> {
        match &self.origin {
            Sp3Origin::Flags(origins) => origins.get(&satellite).copied(),
            Sp3Origin::Cutoff(cutoff) => Some(*cutoff),
        }
    }
}

impl OrbitSource for PredictedSp3<'_> {
    fn time_scale(&self) -> TimeScale {
        self.product.header.time_scale
    }

    fn sp3_time_system(&self) -> Option<Sp3TimeSystem> {
        Some(self.product.header.time_system)
    }

    fn frame(&self) -> OrbitFrame {
        OrbitFrame::Label(self.product.header.coordinate_system.clone())
    }

    fn state_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        let state = self
            .product
            .position_at_j2000_seconds(satellite, t_j2000_s)?;
        Ok(OrbitSourceState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    fn state_at_record_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        let times = self.product.epochs_j2000_seconds();
        let record = (times.len() == self.product.epoch_count())
            .then(|| times.binary_search_by(|t| t.total_cmp(&t_j2000_s)).ok())
            .flatten()
            .and_then(|index| self.product.state(satellite, index).ok());
        if let Some(state) = record {
            Ok(OrbitSourceState {
                position_ecef_m: state.position.as_array(),
                clock_s: state.clock_s,
            })
        } else {
            self.state_at_j2000_s(satellite, t_j2000_s)
        }
    }

    fn state_at_record_instant(
        &self,
        satellite: GnssSatelliteId,
        epoch: Instant,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        if epoch.scale != self.product.header.time_scale {
            return self.state_at_record_j2000_s(satellite, t_j2000_s);
        }
        let Some(offset) = civil_record_offset(epoch, t_j2000_s) else {
            return self.state_at_record_j2000_s(satellite, t_j2000_s);
        };
        let state = match self
            .civil_records
            .get(&offset)
            .and_then(|&index| self.product.state(satellite, index).ok())
        {
            Some(record) => record,
            None => self.product.position(satellite, epoch)?,
        };
        Ok(OrbitSourceState {
            position_ecef_m: state.position.as_array(),
            clock_s: state.clock_s,
        })
    }

    fn prediction_origin_j2000_s(&self, satellite: GnssSatelliteId) -> Option<f64> {
        self.prediction_origin(satellite)
            .map(|epoch| epoch.t_j2000_s)
    }

    fn prediction_origin_instant(&self, satellite: GnssSatelliteId) -> Option<Instant> {
        self.prediction_origin(satellite)
            .and_then(|epoch| epoch.continuous.map(|_| epoch.instant))
    }
}

/// A broadcast ephemeris scored as a prediction from a caller-given origin.
///
/// The time axis is GPS time, the axis the broadcast store is queried on. The
/// positions are antenna phase centres in the broadcast datums, and the clock
/// carries the broadcast relativistic term and no group delay.
#[derive(Clone)]
pub struct BroadcastOrbit<'a> {
    ephemeris: &'a BroadcastEphemeris,
    origin_j2000_s: f64,
}

impl core::fmt::Debug for BroadcastOrbit<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("BroadcastOrbit")
            .field("origin_j2000_s", &self.origin_j2000_s)
            .finish_non_exhaustive()
    }
}

impl<'a> BroadcastOrbit<'a> {
    /// Score `ephemeris` with horizons counted from `prediction_origin`, a GPS
    /// time instant such as the time the navigation data were collected.
    pub fn new(
        ephemeris: &'a BroadcastEphemeris,
        prediction_origin: Instant,
    ) -> Result<Self, OrbitScoreError> {
        let origin_j2000_s =
            seconds_in_scale(&prediction_origin, TimeScale::Gpst, "prediction_origin", 0)?;
        Ok(Self {
            ephemeris,
            origin_j2000_s,
        })
    }

    fn has_satellite(&self, satellite: GnssSatelliteId) -> bool {
        self.ephemeris
            .records()
            .iter()
            .any(|record| record.satellite_id == satellite)
            || self
                .ephemeris
                .glonass_records()
                .iter()
                .any(|record| record.satellite_id == satellite)
            || self
                .ephemeris
                .sbas_records()
                .iter()
                .any(|record| record.satellite_id == satellite)
    }
}

impl OrbitSource for BroadcastOrbit<'_> {
    fn time_scale(&self) -> TimeScale {
        TimeScale::Gpst
    }

    fn frame(&self) -> OrbitFrame {
        OrbitFrame::BroadcastDatums
    }

    fn reference_point(&self) -> OrbitReferencePoint {
        OrbitReferencePoint::AntennaPhaseCenter
    }

    fn clock_includes_relativity(&self) -> bool {
        true
    }

    fn state_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        match self
            .ephemeris
            .observable_state_at_j2000_s(satellite, t_j2000_s)
        {
            Ok(state) => Ok(OrbitSourceState {
                position_ecef_m: state.position_ecef_m,
                clock_s: state.clock_s,
            }),
            Err(_) if !self.has_satellite(satellite) => Err(Error::UnknownSatellite(satellite)),
            Err(_) => Err(Error::EpochOutOfRange),
        }
    }

    fn prediction_origin_j2000_s(&self, _satellite: GnssSatelliteId) -> Option<f64> {
        Some(self.origin_j2000_s)
    }
}

/// One state of a caller's trajectory.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrajectorySample {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// The instant of the state.
    pub epoch: Instant,
    /// Earth-fixed position of the centre of mass, meters.
    pub position_ecef_m: [f64; 3],
    /// Satellite clock offset, seconds, where the trajectory has one.
    pub clock_s: Option<f64>,
}

/// A caller's trajectory: states of one or more satellites at the instants the
/// caller propagated them to, scored at exactly those instants.
///
/// The trajectory is not interpolated. It has a state at an evaluation epoch
/// only where a sample was given for that instant, so score it at its own
/// instants ([`Self::epochs`] with [`ScoreEpochs::Instants`]) or sample it at
/// the reference product's record epochs (`Sp3::epochs`). A sample instant
/// that an SP3 record states is placed where the SP3 reader places the record,
/// so a sample at a reference record epoch is found at that record under
/// [`ScoreEpochs::ReferenceRecords`].
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitTrajectory {
    time_scale: TimeScale,
    frame_label: String,
    origin_j2000_s: f64,
    origin_utc: Option<Instant>,
    clock_includes_relativity: bool,
    nodes: BTreeMap<GnssSatelliteId, Vec<(TrajectoryEpoch, OrbitSourceState)>>,
    epochs: Vec<Instant>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct TrajectoryEpoch {
    seconds: f64,
    utc: Option<Offset>,
}

impl TrajectoryEpoch {
    fn new(epoch: Instant, seconds: f64) -> Self {
        Self {
            seconds,
            utc: utc_record_offset(epoch, seconds),
        }
    }

    fn compare(self, other: Self) -> core::cmp::Ordering {
        self.seconds
            .total_cmp(&other.seconds)
            .then(self.utc.cmp(&other.utc))
    }
}

impl OrbitTrajectory {
    /// Build a trajectory from samples.
    ///
    /// `frame_label` names the terrestrial frame of the positions as an SP3
    /// header would (`IGS20`, ...). `prediction_origin` is the instant the
    /// propagation starts from, the last instant the orbit rests on
    /// observations. Every sample epoch is in the time scale of
    /// `prediction_origin`.
    ///
    /// Errors with [`OrbitScoreError::InvalidInput`] for a blank frame label, no
    /// samples, a non-finite position or clock, an epoch that is not
    /// representable, or two samples of one satellite at one instant, and with
    /// [`OrbitScoreError::InstantTimeSystemMismatch`] for a sample in another
    /// time scale.
    pub fn new(
        frame_label: impl Into<String>,
        prediction_origin: Instant,
        samples: impl IntoIterator<Item = TrajectorySample>,
    ) -> Result<Self, OrbitScoreError> {
        let frame_label = frame_label.into();
        if frame_label.trim().is_empty() {
            return Err(invalid_input("frame_label", "blank"));
        }
        let time_scale = prediction_origin.scale;
        let origin_j2000_s =
            seconds_in_scale(&prediction_origin, time_scale, "prediction_origin", 0)?;
        let origin =
            EvalEpoch::prediction_origin(prediction_origin, origin_j2000_s, "prediction_origin")?;

        let mut nodes: BTreeMap<GnssSatelliteId, Vec<(TrajectoryEpoch, OrbitSourceState)>> =
            BTreeMap::new();
        let mut epochs = Vec::new();
        for (index, sample) in samples.into_iter().enumerate() {
            let t = seconds_in_scale(&sample.epoch, time_scale, "samples", index)?;
            if !finite3(sample.position_ecef_m) {
                return Err(invalid_input("samples.position_ecef_m", "not finite"));
            }
            if sample.clock_s.is_some_and(|clock_s| !clock_s.is_finite()) {
                return Err(invalid_input("samples.clock_s", "not finite"));
            }
            let epoch = TrajectoryEpoch::new(sample.epoch, t);
            nodes.entry(sample.satellite).or_default().push((
                epoch,
                OrbitSourceState {
                    position_ecef_m: sample.position_ecef_m,
                    clock_s: sample.clock_s,
                },
            ));
            epochs.push((epoch, sample.epoch));
        }
        if nodes.is_empty() {
            return Err(invalid_input("samples", "empty"));
        }
        for series in nodes.values_mut() {
            series.sort_by(|a, b| a.0.compare(b.0));
            if series.windows(2).any(|pair| pair[0].0 == pair[1].0) {
                return Err(invalid_input(
                    "samples",
                    "two samples of one satellite at one instant",
                ));
            }
        }
        epochs.sort_by(|a, b| a.0.utc.cmp(&b.0.utc).then_with(|| a.0.compare(b.0)));
        epochs.dedup_by(|later, earlier| later.0 == earlier.0);

        Ok(Self {
            time_scale,
            frame_label,
            origin_j2000_s,
            origin_utc: origin.continuous.map(|_| origin.instant),
            clock_includes_relativity: false,
            nodes,
            epochs: epochs.into_iter().map(|(_, instant)| instant).collect(),
        })
    }

    /// State whether the sample clocks already carry the periodic relativistic
    /// term (`false` unless set, as for a product clock).
    #[must_use]
    pub fn with_clock_relativity_included(mut self, included: bool) -> Self {
        self.clock_includes_relativity = included;
        self
    }

    /// The distinct sample instants, ascending.
    pub fn epochs(&self) -> Vec<Instant> {
        self.epochs.clone()
    }

    /// The satellites the trajectory has samples for, ascending.
    pub fn satellites(&self) -> impl Iterator<Item = GnssSatelliteId> + '_ {
        self.nodes.keys().copied()
    }
}

impl OrbitSource for OrbitTrajectory {
    fn time_scale(&self) -> TimeScale {
        self.time_scale
    }

    fn frame(&self) -> OrbitFrame {
        OrbitFrame::Label(self.frame_label.clone())
    }

    fn clock_includes_relativity(&self) -> bool {
        self.clock_includes_relativity
    }

    fn state_at_j2000_s(
        &self,
        satellite: GnssSatelliteId,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        let series = self
            .nodes
            .get(&satellite)
            .ok_or(Error::UnknownSatellite(satellite))?;
        series
            .binary_search_by(|node| node.0.seconds.total_cmp(&t_j2000_s))
            .map(|index| series[index].1)
            .map_err(|_| Error::EpochOutOfRange)
    }

    fn state_at_record_instant(
        &self,
        satellite: GnssSatelliteId,
        instant: Instant,
        t_j2000_s: f64,
    ) -> Result<OrbitSourceState, Error> {
        let series = self
            .nodes
            .get(&satellite)
            .ok_or(Error::UnknownSatellite(satellite))?;
        let epoch = TrajectoryEpoch::new(instant, t_j2000_s);
        series
            .binary_search_by(|node| node.0.compare(epoch))
            .map(|index| series[index].1)
            .map_err(|_| Error::EpochOutOfRange)
    }

    fn prediction_origin_j2000_s(&self, _satellite: GnssSatelliteId) -> Option<f64> {
        Some(self.origin_j2000_s)
    }

    fn prediction_origin_instant(&self, _satellite: GnssSatelliteId) -> Option<Instant> {
        self.origin_utc
    }
}

// ---------------------------------------------------------------------------
// Options.
// ---------------------------------------------------------------------------

/// The instants the source is scored at.
#[derive(Debug, Clone, PartialEq, Default)]
pub enum ScoreEpochs {
    /// Every record epoch of the reference product.
    #[default]
    ReferenceRecords,
    /// Caller-chosen instants in the reference product's time scale, strictly
    /// increasing.
    Instants(Vec<Instant>),
}

/// How the clock differences of an epoch are referred to a common datum.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClockDatum {
    /// Remove, per constellation and epoch, the median clock difference of the
    /// requested satellites that have one. An epoch with fewer than two such
    /// satellites of a constellation yields no clock error for it.
    #[default]
    EpochSystemMedian,
    /// Use the clock differences as they stand, for products known to share a
    /// clock datum.
    Unadjusted,
}

/// What happens to a satellite and epoch that cannot be scored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GapPolicy {
    /// Count it in [`ScoreCoverage`] under its reason and score the rest.
    #[default]
    Count,
    /// Return the typed error for the first one: [`OrbitScoreError::MissingSatellite`],
    /// [`OrbitScoreError::MissingEpoch`] or [`OrbitScoreError::NoPredictionOrigin`].
    /// An epoch outside the horizon bins is not a gap and is counted either
    /// way; a satellite one of the products has nothing for, or the source
    /// states no prediction origin for, is a gap whatever its horizons.
    Refuse,
}

/// Default half step of the reference velocity difference, seconds.
///
/// A centered difference over one second of a navigation orbit is within
/// 1e-5 m/s of the velocity (its error is `h^2 / 6` times the third derivative,
/// about `1e-4 m/s^3` at these altitudes), a rotation of the orbit frame below
/// 1e-8 rad.
pub const DEFAULT_VELOCITY_HALF_STEP_S: f64 = 0.5;

/// Smallest half step of the reference velocity difference, seconds: the
/// 1e-8 s to which SP3 states its epochs.
///
/// Far shorter steps no longer resolve the motion of a navigation orbit in the
/// interpolated reference positions, which round at about 4e-9 m: at 1e-11 s
/// the rounding turns the orbit frame by degrees. A step is also refused where
/// `t +- h` rounds to `t` at an evaluation epoch (1.2e-7 s apart in 2026),
/// which is the larger bound for epochs more than 2^27 s (4.25 years) from
/// J2000.
pub const MIN_VELOCITY_HALF_STEP_S: f64 = 1.0e-8;

/// Options of [`score_orbit`].
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OrbitScoreOptions {
    /// The instants scored.
    pub epochs: ScoreEpochs,
    /// Edges of the prediction-horizon bins, seconds, strictly increasing, at
    /// least two. Bin `i` holds the horizons `h` with
    /// `edges[i] < h <= edges[i + 1]`, so the prediction origin itself is not in
    /// a bin that starts at zero. A negative edge takes in the fitted part of a
    /// source.
    pub horizon_bin_edges_s: Vec<f64>,
    /// The velocity the orbit frame is built from.
    pub triad: TriadVelocity,
    /// Half step of the reference velocity finite difference, seconds; applies
    /// to [`score_orbit`] and [`score_orbit_with_earth_orientation`] with
    /// [`TriadVelocity::EarthFixed`] (and [`crate::broadcast_comparison`]
    /// reproduction). Ignored by the Hermite inertial path in [`score_orbit`],
    /// [`score_orbit_with_earth_orientation`] and
    /// [`score_orbit_with_hermite_reference`]. Where it applies, it must be at
    /// least [`MIN_VELOCITY_HALF_STEP_S`] and long enough that `t +- h` does
    /// not round to `t` at an evaluation epoch.
    pub velocity_half_step_s: f64,
    /// The SISRE weights.
    pub sisre_weights: SisreWeightSelection,
    /// The clock datum.
    pub clock_datum: ClockDatum,
    /// What happens to a satellite and epoch that cannot be scored.
    pub gaps: GapPolicy,
    /// How a source whose frame label differs from the reference's is
    /// reconciled: not at all by default, by a caller's assertion that the
    /// labels name one frame, or by the catalog Helmert transformation between
    /// known ITRF realizations. The same options as [`crate::ephemeris::merge`].
    pub frame_reconciliation: Sp3FrameReconciliationOptions,
}

impl OrbitScoreOptions {
    /// Options with the given horizon bin edges and every default: the
    /// reference record epochs, the inertial orbit frame, the default velocity
    /// half step, the published SISRE weights, the per-constellation clock
    /// datum, gaps counted, and no frame reconciliation.
    pub fn new(horizon_bin_edges_s: Vec<f64>) -> Self {
        Self {
            epochs: ScoreEpochs::ReferenceRecords,
            horizon_bin_edges_s,
            triad: TriadVelocity::Inertial,
            velocity_half_step_s: DEFAULT_VELOCITY_HALF_STEP_S,
            sisre_weights: SisreWeightSelection::Montenbruck2018,
            clock_datum: ClockDatum::EpochSystemMedian,
            gaps: GapPolicy::Count,
            frame_reconciliation: Sp3FrameReconciliationOptions::disabled(),
        }
    }
}

// ---------------------------------------------------------------------------
// Report.
// ---------------------------------------------------------------------------

/// RMS, mean and largest magnitude of one error series, meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ErrorStats {
    /// Root mean square.
    pub rms_m: f64,
    /// Mean, signed.
    pub mean_m: f64,
    /// Largest absolute value.
    pub max_abs_m: f64,
}

/// Statistics of the differences in one prediction-horizon bin.
///
/// The orbit fields are `None` when `count` is zero and the clock fields when
/// `clock_count` is zero.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HorizonBinStats {
    /// Lower horizon edge of the bin, seconds, exclusive.
    pub horizon_start_s: f64,
    /// Upper horizon edge of the bin, seconds, inclusive.
    pub horizon_end_s: f64,
    /// Number of scored epochs.
    pub count: usize,
    /// Radial difference.
    pub radial: Option<ErrorStats>,
    /// Transverse (along-track) difference.
    pub transverse: Option<ErrorStats>,
    /// Normal (cross-track) difference.
    pub normal: Option<ErrorStats>,
    /// Magnitude of the position difference.
    pub orbit_3d: Option<ErrorStats>,
    /// Orbit-only signal-in-space range error.
    pub sisre_orbit: Option<ErrorStats>,
    /// Number of scored epochs with a clock error.
    pub clock_count: usize,
    /// Clock difference under the selected [`ClockDatum`].
    pub clock: Option<ErrorStats>,
    /// Signal-in-space range error with the clock.
    pub sisre: Option<ErrorStats>,
}

/// What became of the satellite and epoch pairs asked for.
///
/// `epochs` equals `scored` plus the six reason counts. A pair is counted
/// under the first reason that applies, checked in this order: the reference
/// has nothing for the satellite, the source has nothing for it, the source
/// states no prediction origin for it, the horizon is outside the bins, the
/// reference has no state at the epoch, the source has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScoreCoverage {
    /// Satellite and epoch pairs considered.
    pub epochs: usize,
    /// Pairs scored.
    pub scored: usize,
    /// Scored pairs that also have a clock error.
    pub clocked: usize,
    /// Pairs whose prediction horizon is in no bin.
    pub outside_horizon_bins: usize,
    /// Pairs of a satellite the source states no prediction origin for.
    pub no_prediction_origin: usize,
    /// Pairs of a satellite the source has nothing for.
    pub source_satellite_missing: usize,
    /// Pairs where the source has the satellite but no state at the epoch.
    pub source_epoch_missing: usize,
    /// Pairs of a satellite the reference has nothing for.
    pub reference_satellite_missing: usize,
    /// Pairs where the reference has the satellite but no state, or no
    /// velocity, at the epoch.
    pub reference_epoch_missing: usize,
}

impl ScoreCoverage {
    fn add(&mut self, other: &ScoreCoverage) {
        self.epochs += other.epochs;
        self.scored += other.scored;
        self.clocked += other.clocked;
        self.outside_horizon_bins += other.outside_horizon_bins;
        self.no_prediction_origin += other.no_prediction_origin;
        self.source_satellite_missing += other.source_satellite_missing;
        self.source_epoch_missing += other.source_epoch_missing;
        self.reference_satellite_missing += other.reference_satellite_missing;
        self.reference_epoch_missing += other.reference_epoch_missing;
    }
}

/// The scores of one satellite.
#[derive(Debug, Clone, PartialEq)]
pub struct SatelliteScore {
    /// The satellite.
    pub satellite: GnssSatelliteId,
    /// The nominal prediction origin of the satellite, seconds since J2000
    /// in the reference time scale.
    pub prediction_origin_j2000_s: Option<f64>,
    /// The orbit regime found for the satellite, where the weights were looked
    /// up by regime and an epoch was scored.
    pub orbit_regime: Option<OrbitRegime>,
    /// The SISRE weights the satellite was scored with, where an epoch was
    /// scored.
    pub sisre_weights: Option<SisreWeights>,
    /// One entry per horizon bin.
    pub bins: Vec<HorizonBinStats>,
    /// What became of the satellite's epochs.
    pub coverage: ScoreCoverage,
}

/// The scores of one constellation, over its requested satellites.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemScore {
    /// The constellation.
    pub system: GnssSystem,
    /// One entry per horizon bin.
    pub bins: Vec<HorizonBinStats>,
    /// What became of the epochs of the constellation's satellites.
    pub coverage: ScoreCoverage,
}

/// How the frame of the source was matched to the frame of the reference.
#[derive(Debug, Clone, PartialEq)]
pub enum FrameAgreement {
    /// Both state the same frame label.
    SameLabel,
    /// The caller asserted that the two labels name one frame; no coordinate
    /// was changed.
    AssertedEquivalent,
    /// Source positions were taken from `from` to `to` with the catalog Helmert
    /// transformation at each epoch (the identity when the two are equal).
    Helmert {
        /// Realization the source label names.
        from: TerrestrialFrame,
        /// Realization the reference label names.
        to: TerrestrialFrame,
    },
    /// The source is in the broadcast datums, compared as it stands.
    BroadcastDatums,
}

/// The result of [`score_orbit`].
#[derive(Debug, Clone, PartialEq)]
pub struct OrbitScoreReport {
    /// The horizon bin edges, seconds.
    pub horizon_bin_edges_s: Vec<f64>,
    /// How the two frames were matched.
    pub frame: FrameAgreement,
    /// The point of the satellite the source positions refer to. The reference
    /// is a centre-of-mass product and no antenna offset is applied.
    pub source_reference_point: OrbitReferencePoint,
    /// Scores per satellite, in the requested order.
    pub per_satellite: Vec<SatelliteScore>,
    /// Scores per constellation, in the order the constellations first appear in
    /// the requested satellites.
    pub per_system: Vec<SystemScore>,
    /// What became of every satellite and epoch pair asked for.
    pub coverage: ScoreCoverage,
}

// ---------------------------------------------------------------------------
// Scoring.
// ---------------------------------------------------------------------------

/// One scored satellite and epoch.
#[derive(Debug, Clone, Copy)]
struct Sample {
    epoch_index: usize,
    bin: usize,
    components: RtnComponents,
    orbit_3d_m: f64,
    clock_m: Option<f64>,
}

/// Why a satellite and epoch pair was not scored.
#[derive(Debug, Clone, PartialEq)]
enum Gap {
    OutsideHorizonBins,
    NoPredictionOrigin,
    MissingSatellite {
        product: ScoredProduct,
    },
    MissingEpoch {
        product: ScoredProduct,
        error: Error,
    },
}

/// One evaluation epoch on the reference time axis.
#[derive(Debug, Clone, Copy, PartialEq)]
struct EvalEpoch {
    instant: Instant,
    t_j2000_s: f64,
    continuous: Option<Offset>,
}

impl EvalEpoch {
    fn prediction_origin(
        instant: Instant,
        t_j2000_s: f64,
        field: &'static str,
    ) -> Result<Self, OrbitScoreError> {
        let continuous = civil_record_offset(instant, t_j2000_s);
        if matches!(instant.scale, TimeScale::Utc | TimeScale::Glonasst) && continuous.is_none() {
            return Err(invalid_input(
                field,
                "not representable on a continuous time axis",
            ));
        }
        Ok(Self {
            instant,
            t_j2000_s,
            continuous,
        })
    }

    fn is_before(self, other: Self) -> bool {
        match (self.continuous, other.continuous) {
            (Some(left), Some(right)) => left < right,
            _ => self.t_j2000_s < other.t_j2000_s,
        }
    }
}

/// The frame treatment of source positions resolved before scoring.
#[derive(Debug, Clone, Copy, PartialEq)]
enum FrameTreatment {
    AsStated,
    Helmert {
        from: TerrestrialFrame,
        to: TerrestrialFrame,
    },
}

/// Score an orbit source against a reference SP3 product.
///
/// `satellites` are scored at the instants of [`OrbitScoreOptions::epochs`]. For
/// each pair the reference state and velocity are read from `reference`, the
/// source state from `source`, and the position difference `source - reference`
/// is resolved on the reference orbit frame; the pair goes to the horizon bin of
/// its time past the source's prediction origin. See the [module
/// documentation](self) for the frame, the SISRE formula and the clock datum.
///
/// # Errors
///
/// - [`OrbitScoreError::InvalidInput`]: bin edges that are fewer than two,
///   non-finite or not strictly increasing; for [`TriadVelocity::EarthFixed`],
///   a velocity half step that is not finite, is below
///   [`MIN_VELOCITY_HALF_STEP_S`], or rounds away at an evaluation epoch; an
///   asserted frame label set that names fewer than two distinct labels or a
///   blank one; a satellite listed twice; evaluation instants that are not
///   strictly increasing.
/// - [`OrbitScoreError::TimeSystemMismatch`],
///   [`OrbitScoreError::TimeSystemLabelMismatch`],
///   [`OrbitScoreError::InstantTimeSystemMismatch`]: the source, or an evaluation
///   instant, is not in the reference product's time system.
/// - [`OrbitScoreError::FrameMismatch`], [`OrbitScoreError::FrameTransform`]: the
///   source frame differs from the reference frame and the options do not
///   reconcile them, or either states a blank frame label.
/// - [`OrbitScoreError::EarthOrientation`]: evaluating the IERS 2010 Earth
///   orientation or transforming the reference state failed.
/// - [`OrbitScoreError::NoSisreWeights`],
///   [`OrbitScoreError::UndeterminedOrbitRegime`]: no SISRE weights for a
///   scored satellite.
/// - [`OrbitScoreError::NonFiniteSourceState`],
///   [`OrbitScoreError::DegenerateReferenceState`],
///   [`OrbitScoreError::NonFiniteResult`]: a state that cannot be differenced.
/// - With [`GapPolicy::Refuse`], the first gap as
///   [`OrbitScoreError::MissingSatellite`], [`OrbitScoreError::MissingEpoch`] or
///   [`OrbitScoreError::NoPredictionOrigin`].
pub fn score_orbit(
    source: &dyn OrbitSource,
    reference: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitScoreOptions,
) -> Result<OrbitScoreReport, OrbitScoreError> {
    let mode = match options.triad {
        TriadVelocity::Inertial => ReferenceMode::HermiteZeroEop,
        TriadVelocity::EarthFixed => ReferenceMode::FiniteDifference,
    };
    score_orbit_with_reference(source, reference, satellites, options, mode)
}

/// Score an orbit source against a reference SP3 product using a supplied
/// IERS 2010 Earth orientation provider.
///
/// This behaves as [`score_orbit`] does, except that for
/// [`TriadVelocity::Inertial`] (the default) it evaluates `orientation` in
/// place of the zero-EOP provider (once per scored epoch, at each evaluation
/// epoch's instant and J2000 offset) to transform the reference state and
/// position difference from ITRF to GCRF. For [`TriadVelocity::EarthFixed`],
/// `orientation` is not used and the reference velocity uses the finite
/// difference governed by [`OrbitScoreOptions::velocity_half_step_s`], as in
/// [`score_orbit`].
///
/// See [`score_orbit_with_hermite_reference`] to supply a custom orientation
/// callback or to use the Hermite reference on [`TriadVelocity::EarthFixed`].
///
/// # Errors
///
/// Returns the same [`OrbitScoreError`] variants as [`score_orbit`], including
/// [`OrbitScoreError::EarthOrientation`] when `orientation` cannot evaluate a
/// scored epoch (for example, an epoch outside a strict provider's EOP
/// coverage).
pub fn score_orbit_with_earth_orientation(
    source: &dyn OrbitSource,
    reference: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitScoreOptions,
    orientation: &Iers2010EarthOrientationProvider,
) -> Result<OrbitScoreReport, OrbitScoreError> {
    let mode = match options.triad {
        TriadVelocity::Inertial => ReferenceMode::HermiteProvider(orientation),
        TriadVelocity::EarthFixed => ReferenceMode::FiniteDifference,
    };
    score_orbit_with_reference(source, reference, satellites, options, mode)
}

enum ReferenceMode<'a> {
    FiniteDifference,
    HermiteZeroEop,
    HermiteProvider(&'a Iers2010EarthOrientationProvider),
    HermiteWithOrientation(
        Option<&'a dyn Fn(Instant) -> Result<EarthOrientation, FrameTransformError>>,
    ),
}

enum OrientationSource<'a> {
    Provider(Cow<'a, Iers2010EarthOrientationProvider>),
    Callback(&'a dyn Fn(Instant) -> Result<EarthOrientation, FrameTransformError>),
}

impl OrientationSource<'_> {
    fn evaluate(&self, epoch: EvalEpoch) -> Result<EarthOrientation, FrameTransformError> {
        match self {
            Self::Provider(provider) => {
                provider.orientation_at_instant(epoch.instant, epoch.t_j2000_s, epoch.continuous)
            }
            Self::Callback(callback) => callback(epoch.instant),
        }
    }
}

enum ReferenceVelocity<'a> {
    FiniteDifference,
    Hermite {
        epochs: &'a [Offset],
        orientation: Option<&'a OrientationSource<'a>>,
    },
}

/// Score on a reference frame whose velocity is the derivative of the
/// positions-only Hermite interpolant through up to 11 available SP3 records
/// adjacent to the evaluation epoch for each satellite.
///
/// At an SP3 record epoch, the reference position and clock are taken directly
/// from the record. [`TriadVelocity::Inertial`] requires `orientation_at` to
/// supply Earth orientation once per scored epoch for transforming the
/// reference state and position difference to GCRF. Omitting it returns
/// [`OrbitScoreError::InvalidInput`]. Callers with
/// an [`Iers2010EarthOrientationProvider`] can pass it directly to
/// [`score_orbit_with_earth_orientation`]; this callback form remains for
/// callers supplying a custom orientation closure. For
/// [`TriadVelocity::EarthFixed`], the callback is optional and the projection
/// uses the Earth-fixed state. [`OrbitScoreOptions::velocity_half_step_s`]
/// applies only to [`score_orbit`] and [`score_orbit_with_earth_orientation`]
/// with [`TriadVelocity::EarthFixed`].
pub fn score_orbit_with_hermite_reference(
    source: &dyn OrbitSource,
    reference: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitScoreOptions,
    orientation_at: Option<&dyn Fn(Instant) -> Result<EarthOrientation, FrameTransformError>>,
) -> Result<OrbitScoreReport, OrbitScoreError> {
    if options.triad == TriadVelocity::Inertial && orientation_at.is_none() {
        return Err(invalid_input(
            "orientation_at",
            "required for an inertial frame",
        ));
    }
    score_orbit_with_reference(
        source,
        reference,
        satellites,
        options,
        ReferenceMode::HermiteWithOrientation(orientation_at),
    )
}

fn score_orbit_with_reference(
    source: &dyn OrbitSource,
    reference: &Sp3,
    satellites: &[GnssSatelliteId],
    options: &OrbitScoreOptions,
    mode: ReferenceMode<'_>,
) -> Result<OrbitScoreReport, OrbitScoreError> {
    let edges = &options.horizon_bin_edges_s;
    validate_options(options)?;
    let is_finite_difference = matches!(mode, ReferenceMode::FiniteDifference);
    if is_finite_difference {
        validate_velocity_half_step(options.velocity_half_step_s)?;
    }
    for (index, sat) in satellites.iter().enumerate() {
        if satellites[..index].contains(sat) {
            return Err(invalid_input("satellites", "a satellite is listed twice"));
        }
    }

    let reference_scale = reference.header.time_scale;
    if source.time_scale() != reference_scale {
        return Err(OrbitScoreError::TimeSystemMismatch {
            orbit_source: source.time_scale(),
            reference: reference_scale,
        });
    }
    let reference_system = reference.header.time_system;
    if let Some(source_system) = source
        .sp3_time_system()
        .or_else(|| sp3_time_system_of(source.time_scale()))
    {
        if source_system != reference_system {
            return Err(OrbitScoreError::TimeSystemLabelMismatch {
                orbit_source: source_system,
                reference: reference_system,
            });
        }
    }
    let (frame, treatment) = reconcile_frames(
        &source.frame(),
        &reference.header.coordinate_system,
        &options.frame_reconciliation,
    )?;
    let epochs = evaluation_epochs(
        reference,
        &options.epochs,
        !is_finite_difference || matches!(reference_scale, TimeScale::Utc | TimeScale::Glonasst),
    )?;
    if is_finite_difference {
        check_velocity_steps(&epochs, options.velocity_half_step_s)?;
    }
    let reference_epochs = match (&options.epochs, is_finite_difference) {
        (_, true) => Vec::new(),
        (ScoreEpochs::ReferenceRecords, false) => epochs
            .iter()
            .map(|epoch| epoch.continuous.expect("continuous reference epoch"))
            .collect(),
        (ScoreEpochs::Instants(_), false) => {
            evaluation_epochs(reference, &ScoreEpochs::ReferenceRecords, true)?
                .into_iter()
                .map(|epoch| epoch.continuous.expect("continuous reference epoch"))
                .collect()
        }
    };
    let orientation_source = match mode {
        ReferenceMode::FiniteDifference => None,
        ReferenceMode::HermiteZeroEop => Some(OrientationSource::Provider(Cow::Owned(
            Iers2010EarthOrientationProvider::new(Vec::new())
                .map_err(OrbitScoreError::EarthOrientation)?
                .with_validity(ValidityMode::Permissive),
        ))),
        ReferenceMode::HermiteProvider(provider) => {
            Some(OrientationSource::Provider(Cow::Borrowed(provider)))
        }
        ReferenceMode::HermiteWithOrientation(orientation_at) => {
            orientation_at.map(OrientationSource::Callback)
        }
    };
    let reference_velocity = if is_finite_difference {
        ReferenceVelocity::FiniteDifference
    } else {
        ReferenceVelocity::Hermite {
            epochs: &reference_epochs,
            orientation: orientation_source.as_ref(),
        }
    };
    let mut cached_orientations: Vec<Option<EarthOrientation>> = vec![None; epochs.len()];
    let with_relativity = source.clock_includes_relativity();

    let mut scored: Vec<ScoredSatellite> = Vec::with_capacity(satellites.len());
    for &sat in satellites {
        scored.push(score_satellite(
            source,
            reference,
            sat,
            &epochs,
            options,
            treatment,
            (with_relativity, &reference_velocity),
            &mut cached_orientations,
        )?);
    }

    // Clock datum: per constellation, the median over its satellites at each
    // epoch of the clock differences.
    let systems = systems_in_order(satellites);
    let mut datum_by_system: BTreeMap<GnssSystem, Vec<Option<f64>>> = BTreeMap::new();
    if options.clock_datum == ClockDatum::EpochSystemMedian {
        for &system in &systems {
            let entries = scored
                .iter()
                .filter(|sat| sat.satellite.system == system)
                .flat_map(|sat| sat.samples.iter())
                .filter_map(|sample| sample.clock_m.map(|clock| (sample.epoch_index, clock)));
            datum_by_system.insert(system, median_by_epoch(entries, epochs.len(), 2));
        }
    }

    let mut per_satellite = Vec::with_capacity(scored.len());
    let mut per_system_series: BTreeMap<GnssSystem, Vec<BinSeries>> = BTreeMap::new();
    let mut per_system_coverage: BTreeMap<GnssSystem, ScoreCoverage> = BTreeMap::new();
    let mut coverage = ScoreCoverage::default();
    for sat in &scored {
        let system = sat.satellite.system;
        let datum = datum_by_system.get(&system);
        let mut series = vec![BinSeries::default(); edges.len() - 1];
        let mut clocked = 0usize;
        for sample in &sat.samples {
            let clock_m = match (options.clock_datum, sample.clock_m) {
                (ClockDatum::Unadjusted, clock) => clock,
                (ClockDatum::EpochSystemMedian, Some(clock)) => datum
                    .and_then(|datum| datum[sample.epoch_index])
                    .map(|datum| clock - datum),
                (ClockDatum::EpochSystemMedian, None) => None,
            };
            // A scored sample has weights: they are resolved at the satellite's
            // first scored epoch.
            let Some(weights) = sat.sisre_weights else {
                continue;
            };
            let overflow = |_: OrbitScoreError| OrbitScoreError::NonFiniteResult {
                satellite: sat.satellite,
            };
            let bin = &mut series[sample.bin];
            bin.radial.push(sample.components.radial_m);
            bin.transverse.push(sample.components.transverse_m);
            bin.normal.push(sample.components.normal_m);
            bin.orbit_3d.push(sample.orbit_3d_m);
            bin.sisre_orbit
                .push(weights.orbit_only_m(sample.components).map_err(overflow)?);
            if let Some(clock_m) = clock_m {
                bin.clock.push(clock_m);
                bin.sisre.push(
                    weights
                        .with_clock_m(sample.components, clock_m)
                        .map_err(overflow)?,
                );
                clocked += 1;
            }
        }

        let mut sat_coverage = sat.coverage;
        sat_coverage.clocked = clocked;
        let bins = bin_stats(edges, &series).ok_or(OrbitScoreError::NonFiniteResult {
            satellite: sat.satellite,
        })?;

        let system_series = per_system_series
            .entry(system)
            .or_insert_with(|| vec![BinSeries::default(); edges.len() - 1]);
        for (total, bin) in system_series.iter_mut().zip(&series) {
            total.extend(bin);
        }
        per_system_coverage
            .entry(system)
            .or_default()
            .add(&sat_coverage);
        coverage.add(&sat_coverage);

        per_satellite.push(SatelliteScore {
            satellite: sat.satellite,
            prediction_origin_j2000_s: sat.origin_j2000_s,
            orbit_regime: sat.orbit_regime,
            sisre_weights: sat.sisre_weights,
            bins,
            coverage: sat_coverage,
        });
    }

    // The series of a constellation are its satellites' series laid end to end
    // in the requested order, so a statistic that overflows only there is
    // reported against the constellation's first satellite.
    let mut per_system = Vec::with_capacity(systems.len());
    for &sat in satellites {
        let system = sat.system;
        if per_system
            .iter()
            .any(|score: &SystemScore| score.system == system)
        {
            continue;
        }
        let Some(series) = per_system_series.get(&system) else {
            continue;
        };
        let bins =
            bin_stats(edges, series).ok_or(OrbitScoreError::NonFiniteResult { satellite: sat })?;
        per_system.push(SystemScore {
            system,
            bins,
            coverage: per_system_coverage
                .get(&system)
                .copied()
                .unwrap_or_default(),
        });
    }

    Ok(OrbitScoreReport {
        horizon_bin_edges_s: edges.clone(),
        frame,
        source_reference_point: source.reference_point(),
        per_satellite,
        per_system,
        coverage,
    })
}

fn validate_options(options: &OrbitScoreOptions) -> Result<(), OrbitScoreError> {
    let edges = &options.horizon_bin_edges_s;
    if edges.len() < 2 {
        return Err(invalid_input("horizon_bin_edges_s", "fewer than two edges"));
    }
    if edges.iter().any(|edge| !edge.is_finite()) {
        return Err(invalid_input("horizon_bin_edges_s", "not finite"));
    }
    if edges.windows(2).any(|pair| pair[1] <= pair[0]) {
        return Err(invalid_input(
            "horizon_bin_edges_s",
            "not strictly increasing",
        ));
    }
    for set in &options.frame_reconciliation.asserted_equivalent_label_sets {
        let mut labels = set.labels.iter().map(|label| label.trim());
        let blank = labels.clone().any(str::is_empty);
        let first = labels.next();
        if blank || !labels.any(|label| Some(label) != first) {
            return Err(invalid_input(
                "frame_reconciliation.asserted_equivalent_label_sets",
                "a set names fewer than two distinct labels, or a blank one",
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_velocity_half_step(half_step_s: f64) -> Result<(), OrbitScoreError> {
    if !(half_step_s.is_finite() && half_step_s > 0.0) {
        return Err(invalid_input(
            "velocity_half_step_s",
            "not positive and finite",
        ));
    }
    if half_step_s < MIN_VELOCITY_HALF_STEP_S {
        return Err(invalid_input(
            "velocity_half_step_s",
            "below the 1e-8 s resolution of SP3 epochs",
        ));
    }
    Ok(())
}

/// The instants `(t - h, t + h)` of the reference velocity difference at `t`,
/// as they round.
pub(crate) fn velocity_instants(t_j2000_s: f64, half_step_s: f64) -> (f64, f64) {
    (t_j2000_s - half_step_s, t_j2000_s + half_step_s)
}

pub(crate) fn velocity_instants_are_valid(t: f64, (minus, plus): (f64, f64)) -> bool {
    minus.is_finite() && plus.is_finite() && minus < t && t < plus
}

/// Refuse a velocity half step that rounds away at an evaluation epoch: `t - h`
/// and `t + h` have to be finite and distinct from `t`, or the difference has
/// no step and the frame would be built from no velocity at all.
fn check_velocity_steps(epochs: &[EvalEpoch], half_step_s: f64) -> Result<(), OrbitScoreError> {
    for epoch in epochs {
        let t = epoch.t_j2000_s;
        let (minus, plus) = velocity_instants(t, half_step_s);
        if !velocity_instants_are_valid(t, (minus, plus)) {
            return Err(invalid_input(
                "velocity_half_step_s",
                "rounds away at an evaluation epoch",
            ));
        }
    }
    Ok(())
}

/// The reference velocity from the positions at the rounded instants of
/// [`velocity_instants`]: centered where both neighbours exist, one-sided from
/// the epoch position `r0` where one does, each divided by the step between
/// the instants as they round. That is `2h` and `h` exactly wherever `t +- h`
/// are exact, as on any whole-second epoch with a binary-fraction half step.
pub(crate) fn reference_velocity(
    rp: Option<[f64; 3]>,
    rm: Option<[f64; 3]>,
    r0: [f64; 3],
    t_j2000_s: f64,
    (minus, plus): (f64, f64),
) -> Option<[f64; 3]> {
    match (rp, rm) {
        (Some(rp), Some(rm)) => Some(scale3(sub3(rp, rm), 1.0 / (plus - minus))),
        (Some(rp), None) => Some(scale3(sub3(rp, r0), 1.0 / (plus - t_j2000_s))),
        (None, Some(rm)) => Some(scale3(sub3(r0, rm), 1.0 / (t_j2000_s - minus))),
        (None, None) => None,
    }
}

/// The constellations of `satellites`, in order of first appearance.
fn systems_in_order(satellites: &[GnssSatelliteId]) -> Vec<GnssSystem> {
    let mut systems = Vec::new();
    for sat in satellites {
        if !systems.contains(&sat.system) {
            systems.push(sat.system);
        }
    }
    systems
}

/// Match the source frame to the reference frame label under the caller's
/// reconciliation options.
fn reconcile_frames(
    source_frame: &OrbitFrame,
    reference_label: &str,
    options: &Sp3FrameReconciliationOptions,
) -> Result<(FrameAgreement, FrameTreatment), OrbitScoreError> {
    let source_label = match source_frame {
        OrbitFrame::BroadcastDatums => {
            return Ok((FrameAgreement::BroadcastDatums, FrameTreatment::AsStated));
        }
        OrbitFrame::Label(label) => label.trim(),
    };
    let reference_label = reference_label.trim();
    // A blank label states no frame, so it matches nothing, not even another
    // blank label.
    if source_label.is_empty() || reference_label.is_empty() {
        return Err(OrbitScoreError::FrameMismatch {
            orbit_source: source_label.to_string(),
            reference: reference_label.to_string(),
        });
    }
    if source_label == reference_label {
        return Ok((FrameAgreement::SameLabel, FrameTreatment::AsStated));
    }
    let names = |set: &crate::sp3::Sp3FrameLabelSet, label: &str| {
        set.labels.iter().any(|named| named.trim() == label)
    };
    let asserted = options
        .asserted_equivalent_label_sets
        .iter()
        .any(|set| names(set, source_label) && names(set, reference_label));
    if asserted {
        return Ok((FrameAgreement::AssertedEquivalent, FrameTreatment::AsStated));
    }
    let mismatch = || OrbitScoreError::FrameMismatch {
        orbit_source: source_label.to_string(),
        reference: reference_label.to_string(),
    };
    if !options.helmert {
        return Err(mismatch());
    }
    let from = sp3_coordinate_label_frame(source_label).ok_or_else(mismatch)?;
    let to = sp3_coordinate_label_frame(reference_label).ok_or_else(mismatch)?;
    Ok((
        FrameAgreement::Helmert { from, to },
        FrameTreatment::Helmert { from, to },
    ))
}

/// The evaluation epochs on the reference time axis, strictly increasing.
fn evaluation_epochs(
    reference: &Sp3,
    epochs: &ScoreEpochs,
    continuous: bool,
) -> Result<Vec<EvalEpoch>, OrbitScoreError> {
    let scale = reference.header.time_scale;
    let (mut out, field): (Vec<EvalEpoch>, &'static str) = match epochs {
        ScoreEpochs::ReferenceRecords => (
            reference
                .epochs
                .iter()
                .copied()
                .zip(sp3_epoch_seconds(reference, "reference.epochs")?)
                .map(|(instant, t_j2000_s)| EvalEpoch {
                    instant,
                    t_j2000_s,
                    continuous: None,
                })
                .collect(),
            "reference.epochs",
        ),
        ScoreEpochs::Instants(instants) => {
            let mut out = Vec::with_capacity(instants.len());
            for (index, instant) in instants.iter().enumerate() {
                out.push(EvalEpoch {
                    instant: *instant,
                    t_j2000_s: seconds_in_scale(instant, scale, "epochs", index)?,
                    continuous: None,
                });
            }
            (out, "epochs")
        }
    };
    if continuous {
        for epoch in &mut out {
            let offset =
                record_epoch_tt(epoch.instant, reference.header.time_system, epoch.t_j2000_s)
                    .or_else(|| Offset::tt_from_instant(epoch.instant, epoch.t_j2000_s))
                    .ok_or_else(|| {
                        invalid_input(field, "not representable on a continuous time axis")
                    })?;
            epoch.continuous = Some(offset);
        }
    }
    if out
        .windows(2)
        .any(|pair| match (pair[0].continuous, pair[1].continuous) {
            (Some(left), Some(right)) => right <= left,
            _ => pair[1].t_j2000_s <= pair[0].t_j2000_s,
        })
    {
        return Err(invalid_input(field, "not strictly increasing"));
    }
    Ok(out)
}

/// The scored epochs of one satellite before the clock datum is applied.
struct ScoredSatellite {
    satellite: GnssSatelliteId,
    origin_j2000_s: Option<f64>,
    orbit_regime: Option<OrbitRegime>,
    sisre_weights: Option<SisreWeights>,
    samples: Vec<Sample>,
    coverage: ScoreCoverage,
}

#[allow(clippy::too_many_arguments)]
fn score_satellite(
    source: &dyn OrbitSource,
    reference: &Sp3,
    sat: GnssSatelliteId,
    epochs: &[EvalEpoch],
    options: &OrbitScoreOptions,
    treatment: FrameTreatment,
    reference_evaluation: (bool, &ReferenceVelocity<'_>),
    cached_orientations: &mut [Option<EarthOrientation>],
) -> Result<ScoredSatellite, OrbitScoreError> {
    let origin_j2000_s = source.prediction_origin_j2000_s(sat);
    if origin_j2000_s.is_some_and(|origin| !origin.is_finite()) {
        return Err(invalid_input("prediction_origin", "not finite"));
    }

    let mut out = ScoredSatellite {
        satellite: sat,
        origin_j2000_s,
        orbit_regime: None,
        sisre_weights: None,
        samples: Vec::new(),
        coverage: ScoreCoverage {
            epochs: epochs.len(),
            ..ScoreCoverage::default()
        },
    };

    // Reasons that hold for the satellite as a whole come before any epoch's:
    // a product with nothing for it, then a source with no prediction origin
    // for it. Whether a product has the satellite at all does not depend on the
    // instant it is asked at.
    let satellite_gap = epochs.first().and_then(|first| {
        let t = first.t_j2000_s;
        if let Err(Error::UnknownSatellite(_)) = reference.position_at_j2000_seconds(sat, t) {
            Some(Gap::MissingSatellite {
                product: ScoredProduct::Reference,
            })
        } else if let Err(Error::UnknownSatellite(_)) = source.state_at_j2000_s(sat, t) {
            Some(Gap::MissingSatellite {
                product: ScoredProduct::Source,
            })
        } else if origin_j2000_s.is_none() {
            Some(Gap::NoPredictionOrigin)
        } else {
            None
        }
    });
    if let Some(gap) = satellite_gap {
        if options.gaps == GapPolicy::Refuse {
            if let Some(error) = gap_error(&gap, sat, 0) {
                return Err(error);
            }
        }
        for _ in epochs {
            count_gap(&mut out.coverage, &gap);
        }
        return Ok(out);
    }
    let Some(origin_j2000_s) = origin_j2000_s else {
        return Ok(out);
    };
    let scale = reference.header.time_scale;
    let origin_civil = if matches!(scale, TimeScale::Utc | TimeScale::Glonasst) {
        source
            .prediction_origin_instant(sat)
            .map(|instant| {
                let seconds = seconds_in_scale(&instant, scale, "prediction_origin", 0)?;
                civil_record_offset(instant, seconds).ok_or_else(|| {
                    invalid_input(
                        "prediction_origin",
                        "not representable on a continuous time axis",
                    )
                })
            })
            .transpose()?
    } else {
        None
    };

    let available_records = match reference_evaluation.1 {
        ReferenceVelocity::FiniteDifference => Vec::new(),
        ReferenceVelocity::Hermite { epochs, .. } => epochs
            .iter()
            .copied()
            .enumerate()
            .filter_map(|(index, time)| reference.state(sat, index).ok().map(|state| (time, state)))
            .collect(),
    };
    for (epoch_index, epoch) in epochs.iter().enumerate() {
        let elapsed = epoch
            .continuous
            .zip(origin_civil)
            .map(|(epoch, origin)| epoch.minus(origin));
        let bin = bin_index(
            &options.horizon_bin_edges_s,
            epoch.t_j2000_s - origin_j2000_s,
            elapsed,
        );
        let evaluated = evaluate(
            source,
            reference,
            sat,
            epoch_index,
            epoch,
            bin,
            options,
            treatment,
            (
                reference_evaluation.0,
                reference_evaluation.1,
                &available_records,
            ),
            cached_orientations,
        )?;
        match evaluated {
            Ok((sample, inertial_velocity_m_s, reference_position_m)) => {
                if out.sisre_weights.is_none() {
                    let (regime, weights) = resolve_weights(
                        sat,
                        options.sisre_weights,
                        reference_position_m,
                        inertial_velocity_m_s,
                    )?;
                    out.orbit_regime = regime;
                    out.sisre_weights = Some(weights);
                }
                out.samples.push(sample);
                out.coverage.scored += 1;
            }
            Err(gap) => {
                if options.gaps == GapPolicy::Refuse {
                    if let Some(error) = gap_error(&gap, sat, epoch_index) {
                        return Err(error);
                    }
                }
                count_gap(&mut out.coverage, &gap);
            }
        }
    }
    Ok(out)
}

/// The SISRE weights of a satellite, with the orbit regime where the weights
/// are looked up by it.
pub(crate) fn resolve_weights(
    sat: GnssSatelliteId,
    selection: SisreWeightSelection,
    reference_position_m: [f64; 3],
    inertial_velocity_m_s: [f64; 3],
) -> Result<(Option<OrbitRegime>, SisreWeights), OrbitScoreError> {
    match selection {
        SisreWeightSelection::Fixed(weights) => Ok((None, weights)),
        SisreWeightSelection::Montenbruck2018 => {
            let regime =
                OrbitRegime::from_inertial_state(reference_position_m, inertial_velocity_m_s)
                    .ok_or(OrbitScoreError::UndeterminedOrbitRegime { satellite: sat })?;
            let weights = SisreWeights::montenbruck_2018(sat.system, regime).ok_or(
                OrbitScoreError::NoSisreWeights {
                    satellite: sat,
                    regime,
                },
            )?;
            Ok((Some(regime), weights))
        }
    }
}

fn count_gap(coverage: &mut ScoreCoverage, gap: &Gap) {
    match gap {
        Gap::OutsideHorizonBins => coverage.outside_horizon_bins += 1,
        Gap::NoPredictionOrigin => coverage.no_prediction_origin += 1,
        Gap::MissingSatellite {
            product: ScoredProduct::Source,
        } => coverage.source_satellite_missing += 1,
        Gap::MissingSatellite {
            product: ScoredProduct::Reference,
        } => coverage.reference_satellite_missing += 1,
        Gap::MissingEpoch {
            product: ScoredProduct::Source,
            ..
        } => coverage.source_epoch_missing += 1,
        Gap::MissingEpoch {
            product: ScoredProduct::Reference,
            ..
        } => coverage.reference_epoch_missing += 1,
    }
}

/// The typed error a gap is refused with, or `None` for an epoch outside the
/// horizon bins.
fn gap_error(gap: &Gap, sat: GnssSatelliteId, epoch_index: usize) -> Option<OrbitScoreError> {
    match gap {
        Gap::OutsideHorizonBins => None,
        Gap::NoPredictionOrigin => Some(OrbitScoreError::NoPredictionOrigin { satellite: sat }),
        Gap::MissingSatellite { product } => Some(OrbitScoreError::MissingSatellite {
            product: *product,
            satellite: sat,
        }),
        Gap::MissingEpoch { product, error } => Some(OrbitScoreError::MissingEpoch {
            product: *product,
            satellite: sat,
            epoch_index,
            error: error.clone(),
        }),
    }
}

/// The bin of a prediction horizon: `i` with `edges[i] < horizon <= edges[i + 1]`.
fn bin_index(edges: &[f64], nominal_s: f64, elapsed: Option<Offset>) -> Option<usize> {
    let horizon_s = elapsed.map_or(nominal_s, Offset::as_seconds);
    let below = edges.partition_point(|&edge| {
        edge < horizon_s
            || (edge == horizon_s
                && elapsed.is_some_and(|elapsed| {
                    Offset::from_seconds(edge).is_some_and(|edge| edge < elapsed)
                }))
    });
    if below == 0 || below == edges.len() {
        None
    } else {
        Some(below - 1)
    }
}

fn reference_clock_with_relativity(
    reference: &Sp3,
    sat: GnssSatelliteId,
    epoch: &EvalEpoch,
    clock_s: Option<f64>,
    with_relativity: bool,
) -> Option<f64> {
    if with_relativity {
        clock_s.and_then(|clock_s| {
            if reference.header.time_scale == TimeScale::Glonasst {
                let position = reference
                    .position(sat, epoch.instant)
                    .ok()?
                    .position
                    .as_array();
                return crate::sp3::peph2pos_relativity_s(position, || {
                    reference.position_at_instant_offset(
                        sat,
                        epoch.instant,
                        crate::rinex_nav::EPHPOS_STEP_S,
                    )
                })
                .map(|term| clock_s + term);
            }
            match ObservableEphemerisSource::clock_relativity_s(reference, sat, epoch.t_j2000_s) {
                crate::spp::ClockRelativity::Term(term_s) => Some(clock_s + term_s),
                crate::spp::ClockRelativity::NotApplicable => Some(clock_s),
                crate::spp::ClockRelativity::Unavailable => None,
            }
        })
    } else {
        clock_s
    }
}

#[allow(clippy::type_complexity)]
fn reference_hermite_state(
    satellite: GnssSatelliteId,
    grid: &[Offset],
    records: &[(Offset, Sp3State)],
    t: Offset,
) -> Result<([f64; 3], [f64; 3], Option<Option<f64>>), Error> {
    const POINTS: usize = 11;
    let upper = records.partition_point(|&(sample, _)| sample <= t);
    let exact = records[..upper].last().filter(|(sample, _)| *sample == t);
    if exact.is_none() && grid.binary_search(&t).is_ok() {
        return Err(Error::UnknownSatellite(satellite));
    }
    let count = records.len().min(POINTS);
    if count < 2 {
        return Err(Error::EpochOutOfRange);
    }
    let floor = upper.saturating_sub(1);
    let first = floor
        .saturating_sub((count - 1) / 2)
        .min(records.len() - count);
    let mut interpolant = Hermite::<3, POINTS>::default();
    for (epoch, state) in &records[first..first + count] {
        interpolant.add(epoch.minus(t).as_seconds(), state.position.as_array(), None);
    }
    let (position, velocity) = interpolant.evaluate();
    match exact {
        Some((_, state)) => Ok((state.position.as_array(), velocity, Some(state.clock_s))),
        None => Ok((position, velocity, None)),
    }
}

/// Score one satellite at one epoch: the sample with the inertial reference
/// velocity and reference position it was formed from, or the reason there is
/// none.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
fn evaluate(
    source: &dyn OrbitSource,
    reference: &Sp3,
    sat: GnssSatelliteId,
    epoch_index: usize,
    epoch: &EvalEpoch,
    bin: Option<usize>,
    options: &OrbitScoreOptions,
    treatment: FrameTreatment,
    (with_relativity, velocity, available_records): (
        bool,
        &ReferenceVelocity<'_>,
        &[(Offset, Sp3State)],
    ),
    cached_orientations: &mut [Option<EarthOrientation>],
) -> Result<Result<(Sample, [f64; 3], [f64; 3]), Gap>, OrbitScoreError> {
    let t = epoch.t_j2000_s;
    let glonass = reference.header.time_scale == TimeScale::Glonasst;
    let Some(bin) = bin else {
        return Ok(Err(Gap::OutsideHorizonBins));
    };

    let (reference_position_m, earth_fixed_velocity_m_s, reference_clock_s) = match velocity {
        ReferenceVelocity::FiniteDifference => {
            let reference_state = if glonass {
                reference.position(sat, epoch.instant).map(|state| {
                    let position = state.position.as_array();
                    let clock = reference_clock_with_relativity(
                        reference,
                        sat,
                        epoch,
                        state.clock_s,
                        with_relativity,
                    );
                    (position, clock)
                })
            } else {
                reference_state_at(reference, sat, t, with_relativity)
            };
            let (position, clock_s) = match reference_state {
                Ok(state) => state,
                Err(error) => {
                    return Ok(Err(Gap::MissingEpoch {
                        product: ScoredProduct::Reference,
                        error,
                    }));
                }
            };
            let (minus, plus) = velocity_instants(t, options.velocity_half_step_s);
            let position_at = |seconds| {
                if glonass {
                    reference
                        .position_at_instant_offset(sat, epoch.instant, seconds - t)
                        .ok()
                } else {
                    reference_position_at(reference, sat, seconds)
                }
            };
            let Some(vel) = reference_velocity(
                position_at(plus),
                position_at(minus),
                position,
                t,
                (minus, plus),
            ) else {
                return Ok(Err(Gap::MissingEpoch {
                    product: ScoredProduct::Reference,
                    error: Error::EpochOutOfRange,
                }));
            };
            (position, vel, clock_s)
        }
        ReferenceVelocity::Hermite { epochs, .. } => {
            let continuous = epoch.continuous.expect("continuous evaluation epoch");
            let in_range = epochs
                .first()
                .zip(epochs.last())
                .is_some_and(|(&first, &last)| continuous >= first && continuous <= last);
            if !in_range {
                return Ok(Err(Gap::MissingEpoch {
                    product: ScoredProduct::Reference,
                    error: Error::EpochOutOfRange,
                }));
            }
            let (position, vel, record_clock) =
                match reference_hermite_state(sat, epochs, available_records, continuous) {
                    Ok(state) => state,
                    Err(error) => {
                        return Ok(Err(Gap::MissingEpoch {
                            product: ScoredProduct::Reference,
                            error,
                        }));
                    }
                };
            let clock_s = record_clock
                .unwrap_or_else(|| reference.clock_at_continuous_offset(sat, continuous, epochs));
            let clock_s =
                reference_clock_with_relativity(reference, sat, epoch, clock_s, with_relativity);
            (position, vel, clock_s)
        }
    };

    let source_state = match velocity {
        ReferenceVelocity::FiniteDifference if !glonass => source.state_at_j2000_s(sat, t),
        _ => source.state_at_record_instant(sat, epoch.instant, t),
    };
    let state = match source_state {
        Ok(state) => state,
        Err(error) => {
            return Ok(Err(Gap::MissingEpoch {
                product: ScoredProduct::Source,
                error,
            }));
        }
    };
    if !finite3(state.position_ecef_m) || state.clock_s.is_some_and(|clock| !clock.is_finite()) {
        return Err(OrbitScoreError::NonFiniteSourceState {
            satellite: sat,
            epoch_index,
        });
    }
    let source_position_m = match treatment {
        FrameTreatment::AsStated => state.position_ecef_m,
        FrameTreatment::Helmert { from, to } => {
            let position = TerrestrialPositionM::from_array(state.position_ecef_m)
                .map_err(OrbitScoreError::FrameTransform)?;
            frame_catalog::transform(position, None, from, to, sp3_decimal_year(epoch.instant))
                .map_err(OrbitScoreError::FrameTransform)?
                .position
                .as_array()
        }
    };

    let nominal_inertial_velocity =
        add_earth_rotation(reference_position_m, earth_fixed_velocity_m_s);
    let (difference, regime_position, regime_velocity) = match velocity {
        ReferenceVelocity::FiniteDifference => {
            let triad_velocity = match options.triad {
                TriadVelocity::Inertial => nominal_inertial_velocity,
                TriadVelocity::EarthFixed => earth_fixed_velocity_m_s,
            };
            if !finite3(triad_velocity) || !triad_is_defined(reference_position_m, triad_velocity) {
                return Err(OrbitScoreError::DegenerateReferenceState {
                    satellite: sat,
                    epoch_index,
                });
            }
            let difference = orbit_difference(
                source_position_m,
                state.clock_s,
                reference_position_m,
                reference_clock_s,
                triad_velocity,
            );
            (difference, reference_position_m, nominal_inertial_velocity)
        }
        ReferenceVelocity::Hermite { orientation, .. } => {
            let d = sub3(source_position_m, reference_position_m);
            if !finite3(d) {
                return Err(OrbitScoreError::NonFiniteResult { satellite: sat });
            }
            let (delta, r, v, regime_velocity) = if options.triad == TriadVelocity::Inertial {
                let orientation = match cached_orientations[epoch_index] {
                    Some(orientation) => orientation,
                    None => {
                        let source = orientation.ok_or_else(|| {
                            invalid_input("orientation_at", "required for an inertial frame")
                        })?;
                        let orientation = source
                            .evaluate(*epoch)
                            .map_err(OrbitScoreError::EarthOrientation)?;
                        cached_orientations[epoch_index] = Some(orientation);
                        orientation
                    }
                };
                let (r, v) = orientation
                    .itrf_to_gcrf_state_km(reference_position_m, earth_fixed_velocity_m_s)
                    .map_err(OrbitScoreError::EarthOrientation)?;
                let delta = orientation
                    .itrf_to_gcrf_vector(d)
                    .map_err(|_| OrbitScoreError::NonFiniteResult { satellite: sat })?;
                (delta, r, v, v)
            } else {
                (
                    d,
                    reference_position_m,
                    earth_fixed_velocity_m_s,
                    nominal_inertial_velocity,
                )
            };
            if !finite3(v) || !triad_is_defined(r, v) {
                return Err(OrbitScoreError::DegenerateReferenceState {
                    satellite: sat,
                    epoch_index,
                });
            }
            let [radial, along, cross] = local_orbital_components(delta, r, v, false);
            let difference = OrbitDifference {
                orbit_3d: scaled_norm3(d),
                radial,
                along,
                cross,
                clock_m: state
                    .clock_s
                    .zip(reference_clock_s)
                    .map(|(s, r)| (s - r) * C_M_S),
            };
            (difference, r, regime_velocity)
        }
    };
    let finite = difference.orbit_3d.is_finite()
        && difference.radial.is_finite()
        && difference.along.is_finite()
        && difference.cross.is_finite()
        && difference.clock_m.is_none_or(f64::is_finite);
    if !finite {
        return Err(OrbitScoreError::NonFiniteResult { satellite: sat });
    }

    Ok(Ok((
        Sample {
            epoch_index,
            bin,
            components: RtnComponents {
                radial_m: difference.radial,
                transverse_m: difference.along,
                normal_m: difference.cross,
            },
            orbit_3d_m: difference.orbit_3d,
            clock_m: difference.clock_m,
        },
        regime_velocity,
        regime_position,
    )))
}

/// The error series of one horizon bin, in the order the samples were scored.
#[derive(Debug, Clone, Default)]
struct BinSeries {
    radial: Vec<f64>,
    transverse: Vec<f64>,
    normal: Vec<f64>,
    orbit_3d: Vec<f64>,
    sisre_orbit: Vec<f64>,
    clock: Vec<f64>,
    sisre: Vec<f64>,
}

impl BinSeries {
    fn extend(&mut self, other: &BinSeries) {
        self.radial.extend_from_slice(&other.radial);
        self.transverse.extend_from_slice(&other.transverse);
        self.normal.extend_from_slice(&other.normal);
        self.orbit_3d.extend_from_slice(&other.orbit_3d);
        self.sisre_orbit.extend_from_slice(&other.sisre_orbit);
        self.clock.extend_from_slice(&other.clock);
        self.sisre.extend_from_slice(&other.sisre);
    }
}

/// RMS, mean and largest magnitude of a series; `None` for an empty one, as
/// [`rms`], [`mean`] and [`max_abs`] fold them.
pub(crate) fn error_stats(values: &[f64]) -> Option<ErrorStats> {
    if values.is_empty() {
        return None;
    }
    Some(ErrorStats {
        rms_m: rms(values),
        mean_m: mean(values),
        max_abs_m: max_abs(values),
    })
}

/// The statistics of every bin, or `None` when one of them is not finite.
fn bin_stats(edges: &[f64], series: &[BinSeries]) -> Option<Vec<HorizonBinStats>> {
    let mut out = Vec::with_capacity(series.len());
    for (index, bin) in series.iter().enumerate() {
        let stats = HorizonBinStats {
            horizon_start_s: edges[index],
            horizon_end_s: edges[index + 1],
            count: bin.radial.len(),
            radial: error_stats(&bin.radial),
            transverse: error_stats(&bin.transverse),
            normal: error_stats(&bin.normal),
            orbit_3d: error_stats(&bin.orbit_3d),
            sisre_orbit: error_stats(&bin.sisre_orbit),
            clock_count: bin.clock.len(),
            clock: error_stats(&bin.clock),
            sisre: error_stats(&bin.sisre),
        };
        let all = [
            stats.radial,
            stats.transverse,
            stats.normal,
            stats.orbit_3d,
            stats.sisre_orbit,
            stats.clock,
            stats.sisre,
        ];
        let finite = all.iter().flatten().all(|stats| {
            stats.rms_m.is_finite() && stats.mean_m.is_finite() && stats.max_abs_m.is_finite()
        });
        if !finite {
            return None;
        }
        out.push(stats);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gps(prn: u8) -> GnssSatelliteId {
        GnssSatelliteId::new(GnssSystem::Gps, prn).expect("valid satellite")
    }

    /// A circular orbit of radius `radius_m` inclined by `inclination_rad`,
    /// at the ascending node: position on the x-axis, velocity in the y-z plane.
    fn circular_state(radius_m: f64, inclination_rad: f64) -> ([f64; 3], [f64; 3]) {
        let speed = (MU_EARTH * 1.0e9 / radius_m).sqrt();
        (
            [radius_m, 0.0, 0.0],
            [
                0.0,
                speed * libm::cos(inclination_rad),
                speed * libm::sin(inclination_rad),
            ],
        )
    }

    #[test]
    fn horizon_bins_are_open_below_and_closed_above() {
        let edges = [0.0, 10.0, 20.0];
        assert_eq!(bin_index(&edges, -1.0, None), None);
        assert_eq!(bin_index(&edges, 0.0, None), None);
        assert_eq!(bin_index(&edges, 1.0e-9, None), Some(0));
        assert_eq!(bin_index(&edges, 10.0, None), Some(0));
        assert_eq!(bin_index(&edges, 10.000_001, None), Some(1));
        assert_eq!(bin_index(&edges, 20.0, None), Some(1));
        assert_eq!(bin_index(&edges, 20.000_001, None), None);
    }

    #[test]
    fn continuous_horizon_keeps_a_nanosecond_past_a_bin_edge() {
        let seconds = 500_000_000;
        let edge = seconds as f64;
        let edges = [0.0, edge, edge + 1.0];
        let after = Offset::from_parts(seconds, 1_000_000_000).unwrap();
        assert_eq!(after.as_seconds(), edge);
        assert_eq!(
            bin_index(&edges, edge, Some(Offset::seconds(seconds))),
            Some(0)
        );
        assert_eq!(bin_index(&edges, edge, Some(after)), Some(1));
    }

    #[test]
    fn error_stats_are_rms_mean_and_largest_magnitude() {
        assert_eq!(error_stats(&[]), None);
        let stats = error_stats(&[3.0, -4.0]).expect("stats");
        assert_eq!(stats.rms_m, 12.5_f64.sqrt());
        assert_eq!(stats.mean_m, -0.5);
        assert_eq!(stats.max_abs_m, 4.0);
        for values in [&[-0.0][..], &[-0.0, -0.0]] {
            let stats = error_stats(values).expect("stats");
            assert_eq!(stats.mean_m.to_bits(), 0.0_f64.to_bits());
        }
        let stats = error_stats(&[-0.0, 0.0]).expect("stats");
        assert_eq!(stats.mean_m.to_bits(), 0.0_f64.to_bits());
    }

    #[test]
    fn per_epoch_median_needs_the_minimum_count() {
        let entries = [(0, 1.0), (0, 3.0), (1, 5.0), (2, 4.0), (2, 2.0), (2, 9.0)];
        assert_eq!(
            median_by_epoch(entries, 4, 2),
            vec![Some(2.0), None, Some(4.0), None]
        );
        assert_eq!(
            median_by_epoch(entries, 4, 1),
            vec![Some(2.0), Some(5.0), Some(4.0), None]
        );
    }

    #[test]
    fn sisre_weights_are_projections() {
        assert!(SisreWeights::new(0.98, 1.0 / 49.0).is_ok());
        assert!(SisreWeights::new(0.0, 0.0).is_ok());
        assert!(SisreWeights::new(1.0, 1.0).is_ok());
        for (radial, transverse_normal_squared) in [
            (f64::NAN, 0.02),
            (-0.1, 0.02),
            (1.1, 0.02),
            (0.98, f64::INFINITY),
            (0.98, -0.02),
            (0.98, 1.5),
        ] {
            assert!(matches!(
                SisreWeights::new(radial, transverse_normal_squared),
                Err(OrbitScoreError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn published_weight_rows() {
        let row = |system, regime| {
            SisreWeights::montenbruck_2018(system, regime)
                .map(|w| (w.radial(), w.transverse_normal_squared()))
        };
        assert_eq!(
            row(GnssSystem::Gps, OrbitRegime::Meo),
            Some((0.98, 1.0 / 49.0))
        );
        assert_eq!(
            row(GnssSystem::Glonass, OrbitRegime::Meo),
            Some((0.98, 1.0 / 45.0))
        );
        assert_eq!(
            row(GnssSystem::Galileo, OrbitRegime::Meo),
            Some((0.98, 1.0 / 61.0))
        );
        assert_eq!(
            row(GnssSystem::BeiDou, OrbitRegime::Meo),
            Some((0.98, 1.0 / 54.0))
        );
        for system in [
            GnssSystem::BeiDou,
            GnssSystem::Qzss,
            GnssSystem::Navic,
            GnssSystem::Sbas,
        ] {
            for regime in [OrbitRegime::Igso, OrbitRegime::Geo] {
                assert_eq!(row(system, regime), Some((0.99, 1.0 / 126.0)), "{system:?}");
            }
        }
        assert_eq!(row(GnssSystem::Gps, OrbitRegime::Geo), None);
        assert_eq!(row(GnssSystem::Qzss, OrbitRegime::Meo), None);
        assert_eq!(row(GnssSystem::Sbas, OrbitRegime::Meo), None);
    }

    // SISRE(orb) = sqrt(w_R^2 R^2 + w_AC^2 (T^2 + N^2)) and
    // SISRE = sqrt((w_R R - c dt)^2 + w_AC^2 (T^2 + N^2)).
    #[test]
    fn sisre_follows_the_published_formula() {
        let weights = SisreWeights::new(0.98, 1.0 / 49.0).expect("weights");
        let components = |radial_m, transverse_m, normal_m| RtnComponents {
            radial_m,
            transverse_m,
            normal_m,
        };
        // `w_AC^2 = 1/49` is not exact in binary, so `7^2 / 49` is within an
        // ulp of one.
        let close = |a: f64, b: f64| (a - b).abs() <= 2.0 * f64::EPSILON;
        let orbit_only = |c| weights.orbit_only_m(c).expect("finite");
        let with_clock = |c, clock| weights.with_clock_m(c, clock).expect("finite");
        assert_eq!(orbit_only(components(1.0, 0.0, 0.0)), 0.98);
        assert!(close(orbit_only(components(0.0, 7.0, 0.0)), 1.0));
        assert!(close(orbit_only(components(0.0, 0.0, -7.0)), 1.0));
        assert_eq!(with_clock(components(1.0, 0.0, 0.0), 0.98), 0.0);
        assert_eq!(with_clock(components(0.0, 0.0, 0.0), -1.5), 1.5);
        let (r, t, n, clock) = (0.3, -1.2, 0.8, 0.5);
        let orbit = ((0.98 * r) * (0.98 * r) + (t * t + n * n) / 49.0_f64).sqrt();
        let expected =
            ((0.98 * r - clock) * (0.98 * r - clock) + (t * t + n * n) / 49.0_f64).sqrt();
        assert!((orbit_only(components(r, t, n)) - orbit).abs() < 1.0e-15);
        assert!((with_clock(components(r, t, n), clock) - expected).abs() < 1.0e-15);

        let refused = |result: Result<f64, OrbitScoreError>| {
            matches!(result, Err(OrbitScoreError::InvalidInput { .. }))
        };
        assert!(refused(weights.orbit_only_m(components(
            f64::NAN,
            0.0,
            0.0
        ))));
        assert!(refused(
            weights.with_clock_m(components(0.0, 0.0, 0.0), f64::INFINITY)
        ));
        // Only an error beyond the largest `f64` is refused.
        let unit = SisreWeights::new(1.0, 1.0).expect("weights");
        assert!(refused(
            unit.orbit_only_m(components(1.5e308, 1.5e308, 0.0))
        ));
        assert!(refused(
            unit.with_clock_m(components(1.5e308, 0.0, 0.0), -1.5e308)
        ));
    }

    // Every error that is a finite number is returned, whatever the squares of
    // its components do: a zero weight drops its components however large,
    // and neither a huge nor a tiny error is lost to overflow or underflow.
    #[test]
    fn sisre_keeps_every_finite_error() {
        let components = |radial_m, transverse_m, normal_m| RtnComponents {
            radial_m,
            transverse_m,
            normal_m,
        };
        let radial_only = SisreWeights::new(0.98, 0.0).expect("weights");
        assert_eq!(
            radial_only.orbit_only_m(components(1.0, 1.0e200, 0.0)),
            Ok(0.98)
        );
        assert_eq!(
            radial_only.with_clock_m(components(1.0, 0.0, -1.0e300), 0.5),
            Ok(0.98 - 0.5)
        );

        let weights = SisreWeights::new(0.98, 1.0 / 49.0).expect("weights");
        for radial_m in [1.0e300, 1.0e-200, -3.0e-310] {
            assert_eq!(
                weights.orbit_only_m(components(radial_m, 0.0, 0.0)),
                Ok((0.98 * radial_m).abs()),
                "{radial_m:e}"
            );
        }
        assert_eq!(
            weights.with_clock_m(components(1.0e200, 0.0, 0.0), 0.0),
            Ok(0.98e200)
        );
        // `T = 7e200` with `w_AC = 1/7`: one meter per 1e-200 meters, to the
        // rounding of `sqrt(1/49)`.
        let transverse = weights
            .orbit_only_m(components(0.0, 7.0e200, 0.0))
            .expect("finite");
        assert!((transverse / 1.0e200 - 1.0).abs() <= 4.0 * f64::EPSILON);
        let tiny = weights
            .orbit_only_m(components(0.0, 0.0, 7.0e-200))
            .expect("finite");
        assert!((tiny / 1.0e-200 - 1.0).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn orbit_regimes_of_navigation_orbits() {
        let degree = core::f64::consts::PI / 180.0;
        let (r, v) = circular_state(26_560_000.0, 55.0 * degree);
        assert_eq!(
            OrbitRegime::from_inertial_state(r, v),
            Some(OrbitRegime::Meo)
        );
        let (r, v) = circular_state(29_600_000.0, 56.0 * degree);
        assert_eq!(
            OrbitRegime::from_inertial_state(r, v),
            Some(OrbitRegime::Meo)
        );
        let (r, v) = circular_state(42_164_000.0, 1.5 * degree);
        assert_eq!(
            OrbitRegime::from_inertial_state(r, v),
            Some(OrbitRegime::Geo)
        );
        let (r, v) = circular_state(42_164_000.0, 55.0 * degree);
        assert_eq!(
            OrbitRegime::from_inertial_state(r, v),
            Some(OrbitRegime::Igso)
        );
        // Retrograde equatorial is not geostationary.
        let (r, v) = circular_state(42_164_000.0, 179.0 * degree);
        assert_eq!(
            OrbitRegime::from_inertial_state(r, v),
            Some(OrbitRegime::Igso)
        );
        // Escape speed and beyond: no bound orbit.
        let (r, v) = circular_state(26_560_000.0, 55.0 * degree);
        let escape = [v[0] * 1.5, v[1] * 1.5, v[2] * 1.5];
        assert_eq!(OrbitRegime::from_inertial_state(r, escape), None);
        assert_eq!(OrbitRegime::from_inertial_state([0.0; 3], v), None);
        assert_eq!(
            OrbitRegime::from_inertial_state([f64::NAN, 0.0, 0.0], v),
            None
        );
    }

    #[test]
    fn weights_resolve_by_regime_or_refuse() {
        let degree = core::f64::consts::PI / 180.0;
        let (r, v) = circular_state(26_560_000.0, 55.0 * degree);
        let (regime, weights) =
            resolve_weights(gps(1), SisreWeightSelection::Montenbruck2018, r, v).expect("GPS");
        assert_eq!(regime, Some(OrbitRegime::Meo));
        assert_eq!(weights.radial(), 0.98);

        let qzss = GnssSatelliteId::new(GnssSystem::Qzss, 1).expect("valid satellite");
        assert_eq!(
            resolve_weights(qzss, SisreWeightSelection::Montenbruck2018, r, v),
            Err(OrbitScoreError::NoSisreWeights {
                satellite: qzss,
                regime: OrbitRegime::Meo,
            })
        );
        let escape = [v[0] * 2.0, v[1] * 2.0, v[2] * 2.0];
        assert_eq!(
            resolve_weights(gps(1), SisreWeightSelection::Montenbruck2018, r, escape),
            Err(OrbitScoreError::UndeterminedOrbitRegime { satellite: gps(1) })
        );
        let fixed = SisreWeights::new(0.5, 0.25).expect("weights");
        assert_eq!(
            resolve_weights(qzss, SisreWeightSelection::Fixed(fixed), r, escape),
            Ok((None, fixed))
        );
    }

    #[test]
    fn rtn_components_of_a_circular_orbit() {
        let (r, v) = circular_state(26_560_000.0, 0.0);
        // Radial is +x, transverse +y (the velocity), normal +z.
        let rtn = rtn_components([1.0, 2.0, 3.0], r, v).expect("frame");
        assert_eq!(
            rtn,
            RtnComponents {
                radial_m: 1.0,
                transverse_m: 2.0,
                normal_m: 3.0,
            }
        );
    }

    #[test]
    fn rtn_components_refuse_what_defines_no_frame() {
        let (r, v) = circular_state(26_560_000.0, 0.0);
        let field = |result: Result<RtnComponents, OrbitScoreError>| match result {
            Err(OrbitScoreError::InvalidInput { field, .. }) => field,
            other => panic!("expected InvalidInput, got {other:?}"),
        };
        assert_eq!(
            field(rtn_components([f64::NAN, 0.0, 0.0], r, v)),
            "difference_m"
        );
        assert_eq!(
            field(rtn_components([0.0; 3], [f64::INFINITY, 0.0, 0.0], v)),
            "position_m"
        );
        assert_eq!(
            field(rtn_components([0.0; 3], r, [0.0, f64::NAN, 0.0])),
            "velocity_m_s"
        );
        assert_eq!(field(rtn_components([0.0; 3], [0.0; 3], v)), "position_m");
        assert_eq!(
            field(rtn_components([0.0; 3], r, [3.0, 0.0, 0.0])),
            "position_m"
        );
        assert_eq!(field(rtn_components([0.0; 3], r, [0.0; 3])), "position_m");
        // Components of the diagonal of a huge difference overflow.
        let diagonal = [1.0e7, 1.0e7, 0.0];
        assert_eq!(
            field(rtn_components([1.5e308, 1.5e308, 0.0], diagonal, v)),
            "difference_m"
        );
    }

    // The frame depends on the directions of `r` and `v` alone. A state whose
    // squares or cross product overflow or underflow has the frame of the same
    // directions at ordinary magnitudes, bit for bit, since the vectors are
    // scaled by powers of two.
    #[test]
    fn rtn_components_hold_for_states_of_any_magnitude() {
        let d = [1.0, 2.0, 3.0];
        let close = |rtn: RtnComponents| {
            [
                (rtn.radial_m, 1.0),
                (rtn.transverse_m, 2.0),
                (rtn.normal_m, 3.0),
            ]
            .iter()
            .all(|(got, want)| (got - want).abs() <= 4.0 * f64::EPSILON * want)
        };
        for (r, v) in [
            ([1.0e80, 0.0, 0.0], [0.0, 1.0e80, 0.0]),
            ([1.0e200, 0.0, 0.0], [0.0, 1.0, 0.0]),
            ([1.0e-200, 0.0, 0.0], [0.0, 1.0e-200, 0.0]),
            ([1.0e300, 0.0, 0.0], [0.0, 1.0e-300, 0.0]),
        ] {
            let rtn = rtn_components(d, r, v).expect("defined frame");
            assert!(close(rtn), "r {r:?}, v {v:?}: {rtn:?}");
        }

        let r = [2.0e7, -1.5e7, 0.9e7];
        let v = [1.2e3, 2.9e3, -0.4e3];
        let d = [0.31, -1.07, 2.25];
        let expected = rtn_components(d, r, v).expect("defined frame");
        for (r_exponent, v_exponent, d_exponent) in [(800, -900, 0), (-900, 800, 0), (0, 0, 1000)] {
            let scaled = |x: [f64; 3], exponent| x.map(|c| libm::scalbn(c, exponent));
            let rtn = rtn_components(
                scaled(d, d_exponent),
                scaled(r, r_exponent),
                scaled(v, v_exponent),
            )
            .expect("defined frame");
            let unscaled = RtnComponents {
                radial_m: libm::scalbn(rtn.radial_m, -d_exponent),
                transverse_m: libm::scalbn(rtn.transverse_m, -d_exponent),
                normal_m: libm::scalbn(rtn.normal_m, -d_exponent),
            };
            assert_eq!(unscaled, expected, "{r_exponent} {v_exponent} {d_exponent}");
        }
    }

    // A velocity within a hair of the position still defines a plane; the
    // frame stays orthonormal, so the difference keeps its length.
    #[test]
    fn rtn_components_stay_a_rotation_near_a_radial_velocity() {
        let r = [1.3e7, 1.7e7, 1.1e7];
        let d = [0.7, -0.2, 1.9];
        let length = |x: [f64; 3]| libm::hypot(libm::hypot(x[0], x[1]), x[2]);
        for tilt in [1.0e-3, 1.0e-8, 1.0e-12, 1.0e-15] {
            let v = [1.3e3 * (1.0 + tilt), 1.7e3, 1.1e3 * (1.0 - tilt)];
            let rtn = rtn_components(d, r, v).expect("defined frame");
            let kept = length([rtn.radial_m, rtn.transverse_m, rtn.normal_m]);
            assert!(
                (kept - length(d)).abs() <= 8.0 * f64::EPSILON * length(d),
                "tilt {tilt:e}: {kept} vs {}",
                length(d)
            );
        }
    }

    // A velocity a hair from the position still defines the plane of the two,
    // however small the angle: `r x v` is formed from the vectors as given, so
    // it neither underflows nor loses the components a scaled vector drops.
    #[test]
    fn rtn_components_hold_a_hair_from_parallel() {
        let d = [1.0, 2.0, 3.0];
        let v = [1.0, 0.0, 0.0];
        // Within `ulps` units in the last place of each expected component (the
        // unit vectors round to a unit in their last place).
        let close = |r: [f64; 3], expected: [f64; 3], ulps: f64| {
            let rtn = rtn_components(d, r, v).expect("defined frame");
            for (got, want) in [rtn.radial_m, rtn.transverse_m, rtn.normal_m]
                .into_iter()
                .zip(expected)
            {
                assert!(
                    (got - want).abs() <= ulps * f64::EPSILON * want.abs(),
                    "r {r:?}: {got} vs {want}"
                );
            }
        };
        // `r = (1, y, 0)`: radial is +x, `r x v = (0, 0, -y)` puts normal along
        // -z, and transverse is -y, whatever the size of `y`.
        for y in [1.0e-200, 1.0e-300, 5.0e-324] {
            close([1.0, y, 0.0], [1.0, -2.0, -3.0], 2.0);
        }
        // Components 2^1992 apart: scaling `r` to its largest component drops
        // the small one, the cross product keeps it.
        close(
            [libm::scalbn(1.0, 996), libm::scalbn(1.0, -996), 0.0],
            [1.0, -2.0, -3.0],
            2.0,
        );
        // Two small components that scaling `r` leaves in the subnormal range,
        // where they keep 45 of their 53 bits: `r x v = (0, 3e-10, -1e-10)`,
        // so normal is `(0, 3, -1) / sqrt(10)` and transverse
        // `(0, -1, -3) / sqrt(10)`.
        let root_ten = libm::sqrt(10.0);
        close(
            [libm::scalbn(1.0, 996), 1.0e-10, 3.0e-10],
            [1.0, -11.0 / root_ten, 3.0 / root_ten],
            4.0,
        );

        // Near parallel at ordinary magnitudes the frame is that of the same
        // directions at any other magnitudes, bit for bit.
        let r = [1.3e7, 1.7e7, 1.1e7];
        let v = [1.3e3 * (1.0 + 1.0e-12), 1.7e3, 1.1e3 * (1.0 - 1.0e-12)];
        let expected = rtn_components(d, r, v).expect("defined frame");
        for (r_exponent, v_exponent) in [(800, -900), (-900, 800), (-1000, -60)] {
            let scaled = |x: [f64; 3], exponent| x.map(|c| libm::scalbn(c, exponent));
            assert_eq!(
                rtn_components(d, scaled(r, r_exponent), scaled(v, v_exponent)),
                Ok(expected),
                "{r_exponent} {v_exponent}"
            );
        }
    }

    #[test]
    fn rtn_components_use_the_finite_norm_near_parallel() {
        let rtn = rtn_components([1.0, 2.0, 3.0], [1.0, 2.7e-162, 0.0], [1.0, 0.0, 0.0])
            .expect("defined frame");
        assert_eq!(
            [rtn.radial_m, rtn.transverse_m, rtn.normal_m].map(f64::to_bits),
            [
                0x3ff1_b7b8_28c0_9620,
                0xc000_0000_0000_0000,
                0xc008_0000_0000_0000
            ],
        );
    }

    fn underflowing_momentum_state() -> ([f64; 3], [f64; 3], [f64; 3]) {
        let d = [0, 0x0000_0500_0000_0086, 0x0039_0113_0000_0000].map(f64::from_bits);
        let b = f64::from_bits(0x0000_003f_f000_0000);
        let r = [f64::from_bits(0x2000_0000_0000_0000), b, b];
        (d, r, [b, 0.0, 0.0])
    }

    // For r = (a, b, b), v = (b, 0, 0), d = (0, y, z), with a, b > 0,
    // the unit momentum is (0, 1, -1) / sqrt(2). The transverse projections
    // are -a(y + z) / sqrt(2(a² + 2b²)) for RTN and -(y + z) / sqrt(2)
    // for TNW. Both round to the same binary64 value here. The momentum
    // projection is (y - z) / sqrt(2), and the first component rounds to zero
    // for RTN (b(y + z) / sqrt(a² + 2b²)) and is zero for TNW.
    const UNDERFLOWING_MOMENTUM_COMPONENTS: [u64; 3] =
        [0, 0x8031_af20_7a94_a89d, 0x8031_ad5b_ee34_a67d];

    #[test]
    fn rtn_components_keep_length_with_underflowing_momentum() {
        let (d, r, v) = underflowing_momentum_state();
        let rtn = rtn_components(d, r, v).expect("defined frame");
        assert_eq!(
            [rtn.radial_m, rtn.transverse_m, rtn.normal_m].map(f64::to_bits),
            UNDERFLOWING_MOMENTUM_COMPONENTS
        );
    }

    #[test]
    fn tnw_components_keep_length_with_underflowing_momentum() {
        let (d, r, v) = underflowing_momentum_state();
        let tnw = tnw_components(d, r, v).expect("defined frame");
        assert_eq!(tnw.map(f64::to_bits), UNDERFLOWING_MOMENTUM_COMPONENTS);
    }

    enum TnwReference {
        Orekit([u64; 3]),
        ExactRotation([u64; 3]),
    }

    // The QSW references and the finite TNW reference are Orekit 13.1.10 /
    // Hipparchus 4.0.3. The other TNW references are the correctly rounded
    // components of the orthonormal frame (unit(v), unit(w × v), w), where
    // w = unit(r × v), evaluated to 400 decimal digits.
    fn assert_orbit_frame(bytes: &[u8], qsw: [u64; 3], tnw: TnwReference) {
        let mut record = [0; 72];
        let len = bytes.len().min(record.len());
        record[..len].copy_from_slice(&bytes[..len]);
        let [d, r, v] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let start = 24 * i + 8 * j;
                f64::from_le_bytes(record[start..start + 8].try_into().unwrap())
            })
        });
        assert!(local_orbital_rotation(r, v, false).is_some());
        assert!(!rtn_length_check_applies(r, v));
        let rtn = rtn_components(d, r, v).expect("defined QSW frame");
        assert_eq!(
            [rtn.radial_m, rtn.transverse_m, rtn.normal_m].map(f64::to_bits),
            qsw
        );

        let observed = tnw_components(d, r, v).expect("defined TNW frame");
        match tnw {
            TnwReference::Orekit(expected) => {
                assert!(local_orbital_rotation(r, v, true).is_some());
                assert_eq!(observed.map(f64::to_bits), expected);
            }
            TnwReference::ExactRotation(expected) => {
                assert!(local_orbital_rotation(r, v, true).is_none());
                assert_unit_orbital_frame(r, v, true);
                for (got, want) in observed.into_iter().zip(expected.map(f64::from_bits)) {
                    // At most three cross products and three normalizations
                    // precede the dot product. In these cases the
                    // contributing products do not substantially cancel. The
                    // bound allows 32 unit roundoffs plus the output spacing.
                    let bound = (16.0 * f64::EPSILON) * want.abs() + f64::from_bits(1);
                    assert!((got - want).abs() <= bound, "{got:e} vs {want:e}");
                }
            }
        }
    }

    fn assert_unit_orbital_frame(r: [f64; 3], v: [f64; 3], tnw: bool) {
        let axes = recovered_orbital_axes(r, v, tnw)
            .expect("defined recovered frame")
            .map(unit_scaled_axis);
        for (i, axis) in axes.into_iter().enumerate() {
            for (j, other) in axes.into_iter().enumerate() {
                let target = f64::from(u8::from(i == j));
                assert!((axis.dot(other).to_f64() - target).abs() <= 4.0 * f64::EPSILON);
            }
        }
        let q = recovered_orbital_quaternion(axes);
        let norm_sq = ScaledF64::lincomb_slice(q.map(|c| (c, c))).to_f64();
        assert!((norm_sq - 1.0).abs() <= 4.0 * f64::EPSILON);
    }

    #[test]
    fn length_check_covers_clean_and_recovered_qsw_frames() {
        assert!(rtn_length_check_applies([1.0, 0.0, 0.0], [0.0, 1.0, 0.0]));
        let (_, r, v) = underflowing_momentum_state();
        assert!(local_orbital_rotation(r, v, false).is_none());
        assert!(rtn_length_check_applies(r, v));
        assert_unit_orbital_frame(r, v, false);
    }

    #[test]
    fn orbit_frame_with_tiny_velocity() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-tiny-velocity"),
            [0x8000_0000_0000_0000, 0xcece_ce79_eae8_9ca0, 0x4ece_cece_cece_cece],
            TnwReference::ExactRotation([0xcece_cece_cece_ce86, 0x00f0_f000_0000_0000, 0x4ece_cece_cece_cece]),
        );
    }

    #[test]
    fn orbit_frame_with_wide_position() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-wide-position"),
            [0x69f6_5580_0000_0000, 0xec6c_6c6c_6c6b_d355, 0x0000_0000_0000_0000],
            TnwReference::ExactRotation([0x0000_0000_0500_0000, 0xec6c_6c6c_6c6c_0000, 0xe395_e835_4cf7_ebf4]),
        );
    }

    #[test]
    fn orbit_frame_with_tiny_difference() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-tiny-difference"),
            [0x8000_0000_0076_c280, 0x0080_0001_53bc_0698, 0x0000_162b_5e7a_8f00],
            TnwReference::ExactRotation([0x0080_0000_fd00_0000, 0x8000_0000_0000_8000, 0x0000_1600_0000_0000]),
        );
    }

    #[test]
    fn orbit_frame_with_overflowing_tnw() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-overflowing-tnw"),
            [0x0000_0000_0000_0000, 0x0000_0500_0005_ab0e, 0x0039_0113_3d05_f0d0],
            TnwReference::ExactRotation([0x0000_0000_0000_0000, 0x8000_0500_0006_4372, 0x0039_0113_3fff_ffec]),
        );
    }

    #[test]
    fn orbit_frame_with_mixed_velocity() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-mixed-velocity"),
            [0x84f4_81ac_e85a_c44e, 0x84f4_8146_4554_8f0b, 0x8419_a8c0_2955_0000],
            TnwReference::ExactRotation([0x0483_aff8_8417_7fc1, 0x04fc_ffe4_44ec_994f, 0x02d6_3efc_1431_f69f]),
        );
    }

    #[test]
    fn orbit_frame_with_subnormal_difference() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-subnormal-difference"),
            [0x0000_0000_3fd0_10fc, 0x8000_0000_003f_d011, 0x8000_0000_00f0_0000],
            TnwReference::Orekit([0x0000_0000_0000_0000, 0x8000_0000_3ff0_00ff, 0x8000_0000_00f0_0000]),
        );
    }

    #[test]
    fn orbit_frame_with_huge_difference() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-huge-difference"),
            [0xfd9b_129a_2a00_0000, 0xfe86_373a_14d5_17c0, 0x7eff_ffe1_d3c4_3a50],
            TnwReference::ExactRotation([0xf57f_f000_75c4_ff8a, 0xfe86_3755_01a3_65ae, 0x7eff_ffe1_9d08_74c8]),
        );
    }

    #[test]
    fn orbit_frame_with_diagonal_position() {
        assert_orbit_frame(
            include_bytes!("../../../fuzz/corpus/fuzz_orbit_scoring/regression-qsw-subnormal-norm-diagonal-position"),
            [0x4ff2_7d98_6fb8_1c5c, 0x4fde_5d7d_4106_bba6, 0xcff8_fc01_853f_3fc2],
            TnwReference::ExactRotation([0x4ff3_6c46_ad1d_c1ea, 0xcfd2_e15e_14c7_6bab, 0xcff8_fc01_8612_c880]),
        );
    }

    // A half step that rounds away at an epoch is refused; one that rounds to
    // another step is divided by the step it rounds to.
    #[test]
    fn velocity_steps_are_the_steps_the_instants_round_to() {
        let t = 831_902_400.0;
        let epoch = |t_j2000_s| EvalEpoch {
            instant: Instant::from_nanos(TimeScale::Gpst, 0),
            t_j2000_s,
            continuous: None,
        };
        assert!(check_velocity_steps(&[epoch(t)], 0.5).is_ok());
        for half_step_s in [1.0e-8, 5.0e-8] {
            assert!(matches!(
                check_velocity_steps(&[epoch(0.0), epoch(t)], half_step_s),
                Err(OrbitScoreError::InvalidInput {
                    field: "velocity_half_step_s",
                    ..
                })
            ));
        }

        // 0.3 s is not a whole number of the 2^-23 s spacing at `t`, so the
        // instants are 0.29999995... s from it. A uniform motion sampled there
        // gives back its velocity; dividing by `2h` would be off by 1.6e-7.
        let (minus, plus) = velocity_instants(t, 0.3);
        assert_ne!(plus - minus, 0.6);
        let velocity = [3_100.0, -1_250.0, 640.0];
        let r0 = [1.5e7, 2.0e7, -0.8e7];
        let at = |instant: f64| {
            let dt = instant - t;
            [
                r0[0] + velocity[0] * dt,
                r0[1] + velocity[1] * dt,
                r0[2] + velocity[2] * dt,
            ]
        };
        for (rp, rm) in [
            (Some(at(plus)), Some(at(minus))),
            (Some(at(plus)), None),
            (None, Some(at(minus))),
        ] {
            let estimate = reference_velocity(rp, rm, r0, t, (minus, plus)).expect("velocity");
            for (got, want) in estimate.iter().zip(velocity) {
                // The positions round at 3.7e-9 m over a 0.3 s step.
                assert!((got - want).abs() <= 3.0e-8, "{got} vs {want}");
            }
        }
        assert_eq!(reference_velocity(None, None, r0, t, (minus, plus)), None);
    }

    // No angular momentum, or so little that the orbit meets the Earth, is no
    // orbit regime; an eccentric orbit that clears the Earth has one.
    #[test]
    fn orbit_regime_needs_an_orbit_that_clears_the_earth() {
        let mu = MU_EARTH * 1.0e9;
        for radius_m in [26_560_000.0, 42_164_000.0, 80_000_000.0] {
            let r = [radius_m, 0.0, 0.0];
            assert_eq!(OrbitRegime::from_inertial_state(r, [0.0; 3]), None);
            assert_eq!(
                OrbitRegime::from_inertial_state(r, [1_000.0, 0.0, 0.0]),
                None
            );
            assert_eq!(
                OrbitRegime::from_inertial_state(r, [1_000.0, 50.0, 0.0]),
                None
            );
        }
        // At apogee 26 000 km: perigee 7 000 km clears the Earth, 6 000 km
        // does not.
        let apogee_m = 26_000_000.0;
        let at_apogee = |perigee_m: f64| {
            let semi_major_axis_m = (apogee_m + perigee_m) / 2.0;
            let speed = (mu * (2.0 / apogee_m - 1.0 / semi_major_axis_m)).sqrt();
            OrbitRegime::from_inertial_state([apogee_m, 0.0, 0.0], [0.0, speed, 0.0])
        };
        assert_eq!(at_apogee(7_000_000.0), Some(OrbitRegime::Meo));
        assert_eq!(at_apogee(6_000_000.0), None);
    }

    // An orbit far larger than a real one keeps its regime: its perigee is
    // formed with no `1 - e` to cancel, and a radius, semi-major axis or
    // perigee beyond the largest `f64` is compared without overflowing first.
    #[test]
    fn orbit_regime_of_orbits_of_any_size() {
        let mu = MU_EARTH * 1.0e9;
        // At 1e25 m, 2e-14 m/s across the radius: `1 - e` is 2.0e-17, below the
        // rounding of `e`; the perigee is `r nu / 2 = 50 175 km`.
        assert_eq!(
            OrbitRegime::from_inertial_state([1.0e25, 0.0, 0.0], [0.0, 2.0e-14, 0.0]),
            Some(OrbitRegime::Geo)
        );
        // `nu = 1.5` at 1e308 m: the semi-major axis is 2e308 m, the perigee
        // the radius.
        let speed = libm::sqrt(1.5 * mu / 1.0e308);
        assert_eq!(
            OrbitRegime::from_inertial_state([1.0e308, 0.0, 0.0], [0.0, speed, 0.0]),
            Some(OrbitRegime::Geo)
        );
        // Circular at `|r| = 1.5e308 sqrt(2)`, which overflows: in the equator,
        // and inclined 45 degrees.
        let r = [1.5e308, 1.5e308, 0.0];
        let speed = libm::sqrt(mu / 1.5e308) / libm::sqrt(libm::sqrt(2.0));
        let half = core::f64::consts::FRAC_1_SQRT_2;
        let equatorial = [-speed * half, speed * half, 0.0];
        let inclined = [-speed * 0.5, speed * 0.5, speed * half];
        assert_eq!(
            OrbitRegime::from_inertial_state(r, equatorial),
            Some(OrbitRegime::Geo)
        );
        assert_eq!(
            OrbitRegime::from_inertial_state(r, inclined),
            Some(OrbitRegime::Igso)
        );
        // The same state at 2^-520 of the speed falls to a perigee of 1e-5 m,
        // and at 2^20 of it is not bound at all.
        for exponent in [-520, 20] {
            let v = equatorial.map(|c| libm::scalbn(c, exponent));
            assert_eq!(OrbitRegime::from_inertial_state(r, v), None, "{exponent}");
        }
    }

    // The published weights are the average projections over the users that
    // see the satellite: spread uniformly by area over the cap above a 0 degree
    // elevation mask, `w_R^2` is the mean of `cos^2` of the nadir angle and
    // `w_AC^2` the mean of `sin^2 / 2`. Area on a sphere is uniform in the
    // cosine of the Earth-central angle, so the mean is a Simpson integral
    // over that cosine from `R / a` (the 0 degree horizon) to 1.
    #[test]
    fn sisre_weights_follow_from_the_orbit_radius() {
        use crate::astro::constants::earth::MEAN_EARTH_RADIUS_KM;
        let derived = |orbit_radius_km: f64| {
            let earth = MEAN_EARTH_RADIUS_KM;
            let horizon = earth / orbit_radius_km;
            let intervals = 2_000;
            let step = (1.0 - horizon) / intervals as f64;
            let mut mean_cos_sq = 0.0;
            for k in 0..=intervals {
                let cos_central = horizon + step * k as f64;
                let toward = orbit_radius_km - earth * cos_central;
                let distance_sq = orbit_radius_km * orbit_radius_km + earth * earth
                    - 2.0 * orbit_radius_km * earth * cos_central;
                let cos_sq_nadir = toward * toward / distance_sq;
                let simpson = if k == 0 || k == intervals {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                mean_cos_sq += simpson * cos_sq_nadir;
            }
            mean_cos_sq *= step / 3.0 / (1.0 - horizon);
            (mean_cos_sq.sqrt(), (1.0 - mean_cos_sq) / 2.0)
        };
        let rounded = |value: f64, places: i32| {
            let scale = crate::astro::math::powi(10.0, places);
            (value * scale).round() / scale
        };
        for (system, regime, orbit_radius_km) in [
            (GnssSystem::Glonass, OrbitRegime::Meo, 25_510.0),
            (GnssSystem::Gps, OrbitRegime::Meo, 26_560.0),
            (GnssSystem::BeiDou, OrbitRegime::Meo, 27_910.0),
            (GnssSystem::Galileo, OrbitRegime::Meo, 29_600.0),
            (GnssSystem::BeiDou, OrbitRegime::Igso, 42_164.0),
            (GnssSystem::BeiDou, OrbitRegime::Geo, 42_164.0),
        ] {
            let (radial, transverse_normal_squared) = derived(orbit_radius_km);
            let published = SisreWeights::montenbruck_2018(system, regime).expect("row");
            assert_eq!(
                rounded(radial, 2),
                published.radial(),
                "{system:?} {regime} w_R {radial}"
            );
            assert_eq!(
                (1.0 / transverse_normal_squared).round(),
                (1.0 / published.transverse_normal_squared()).round(),
                "{system:?} {regime} 1/w_AC^2 {}",
                1.0 / transverse_normal_squared
            );
        }
    }

    #[test]
    fn transport_velocity_of_the_earth_rotation() {
        let velocity = inertial_velocity_from_earth_fixed([7.0e6, 0.0, 1.0e6], [0.0, 0.0, 0.0]);
        assert_eq!(velocity, Ok([0.0, OMEGA_E_DOT_RAD_S * 7.0e6, 0.0]));
        let velocity = inertial_velocity_from_earth_fixed([0.0, 7.0e6, 0.0], [1.0, 2.0, 3.0]);
        assert_eq!(velocity, Ok([1.0 - OMEGA_E_DOT_RAD_S * 7.0e6, 2.0, 3.0]));
        for (position, velocity) in [
            ([f64::NAN, 0.0, 0.0], [0.0; 3]),
            ([7.0e6, 0.0, 0.0], [0.0, f64::INFINITY, 0.0]),
            ([1.0e308, 0.0, 0.0], [0.0, f64::MAX, 0.0]),
        ] {
            assert!(matches!(
                inertial_velocity_from_earth_fixed(position, velocity),
                Err(OrbitScoreError::InvalidInput { .. })
            ));
        }
    }

    #[test]
    fn trajectory_states_are_looked_up_exactly() {
        let origin = Instant::from_nanos(TimeScale::Gpst, 0);
        let sample = |seconds: i128, x: f64| TrajectorySample {
            satellite: gps(3),
            epoch: Instant::from_nanos(TimeScale::Gpst, seconds * 1_000_000_000),
            position_ecef_m: [x, 1.0e7, 1.0e7],
            clock_s: Some(1.0e-4),
        };
        let trajectory = OrbitTrajectory::new("IGS20", origin, [sample(60, 2.0), sample(0, 1.0)])
            .expect("trajectory");
        assert_eq!(
            trajectory
                .state_at_j2000_s(gps(3), 60.0)
                .expect("state")
                .position_ecef_m[0],
            2.0
        );
        assert!(matches!(
            trajectory.state_at_j2000_s(gps(3), 30.0),
            Err(Error::EpochOutOfRange)
        ));
        assert!(matches!(
            trajectory.state_at_j2000_s(gps(4), 0.0),
            Err(Error::UnknownSatellite(_))
        ));
        assert_eq!(trajectory.prediction_origin_j2000_s(gps(4)), Some(0.0));
        assert_eq!(
            trajectory.epochs(),
            vec![
                Instant::from_nanos(TimeScale::Gpst, 0),
                Instant::from_nanos(TimeScale::Gpst, 60_000_000_000)
            ]
        );
        assert!(!trajectory.clock_includes_relativity());
        assert!(trajectory
            .with_clock_relativity_included(true)
            .clock_includes_relativity());

        let utc_sample = TrajectorySample {
            epoch: Instant::from_nanos(TimeScale::Utc, 0),
            ..sample(0, 1.0)
        };
        assert!(matches!(
            OrbitTrajectory::new("IGS20", origin, [sample(0, 1.0), utc_sample]),
            Err(OrbitScoreError::InstantTimeSystemMismatch {
                field: "samples",
                index: 1,
                found: TimeScale::Utc,
                expected: TimeScale::Gpst,
            })
        ));
    }

    // An asserted label set names two distinct labels, none blank, as the merge
    // requires; a blank frame label matches nothing; a set label is matched
    // after trimming.
    #[test]
    fn frame_label_sets_and_blank_labels_are_refused() {
        use crate::sp3::Sp3FrameLabelSet;
        use std::collections::BTreeSet;
        let refused = |labels: &[&str]| {
            let mut options = OrbitScoreOptions::new(vec![0.0, 1.0]);
            options.frame_reconciliation.asserted_equivalent_label_sets = vec![Sp3FrameLabelSet {
                labels: labels.iter().map(|label| label.to_string()).collect(),
            }];
            matches!(
                validate_options(&options),
                Err(OrbitScoreError::InvalidInput {
                    field: "frame_reconciliation.asserted_equivalent_label_sets",
                    ..
                })
            )
        };
        assert!(refused(&["", "IGc20"]));
        assert!(refused(&["  ", "IGc20"]));
        assert!(refused(&["IGc20"]));
        assert!(refused(&[]));
        assert!(refused(&["IGS20", " IGS20 "]));
        assert!(!refused(&["IGS20", "IGc20"]));

        let disabled = Sp3FrameReconciliationOptions::disabled();
        for (source, reference) in [("", "IGS20"), ("IGS20", " "), ("", "")] {
            assert!(matches!(
                reconcile_frames(&OrbitFrame::Label(source.into()), reference, &disabled),
                Err(OrbitScoreError::FrameMismatch { .. })
            ));
        }

        let mut untrimmed = Sp3FrameReconciliationOptions::disabled();
        untrimmed.asserted_equivalent_label_sets = vec![Sp3FrameLabelSet {
            labels: BTreeSet::from([" IGb14 ".to_string(), "IGS20".to_string()]),
        }];
        assert_eq!(
            reconcile_frames(&OrbitFrame::Label("IGb14".into()), "IGS20", &untrimmed),
            Ok((FrameAgreement::AssertedEquivalent, FrameTreatment::AsStated))
        );
    }

    #[test]
    fn frame_labels_reconcile_only_as_asked() {
        let disabled = Sp3FrameReconciliationOptions::disabled();
        assert_eq!(
            reconcile_frames(&OrbitFrame::Label(" IGS20 ".into()), "IGS20", &disabled),
            Ok((FrameAgreement::SameLabel, FrameTreatment::AsStated))
        );
        assert_eq!(
            reconcile_frames(&OrbitFrame::BroadcastDatums, "IGS20", &disabled),
            Ok((FrameAgreement::BroadcastDatums, FrameTreatment::AsStated))
        );
        assert!(matches!(
            reconcile_frames(&OrbitFrame::Label("IGb14".into()), "IGS20", &disabled),
            Err(OrbitScoreError::FrameMismatch { .. })
        ));
        assert_eq!(
            reconcile_frames(
                &OrbitFrame::Label("IGb14".into()),
                "IGS20",
                &Sp3FrameReconciliationOptions::helmert()
            ),
            Ok((
                FrameAgreement::Helmert {
                    from: TerrestrialFrame::Itrf2014,
                    to: TerrestrialFrame::Itrf2020,
                },
                FrameTreatment::Helmert {
                    from: TerrestrialFrame::Itrf2014,
                    to: TerrestrialFrame::Itrf2020,
                }
            ))
        );
    }

    #[cfg(sidereon_repo_tests)]
    fn assert_error_stats_bits_eq(
        actual: Option<ErrorStats>,
        expected: Option<ErrorStats>,
        label: &str,
    ) {
        let bits = |stats: Option<ErrorStats>| {
            stats.map(|s| (s.rms_m.to_bits(), s.mean_m.to_bits(), s.max_abs_m.to_bits()))
        };
        assert_eq!(bits(actual), bits(expected), "{label}");
    }

    #[cfg(sidereon_repo_tests)]
    fn assert_bin_bits_eq(actual: &HorizonBinStats, expected: &HorizonBinStats, label: &str) {
        assert_eq!(
            actual.horizon_start_s.to_bits(),
            expected.horizon_start_s.to_bits(),
            "{label} horizon_start_s"
        );
        assert_eq!(
            actual.horizon_end_s.to_bits(),
            expected.horizon_end_s.to_bits(),
            "{label} horizon_end_s"
        );
        assert_eq!(actual.count, expected.count, "{label} count");
        assert_eq!(
            actual.clock_count, expected.clock_count,
            "{label} clock_count"
        );
        assert_error_stats_bits_eq(actual.radial, expected.radial, &format!("{label} radial"));
        assert_error_stats_bits_eq(
            actual.transverse,
            expected.transverse,
            &format!("{label} transverse"),
        );
        assert_error_stats_bits_eq(actual.normal, expected.normal, &format!("{label} normal"));
        assert_error_stats_bits_eq(
            actual.orbit_3d,
            expected.orbit_3d,
            &format!("{label} orbit_3d"),
        );
        assert_error_stats_bits_eq(
            actual.sisre_orbit,
            expected.sisre_orbit,
            &format!("{label} sisre_orbit"),
        );
        assert_error_stats_bits_eq(actual.clock, expected.clock, &format!("{label} clock"));
        assert_error_stats_bits_eq(actual.sisre, expected.sisre, &format!("{label} sisre"));
    }

    #[cfg(sidereon_repo_tests)]
    fn assert_report_bits_eq(actual: &OrbitScoreReport, expected: &OrbitScoreReport, label: &str) {
        let edge_bits = |edges: &[f64]| edges.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(
            edge_bits(&actual.horizon_bin_edges_s),
            edge_bits(&expected.horizon_bin_edges_s),
            "{label} horizon_bin_edges_s"
        );
        assert_eq!(actual.frame, expected.frame, "{label} frame");
        assert_eq!(
            actual.source_reference_point, expected.source_reference_point,
            "{label} source_reference_point"
        );
        assert_eq!(actual.coverage, expected.coverage, "{label} coverage");
        assert_eq!(
            actual.per_satellite.len(),
            expected.per_satellite.len(),
            "{label} per_satellite.len"
        );
        for (got, want) in actual.per_satellite.iter().zip(&expected.per_satellite) {
            let sat_label = format!("{label} {}", want.satellite);
            assert_eq!(got.satellite, want.satellite, "{sat_label}");
            assert_eq!(
                got.prediction_origin_j2000_s.map(f64::to_bits),
                want.prediction_origin_j2000_s.map(f64::to_bits),
                "{sat_label} prediction_origin_j2000_s"
            );
            assert_eq!(
                got.orbit_regime, want.orbit_regime,
                "{sat_label} orbit_regime"
            );
            assert_eq!(
                got.sisre_weights.map(|w| (
                    w.radial().to_bits(),
                    w.transverse_normal_squared().to_bits()
                )),
                want.sisre_weights.map(|w| (
                    w.radial().to_bits(),
                    w.transverse_normal_squared().to_bits()
                )),
                "{sat_label} sisre_weights"
            );
            assert_eq!(got.coverage, want.coverage, "{sat_label} coverage");
            assert_eq!(got.bins.len(), want.bins.len(), "{sat_label} bins.len");
            for (index, (got_bin, want_bin)) in got.bins.iter().zip(&want.bins).enumerate() {
                assert_bin_bits_eq(got_bin, want_bin, &format!("{sat_label} bin {index}"));
            }
        }
        assert_eq!(
            actual.per_system.len(),
            expected.per_system.len(),
            "{label} per_system.len"
        );
        for (got, want) in actual.per_system.iter().zip(&expected.per_system) {
            let sys_label = format!("{label} {:?}", want.system);
            assert_eq!(got.system, want.system, "{sys_label}");
            assert_eq!(got.coverage, want.coverage, "{sys_label} coverage");
            assert_eq!(got.bins.len(), want.bins.len(), "{sys_label} bins.len");
            for (index, (got_bin, want_bin)) in got.bins.iter().zip(&want.bins).enumerate() {
                assert_bin_bits_eq(got_bin, want_bin, &format!("{sys_label} bin {index}"));
            }
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn score_orbit_with_earth_orientation_matches_hermite_callback_with_full_eop() {
        use crate::astro::frames::Iers2010EopSample;
        use crate::astro::time::model::JulianDateSplit;
        use serde_json::Value;
        use std::path::PathBuf;

        let fixtures = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let load_sp3 = |rel: &str| {
            let bytes = std::fs::read(fixtures.join(rel)).expect("read SP3 fixture");
            Sp3::parse(&bytes).expect("parse SP3 fixture")
        };
        let hex_float = |value: &Value| {
            f64::from_bits(
                u64::from_str_radix(value.as_str().expect("hexadecimal"), 16).expect("bits"),
            )
        };
        let doc: Value = serde_json::from_str(
            &std::fs::read_to_string(fixtures.join("orbit_scoring/orekit_lof.json"))
                .expect("read Orekit fixture"),
        )
        .expect("parse Orekit fixture");
        let provider = Iers2010EarthOrientationProvider::new(
            doc["eop"]
                .as_array()
                .expect("daily EOP")
                .iter()
                .map(|row| Iers2010EopSample {
                    mjd_utc: row[0].as_i64().expect("MJD") as i32,
                    xp_arcsec: hex_float(&row[1]),
                    yp_arcsec: hex_float(&row[2]),
                    ut1_minus_utc_s: hex_float(&row[3]),
                    lod_s: hex_float(&row[4]),
                    dx_arcsec: hex_float(&row[5]),
                    dy_arcsec: hex_float(&row[6]),
                    pole_rates_rad_s: (!row[7].is_null())
                        .then(|| [hex_float(&row[7]), hex_float(&row[8])]),
                })
                .collect(),
        )
        .expect("IERS 2010 orientation");

        let reference = load_sp3("sp3/IGS0OPSFIN_20261330000_03H_15M_ORB.SP3");
        let early = load_sp3("sp3/IGS0OPSULT_20261311800_02D_15M_ORB_2245_0415.SP3");
        let cutoff = Instant::from_julian_date(
            TimeScale::Gpst,
            JulianDateSplit::new(2_461_172.5, 0.75).expect("valid split"),
        );
        let early_source = PredictedSp3::with_cutoff(&early, cutoff).expect("cut-off");
        let late = load_sp3("sp3/IGS0OPSULT_20261320000_02D_15M_ORB_2145_0415.SP3");
        let late_source = PredictedSp3::from_prediction_flags(&late).expect("flags");

        let final_start_j2000_s = 831_902_400.0;
        let step_s = 900.0;
        let one_record_per_bin = |origin_j2000_s: f64| {
            let first = final_start_j2000_s - origin_j2000_s;
            let mut edges = vec![first - 1.0];
            edges.extend((0..13).map(|k| first + step_s * k as f64));
            edges
        };

        for (name, source, origin_j2000_s) in [
            (
                "ultra_rapid_1800",
                &early_source,
                final_start_j2000_s - 6.0 * 3600.0,
            ),
            (
                "ultra_rapid_0000",
                &late_source,
                final_start_j2000_s - step_s,
            ),
        ] {
            let record_options = OrbitScoreOptions::new(one_record_per_bin(origin_j2000_s));
            let mut instant_options = OrbitScoreOptions::new(vec![0.0, 100_000.0]);
            instant_options.epochs = ScoreEpochs::Instants(vec![
                reference.epochs[0],
                reference.epochs[6],
                reference.epochs[12],
            ]);

            for (mode_label, options) in [
                ("reference_records", record_options),
                ("instants", instant_options),
            ] {
                let eval_epochs = evaluation_epochs(&reference, &options.epochs, true)
                    .expect("evaluation epochs");
                let orientation_at = |instant: Instant| {
                    let epoch = eval_epochs
                        .iter()
                        .find(|epoch| epoch.instant == instant)
                        .expect("evaluation epoch");
                    provider.orientation_at_instant(instant, epoch.t_j2000_s, epoch.continuous)
                };
                let from_provider = score_orbit_with_earth_orientation(
                    source,
                    &reference,
                    reference.satellites(),
                    &options,
                    &provider,
                )
                .expect("score with provider");
                let from_callback = score_orbit_with_hermite_reference(
                    source,
                    &reference,
                    reference.satellites(),
                    &options,
                    Some(&orientation_at),
                )
                .expect("score with callback");
                let label = format!("{name} {mode_label}");
                assert_report_bits_eq(&from_provider, &from_callback, &label);

                let zero_eop = score_orbit(source, &reference, reference.satellites(), &options)
                    .expect("default score");
                assert_ne!(
                    from_provider, zero_eop,
                    "{label}: full EOP should differ from zero daily EOP"
                );
            }
        }
    }
}
