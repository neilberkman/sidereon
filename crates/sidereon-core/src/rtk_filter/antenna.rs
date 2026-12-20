//! Receiver-antenna calibration and local-frame geometry for the RTK baseline
//! filter: the geodetic NEU basis, the `satazel` zenith/azimuth, and the PCO/PCV
//! projection used by the double-difference row builders.

use crate::astro::angles::rad_to_deg_ref;
use crate::astro::math::vec3::{checked_add3, dot3, norm3, scale3, sub3, unit3};

use crate::antenna::{
    azimuth_bracket, blend_azimuth, interpolate_zenith_sorted, normalize_azimuth,
};

/// Selected receiver-antenna calibration for one frequency.
///
/// `noazi_pcv_m` entries are `(zenith_deg, value_m)`. `azi_pcv_m` entries are
/// `(azimuth_deg, zenith_deg, value_m)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiverAntennaCalibration {
    /// Local north/east/up phase-center offset, in meters. When mapped from
    /// ANTEX, this is copied from [`crate::antex::Frequency::pco_m`], whose
    /// parser converts the `NORTH / EAST / UP` millimeter record to meters;
    /// RTK projects the components onto the geodetic (ellipsoid-normal) NEU
    /// basis of the receiver and the line of sight.
    /// The row boundary rejects non-finite components before projection.
    pub pco_neu_m: [f64; 3],
    /// Phase-center variation samples for a grid without azimuth dependence,
    /// stored as `(zenith_deg, value_m)` pairs. RTK sorts this grid by zenith
    /// and uses clamped linear interpolation when [`Self::azi_pcv_m`] is empty;
    /// an empty grid returns [`ReceiverAntennaError::MissingPcv`].
    pub noazi_pcv_m: Vec<(f64, f64)>,
    /// Azimuth-dependent phase-center variation samples, stored as
    /// `(azimuth_deg, zenith_deg, value_m)` triples. A nonempty grid takes
    /// precedence over [`Self::noazi_pcv_m`]; RTK interpolates each azimuth
    /// node in zenith and blends the bracketing nodes, returning
    /// [`ReceiverAntennaError::MissingPcv`] when the grid cannot supply them.
    pub azi_pcv_m: Vec<(f64, f64, f64)>,
}

/// Base and rover receiver-antenna calibrations used by the DD row builder.
#[derive(Debug, Clone, PartialEq)]
pub struct ReceiverAntennaCorrections {
    /// Calibration applied to the base-station line of sight. The
    /// double-difference correction evaluates it for both target and reference
    /// satellites, and row validation labels its PCO components
    /// `rtk.receiver_antenna.base.pco_neu_m`.
    pub base: ReceiverAntennaCalibration,
    /// Calibration applied to the rover-station line of sight. The
    /// double-difference correction evaluates it for both target and reference
    /// satellites, and row validation labels its PCO components
    /// `rtk.receiver_antenna.rover.pco_neu_m`.
    pub rover: ReceiverAntennaCalibration,
}

/// Why a provided RTK receiver-antenna calibration could not be applied.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReceiverAntennaError {
    /// The calibration did not provide a PCV value for the current line of sight.
    MissingPcv,
    /// Satellite/receiver geometry could not form a valid line-of-sight vector.
    InvalidGeometry,
}

impl core::fmt::Display for ReceiverAntennaError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::MissingPcv => {
                write!(f, "RTK receiver antenna PCV calibration is missing")
            }
            Self::InvalidGeometry => {
                write!(f, "RTK receiver antenna geometry is invalid")
            }
        }
    }
}

impl std::error::Error for ReceiverAntennaError {}

/// Project a receiver-antenna PCO from the local NEU basis onto the line of
/// sight.
///
/// The offset is finite at this point (the row boundary rejects a non-finite
/// `pco_neu_m` by field), but a finite offset near `f64::MAX` can still overflow
/// when the three basis components are summed, so the sum is checked and an
/// unusable projection is reported as invalid geometry rather than reaching the
/// `debug_assert!`s inside `add3`.
fn los_projection(
    pco: [f64; 3],
    north_unit: [f64; 3],
    east_unit: [f64; 3],
    up_unit: [f64; 3],
    los: [f64; 3],
) -> Result<f64, ReceiverAntennaError> {
    let pco_ecef = checked_add3(scale3(north_unit, pco[0]), scale3(east_unit, pco[1]))
        .map_err(|_| ReceiverAntennaError::InvalidGeometry)?;
    let pco_ecef = checked_add3(pco_ecef, scale3(up_unit, pco[2]))
        .map_err(|_| ReceiverAntennaError::InvalidGeometry)?;
    Ok(dot3(pco_ecef, los))
}

/// Zenith and azimuth (degrees) of the line of sight for the PCV lookup: RTKLIB
/// `antmodel` takes the zenith as `90 - el` of the `satazel` elevation, and the
/// azimuth is `satazel`'s, in `[0, 360)`.
fn satazel_zenith_azimuth_deg(receiver_pos: [f64; 3], sat_pos: [f64; 3]) -> (f64, f64) {
    let (az_rad, el_rad) = crate::estimation::substrate::frames::satazel(receiver_pos, sat_pos);
    (90.0 - rad_to_deg_ref(el_rad), rad_to_deg_ref(az_rad))
}

fn sorted_zenith_samples(samples: &[(f64, f64)], out: &mut Vec<(f64, f64)>) {
    out.clear();
    out.extend_from_slice(samples);
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
}

fn interpolate_samples(
    samples: &[(f64, f64)],
    zenith_deg: f64,
    scratch: &mut Vec<(f64, f64)>,
) -> Option<f64> {
    if samples.iter().any(|&(zen, _)| zen.is_nan()) {
        return None;
    }
    sorted_zenith_samples(samples, scratch);
    interpolate_zenith_sorted(scratch, zenith_deg)
}

#[derive(Debug, Default)]
pub(super) struct ReceiverAntennaScratch {
    zenith_samples: Vec<(f64, f64)>,
    azimuths: Vec<f64>,
    low_samples: Vec<(f64, f64)>,
    high_samples: Vec<(f64, f64)>,
}

fn interpolate_azimuth_pcv(
    samples: &[(f64, f64, f64)],
    azimuth_deg: f64,
    zenith_deg: f64,
    scratch: &mut ReceiverAntennaScratch,
) -> Option<f64> {
    if samples.is_empty()
        || samples
            .iter()
            .any(|&(az, zen, _)| az.is_nan() || zen.is_nan())
    {
        return None;
    }

    scratch.azimuths.clear();
    for &(az, _, _) in samples {
        if !scratch.azimuths.contains(&az) {
            scratch.azimuths.push(az);
        }
    }
    scratch.azimuths.sort_by(f64::total_cmp);

    let azimuth = normalize_azimuth(azimuth_deg);
    let (low_deg, high_deg) = azimuth_bracket(&scratch.azimuths, azimuth);

    scratch.low_samples.clear();
    scratch.high_samples.clear();
    for &(az, zen, value) in samples {
        if az == low_deg {
            scratch.low_samples.push((zen, value));
        }
        if az == high_deg {
            scratch.high_samples.push((zen, value));
        }
    }

    let low_value = interpolate_samples(
        &scratch.low_samples,
        zenith_deg,
        &mut scratch.zenith_samples,
    )?;
    let high_value = interpolate_samples(
        &scratch.high_samples,
        zenith_deg,
        &mut scratch.zenith_samples,
    )?;

    Some(blend_azimuth(
        low_deg, high_deg, azimuth, low_value, high_value,
    ))
}

pub(super) fn pcv_m(
    calibration: &ReceiverAntennaCalibration,
    zenith_deg: f64,
    azimuth_deg: f64,
    scratch: &mut ReceiverAntennaScratch,
) -> Result<f64, ReceiverAntennaError> {
    if calibration.azi_pcv_m.is_empty() {
        interpolate_samples(
            &calibration.noazi_pcv_m,
            zenith_deg,
            &mut scratch.zenith_samples,
        )
        .ok_or(ReceiverAntennaError::MissingPcv)
    } else {
        interpolate_azimuth_pcv(&calibration.azi_pcv_m, azimuth_deg, zenith_deg, scratch)
            .ok_or(ReceiverAntennaError::MissingPcv)
    }
}

pub(super) fn receiver_antenna_correction(
    sat_pos: [f64; 3],
    receiver_pos: [f64; 3],
    calibration: &ReceiverAntennaCalibration,
    scratch: &mut ReceiverAntennaScratch,
) -> Result<f64, ReceiverAntennaError> {
    let receiver_norm = norm3(receiver_pos);
    if !receiver_norm.is_finite() || receiver_norm <= 0.0 {
        return Err(ReceiverAntennaError::InvalidGeometry);
    }
    let Some(los) = unit3(sub3(sat_pos, receiver_pos)) else {
        return Err(ReceiverAntennaError::InvalidGeometry);
    };
    // The PCO is projected, and the PCV looked up, in the geodetic
    // (ellipsoid-normal) frame of the receiver, as RTKLIB `antmodel` takes both
    // from the `satazel` azimuth and elevation.
    let (north, east, up) = crate::estimation::substrate::frames::geodetic_neu_basis(receiver_pos);
    let pco_projection = los_projection(calibration.pco_neu_m, north, east, up, los)?;
    let (zenith_deg, azimuth_deg) = satazel_zenith_azimuth_deg(receiver_pos, sat_pos);
    let pcv = pcv_m(calibration, zenith_deg, azimuth_deg, scratch)?;
    Ok(pco_projection + pcv)
}

/// The four positions a double-difference receiver-antenna correction needs: the
/// target and reference satellites (`sat_pos`/`ref_pos`) seen from the two
/// receiver stations (`base_pos`/`rover_pos`). Carried as one struct so the DD
/// row builders pass the geometry without a six-position argument list.
#[derive(Clone, Copy)]
pub(super) struct DoubleDifferenceAntennaGeometry {
    pub(super) sat_pos: [f64; 3],
    pub(super) ref_pos: [f64; 3],
    pub(super) base_pos: [f64; 3],
    pub(super) rover_pos: [f64; 3],
}

pub(super) fn double_difference_receiver_antenna_correction(
    geom: DoubleDifferenceAntennaGeometry,
    corrections: Option<&ReceiverAntennaCorrections>,
    scratch: &mut ReceiverAntennaScratch,
) -> Result<f64, ReceiverAntennaError> {
    let Some(corrections) = corrections else {
        return Ok(0.0);
    };

    let rover_sat_corr =
        receiver_antenna_correction(geom.sat_pos, geom.rover_pos, &corrections.rover, scratch)?;
    let base_sat_corr =
        receiver_antenna_correction(geom.sat_pos, geom.base_pos, &corrections.base, scratch)?;
    let rover_ref_corr =
        receiver_antenna_correction(geom.ref_pos, geom.rover_pos, &corrections.rover, scratch)?;
    let base_ref_corr =
        receiver_antenna_correction(geom.ref_pos, geom.base_pos, &corrections.base, scratch)?;

    Ok(rover_sat_corr - base_sat_corr - rover_ref_corr + base_ref_corr)
}
