//! Cacheable Earth-orientation evaluation for the precise GCRF/ITRF chain.
//!
//! Provenance: IERS Conventions (2010) TN36 and IAU 2006/2000A are consumed
//! through the existing precession, nutation, sidereal-time, and polar-motion
//! routines in [`crate::astro::frames::transforms`]. This module does not
//! reimplement any series; it evaluates the established chain once per epoch and
//! exposes reusable direction-cosine matrices and state transforms.

use super::iers2010::rotation::Rotation;
use crate::astro::constants::earth::OMEGA_E_DOT_RAD_S;
use crate::astro::frames::transforms::{
    gcrs_to_itrs_matrix_with_polar_motion, mat3_vec3_mul, polar_motion_matrix, FrameTransformError,
    PolarMotion, Ut1Gate,
};
use crate::astro::math::mat3::{inline_rxr, inline_tr, Mat3};
use crate::astro::time::civil::{
    civil_fields_from_j2000_seconds, civil_from_j2000_seconds, exact_j2000_seconds_of_split,
    j2000_seconds_from_split, utc_leap_label,
};
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::model::{Instant, InstantRepr, TimeScale};
use crate::astro::time::scales::TimeScales;
use crate::astro::time::{DegradeReason, Validated, ValidityMode};

/// A single evaluated Earth-orientation state for one epoch.
///
/// The direction-cosine matrices map between GCRF/GCRS inertial coordinates
/// and ITRF/ITRS Earth-fixed coordinates. An orientation can be evaluated
/// once and reused across many satellite states.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EarthOrientation {
    time_scales: TimeScales,
    polar_motion: PolarMotion,
    gcrf_to_itrf: Mat3,
    iers2010_rotation: Option<Rotation>,
    itrf_to_gcrf: Mat3,
    earth_rotation_vector_itrf_rad_s: [f64; 3],
}

impl EarthOrientation {
    pub(super) fn from_iers2010(
        time_scales: TimeScales,
        polar_motion: PolarMotion,
        rotation: Rotation,
        matrix: Mat3,
        rate: [f64; 3],
    ) -> Self {
        Self {
            time_scales,
            polar_motion,
            gcrf_to_itrf: matrix,
            itrf_to_gcrf: inline_tr(&matrix),
            iers2010_rotation: Some(rotation),
            earth_rotation_vector_itrf_rad_s: rate,
        }
    }

    #[cfg(test)]
    pub(crate) fn identity_for_test(time_scales: TimeScales) -> Self {
        let id = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        Self {
            time_scales,
            polar_motion: PolarMotion::ZERO,
            gcrf_to_itrf: id,
            iers2010_rotation: None,
            itrf_to_gcrf: id,
            earth_rotation_vector_itrf_rad_s: [0.0, 0.0, OMEGA_E_DOT_RAD_S],
        }
    }

    /// GCRF-to-ITRF quaternion in Hipparchus convention, scalar first,
    /// when evaluated by the IERS 2010 provider.
    pub fn iers2010_quaternion(&self) -> Option<[f64; 4]> {
        self.iers2010_rotation.map(Rotation::components)
    }

    /// Evaluate the full GCRF to ITRF rotation with zero polar motion.
    pub fn from_time_scales(ts: &TimeScales) -> Result<Self, FrameTransformError> {
        Self::from_time_scales_with_polar_motion(ts, PolarMotion::ZERO)
    }

    /// Evaluate the full GCRF to ITRF rotation with caller-supplied polar
    /// motion.
    ///
    /// Refuses time scales outside the UT1 table; see
    /// [`EarthOrientation::from_time_scales_with_validity`].
    pub fn from_time_scales_with_polar_motion(
        ts: &TimeScales,
        polar_motion: PolarMotion,
    ) -> Result<Self, FrameTransformError> {
        Self::from_time_scales_with_validity(ts, polar_motion, ValidityMode::Strict)
            .map(|validated| validated.value)
    }

    /// [`EarthOrientation::from_time_scales_with_polar_motion`] under an
    /// explicit UT1 [`ValidityMode`].
    ///
    /// [`ValidityMode::Strict`] refuses time scales outside the UT1 table with
    /// [`FrameTransformError::Ut1OutsideCoverage`].
    /// [`ValidityMode::Permissive`] evaluates the rotation with the long-term
    /// UT1 and reports the departure both in [`Validated::degraded`] and in the
    /// orientation itself ([`EarthOrientation::ut1_degraded`]), so it stays
    /// with the orientation wherever it is passed.
    pub fn from_time_scales_with_validity(
        ts: &TimeScales,
        polar_motion: PolarMotion,
        mode: ValidityMode,
    ) -> Result<Validated<Self>, FrameTransformError> {
        let gate = Ut1Gate::new(mode);
        let admitted = gate.admit(*ts)?;
        let orientation = Self::from_admitted_time_scales(&admitted, polar_motion, *ts)?;
        gate.finish(orientation)
    }

    fn from_admitted_time_scales(
        ts: &TimeScales,
        polar_motion: PolarMotion,
        stored: TimeScales,
    ) -> Result<Self, FrameTransformError> {
        let gcrf_to_itrf = gcrs_to_itrs_matrix_with_polar_motion(ts, polar_motion)?;
        let itrf_to_gcrf = inline_tr(&gcrf_to_itrf);
        let polar = polar_motion_matrix(polar_motion)?;
        let earth_rotation_vector_itrf_rad_s =
            mat3_vec3_mul(&polar, &[0.0, 0.0, OMEGA_E_DOT_RAD_S])?;
        Ok(Self {
            time_scales: stored,
            polar_motion,
            gcrf_to_itrf,
            iers2010_rotation: None,
            itrf_to_gcrf,
            earth_rotation_vector_itrf_rad_s,
        })
    }

    /// Evaluate the full GCRF to ITRF rotation from UTC calendar fields with
    /// zero polar motion.
    pub fn from_utc(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
    ) -> Result<Self, FrameTransformError> {
        Self::from_utc_with_polar_motion(year, month, day, hour, minute, second, PolarMotion::ZERO)
    }

    /// Evaluate the full GCRF to ITRF rotation from UTC calendar fields with
    /// caller-supplied polar motion.
    pub fn from_utc_with_polar_motion(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        polar_motion: PolarMotion,
    ) -> Result<Self, FrameTransformError> {
        Self::from_utc_with_validity(
            year,
            month,
            day,
            hour,
            minute,
            second,
            polar_motion,
            ValidityMode::Strict,
        )
        .map(|validated| validated.value)
    }

    /// [`EarthOrientation::from_utc_with_polar_motion`] under an explicit UT1
    /// [`ValidityMode`], as [`EarthOrientation::from_time_scales_with_validity`].
    #[allow(clippy::too_many_arguments)]
    pub fn from_utc_with_validity(
        year: i32,
        month: i32,
        day: i32,
        hour: i32,
        minute: i32,
        second: f64,
        polar_motion: PolarMotion,
        mode: ValidityMode,
    ) -> Result<Validated<Self>, FrameTransformError> {
        let ts = TimeScales::from_utc(year, month, day, hour, minute, second)
            .map_err(|_| invalid_input("utc", "time-scale conversion failed"))?;
        Self::from_time_scales_with_validity(&ts, polar_motion, mode)
    }

    /// Evaluate the full GCRF to ITRF rotation from a scale-tagged instant with
    /// zero polar motion.
    pub fn from_instant(epoch: Instant) -> Result<Self, FrameTransformError> {
        Self::from_instant_with_polar_motion(epoch, PolarMotion::ZERO)
    }

    /// Evaluate the full GCRF to ITRF rotation from a scale-tagged instant with
    /// caller-supplied polar motion.
    pub fn from_instant_with_polar_motion(
        epoch: Instant,
        polar_motion: PolarMotion,
    ) -> Result<Self, FrameTransformError> {
        Self::from_instant_with_validity(epoch, polar_motion, ValidityMode::Strict)
            .map(|validated| validated.value)
    }

    /// [`EarthOrientation::from_instant_with_polar_motion`] under an explicit
    /// UT1 [`ValidityMode`], as
    /// [`EarthOrientation::from_time_scales_with_validity`].
    pub fn from_instant_with_validity(
        epoch: Instant,
        polar_motion: PolarMotion,
        mode: ValidityMode,
    ) -> Result<Validated<Self>, FrameTransformError> {
        let ts = time_scales_from_instant(epoch)?;
        Self::from_time_scales_with_validity(&ts, polar_motion, mode)
    }

    /// Time scales used to evaluate this orientation.
    ///
    /// They keep their [`TimeScales::ut1_degraded`] flag. For an orientation
    /// accepted outside its coverage under [`ValidityMode::Permissive`] the
    /// transforms that read UT1 refuse them as they stand; a consumer that has
    /// accepted the orientation runs them under
    /// [`crate::astro::frames::transforms::with_ut1_validity`] with
    /// [`ValidityMode::Permissive`].
    pub fn time_scales(&self) -> TimeScales {
        self.time_scales
    }

    /// `Some` when this orientation was accepted outside UT1 coverage under
    /// [`ValidityMode::Permissive`], indicating which boundary it crossed.
    pub fn ut1_degraded(&self) -> Option<DegradeReason> {
        self.time_scales.ut1_degraded
    }

    /// Polar-motion coordinates used to evaluate this orientation.
    pub fn polar_motion(&self) -> PolarMotion {
        self.polar_motion
    }

    /// Earth rotation vector in ITRF axes, radians per second.
    pub fn earth_rotation_vector_itrf_rad_s(&self) -> [f64; 3] {
        self.earth_rotation_vector_itrf_rad_s
    }

    /// GCRF to ITRF direction-cosine matrix.
    pub fn gcrf_to_itrf_matrix(&self) -> Mat3 {
        self.gcrf_to_itrf
    }

    /// ITRF to GCRF direction-cosine matrix.
    pub fn itrf_to_gcrf_matrix(&self) -> Mat3 {
        self.itrf_to_gcrf
    }

    /// Time derivative of the GCRF to ITRF matrix from Earth rotation, with
    /// precession, nutation, and polar motion frozen at this evaluation point.
    pub fn gcrf_to_itrf_rotation_rate_matrix(&self) -> Mat3 {
        let neg_skew = neg_skew_matrix(self.earth_rotation_vector_itrf_rad_s);
        inline_rxr(&neg_skew, &self.gcrf_to_itrf)
    }

    /// Time derivative of the ITRF to GCRF matrix from Earth rotation, with
    /// precession, nutation, and polar motion frozen at this evaluation point.
    pub fn itrf_to_gcrf_rotation_rate_matrix(&self) -> Mat3 {
        let skew = skew_matrix(self.earth_rotation_vector_itrf_rad_s);
        inline_rxr(&self.itrf_to_gcrf, &skew)
    }

    /// Rotate a GCRF position vector in kilometers into ITRF.
    pub fn gcrf_to_itrf_position_km(
        &self,
        position_gcrf_km: [f64; 3],
    ) -> Result<[f64; 3], FrameTransformError> {
        validate_vec3("position_gcrf_km", &position_gcrf_km)?;
        if let Some(rotation) = self.iers2010_rotation {
            return rotation.position(position_gcrf_km);
        }
        mat3_vec3_mul(&self.gcrf_to_itrf, &position_gcrf_km)
    }

    /// Rotate an ITRF position vector in kilometers into GCRF.
    pub fn itrf_to_gcrf_position_km(
        &self,
        position_itrf_km: [f64; 3],
    ) -> Result<[f64; 3], FrameTransformError> {
        validate_vec3("position_itrf_km", &position_itrf_km)?;
        self.rotate_itrf_to_gcrf(position_itrf_km)
    }

    /// Rotate an ITRF position vector in metres into GCRF.
    pub fn itrf_to_gcrf_position_m(
        &self,
        position_itrf_m: [f64; 3],
    ) -> Result<[f64; 3], FrameTransformError> {
        validate_vec3("position_itrf_m", &position_itrf_m)?;
        self.rotate_itrf_to_gcrf(position_itrf_m)
    }

    fn rotate_itrf_to_gcrf(&self, position: [f64; 3]) -> Result<[f64; 3], FrameTransformError> {
        if let Some(rotation) = self.iers2010_rotation {
            return rotation.inverse().position(position);
        }
        mat3_vec3_mul(&self.itrf_to_gcrf, &position)
    }

    pub(crate) fn itrf_to_gcrf_vector(
        &self,
        vector: [f64; 3],
    ) -> Result<[f64; 3], FrameTransformError> {
        if let Some(rotation) = self.iers2010_rotation {
            let inverse = rotation.inverse();
            let result = inverse.apply(vector);
            return if result.iter().all(|v| v.is_finite()) {
                Ok(result)
            } else {
                inverse.position(vector)
            };
        }
        mat3_vec3_mul(&self.itrf_to_gcrf, &vector)
    }

    /// Transform a GCRF state in kilometers and kilometers per second into ITRF.
    ///
    /// The velocity includes the rotating-frame term
    /// `v_itrf = R v_gcrf - omega_itrf x r_itrf`.
    pub fn gcrf_to_itrf_state_km(
        &self,
        position_gcrf_km: [f64; 3],
        velocity_gcrf_km_s: [f64; 3],
    ) -> Result<([f64; 3], [f64; 3]), FrameTransformError> {
        validate_vec3("position_gcrf_km", &position_gcrf_km)?;
        validate_vec3("velocity_gcrf_km_s", &velocity_gcrf_km_s)?;
        if let Some(rotation) = self.iers2010_rotation {
            return rotation.state(
                position_gcrf_km,
                velocity_gcrf_km_s,
                self.earth_rotation_vector_itrf_rad_s,
                false,
            );
        }
        let position_itrf_km = mat3_vec3_mul(&self.gcrf_to_itrf, &position_gcrf_km)?;
        let rotated_velocity = mat3_vec3_mul(&self.gcrf_to_itrf, &velocity_gcrf_km_s)?;
        let transport = cross(self.earth_rotation_vector_itrf_rad_s, position_itrf_km);
        Ok((position_itrf_km, sub(rotated_velocity, transport)))
    }

    /// Transform an ITRF state in kilometers and kilometers per second into GCRF.
    ///
    /// The velocity includes the inertial transport term
    /// `v_gcrf = R^T (v_itrf + omega_itrf x r_itrf)`.
    pub fn itrf_to_gcrf_state_km(
        &self,
        position_itrf_km: [f64; 3],
        velocity_itrf_km_s: [f64; 3],
    ) -> Result<([f64; 3], [f64; 3]), FrameTransformError> {
        validate_vec3("position_itrf_km", &position_itrf_km)?;
        validate_vec3("velocity_itrf_km_s", &velocity_itrf_km_s)?;
        if let Some(rotation) = self.iers2010_rotation {
            return rotation.state(
                position_itrf_km,
                velocity_itrf_km_s,
                self.earth_rotation_vector_itrf_rad_s,
                true,
            );
        }
        let position_gcrf_km = mat3_vec3_mul(&self.itrf_to_gcrf, &position_itrf_km)?;
        let transport = cross(self.earth_rotation_vector_itrf_rad_s, position_itrf_km);
        let velocity_rotating = add(velocity_itrf_km_s, transport);
        let velocity_gcrf_km_s = mat3_vec3_mul(&self.itrf_to_gcrf, &velocity_rotating)?;
        Ok((position_gcrf_km, velocity_gcrf_km_s))
    }
}

/// Supplies Earth orientation at a propagator integration epoch.
///
/// Force models that need body-fixed coordinates can request this provider from
/// [`crate::astro::propagator::PropagationContext`]. The default propagation
/// context carries no provider, so existing forces do not change behavior.
pub trait EarthOrientationProvider: Send + Sync {
    /// Evaluate Earth orientation at absolute TDB seconds since J2000.
    fn orientation_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError>;

    /// Evaluate Earth orientation at a split TT epoch since J2000.
    ///
    /// Normalized QR SP3 fits supply both TT and the corresponding binary64
    /// TDB seconds since J2000. The IERS 2010 provider uses split TT.
    /// Providers using the default implementation evaluate at the supplied TDB.
    fn orientation_at_tt(
        &self,
        _tt: super::TerrestrialTimeOffset,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        self.orientation_at_tdb_seconds(epoch_tdb_seconds)
    }

    /// The UT1 policy this provider applies to an epoch outside its coverage.
    ///
    /// The default is [`ValidityMode::Strict`]; a provider that can accept
    /// such an epoch reports [`ValidityMode::Permissive`] when configured to,
    /// so a consumer with its own UT1 policy can refuse a mismatch up front.
    fn ut1_validity(&self) -> ValidityMode {
        ValidityMode::Strict
    }
}

/// Earth-orientation provider for propagator epochs expressed as TDB seconds
/// since J2000.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TdbEarthOrientationProvider {
    polar_motion: PolarMotion,
    validity: ValidityMode,
}

/// One polar-motion series sample for [`PolarMotionSeriesEarthOrientationProvider`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolarMotionSample {
    /// Sample epoch, TDB seconds since J2000.
    pub epoch_tdb_seconds: f64,
    /// Polar-motion coordinates at the sample epoch.
    pub polar_motion: PolarMotion,
}

impl PolarMotionSample {
    /// Construct a sample from polar-motion coordinates in radians.
    pub fn from_radians(
        epoch_tdb_seconds: f64,
        xp_rad: f64,
        yp_rad: f64,
    ) -> Result<Self, FrameTransformError> {
        if !epoch_tdb_seconds.is_finite() {
            return Err(invalid_input("epoch_tdb_seconds", "must be finite"));
        }
        Ok(Self {
            epoch_tdb_seconds,
            polar_motion: PolarMotion::from_radians(xp_rad, yp_rad)?,
        })
    }

    /// Construct a sample from polar-motion coordinates in arcseconds.
    pub fn from_arcseconds(
        epoch_tdb_seconds: f64,
        xp_arcsec: f64,
        yp_arcsec: f64,
    ) -> Result<Self, FrameTransformError> {
        if !epoch_tdb_seconds.is_finite() {
            return Err(invalid_input("epoch_tdb_seconds", "must be finite"));
        }
        Ok(Self {
            epoch_tdb_seconds,
            polar_motion: PolarMotion::from_arcseconds(xp_arcsec, yp_arcsec)?,
        })
    }
}

/// Earth-orientation provider backed by a time-ordered polar-motion series.
///
/// The embedded UT1 table supplies Earth-rotation timing. This provider adds
/// caller-supplied `xp`/`yp` EOP samples and linearly interpolates polar motion
/// at propagation epochs. Queries outside the sample coverage return an error
/// instead of silently clamping.
#[derive(Debug, Clone, PartialEq)]
pub struct PolarMotionSeriesEarthOrientationProvider {
    samples: Box<[PolarMotionSample]>,
    validity: ValidityMode,
}

impl PolarMotionSeriesEarthOrientationProvider {
    /// Build a provider from at least two strictly increasing samples.
    pub fn new(samples: Vec<PolarMotionSample>) -> Result<Self, FrameTransformError> {
        if samples.len() < 2 {
            return Err(invalid_input(
                "samples",
                "must contain at least two polar-motion samples",
            ));
        }
        for sample in &samples {
            if !sample.epoch_tdb_seconds.is_finite() {
                return Err(invalid_input("samples", "epochs must be finite"));
            }
            PolarMotion::from_radians(sample.polar_motion.xp_rad, sample.polar_motion.yp_rad)?;
        }
        for window in samples.windows(2) {
            if window[0].epoch_tdb_seconds >= window[1].epoch_tdb_seconds {
                return Err(invalid_input(
                    "samples",
                    "epochs must be strictly increasing",
                ));
            }
        }
        Ok(Self {
            samples: samples.into_boxed_slice(),
            validity: ValidityMode::Strict,
        })
    }

    /// This provider under an explicit UT1 [`ValidityMode`], as
    /// [`TdbEarthOrientationProvider::with_validity`].
    pub fn with_validity(mut self, validity: ValidityMode) -> Self {
        self.validity = validity;
        self
    }

    /// Interpolate polar motion at a TDB epoch.
    pub fn polar_motion_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<PolarMotion, FrameTransformError> {
        if !epoch_tdb_seconds.is_finite() {
            return Err(invalid_input("epoch_tdb_seconds", "must be finite"));
        }
        let first = self.samples.first().expect("validated non-empty samples");
        let last = self.samples.last().expect("validated non-empty samples");
        if epoch_tdb_seconds < first.epoch_tdb_seconds || epoch_tdb_seconds > last.epoch_tdb_seconds
        {
            return Err(invalid_input(
                "epoch_tdb_seconds",
                "outside polar-motion series coverage",
            ));
        }

        match self.samples.binary_search_by(|sample| {
            sample
                .epoch_tdb_seconds
                .partial_cmp(&epoch_tdb_seconds)
                .expect("validated finite epoch")
        }) {
            Ok(index) => Ok(self.samples[index].polar_motion),
            Err(index) => {
                let before = self.samples[index - 1];
                let after = self.samples[index];
                let span = after.epoch_tdb_seconds - before.epoch_tdb_seconds;
                let alpha = (epoch_tdb_seconds - before.epoch_tdb_seconds) / span;
                PolarMotion::from_radians(
                    before.polar_motion.xp_rad
                        + alpha * (after.polar_motion.xp_rad - before.polar_motion.xp_rad),
                    before.polar_motion.yp_rad
                        + alpha * (after.polar_motion.yp_rad - before.polar_motion.yp_rad),
                )
            }
        }
    }
}

impl TdbEarthOrientationProvider {
    /// Build a provider with zero polar motion.
    pub const fn new() -> Self {
        Self {
            polar_motion: PolarMotion::ZERO,
            validity: ValidityMode::Strict,
        }
    }

    /// Build a provider with fixed polar motion applied at every epoch.
    pub const fn with_polar_motion(polar_motion: PolarMotion) -> Self {
        Self {
            polar_motion,
            validity: ValidityMode::Strict,
        }
    }

    /// This provider under an explicit UT1 [`ValidityMode`].
    ///
    /// The default, [`ValidityMode::Strict`], refuses an epoch outside the UT1
    /// table, which fails the propagation step that asked for it. Under
    /// [`ValidityMode::Permissive`] the provider evaluates such an epoch with
    /// the long-term UT1 and every orientation it returns reports the departure
    /// in [`EarthOrientation::ut1_degraded`].
    pub const fn with_validity(mut self, validity: ValidityMode) -> Self {
        self.validity = validity;
        self
    }

    /// Polar-motion coordinates used by this provider.
    pub fn polar_motion(&self) -> PolarMotion {
        self.polar_motion
    }
}

impl Default for TdbEarthOrientationProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl EarthOrientationProvider for TdbEarthOrientationProvider {
    fn orientation_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let ts = time_scales_from_scale_j2000_seconds(TimeScale::Tdb, epoch_tdb_seconds)?;
        EarthOrientation::from_time_scales_with_validity(&ts, self.polar_motion, self.validity)
            .map(|validated| validated.value)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.validity
    }
}

impl EarthOrientationProvider for PolarMotionSeriesEarthOrientationProvider {
    fn orientation_at_tdb_seconds(
        &self,
        epoch_tdb_seconds: f64,
    ) -> Result<EarthOrientation, FrameTransformError> {
        let ts = time_scales_from_scale_j2000_seconds(TimeScale::Tdb, epoch_tdb_seconds)?;
        let polar_motion = self.polar_motion_at_tdb_seconds(epoch_tdb_seconds)?;
        EarthOrientation::from_time_scales_with_validity(&ts, polar_motion, self.validity)
            .map(|validated| validated.value)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.validity
    }
}

pub(crate) fn time_scales_from_instant(epoch: Instant) -> Result<TimeScales, FrameTransformError> {
    let seconds = match epoch.repr {
        InstantRepr::JulianDate(jd) => {
            if let Some((year, month, day, second)) = utc_leap_label(epoch.scale, jd) {
                return TimeScales::from_utc(year, month, day, 23, 59, second)
                    .map_err(|_| invalid_input("epoch", "time-scale conversion failed"));
            }
            let seconds = j2000_seconds_from_split(jd.jd_whole, jd.fraction);
            // A last tick just before a UTC midnight can collapse onto
            // that boundary in scalar J2000 seconds. Recover the second
            // within its own minute before choosing the UTC date.
            let boundary = match epoch.scale {
                TimeScale::Utc => Some(43_200.0),
                TimeScale::Glonasst => Some(54_000.0),
                _ => None,
            };
            if boundary == Some(seconds.rem_euclid(86_400.0)) {
                let previous_minute = seconds - 60.0;
                let (year, month, day, hour, minute, _) =
                    civil_fields_from_j2000_seconds(previous_minute).ok_or_else(|| {
                        invalid_input("epoch_j2000_s", "outside the calendar range")
                    })?;
                if let Some(exact) = exact_j2000_seconds_of_split(jd.jd_whole, jd.fraction) {
                    let second = exact
                        .sub(&ExactSeconds::from_integer(previous_minute as i128))
                        .to_f64();
                    if (0.0..60.0).contains(&second) {
                        if !(0..=9999).contains(&year) {
                            return Err(invalid_input(
                                "epoch_j2000_s",
                                "outside the calendar range",
                            ));
                        }
                        return TimeScales::from_scale(
                            epoch.scale,
                            year,
                            month,
                            day,
                            hour,
                            minute,
                            second,
                        )
                        .map_err(|_| invalid_input("epoch", "time-scale conversion failed"));
                    }
                }
            }
            seconds
        }
        InstantRepr::Nanos(nanos) => {
            const NANOS_PER_SECOND: i128 = 1_000_000_000;
            let outside = || invalid_input("epoch", "outside the calendar range");
            let whole = i64::try_from(nanos.div_euclid(NANOS_PER_SECOND)).map_err(|_| outside())?;
            let fraction = nanos.rem_euclid(NANOS_PER_SECOND) as f64 / NANOS_PER_SECOND as f64;
            let (year, month, day, hour, minute, second) = civil_from_j2000_seconds(whole);
            if !(0..=9999).contains(&year) {
                return Err(outside());
            }
            return TimeScales::from_scale(
                epoch.scale,
                year as i32,
                month as i32,
                day as i32,
                hour as i32,
                minute as i32,
                second as f64 + fraction,
            )
            .map_err(|_| invalid_input("epoch", "time-scale conversion failed"));
        }
    };
    time_scales_from_scale_j2000_seconds(epoch.scale, seconds)
}

fn time_scales_from_scale_j2000_seconds(
    scale: TimeScale,
    epoch_j2000_s: f64,
) -> Result<TimeScales, FrameTransformError> {
    if !epoch_j2000_s.is_finite() {
        return Err(invalid_input("epoch_j2000_s", "must be finite"));
    }
    let (year, month, day, hour, minute, second) =
        civil_fields_from_j2000_seconds(epoch_j2000_s)
            .ok_or_else(|| invalid_input("epoch_j2000_s", "outside the calendar range"))?;
    TimeScales::from_scale(scale, year, month, day, hour, minute, second)
        .map_err(|_| invalid_input("epoch_j2000_s", "time-scale conversion failed"))
}

pub(super) fn invalid_input(field: &'static str, reason: &'static str) -> FrameTransformError {
    FrameTransformError::InvalidInput { field, reason }
}

fn validate_vec3(field: &'static str, value: &[f64; 3]) -> Result<(), FrameTransformError> {
    if value.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        Err(invalid_input(field, "components must be finite"))
    }
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn skew_matrix(omega: [f64; 3]) -> Mat3 {
    [
        [0.0, -omega[2], omega[1]],
        [omega[2], 0.0, -omega[0]],
        [-omega[1], omega[0], 0.0],
    ]
}

fn neg_skew_matrix(omega: [f64; 3]) -> Mat3 {
    [
        [0.0, omega[2], -omega[1]],
        [-omega[2], 0.0, omega[0]],
        [omega[1], -omega[0], 0.0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nanosecond_instants_keep_the_j2000_origin_and_midnight_boundary() {
        let noon = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).unwrap();
        // Skyfield 1.54 at 2000-01-01 12:00:00 UTC.
        assert_eq!(noon.tt_fraction.to_bits(), 0x3f48_57a5_f913_84a8);
        assert_eq!(noon.ut1_fraction.to_bits(), 0x3ed1_3c47_4fcb_1480);
        let epoch = Instant::from_nanos(TimeScale::Utc, 0);
        let zero = PolarMotion::ZERO;
        let expected = EarthOrientation::from_time_scales(&noon).unwrap();
        assert_eq!(EarthOrientation::from_instant(epoch).unwrap(), expected);
        assert_eq!(
            EarthOrientation::from_instant_with_polar_motion(epoch, zero).unwrap(),
            expected
        );
        assert_eq!(
            EarthOrientation::from_instant_with_validity(epoch, zero, ValidityMode::Strict)
                .unwrap()
                .value,
            expected
        );
        assert_eq!(
            EarthOrientation::from_instant(
                Instant::from_utc_civil(2000, 1, 1, 12, 0, 0.0).unwrap()
            )
            .unwrap(),
            expected,
        );
        let midnight = -43_200_000_000_000;
        for (delta, civil) in [
            (
                -1,
                TimeScales::from_utc(1999, 12, 31, 23, 59, 59.999_999_999).unwrap(),
            ),
            (
                1,
                TimeScales::from_utc(2000, 1, 1, 0, 0, 0.000_000_001).unwrap(),
            ),
        ] {
            let value = EarthOrientation::from_instant(Instant::from_nanos(
                TimeScale::Utc,
                midnight + delta,
            ))
            .unwrap();
            assert_eq!(
                value.time_scales().tt_fraction.to_bits(),
                civil.tt_fraction.to_bits()
            );
        }
        let gps = EarthOrientation::from_instant(Instant::from_nanos(TimeScale::Gpst, 0)).unwrap();
        let gps_noon = TimeScales::from_scale(TimeScale::Gpst, 2000, 1, 1, 12, 0, 0.0).unwrap();
        assert_eq!(
            gps.time_scales().tt_fraction.to_bits(),
            gps_noon.tt_fraction.to_bits()
        );
        for count in [i128::MIN, i128::MAX, -1_000_000_000_000_000_000_000] {
            assert!(
                EarthOrientation::from_instant(Instant::from_nanos(TimeScale::Utc, count)).is_err()
            );
        }
        let future = Instant::from_nanos(TimeScale::Utc, 3_155_716_800_000_000_000);
        assert!(matches!(
            EarthOrientation::from_instant(future),
            Err(FrameTransformError::Ut1OutsideCoverage { .. })
        ));
        let permitted =
            EarthOrientation::from_instant_with_validity(future, zero, ValidityMode::Permissive)
                .unwrap();
        assert_eq!(permitted.degraded, Some(DegradeReason::AfterCoverage));
    }

    #[test]
    fn split_instants_reject_near_midnight_outside_the_calendar() {
        use crate::astro::time::{
            tai_to_utc_jd, utc_to_tai_jd, CoverageError, JulianDateSplit, TimeScaleInputErrorKind,
        };

        let split = JulianDateSplit::new(1_568_707_044_155.5, -0.5 / 86_400.0).unwrap();
        let epoch = Instant::from_julian_date(TimeScale::Utc, split);
        let expected = invalid_input("epoch_j2000_s", "outside the calendar range");
        assert_eq!(EarthOrientation::from_instant(epoch), Err(expected));
        assert_eq!(
            EarthOrientation::from_instant_with_polar_motion(epoch, PolarMotion::ZERO),
            Err(expected)
        );
        for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
            assert_eq!(
                EarthOrientation::from_instant_with_validity(epoch, PolarMotion::ZERO, mode)
                    .map(|validated| validated.value),
                Err(expected)
            );
        }
        for parts in [
            [split.jd_whole, split.fraction],
            [split.fraction, split.jd_whole],
        ] {
            for (field, result) in [
                ("utc_jd", utc_to_tai_jd(parts)),
                ("tai_jd", tai_to_utc_jd(parts)),
            ] {
                assert_eq!(
                    result,
                    Err(CoverageError::InvalidInput {
                        field,
                        kind: TimeScaleInputErrorKind::OutOfRange,
                    })
                );
            }
        }

        let second = 59.999_999_99;
        let epoch = Instant::from_utc_civil(2017, 12, 31, 23, 59, second).unwrap();
        let split = epoch.julian_date().unwrap();
        let midnight = crate::astro::time::civil::j2000_seconds(2018, 1, 1, 0, 0, 0.0);
        assert_eq!(
            j2000_seconds_from_split(split.jd_whole, split.fraction).to_bits(),
            midnight.to_bits()
        );
        let recovered = EarthOrientation::from_instant(epoch).unwrap().time_scales();
        let ordinary = EarthOrientation::from_utc(2017, 12, 31, 23, 59, second)
            .unwrap()
            .time_scales();
        assert_eq!(recovered.jd_whole.to_bits(), ordinary.jd_whole.to_bits());
        assert_eq!(
            recovered.tt_fraction.to_bits(),
            ordinary.tt_fraction.to_bits()
        );
        assert_eq!(
            recovered.ut1_fraction.to_bits(),
            ordinary.ut1_fraction.to_bits()
        );
    }

    #[test]
    fn glo_last_tick_precedes_the_insertion() {
        use crate::ppp_corrections::CivilDateTime;

        let second = 59.999_999_99;
        let epoch = crate::bias::civil_datetime_instant(
            CivilDateTime {
                year: 2017,
                month: 1,
                day: 1,
                hour: 2,
                minute: 59,
                second,
            },
            TimeScale::Glonasst,
        )
        .unwrap();
        let orientation = EarthOrientation::from_instant(epoch).unwrap().time_scales();
        let expected =
            TimeScales::from_scale(TimeScale::Glonasst, 2017, 1, 1, 2, 59, second).unwrap();
        assert_eq!(orientation.jd_whole.to_bits(), expected.jd_whole.to_bits());
        assert_eq!(
            orientation.tt_fraction.to_bits(),
            expected.tt_fraction.to_bits()
        );
        assert_eq!(
            orientation.ut1_fraction.to_bits(),
            expected.ut1_fraction.to_bits()
        );
    }

    #[test]
    fn no_leap_clock_residual_stays_in_the_preceding_second() {
        let orientation = |y, m, d, h, min, s| {
            let epoch = Instant::from_utc_civil(y, m, d, h, min, s).unwrap();
            time_scales_from_instant(epoch).unwrap()
        };
        let residual = orientation(2017, 1, 1, 0, 0, -1.0);
        let ordinary = orientation(2016, 12, 31, 23, 59, 59.0);
        assert_eq!(
            residual.tt_fraction.to_bits(),
            ordinary.tt_fraction.to_bits()
        );
        assert_eq!(
            residual.ut1_fraction.to_bits(),
            ordinary.ut1_fraction.to_bits()
        );
    }

    #[test]
    fn ordinary_split_before_a_leap_midnight_keeps_its_residual() {
        let split =
            crate::astro::time::model::JulianDateSplit::new(2_457_754.5, -0.5 / 86_400.0).unwrap();
        let epoch = Instant::from_julian_date(TimeScale::Utc, split);
        let expected = TimeScales::from_utc(2016, 12, 31, 23, 59, 59.5).unwrap();
        let actual = EarthOrientation::from_instant(epoch).unwrap().time_scales();
        assert_eq!(actual.jd_whole.to_bits(), expected.jd_whole.to_bits());
        assert_eq!(actual.tt_fraction.to_bits(), expected.tt_fraction.to_bits());
        assert_eq!(
            actual.ut1_fraction.to_bits(),
            expected.ut1_fraction.to_bits()
        );
    }

    #[test]
    fn largest_ordinary_second_stays_before_the_insertion() {
        use crate::ppp_corrections::CivilDateTime;

        let second = 60.0_f64.next_down();
        let utc = Instant::from_utc_civil(2016, 12, 31, 23, 59, second).unwrap();
        let glo = crate::bias::civil_datetime_instant(
            CivilDateTime {
                year: 2017,
                month: 1,
                day: 1,
                hour: 2,
                minute: 59,
                second,
            },
            TimeScale::Glonasst,
        )
        .unwrap();
        let expected = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
        for epoch in [utc, glo] {
            let actual = EarthOrientation::from_instant(epoch).unwrap().time_scales();
            assert_eq!(actual.jd_whole.to_bits(), expected.jd_whole.to_bits());
            assert_eq!(actual.tt_fraction.to_bits(), expected.tt_fraction.to_bits());
            assert_eq!(
                actual.ut1_fraction.to_bits(),
                expected.ut1_fraction.to_bits()
            );
        }
    }

    #[test]
    fn polar_motion_series_rejects_nonfinite_samples_at_construction() {
        let first = PolarMotionSample::from_radians(0.0, 0.0, 0.0).unwrap();
        let last = PolarMotionSample::from_radians(2.0, 0.0, 0.0).unwrap();
        let mut bad = first;
        bad.polar_motion.xp_rad = f64::NAN;
        assert!(matches!(
            PolarMotionSeriesEarthOrientationProvider::new(vec![bad, last]),
            Err(FrameTransformError::InvalidInput {
                field: "xp_rad",
                ..
            }),
        ));
        let mut bad = first;
        bad.epoch_tdb_seconds = f64::NAN;
        assert!(matches!(
            PolarMotionSeriesEarthOrientationProvider::new(vec![bad, last]),
            Err(FrameTransformError::InvalidInput {
                field: "samples",
                ..
            }),
        ));
    }

    #[test]
    fn an_accepted_orientation_keeps_its_ut1_flag_on_its_time_scales() {
        let ts = TimeScales::from_utc(2100, 1, 1, 0, 0, 0.0).expect("valid UTC");
        assert!(EarthOrientation::from_time_scales(&ts).is_err());
        let accepted = EarthOrientation::from_time_scales_with_validity(
            &ts,
            PolarMotion::ZERO,
            ValidityMode::Permissive,
        )
        .expect("permissive orientation");
        assert_eq!(accepted.degraded, Some(DegradeReason::AfterCoverage));
        assert_eq!(
            accepted.value.ut1_degraded(),
            Some(DegradeReason::AfterCoverage)
        );
        assert_eq!(accepted.value.time_scales(), ts);
        // The provider reports its own mode.
        assert_eq!(
            TdbEarthOrientationProvider::new().ut1_validity(),
            ValidityMode::Strict
        );
        assert_eq!(
            TdbEarthOrientationProvider::new()
                .with_validity(ValidityMode::Permissive)
                .ut1_validity(),
            ValidityMode::Permissive
        );
    }

    #[test]
    fn polar_motion_series_interpolates_and_builds_orientation() {
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_arcseconds(0.0, 0.10, -0.20).expect("sample"),
            PolarMotionSample::from_arcseconds(10.0, 0.30, -0.10).expect("sample"),
        ])
        .expect("series provider");

        let interpolated = provider
            .polar_motion_at_tdb_seconds(5.0)
            .expect("interpolated pole");
        let expected = PolarMotion::from_arcseconds(0.20, -0.15).expect("expected pole");
        assert!((interpolated.xp_rad - expected.xp_rad).abs() <= 1.0e-21);
        assert!((interpolated.yp_rad - expected.yp_rad).abs() <= 1.0e-21);

        let orientation = provider
            .orientation_at_tdb_seconds(5.0)
            .expect("series-backed orientation");
        assert!((orientation.polar_motion().xp_rad - expected.xp_rad).abs() <= 1.0e-21);
        assert!((orientation.polar_motion().yp_rad - expected.yp_rad).abs() <= 1.0e-21);
    }

    #[test]
    fn polar_motion_series_rejects_bad_order_and_coverage() {
        let unordered = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_arcseconds(10.0, 0.10, 0.20).expect("sample"),
            PolarMotionSample::from_arcseconds(10.0, 0.20, 0.30).expect("sample"),
        ]);
        assert!(unordered.is_err());

        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_arcseconds(0.0, 0.10, 0.20).expect("sample"),
            PolarMotionSample::from_arcseconds(10.0, 0.20, 0.30).expect("sample"),
        ])
        .expect("series provider");
        assert!(provider.polar_motion_at_tdb_seconds(-1.0).is_err());
        assert!(provider.polar_motion_at_tdb_seconds(11.0).is_err());
    }

    #[test]
    fn an_epoch_outside_the_calendar_is_invalid_input() {
        // i64::MAX seconds overflow the civil date's noon offset; 2^32
        // Gregorian years past J2000 wrap into 0..=9999 when the year is
        // narrowed to 32 bits.
        let provider = TdbEarthOrientationProvider::new();
        for epoch in [
            i64::MAX as f64,
            i64::MIN as f64,
            1.355_371_402_117_12e17,
            -1.355_371_402_117_12e17,
        ] {
            let result = provider.orientation_at_tdb_seconds(epoch);
            assert!(
                matches!(result, Err(FrameTransformError::InvalidInput { .. })),
                "{epoch:e}: {result:?}"
            );
        }
    }
}
