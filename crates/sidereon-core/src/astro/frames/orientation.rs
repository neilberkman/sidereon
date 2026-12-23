//! Cacheable Earth-orientation evaluation for the precise GCRF/ITRF chain.
//!
//! Provenance: IERS Conventions (2010) TN36 and IAU 2006/2000A are consumed
//! through the existing precession, nutation, sidereal-time, and polar-motion
//! routines in [`crate::astro::frames::transforms`]. This module does not
//! reimplement any series; it evaluates the established chain once per epoch and
//! exposes reusable direction-cosine matrices and state transforms.

use super::iers2010::rotation::Rotation;
use crate::astro::constants::earth::OMEGA_E_DOT_RAD_S;
use crate::astro::constants::time::SECONDS_PER_DAY;
use crate::astro::data::iers::Ut1Entry;
use crate::astro::frames::transforms::{
    gcrs_to_itrs_matrix_with_polar_motion, mat3_vec3_mul, mat3_vec3_mul_unchecked,
    polar_motion_matrix, FrameTransformError, PolarMotion, Ut1Gate,
};
use crate::astro::math::dyadic::{
    interpolate_exact, round_binary64, scale_exact, sum_products, BINARY64_SHIFT,
};
use crate::astro::math::mat3::{inline_rxr, inline_tr, Mat3};
use crate::astro::math::vec3::cross3;
use crate::astro::time::civil::{
    civil_fields_from_j2000_nanos, civil_fields_from_j2000_seconds, exact_j2000_seconds_of_split,
    j2000_seconds_from_split, StatedEpoch, J2000_NOON_OFFSET_S,
};
use crate::astro::time::eop::CoverageError;
use crate::astro::time::exact::ExactSeconds;
use crate::astro::time::model::{Instant, TimeScale};
use crate::astro::time::scales::{LeapSecondEntry, TimeScales, TimeTables};
use crate::astro::time::{DegradeReason, Validated, ValidityMode};
use num_bigint::BigInt;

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
    ///
    /// A split Julian date is read as seconds past J2000 in the instant's own
    /// scale, and a UTC or GLONASST `:60` label in either stored form as the
    /// inserted second it names. An integer-nanosecond instant counts nanoseconds from J2000
    /// (2000-01-01 12:00:00) in its own scale, in whole 86400 s days, and
    /// names the same calendar label exactly: `Nanos(0)` in UTC is
    /// 2000-01-01 12:00:00 UTC. The label is resolved as
    /// [`TimeScales::from_scale`] resolves it, so a count outside the calendar
    /// years that time scale accepts returns
    /// [`FrameTransformError::InvalidInput`].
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
        let omega = self.earth_rotation_vector_itrf_rad_s;
        let rotated = mat3_vec3_mul_unchecked(&self.gcrf_to_itrf, &velocity_gcrf_km_s);
        let ordinary = sub(rotated, cross3(omega, position_itrf_km));
        let velocity = core::array::from_fn(|i| {
            if ordinary[i].is_finite() {
                return ordinary[i];
            }
            let [a, b, c] = self.gcrf_to_itrf[i];
            let [x, y, z] = velocity_gcrf_km_s;
            let j = (i + 1) % 3;
            let k = (i + 2) % 3;
            sum_products(
                [a, b, c, -omega[j], omega[k]],
                [x, y, z, position_itrf_km[k], position_itrf_km[j]],
            )
            .map_or(f64::NAN, |sum| round_binary64(&sum, 2 * BINARY64_SHIFT))
        });
        validate_vec3("velocity_itrf_km_s", &velocity)?;
        Ok((position_itrf_km, velocity))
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
        let omega = self.earth_rotation_vector_itrf_rad_s;
        let transport = cross3(omega, position_itrf_km);
        let velocity_rotating = add(velocity_itrf_km_s, transport);
        let ordinary = mat3_vec3_mul_unchecked(&self.itrf_to_gcrf, &velocity_rotating);
        let velocity_gcrf_km_s = if ordinary.iter().all(|v| v.is_finite()) {
            ordinary
        } else {
            let exact_rotating: [BigInt; 3] = core::array::from_fn(|i| {
                let j = (i + 1) % 3;
                let k = (i + 2) % 3;
                sum_products(
                    [1.0, omega[j], -omega[k]],
                    [
                        velocity_itrf_km_s[i],
                        position_itrf_km[k],
                        position_itrf_km[j],
                    ],
                )
                .expect("finite transport inputs")
            });
            core::array::from_fn(|i| {
                if ordinary[i].is_finite() {
                    return ordinary[i];
                }
                let sum = exact_rotating
                    .iter()
                    .zip(self.itrf_to_gcrf[i])
                    .fold(BigInt::ZERO, |sum, (v, r)| {
                        sum + scale_exact(v.clone(), r).expect("finite rotation")
                    });
                round_binary64(&sum, 3 * BINARY64_SHIFT)
            })
        };
        validate_vec3("velocity_gcrf_km_s", &velocity_gcrf_km_s)?;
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

#[derive(Debug, Clone, PartialEq)]
struct OwnedTimeTables {
    leap_seconds: Box<[LeapSecondEntry]>,
    ut1_utc: Box<[Ut1Entry]>,
}

/// Earth-orientation provider backed by a time-ordered polar-motion series.
///
/// By default, the embedded UT1 table supplies Earth-rotation timing; call
/// [`Self::with_time_tables`] to supply caller-loaded leap-second and UT1-UTC
/// tables instead. This provider adds caller-supplied `xp`/`yp` EOP samples
/// and linearly interpolates polar motion at propagation epochs. Queries
/// outside the polar-motion sample coverage return an error instead of
/// silently clamping.
#[derive(Debug, Clone, PartialEq)]
pub struct PolarMotionSeriesEarthOrientationProvider {
    samples: Box<[PolarMotionSample]>,
    validity: ValidityMode,
    time_tables: Option<OwnedTimeTables>,
}

impl PolarMotionSeriesEarthOrientationProvider {
    /// Build a provider from at least two strictly increasing samples.
    ///
    /// Sample epochs and both polar-motion coordinates must be finite,
    /// including for samples supplied through public fields. The provider
    /// returns [`FrameTransformError::InvalidInput`] before checking epoch order.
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
            time_tables: None,
        })
    }

    /// Attach caller-supplied leap-second and UT1-UTC tables (for example
    /// parsed from `finals2000A.all`, EOP C04, and `leap-seconds.list`) so
    /// Earth rotation uses those tables instead of the built-in UT1 table.
    pub fn with_time_tables(
        mut self,
        leap_seconds: Vec<LeapSecondEntry>,
        ut1_utc: Vec<Ut1Entry>,
    ) -> Result<Self, FrameTransformError> {
        TimeTables::new(&leap_seconds, &ut1_utc)
            .map_err(|_| invalid_input("time_tables", "invalid leap-second or UT1-UTC tables"))?;
        self.time_tables = Some(OwnedTimeTables {
            leap_seconds: leap_seconds.into_boxed_slice(),
            ut1_utc: ut1_utc.into_boxed_slice(),
        });
        Ok(self)
    }

    /// This provider under an explicit UT1 [`ValidityMode`], as
    /// [`TdbEarthOrientationProvider::with_validity`].
    pub fn with_validity(mut self, validity: ValidityMode) -> Self {
        self.validity = validity;
        self
    }

    /// Interpolate polar motion at a TDB epoch.
    ///
    /// Between two samples each coordinate is `before + fraction * (after -
    /// before)` with `fraction = (epoch - start) / (end - start)`. The
    /// interpolant uses exact arithmetic when an intermediate overflows or
    /// large opposing coordinates lose precision near a zero crossing.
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
                let interpolate = |lo: f64, hi: f64| {
                    let value: f64 = lo + alpha * (hi - lo);
                    // Large opposing poles can lose the query's offset near
                    // their zero crossing even when the span is finite.
                    let extreme_cancellation = lo.signum() != hi.signum()
                        && lo.abs().min(hi.abs()) > f64::MAX.sqrt()
                        && value.abs() <= 4.0 * f64::EPSILON * lo.abs();
                    if !extreme_cancellation && span.is_finite() && value.is_finite() {
                        return value;
                    }
                    interpolate_exact(
                        before.epoch_tdb_seconds,
                        after.epoch_tdb_seconds,
                        epoch_tdb_seconds,
                        lo,
                        hi,
                    )
                    .unwrap_or(f64::NAN)
                };
                PolarMotion::from_radians(
                    interpolate(before.polar_motion.xp_rad, after.polar_motion.xp_rad),
                    interpolate(before.polar_motion.yp_rad, after.polar_motion.yp_rad),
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
        let ts = match &self.time_tables {
            None => time_scales_from_scale_j2000_seconds(TimeScale::Tdb, epoch_tdb_seconds)?,
            Some(owned) => {
                if !epoch_tdb_seconds.is_finite() {
                    return Err(invalid_input("epoch_tdb_seconds", "must be finite"));
                }
                let (year, month, day, hour, minute, second) =
                    civil_fields_from_j2000_seconds(epoch_tdb_seconds).ok_or_else(|| {
                        invalid_input("epoch_tdb_seconds", "outside the calendar range")
                    })?;
                let tables = TimeTables {
                    leap_seconds: &owned.leap_seconds,
                    ut1_utc: &owned.ut1_utc,
                };
                TimeScales::from_scale_validated_with_tables(
                    TimeScale::Tdb,
                    year,
                    month,
                    day,
                    hour,
                    minute,
                    second,
                    self.validity,
                    tables,
                )
                .map_err(|err| match err {
                    CoverageError::OutsideCoverage(reason) => {
                        FrameTransformError::Ut1OutsideCoverage { reason }
                    }
                    CoverageError::InvalidInput { .. } => {
                        invalid_input("epoch_tdb_seconds", "time-scale conversion failed")
                    }
                })?
                .value
            }
        };
        let polar_motion = self.polar_motion_at_tdb_seconds(epoch_tdb_seconds)?;
        EarthOrientation::from_time_scales_with_validity(&ts, polar_motion, self.validity)
            .map(|validated| validated.value)
    }

    fn ut1_validity(&self) -> ValidityMode {
        self.validity
    }
}

pub(crate) fn time_scales_from_instant(epoch: Instant) -> Result<TimeScales, FrameTransformError> {
    let seconds = match epoch.stated() {
        StatedEpoch::LeapSecond(label) => {
            return TimeScales::from_utc(label.year, label.month, label.day, 23, 59, label.second)
                .map_err(|_| invalid_input("epoch", "time-scale conversion failed"));
        }
        StatedEpoch::Split(jd) => {
            let seconds = j2000_seconds_from_split(jd.jd_whole, jd.fraction);
            // A last tick just before a UTC midnight can collapse onto
            // that boundary in scalar J2000 seconds. Recover the second
            // within its own minute before choosing the UTC date.
            let boundary = match epoch.scale {
                TimeScale::Utc => Some(J2000_NOON_OFFSET_S as f64),
                TimeScale::Glonasst => Some(54_000.0),
                _ => None,
            };
            if boundary == Some(seconds.rem_euclid(SECONDS_PER_DAY)) {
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
                    // Strictly before a positive leap second, a split JD within
                    // half an ULP of 60 s rounds `second` to 60.0: resolve the
                    // start of the leap second rather than jumping forward by a
                    // full second onto the next midnight. Exact midnight (where
                    // `exact == seconds`) and ordinary days fall through.
                    let boundary_exact = ExactSeconds::from_integer(seconds as i128);
                    let before_boundary = exact.sub(&boundary_exact).sign().is_lt();
                    if second == 60.0 && before_boundary && (0..=9999).contains(&year) {
                        if let Ok(ts) = TimeScales::from_scale(
                            epoch.scale,
                            year,
                            month,
                            day,
                            hour,
                            minute,
                            second,
                        ) {
                            return Ok(ts);
                        }
                    }
                }
            }
            seconds
        }
        StatedEpoch::Nanos(nanos) => {
            let outside = || invalid_input("epoch", "outside the calendar range");
            let (year, month, day, hour, minute, second) =
                civil_fields_from_j2000_nanos(nanos).ok_or_else(outside)?;
            if !(0..=9999).contains(&year) {
                return Err(outside());
            }
            return TimeScales::from_scale(epoch.scale, year, month, day, hour, minute, second)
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
    fn glonass_nanoseconds_preserve_the_last_tick_before_a_leap_second() {
        let boundary = crate::astro::time::civil::j2000_seconds(2017, 1, 1, 3, 0, 0.0) as i128;
        let epoch = Instant::from_nanos(TimeScale::Glonasst, boundary * 1_000_000_000 - 1);
        let actual = EarthOrientation::from_instant(epoch).unwrap();
        let expected = EarthOrientation::from_utc(2016, 12, 31, 23, 59, 59.999_999_999).unwrap();
        assert_eq!(orientation_bits(&actual), orientation_bits(&expected));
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
        use crate::astro::time::{normalize_julian_date_split, JulianDateSplit};
        let half_s = 0.5 / 86_400.0;
        // On the midnight itself the pair is that of the label 23:59:60.5.
        for (split, second) in [
            (
                normalize_julian_date_split(2_457_754.5, -half_s).unwrap(),
                59.5,
            ),
            (JulianDateSplit::new(2_457_754.5, -half_s).unwrap(), 60.5),
        ] {
            let epoch = Instant::from_julian_date(TimeScale::Utc, split);
            let expected = TimeScales::from_utc(2016, 12, 31, 23, 59, second).unwrap();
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
    fn polar_motion_series_interpolates_extremes() {
        let first = PolarMotionSample::from_radians(0.0, -1e308, 1e308).unwrap();
        let last = PolarMotionSample::from_radians(2.0, 1e308, -1e308).unwrap();
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![first, last]).unwrap();
        assert_eq!(
            provider.polar_motion_at_tdb_seconds(0.0).unwrap(),
            first.polar_motion
        );
        let midpoint = provider.polar_motion_at_tdb_seconds(1.0).unwrap();
        // Exact midpoint of opposite coordinates.
        assert_eq!(
            [midpoint.xp_rad.to_bits(), midpoint.yp_rad.to_bits()],
            [0, 0]
        );

        let a = PolarMotionSample::from_radians(-1e308, 0.0, 2.0).unwrap();
        let b = PolarMotionSample::from_radians(1e308, 2.0, 0.0).unwrap();
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![a, b]).unwrap();
        let midpoint = provider.polar_motion_at_tdb_seconds(0.0).unwrap();
        assert_eq!(
            [midpoint.xp_rad.to_bits(), midpoint.yp_rad.to_bits()],
            [1.0_f64.to_bits(); 2]
        );
    }

    #[test]
    fn ordinary_polar_motion_preserves_interpolation_bits_near_j2000() {
        let first = PolarMotionSample::from_radians(-43_200.0, 1e-9, 0.0).unwrap();
        let last = PolarMotionSample::from_radians(43_200.0, 1e-6, 0.0).unwrap();
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![first, last]).unwrap();
        let pole = provider.polar_motion_at_tdb_seconds(1e-12).unwrap();
        // Regression lock for ordinary linear interpolation near J2000.
        assert_eq!(pole.xp_rad.to_bits(), 0x3ea0_cb43_23af_f742);
        assert_eq!(pole.yp_rad.to_bits(), 0);
    }

    #[test]
    fn polar_motion_preserves_offsets_across_extreme_epochs() {
        for limit in [1e308, 8e307] {
            let samples =
                [-limit, limit].map(|t| PolarMotionSample::from_radians(t, t, -t).unwrap());
            let provider =
                PolarMotionSeriesEarthOrientationProvider::new(samples.to_vec()).unwrap();
            for t in [-1.0, 1.0, f64::MIN_POSITIVE] {
                let pole = provider.polar_motion_at_tdb_seconds(t).unwrap();
                // The two exact lines are x = t and y = -t.
                assert_eq!(pole.xp_rad.to_bits(), t.to_bits());
                assert_eq!(pole.yp_rad.to_bits(), (-t).to_bits());
            }
        }
    }

    #[test]
    fn polar_motion_keeps_an_asymmetric_zero_crossing() {
        let samples = [-1.4e307, 8e307].map(|t| PolarMotionSample::from_radians(t, t, -t).unwrap());
        let provider = PolarMotionSeriesEarthOrientationProvider::new(samples.to_vec()).unwrap();
        let pole = provider.polar_motion_at_tdb_seconds(0.0).unwrap();
        // The two exact lines pass through the origin.
        assert_eq!([pole.xp_rad.to_bits(), pole.yp_rad.to_bits()], [0; 2]);
    }

    #[test]
    fn state_transport_checks_forward_overflow_and_keeps_inverse_velocity() {
        use num_rational::BigRational;
        use num_traits::ToPrimitive;

        let ts = TimeScales::from_utc(2000, 1, 1, 12, 0, 0.0).unwrap();
        let orientation = EarthOrientation::from_time_scales(&ts).unwrap();
        let r = orientation.gcrf_to_itrf_matrix();
        assert!(r[0].iter().all(|x| x.abs() < 0.99));
        let rt = orientation.itrf_to_gcrf_matrix();
        let m = f64::MAX;
        let vx = 0.99999 * m;
        let position = mat3_vec3_mul(&rt, &[0.0, m / 2.0, 0.0]).unwrap();
        let velocity = mat3_vec3_mul(&rt, &[vx, 0.0, 0.0]).unwrap();
        assert!(matches!(
            orientation.gcrf_to_itrf_state_km(position, velocity),
            Err(FrameTransformError::InvalidInput {
                field: "velocity_itrf_km_s",
                ..
            }),
        ));
        let (_, velocity) = orientation
            .itrf_to_gcrf_state_km([0.0, -m / 2.0, 0.0], [vx, 0.0, 0.0])
            .unwrap();
        // The transported velocity has one nonzero component. Evaluate each
        // exact binary product and sum as a rational before conversion.
        let binary = |x| BigRational::from_float(x).unwrap();
        let transported = binary(vx) + binary(OMEGA_E_DOT_RAD_S) * binary(m / 2.0);
        let expected =
            r[0].map(|coefficient| (binary(coefficient) * &transported).to_f64().unwrap());
        assert_eq!(velocity.map(f64::to_bits), expected.map(f64::to_bits));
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
    fn polar_motion_series_rejects_nonfinite_samples_before_their_order() {
        let samples = || {
            vec![
                PolarMotionSample::from_arcseconds(0.0, 0.10, 0.20).expect("sample"),
                PolarMotionSample::from_arcseconds(10.0, 0.20, 0.30).expect("sample"),
            ]
        };
        let error = |field| FrameTransformError::InvalidInput {
            field,
            reason: "must be finite",
        };

        // A coordinate set to NaN after construction would be returned as it
        // stands at its own knot.
        for (index, field) in [(0, "xp_rad"), (1, "yp_rad")] {
            let mut mutated = samples();
            if field == "xp_rad" {
                mutated[index].polar_motion.xp_rad = f64::NAN;
            } else {
                mutated[index].polar_motion.yp_rad = f64::INFINITY;
            }
            assert_eq!(
                PolarMotionSeriesEarthOrientationProvider::new(mutated),
                Err(error(field))
            );
        }

        // A NaN epoch passes the order check and panicked in the knot search.
        for index in [0, 1] {
            let mut mutated = samples();
            mutated[index].epoch_tdb_seconds = f64::NAN;
            assert_eq!(
                PolarMotionSeriesEarthOrientationProvider::new(mutated),
                Err(invalid_input("samples", "epochs must be finite"))
            );
        }
        let mut reversed = samples();
        reversed.reverse();
        reversed[1].epoch_tdb_seconds = f64::NEG_INFINITY;
        assert_eq!(
            PolarMotionSeriesEarthOrientationProvider::new(reversed),
            Err(invalid_input("samples", "epochs must be finite"))
        );
    }

    #[test]
    fn polar_motion_series_interpolates_extreme_coordinates_and_epochs() {
        let bits = |pole: PolarMotion| [pole.xp_rad.to_bits(), pole.yp_rad.to_bits()];

        // Coordinates of +-1e308 rad at TDB 0 s and 2 s: the difference
        // overflows, the interpolant does not. Each expected value is exact:
        // the fraction is 1/4 or 1/2, and each value 1e308 times a power of
        // two.
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_radians(0.0, 1e308, -1e308).expect("sample"),
            PolarMotionSample::from_radians(2.0, -1e308, 1e308).expect("sample"),
        ])
        .expect("series provider");
        for (epoch, xp, yp) in [
            (0.0, 1e308, -1e308),
            (0.5, 5e307, -5e307),
            (1.0, 0.0, 0.0),
            (2.0, -1e308, 1e308),
        ] {
            let pole = provider.polar_motion_at_tdb_seconds(epoch).expect("pole");
            assert_eq!(
                bits(pole),
                [xp, yp].map(|value: f64| value.to_bits()),
                "{epoch}"
            );
        }
        let orientation = provider
            .orientation_at_tdb_seconds(1.0)
            .expect("orientation at the midpoint");
        let expected = TdbEarthOrientationProvider::new()
            .orientation_at_tdb_seconds(1.0)
            .expect("zero pole");
        assert_eq!(orientation_bits(&orientation), orientation_bits(&expected));

        // Epochs of +-1e308 s: the span overflows, and the fractions at TDB
        // -5e307 s and 0 s are exactly 1/4 and 1/2. The coordinates are
        // 2^-20 and 3 * 2^-20, and -2^-21 and 2^-21, so the interpolants are
        // exact.
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_radians(
                -1e308,
                9.536_743_164_062_5e-7,
                -4.768_371_582_031_25e-7,
            )
            .expect("sample"),
            PolarMotionSample::from_radians(
                1e308,
                2.861_022_949_218_75e-6,
                4.768_371_582_031_25e-7,
            )
            .expect("sample"),
        ])
        .expect("series provider");
        let midpoint = provider.polar_motion_at_tdb_seconds(0.0).expect("pole");
        assert_eq!(
            bits(midpoint),
            [1.907_348_632_812_5e-6_f64.to_bits(), 0.0_f64.to_bits()]
        );
        let quarter = provider.polar_motion_at_tdb_seconds(-5e307).expect("pole");
        assert_eq!(
            bits(quarter),
            [
                1.430_511_474_609_375e-6_f64.to_bits(),
                (-2.384_185_791_015_625e-7_f64).to_bits()
            ]
        );
        let orientation = provider
            .orientation_at_tdb_seconds(0.0)
            .expect("orientation at J2000");
        let expected = TdbEarthOrientationProvider::with_polar_motion(midpoint)
            .orientation_at_tdb_seconds(0.0)
            .expect("fixed pole");
        assert_eq!(orientation_bits(&orientation), orientation_bits(&expected));

        // Both spans overflow, but the coordinates equal plus or minus
        // the epoch at both endpoints and therefore throughout the interval.
        let provider = PolarMotionSeriesEarthOrientationProvider::new(vec![
            PolarMotionSample::from_radians(-1e308, -1e308, 1e308).unwrap(),
            PolarMotionSample::from_radians(1e308, 1e308, -1e308).unwrap(),
        ])
        .unwrap();
        let pole = provider.polar_motion_at_tdb_seconds(1.0).unwrap();
        assert_eq!(bits(pole), [1.0_f64.to_bits(), (-1.0_f64).to_bits()]);
    }

    fn orientation_bits(orientation: &EarthOrientation) -> Vec<u64> {
        let ts = orientation.time_scales();
        [
            ts.jd_whole,
            ts.ut1_fraction,
            ts.tt_fraction,
            ts.tdb_fraction,
            ts.jd_ut1,
            ts.jd_tt,
            ts.jd_tdb,
        ]
        .into_iter()
        .chain(orientation.gcrf_to_itrf_matrix().into_iter().flatten())
        .chain(orientation.earth_rotation_vector_itrf_rad_s())
        .map(f64::to_bits)
        .collect()
    }

    const NANOS_PER_DAY: i128 = 86_400 * 1_000_000_000;
    const J2000_MIDNIGHT_NANOS: i128 = -NANOS_PER_DAY / 2;

    #[test]
    fn a_utc_nanosecond_count_of_zero_is_j2000_noon_in_every_variant() {
        use crate::astro::time::model::JulianDateSplit;

        let noon = Instant::from_nanos(TimeScale::Utc, 0);
        let pole = PolarMotion::from_arcseconds(0.125, -0.25).expect("pole");
        let zero_pole = EarthOrientation::from_utc(2000, 1, 1, 12, 0, 0.0).expect("J2000 noon");
        let with_pole =
            EarthOrientation::from_utc_with_polar_motion(2000, 1, 1, 12, 0, 0.0, pole).unwrap();

        let from_nanos = EarthOrientation::from_instant(noon).expect("nanosecond instant");
        assert_eq!(orientation_bits(&from_nanos), orientation_bits(&zero_pole));
        let from_nanos = EarthOrientation::from_instant_with_polar_motion(noon, pole).unwrap();
        assert_eq!(orientation_bits(&from_nanos), orientation_bits(&with_pole));
        for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
            let validated = EarthOrientation::from_instant_with_validity(noon, pole, mode).unwrap();
            assert_eq!(validated.degraded, None);
            assert_eq!(validated.value.ut1_degraded(), None);
            assert_eq!(
                orientation_bits(&validated.value),
                orientation_bits(&with_pole)
            );
        }

        // The split Julian date of the same label keeps its bits.
        let split = Instant::from_julian_date(
            TimeScale::Utc,
            JulianDateSplit::new(2_451_545.0, 0.0).expect("split date"),
        );
        let from_split = EarthOrientation::from_instant(split).expect("split instant");
        assert_eq!(orientation_bits(&from_split), orientation_bits(&zero_pole));
    }

    #[test]
    fn a_nanosecond_count_names_its_label_on_both_sides_of_midnight() {
        let cases = [
            (
                TimeScale::Utc,
                J2000_MIDNIGHT_NANOS - 1,
                (1999, 12, 31, 23, 59, 59.999_999_999),
            ),
            (
                TimeScale::Utc,
                J2000_MIDNIGHT_NANOS,
                (2000, 1, 1, 0, 0, 0.0),
            ),
            (
                TimeScale::Utc,
                J2000_MIDNIGHT_NANOS + 1,
                (2000, 1, 1, 0, 0, 1e-9),
            ),
            (
                TimeScale::Gpst,
                J2000_MIDNIGHT_NANOS - 1,
                (1999, 12, 31, 23, 59, 59.999_999_999),
            ),
            (
                TimeScale::Tt,
                J2000_MIDNIGHT_NANOS + 1,
                (2000, 1, 1, 0, 0, 1e-9),
            ),
            (TimeScale::Tt, 0, (2000, 1, 1, 12, 0, 0.0)),
            (
                TimeScale::Tai,
                -NANOS_PER_DAY * 365 - 1,
                (1999, 1, 1, 11, 59, 59.999_999_999),
            ),
        ];
        for (scale, nanos, (year, month, day, hour, minute, second)) in cases {
            let ts = TimeScales::from_scale(scale, year, month, day, hour, minute, second)
                .expect("calendar label");
            let expected = EarthOrientation::from_time_scales(&ts).expect("label orientation");
            let actual = EarthOrientation::from_instant(Instant::from_nanos(scale, nanos))
                .expect("nanosecond instant");
            assert_eq!(
                orientation_bits(&actual),
                orientation_bits(&expected),
                "{scale:?} {nanos}"
            );
        }
    }

    #[test]
    fn a_non_utc_nanosecond_count_matches_its_split_julian_date() {
        use crate::astro::time::model::JulianDateSplit;

        // 2004-06-30 12:00:00 and 18:00:00 GPST: whole days and a quarter
        // day past J2000, exact in both representations.
        for (days, quarter) in [(1642_i128, 0_i128), (1642, 1)] {
            let nanos = days * NANOS_PER_DAY + quarter * NANOS_PER_DAY / 4;
            let split = JulianDateSplit::new(2_451_545.0 + days as f64, quarter as f64 * 0.25)
                .expect("split date");
            let from_nanos =
                EarthOrientation::from_instant(Instant::from_nanos(TimeScale::Gpst, nanos))
                    .expect("nanosecond instant");
            let from_split =
                EarthOrientation::from_instant(Instant::from_julian_date(TimeScale::Gpst, split))
                    .expect("split instant");
            assert_eq!(orientation_bits(&from_nanos), orientation_bits(&from_split));
        }
    }

    #[test]
    fn a_nanosecond_count_follows_the_ut1_validity_mode() {
        // 9999-12-31 23:59:59.999999999 TT, after the UT1 table; one
        // nanosecond later is year 10000, outside every time scale.
        let year_10000 = (2_921_940 * 86_400 - 43_200) * 1_000_000_000_i128;
        let last = Instant::from_nanos(TimeScale::Tt, year_10000 - 1);
        assert!(matches!(
            EarthOrientation::from_instant(last),
            Err(FrameTransformError::Ut1OutsideCoverage {
                reason: DegradeReason::AfterCoverage
            })
        ));
        let accepted = EarthOrientation::from_instant_with_validity(
            last,
            PolarMotion::ZERO,
            ValidityMode::Permissive,
        )
        .expect("permissive orientation");
        assert_eq!(accepted.degraded, Some(DegradeReason::AfterCoverage));
        let ts = TimeScales::from_scale(TimeScale::Tt, 9999, 12, 31, 23, 59, 59.999_999_999)
            .expect("last TT label");
        let expected = EarthOrientation::from_time_scales_with_validity(
            &ts,
            PolarMotion::ZERO,
            ValidityMode::Permissive,
        )
        .expect("label orientation");
        assert_eq!(
            orientation_bits(&accepted.value),
            orientation_bits(&expected.value)
        );

        // Before the UT1 table: 1962-01-01 12:00:00 UTC.
        let early = Instant::from_nanos(TimeScale::Utc, -13_879 * NANOS_PER_DAY);
        assert!(matches!(
            EarthOrientation::from_instant(early),
            Err(FrameTransformError::Ut1OutsideCoverage {
                reason: DegradeReason::BeforeCoverage
            })
        ));
        let accepted = EarthOrientation::from_instant_with_validity(
            early,
            PolarMotion::ZERO,
            ValidityMode::Permissive,
        )
        .expect("permissive orientation");
        assert_eq!(accepted.degraded, Some(DegradeReason::BeforeCoverage));

        for nanos in [year_10000, i128::MAX, i128::MIN, -year_10000 * 2] {
            for scale in [TimeScale::Utc, TimeScale::Tt] {
                let epoch = Instant::from_nanos(scale, nanos);
                for mode in [ValidityMode::Strict, ValidityMode::Permissive] {
                    let result = EarthOrientation::from_instant_with_validity(
                        epoch,
                        PolarMotion::ZERO,
                        mode,
                    );
                    assert!(
                        matches!(result, Err(FrameTransformError::InvalidInput { .. })),
                        "{scale:?} {nanos}: {result:?}"
                    );
                }
            }
        }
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

    #[test]
    fn split_jd_just_before_leap_second_does_not_skip_the_leap_second() {
        // 2016-12-31 23:59:60.0 UTC is JD 2457754.5 on the pre-leap UTC axis
        // (TAI = 2017-01-01 00:00:36.0, TT = 2017-01-01 00:01:08.184).
        // A split JD that sums to JD 2457754.5 from the double before it must
        // resolve 23:59:60.0 UTC, not jump +1 s to 2017-01-01 00:00:00.0 UTC.
        // On the boundary itself a negative fraction is a label of the inserted
        // second, and 1e-20 day before its end is the last `f64` second there.
        let expected = TimeScales::from_utc(2016, 12, 31, 23, 59, 60.0).expect("leap start");
        let last = TimeScales::from_utc(2016, 12, 31, 23, 59, 61.0_f64.next_down()).unwrap();
        let after_leap = TimeScales::from_utc(2017, 1, 1, 0, 0, 0.0).expect("after leap");
        for (scale, jd_whole) in [
            (TimeScale::Utc, 2_457_754.5),
            (TimeScale::Glonasst, 2_457_754.625),
        ] {
            let label = crate::astro::time::model::JulianDateSplit::new(jd_whole, -1.0e-20)
                .expect("valid split JD");
            let label = EarthOrientation::from_instant(Instant::from_julian_date(scale, label))
                .expect("orientation in the leap second")
                .time_scales();
            assert_eq!(label.jd_whole.to_bits(), last.jd_whole.to_bits());
            assert_eq!(label.tt_fraction.to_bits(), last.tt_fraction.to_bits());

            let anchor = jd_whole.next_down();
            let jd = crate::astro::time::model::JulianDateSplit::new(
                anchor,
                (jd_whole - anchor) - 1.0e-20,
            )
            .expect("valid split JD");
            let eo = EarthOrientation::from_instant(Instant::from_julian_date(scale, jd))
                .expect("orientation before leap second");
            let ts = eo.time_scales();
            assert_eq!(
                ts.jd_whole.to_bits(),
                expected.jd_whole.to_bits(),
                "{scale:?}"
            );
            assert_eq!(
                ts.tt_fraction.to_bits(),
                expected.tt_fraction.to_bits(),
                "{scale:?}"
            );

            // Exact midnight stays after the leap second (2017-01-01 00:00:00 UTC).
            let midnight = crate::astro::time::model::JulianDateSplit::new(jd_whole, 0.0)
                .expect("valid midnight JD");
            let midnight_instant = Instant::from_julian_date(scale, midnight);
            let eo_midnight = EarthOrientation::from_instant(midnight_instant).expect("midnight");
            let ts_midnight = eo_midnight.time_scales();
            assert_eq!(
                ts_midnight.jd_whole.to_bits(),
                after_leap.jd_whole.to_bits(),
                "{scale:?} midnight"
            );
            assert_eq!(
                ts_midnight.tt_fraction.to_bits(),
                after_leap.tt_fraction.to_bits(),
                "{scale:?} midnight"
            );
        }
    }

    #[cfg(sidereon_repo_tests)]
    #[test]
    fn skyfield_itrs_rotation_matches_all_epochs_bit_for_bit() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../tests/fixtures/skyfield_itrs_rotation.json"
        ))
        .expect("parse skyfield_itrs_rotation.json");
        assert_eq!(fixture["skyfield"].as_str(), Some("1.54"));
        assert_eq!(fixture["numpy"].as_str(), Some("2.5.5"));
        let epochs = fixture["epochs"].as_array().expect("epochs array");
        assert!(epochs.len() >= 300, "expected >= 300 epochs");

        let hex_bits = |v: &serde_json::Value| {
            u64::from_str_radix(v.as_str().expect("hex bits"), 16).expect("valid hex")
        };

        for row in epochs {
            let utc = row["utc"].as_array().expect("utc fields");
            let year = utc[0].as_i64().unwrap() as i32;
            let month = utc[1].as_i64().unwrap() as i32;
            let day = utc[2].as_i64().unwrap() as i32;
            let hour = utc[3].as_i64().unwrap() as i32;
            let minute = utc[4].as_i64().unwrap() as i32;
            let second = f64::from_bits(hex_bits(&utc[5]));

            let eo = EarthOrientation::from_utc_with_validity(
                year,
                month,
                day,
                hour,
                minute,
                second,
                PolarMotion::ZERO,
                ValidityMode::Permissive,
            )
            .unwrap_or_else(|err| {
                panic!("{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second}: {err:?}")
            })
            .value;
            let got = eo.gcrf_to_itrf_matrix();
            let expected = row["itrs"].as_array().expect("itrs matrix");
            for (i, got_row) in got.iter().enumerate() {
                let exp_row = expected[i].as_array().expect("itrs row");
                for (j, &got_val) in got_row.iter().enumerate() {
                    let exp_bits = hex_bits(&exp_row[j]);
                    assert_eq!(
                        got_val.to_bits(),
                        exp_bits,
                        "{year}-{month:02}-{day:02} {hour:02}:{minute:02}:{second} [{i},{j}]"
                    );
                }
            }
        }
    }
}
