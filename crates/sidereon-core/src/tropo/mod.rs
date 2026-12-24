//! Tropospheric delay model.
//!
//! Computes the neutral-atmosphere (tropospheric) delay on a GNSS signal as a
//! Saastamoinen (1972) zenith hydrostatic and wet delay, driven by supplied
//! surface meteorology, mapped to the line of sight by the Niell (1996)
//! continued-fraction mapping functions (NMF). The zenith primitives and the
//! mapping primitives are exposed separately so a caller can apply the distinct
//! hydrostatic and wet mappings, and a convenience entry composes the full
//! slant delay.
//!
//! The tropospheric delay is non-dispersive: it has the same sign and magnitude
//! for code and carrier phase, and it is a positive additive range error. The
//! returned delays are positive meters that increase the measured pseudorange;
//! `delay_m > 0` means the signal arrived later and the pseudorange is too long
//! by `delay_m`.
//!
//! Angles are radians internally (`_rad`); height is the WGS84 ellipsoidal
//! height in meters carried by [`Wgs84Geodetic`]. Pressure is hectopascals,
//! temperature is kelvin, and relative humidity is a unit fraction in `[0, 1]`.

mod saastamoinen;
mod vmf;
mod zwd;

use crate::astro::constants::time::SECONDS_PER_DAY_I64;
use crate::astro::time::civil::fractional_day_of_year_from_instant;
use crate::astro::time::model::{Instant, InstantRepr};
use crate::astro::time::RtklibEpoch;

use crate::error::{Error, Result};
use crate::frame::Wgs84Geodetic;
use crate::validate;

pub(crate) use saastamoinen::{
    extended_atmosphere, extended_slant_m, niell_mapping, rtklib_tropmodel_m, slant_components,
    StandardAtmosphere,
};
pub use zwd::{
    tropo_delay_xyz as tropo_zwd_delay_xyz, zenith_wet_delay as zwd_zenith_wet_delay,
    AltitudeClamp, ZwdEpoch, ZwdProfile, ZwdSlantOptions,
};

/// Nanoseconds in the 400 years after which the Gregorian calendar repeats.
const GREGORIAN_CYCLE_NANOS: i128 = crate::astro::time::civil::DAYS_PER_GREGORIAN_CYCLE as i128
    * SECONDS_PER_DAY_I64 as i128
    * 1_000_000_000;
const MIN_CALENDAR_JULIAN_DATE: f64 = 1_721_425.0;
const MAX_CALENDAR_JULIAN_DATE: f64 = 5_373_485.0;

/// Niell mapping lower validity bound in radians.
///
/// Niell's published NMF tables are defined down to 3 degrees elevation. The
/// checked public mapping entry rejects lower elevations instead of silently
/// evaluating the singular `1 / sin(elevation)` term outside that domain. The
/// unchecked internal kernels keep their original operation order for bitwise agreement
/// tests and solver-specific callers that own their own validity policy.
pub const NIELL_MIN_MAPPING_ELEVATION_RAD: f64 = core::f64::consts::PI / 180.0 * 3.0;

/// Back-compatible alias for the checked troposphere mapping lower bound.
pub const TROPO_MIN_MAPPING_ELEVATION_RAD: f64 = NIELL_MIN_MAPPING_ELEVATION_RAD;

/// Surface meteorological conditions at the receiver.
///
/// These are the inputs to the Saastamoinen zenith delays. Pressure is in
/// hectopascals (millibars) because that is the unit the troposphere formulas
/// and meteorological products use; temperature is absolute (kelvin) to avoid a
/// Celsius zero-point slip; relative humidity is a unit fraction in `[0, 1]`,
/// not a percentage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Met {
    /// Total atmospheric pressure in hectopascals (= millibars).
    pub pressure_hpa: f64,
    /// Ambient temperature in kelvin.
    pub temperature_k: f64,
    /// Relative humidity as a unit fraction in `[0, 1]` (0.5 == 50%).
    pub relative_humidity: f64,
}

impl Met {
    /// No weather stated: zero in all three fields, which no weather has. A precise point
    /// positioning solve takes the standard atmosphere at the receiver's height for it,
    /// with a relative humidity of 0.5. The delay functions of this module refuse it.
    pub const UNSTATED: Self = Self::new_unchecked(0.0, 0.0, 0.0);

    /// The standard atmosphere at sea level: 1013.25 hPa, 288.15 K and a relative
    /// humidity of 0.5.
    pub const STANDARD_SEA_LEVEL: Self = Self::new_unchecked(1013.25, 288.15, 0.5);

    /// Whether the values are those of [`Met::UNSTATED`].
    pub(crate) fn is_unstated(&self) -> bool {
        *self == Self::UNSTATED
    }

    /// The weather a solve uses at a receiver of `height_m`: `self` where it states one,
    /// otherwise the standard atmosphere there.
    pub(crate) fn for_solve(self, height_m: f64) -> Self {
        if !self.is_unstated() {
            return self;
        }
        let standard =
            saastamoinen::extended_atmosphere(height_m, Self::STANDARD_SEA_LEVEL.relative_humidity);
        Self::new_unchecked(
            standard.pressure_hpa,
            standard.temperature_k,
            standard.relative_humidity,
        )
    }

    /// Construct surface meteorology from explicit values.
    pub fn new(pressure_hpa: f64, temperature_k: f64, relative_humidity: f64) -> Result<Self> {
        validate_met_values(pressure_hpa, temperature_k, relative_humidity)?;
        Ok(Self {
            pressure_hpa,
            temperature_k,
            relative_humidity,
        })
    }

    pub(crate) const fn new_unchecked(
        pressure_hpa: f64,
        temperature_k: f64,
        relative_humidity: f64,
    ) -> Self {
        Self {
            pressure_hpa,
            temperature_k,
            relative_humidity,
        }
    }

    /// Standard-atmosphere pressure and temperature for an ellipsoidal height,
    /// carrying the supplied relative humidity through unchanged.
    ///
    /// A convenience for callers without live meteorology. The height is clamped
    /// to be non-negative before the standard pressure and temperature lapses
    /// are applied, so a below-sea-level height yields the sea-level values.
    pub fn standard(height_m: f64, relative_humidity: f64) -> Result<Self> {
        validate::finite(height_m, "height_m").map_err(non_finite)?;
        validate_relative_humidity(relative_humidity)?;
        let met = Self::standard_unchecked(height_m, relative_humidity);
        validate_met(met)?;
        Ok(met)
    }

    pub(crate) fn standard_unchecked(height_m: f64, relative_humidity: f64) -> Self {
        let s = saastamoinen::standard_atmosphere(height_m, relative_humidity);
        Self {
            pressure_hpa: s.pressure_hpa,
            temperature_k: s.temperature_k,
            relative_humidity: s.relative_humidity,
        }
    }
}

/// Tropospheric zenith-delay model selector.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum TropoModel {
    /// Saastamoinen (1972) zenith hydrostatic + wet delays.
    Saastamoinen,
    /// Saastamoinen hydrostatic term plus an exponential ZWD wet profile.
    ZwdAltitudeScaled(ZwdProfile),
}

/// Tropospheric mapping-function selector.
///
/// Not `Eq`: the [`MappingModel::Vmf1`] variant carries the floating-point `a`
/// coefficients of the VMF1 data product, so only `PartialEq` is available.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MappingModel {
    /// Niell (1996) mapping functions (NMF), driven by a climatological table.
    Niell,
    /// Vienna Mapping Function 1 (VMF1, Böhm 2006), site-wise form: the
    /// continued fraction with the supplied hydrostatic/wet `a` coefficients
    /// from the VMF1 numerical-weather-model data product at the station and
    /// epoch, and VMF1's own `b`, `c` coefficients. No height correction (the
    /// site-wise `a` are already valid at the station). Both factors are the
    /// exact value of the published equations, rounded once. See `vmf`.
    Vmf1 {
        /// Hydrostatic `a` coefficient from the VMF1 data product.
        ah: f64,
        /// Wet `a` coefficient from the VMF1 data product.
        aw: f64,
    },
}

/// Zenith tropospheric delay split into its hydrostatic and wet parts.
///
/// The two components are returned separately because the Niell mapping applies
/// a distinct hydrostatic and wet mapping factor; the total slant delay is
/// `dry_m * mapping.dry + wet_m * mapping.wet`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZenithDelay {
    /// Zenith hydrostatic (dry) delay in positive meters.
    pub dry_m: f64,
    /// Zenith wet delay in positive meters.
    pub wet_m: f64,
}

/// Dimensionless mapping factors at a given elevation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MappingFactors {
    /// Hydrostatic mapping factor (includes the height correction).
    pub dry: f64,
    /// Wet mapping factor.
    pub wet: f64,
}

/// Zenith tropospheric delay (hydrostatic + wet) from supplied meteorology.
///
/// The receiver geodetic latitude and ellipsoidal height come from `receiver`;
/// the surface pressure, temperature, and humidity come from `met`. Both
/// components are returned as positive meters. They are the terms of RTKLIB
/// `tropmodel` at the zenith: with `met` from [`Met::standard`] at the receiver
/// height, `dry_m + wet_m` is `tropmodel` at an elevation of `pi / 2`, and the
/// hydrostatic gravity term takes a below-ellipsoid height as zero, as
/// `tropmodel` does.
///
/// A height outside the model's validity range `[-100, 1e4]` meters is clamped
/// into that range before evaluation rather than rejected, so a transient solver
/// state never aborts the solve; an in-range height takes the identical code path
/// and is bit-for-bit unchanged.
pub fn tropo_zenith(model: TropoModel, receiver: Wgs84Geodetic, met: Met) -> Result<ZenithDelay> {
    validate_receiver(receiver)?;
    validate_met(met)?;
    validate_tropo_model(model)?;

    let receiver = clamp_receiver_height(receiver);
    let delay = tropo_zenith_unchecked(model, receiver, met);
    validate::finite(delay.dry_m, "zenith_dry_m").map_err(non_finite)?;
    validate::finite(delay.wet_m, "zenith_wet_m").map_err(non_finite)?;
    Ok(delay)
}

pub(crate) fn tropo_zenith_unchecked(
    model: TropoModel,
    receiver: Wgs84Geodetic,
    met: Met,
) -> ZenithDelay {
    match model {
        TropoModel::Saastamoinen => {
            let z = saastamoinen::zenith_delays(
                met.pressure_hpa,
                met.temperature_k,
                met.relative_humidity,
                receiver.lat_rad,
                receiver.height_m,
            );
            ZenithDelay {
                dry_m: z.zhd_m,
                wet_m: z.zwd_m,
            }
        }
        TropoModel::ZwdAltitudeScaled(profile) => {
            let z = saastamoinen::zenith_delays(
                met.pressure_hpa,
                met.temperature_k,
                met.relative_humidity,
                receiver.lat_rad,
                receiver.height_m,
            );
            ZenithDelay {
                dry_m: z.zhd_m,
                wet_m: zwd::zenith_wet_delay_unchecked(profile, receiver.height_m),
            }
        }
    }
}

/// Troposphere hydrostatic and wet mapping factors at the given elevation.
///
/// The mapping depends on the receiver geodetic latitude and ellipsoidal height
/// (via `receiver`) and on the fractional day-of-year (derived from `epoch`),
/// hence both are arguments. The hydrostatic mapping carries the height
/// correction; the wet mapping does not. [`MappingModel::Niell`] is RTKLIB
/// `tropmapf` built without `IERS_MODEL`, with the day of year RTKLIB `time2doy`
/// forms from `epoch` held as whole seconds and a fraction.
///
/// The checked public entry enforces the published mapping validity domain used
/// by the current mapping models: elevations outside
/// [`NIELL_MIN_MAPPING_ELEVATION_RAD`] through the zenith, or receiver heights
/// outside `[-100, 1e4]` meters, return
/// [`Error::InvalidInput`](crate::Error::InvalidInput). An elevation inside
/// `[3 deg, 90 deg]` with an in-range height takes the identical code path and
/// is bit-for-bit unchanged.
pub fn tropo_mapping(
    model: MappingModel,
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    epoch: Instant,
) -> Result<MappingFactors> {
    validate_mapping_model(model)?;
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_mapping_elevation(elevation_rad)?;
    validate_receiver(receiver)?;
    validate_mapping_height(receiver)?;
    validate_instant(epoch)?;

    let mapping = tropo_mapping_unchecked(model, elevation_rad, receiver, epoch);
    validate::finite(mapping.dry, "mapping_dry").map_err(non_finite)?;
    validate::finite(mapping.wet, "mapping_wet").map_err(non_finite)?;
    Ok(mapping)
}

/// Troposphere hydrostatic and wet mapping factors at an [`RtklibEpoch`].
///
/// Matches [`tropo_mapping`] while taking the whole seconds and binary64
/// second fraction of an [`RtklibEpoch`] directly, without projecting onto
/// integer nanoseconds or a split-Julian-date day fraction first.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::RtklibEpoch;
/// use sidereon_core::atmosphere::{tropo_mapping_at_rtklib_epoch, MappingModel};
/// use sidereon_core::constants::DEG_TO_RAD;
/// use sidereon_core::Wgs84Geodetic;
///
/// let receiver = Wgs84Geodetic::new(49.144 * DEG_TO_RAD, 12.879 * DEG_TO_RAD, 666.0).unwrap();
/// let epoch = RtklibEpoch::from_civil(2020, 6, 25, 4, 15, 12.345_678_901_234).unwrap();
/// let factors = tropo_mapping_at_rtklib_epoch(
///     MappingModel::Niell,
///     25.0 * DEG_TO_RAD,
///     receiver,
///     epoch,
/// )
/// .unwrap();
/// assert!(factors.dry > 2.0 && factors.wet > 2.0);
/// ```
pub fn tropo_mapping_at_rtklib_epoch(
    model: MappingModel,
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    epoch: RtklibEpoch,
) -> Result<MappingFactors> {
    validate_mapping_model(model)?;
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_mapping_elevation(elevation_rad)?;
    validate_receiver(receiver)?;
    validate_mapping_height(receiver)?;
    validate_rtklib_epoch(epoch)?;

    let mapping = match model {
        MappingModel::Niell => {
            let doy = epoch.day_of_year();
            let m = saastamoinen::niell_mapping(
                elevation_rad,
                receiver.lat_rad,
                receiver.height_m,
                doy,
            );
            MappingFactors {
                dry: m.mh,
                wet: m.mw,
            }
        }
        MappingModel::Vmf1 { ah, aw } => {
            let m = vmf::vmf1_mapping(elevation_rad, receiver.lat_rad, epoch.into(), ah, aw);
            MappingFactors {
                dry: m.mh,
                wet: m.mw,
            }
        }
    };
    validate::finite(mapping.dry, "mapping_dry").map_err(non_finite)?;
    validate::finite(mapping.wet, "mapping_wet").map_err(non_finite)?;
    Ok(mapping)
}

pub(crate) fn tropo_mapping_unchecked(
    model: MappingModel,
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    epoch: Instant,
) -> MappingFactors {
    match model {
        MappingModel::Niell => {
            let doy = fractional_day_of_year(epoch);
            let m = saastamoinen::niell_mapping(
                elevation_rad,
                receiver.lat_rad,
                receiver.height_m,
                doy,
            );
            MappingFactors {
                dry: m.mh,
                wet: m.mw,
            }
        }
        MappingModel::Vmf1 { ah, aw } => {
            let m = vmf::vmf1_mapping(elevation_rad, receiver.lat_rad, epoch.into(), ah, aw);
            MappingFactors {
                dry: m.mh,
                wet: m.mw,
            }
        }
    }
}

/// [`tropo_mapping_unchecked`] over the heights of [`extended_atmosphere`]: the same bits
/// from -1000 m to 20,000 m, and Niell factors of zero outside the extended heights.
pub(crate) fn extended_tropo_mapping(
    model: MappingModel,
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    epoch: Instant,
) -> MappingFactors {
    match model {
        MappingModel::Niell => {
            let m = saastamoinen::extended_niell_mapping(
                elevation_rad,
                receiver.lat_rad,
                receiver.height_m,
                fractional_day_of_year(epoch),
            );
            MappingFactors {
                dry: m.mh,
                wet: m.mw,
            }
        }
        MappingModel::Vmf1 { .. } => tropo_mapping_unchecked(model, elevation_rad, receiver, epoch),
    }
}

/// Full slant tropospheric delay in positive meters.
///
/// Composes the Saastamoinen zenith delays and the Niell mapping into the total
/// line-of-sight delay `dry_m * mapping.dry + wet_m * mapping.wet`. The delay is
/// zero for an elevation at or below the horizon and for a height outside the
/// model's validity range `[-100, 1e4]` meters; inside that range the result is
/// positive.
///
/// Transient out-of-domain inputs are handled, not rejected, matching the RTKLIB
/// `tropmodel()` oracle: an elevation at or below the horizon and a height
/// outside the validity range both return `Ok(0.0)`, and an elevation past the
/// zenith is clamped to the zenith. This preserves the existing slant-delay
/// path. For standalone mapping factors, use [`tropo_mapping`], which enforces
/// the 3 to 90 degree elevation domain and the model height range. An elevation
/// in `(0, pi/2]` with an in-range height is bit-for-bit unchanged.
///
/// The day of year is the one RTKLIB `time2doy` forms from `epoch`, held as whole
/// seconds and a fraction, and the zenith terms and mapping factors are those of
/// [`tropo_zenith`] and [`tropo_mapping`].
pub fn tropo_slant(
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    met: Met,
    epoch: Instant,
) -> Result<f64> {
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_receiver(receiver)?;
    validate_met(met)?;
    validate_instant(epoch)?;

    // Clamp an over-zenith elevation down to the zenith; a sub-horizon elevation
    // and an out-of-range height fall to the kernel's permissive zero gate
    // (slant_components), matching RTKLIB tropmodel(). In-domain inputs pass
    // through unchanged: el.min(FRAC_PI_2) == el for el in (0, pi/2].
    let elevation_rad = elevation_rad.min(core::f64::consts::FRAC_PI_2);
    let delay_m = tropo_slant_unchecked(elevation_rad, receiver, met, epoch);
    validate::finite(delay_m, "tropo_slant_m").map_err(non_finite)?;
    Ok(delay_m)
}

/// Full slant tropospheric delay in positive meters at an [`RtklibEpoch`].
///
/// Matches [`tropo_slant`] (`dry_m * mapping.dry + wet_m * mapping.wet`) while
/// reading the whole seconds and binary64 second fraction of [`RtklibEpoch`]
/// directly for RTKLIB's `time2doy`, without projecting onto integer
/// nanoseconds or a split-Julian-date day fraction first.
///
/// # Example
///
/// ```
/// use sidereon_core::astro::time::RtklibEpoch;
/// use sidereon_core::atmosphere::{tropo_slant_at_rtklib_epoch, Met};
/// use sidereon_core::constants::DEG_TO_RAD;
/// use sidereon_core::Wgs84Geodetic;
///
/// let receiver = Wgs84Geodetic::new(49.144 * DEG_TO_RAD, 12.879 * DEG_TO_RAD, 666.0).unwrap();
/// let met = Met::standard(receiver.height_m, 0.7).unwrap();
/// let epoch = RtklibEpoch::from_civil(2020, 6, 25, 4, 15, 12.345_678_901_234).unwrap();
/// let slant_m = tropo_slant_at_rtklib_epoch(25.0 * DEG_TO_RAD, receiver, met, epoch).unwrap();
/// assert!(slant_m > 4.0);
/// ```
pub fn tropo_slant_at_rtklib_epoch(
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    met: Met,
    epoch: RtklibEpoch,
) -> Result<f64> {
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_receiver(receiver)?;
    validate_met(met)?;
    validate_rtklib_epoch(epoch)?;

    let elevation_rad = elevation_rad.min(core::f64::consts::FRAC_PI_2);
    let doy = epoch.day_of_year();
    let delay_m = slant_components(
        elevation_rad,
        receiver,
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        doy,
    )
    .slant_m;
    validate::finite(delay_m, "tropo_slant_m").map_err(non_finite)?;
    Ok(delay_m)
}

pub(crate) fn tropo_slant_unchecked(
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    met: Met,
    epoch: Instant,
) -> f64 {
    let doy = fractional_day_of_year(epoch);
    slant_components(
        elevation_rad,
        receiver,
        met.pressure_hpa,
        met.temperature_k,
        met.relative_humidity,
        doy,
    )
    .slant_m
}

/// Slant tropospheric delay (meters) with a selectable mapping function.
///
/// Composes the Saastamoinen zenith hydrostatic and wet delays with the chosen
/// mapping (`MappingModel::Niell` or `MappingModel::Vmf1`):
/// `zenith.dry * mapping.dry + zenith.wet * mapping.wet`. With `Niell` this is
/// bit-identical to [`tropo_slant_unchecked`] (same zenith and mapping
/// primitives, same combination order) in `[-100, 1e4]` meters. It goes on over the
/// heights of the extended standard atmosphere, -5000 m to 84,852 m; outside them, and
/// at or below the horizon, it is zero.
pub(crate) fn tropo_slant_with_mapping_unchecked(
    model: MappingModel,
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    met: Met,
    epoch: Instant,
) -> f64 {
    if elevation_rad <= 0.0 || !saastamoinen::in_atmosphere(receiver.height_m) {
        return 0.0;
    }
    let zenith = tropo_zenith_unchecked(TropoModel::Saastamoinen, receiver, met);
    let mapping = extended_tropo_mapping(model, elevation_rad, receiver, epoch);
    zenith.dry_m * mapping.dry + zenith.wet_m * mapping.wet
}

/// The slant delay of the standard atmosphere at the receiver, meters: [`tropo_slant`]
/// with [`Met::standard`], bit for bit in `[-100, 1e4]` meters, continued over the
/// heights of [`extended_atmosphere`] and zero outside them.
pub(crate) fn standard_tropo_slant(
    elevation_rad: f64,
    receiver: Wgs84Geodetic,
    relative_humidity: f64,
    epoch: Instant,
) -> Result<f64> {
    validate::finite(elevation_rad, "elevation_rad").map_err(non_finite)?;
    validate_receiver(receiver)?;
    validate_relative_humidity(relative_humidity)?;
    validate_instant(epoch)?;

    let delay_m = extended_slant_m(
        elevation_rad.min(core::f64::consts::FRAC_PI_2),
        receiver,
        extended_atmosphere(receiver.height_m, relative_humidity),
        fractional_day_of_year(epoch),
    );
    validate::finite(delay_m, "tropo_slant_m").map_err(non_finite)?;
    Ok(delay_m)
}

fn validate_tropo_model(model: TropoModel) -> Result<()> {
    match model {
        TropoModel::Saastamoinen => Ok(()),
        TropoModel::ZwdAltitudeScaled(profile) => zwd::validate_profile(profile),
    }
}

fn validate_mapping_model(model: MappingModel) -> Result<()> {
    match model {
        MappingModel::Niell => Ok(()),
        MappingModel::Vmf1 { ah, aw } => {
            validate::finite(ah, "mapping.vmf1.ah").map_err(non_finite)?;
            if ah <= 0.0 {
                return Err(invalid_input("mapping.vmf1.ah", "not positive"));
            }
            validate::finite(aw, "mapping.vmf1.aw").map_err(non_finite)?;
            if aw <= 0.0 {
                return Err(invalid_input("mapping.vmf1.aw", "not positive"));
            }
            Ok(())
        }
    }
}

fn validate_mapping_elevation(elevation_rad: f64) -> Result<()> {
    if elevation_rad < NIELL_MIN_MAPPING_ELEVATION_RAD {
        return Err(invalid_input("elevation_rad", "below mapping validity"));
    }
    if elevation_rad > core::f64::consts::FRAC_PI_2 {
        return Err(invalid_input("elevation_rad", "above mapping validity"));
    }
    Ok(())
}

fn validate_mapping_height(receiver: Wgs84Geodetic) -> Result<()> {
    if !(saastamoinen::MET_GATE_LOW_M..=saastamoinen::MET_GATE_HI_M).contains(&receiver.height_m) {
        return Err(invalid_input(
            "receiver.height_m",
            "outside mapping validity",
        ));
    }
    Ok(())
}

fn validate_met(met: Met) -> Result<()> {
    validate_met_values(met.pressure_hpa, met.temperature_k, met.relative_humidity)
}

fn validate_met_values(
    pressure_hpa: f64,
    temperature_k: f64,
    relative_humidity: f64,
) -> Result<()> {
    validate::finite(pressure_hpa, "pressure_hpa").map_err(non_finite)?;
    if pressure_hpa <= 0.0 {
        return Err(invalid_input("pressure_hpa", "not positive"));
    }
    validate::finite(temperature_k, "temperature_k").map_err(non_finite)?;
    if temperature_k <= 0.0 {
        return Err(invalid_input("temperature_k", "not positive"));
    }
    validate_relative_humidity(relative_humidity)
}

fn validate_relative_humidity(relative_humidity: f64) -> Result<()> {
    validate::finite(relative_humidity, "relative_humidity").map_err(non_finite)?;
    if !(0.0..=1.0).contains(&relative_humidity) {
        return Err(invalid_input("relative_humidity", "out of range"));
    }
    Ok(())
}

fn validate_receiver(receiver: Wgs84Geodetic) -> Result<()> {
    validate::finite(receiver.lat_rad, "receiver.lat_rad").map_err(non_finite)?;
    validate::finite(receiver.lon_rad, "receiver.lon_rad").map_err(non_finite)?;
    validate::finite(receiver.height_m, "receiver.height_m").map_err(non_finite)?;
    if !(-core::f64::consts::FRAC_PI_2..=core::f64::consts::FRAC_PI_2).contains(&receiver.lat_rad) {
        return Err(invalid_input("receiver.lat_rad", "out of range"));
    }
    if !(-core::f64::consts::PI..=core::f64::consts::PI).contains(&receiver.lon_rad) {
        return Err(invalid_input("receiver.lon_rad", "out of range"));
    }
    // The height range is not rejected here: an out-of-range height is a
    // recoverable transient solver state, clamped or zeroed downstream rather
    // than erroring. Only a non-finite height (caught above) is unusable.
    Ok(())
}

/// Clamp a receiver's ellipsoidal height into the model's validity range.
///
/// In-range heights are returned unchanged (the clamp is the identity on
/// `[-100, 1e4]` meters), so in-domain output stays bit-for-bit identical; only a
/// transient out-of-range height is pulled to the nearest boundary.
fn clamp_receiver_height(receiver: Wgs84Geodetic) -> Wgs84Geodetic {
    Wgs84Geodetic {
        height_m: receiver
            .height_m
            .clamp(saastamoinen::MET_GATE_LOW_M, saastamoinen::MET_GATE_HI_M),
        ..receiver
    }
}

fn validate_instant(epoch: Instant) -> Result<()> {
    match crate::astro::time::civil::civil_clock_instant(epoch).repr {
        InstantRepr::JulianDate(split) => {
            validate::finite(split.jd_whole, "epoch.jd_whole").map_err(non_finite)?;
            validate::finite(split.fraction, "epoch.fraction").map_err(non_finite)?;
            if !(-1.0..=1.0).contains(&split.fraction) {
                return Err(invalid_input("epoch.fraction", "out of range"));
            }
            let jd = split.jd_whole + split.fraction;
            validate::finite(jd, "epoch.julian_date").map_err(non_finite)?;
            if !(MIN_CALENDAR_JULIAN_DATE..=MAX_CALENDAR_JULIAN_DATE).contains(&jd) {
                return Err(invalid_input("epoch.julian_date", "out of range"));
            }
        }
        InstantRepr::Nanos(_) => {}
    }
    Ok(())
}

fn validate_rtklib_epoch(epoch: RtklibEpoch) -> Result<()> {
    let (_, fraction) = epoch.parts();
    validate::finite(fraction, "epoch.fraction").map_err(non_finite)?;
    if !(0.0..=1.0).contains(&fraction) {
        return Err(invalid_input("epoch.fraction", "out of range"));
    }
    Ok(())
}

fn non_finite(error: validate::FieldError) -> Error {
    invalid_input(error.field(), error.reason())
}

fn invalid_input(field: &'static str, reason: &'static str) -> Error {
    Error::InvalidInput(format!("{field} {reason}"))
}

/// Fractional day-of-year carried by an instant, Jan 1 00:00:00 = 1.0.
///
/// The Niell seasonal term needs the continuous day-of-year (it carries the
/// fractional time of day). This is RTKLIB `time2doy` on the instant held as
/// whole seconds and a fraction (`gtime_t`): the seconds since January 1 of its
/// year divided by 86400, plus one. A nanosecond count too large for whole
/// seconds is first reduced by whole 400-year calendar cycles, which have the
/// same days of the year.
fn fractional_day_of_year(epoch: Instant) -> f64 {
    let mut civil = crate::astro::time::civil::civil_clock_instant(epoch);
    if let InstantRepr::Nanos(nanos) = &mut civil.repr {
        if i64::try_from(nanos.div_euclid(1_000_000_000)).is_err() {
            *nanos = nanos.rem_euclid(GREGORIAN_CYCLE_NANOS);
        }
    }
    crate::astro::time::RtklibEpoch::from_instant(civil).map_or_else(
        || fractional_day_of_year_from_instant(epoch),
        crate::astro::time::RtklibEpoch::day_of_year,
    )
}

#[cfg(all(test, sidereon_repo_tests))]
mod tests;
