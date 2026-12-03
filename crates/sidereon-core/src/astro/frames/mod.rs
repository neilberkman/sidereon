//! Astronomical frame transforms and Earth orientation.
//!
//! The precise frame-transform substrate, a public part of the core crate. It
//! exposes:
//!
//! - [`nutation`] - IAU 2000A nutation in longitude/obliquity, mean obliquity,
//!   the nutation rotation matrix, and the equation-of-equinoxes complementary
//!   terms. Depends on [`crate::astro::data::iau2000a`] + [`crate::astro::math::mat3`].
//! - [`precession`] - IAU 2006 precession matrix and the ICRS->J2000 frame bias.
//!   Depends on [`crate::astro::math::mat3`].
//! - [`orientation`] - a cacheable full GCRF<->ITRF Earth-orientation
//!   evaluation built from the existing transform substrate.
//! - [`transforms`] - the transform engine: TEME->GCRS, GCRS->ITRS,
//!   ITRS->geodetic (WGS84), geodetic->ITRS, and topocentric az/el/range.
//!   Depends on [`nutation`], [`precession`], [`crate::astro::math::mat3`],
//!   and [`crate::astro::time::scales`].
//!
//! [`transforms::gcrs_to_itrs_matrix`] follows Skyfield's celestial factors
//! and matches the tested fixture vectors bit for bit.
//! [`transforms::gcrs_to_true_of_date_matrix`] uses Orekit's IERS 2010
//! mean-of-date bias and precession at split TT. The two transformations
//! can have different celestial factors, including at J2000.

pub mod iau2006;
mod iau2006_data;
pub mod iers2010;
pub mod nutation;
pub mod orientation;
pub mod precession;
pub mod transforms;

pub use iers2010::date::Offset as TerrestrialTimeOffset;
pub use iers2010::{Iers2010EarthOrientationProvider, Iers2010EopSample};
pub use orientation::{
    EarthOrientation, EarthOrientationProvider, PolarMotionSample,
    PolarMotionSeriesEarthOrientationProvider, TdbEarthOrientationProvider,
};
