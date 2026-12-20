pub(crate) mod ad;
pub(crate) mod angles;
pub(crate) mod brent;
pub(crate) mod cephes;
pub(crate) mod dual;
pub(crate) mod dyadic;
pub(crate) mod fast_math;
mod fast_math_exp;
pub(crate) mod fdlibm;
pub mod interp;
pub(crate) mod kepler;
pub mod least_squares;
pub mod linear;
pub mod mat3;
pub(crate) mod netlib;
/// Polynomial operations module within the mathematical subsystem.
///
/// Currently serves as a namespace placeholder with no exported items.
pub mod polynomial;
pub mod portable;
pub mod robust;
pub(crate) mod rotation;
pub mod special;
pub mod vec3;
pub(crate) mod wide;

pub(crate) use angles::{normalize_angle, wrap_to_pi, SMALL, TWO_PI};
pub(crate) use portable::{f64_cmp_nan_last, f64_max, f64_min, fma_exact, powi, sincos_exact};
