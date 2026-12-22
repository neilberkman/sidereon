//! Dense trust-region reflective nonlinear least squares. The default
//! [`NetlibNumerics`] backend supplies the netlib SVD and reductions and
//! portable elementary functions. The solver supports SciPy's five losses,
//! two-point and analytic Jacobians, and parameter scaling.
//!
//! - [`trf::trf_solve`] accepts residual and Jacobian callbacks.
//! - [`model::solve_model`] accepts a [`model::ResidualModel`].
//! - [`data::solve_data_problem`] fits linear, polynomial, and exponential data.
//! - [`batch`] provides leave-one-out and multi-start solves.
//!
//! Explicit backend entry points accept any [`trf::HostNumerics`].
//!
//! # Example
//!
//! This model has the least-squares solution `[1.0, 2.0]`.
//!
//! ```
//! use trust_region_least_squares::model::{solve_model, ResidualModel};
//! use trust_region_least_squares::trf::TrfOptions;
//!
//! struct Consistent;
//! impl ResidualModel for Consistent {
//!     fn residual(&self, x: &[f64], out: &mut Vec<f64>) {
//!         out.clear();
//!         out.push(x[0] - 1.0);
//!         out.push(x[1] - 2.0);
//!         out.push(0.0);
//!     }
//!     // The Jacobian defaults to the bit-exact 2-point finite difference.
//! }
//!
//! let result = solve_model(&Consistent, &[1.0, 1.0], &TrfOptions::default())
//!     .expect("solve");
//!
//! assert!(result.success());
//! assert_eq!(result.x, [1.0, 2.0]);
//! ```

pub mod batch;
pub mod data;
#[allow(dead_code, unused_imports, unused_macros)]
mod exact;
#[allow(dead_code, unused_imports, unused_macros)]
mod least_norm;
#[allow(dead_code, unused_imports, unused_macros)]
mod lifting;
#[allow(dead_code, unused_imports, unused_macros)]
mod long;
#[allow(dead_code, unused_imports, unused_macros)]
mod modular;
// `hostlapack` loads a host LAPACK/BLAS at runtime through `libloading`, which
// has no wasm32 backend (no `dlopen`), so it cannot compile for wasm targets.
// The default netlib backend is available on all targets.
#[cfg(not(target_arch = "wasm32"))]
pub mod hostlapack;
pub mod loss;
pub mod lsq_linear;
pub mod model;
mod netlib;
pub mod nnls;
pub mod numdiff;
pub mod parity;
mod portable;
pub mod qp;
mod rational;
pub mod trf;

pub use netlib::NetlibNumerics;

/// Raise `base` to an integer power by repeated squaring, reproducing
/// `compiler-builtins`' `__powidf2` loop, multiplication order, and reciprocal
/// handling for negative exponents on every target.
#[inline]
pub(crate) fn powi(mut base: f64, exponent: i32) -> f64 {
    let reciprocal = exponent < 0;
    let mut power = exponent.unsigned_abs();
    let mut result = 1.0;
    loop {
        if power & 1 != 0 {
            result *= base;
        }
        power >>= 1;
        if power == 0 {
            break;
        }
        base *= base;
    }
    if reciprocal {
        1.0 / result
    } else {
        result
    }
}

#[cfg(test)]
mod powi_tests {
    use super::powi;

    #[test]
    fn powi_handles_edge_cases_and_reciprocal_order() {
        assert_eq!(powi(0.0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(-0.0, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::INFINITY, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::NEG_INFINITY, 0).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(f64::NAN, 0).to_bits(), 1.0_f64.to_bits());

        assert_eq!(powi(-0.0, 1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(-0.0, 2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(-0.0, 3).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(-0.0, -1).to_bits(), f64::NEG_INFINITY.to_bits());
        assert_eq!(powi(-0.0, -2).to_bits(), f64::INFINITY.to_bits());
        assert_eq!(powi(-0.0, -3).to_bits(), f64::NEG_INFINITY.to_bits());

        assert_eq!(powi(f64::NEG_INFINITY, -1).to_bits(), (-0.0_f64).to_bits());
        assert_eq!(powi(f64::NEG_INFINITY, -2).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(-1.0, i32::MIN).to_bits(), 1.0_f64.to_bits());
        assert_eq!(powi(-1.0, i32::MAX).to_bits(), (-1.0_f64).to_bits());
        assert_eq!(powi(2.0, -1024).to_bits(), 0.0_f64.to_bits());
        assert_eq!(powi(0.5, 1074).to_bits(), 1_u64);
        assert_eq!(powi(0.5, -1023).to_bits(), powi(2.0, 1023).to_bits());
        assert!(powi(f64::NAN, 3).is_nan());
        assert!(powi(f64::NAN, -3).is_nan());

        let base = 6_378.137_f64;
        let sq = base * base;
        let fourth = sq * sq;
        let fifth = base * fourth;
        let seventh = (base * sq) * fourth;
        assert_eq!(powi(base, 5).to_bits(), fifth.to_bits());
        assert_eq!(powi(base, -5).to_bits(), (1.0 / fifth).to_bits());
        assert_eq!(powi(base, 7).to_bits(), seventh.to_bits());
        assert_eq!(powi(base, -7).to_bits(), (1.0 / seventh).to_bits());
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[allow(clippy::disallowed_methods)] // intentional Linux __powidf2 comparison
    fn powi_matches_std_powi_on_linux() {
        let bases = [
            0.0,
            -0.0,
            1.0,
            -1.0,
            0.5,
            2.0,
            3.0,
            10.0,
            6_378.137,
            26_560.0,
            f64::MIN_POSITIVE,
            f64::MAX,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        for &base in &bases {
            for exponent in (-32..=32).chain([i32::MIN, -1024, -1023, 1023, 1024, i32::MAX]) {
                let expected = std::hint::black_box(base).powi(std::hint::black_box(exponent));
                assert_eq!(
                    powi(base, exponent).to_bits(),
                    expected.to_bits(),
                    "mismatch for base={base} exponent={exponent}"
                );
            }
        }
    }
}
