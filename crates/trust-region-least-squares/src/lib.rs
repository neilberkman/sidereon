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
// `hostlapack` loads a host LAPACK/BLAS at runtime through `libloading`, which
// has no wasm32 backend (no `dlopen`), so it cannot compile for wasm targets.
// The default netlib backend is available on all targets.
#[cfg(not(target_arch = "wasm32"))]
pub mod hostlapack;
pub mod loss;
pub mod model;
mod netlib;
pub mod numdiff;
pub mod parity;
pub mod trf;

pub use netlib::NetlibNumerics;
