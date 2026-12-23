//! SciPy robust loss functions, reproduced bit-for-bit.
//!
//! This module mirrors the exact float sequence SciPy 1.18.0 uses for robust
//! (non-`linear`) losses, so the trust-region iteration in [`crate::trf`] can
//! reproduce `scipy.optimize.least_squares(..., loss=..., f_scale=...)` down to
//! the last bit. Three SciPy source locations are mirrored verbatim:
//!
//! - `scipy/optimize/_lsq/least_squares.py`: the `IMPLEMENTED_LOSSES` rho
//!   functions (`huber`, `soft_l1`, `cauchy`, `arctan`) and
//!   `construct_loss_function` (the `z = (f / f_scale) ** 2` substitution, the
//!   `rho[0] *= f_scale**2` / `rho[2] /= f_scale**2` rescaling, and the
//!   `cost_only` shortcut `0.5 * f_scale**2 * sum(rho[0])`).
//! - `scipy/optimize/_lsq/common.py`: `scale_for_robust_loss_function`, the
//!   IRLS reweighting `J_scale = rho[1] + 2*rho[2]*f**2`, the `< EPS` floor, the
//!   `J_scale **= 0.5`, the `f *= rho[1] / J_scale`, and the per-row
//!   `left_multiply(J, J_scale)`.
//! - `numpy.sum`'s pairwise summation, reproduced in [`pairwise_sum`] so the
//!   robust cost `0.5 * sum(rho[0])` is bit-identical.
//!
//! NumPy's scalar-exponent `power` dispatch uses multiplication for `**2`
//! and square root for `**0.5`. The `**-0.5` and `**-1.5` powers use the
//! general power operation.
//!
//! SciPy's ndarray `z ** -0.5` and `z ** -1.5` expressions pass through both
//! the outer ndarray operation and the `power` ufunc without a shortcut. Their
//! exponents miss the inner loop's stride-0 table, so they reach its per-CPU
//! fall-through kernel. They are therefore the only loss expressions routed
//! through the host-numerics seam ([`crate::trf::HostNumerics::power`]), via
//! the `_with` variants below; Cauchy `log1p` and Arctan `atan` are also routed
//! through their corresponding hooks on those variants. Every other primitive
//! stays a direct Rust operation because that is what NumPy itself does. In
//! practice that means `huber` (over the compressed `z[z > 1]` subset SciPy
//! passes) and `soft_l1` (over the whole `1 + z` vector); neither the
//! `cost_only` path of any loss nor the hook-less paths dispatches.

use crate::trf::{BackendError, HostNumerics};

/// `numpy.finfo(float).eps`, used as the `scale_for_robust_loss_function` floor.
const EPS: f64 = f64::EPSILON;

/// Errors from the robust-loss helpers when their slice arguments are
/// inconsistent or an injected host backend breaks its contract, so the public
/// API returns a typed error rather than panicking on an out-of-bounds index.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LossError {
    /// A slice argument had a length inconsistent with `m = f.len()` / `n`.
    LengthMismatch {
        what: &'static str,
        expected: usize,
        got: usize,
    },
    /// An injected [`HostNumerics::power`] returned a vector whose length is not the
    /// length of the input it was handed.
    HostPowerLength { expected: usize, got: usize },
    /// An injected host-numerics backend failed while evaluating a power.
    Backend(BackendError),
}

impl std::fmt::Display for LossError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LossError::LengthMismatch {
                what,
                expected,
                got,
            } => write!(f, "{what} has length {got}, expected {expected}"),
            LossError::HostPowerLength { expected, got } => {
                write!(f, "host power returned {got} values, expected {expected}")
            }
            LossError::Backend(err) => write!(f, "host numerics backend error: {err}"),
        }
    }
}

impl std::error::Error for LossError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            LossError::Backend(err) => Some(err),
            _ => None,
        }
    }
}

/// SciPy's `loss` selector for `least_squares`.
///
/// `Linear` is the identity loss (`rho(z) = z`); the others are SciPy's robust
/// `IMPLEMENTED_LOSSES`. With `Linear`, no reweighting is applied and the
/// solver follows its ordinary least-squares trajectory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Loss {
    #[default]
    Linear,
    SoftL1,
    Huber,
    Cauchy,
    Arctan,
}

impl Loss {
    /// The label of this choice: `linear`, `soft_l1`, `huber`, `cauchy` or `arctan`.
    pub const fn label(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::SoftL1 => "soft_l1",
            Self::Huber => "huber",
            Self::Cauchy => "cauchy",
            Self::Arctan => "arctan",
        }
    }

    /// The choice with exactly this [`Self::label`], `None` for any other text.
    pub fn from_label(label: &str) -> Option<Self> {
        match label {
            "linear" => Some(Self::Linear),
            "soft_l1" => Some(Self::SoftL1),
            "huber" => Some(Self::Huber),
            "cauchy" => Some(Self::Cauchy),
            "arctan" => Some(Self::Arctan),
            _ => None,
        }
    }
}

/// The `(3, m)` rho array SciPy materializes for a robust loss: `rho0 = rho(z)`,
/// `rho1 = rho'(z)`, `rho2 = rho''(z)` (after `construct_loss_function`'s
/// `f_scale` rescaling of `rho0`/`rho2`).
#[derive(Debug, Clone, PartialEq)]
pub struct Rho {
    pub rho0: Vec<f64>,
    pub rho1: Vec<f64>,
    pub rho2: Vec<f64>,
}

/// SciPy's constructed `loss_function`, carrying `loss` and `f_scale`.
#[derive(Debug, Clone, Copy)]
pub struct LossFunction {
    pub loss: Loss,
    pub f_scale: f64,
}

impl LossFunction {
    pub fn new(loss: Loss, f_scale: f64) -> Self {
        Self { loss, f_scale }
    }

    /// Mirrors `construct_loss_function`'s full path (`cost_only=False`):
    /// `z = (f / f_scale)**2`, fill `rho`, then `rho[0] *= f_scale**2` and
    /// `rho[2] /= f_scale**2`.
    ///
    /// This is the pure-Rust path; [`LossFunction::evaluate_with`] is the same
    /// computation with the derivative powers routed through a host backend.
    pub fn evaluate(&self, f: &[f64]) -> Rho {
        self.evaluate_maybe_with(f, None)
            .expect("pure-Rust rho evaluation cannot fail")
    }

    /// [`LossFunction::evaluate`] with the `z ** -0.5` / `z ** -1.5` derivative
    /// powers dispatched through `host`'s [`HostNumerics::power`] hook, and the
    /// Cauchy/Arctan loss transcendental operations dispatched through
    /// [`HostNumerics::log1p`] / [`HostNumerics::atan`].
    ///
    /// # Errors
    ///
    /// Returns [`LossError::Backend`] for invalid inputs, non-finite results
    /// or backend errors, or
    /// [`LossError::HostPowerLength`] if it returns a vector whose length is
    /// not the length of the input it was handed.
    pub fn evaluate_with(&self, f: &[f64], host: &dyn HostNumerics) -> Result<Rho, LossError> {
        self.validate(f)?;
        let mut rho = self.ordinary_rho(f, host)?;
        for (i, &fi) in f.iter().enumerate() {
            if self.needs_range_safe_derivatives(fi)
                || ![rho.rho0[i], rho.rho1[i], rho.rho2[i]]
                    .iter()
                    .all(|v| v.is_finite())
            {
                let row = self.range_safe_row(fi);
                rho.rho0[i] = self.range_safe_cost(fi, Some(host), 2.0)?;
                rho.rho1[i] = row.first_derivative();
                rho.rho2[i] = row.second_derivative(fi, self.f_scale);
            }
        }
        if rho
            .rho0
            .iter()
            .chain(&rho.rho1)
            .chain(&rho.rho2)
            .any(|v| !v.is_finite())
        {
            return Err(loss_failure("non-finite loss derivatives or value"));
        }
        Ok(rho)
    }

    fn evaluate_maybe_with(
        &self,
        f: &[f64],
        host: Option<&dyn HostNumerics>,
    ) -> Result<Rho, LossError> {
        let mut rho = self.eval_z_rho(f, false, host)?;
        let fs2 = self.f_scale * self.f_scale;
        for value in &mut rho.rho0 {
            *value *= fs2;
        }
        for value in &mut rho.rho2 {
            *value /= fs2;
        }
        Ok(rho)
    }

    /// SciPy's rho for every row whose squared ratio and scale stay within
    /// range. Rows outside that range enter as zero residuals so the backend
    /// sees only finite operands; callers replace them with the range-safe
    /// evaluation.
    fn ordinary_rho(&self, f: &[f64], host: &dyn HostNumerics) -> Result<Rho, LossError> {
        if !f.iter().any(|&fi| self.needs_range_safe_cost(fi)) {
            return self.evaluate_maybe_with(f, Some(host));
        }
        let within_range: Vec<f64> = f
            .iter()
            .map(|&fi| {
                if self.needs_range_safe_cost(fi) {
                    0.0
                } else {
                    fi
                }
            })
            .collect();
        self.evaluate_maybe_with(&within_range, Some(host))
    }

    /// Mirrors `construct_loss_function`'s `cost_only=True` path:
    /// `0.5 * f_scale**2 * sum(rho[0])` over the unscaled `rho[0]`.
    ///
    /// A cost above the binary64 range is infinity. An invalid scale or a
    /// non-finite residual gives NaN.
    pub fn cost_only(&self, f: &[f64]) -> f64 {
        self.cost_only_maybe_with(f, None).unwrap_or(f64::NAN)
    }

    /// Evaluate the cost with the supplied backend's Cauchy and arctangent
    /// loss operations.
    ///
    /// # Errors
    ///
    /// A non-positive or non-finite scale, non-finite residuals, a cost above
    /// the binary64 range, or a backend failure returns [`LossError::Backend`].
    pub fn cost_only_with(&self, f: &[f64], host: &dyn HostNumerics) -> Result<f64, LossError> {
        let cost = self.cost_only_maybe_with(f, Some(host))?;
        if cost.is_finite() {
            Ok(cost)
        } else {
            Err(loss_failure("non-finite loss cost"))
        }
    }

    /// The solver's trial cost: as [`LossFunction::cost_only_with`], except
    /// that a cost above the binary64 range is infinity, so that the trial is
    /// rejected as SciPy rejects it.
    pub(crate) fn trial_cost_with(
        &self,
        f: &[f64],
        host: &dyn HostNumerics,
    ) -> Result<f64, LossError> {
        self.cost_only_maybe_with(f, Some(host))
    }

    /// The cost, which is infinity when it exceeds the binary64 range.
    fn cost_only_maybe_with(
        &self,
        f: &[f64],
        host: Option<&dyn HostNumerics>,
    ) -> Result<f64, LossError> {
        self.validate(f)?;
        if f.iter().any(|&v| self.needs_range_safe_cost(v)) {
            return self.range_safe_total(f, host);
        }
        let rho = self.eval_z_rho(f, true, host)?;
        let fs2 = self.f_scale * self.f_scale;
        let cost = 0.5 * fs2 * pairwise_sum(&rho.rho0);
        if cost.is_finite() {
            return Ok(cost);
        }
        self.range_safe_total(f, host)
    }

    /// Reweight `jac` and `f` as SciPy's `scale_for_robust_loss_function`
    /// does and return the cost, which is infinity when it exceeds the
    /// binary64 range.
    pub(crate) fn linearize_with(
        &self,
        jac: &mut [f64],
        f: &mut [f64],
        n: usize,
        host: &dyn HostNumerics,
    ) -> Result<f64, LossError> {
        self.validate(f)?;
        let rho = self.ordinary_rho(f, host)?;
        let cost = 0.5 * pairwise_sum(&rho.rho0);
        let ordinary = |i: usize, fi: f64| {
            let square = fi * fi;
            !self.needs_range_safe_derivatives(fi)
                && square.is_finite()
                && (rho.rho1[i] + 2.0 * rho.rho2[i] * square).is_finite()
        };
        if cost.is_finite() && f.iter().enumerate().all(|(i, &fi)| ordinary(i, fi)) {
            scale_for_robust_loss(jac, f, &rho, n)?;
            return Ok(cost);
        }
        let cost = if cost.is_finite() && !f.iter().any(|&fi| self.needs_range_safe_cost(fi)) {
            cost
        } else {
            self.range_safe_total(f, Some(host))?
        };
        for (i, (fi, jac_row)) in f.iter_mut().zip(jac.chunks_exact_mut(n)).enumerate() {
            let scale = if ordinary(i, *fi) {
                let scale = (rho.rho1[i] + 2.0 * rho.rho2[i] * (*fi * *fi))
                    .max(EPS)
                    .sqrt();
                *fi *= rho.rho1[i] / scale;
                scale
            } else {
                let row = self.range_safe_row(*fi);
                let scale = row.curvature().max(EPS).sqrt();
                *fi = row.residual(*fi, self.f_scale, scale);
                scale
            };
            for value in jac_row {
                *value *= scale;
            }
        }
        Ok(cost)
    }

    fn validate(&self, f: &[f64]) -> Result<(), LossError> {
        if !self.f_scale.is_finite() || self.f_scale <= 0.0 {
            return Err(loss_failure("loss scale must be positive and finite"));
        }
        if f.iter().any(|v| !v.is_finite()) {
            return Err(loss_failure("loss residuals must be finite"));
        }
        Ok(())
    }

    /// SciPy's squared ratio or squared scale overflows. Underflow is finite
    /// rounding and keeps SciPy's arithmetic.
    fn needs_range_safe_cost(&self, fi: f64) -> bool {
        let d = fi / self.f_scale;
        let z = d * d;
        let fs2 = self.f_scale * self.f_scale;
        !fs2.is_finite() || !z.is_finite()
    }

    fn needs_range_safe_derivatives(&self, fi: f64) -> bool {
        let ratio = fi / self.f_scale;
        let z = ratio * ratio;
        let t = match self.loss {
            Loss::Cauchy => 1.0 + z,
            Loss::Arctan => 1.0 + z * z,
            _ => 1.0,
        };
        self.needs_range_safe_cost(fi) || !(t * t).is_finite()
    }

    /// The cost from the range-safe row formulas, which is infinity when it
    /// exceeds the binary64 range.
    fn range_safe_total(
        &self,
        f: &[f64],
        host: Option<&dyn HostNumerics>,
    ) -> Result<f64, LossError> {
        let costs = f
            .iter()
            .map(|&fi| self.range_safe_cost(fi, host, 1.0))
            .collect::<Result<Vec<_>, _>>()?;
        let cost = pairwise_sum(&costs);
        if cost.is_nan() {
            Err(loss_failure("undefined loss cost"))
        } else {
            Ok(cost)
        }
    }

    fn range_safe_cost(
        &self,
        fi: f64,
        host: Option<&dyn HostNumerics>,
        multiplier: f64,
    ) -> Result<f64, LossError> {
        let a = fi.abs();
        let s = self.f_scale;
        let (small, large) = (a.min(s), a.max(s));
        let q = small / large;
        let q2 = q * q;
        let inside = a <= s;
        let cost = match self.loss {
            Loss::Linear => scaled_product(a, a, 0.5 * multiplier),
            Loss::Huber if inside => scaled_product(a, a, 0.5 * multiplier),
            Loss::Huber => scaled_product(a, s, multiplier * (1.0 - 0.5 * q)),
            Loss::SoftL1 => {
                let offset = if inside { 1.0 } else { q };
                scaled_product(a, small, multiplier / ((1.0 + q2).sqrt() + offset))
            }
            Loss::Cauchy if !inside => {
                let (am, ae) = libm::frexp(a);
                let (sm, se) = libm::frexp(s);
                let log_ratio = libm::log(am / sm) + f64::from(ae - se) * std::f64::consts::LN_2;
                scaled_product(
                    s,
                    s,
                    multiplier * (log_ratio + 0.5 * log1p_maybe(host, q2)?),
                )
            }
            Loss::Arctan if !inside => {
                let angle = std::f64::consts::FRAC_PI_2 - atan_maybe(host, q2)?;
                scaled_product(s, s, 0.5 * multiplier * angle)
            }
            Loss::Cauchy | Loss::Arctan => {
                let ratio = if q2 == 0.0 {
                    1.0
                } else if self.loss == Loss::Cauchy {
                    log1p_maybe(host, q2)? / q2
                } else {
                    atan_maybe(host, q2)? / q2
                };
                scaled_product(a, a, 0.5 * multiplier * ratio)
            }
        };
        Ok(cost)
    }

    fn range_safe_row(&self, fi: f64) -> LossRow {
        let a = fi.abs();
        let s = self.f_scale;
        LossRow {
            loss: self.loss,
            inside: a <= s,
            q: a.min(s) / a.max(s),
        }
    }

    /// Computes `z = (f / f_scale)**2` then dispatches to the rho function. With
    /// `cost_only`, only `rho0` is meaningful (matching SciPy's early return);
    /// `rho1`/`rho2` are left zero-filled.
    fn eval_z_rho(
        &self,
        f: &[f64],
        cost_only: bool,
        host: Option<&dyn HostNumerics>,
    ) -> Result<Rho, LossError> {
        let fs = self.f_scale;
        let z: Vec<f64> = f
            .iter()
            .map(|&fi| {
                let d = fi / fs;
                d * d
            })
            .collect();
        rho_maybe_with(self.loss, &z, cost_only, host)
    }
}

fn loss_failure(message: &str) -> LossError {
    LossError::Backend(BackendError::Failed(message.to_string()))
}

fn scaled_product(a: f64, b: f64, factor: f64) -> f64 {
    scaled_product_pow2(a, b, factor, 0)
}

fn scaled_product_pow2(a: f64, b: f64, factor: f64, power: i32) -> f64 {
    let (a, ae) = libm::frexp(a);
    let (b, be) = libm::frexp(b);
    let (factor, fe) = libm::frexp(factor);
    libm::scalbn(a * b * factor, ae + be + fe + power)
}

struct LossRow {
    loss: Loss,
    inside: bool,
    q: f64,
}

impl LossRow {
    fn first_derivative(&self) -> f64 {
        let q = self.q;
        let z = q * q;
        match (self.loss, self.inside) {
            (Loss::Linear, _) | (Loss::Huber, true) => 1.0,
            (Loss::Huber, false) => q,
            (Loss::SoftL1, true) => 1.0 / (1.0 + z).sqrt(),
            (Loss::SoftL1, false) => q / (1.0 + z).sqrt(),
            (Loss::Cauchy, true) => 1.0 / (1.0 + z),
            (Loss::Cauchy, false) => z / (1.0 + z),
            (Loss::Arctan, true) => 1.0 / (1.0 + z * z),
            (Loss::Arctan, false) => z * z / (1.0 + z * z),
        }
    }

    fn second_derivative(&self, f: f64, scale: f64) -> f64 {
        let distance = if self.inside { scale } else { f.abs() };
        let q = self.q;
        let z = q * q;
        let (factor, power): (f64, i32) = match (self.loss, self.inside) {
            (Loss::Linear, _) | (Loss::Huber, true) => return 0.0,
            (Loss::Huber, false) => (-0.5, 1),
            (Loss::SoftL1, true) => (-0.5 / ((1.0 + z) * (1.0 + z).sqrt()), 0),
            (Loss::SoftL1, false) => (-0.5 / ((1.0 + z) * (1.0 + z).sqrt()), 1),
            (Loss::Cauchy, true) => (-1.0 / crate::powi(1.0 + z, 2), 0),
            (Loss::Cauchy, false) => (-1.0 / crate::powi(1.0 + z, 2), 2),
            (Loss::Arctan, true) => (-2.0 / crate::powi(1.0 + z * z, 2), 2),
            (Loss::Arctan, false) => (-2.0 / crate::powi(1.0 + z * z, 2), 4),
        };
        let (d, de) = libm::frexp(distance);
        let (q, qe) = libm::frexp(q);
        libm::scalbn(
            factor * crate::powi(q, power) / (d * d),
            qe * power - 2 * de,
        )
    }

    fn curvature(&self) -> f64 {
        let q = self.q;
        let z = q * q;
        match (self.loss, self.inside) {
            (Loss::Linear, _) | (Loss::Huber, true) => 1.0,
            (Loss::Huber | Loss::Cauchy | Loss::Arctan, false) => 0.0,
            (Loss::SoftL1, true) => 1.0 / ((1.0 + z) * (1.0 + z).sqrt()),
            (Loss::SoftL1, false) => q * z / ((1.0 + z) * (1.0 + z).sqrt()),
            (Loss::Cauchy, true) => (1.0 - z) / crate::powi(1.0 + z, 2),
            (Loss::Arctan, true) => (1.0 - 3.0 * z * z) / crate::powi(1.0 + z * z, 2),
        }
    }

    fn residual(&self, f: f64, s: f64, scale: f64) -> f64 {
        let q = self.q;
        let z = q * q;
        match (self.loss, self.inside) {
            (Loss::Linear, _) | (_, true) => f * (self.first_derivative() / scale),
            (Loss::Huber, false) => (s / scale).copysign(f),
            (Loss::SoftL1, false) => (s / (scale * (1.0 + z).sqrt())).copysign(f),
            (Loss::Cauchy, false) => scaled_product(s, q, 1.0 / (scale * (1.0 + z))).copysign(f),
            (Loss::Arctan, false) => {
                let (fraction, exponent) = libm::frexp(q);
                let (s, se) = libm::frexp(s);
                libm::scalbn(
                    s * crate::powi(fraction, 3) / (scale * (1.0 + z * z)),
                    se + 3 * exponent,
                )
                .copysign(f)
            }
        }
    }
}

/// Fills `(rho0, rho1, rho2)` for `loss` over `z`, mirroring the corresponding
/// `IMPLEMENTED_LOSSES` entry. `Linear` has no rho entry in SciPy; it is
/// included here as the identity (`rho0=z, rho1=1, rho2=0`) for completeness and
/// is never used by the robust path.
///
/// This is the pure-Rust path; [`rho_for_loss_with`] is the same computation
/// with the derivative powers routed through a host backend.
pub fn rho_for_loss(loss: Loss, z: &[f64], cost_only: bool) -> Rho {
    rho_maybe_with(loss, z, cost_only, None).expect("pure-Rust rho evaluation cannot fail")
}

/// [`rho_for_loss`] with the `z ** -0.5` / `z ** -1.5` derivative powers
/// dispatched through `host`'s [`HostNumerics::power`] hook, and the
/// Cauchy/Arctan loss transcendental operations dispatched through
/// [`HostNumerics::log1p`] / [`HostNumerics::atan`].
///
/// # Errors
///
/// Returns [`LossError::Backend`] if the backend fails, or
/// [`LossError::HostPowerLength`] if it returns a vector whose length is not the
/// length of the input it was handed.
pub fn rho_for_loss_with(
    loss: Loss,
    z: &[f64],
    cost_only: bool,
    host: &dyn HostNumerics,
) -> Result<Rho, LossError> {
    rho_maybe_with(loss, z, cost_only, Some(host))
}

/// Elementwise `values ** exponent` through the host-numerics seam.
///
/// Returns the backend's result when it supplies one, after checking that it
/// has exactly the length of `values`; otherwise the portable [`libm::pow`].
fn host_power(
    host: Option<&dyn HostNumerics>,
    values: &[f64],
    exponent: f64,
) -> Result<Vec<f64>, LossError> {
    // An empty input has no values to produce, so there is nothing for a
    // backend to disagree about. Skipping the dispatch spares the host a
    // round-trip (for the LAPACK backend, a whole library load) on the common
    // huber case where every residual sits inside the `z <= 1` mask.
    if values.is_empty() {
        return Ok(Vec::new());
    }
    if let Some(host) = host {
        if let Some(out) = host.power(values, exponent).map_err(LossError::Backend)? {
            if out.len() != values.len() {
                return Err(LossError::HostPowerLength {
                    expected: values.len(),
                    got: out.len(),
                });
            }
            return Ok(out);
        }
    }
    Ok(values
        .iter()
        .map(|&value| libm::pow(value, exponent))
        .collect())
}

fn log1p_maybe(host: Option<&dyn HostNumerics>, value: f64) -> Result<f64, LossError> {
    if let Some(host) = host {
        if let Some(result) = host.log1p(value).map_err(LossError::Backend)? {
            return Ok(result);
        }
    }
    Ok(libm::log1p(value))
}

fn atan_maybe(host: Option<&dyn HostNumerics>, value: f64) -> Result<f64, LossError> {
    if let Some(host) = host {
        if let Some(result) = host.atan(value).map_err(LossError::Backend)? {
            return Ok(result);
        }
    }
    Ok(libm::atan(value))
}

fn rho_maybe_with(
    loss: Loss,
    z: &[f64],
    cost_only: bool,
    host: Option<&dyn HostNumerics>,
) -> Result<Rho, LossError> {
    let m = z.len();
    let mut rho0 = vec![0.0; m];
    let mut rho1 = vec![0.0; m];
    let mut rho2 = vec![0.0; m];

    match loss {
        Loss::Linear => {
            for i in 0..m {
                rho0[i] = z[i];
                if cost_only {
                    continue;
                }
                rho1[i] = 1.0;
                rho2[i] = 0.0;
            }
        }
        // huber(z, rho, cost_only): mask = z <= 1.
        Loss::Huber => {
            for i in 0..m {
                let zi = z[i];
                if huber_inside_mask(zi) {
                    rho0[i] = zi;
                    if cost_only {
                        continue;
                    }
                    rho1[i] = 1.0;
                    rho2[i] = 0.0;
                } else {
                    // rho[0] = 2 * z**0.5 - 1
                    rho0[i] = 2.0 * zi.sqrt() - 1.0;
                }
            }
            if !cost_only {
                // SciPy indexes with the boolean mask, so `z[~mask]` reaches
                // numpy's `power` as a *compressed* contiguous array. Gather it
                // the same way, so the host backend sees exactly the values and
                // the length numpy's ufunc does, then scatter the results back.
                let outliers: Vec<f64> = z
                    .iter()
                    .copied()
                    .filter(|&zi| !huber_inside_mask(zi))
                    .collect();
                // rho[1][~mask] = z**-0.5 ; rho[2][~mask] = -0.5 * z**-1.5
                let inverse_root = host_power(host, &outliers, -0.5)?;
                let inverse_cube_root = host_power(host, &outliers, -1.5)?;
                let mut k = 0usize;
                for i in 0..m {
                    if huber_inside_mask(z[i]) {
                        continue;
                    }
                    rho1[i] = inverse_root[k];
                    rho2[i] = -0.5 * inverse_cube_root[k];
                    k += 1;
                }
            }
        }
        // soft_l1(z, rho, cost_only): t = 1 + z.
        Loss::SoftL1 => {
            let t: Vec<f64> = z.iter().map(|&zi| 1.0 + zi).collect();
            for i in 0..m {
                // rho[0] = 2 * (t**0.5 - 1)
                rho0[i] = 2.0 * (t[i].sqrt() - 1.0);
            }
            if !cost_only {
                // rho[1] = t**-0.5 ; rho[2] = -0.5 * t**-1.5
                let inverse_root = host_power(host, &t, -0.5)?;
                let inverse_cube_root = host_power(host, &t, -1.5)?;
                for i in 0..m {
                    rho1[i] = inverse_root[i];
                    rho2[i] = -0.5 * inverse_cube_root[i];
                }
            }
        }
        // cauchy(z, rho, cost_only): rho[0] = log1p(z).
        Loss::Cauchy => {
            for i in 0..m {
                rho0[i] = log1p_maybe(host, z[i])?;
                if cost_only {
                    continue;
                }
                let t = 1.0 + z[i];
                // rho[1] = 1 / t ; rho[2] = -1 / t**2
                rho1[i] = 1.0 / t;
                rho2[i] = -1.0 / (t * t);
            }
        }
        // arctan(z, rho, cost_only): rho[0] = arctan(z).
        Loss::Arctan => {
            for i in 0..m {
                let zi = z[i];
                rho0[i] = atan_maybe(host, zi)?;
                if cost_only {
                    continue;
                }
                // t = 1 + z**2 ; rho[1] = 1 / t ; rho[2] = -2 * z / t**2
                let t = 1.0 + zi * zi;
                rho1[i] = 1.0 / t;
                rho2[i] = -2.0 * zi / (t * t);
            }
        }
    }

    Ok(Rho { rho0, rho1, rho2 })
}

/// SciPy's `mask = z <= 1` for the huber loss. A NaN `z` compares false and so
/// lands on the outlier branch, exactly as numpy's boolean mask puts it there.
fn huber_inside_mask(z: f64) -> bool {
    z <= 1.0
}

/// Mirrors `common.scale_for_robust_loss_function`, modifying the residual `f`
/// and the row-major `m`-by-`n` Jacobian `jac` in place.
///
/// ```text
/// J_scale = rho[1] + 2 * rho[2] * f**2
/// J_scale[J_scale < EPS] = EPS
/// J_scale **= 0.5
/// f *= rho[1] / J_scale
/// J = left_multiply(J, J_scale)   # row i scaled by J_scale[i]
/// ```
///
/// # Errors
///
/// Returns [`LossError::LengthMismatch`] if `rho.rho1`/`rho.rho2` are not length
/// `f.len()`, or if `jac.len()` is not `f.len() * n` (`m * n` overflow included).
pub fn scale_for_robust_loss(
    jac: &mut [f64],
    f: &mut [f64],
    rho: &Rho,
    n: usize,
) -> Result<(), LossError> {
    let m = f.len();
    let check = |what: &'static str, got: usize, expected: usize| {
        if got == expected {
            Ok(())
        } else {
            Err(LossError::LengthMismatch {
                what,
                expected,
                got,
            })
        }
    };
    check("rho1", rho.rho1.len(), m)?;
    check("rho2", rho.rho2.len(), m)?;
    let mn = m.checked_mul(n).ok_or(LossError::LengthMismatch {
        what: "jac",
        expected: usize::MAX,
        got: jac.len(),
    })?;
    check("jac", jac.len(), mn)?;

    for (i, fi) in f.iter_mut().enumerate() {
        // J_scale = rho[1] + 2 * rho[2] * f**2, then floor at EPS, then sqrt.
        let mut j_scale = rho.rho1[i] + 2.0 * rho.rho2[i] * (*fi * *fi);
        if !j_scale.is_finite() && fi.is_finite() && rho.rho2[i].is_finite() {
            j_scale = rho.rho1[i] + scaled_product_pow2(*fi, *fi, rho.rho2[i], 1);
        }
        if j_scale < EPS {
            j_scale = EPS;
        }
        j_scale = j_scale.sqrt();

        // f *= rho[1] / J_scale (the residual update uses the pre-scaled f).
        *fi *= rho.rho1[i] / j_scale;

        // left_multiply: scale row i of J by J_scale[i].
        let row = i * n;
        for value in &mut jac[row..row + n] {
            *value *= j_scale;
        }
    }
    Ok(())
}

/// Reproduces `numpy.sum` over a contiguous f64 slice (C order, default
/// `PW_BLOCKSIZE = 128` pairwise summation) so reductions are bit-identical.
pub fn pairwise_sum(a: &[f64]) -> f64 {
    let n = a.len();
    if n == 0 {
        return 0.0;
    }
    if n < 8 {
        let mut res = 0.0;
        for &value in a {
            res += value;
        }
        return res;
    }
    if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        let limit = n - (n % 8);
        while i < limit {
            for k in 0..8 {
                r[k] += a[i + k];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        return res;
    }
    let mut n2 = n / 2;
    n2 -= n2 % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}
