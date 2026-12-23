//! Spherical-harmonic geopotential perturbation force.
//!
//! The model evaluates fully normalized real coefficients in a body-fixed
//! frame, beginning at degree 2 so the central two-body term remains separate.
//! If a propagation context supplies an Earth-orientation provider, the input
//! GCRF position is rotated into ITRF and the resulting acceleration is rotated
//! back to GCRF. Non-zonal terms require that provider; zonal-only models can
//! be evaluated directly in the input frame.
//!
//! # Evaluation algorithm
//!
//! Every model, whether built from the embedded EGM96 table, from caller
//! coefficients or from an ICGEM file
//! ([`crate::astro::forces::IcgemGravityField`]), is evaluated by the method
//! of Holmes and Featherstone (2002), "A unified approach to the Clenshaw
//! summation and the recursive computation of very high degree and order
//! normalised associated Legendre functions", *Journal of Geodesy*
//! 76:279-299. For each order `m`, the functions `Pnm(t) / u^m` (with
//! `t = sin(latitude)` and `u = cos(latitude)`) are built by the forward
//! column recursion over degree from sectoral seeds scaled by `2^-930`, and
//! the sum over order is a Horner scheme in `u`. No intermediate underflows
//! at high degree near the poles, where `u^m` would, and nothing overflows
//! through degree 2700 (Holmes and Featherstone, Section 3). The gradient is
//! evaluated in spherical coordinates and mapped to Cartesian coordinates
//! with the spherical Jacobian. A Cartesian polynomial expresses the
//! continuous limit on the polar axis and supports extended exponent ranges.
//!
//! A model holds its coefficient triangle and the position-independent
//! recursion factors of that one method through its maximum degree; clones
//! share the factors.

use super::r#trait::{position_difference_quotients, AccelerationPartials};
use super::scaled::{ForceScalar, Wide};
use crate::astro::constants::{MU_EARTH, RE_EARTH};
use crate::astro::error::PropagationError;
use crate::astro::forces::icgem::TimeVariableCoefficients;
use crate::astro::forces::r#trait::ForceModel;
use crate::astro::forces::r#trait::{
    finite_acceleration, non_finite, validate_epoch, validate_position,
};
use crate::astro::frames::orientation::EarthOrientation;
use crate::astro::frames::transforms::mat3_vec3_mul_unchecked;
use crate::astro::math::fast_math::scalb;
use crate::astro::propagator::api::PropagationContext;
use crate::astro::state::CartesianState;
use crate::astro::time::scales::tt_from_tdb_j2000_seconds;
use crate::sample_grid::{check_stated_size, reserved, GridError};
use crate::validate;
use nalgebra::Vector3;
use std::sync::Arc;

/// EGM96 gravitational parameter used with the embedded coefficient table.
pub const EGM96_MU_KM3_S2: f64 = 398_600.441_5;
/// EGM96 reference equatorial radius used with the embedded coefficient table.
pub const EGM96_REFERENCE_RADIUS_KM: f64 = 6_378.136_3;
/// Maximum embedded EGM96 degree.
pub const EGM96_EMBEDDED_MAX_DEGREE: u16 = 36;
/// Maximum embedded EGM96 order.
pub const EGM96_EMBEDDED_MAX_ORDER: u16 = 36;
/// Embedded EGM96 fully normalized coefficient table through degree and order 36.
///
/// Each non-comment row contains `degree order Cnm Snm sigmaC sigmaS`. The
/// parser ignores the sigma columns. Coefficients are dimensionless and use the
/// fully normalized real convention for `Pnm(sin latitude)`. The values are
/// those of EGM96 (Lemoine et al., 1998, NASA/TP-1998-206861), a tide-free
/// model: the ICGEM distribution of EGM96 states `tide_system tide_free`.
pub const EGM96_DEGREE_ORDER_36: &str = include_str!("egm96_to_36.txt");

/// How a geopotential's `C20` treats the permanent tide, IERS Conventions
/// (2010) Section 1.1 and Section 6.2.2.
///
/// The degree-2 zonal tide-generating potential has a nonzero mean, the
/// permanent tide, of amplitude `H0 = -0.31460 m`. It deforms the Earth, and
/// the deformation changes `C20` by `A0 H0 k20` (Equation 6.14). A field's
/// tide system says which of these two parts its `C20` holds, which decides
/// what [`crate::astro::forces::SolidEarthTideGravity`] must remove from its
/// corrections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TideSystem {
    /// "Conventional tide free": `C20` holds neither the permanent
    /// deformation nor the permanent tide-generating potential. EGM96 and the
    /// NGA release of EGM2008 are tide-free.
    TideFree,
    /// "Zero tide": `C20` holds the permanent deformation `A0 H0 k20` but not
    /// the permanent tide-generating potential. The IERS Conventions (2010)
    /// Table 6.2 values are zero-tide.
    ZeroTide,
    /// "Mean tide": `C20` holds the permanent deformation and the permanent
    /// tide-generating potential `A0 H0` as well. That second part varies as
    /// `r^2` about the geocentre, not as the `r^-3` of a `C20` term, so it is
    /// right in `C20` only at the reference radius.
    MeanTide,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CoefficientPair {
    pub(crate) c: f64,
    pub(crate) s: f64,
}

impl CoefficientPair {
    pub(crate) const ZERO: Self = Self { c: 0.0, s: 0.0 };
}

/// Fully normalized real spherical-harmonic coefficient.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SphericalHarmonicCoefficient {
    /// Harmonic degree `n`.
    pub degree: u16,
    /// Harmonic order `m`.
    pub order: u16,
    /// Fully normalized cosine coefficient `Cnm`.
    pub c: f64,
    /// Fully normalized sine coefficient `Snm`.
    pub s: f64,
}

/// Copyable embedded-table selector for propagation force composition.
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SphericalHarmonicGravityConfig {
    /// Gravitational parameter, km^3/s^2.
    pub mu_km3_s2: f64,
    /// Reference equatorial radius, km.
    pub reference_radius_km: f64,
    /// Highest active degree.
    pub max_degree: u16,
    /// Highest active order.
    pub max_order: u16,
}

impl SphericalHarmonicGravityConfig {
    /// Tide system of the coefficients this selector builds: every selector
    /// reads the embedded EGM96 table, which is tide-free.
    pub fn tide_system(&self) -> TideSystem {
        TideSystem::TideFree
    }

    /// Build a selector from explicit gravity constants and degree/order limits.
    ///
    /// All four fields are required because the constants and active harmonic
    /// limits directly determine the resulting perturbation.
    pub fn new(
        mu_km3_s2: f64,
        reference_radius_km: f64,
        max_degree: u16,
        max_order: u16,
    ) -> Result<Self, PropagationError> {
        validate_finite_positive(mu_km3_s2, "mu_km3_s2")?;
        validate_finite_positive(reference_radius_km, "reference_radius_km")?;
        validate_degree_order(max_degree, max_order)?;
        if max_degree > EGM96_EMBEDDED_MAX_DEGREE || max_order > EGM96_EMBEDDED_MAX_ORDER {
            return Err(PropagationError::InvalidInput(
                "EGM96 embedded degree/order must not exceed 36".to_string(),
            ));
        }
        Ok(Self {
            mu_km3_s2,
            reference_radius_km,
            max_degree,
            max_order,
        })
    }

    /// Build an EGM96 embedded-table selector.
    pub fn egm96(max_degree: u16, max_order: u16) -> Result<Self, PropagationError> {
        validate_degree_order(max_degree, max_order)?;
        if max_degree > EGM96_EMBEDDED_MAX_DEGREE || max_order > EGM96_EMBEDDED_MAX_ORDER {
            return Err(PropagationError::InvalidInput(
                "EGM96 embedded degree/order must not exceed 36".to_string(),
            ));
        }
        Ok(Self {
            mu_km3_s2: EGM96_MU_KM3_S2,
            reference_radius_km: EGM96_REFERENCE_RADIUS_KM,
            max_degree,
            max_order,
        })
    }

    /// Build a WGS84-constant selector over the embedded EGM96 table.
    pub fn earth(max_degree: u16, max_order: u16) -> Result<Self, PropagationError> {
        validate_degree_order(max_degree, max_order)?;
        if max_degree > EGM96_EMBEDDED_MAX_DEGREE || max_order > EGM96_EMBEDDED_MAX_ORDER {
            return Err(PropagationError::InvalidInput(
                "EGM96 embedded degree/order must not exceed 36".to_string(),
            ));
        }
        Ok(Self {
            mu_km3_s2: MU_EARTH,
            reference_radius_km: RE_EARTH,
            max_degree,
            max_order,
        })
    }

    /// Build the force model selected by this config.
    pub fn build(self) -> Result<SphericalHarmonicGravity, PropagationError> {
        SphericalHarmonicGravity::from_normalized_ascii_table(
            self.mu_km3_s2,
            self.reference_radius_km,
            self.max_degree,
            self.max_order,
            EGM96_DEGREE_ORDER_36,
            self.tide_system(),
        )
    }
}

/// Fully normalized spherical-harmonic gravity perturbation.
///
/// The force is perturbation-only: degree 0 and degree 1 rows are ignored, and
/// acceleration sums begin at degree 2.
///
/// A model read from an ICGEM file with time-variable coefficients evaluates
/// them at the epoch of each state it is given; see
/// [`SphericalHarmonicGravity::body_fixed_acceleration_at_km_s2`].
#[derive(Debug, Clone, PartialEq)]
pub struct SphericalHarmonicGravity {
    mu_km3_s2: f64,
    reference_radius_km: f64,
    max_degree: u16,
    max_order: u16,
    coefficients: Vec<CoefficientPair>,
    mu_m3_s2: f64,
    reference_radius_m: f64,
    has_non_zonal_terms: bool,
    tide_system: TideSystem,
    holmes_featherstone: Arc<HolmesFeatherstoneTables>,
    time_variable: Option<Arc<TimeVariableCoefficients>>,
}

/// Position-independent factors of the Holmes and Featherstone (2002)
/// recursion through one maximum degree.
#[derive(Debug, PartialEq)]
struct HolmesFeatherstoneTables {
    /// `[a_nm, b_nm, k_nm]` at [`coefficient_index`]`(n, m)`: the column
    /// recursion `Q_nm = a_nm t Q_n-1,m - b_nm Q_n-2,m` (Holmes and
    /// Featherstone 2002, Equations 11 and 12) and the derivative factor
    /// `dQ_nm/dt = k_nm Q_n,m+1`.
    recursion: Vec<[f64; 3]>,
    /// Sectoral seeds `Q_mm = Pmm / u^m`, scaled by `2^-930`, for
    /// `m = 0..=max_degree` (Equation 13).
    sectoral: Vec<f64>,
    tesseral: Vec<[f64; 3]>,
}

/// Binary exponent of the Holmes and Featherstone sectoral scaling. Orekit
/// uses the same value; `2^-930` is about `1e-280`, the factor of Holmes and
/// Featherstone (2002), Section 3.
pub(super) const HOLMES_FEATHERSTONE_SCALING_EXPONENT: i32 = 930;

impl HolmesFeatherstoneTables {
    /// The tables, or [`GridError::OutOfMemory`] where they have no room.
    fn new(max_degree: u16) -> Result<Self, GridError> {
        let n_max = usize::from(max_degree);
        let mut recursion = reserved(triangular_len(max_degree))?;
        recursion.resize(triangular_len(max_degree), [0.0; 3]);
        for n in 0..=n_max {
            for m in 0..=n {
                let idx = n * (n + 1) / 2 + m;
                let mut entry = [0.0; 3];
                if n > m {
                    // Integer products stay below 2^53 through degree 65535,
                    // so each factor is one rounded quotient and one sqrt.
                    let nn = n as u64;
                    let mm = m as u64;
                    entry[0] = (((2 * nn - 1) * (2 * nn + 1)) as f64
                        / ((nn - mm) * (nn + mm)) as f64)
                        .sqrt();
                    if n > m + 1 {
                        entry[1] = (((2 * nn + 1) * (nn + mm - 1) * (nn - mm - 1)) as f64
                            / ((nn - mm) * (nn + mm) * (2 * nn - 3)) as f64)
                            .sqrt();
                    }
                    // Ratio of the normalization factors of orders m and
                    // m + 1; the order-zero factor carries no 2.
                    entry[2] = if m == 0 {
                        ((nn * (nn + 1)) as f64 / 2.0).sqrt()
                    } else {
                        (((nn - mm) * (nn + mm + 1)) as f64).sqrt()
                    };
                }
                recursion[idx] = entry;
            }
        }
        let mut sectoral = vec![0.0; n_max + 1];
        fill_sectoral(&mut sectoral);
        let mut tesseral = reserved(n_max * (n_max + 1) / 2 - 1)?;
        for m in (0..=n_max).rev() {
            let j = if m == 0 { 2.0 } else { 1.0 };
            for n in (m + 1).max(2)..=n_max {
                let f = (n - m) as f64 * (n + m + 1) as f64;
                let g = (2 * (m + 1)) as f64 / (j * f).sqrt();
                let h = (((n + m + 2) as f64 * (n - m - 1) as f64) / (j * f)).sqrt();
                let e = (f / j).sqrt();
                tesseral.push([g, h, e]);
            }
        }
        Ok(Self {
            recursion,
            sectoral,
            tesseral,
        })
    }

    /// Fill `column[n]` with the scaled `Q_nm` for `n = m..=n_max`.
    fn fill_column<T: ForceScalar>(&self, m: usize, n_max: usize, t: T, column: &mut [T]) {
        column[m] = T::from(self.sectoral[m]);
        if m < n_max {
            let idx = (m + 1) * (m + 2) / 2 + m;
            column[m + 1] = T::from(self.recursion[idx][0]) * t * column[m];
            for n in (m + 2)..=n_max {
                let [a, b, _] = self.recursion[n * (n + 1) / 2 + m];
                column[n] = T::from(a) * t * column[n - 1] - T::from(b) * column[n - 2];
            }
        }
    }
}

pub(super) fn fill_sectoral(sectoral: &mut [f64]) {
    sectoral[0] = libm::scalbn(1.0, -HOLMES_FEATHERSTONE_SCALING_EXPONENT);
    if sectoral.len() > 1 {
        sectoral[1] = 3.0_f64.sqrt() * sectoral[0];
    }
    for m in 2..sectoral.len() {
        sectoral[m] = ((2 * m + 1) as f64 / (2 * m) as f64).sqrt() * sectoral[m - 1];
    }
}

/// Potential and acceleration of the degree 2 and higher terms.
#[derive(Clone, Copy)]
struct HarmonicSum<T> {
    potential: T,
    acceleration: [T; 3],
}

impl HarmonicSum<f64> {
    fn is_finite(&self) -> bool {
        self.potential.is_finite() && self.acceleration.iter().all(|a| a.is_finite())
    }

    fn in_kilometers(self) -> Self {
        Self {
            potential: self.potential / 1.0e6,
            acceleration: self.acceleration.map(|a| a / 1000.0),
        }
    }

    fn with_fallback(self, fallback: Self) -> Self {
        let finite_or = |value: f64, fallback| if value.is_finite() { value } else { fallback };
        Self {
            potential: finite_or(self.potential, fallback.potential),
            acceleration: std::array::from_fn(|i| {
                finite_or(self.acceleration[i], fallback.acceleration[i])
            }),
        }
    }
}

impl HarmonicSum<Wide> {
    fn rounded(self) -> HarmonicSum<f64> {
        HarmonicSum {
            potential: self.potential.value(),
            acceleration: self.acceleration.map(Wide::value),
        }
    }
}

impl Default for SphericalHarmonicGravity {
    fn default() -> Self {
        Self::egm96_degree_order_36().expect("embedded EGM96 degree/order 36 is valid")
    }
}

impl SphericalHarmonicGravity {
    /// Build the embedded EGM96 degree and order 36 model.
    pub fn egm96_degree_order_36() -> Result<Self, PropagationError> {
        SphericalHarmonicGravityConfig::egm96(EGM96_EMBEDDED_MAX_DEGREE, EGM96_EMBEDDED_MAX_ORDER)?
            .build()
    }

    /// Build the embedded EGM96 model truncated to `max_degree` and `max_order`.
    pub fn egm96_truncated(max_degree: u16, max_order: u16) -> Result<Self, PropagationError> {
        SphericalHarmonicGravityConfig::egm96(max_degree, max_order)?.build()
    }

    /// Build an Earth-constant model over the embedded EGM96 coefficient table.
    pub fn earth_egm96_truncated(
        max_degree: u16,
        max_order: u16,
    ) -> Result<Self, PropagationError> {
        SphericalHarmonicGravityConfig::earth(max_degree, max_order)?.build()
    }

    /// Build from caller-supplied fully normalized coefficients in the tide
    /// system `tide_system`.
    ///
    /// Coefficients above the requested degree or order are ignored. Degree 0
    /// and 1 coefficients are ignored because this force contains only the
    /// perturbation sum from degree 2 upward.
    pub fn from_normalized_coefficients(
        mu_km3_s2: f64,
        reference_radius_km: f64,
        max_degree: u16,
        max_order: u16,
        coefficients: &[SphericalHarmonicCoefficient],
        tide_system: TideSystem,
    ) -> Result<Self, PropagationError> {
        validate_finite_positive(mu_km3_s2, "mu_km3_s2")?;
        validate_finite_positive(reference_radius_km, "reference_radius_km")?;
        validate_degree_order(max_degree, max_order)?;

        let len = triangular_len(max_degree);
        let refused = |error: GridError| {
            PropagationError::InvalidInput(format!("max_degree {max_degree}: {}", error.reason()))
        };
        let mut dense = reserved(len).map_err(refused)?;
        dense.resize(len, CoefficientPair::ZERO);
        let mut seen = reserved(len).map_err(refused)?;
        seen.resize(len, false);

        for coefficient in coefficients {
            validate_coefficient(*coefficient)?;
            if coefficient.degree < 2
                || coefficient.degree > max_degree
                || coefficient.order > max_order
            {
                continue;
            }
            let idx = coefficient_index(coefficient.degree, coefficient.order);
            if seen[idx] {
                return Err(PropagationError::InvalidInput(format!(
                    "duplicate spherical harmonic coefficient {},{}",
                    coefficient.degree, coefficient.order
                )));
            }
            seen[idx] = true;
            dense[idx] = CoefficientPair {
                c: coefficient.c,
                s: coefficient.s,
            };
        }

        Self::from_dense(
            mu_km3_s2,
            reference_radius_km,
            max_degree,
            max_order,
            dense,
            tide_system,
            None,
        )
        .map_err(refused)
    }

    /// Build a model from a dense coefficient triangle through `max_degree`,
    /// with entries above `max_order` zero. The caller has validated every
    /// argument. The error is that the recursion tables have no room.
    pub(crate) fn from_dense(
        mu_km3_s2: f64,
        reference_radius_km: f64,
        max_degree: u16,
        max_order: u16,
        coefficients: Vec<CoefficientPair>,
        tide_system: TideSystem,
        time_variable: Option<TimeVariableCoefficients>,
    ) -> Result<Self, GridError> {
        debug_assert_eq!(coefficients.len(), triangular_len(max_degree));
        let static_non_zonal = (2..=max_degree).any(|degree| {
            (1..=degree.min(max_order)).any(|order| {
                let pair = coefficients[coefficient_index(degree, order)];
                pair.c != 0.0 || pair.s != 0.0
            })
        });
        let has_non_zonal_terms = static_non_zonal
            || time_variable
                .as_ref()
                .is_some_and(TimeVariableCoefficients::has_non_zonal_terms);
        Ok(Self {
            mu_km3_s2,
            reference_radius_km,
            max_degree,
            max_order,
            coefficients,
            mu_m3_s2: mu_km3_s2 * 1.0e9,
            reference_radius_m: reference_radius_km * 1000.0,
            has_non_zonal_terms,
            tide_system,
            holmes_featherstone: Arc::new(HolmesFeatherstoneTables::new(max_degree)?),
            time_variable: time_variable.map(Arc::new),
        })
    }

    pub(crate) fn with_si_constants(mut self, mu_m3_s2: f64, reference_radius_m: f64) -> Self {
        self.mu_m3_s2 = mu_m3_s2;
        self.reference_radius_m = reference_radius_m;
        self
    }

    /// Build from an ASCII coefficient table in the tide system
    /// `tide_system`.
    ///
    /// Accepted data rows are either `n m Cnm Snm ...` or `gfc n m Cnm Snm ...`.
    /// Blank lines and lines beginning with `#` are ignored.
    pub fn from_normalized_ascii_table(
        mu_km3_s2: f64,
        reference_radius_km: f64,
        max_degree: u16,
        max_order: u16,
        table: &str,
        tide_system: TideSystem,
    ) -> Result<Self, PropagationError> {
        let coefficients = parse_ascii_coefficients(table)?;
        Self::from_normalized_coefficients(
            mu_km3_s2,
            reference_radius_km,
            max_degree,
            max_order,
            &coefficients,
            tide_system,
        )
    }

    /// Gravitational parameter, km^3/s^2.
    pub fn mu_km3_s2(&self) -> f64 {
        self.mu_km3_s2
    }

    /// Reference equatorial radius, km.
    pub fn reference_radius_km(&self) -> f64 {
        self.reference_radius_km
    }

    /// Highest active degree.
    pub fn max_degree(&self) -> u16 {
        self.max_degree
    }

    /// Highest active order.
    pub fn max_order(&self) -> u16 {
        self.max_order
    }

    /// Tide system of the coefficients, as the constructor was told.
    pub fn tide_system(&self) -> TideSystem {
        self.tide_system
    }

    /// Return the coefficient at `degree, order`, if it lies inside the model.
    ///
    /// For a time-variable model this is the static part only: zero for a
    /// coefficient the file gives by `gfct` records. Use
    /// [`Self::coefficient_at`] for its value at an epoch.
    pub fn coefficient(&self, degree: u16, order: u16) -> Option<SphericalHarmonicCoefficient> {
        if degree > self.max_degree || order > degree || order > self.max_order {
            return None;
        }
        let pair = self.coefficients[coefficient_index(degree, order)];
        Some(SphericalHarmonicCoefficient {
            degree,
            order,
            c: pair.c,
            s: pair.s,
        })
    }

    /// Whether any coefficient varies with time.
    pub fn is_time_variable(&self) -> bool {
        self.time_variable.is_some()
    }

    /// Return the coefficient at `degree, order` at `epoch_tt_seconds` (TT
    /// seconds since J2000), or `None` if it lies outside the model.
    ///
    /// For a static model the epoch is validated and otherwise ignored.
    pub fn coefficient_at(
        &self,
        degree: u16,
        order: u16,
        epoch_tt_seconds: f64,
    ) -> Result<Option<SphericalHarmonicCoefficient>, PropagationError> {
        let low = self.time_variable_coefficients(epoch_tt_seconds)?;
        if degree > self.max_degree || order > degree || order > self.max_order {
            return Ok(None);
        }
        let idx = coefficient_index(degree, order);
        let pair = low.get(idx).copied().unwrap_or(self.coefficients[idx]);
        Ok(Some(SphericalHarmonicCoefficient {
            degree,
            order,
            c: pair.c,
            s: pair.s,
        }))
    }

    /// Coefficients through the highest time-variable degree evaluated at
    /// `epoch_tt_seconds`, empty for a static model.
    fn time_variable_coefficients(
        &self,
        epoch_tt_seconds: f64,
    ) -> Result<Vec<CoefficientPair>, PropagationError> {
        validate::finite(epoch_tt_seconds, "epoch_tt_seconds").map_err(non_finite)?;
        match &self.time_variable {
            Some(time_variable) => time_variable
                .coefficients_at(&self.coefficients, epoch_tt_seconds)
                .map_err(|error| PropagationError::InvalidInput(error.to_string())),
            None => Ok(Vec::new()),
        }
    }

    /// Evaluate the perturbation acceleration in the body-fixed frame at
    /// `epoch_tt_seconds` (TT seconds since J2000), the epoch at which
    /// time-variable coefficients are evaluated.
    ///
    /// For a static model this equals
    /// [`Self::body_fixed_acceleration_km_s2`]. For a time-variable model an
    /// epoch outside the validity of a coefficient's `gfct` records is an
    /// [`PropagationError::InvalidInput`].
    pub fn body_fixed_acceleration_at_km_s2(
        &self,
        position_body_fixed_km: [f64; 3],
        epoch_tt_seconds: f64,
    ) -> Result<[f64; 3], PropagationError> {
        if self.time_variable.is_none() {
            validate::finite(epoch_tt_seconds, "epoch_tt_seconds").map_err(non_finite)?;
            return self.body_fixed_acceleration_km_s2(position_body_fixed_km);
        }
        let low = self.time_variable_coefficients(epoch_tt_seconds)?;
        checked_acceleration(self.holmes_featherstone_sum(position_body_fixed_km, &low)?)
    }

    /// Perturbing potential of the degree 2 and higher terms in the
    /// body-fixed frame, km^2/s^2, positive with the convention
    /// `V = mu / r (1 + sum ...)` whose gradient is the acceleration.
    ///
    /// Evaluated by the Holmes and Featherstone (2002) method for every model.
    /// A time-variable model needs an epoch: use
    /// [`Self::body_fixed_potential_at_km2_s2`].
    pub fn body_fixed_potential_km2_s2(
        &self,
        position_body_fixed_km: [f64; 3],
    ) -> Result<f64, PropagationError> {
        self.require_static()?;
        let potential = self
            .holmes_featherstone_sum(position_body_fixed_km, &[])?
            .potential;
        checked_potential(potential)
    }

    /// Perturbing potential at `epoch_tt_seconds` (TT seconds since J2000);
    /// see [`Self::body_fixed_potential_km2_s2`].
    pub fn body_fixed_potential_at_km2_s2(
        &self,
        position_body_fixed_km: [f64; 3],
        epoch_tt_seconds: f64,
    ) -> Result<f64, PropagationError> {
        let low = self.time_variable_coefficients(epoch_tt_seconds)?;
        let potential = self
            .holmes_featherstone_sum(position_body_fixed_km, &low)?
            .potential;
        checked_potential(potential)
    }

    /// Evaluate the degree 2 and higher perturbation in the body-fixed frame.
    ///
    /// Position is in meters and the epoch is in TT seconds since J2000.
    /// Returns the potential in m²/s² and its Cartesian gradient in m/s².
    /// Returns a [`PropagationError`] for non-finite inputs, an epoch outside
    /// the time-variable coefficients' coverage, zero radius, or a non-finite
    /// potential or gradient.
    pub fn body_fixed_perturbation_at_si(
        &self,
        position_body_fixed_m: [f64; 3],
        epoch_tt_seconds: f64,
    ) -> Result<(f64, [f64; 3]), PropagationError> {
        let low = self.time_variable_coefficients(epoch_tt_seconds)?;
        let sum = self.harmonic_sum_at(
            position_body_fixed_m,
            "position_body_fixed_m",
            true,
            || self.binary64_harmonic_sum(position_body_fixed_m, &low),
            &low,
        )?;
        Ok((
            checked_potential(sum.potential)?,
            checked_acceleration(sum)?,
        ))
    }

    fn require_static(&self) -> Result<(), PropagationError> {
        if self.time_variable.is_some() {
            return Err(PropagationError::InvalidInput(
                "a time-variable spherical-harmonic model is evaluated at an epoch; \
                 use the _at form"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Evaluate the perturbation acceleration in the body-fixed frame.
    ///
    /// A time-variable model needs an epoch: use
    /// [`Self::body_fixed_acceleration_at_km_s2`].
    pub fn body_fixed_acceleration_km_s2(
        &self,
        position_body_fixed_km: [f64; 3],
    ) -> Result<[f64; 3], PropagationError> {
        self.require_static()?;
        checked_acceleration(self.holmes_featherstone_sum(position_body_fixed_km, &[])?)
    }

    fn holmes_featherstone_sum(
        &self,
        position: [f64; 3],
        low: &[CoefficientPair],
    ) -> Result<HarmonicSum<f64>, PropagationError> {
        self.harmonic_sum_at(
            position,
            "position_body_fixed_km",
            false,
            || {
                self.binary64_harmonic_sum(position.map(|x| x * 1000.0), low)
                    .map(HarmonicSum::in_kilometers)
            },
            low,
        )
    }

    fn harmonic_sum_at(
        &self,
        position: [f64; 3],
        field: &'static str,
        si: bool,
        ordinary: impl FnOnce() -> Option<HarmonicSum<f64>>,
        low: &[CoefficientPair],
    ) -> Result<HarmonicSum<f64>, PropagationError> {
        validate_vec3(position, field)?;
        if position.iter().all(|&value| value == 0.0) {
            return Err(PropagationError::NumericalFailure(
                "zero position magnitude".to_string(),
            ));
        }
        let ordinary = ordinary();
        if let Some(sum) = ordinary.filter(HarmonicSum::is_finite) {
            return Ok(sum);
        }

        // The Cartesian form is regular on the polar axis. Extended exponent
        // arithmetic also keeps radius squares and powers that exceed binary64.
        let [x, y, z] = position;
        let r2 = x * x + y * y + z * z;
        let constants = if si {
            (self.mu_m3_s2, self.reference_radius_m)
        } else {
            (self.mu_km3_s2, self.reference_radius_km)
        };
        let (mu, radius) = constants;
        let fallback = (ordinary.is_none()
            && r2.is_finite()
            && r2 > 0.0
            && mu.is_finite()
            && radius.is_finite())
        .then(|| self.harmonic_sum(position, constants, self.coefficient_lookup(low)))
        .filter(HarmonicSum::is_finite)
        .unwrap_or_else(|| {
            self.harmonic_sum(
                position.map(Wide::from),
                if si {
                    (
                        if mu.is_finite() {
                            Wide::from(mu)
                        } else {
                            Wide::from(self.mu_km3_s2) * Wide::from(1.0e9)
                        },
                        if radius.is_finite() {
                            Wide::from(radius)
                        } else {
                            Wide::from(self.reference_radius_km) * Wide::from(1000.0)
                        },
                    )
                } else {
                    (Wide::from(mu), Wide::from(radius))
                },
                self.coefficient_lookup(low),
            )
            .rounded()
        });
        Ok(ordinary.map_or(fallback, |sum| sum.with_fallback(fallback)))
    }

    fn binary64_harmonic_sum(
        &self,
        [x, y, z]: [f64; 3],
        low: &[CoefficientPair],
    ) -> Option<HarmonicSum<f64>> {
        let rho2 = x * x + y * y;
        let r2 = rho2 + z * z;
        if r2 == 0.0
            || !r2.is_finite()
            || self.mu_m3_s2 == 0.0
            || !self.mu_m3_s2.is_finite()
            || !self.reference_radius_m.is_finite()
        {
            return None;
        }

        let r = r2.sqrt();
        let rho = rho2.sqrt();
        let t = z / r;
        let u = rho / r;
        let u2 = u * u;
        let t_over_u = z / rho;
        let degree = usize::from(self.max_degree);
        let order = usize::from(self.max_order);
        let powers = split_powers(degree, self.reference_radius_m / r);
        let (cosines, sines) = split_longitude_trig(order, x / rho, y / rho);
        let coefficients = self.coefficient_lookup(low);
        let tables = &self.holmes_featherstone;
        let [mut column, mut next, mut after_next] = std::array::from_fn(|_| vec![0.0; degree + 1]);
        let mut factors = tables.tesseral.iter();
        let mut potential = 0.0;
        let mut gradient_value = 0.0;
        let mut gradient = [0.0; 3];
        for m in (0..=degree).rev() {
            if m >= 2 {
                column[m] = tables.sectoral[m];
            }
            let start = m.max(2);
            let m_t_over_u = m as f64 * t_over_u;
            let mut sum = [0.0; 2];
            let mut value = [0.0; 2];
            let mut radial = [0.0; 2];
            let mut polar = [0.0; 2];
            for n in start..=degree {
                let mut derivative = m_t_over_u * column[n];
                if n != m {
                    let &[g, h, e] = factors.next().expect("tesseral factors");
                    column[n] = g * t * next[n] - h * u2 * after_next[n];
                    derivative = m_t_over_u * column[n] - e * u * next[n];
                }
                if m <= order {
                    let [c, s]: [f64; 2] = coefficients(n * (n + 1) / 2 + m);
                    let n_over_r = n as f64 / r;
                    for (i, coefficient) in [s, c].into_iter().enumerate() {
                        let term = column[n] * (powers[n] * coefficient);
                        sum[i] += column[n] * powers[n] * coefficient;
                        value[i] += term;
                        radial[i] -= n_over_r * term;
                        polar[i] += derivative * (powers[n] * coefficient);
                    }
                }
            }
            if m <= order {
                let s = sines[m];
                let c = cosines[m];
                potential = potential * u + s * sum[0] + c * sum[1];
                gradient_value = gradient_value * u + s * value[0] + c * value[1];
                gradient[0] = gradient[0] * u + s * radial[0] + c * radial[1];
                gradient[1] = gradient[1] * u + m as f64 * (c * value[0] - s * value[1]);
                gradient[2] = gradient[2] * u + s * polar[0] + c * polar[1];
            }
            std::mem::swap(&mut after_next, &mut next);
            std::mem::swap(&mut next, &mut column);
        }

        let unscale = |value| scalb(value, HOLMES_FEATHERSTONE_SCALING_EXPONENT);
        let potential = self.mu_m3_s2 * unscale(potential) / r;
        let mu_over_r = self.mu_m3_s2 / r;
        let value = unscale(gradient_value) * mu_over_r;
        let [dr, dl, dt] = gradient.map(unscale);
        let dr = mu_over_r * dr - value / r;
        let dl = dl * mu_over_r;
        let dt = dt * mu_over_r;
        let polar_denominator = rho * r2;
        let acceleration = if polar_denominator.is_finite() {
            [
                dr * (x / r) + dl * (-y / rho2) + dt * (x * z / polar_denominator),
                dr * (y / r) + dl * (x / rho2) + dt * (y * z / polar_denominator),
                dr * (z / r) + dt * (-rho / r2),
            ]
        } else {
            [f64::NAN; 3]
        };
        Some(HarmonicSum {
            potential,
            acceleration,
        })
    }

    fn coefficient_lookup<'a, T: ForceScalar>(
        &'a self,
        low: &'a [CoefficientPair],
    ) -> impl Fn(usize) -> [T; 2] + 'a {
        |index| {
            let pair = low.get(index).unwrap_or(&self.coefficients[index]);
            [T::from(pair.c), T::from(pair.s)]
        }
    }

    pub(super) fn acceleration_in_frame(
        &self,
        position: [f64; 3],
        orientation: &EarthOrientation,
        epoch_tt_seconds: f64,
    ) -> Result<Vector3<f64>, PropagationError> {
        let low = self.time_variable_coefficients(epoch_tt_seconds)?;
        validate_vec3(position, "position_km")?;
        let position_itrf = match orientation.iers2010_quaternion() {
            Some(q) => rotate_quaternion(q, position),
            None => mat3_vec3_mul_unchecked(&orientation.gcrf_to_itrf_matrix(), &position),
        };
        if let Some(sum) = self.binary64_harmonic_sum(position_itrf.map(|x| x * 1000.0), &low) {
            let position = sum.in_kilometers().acceleration;
            let acceleration = match orientation.iers2010_quaternion() {
                Some([a, b, c, d]) => rotate_quaternion([-a, b, c, d], position),
                None => mat3_vec3_mul_unchecked(&orientation.itrf_to_gcrf_matrix(), &position),
            };
            if acceleration.iter().all(|a| a.is_finite()) {
                return Ok(Vector3::from(acceleration));
            }
        }
        self.scaled_acceleration_in_frame(position, orientation, self.coefficient_lookup(&low))
    }

    pub(super) fn scaled_acceleration_in_frame(
        &self,
        position: [f64; 3],
        orientation: &EarthOrientation,
        coefficients: impl Fn(usize) -> [Wide; 2],
    ) -> Result<Vector3<f64>, PropagationError> {
        if position.iter().all(|&value| value == 0.0) {
            return Err(PropagationError::NumericalFailure(
                "zero position magnitude".to_string(),
            ));
        }
        let forward = orientation.gcrf_to_itrf_matrix();
        let inverse = orientation.itrf_to_gcrf_matrix();
        if !forward
            .iter()
            .chain(&inverse)
            .flatten()
            .all(|value| value.is_finite())
        {
            return Err(PropagationError::ForceModelFailure(
                "body-fixed rotation is non-finite at epoch".to_string(),
            ));
        }
        // Retain the body's fixed position and acceleration until both
        // rotations are complete when an intermediate exceeds binary64.
        let quaternion = orientation.iers2010_quaternion();
        let position = position.map(Wide::from);
        let position_itrf = match quaternion {
            Some(q) => rotate_quaternion(q, position),
            None => forward.map(|row| rotate_matrix_row(row, position)),
        };
        let result = self.harmonic_sum(
            position_itrf,
            (
                Wide::from(self.mu_km3_s2),
                Wide::from(self.reference_radius_km),
            ),
            coefficients,
        );
        let acceleration_itrf = result.acceleration;
        let acceleration = match quaternion {
            Some([a, b, c, d]) => rotate_quaternion([-a, b, c, d], acceleration_itrf),
            None => inverse.map(|row| rotate_matrix_row(row, acceleration_itrf)),
        };
        let acceleration = acceleration.map(Wide::value);
        finite_acceleration(Vector3::from(acceleration))
    }

    /// Holmes and Featherstone (2002) sum with Cartesian gradient; see the
    /// module documentation.
    ///
    /// With `t = z/r`, `u = rho/r`, `q = a/r`, `Q_nm = Pnm/u^m` and
    /// `Phi_m = C cos(m lambda) + S sin(m lambda)`, each term
    /// `mu/r q^n u^m Q_nm Phi_m` is `mu a^n Q_nm(z/r) (C Re + S Im)(x+iy)^m /
    /// r^(n+m+1)`. Its Cartesian gradient is
    /// `mu/r^2 q^n [ -(x_j/r) ((n+m+1) Q + t Q') u^m Phi_m + e_z Q' u^m Phi_m
    /// + m Q u^(m-1) (e_x Phi'_m + e_y Psi'_m) ]` with
    /// `Phi'_m = C cos((m-1) lambda) + S sin((m-1) lambda)`,
    /// `Psi'_m = S cos((m-1) lambda) - C sin((m-1) lambda)` and
    /// `Q'_nm = k_nm Q_n,m+1`. All powers of `u` are non-negative, so the
    /// expression holds on the polar axis, where `lambda` is taken as zero.
    fn harmonic_sum<T: ForceScalar>(
        &self,
        [x, y, z]: [T; 3],
        (mu, reference_radius): (T, T),
        coefficients: impl Fn(usize) -> [T; 2],
    ) -> HarmonicSum<T> {
        let zero = T::from(0.0);
        let one = T::from(1.0);
        let rho2 = x * x + y * y;
        let r2 = rho2 + z * z;
        let r = r2.sqrt();
        let rho = rho2.sqrt();
        let t = z / r;
        let u = rho / r;
        let (cos_lambda, sin_lambda) = if !rho.is_zero() {
            (x / rho, y / rho)
        } else {
            (one, zero)
        };

        let n_max = usize::from(self.max_degree);
        let m_max = usize::from(self.max_order);
        let tables = &*self.holmes_featherstone;
        let (cos_m, sin_m) = split_longitude_trig(m_max, cos_lambda, sin_lambda);
        let q_pow = split_powers(n_max, reference_radius / r);

        let mut column = vec![zero; n_max + 1];
        let mut next_column = vec![zero; n_max + 1];
        if m_max < n_max {
            tables.fill_column(m_max + 1, n_max, t, &mut next_column);
        }

        // Horner accumulators in u: potential, the radial-like sum shared by
        // all three axes, the z sum, and the x and y sums of order m >= 1.
        let mut h_potential = zero;
        let mut h_radial = zero;
        let mut h_z = zero;
        let mut h_x = zero;
        let mut h_y = zero;
        for m in (0..=m_max).rev() {
            tables.fill_column(m, n_max, t, &mut column);
            let mut sum_c = zero;
            let mut sum_s = zero;
            let mut radial_c = zero;
            let mut radial_s = zero;
            let mut dt_c = zero;
            let mut dt_s = zero;
            let order_term = (m + 1) as f64;
            for n in m.max(2)..=n_max {
                let idx = n * (n + 1) / 2 + m;
                let [c, s] = coefficients(idx);
                if c.is_zero() && s.is_zero() {
                    continue;
                }
                let p = column[n] * q_pow[n];
                let dp = if n > m {
                    T::from(tables.recursion[idx][2]) * next_column[n] * q_pow[n]
                } else {
                    zero
                };
                let w = T::from(n as f64 + order_term) * p + t * dp;
                sum_c = sum_c + p * c;
                sum_s = sum_s + p * s;
                radial_c = radial_c + w * c;
                radial_s = radial_s + w * s;
                dt_c = dt_c + dp * c;
                dt_s = dt_s + dp * s;
            }
            let (c_m, s_m) = (cos_m[m], sin_m[m]);
            h_potential = h_potential * u + (c_m * sum_c + s_m * sum_s);
            h_radial = h_radial * u + (c_m * radial_c + s_m * radial_s);
            h_z = h_z * u + (c_m * dt_c + s_m * dt_s);
            if m >= 1 {
                let (c_p, s_p) = (cos_m[m - 1], sin_m[m - 1]);
                let order = T::from(m as f64);
                h_x = h_x * u + order * (c_p * sum_c + s_p * sum_s);
                h_y = h_y * u + order * (c_p * sum_s - s_p * sum_c);
            }
            std::mem::swap(&mut column, &mut next_column);
        }

        let unscale = T::from(libm::scalbn(1.0, HOLMES_FEATHERSTONE_SCALING_EXPONENT));
        let mu_over_r = mu / r;
        let mu_over_r2 = mu_over_r / r;
        let radial = h_radial * unscale;
        let potential = mu_over_r * (h_potential * unscale);
        let acceleration = [
            mu_over_r2 * (h_x * unscale - x / r * radial),
            mu_over_r2 * (h_y * unscale - y / r * radial),
            mu_over_r2 * (h_z * unscale - z / r * radial),
        ];
        HarmonicSum {
            potential,
            acceleration,
        }
    }
}

impl ForceModel for SphericalHarmonicGravity {
    fn check_configuration(&self, ctx: &PropagationContext) -> Result<(), PropagationError> {
        if self.has_non_zonal_terms && ctx.body_fixed_frame_provider().is_none() {
            return Err(PropagationError::InvalidInput(
                "non-zonal spherical-harmonic gravity requires a body-fixed frame provider"
                    .to_string(),
            ));
        }
        Ok(())
    }

    fn accumulate_si(
        &self,
        evaluation: &mut super::si::Evaluation<'_>,
        parameters: &[f64],
        _partials: &mut [[f64; 3]],
    ) -> Result<(), PropagationError> {
        let state = evaluation.state_km();
        let ctx = evaluation.context;
        let orientation = self.orientation(&state, ctx, Some(evaluation.tt_offset()))?;
        let coefficients = self.time_variable_coefficients(evaluation.tt_seconds())?;
        let position = evaluation.position;
        let body_fixed = orientation.as_ref().map_or(position, |orientation| {
            match orientation.iers2010_quaternion() {
                Some(q) => rotate_quaternion(q, position),
                None => mat3_vec3_mul_unchecked(&orientation.gcrf_to_itrf_matrix(), &position),
            }
        });
        let acceleration = self
            .binary64_harmonic_sum(body_fixed, &coefficients)
            .map(|sum| {
                let acceleration = sum.acceleration;
                orientation.as_ref().map_or(acceleration, |orientation| {
                    match orientation.iers2010_quaternion() {
                        Some([a, b, c, d]) => rotate_quaternion([-a, b, c, d], acceleration),
                        None => mat3_vec3_mul_unchecked(
                            &orientation.itrf_to_gcrf_matrix(),
                            &acceleration,
                        ),
                    }
                })
            })
            .filter(|values| values.iter().all(|x| x.is_finite()));
        let acceleration = match acceleration {
            Some(acceleration) => acceleration,
            None => {
                let fallback = evaluation.fallback_context();
                let scaled: [f64; 3] = (self.acceleration(&state, &fallback)? * 1000.0).into();
                if !scaled.iter().all(|x| x.is_finite()) {
                    return Err(PropagationError::NumericalFailure(
                        "SI spherical harmonic acceleration overflow".into(),
                    ));
                }
                scaled
            }
        };
        let mut jacobian = [[0.0; 3]; 3];
        if evaluation.linearized {
            let fallback = evaluation.fallback_context();
            let partials = self.acceleration_partials(parameters, &state, &fallback)?;
            jacobian =
                std::array::from_fn(|i| std::array::from_fn(|j| partials.wrt_position[(i, j)]));
        }
        evaluation.add(super::si::position_only((acceleration, jacobian)));
        Ok(())
    }

    fn acceleration(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<Vector3<f64>, PropagationError> {
        validate_position(state)?;
        if self.time_variable.is_some() || ctx.body_fixed_frame_provider().is_some() {
            validate_epoch(state)?;
        }
        let orientation = self.orientation(state, ctx, None)?;

        // ICGEM epochs are TT; the state epoch is TDB.
        let epoch_tt_seconds = if self.time_variable.is_some() {
            tt_from_tdb_j2000_seconds(state.epoch_tdb_seconds)
        } else {
            0.0
        };
        if let Some(orientation) = orientation {
            return self.acceleration_in_frame(
                state.position_array(),
                &orientation,
                epoch_tt_seconds,
            );
        }
        self.body_fixed_acceleration_at_km_s2(state.position_array(), epoch_tt_seconds)
            .map(Vector3::from)
    }
    fn acceleration_partials(
        &self,
        parameters: &[f64],
        state: &CartesianState,
        ctx: &PropagationContext,
    ) -> Result<AccelerationPartials, PropagationError> {
        position_difference_quotients(self, parameters, state, ctx)
    }
}

impl SphericalHarmonicGravity {
    fn orientation(
        &self,
        state: &CartesianState,
        ctx: &PropagationContext,
        tt: Option<crate::astro::frames::iers2010::date::Offset>,
    ) -> Result<Option<EarthOrientation>, PropagationError> {
        Ok(match ctx.body_fixed_frame_provider() {
            Some(provider) => Some(
                ctx.force_orientation(provider, state.epoch_tdb_seconds, tt)
                    .map(|orientation| ctx.record_orientation(orientation))
                    .map_err(|error| {
                        PropagationError::from_frame("body-fixed frame evaluation failed", error)
                    })?,
            ),
            None => {
                self.check_configuration(ctx)?;
                None
            }
        })
    }
}

fn rotate_matrix_row(row: [f64; 3], vector: [Wide; 3]) -> Wide {
    row.into_iter()
        .zip(vector)
        .fold(Wide::from(0.0), |sum, (coefficient, value)| {
            sum + Wide::from(coefficient) * value
        })
}

/// Apply the scalar-first, frame-transform quaternion.
fn rotate_quaternion<T: ForceScalar>(quaternion: [f64; 4], vector: [T; 3]) -> [T; 3] {
    let [x, y, z] = vector.map(|value| value + T::from(0.0));
    let [a, b, c, d] = quaternion.map(T::from);
    let two = T::from(2.0);
    let s = b * x + c * y + d * z;
    [
        two * (a * (x * a - (c * z - d * y)) + s * b) - x,
        two * (a * (y * a - (d * x - b * z)) + s * c) - y,
        two * (a * (z * a - (b * y - c * x)) + s * d) - z,
    ]
}

fn checked_acceleration(sum: HarmonicSum<f64>) -> Result<[f64; 3], PropagationError> {
    finite_acceleration(Vector3::from(sum.acceleration)).map(Into::into)
}

fn checked_potential(potential: f64) -> Result<f64, PropagationError> {
    if potential.is_finite() {
        Ok(potential)
    } else {
        Err(PropagationError::NumericalFailure(
            "spherical-harmonic potential not finite".to_string(),
        ))
    }
}

fn parse_ascii_coefficients(
    table: &str,
) -> Result<Vec<SphericalHarmonicCoefficient>, PropagationError> {
    let mut coefficients = Vec::new();
    for (line_idx, line) in table.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut fields = trimmed.split_whitespace();
        let first = fields.next().expect("trimmed line has a first field");
        let degree_token =
            if first.eq_ignore_ascii_case("gfc") || first.eq_ignore_ascii_case("gcoef") {
                fields
                    .next()
                    .ok_or_else(|| table_error(line_idx, "missing degree"))?
            } else {
                first
            };
        let order_token = fields
            .next()
            .ok_or_else(|| table_error(line_idx, "missing order"))?;
        let c_token = fields
            .next()
            .ok_or_else(|| table_error(line_idx, "missing Cnm"))?;
        let s_token = fields
            .next()
            .ok_or_else(|| table_error(line_idx, "missing Snm"))?;

        let degree = parse_u16_token(degree_token, line_idx, "degree")?;
        let order = parse_u16_token(order_token, line_idx, "order")?;
        let c = parse_f64_token(c_token, line_idx, "Cnm")?;
        let s = parse_f64_token(s_token, line_idx, "Snm")?;
        coefficients.push(SphericalHarmonicCoefficient {
            degree,
            order,
            c,
            s,
        });
    }
    Ok(coefficients)
}

/// `cos(m lambda)` and `sin(m lambda)` for `m = 0..=max_order`, each formed
/// from two lower orders split near the middle so rounding grows with
/// `log2(m)` rather than `m`.
fn split_longitude_trig<T: ForceScalar>(max_order: usize, cos_1: T, sin_1: T) -> (Vec<T>, Vec<T>) {
    let mut cos_m = vec![T::from(0.0); max_order + 1];
    let mut sin_m = vec![T::from(0.0); max_order + 1];
    cos_m[0] = T::from(1.0);
    if max_order >= 1 {
        cos_m[1] = cos_1;
        sin_m[1] = sin_1;
    }
    for m in 2..=max_order {
        let p = m / 2;
        let q = m - p;
        cos_m[m] = cos_m[p] * cos_m[q] - sin_m[p] * sin_m[q];
        sin_m[m] = sin_m[p] * cos_m[q] + cos_m[p] * sin_m[q];
    }
    (cos_m, sin_m)
}

/// `ratio^n` for `n = 0..=max_degree`, split like [`split_longitude_trig`].
fn split_powers<T: ForceScalar>(max_degree: usize, ratio: T) -> Vec<T> {
    let mut powers = vec![T::from(0.0); max_degree + 1];
    fill_split_powers(&mut powers, ratio);
    powers
}

pub(super) fn fill_split_powers<T: ForceScalar>(powers: &mut [T], ratio: T) {
    powers[0] = T::from(1.0);
    if powers.len() > 1 {
        powers[1] = ratio;
    }
    for n in 2..powers.len() {
        let p = n / 2;
        powers[n] = powers[p] * powers[n - p];
    }
}

fn validate_coefficient(coefficient: SphericalHarmonicCoefficient) -> Result<(), PropagationError> {
    if coefficient.order > coefficient.degree {
        return Err(PropagationError::InvalidInput(format!(
            "coefficient order {} exceeds degree {}",
            coefficient.order, coefficient.degree
        )));
    }
    validate::finite(coefficient.c, "coefficient.c").map_err(non_finite)?;
    validate::finite(coefficient.s, "coefficient.s")
        .map(|_| ())
        .map_err(non_finite)
}

fn validate_degree_order(max_degree: u16, max_order: u16) -> Result<(), PropagationError> {
    if max_degree < 2 {
        return Err(PropagationError::InvalidInput(
            "max_degree must be at least 2".to_string(),
        ));
    }
    validate_table_size(max_degree)?;
    if max_order > max_degree {
        return Err(PropagationError::InvalidInput(
            "max_order must not exceed max_degree".to_string(),
        ));
    }
    Ok(())
}

/// Refuse a degree whose three tables, the coefficients and the two of the
/// recursions, take more than 64 GiB together, or 4 GiB on targets with 32-bit
/// addresses: above degree 46,339, or 11,583. The largest published models have
/// a few thousand degrees.
fn validate_table_size(max_degree: u16) -> Result<(), PropagationError> {
    let entry = core::mem::size_of::<CoefficientPair>() + 2 * core::mem::size_of::<[f64; 3]>();
    check_stated_size(triangular_len(max_degree) as u128, entry).map_err(|_| {
        PropagationError::InvalidInput(format!(
            "max_degree {max_degree} needs coefficient tables larger than any memory"
        ))
    })
}

fn validate_finite_positive(value: f64, field: &'static str) -> Result<(), PropagationError> {
    validate::finite(value, field).map_err(non_finite)?;
    if value <= 0.0 {
        return Err(PropagationError::InvalidInput(format!(
            "{field} must be positive"
        )));
    }
    Ok(())
}

fn validate_vec3(value: [f64; 3], field: &'static str) -> Result<(), PropagationError> {
    if value.iter().all(|component| component.is_finite()) {
        Ok(())
    } else {
        Err(PropagationError::InvalidInput(format!(
            "{field} components must be finite"
        )))
    }
}

fn parse_u16_token(
    token: &str,
    line_idx: usize,
    field: &'static str,
) -> Result<u16, PropagationError> {
    token
        .parse::<u16>()
        .map_err(|_| table_error(line_idx, field))
}

fn parse_f64_token(
    token: &str,
    line_idx: usize,
    field: &'static str,
) -> Result<f64, PropagationError> {
    let normalized;
    let parsed = if token.contains('D') || token.contains('d') {
        normalized = token.replace(['D', 'd'], "E");
        normalized.parse::<f64>()
    } else {
        token.parse::<f64>()
    };
    parsed.map_err(|_| table_error(line_idx, field))
}

fn table_error(line_idx: usize, reason: &'static str) -> PropagationError {
    PropagationError::InvalidInput(format!("coefficient table line {}: {reason}", line_idx + 1))
}

/// `k (k + 1) / 2`, halving the even factor first so that no intermediate
/// exceeds the result: for every `k <= 65536` it fits a 32-bit `usize`.
const fn triangle_number(k: usize) -> usize {
    if k.is_multiple_of(2) {
        (k / 2) * (k + 1)
    } else {
        k * k.div_ceil(2)
    }
}

pub(crate) fn triangular_len(max_degree: u16) -> usize {
    triangle_number(max_degree as usize + 1)
}

pub(crate) fn coefficient_index(degree: u16, order: u16) -> usize {
    triangle_number(degree as usize) + order as usize
}

#[cfg(test)]
mod tests {
    //! Clean-room validation anchors:
    //!
    //! The coefficient pins use the public EGM96 table published through the
    //! NASA GSFC and NIMA model archive. The Legendre values are hard-coded
    //! f64 values independently evaluated from the fully normalized low-degree
    //! polynomial definitions in Montenbruck and Gill section 3.2.4. The
    //! degree-2 tensor reference differentiates the closed-form Cartesian
    //! quadratic potential corresponding to Vallado section 8.7.

    use super::*;
    use crate::astro::constants::{
        J2_EARTH, J3_EARTH, J4_EARTH, J5_EARTH, J6_EARTH, MU_EARTH, RE_EARTH,
    };
    use crate::astro::forces::ForceModel;
    use crate::astro::forces::{ZonalCoefficients, ZonalDegrees, ZonalGravity};
    use crate::astro::frames::TdbEarthOrientationProvider;
    use crate::astro::propagator::{ForceModelKind, IntegratorKind, IntegratorOptions};
    use crate::astro::propagator::{PropagationContext, StatePropagator};
    use crate::astro::state::CartesianState;
    use std::sync::Arc;

    fn assert_close(actual: f64, expected: f64, tolerance: f64) {
        assert!(
            (actual - expected).abs() <= tolerance,
            "actual={actual} expected={expected} diff={}",
            actual - expected
        );
    }

    fn assert_close_vec(actual: [f64; 3], expected: [f64; 3], tolerance: f64) {
        for axis in 0..3 {
            assert_close(actual[axis], expected[axis], tolerance);
        }
    }

    fn zonal_coefficients(max_degree: u16) -> Vec<SphericalHarmonicCoefficient> {
        let values = [
            (2_u16, J2_EARTH),
            (3_u16, J3_EARTH),
            (4_u16, J4_EARTH),
            (5_u16, J5_EARTH),
            (6_u16, J6_EARTH),
        ];
        values
            .into_iter()
            .filter(|(degree, _)| *degree <= max_degree)
            .map(|(degree, j)| SphericalHarmonicCoefficient {
                degree,
                order: 0,
                c: -j / f64::from(2 * degree + 1).sqrt(),
                s: 0.0,
            })
            .collect()
    }

    fn zonal_gravity(max_degree: u8) -> ZonalGravity {
        ZonalGravity::new(
            MU_EARTH,
            RE_EARTH,
            ZonalDegrees::through(max_degree).expect("zonal degree"),
            ZonalCoefficients::default(),
        )
    }

    #[test]
    fn egm96_coefficients_pin_published_values() {
        let gravity = SphericalHarmonicGravity::egm96_degree_order_36().expect("EGM96");

        let c20 = gravity.coefficient(2, 0).expect("C20");
        assert_eq!(c20.c.to_bits(), (-0.484_165_371_736e-3_f64).to_bits());
        assert_eq!(c20.s.to_bits(), 0.0_f64.to_bits());

        let c21 = gravity.coefficient(2, 1).expect("C21");
        assert_eq!(c21.c.to_bits(), (-0.186_987_635_955e-9_f64).to_bits());
        assert_eq!(c21.s.to_bits(), 0.119_528_012_031e-8_f64.to_bits());

        let c22 = gravity.coefficient(2, 2).expect("C22");
        assert_eq!(c22.c.to_bits(), 0.243_914_352_398e-5_f64.to_bits());
        assert_eq!(c22.s.to_bits(), (-0.140_016_683_654e-5_f64).to_bits());

        let c36 = gravity.coefficient(36, 36).expect("C36");
        assert_eq!(c36.c.to_bits(), 0.460_146_465_720e-8_f64.to_bits());
        assert_eq!(c36.s.to_bits(), (-0.594_245_336_314e-8_f64).to_bits());
    }

    #[test]
    fn egm96_results_are_pinned() {
        // The polar values follow the continuous Cartesian limit.
        let cases: [(SphericalHarmonicGravity, [f64; 3], [u64; 3]); 6] = [
            (
                SphericalHarmonicGravity::egm96_degree_order_36().expect("EGM96"),
                [0.0, 0.0, 7000.0],
                [0x3e7625f4256e442f, 0xbe530b1ec735a2da, 0x3ef6dc4ac71d4fba],
            ),
            (
                SphericalHarmonicGravity::egm96_degree_order_36().expect("EGM96"),
                [6778.137, 0.0, 0.0],
                [0xbeea557b05203aac, 0xbe5bc6af19774776, 0x3e60a7bae13f028d],
            ),
            (
                SphericalHarmonicGravity::egm96_degree_order_36().expect("EGM96"),
                [3000.0, -6000.0, -1500.0],
                [0xbed135970c0fa20c, 0x3ee0a504f13268f4, 0x3edda3dfbe020719],
            ),
            (
                SphericalHarmonicGravity::egm96_truncated(20, 12).expect("EGM96"),
                [3000.0, -6000.0, -1500.0],
                [0xbed129350c706049, 0x3ee0a8dc6e1378f7, 0x3eddab485b0c613b],
            ),
            (
                SphericalHarmonicGravity::earth_egm96_truncated(6, 0).expect("EGM96"),
                [0.0, 0.0, 7000.0],
                [0, 0, 0x3ef6e60251454b89],
            ),
            (
                SphericalHarmonicGravity::earth_egm96_truncated(6, 0).expect("EGM96"),
                [3000.0, -6000.0, -1500.0],
                [0xbed080caa762b83b, 0x3ee080caa762b83b, 0x3eddda192cb043aa],
            ),
        ];
        for (model, position, bits) in cases {
            let a = model
                .body_fixed_acceleration_km_s2(position)
                .expect("acceleration");
            assert_eq!(a.map(f64::to_bits), bits, "{position:?}");
        }
    }

    #[test]
    fn holmes_featherstone_tables_match_the_recursion_definitions() {
        let tables = HolmesFeatherstoneTables::new(6).unwrap();
        // Holmes and Featherstone (2002) Equations 11 and 12 at n = 5, m = 2.
        let [a, b, k] = tables.recursion[coefficient_index(5, 2)];
        assert_close(a, (9.0_f64 * 11.0 / (3.0 * 7.0)).sqrt(), 1.0e-15);
        assert_close(
            b,
            (11.0_f64 * 6.0 * 2.0 / (3.0 * 7.0 * 7.0)).sqrt(),
            1.0e-15,
        );
        assert_close(k, (3.0_f64 * 8.0).sqrt(), 1.0e-15);
        // Order zero carries the sqrt(2) of the normalization.
        assert_close(
            tables.recursion[coefficient_index(3, 0)][2],
            6.0_f64.sqrt(),
            1.0e-15,
        );
        // Sectorals P_mm / u^m, unscaled: sqrt(3), sqrt(15)/2, sqrt(70)/4.
        #[allow(clippy::disallowed_methods)] // constant exponent
        let unscale = f64::powi(2.0, HOLMES_FEATHERSTONE_SCALING_EXPONENT);
        assert_close(tables.sectoral[1] * unscale, 3.0_f64.sqrt(), 1.0e-15);
        assert_close(tables.sectoral[2] * unscale, 15.0_f64.sqrt() / 2.0, 1.0e-15);
        assert_close(tables.sectoral[3] * unscale, 70.0_f64.sqrt() / 4.0, 1.0e-15);
    }

    #[test]
    fn holmes_featherstone_columns_match_low_degree_polynomials() {
        // Pnm(t) = u^m Q_nm(t) at t = 0.3125, u = sqrt(1 - t^2): the
        // expected values are the fully normalized low-degree polynomials of
        // Montenbruck and Gill section 3.2.4, evaluated independently.
        let t = 0.3125_f64;
        let u = 0.949_917_759_598_166_5_f64;
        let expected = [
            (0_u16, 0_u16, 1.0_f64),
            (1, 0, 0.541_265_877_365_274_1),
            (1, 1, 1.645_305_822_636_022_9),
            (2, 0, -0.790_484_968_608_324_2),
            (2, 1, 1.149_692_394_746_987_3),
            (2, 2, 1.747_381_158_152_174_5),
            (3, 0, -1.038_341_121_224_689_8),
            (3, 1, -0.787_556_991_899_063_4),
            (3, 2, 1.444_729_996_909_586_8),
            (3, 3, 1.792_862_776_822_135_2),
        ];
        let tables = HolmesFeatherstoneTables::new(3).unwrap();
        #[allow(clippy::disallowed_methods)] // constant exponent
        let unscale = f64::powi(2.0, HOLMES_FEATHERSTONE_SCALING_EXPONENT);
        let mut column = [0.0; 4];
        // Largest measured 1.3 units in the last place, at degree 3.
        for (degree, order, expected_value) in expected {
            tables.fill_column(usize::from(order), 3, t, &mut column);
            let value = column[usize::from(degree)]
                * unscale
                * crate::astro::math::powi(u, i32::from(order));
            assert!(
                (value - expected_value).abs() <= 2.0 * f64::EPSILON * expected_value.abs(),
                "degree={degree} order={order} value={value} expected={expected_value}"
            );
        }
    }

    #[test]
    fn zonal_only_matches_landed_closed_forms() {
        let states = [
            CartesianState::new(0.0, [7000.0, -1210.0, 1300.0], [0.0, 0.0, 0.0]),
            CartesianState::new(0.0, [-4200.0, 5320.0, 2500.0], [0.0, 0.0, 0.0]),
            CartesianState::new(0.0, [1200.0, -6800.0, -1700.0], [0.0, 0.0, 0.0]),
        ];
        for max_degree in 2_u16..=6 {
            let gravity = SphericalHarmonicGravity::from_normalized_coefficients(
                MU_EARTH,
                RE_EARTH,
                max_degree,
                0,
                &zonal_coefficients(max_degree),
                TideSystem::TideFree,
            )
            .expect("zonal harmonic gravity");
            let zonal = zonal_gravity(max_degree as u8);
            for state in states {
                let actual = gravity
                    .acceleration(&state, &PropagationContext::default())
                    .expect("harmonic acceleration");
                let expected = zonal
                    .acceleration(&state, &PropagationContext::default())
                    .expect("zonal acceleration");
                assert_close_vec(
                    [actual.x, actual.y, actual.z],
                    [expected.x, expected.y, expected.z],
                    2.0e-20,
                );
            }
        }
    }

    #[test]
    fn degree_two_matches_closed_form_tensor() {
        let coefficients = [
            SphericalHarmonicCoefficient {
                degree: 2,
                order: 0,
                c: -J2_EARTH / 5.0_f64.sqrt(),
                s: 0.0,
            },
            SphericalHarmonicCoefficient {
                degree: 2,
                order: 1,
                c: -1.25e-9,
                s: 2.75e-9,
            },
            SphericalHarmonicCoefficient {
                degree: 2,
                order: 2,
                c: 2.4e-6,
                s: -1.4e-6,
            },
        ];
        let gravity = SphericalHarmonicGravity::from_normalized_coefficients(
            MU_EARTH,
            RE_EARTH,
            2,
            2,
            &coefficients,
            TideSystem::TideFree,
        )
        .expect("degree two gravity");
        // |a| is about 2.2e-5 km/s^2, whose unit in the last place is
        // 3.4e-21. Largest measured differences: 1.7e-21 off the axis and
        // 6.8e-21 (two units) on it, where the closed form and the sum
        // each round differently.
        for (position, tolerance) in [
            ([7033.0, -1221.0, 1329.0], 5.0e-21),
            ([0.0, 0.0, 7000.0], 1.0e-20),
            ([0.0, 0.0, -7000.0], 1.0e-20),
        ] {
            let actual = gravity
                .body_fixed_acceleration_km_s2(position)
                .expect("body acceleration");
            let expected = degree_two_closed_form(position, MU_EARTH, RE_EARTH, &coefficients);
            assert_close_vec(actual, expected, tolerance);
        }
    }

    #[test]
    fn ascii_loader_accepts_gfc_rows_and_truncates() {
        let table = "\
gfc 0 0 1.0 0.0 0.0 0.0
gfc 2 0 -0.484165371736D-03 0.000000000000D+00 0.0 0.0
gfc 2 1 -0.186987635955D-09 0.119528012031D-08 0.0 0.0
gfc 3 0 0.957161207093D-06 0.000000000000D+00 0.0 0.0
";
        let gravity = SphericalHarmonicGravity::from_normalized_ascii_table(
            EGM96_MU_KM3_S2,
            EGM96_REFERENCE_RADIUS_KM,
            2,
            0,
            table,
            TideSystem::TideFree,
        )
        .expect("ASCII loader");
        assert!(gravity.coefficient(3, 0).is_none());
        assert_eq!(
            gravity.coefficient(2, 0).expect("C20").c.to_bits(),
            (-0.484_165_371_736e-3_f64).to_bits()
        );
        assert_eq!(gravity.max_order(), 0);
    }

    #[test]
    fn leo_n8_propagation_is_bounded_and_separates_from_j2() {
        let initial = CartesianState::new(
            0.0,
            [6_878.137, 0.0, 0.0],
            [0.0, (MU_EARTH / 6_878.137_f64).sqrt(), 0.9],
        );
        let options = IntegratorOptions {
            initial_step: 10.0,
            ..IntegratorOptions::default()
        };
        let j2_prop = StatePropagator {
            initial,
            force_model: ForceModelKind::two_body_j2(),
            integrator: IntegratorKind::Rk4,
            options,
            drag: None,
            space_weather: None,
        };
        let n8_prop = StatePropagator {
            initial,
            force_model: ForceModelKind::earth_phase_b(8, 8, None).expect("phase B"),
            integrator: IntegratorKind::Rk4,
            options,
            drag: None,
            space_weather: None,
        };
        let span = 900.0;
        let j2_final = j2_prop.propagate_to(span).expect("J2").final_state;
        let ctx = PropagationContext::new()
            .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
        let n8_final = n8_prop
            .propagate_to_with_context(span, &ctx)
            .expect("N8")
            .final_state;
        let diff = (n8_final.position_km - j2_final.position_km).norm();

        assert!(n8_final.position_km.norm() > RE_EARTH + 450.0);
        assert!(diff > 1.0e-3, "diff={diff}");
        assert!(diff < 5.0, "diff={diff}");
    }

    #[test]
    fn permissive_provider_departure_is_reported_by_the_propagation() {
        // 2028-07-01 00:00 TDB is JD 2461953.5, 10408.5 days after J2000 and
        // past the UT1 table.
        let epoch = 10_408.5 * 86_400.0;
        let propagator_at = |epoch: f64| StatePropagator {
            initial: CartesianState::new(epoch, [7000.0, -1210.0, 1300.0], [1.0, 7.2, 0.5]),
            force_model: ForceModelKind::earth_phase_b(4, 4, None).expect("phase B"),
            integrator: IntegratorKind::Rk4,
            options: IntegratorOptions {
                initial_step: 30.0,
                ..IntegratorOptions::default()
            },
            drag: None,
            space_weather: None,
        };
        let propagator = propagator_at(epoch);

        let strict = PropagationContext::new()
            .with_body_fixed_frame_provider(Arc::new(TdbEarthOrientationProvider::new()));
        assert!(propagator
            .propagate_to_with_context(epoch + 120.0, &strict)
            .is_err());
        assert_eq!(strict.ut1_departure(), None);

        let permissive = PropagationContext::new().with_body_fixed_frame_provider(Arc::new(
            TdbEarthOrientationProvider::new()
                .with_validity(crate::astro::time::ValidityMode::Permissive),
        ));
        let result = propagator
            .propagate_to_with_context(epoch + 120.0, &permissive)
            .expect("permissive propagation");
        assert_eq!(
            result.ut1_degraded,
            Some(crate::astro::time::DegradeReason::AfterCoverage)
        );
        assert_eq!(permissive.ut1_departure(), result.ut1_degraded);
        let states = propagator
            .ephemeris_with_context(&[epoch + 60.0], &permissive)
            .expect("permissive ephemeris");
        assert_eq!(states.len(), 1);

        // A run that fails after a force model accepted UT1 outside the table
        // still passes the departure back to the context.
        let failing = StatePropagator {
            options: IntegratorOptions {
                initial_step: 30.0,
                max_steps: 1,
                ..IntegratorOptions::default()
            },
            ..propagator_at(epoch)
        };
        let fresh_failure = PropagationContext::new().with_body_fixed_frame_provider(Arc::new(
            TdbEarthOrientationProvider::new()
                .with_validity(crate::astro::time::ValidityMode::Permissive),
        ));
        assert!(matches!(
            failing.propagate_to_with_context(epoch + 120.0, &fresh_failure),
            Err(PropagationError::MaxStepsExceeded)
        ));
        assert_eq!(
            fresh_failure.ut1_departure(),
            Some(crate::astro::time::DegradeReason::AfterCoverage)
        );

        // A strict provider's refusal is typed.
        assert!(matches!(
            propagator.propagate_to_with_context(epoch + 120.0, &strict),
            Err(PropagationError::Ut1OutsideCoverage(
                crate::astro::time::DegradeReason::AfterCoverage
            ))
        ));

        // Inside the table a permissive provider reports nothing.
        let inside = propagator_at(0.0);
        let fresh = PropagationContext::new().with_body_fixed_frame_provider(Arc::new(
            TdbEarthOrientationProvider::new()
                .with_validity(crate::astro::time::ValidityMode::Permissive),
        ));
        let inside_result = inside
            .propagate_to_with_context(120.0, &fresh)
            .expect("in-table propagation");
        assert_eq!(inside_result.ut1_degraded, None);
        assert_eq!(fresh.ut1_departure(), None);
    }

    #[test]
    fn non_zonal_force_requires_body_fixed_provider() {
        let state = CartesianState::new(0.0, [7000.0, -1210.0, 1300.0], [1.0, 7.2, 0.5]);
        let gravity = SphericalHarmonicGravity::earth_egm96_truncated(2, 2).expect("EGM96");
        let err = gravity
            .acceleration(&state, &PropagationContext::default())
            .expect_err("non-zonal model should require a frame provider");

        match err {
            PropagationError::InvalidInput(message) => {
                assert!(message.contains("body-fixed frame provider"), "{message}");
            }
            other => panic!("expected invalid input, got {other:?}"),
        }
    }

    #[test]
    fn existing_j2_output_is_unchanged_when_unselected() {
        let state = CartesianState::new(0.0, [7000.0, -1210.0, 1300.0], [1.0, 7.2, 0.5]);
        let options = IntegratorOptions {
            initial_step: 10.0,
            ..IntegratorOptions::default()
        };
        let propagator = StatePropagator {
            initial: state,
            force_model: ForceModelKind::two_body_j2(),
            integrator: IntegratorKind::Rk4,
            options,
            drag: None,
            space_weather: None,
        };
        let selected = propagator
            .propagate_to(120.0)
            .expect("selected")
            .final_state;
        assert_eq!(
            [
                selected.position_km.x.to_bits(),
                selected.position_km.y.to_bits(),
                selected.position_km.z.to_bits(),
                selected.velocity_km_s.x.to_bits(),
                selected.velocity_km_s.y.to_bits(),
                selected.velocity_km_s.z.to_bits(),
            ],
            [
                4_664_491_415_796_989_883,
                13_868_042_735_583_651_284,
                4_653_651_704_383_783_586,
                4_591_955_084_553_841_548,
                4_619_903_849_988_694_819,
                4_599_620_700_963_307_602,
            ]
        );
    }

    fn degree_two_closed_form(
        position: [f64; 3],
        mu: f64,
        radius: f64,
        coefficients: &[SphericalHarmonicCoefficient],
    ) -> [f64; 3] {
        let x = position[0];
        let y = position[1];
        let z = position[2];
        let r2 = x * x + y * y + z * z;
        let r = r2.sqrt();
        let r5 = r2 * r2 * r;
        let r7 = r5 * r2;
        let mut c20 = 0.0;
        let mut c21 = 0.0;
        let mut s21 = 0.0;
        let mut c22 = 0.0;
        let mut s22 = 0.0;
        for coefficient in coefficients {
            match (coefficient.degree, coefficient.order) {
                (2, 0) => c20 = coefficient.c,
                (2, 1) => {
                    c21 = coefficient.c;
                    s21 = coefficient.s;
                }
                (2, 2) => {
                    c22 = coefficient.c;
                    s22 = coefficient.s;
                }
                _ => {}
            }
        }
        let sqrt5 = 5.0_f64.sqrt();
        let sqrt15 = 15.0_f64.sqrt();
        let a = 0.5 * sqrt5 * c20;
        let b = sqrt15;
        let d = 0.5 * sqrt15;
        let q = a * (2.0 * z * z - x * x - y * y)
            + b * z * (c21 * x + s21 * y)
            + d * (c22 * (x * x - y * y) + 2.0 * s22 * x * y);
        let dq = [
            -2.0 * a * x + b * c21 * z + 2.0 * d * (c22 * x + s22 * y),
            -2.0 * a * y + b * s21 * z + 2.0 * d * (-c22 * y + s22 * x),
            4.0 * a * z + b * (c21 * x + s21 * y),
        ];
        let scale = mu * radius * radius;
        [
            scale * (dq[0] / r5 - 5.0 * q * x / r7),
            scale * (dq[1] / r5 - 5.0 * q * y / r7),
            scale * (dq[2] / r5 - 5.0 * q * z / r7),
        ]
    }

    #[test]
    fn triangle_indices_hold_in_a_32_bit_usize_through_degree_65535() {
        // 65536 * 65537 / 2 = 2_147_516_416 < 2^32, though the product is not.
        assert_eq!(triangular_len(u16::MAX), 2_147_516_416);
        assert_eq!(coefficient_index(u16::MAX, u16::MAX), 2_147_516_415);
        assert_eq!(coefficient_index(u16::MAX, 0), 2_147_450_880);
        for degree in [0_u16, 1, 2, 3, 359, 360, 2190, 65_534] {
            let n = usize::from(degree);
            assert_eq!(triangular_len(degree), (n + 1) * (n + 2) / 2);
            assert_eq!(coefficient_index(degree, degree), n * (n + 1) / 2 + n);
        }
    }

    #[test]
    fn degrees_with_tables_above_the_limit_are_typed_errors() {
        // 2_147_516_416 entries of 64 bytes, 128 GiB.
        assert!(matches!(
            SphericalHarmonicGravity::from_normalized_coefficients(
                MU_EARTH,
                RE_EARTH,
                u16::MAX,
                0,
                &[],
                TideSystem::TideFree,
            ),
            Err(PropagationError::InvalidInput(_))
        ));
        let largest = if usize::BITS < 64 { 11_583 } else { 46_339 };
        assert!(validate_table_size(largest).is_ok());
        assert!(validate_table_size(largest + 1).is_err());
        assert!(validate_table_size(2190).is_ok());
    }
}
